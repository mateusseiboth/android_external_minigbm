/*
 * Copyright (C) 2021-2022 Roman Stratiienko (r.stratiienko@gmail.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define LOG_TAG "GBM-MESA-GRALLOC"

extern "C" {
#include "drv_helpers.h"
}

#include "gbm_mesa_wrapper.h"

#include "UniqueFd.h"
#include "drv_priv.h"
#include "util.h"
#include <algorithm>
#include <set>
#include <array>
#include <atomic>
#include <functional>
#include <cutils/properties.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <gbm.h>
#include <glob.h>
#include <i915_drm.h>
#include <iterator>
#include <map>
#include <mutex>
#include <linux/dma-buf.h>
#include <log/log.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <vector>
#include <virtgpu_drm.h>
#include <vmwgfx_drm.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// PRIx64
#include <inttypes.h>

#ifndef EMBEDDED_GBM_WRAPPER
#define GBM_WRAPPER_NAME "libgbm_mesa_wrapper.so"
#define GBM_GET_OPS_SYMBOL "get_gbm_ops"
#else
extern "C" {
struct gbm_ops *get_gbm_ops();
}
#endif

static bool has_screens_on_two_gpus();

void gbm_mesa_resolve_format_and_use_flags(struct driver *drv, uint32_t format, uint64_t use_flags,
					   uint32_t *out_format, uint64_t *out_use_flags)
{
	*out_format = format;
	*out_use_flags = use_flags;
	/*
	 * BO_USE_LINEAR comes here only from a client target (GRALLOC_USAGE_HW_FB, see
	 * cros_gralloc_convert_usage). drm_hwcomposer shows a screen of another GPU than the one that
	 * renders (the panel's GPU, find_panel_render_node) by copying the client target into a buffer
	 * of that GPU, and the copy reads no tiled layout. Otherwise it keeps the GPU's own layout.
	 */
	if ((use_flags & BO_USE_LINEAR) && !has_screens_on_two_gpus())
		*out_use_flags &= ~BO_USE_LINEAR;
	switch (format) {
	case DRM_FORMAT_FLEX_IMPLEMENTATION_DEFINED:
		/* Camera subsystem requires NV12. */
		if (use_flags & (BO_USE_CAMERA_READ | BO_USE_CAMERA_WRITE)) {
			*out_format = DRM_FORMAT_NV12;
		} else {
			/*HACK: See b/28671744 */
			*out_format = DRM_FORMAT_XBGR8888;
		}
		break;
	case DRM_FORMAT_FLEX_YCbCr_420_888:
		*out_format = DRM_FORMAT_NV12;
		break;
	case DRM_FORMAT_BGR565:
		/* mesa3d doesn't support BGR565 */
		*out_format = DRM_FORMAT_RGB565;
		break;
	}
}

int gbm_mesa_driver_init(struct driver *drv)
{
	return 0;
}

struct GbmMesaDriver {
	~GbmMesaDriver()
	{
		if (gbm_dev)
			wrapper->dev_destroy(gbm_dev);

		if (dl_handle)
			dlclose(dl_handle);
	}

	struct gbm_ops *wrapper = nullptr;
	struct gbm_device *gbm_dev = nullptr;
	void *dl_handle = nullptr;

	UniqueFd gbm_node_fd;
	UniqueFd gpu_node_fd;
	/* The GPU is Intel's (i915), whose media engine needs Y-tiled NV12 to decode into. */
	bool is_i915 = false;
	/* No render node, only a KMS card (safe graphics: nomodeset leaves simpledrm): Mesa's gbm
	 * allocates dumb buffers (kms_swrast) and every process draws with softpipe. */
	bool is_software = false;
	/* The GPU is NVIDIA's on nouveau, whose cursor plane takes only its own square size. */
	bool is_nouveau = false;
	/* The GPU is AMD's on amdgpu, whose cursor plane takes a linear buffer as wide as its pitch, 64,
	 * 128 or 256 pixels: the padding of a pointer's rows is shown too and must be transparent (#279). */
	bool is_amdgpu = false;
	/* The tiling a decoder frame was last allocated with (0 until one was). Mesa takes only the
	 * tilings its GPU generation has: Tile4 from Meteor Lake on, Y before it (Tiger, Alder and
	 * Raptor Lake). Asking for the other first failed and logged an error on every frame (#296). */
	std::atomic<uint64_t> decoder_tiling{ 0 };
	/* A DRM file of its own for the CPU maps of i915 buffers (map_i915_direct()). Mesa's gbm
	 * device shares gbm_node_fd's file, and a GEM handle taken and closed there could be one
	 * Mesa holds. Empty when the GPU is not i915's. */
	UniqueFd map_node_fd;
	/* Taking a handle, mapping it and closing it is one step: two imports of a buffer in one
	 * process get the same handle on map_node_fd. */
	std::mutex map_lock;
};

struct GbmMesaDriverPriv {
	std::shared_ptr<GbmMesaDriver> gbm_mesa_drv;
};

/*
 * Check if target device has KMS.
 */
int is_kms_dev(int fd)
{
	auto res = drmModeGetResources(fd);
	if (!res)
		return false;

	bool is_kms = res->count_crtcs > 0 && res->count_connectors > 0 && res->count_encoders > 0;

	drmModeFreeResources(res);

	return is_kms;
}

/*
 * Search for a KMS device. Return opened file descriptor on success.
 */
int open_drm_dev(bool card_node, std::function<bool(int, bool, std::string)> found)
{
	glob_t glob_buf;
	memset(&glob_buf, 0, sizeof(glob_buf));
	int fd;
	const char *pattern = card_node ? "/dev/dri/card*" : "/dev/dri/renderD*";

	int ret = glob(pattern, 0, NULL, &glob_buf);
	if (ret) {
		globfree(&glob_buf);
		return -EINVAL;
	}

	for (size_t i = 0; i < glob_buf.gl_pathc; ++i) {
		fd = open(glob_buf.gl_pathv[i], O_RDWR | O_CLOEXEC);
		if (fd < 0) {
			drv_loge("Unable to open %s with error %s", glob_buf.gl_pathv[i],
				 strerror(errno));
			continue;
		}

		drmVersionPtr drm_version;
		drm_version = drmGetVersion(fd);
		std::string drm_name(drm_version->name);
		drmFreeVersion(drm_version);

		if (found(fd, is_kms_dev(fd), drm_name))
			continue;

		close(fd);
		fd = 0;
	}

	globfree(&glob_buf);

	return 0;
}

/*
 * List of GPU which rely on separate display controller drivers,
 * For this GPUs we have to find and open /dev/cardX KMS node
 * Other GPUs can be accessed via renderD GPU node.
 */
static std::array<std::string, 6> separate_dc_gpu_list = { "v3d",      "vc4",  "etnaviv",
							   "panfrost", "lima", "freedreno" };

static bool is_internal_panel(uint32_t connector_type)
{
	return connector_type == DRM_MODE_CONNECTOR_eDP || connector_type == DRM_MODE_CONNECTOR_LVDS ||
	       connector_type == DRM_MODE_CONNECTOR_DSI;
}

static bool has_connected_panel(int fd)
{
	auto res = drmModeGetResources(fd);
	if (!res)
		return false;

	bool found = false;
	for (int i = 0; i < res->count_connectors && !found; ++i) {
		auto connector = drmModeGetConnector(fd, res->connectors[i]);
		if (!connector)
			continue;
		found = is_internal_panel(connector->connector_type) &&
			connector->connection == DRM_MODE_CONNECTED;
		drmModeFreeConnector(connector);
	}

	drmModeFreeResources(res);
	return found;
}

static bool has_connected_screen(int fd)
{
	auto res = drmModeGetResources(fd);
	if (!res)
		return false;

	bool found = false;
	for (int i = 0; i < res->count_connectors && !found; ++i) {
		auto connector = drmModeGetConnector(fd, res->connectors[i]);
		if (!connector)
			continue;
		found = connector->connection == DRM_MODE_CONNECTED;
		drmModeFreeConnector(connector);
	}

	drmModeFreeResources(res);
	return found;
}

/*
 * Whether connected screens hang on two DRM devices: a laptop whose panel is on the integrated GPU
 * and whose HDMI port, with a monitor, is on the discrete one. Asked at every allocation of a
 * client target, which is rare, so a monitor plugged in later is seen.
 */
static bool has_screens_on_two_gpus()
{
	int cards = 0;

	open_drm_dev(true, [&](int fd, bool is_kms, std::string) -> bool {
		if (is_kms && has_connected_screen(fd))
			++cards;
		return false;
	});

	return cards > 1;
}

/*
 * The render node of the GPU that drives the laptop's own panel, empty when no card has one
 * connected. On a hybrid laptop (Intel i915 on the panel, an AMD card next to it) the last render
 * node is the AMD one: buffers allocated there are tiled for that GPU and the Intel display engine
 * scans them out as bands of garbage (#192). A MacBook with gmux keeps its panel on the Radeon
 * (#168), which is the last node too, so it is unchanged.
 */
static std::string find_panel_render_node()
{
	std::string render_node;

	open_drm_dev(true, [&](int fd, bool is_kms, std::string) -> bool {
		if (!render_node.empty() || !is_kms || !has_connected_panel(fd))
			return false;

		char *name = drmGetRenderDeviceNameFromFd(fd);
		if (!name)
			return false;

		render_node = name;
		free(name);
		return false;
	});

	return render_node;
}

/*
 * The render nodes of the GPUs whose KMS card has a screen connected, of any kind. A desktop has no
 * panel: with its monitor on the Intel iGPU and an NVIDIA card beside it, nouveau loads its GSP
 * firmware, registers its render node last, and the last node allocated NVIDIA block-linear buffers
 * that i915 refuses to scan out. Boot completed and the screen stayed black (#290).
 */
static std::set<std::string> find_screen_render_nodes()
{
	std::set<std::string> render_nodes;

	open_drm_dev(true, [&](int fd, bool is_kms, std::string) -> bool {
		if (!is_kms || !has_connected_screen(fd))
			return false;

		char *name = drmGetRenderDeviceNameFromFd(fd);
		if (name)
			render_nodes.insert(name);
		free(name);
		return false;
	});

	return render_nodes;
}

static size_t count_render_nodes()
{
	glob_t glob_buf;
	memset(&glob_buf, 0, sizeof(glob_buf));
	size_t count = glob("/dev/dri/renderD*", 0, NULL, &glob_buf) ? 0 : glob_buf.gl_pathc;
	globfree(&glob_buf);
	return count;
}

/* The render node pc-gpu-power.sh chose at boot (vendor.pc.gpu.render_node), empty when unset. */
static std::string read_published_render_node()
{
	char node[PROPERTY_VALUE_MAX] = {};
	property_get("vendor.pc.gpu.render_node", node, "");
	return node;
}

/* The render nodes gralloc may allocate on, and why. Empty: any node. */
struct RenderNodeChoice {
	std::set<std::string> nodes;
	const char *reason;
};

/*
 * The GPU that shows the picture renders it: the one that drives the laptop's own panel; else the
 * one pc-gpu-power.sh published at boot, which a monitor plugged in or out later does not move, so
 * every process allocates on the GPU the first one chose; else the GPUs with a connected screen;
 * else any. Of the nodes allowed, the last one wins, as it always did.
 */
static RenderNodeChoice choose_render_nodes()
{
	const std::string panel_node = find_panel_render_node();
	if (!panel_node.empty())
		return { { panel_node }, "panel" };

	const std::string published_node = read_published_render_node();
	if (!published_node.empty())
		return { { published_node }, "published" };

	/* One render node: nothing to choose. */
	if (count_render_nodes() < 2)
		return { {}, "only" };

	auto screen_nodes = find_screen_render_nodes();
	if (!screen_nodes.empty())
		return { std::move(screen_nodes), "screen" };

	return { {}, "last" };
}

static std::string join_render_nodes(const std::set<std::string> &nodes)
{
	std::string joined;
	for (const auto &node : nodes)
		joined += (joined.empty() ? "" : ",") + node;
	return joined;
}

/* VMware's SVGA with the VM's 3D acceleration off, as VirtualBox's VMSVGA has it unless 3D is
 * ticked (#211). */
static bool is_vmwgfx_without_3d(int fd)
{
	struct drm_vmw_getparam_arg arg = {};
	arg.param = DRM_VMW_PARAM_3D;
	if (drmCommandWriteRead(fd, DRM_VMW_GET_PARAM, &arg, sizeof(arg)) != 0)
		return false;

	return arg.value == 0;
}

/* QEMU's virtio-gpu without virgl: Proxmox's "VirtIO-GPU" display, virtio-vga without gl=on
 * (#358). The kernel gives it a render node all the same, and Mesa's virgl driver refuses it. */
static bool is_virtio_gpu_without_3d(int fd)
{
	int has_3d = 0;
	struct drm_virtgpu_getparam arg = {};
	arg.param = VIRTGPU_PARAM_3D_FEATURES;
	arg.value = (uint64_t)(uintptr_t)&has_3d;
	if (drmIoctl(fd, DRM_IOCTL_VIRTGPU_GETPARAM, &arg) != 0)
		return false;

	return has_3d == 0;
}

/* The virtual GPUs whose render node may be unable to render, with the question that tells. */
static const std::map<std::string, bool (*)(int)> render_node_3d_checks = {
	{ "vmwgfx", is_vmwgfx_without_3d },
	{ "virtio_gpu", is_virtio_gpu_without_3d },
};

/*
 * A render node that cannot render. Mesa's gbm on it falls back to kms_swrast, whose dumb buffers a
 * render node cannot create, and every allocation failed. Such a PC draws in software on its KMS
 * card, as one with no render node does (open_kms_only_node).
 */
static bool is_render_node_without_3d(int fd, const std::string &drm_name)
{
	const auto check = render_node_3d_checks.find(drm_name);
	if (check == render_node_3d_checks.end())
		return false;

	return check->second(fd);
}

/*
 * Opens, in *out_gpu_fd, the last render node that can render among `allowed` (among all of them
 * when it is empty). Returns whether that GPU needs a separate display controller's KMS card.
 */
static bool open_render_gpu(const std::set<std::string> &allowed, UniqueFd *out_gpu_fd,
			    std::string *out_gpu_name)
{
	UniqueFd gpu_fd;
	bool separate_dc = false;
	std::string gpu_name;

	open_drm_dev(false, [&](int fd, bool is_kms, std::string drm_name) -> bool {
		if (separate_dc)
			return false;

		if (is_render_node_without_3d(fd, drm_name)) {
			drv_logi("%s has no 3D: software buffers on its KMS card\n", drm_name.c_str());
			return false;
		}

		if (!allowed.empty()) {
			char *name = drmGetRenderDeviceNameFromFd(fd);
			bool is_allowed = name && allowed.count(name);
			free(name);
			if (!is_allowed)
				return false;
		}

		for (const auto &name : separate_dc_gpu_list) {
			if (drm_name == std::string(name))
				separate_dc = true;
		}
		gpu_fd = UniqueFd(fd);
		gpu_name = drm_name;

		return true;
	});

	*out_gpu_fd = std::move(gpu_fd);
	*out_gpu_name = gpu_name;

	return separate_dc;
}

static bool is_separate_dc_gpu(UniqueFd *out_gpu_fd)
{
	const RenderNodeChoice choice = choose_render_nodes();
	std::string gpu_name;

	bool separate_dc = open_render_gpu(choice.nodes, out_gpu_fd, &gpu_name);
	/* The chosen node cannot render, or went away: any node, as without a choice. */
	if (!*out_gpu_fd && !choice.nodes.empty())
		separate_dc = open_render_gpu({}, out_gpu_fd, &gpu_name);

	drv_logi("Found GPU %s (%s node \"%s\")\n", gpu_name.c_str(), choice.reason,
		 join_render_nodes(choice.nodes).c_str());

	return separate_dc;
}

/*
 * The KMS card of a PC with no render node. With nomodeset (the "safe graphics" entry) the GPU
 * drivers do not load and simpledrm, on the firmware's framebuffer, is the only DRM device: every
 * allocation failed ("Unable to find or open DRM node") and SurfaceFlinger aborted on "output
 * buffer not gpu writeable" in a loop (#192, #209). Mesa's gbm on that card falls back to
 * kms_swrast, whose dumb buffers every process can map. Opening a card with no master makes this
 * process its master; the composer needs it, so it is dropped.
 */
static UniqueFd open_kms_only_node()
{
	UniqueFd kms_fd;

	open_drm_dev(true, [&](int fd, bool is_kms, std::string drm_name) -> bool {
		if (!is_kms || kms_fd)
			return false;

		kms_fd = UniqueFd(fd);
		drv_logi("No render node: software buffers on %s\n", drm_name.c_str());
		return true;
	});

	if (kms_fd)
		drmDropMaster(kms_fd.Get());

	return kms_fd;
}

/* A new file on the render node of the GPU behind fd. Empty when it has none. */
static UniqueFd open_render_node_of(int fd)
{
	char *name = drmGetRenderDeviceNameFromFd(fd);
	if (!name)
		return UniqueFd();

	UniqueFd node(open(name, O_RDWR | O_CLOEXEC));
	if (!node)
		drv_loge("Failed to open %s for CPU maps: %s", name, strerror(errno));
	free(name);
	return node;
}

/*
 * The allocator's buffers on AMD carry no DCC (#792). radeonsi gives every shared texture DCC and
 * keeps it on export unless the buffer is a scanout one (si_texture_get_handle drops it for those),
 * so the buffers apps render into and sample, such as Chrome's GPU canvas (GPU_SAMPLED_IMAGE |
 * GPU_COLOR_OUTPUT), went out compressed, described only by the BO metadata under
 * DRM_FORMAT_MOD_INVALID. Each process and each EGLImage or VkImage of the buffer keeps its own
 * fast clear state, and Raven/Picasso (GFX9 without DCC constant encoding) needs a fast clear
 * eliminate the other side never does: YouTube's ambient canvas in Chrome showed one magenta 8x8
 * block (one DCC key, 256 bytes) in every 32x32 tile, with radeonsi and with RADV. ChromeOS's
 * amdgpu backend leaves out every modifier with a DCC plane too. The flag only changes textures
 * this process creates, the allocator's, never an app's. A value set in AMD_DEBUG or
 * debug.mesa.amd.debug is kept.
 */
static void disable_amd_allocator_dcc()
{
	char property[PROPERTY_VALUE_MAX] = "";
	const char *current = getenv("AMD_DEBUG");
	if (!current && property_get("debug.mesa.amd.debug", property, "") > 0)
		current = property;

	std::string value = current && *current ? std::string(current) + ",nodcc" : "nodcc";
	setenv("AMD_DEBUG", value.c_str(), 1);
}

static std::shared_ptr<GbmMesaDriver> gbm_mesa_get_or_init_driver(struct driver *drv,
								  bool mapper_sphal)
{
	std::shared_ptr<GbmMesaDriver> gbm_mesa_drv;

	if (!drv->priv) {
		gbm_mesa_drv = std::make_unique<GbmMesaDriver>();

		bool look_for_kms = is_separate_dc_gpu(&gbm_mesa_drv->gpu_node_fd);

		if (look_for_kms && !mapper_sphal) {
			drv_logi("GPU require KMSRO entry, searching for separate KMS driver...\n");
			open_drm_dev(true, [&](int fd, bool is_kms, std::string drm_name) -> bool {
				if (!is_kms || gbm_mesa_drv->gbm_node_fd)
					return false;

				gbm_mesa_drv->gbm_node_fd = UniqueFd(fd);
				drv_logi("Found KMS dev %s\n", drm_name.c_str());
				return true;
			});
			/* cardX KMS node need this otherwise composer won't be able to configure
			 * KMS state */
			if (gbm_mesa_drv->gbm_node_fd)
				drmDropMaster(gbm_mesa_drv->gbm_node_fd.Get());
			else
				drv_loge(
				    "Unable to find/open /dev/card node with KMS capabilities.\n");
		} else if (gbm_mesa_drv->gpu_node_fd) {
			gbm_mesa_drv->gbm_node_fd = UniqueFd(dup(gbm_mesa_drv->gpu_node_fd.Get()));
		} else {
			gbm_mesa_drv->gbm_node_fd = open_kms_only_node();
			gbm_mesa_drv->is_software = static_cast<bool>(gbm_mesa_drv->gbm_node_fd);
		}

		if (!gbm_mesa_drv->gbm_node_fd) {
			drv_loge("Unable to find or open DRM node");
			return nullptr;
		}

#ifndef EMBEDDED_GBM_WRAPPER
		gbm_mesa_drv->dl_handle = dlopen(GBM_WRAPPER_NAME, RTLD_NOW);
		if (gbm_mesa_drv->dl_handle == nullptr) {
			drv_loge("%s", dlerror());
			drv_loge("Unable to open '%s' shared library", GBM_WRAPPER_NAME);
			return nullptr;
		}

		auto get_gbm_ops =
		    (struct gbm_ops * (*)(void)) dlsym(gbm_mesa_drv->dl_handle, GBM_GET_OPS_SYMBOL);
		if (get_gbm_ops == nullptr) {
			drv_loge("Unable to find '%s' symbol", GBM_GET_OPS_SYMBOL);
			return nullptr;
		}
#endif

		gbm_mesa_drv->wrapper = get_gbm_ops();
		if (gbm_mesa_drv->wrapper == nullptr) {
			drv_loge("Unable to get wrapper ops");
			return nullptr;
		}

		drmVersionPtr version = drmGetVersion(gbm_mesa_drv->gbm_node_fd.Get());
		if (version) {
			gbm_mesa_drv->is_i915 = std::string(version->name) == "i915";
			gbm_mesa_drv->is_nouveau = std::string(version->name) == "nouveau";
			gbm_mesa_drv->is_amdgpu = std::string(version->name) == "amdgpu";
			drmFreeVersion(version);
		}

		if (gbm_mesa_drv->is_i915)
			gbm_mesa_drv->map_node_fd = open_render_node_of(gbm_mesa_drv->gbm_node_fd.Get());

		/* Before Mesa's screen reads it. An app's mapper keeps the app's DCC. */
		if (gbm_mesa_drv->is_amdgpu && !mapper_sphal)
			disable_amd_allocator_dcc();

		gbm_mesa_drv->gbm_dev =
		    gbm_mesa_drv->wrapper->dev_create(gbm_mesa_drv->gbm_node_fd.Get());
		if (!gbm_mesa_drv->gbm_dev) {
			drv_loge("Unable to create gbm_mesa driver");
			return nullptr;
		}

		auto priv = new GbmMesaDriverPriv();
		priv->gbm_mesa_drv = gbm_mesa_drv;
		drv->priv = priv;
	} else {
		gbm_mesa_drv = ((GbmMesaDriverPriv *)drv->priv)->gbm_mesa_drv;
	}

	return gbm_mesa_drv;
}

void gbm_mesa_driver_close(struct driver *drv)
{
	if (drv->priv) {
		delete (GbmMesaDriverPriv *)(drv->priv);
		drv->priv = nullptr;
	}
}

struct GbmMesaBoPriv {
	~GbmMesaBoPriv()
	{
		if (gbm_bo) {
			auto wr = drv->wrapper;
			wr->free(gbm_bo);
		}
	}

	std::shared_ptr<GbmMesaDriver> drv;
	UniqueFd fds[DRV_MAX_PLANES];
	struct gbm_bo *gbm_bo = nullptr;
	/* The size gbm_bo was imported with: a 1D buffer becomes a 4096 wide R8 texture, and a map
	 * has to stay inside it. */
	int gbm_width = 0;
	int gbm_height = 0;
	/* The pitch gbm_bo was imported with, the one every caller walks a CPU map with. */
	uint32_t gbm_stride = 0;
	/* The bytes of a row of the imported texture: what a map with another pitch copies. */
	uint32_t gbm_row_bytes = 0;
	/* Imported as a 4096 byte wide R8 texture (YUV, BLOB): see get_transfer_flags(). */
	bool is_byte_layout = false;
	/* The pitch mismatch is told once per buffer, not on every lock. */
	bool stride_mismatch_logged = false;
};

static bool unmask64(uint64_t *value, uint64_t mask)
{
	if ((*value & mask) != 0) {
		*value &= ~mask;
		return true;
	}
	return false;
}

static const uint32_t supported_formats[] = {
	DRM_FORMAT_ARGB8888,	   DRM_FORMAT_XRGB8888, DRM_FORMAT_ABGR8888, DRM_FORMAT_XBGR8888,
	DRM_FORMAT_RGB565,	   DRM_FORMAT_BGR888,	DRM_FORMAT_NV12,     DRM_FORMAT_YVU420,
	DRM_FORMAT_YVU420_ANDROID, DRM_FORMAT_R8,	DRM_FORMAT_P010,
};

static bool is_format_supported(uint32_t format)
{
	return std::find(std::begin(supported_formats), std::end(supported_formats), format) !=
	       std::end(supported_formats);
}

/*
 * Intel's media engine (iHD) writes decoded NV12 tiled whatever the buffer's modifier says: into a
 * linear buffer the picture came out as stripes with seams every 512 pixels (#62), or as a green
 * frame (#215). On i915 a decoder's NV12 is a tiled R8 texture as wide as the pitch, the chroma plane
 * starting at a tile row (32 lines), and the modifier tells every reader (iHD, Mesa, the display) the
 * same layout. The tiling is Y up to Tiger Lake and Tile4 from Meteor Lake on, where Mesa refuses Y-tiled: both have 128 byte by 32 line tiles, so the layout below holds for both.
 * Only the decoder buffers for the screen are tiled (BO_USE_SCANOUT, from HW_COMPOSER: a SurfaceView's
 * buffer queue, and the buffers the Codec2 HAL decodes into). An app's buffers (a SurfaceTexture, an
 * ImageReader, ByteBuffers) are linear, the layout every reader takes; the Codec2 HAL decodes their
 * frames into a tiled buffer of its own and the video processor copies them across (#125). A tiled
 * buffer the CPU maps (#281) is imported as the R8 texture it is, and Mesa's map detiles it into rows
 * of the same pitch, so the planes sit where the layout says.
 */
static const uint64_t kDecoderTilings[] = { I915_FORMAT_MOD_4_TILED, I915_FORMAT_MOD_Y_TILED };

/* P010 (HEVC Main 10) is the same layout with two bytes a sample: rows as wide in bytes as twice the
 * picture, planes at the same tile rows. */
static bool is_ytiled_decoder_format(const GbmMesaDriver &drv, uint32_t format, uint64_t use_flags)
{
	return drv.is_i915 && (format == DRM_FORMAT_NV12 || format == DRM_FORMAT_P010) &&
	       (use_flags & BO_USE_HW_VIDEO_DECODER) && (use_flags & BO_USE_SCANOUT) &&
	       !(use_flags & BO_USE_HW_VIDEO_ENCODER);
}

static int alloc_tiled_r8(const std::shared_ptr<GbmMesaDriver> &drv, struct alloc_args *args)
{
	/* The tiling that worked the last time goes first, then the others in order of preference. */
	const uint64_t known = drv->decoder_tiling.load();
	std::vector<uint64_t> tilings;
	if (known != 0)
		tilings.push_back(known);
	for (uint64_t tiling : kDecoderTilings) {
		if (tiling != known)
			tilings.push_back(tiling);
	}

	int err = -EINVAL;
	for (uint64_t modifier : tilings) {
		args->use_modifier = true;
		args->modifier = modifier;
		err = drv->wrapper->alloc(args);
		if (err)
			continue;
		if (args->out_modifier == modifier) {
			drv->decoder_tiling.store(modifier);
			return 0;
		}
		close(args->out_fd);
		err = -EINVAL;
	}
	return err;
}

static int create_tiled_nv12(const std::shared_ptr<GbmMesaDriver> &drv, struct bo *bo,
			     uint32_t width, uint32_t height, uint32_t format)
{
	const uint32_t luma_rows = ALIGN(height, 32);
	const uint32_t chroma_rows = ALIGN(DIV_ROUND_UP(height, 2), 32);
	const uint32_t luma_bytes = width * drv_bytes_per_pixel_from_format(format, 0);
	struct alloc_args args = {
		.gbm = drv->gbm_dev,
		.width = ALIGN(luma_bytes, 128),
		.height = luma_rows + chroma_rows,
		.drm_format = DRM_FORMAT_R8,
	};
	int err = alloc_tiled_r8(drv, &args);
	if (err)
		return err;

	const uint32_t stride = args.out_stride;
	bo->meta.num_planes = 2;
	bo->meta.strides[0] = bo->meta.strides[1] = stride;
	bo->meta.offsets[0] = 0;
	bo->meta.sizes[0] = stride * luma_rows;
	bo->meta.offsets[1] = bo->meta.sizes[0];
	bo->meta.sizes[1] = stride * chroma_rows;
	bo->meta.total_size = bo->meta.sizes[0] + bo->meta.sizes[1];
	bo->meta.format_modifier = args.out_modifier;

	auto priv = new GbmMesaBoPriv();
	bo->inode = drv_get_inode(args.out_fd);
	priv->fds[0] = UniqueFd(args.out_fd);
	priv->fds[1] = UniqueFd(dup(args.out_fd));
	bo->priv = priv;
	priv->drv = drv;

	drv_logv("Allocate buffer: %s %dx%d tiled (modifier 0x%" PRIx64 "), stride %d, total_size: %zu",
		 format == DRM_FORMAT_P010 ? "P010" : "NV12", width, height, args.out_modifier, stride,
		 bo->meta.total_size);
	return 0;
}

/*
 * softpipe maps an imported buffer with a pitch of its own, the row rounded up to 64 bytes, and
 * ignores the buffer's (Mesa's dri_sw winsys). Dumb buffers are packed: a 1366 pixel row is 5464
 * bytes and softpipe reads 5504, so the picture would slant. Rows of a multiple of 64 bytes keep
 * both the same.
 */
static uint32_t align_width_for_softpipe(uint32_t format, uint32_t width)
{
	const uint32_t cpp = drv_bytes_per_pixel_from_format(format, 0);
	if (cpp == 0 || 64 % cpp != 0)
		return width;
	return ALIGN(width, 64 / cpp);
}

/*
 * amdgpu's cursor plane takes a buffer whose width is its pitch in pixels: 64, 128 or 256
 * (amdgpu_dm_plane_validate / dm_check_cursor_fb: fb->width == pitch). Mesa imports the pointer at
 * Android's size and computes the linear pitch itself, ALIGN(width, 256 / bytes per pixel) = 64
 * pixels (addrlib gfx10 pitchAlign). GFX10 (RX 5000) refuses to import a buffer with another pitch
 * (ac_surface_override_offset_stride, require_equal_pitch), so the buffer is as wide as that
 * pitch and keeps the pointer's height, instead of the plane's 256x256 (#282). A pointer whose
 * aligned width the plane does not take (129 to 192 pixels, or over the plane) keeps its size and
 * is drawn by the GPU.
 */
static bool get_amdgpu_cursor_size(uint64_t cursor_width, uint64_t cursor_height, uint32_t *width,
				   uint32_t *height)
{
	const uint32_t pitch = ALIGN(*width, 64);
	const bool isPlaneWidth = pitch == 64 || pitch == 128 || pitch == 256;
	if (!isPlaneWidth || pitch > cursor_width || *height > cursor_height)
		return false;

	*width = pitch;
	return true;
}

/*
 * The largest cursor plane on which an amdgpu pointer is the plane's square. A display engine
 * before DCN (DCE 6 to 12: GCN 1 to Vega, the Radeon R5, RX 400 and RX 500) has no cursor pitch:
 * the display core programs only CUR_SIZE and the address (dce_ipp_cursor_set_attributes), and
 * the hardware draws a pointer that is not as tall as the plane squashed to half its height,
 * with its hotspot off, though amdgpu accepts any height. It showed as garbage around the pointer
 * on DCE 8.3 (#279) and as a pointer cut in half on an RX 570, DCE 11.2 (#504); Polaris 11 does
 * the same under X (xorg/xserver#1922). amdgpu's X driver, Mutter and KWin always give it the
 * plane's square. Every DCE reports 64 or 128 pixels and Mesa on its GPUs (GFX6 to 9) takes a
 * linear buffer wider than its own pitch; DCN reports 256, or 64 on DCN 3.2 and 4 (RX 7000 and
 * 9000), where the square of 64 keeps Mesa's pitch.
 */
static constexpr uint64_t kAmdgpuSquareCursorMax = 128;

/*
 * The mouse pointer's buffer as big as the cursor plane takes (DRM_CAP_CURSOR_WIDTH and _HEIGHT),
 * as minigbm's i915, xe and virtgpu backends do: Android draws the pointer in the top left corner
 * and the composer shows the whole buffer (its stride and size) on the plane. nouveau's cursor
 * plane takes only a square of 32 or 64 pixels: the pointer at its own size failed the composer's
 * test on every frame, and the GPU redrew the whole screen on every move of the mouse (#229). A
 * pointer larger than the plane keeps its size and is drawn by the GPU. Only on nouveau and amdgpu
 * for now: the other drivers keep their tested path. amdgpu's cursor plane shows the buffer at its
 * stride, so the padding showed as noise beside the pointer on a Radeon R5 (#279): the buffer is
 * cleared, and sized by get_amdgpu_cursor_size on a cursor plane larger than
 * kAmdgpuSquareCursorMax.
 *
 * The allocator and the mapper both ask here, with the size Android asked for, and get the same
 * answer: the process that draws the pointer must map the whole square. nouveau maps a buffer in
 * video memory through a copy with rows as wide as the mapped area, while the pointer is drawn
 * with the square's stride. Mapped at the pointer's own size, the rows of the drawing landed out
 * of place, only the top of the pointer showed, and the writes ran past the end of the copy, into
 * whatever memory followed it (#237).
 */
static bool get_cursor_plane_size(const GbmMesaDriver &drv, uint64_t use_flags, uint32_t *width,
				   uint32_t *height)
{
	if (!(drv.is_nouveau || drv.is_amdgpu) || !(use_flags & BO_USE_CURSOR))
		return false;

	uint64_t cursor_width = 0;
	uint64_t cursor_height = 0;
	int fd = drv.gbm_node_fd.Get();
	if (drmGetCap(fd, DRM_CAP_CURSOR_WIDTH, &cursor_width) ||
	    drmGetCap(fd, DRM_CAP_CURSOR_HEIGHT, &cursor_height))
		return false;

	if (*width > cursor_width || *height > cursor_height)
		return false;

	if (drv.is_amdgpu && cursor_width > kAmdgpuSquareCursorMax)
		return get_amdgpu_cursor_size(cursor_width, cursor_height, width, height);

	*width = cursor_width;
	*height = cursor_height;
	return true;
}

int gbm_mesa_bo_create2(struct bo *bo, uint32_t width, uint32_t height, uint32_t format,
			uint64_t use_flags, bool test_only)
{
	uint64_t use_flags_copy = use_flags;

	/* Check if format is supported */
	if (!is_format_supported(format)) {
		char format_str[5] = { 0 };
		memcpy(format_str, &format, 4);
		drv_loge("Format %s is not supported", format_str);
		return -EINVAL;
	}

	/* For some ARM SOCs, if no more free CMA available, buffer can be allocated in VRAM but HWC
	 * won't be able to display it directly, using GPU for compositing */
	bool scanout_strong = false;
	bool bo_layout_ready = false;
	uint32_t size_align = 1;
	int err = 0;

	auto drv = gbm_mesa_get_or_init_driver(bo->drv, false);
	if (drv == nullptr) {
		drv_loge("Failed to init gbm driver");
		return -EINVAL;
	}

	auto wr = drv->wrapper;

	if (!test_only && is_ytiled_decoder_format(*drv, format, use_flags)) {
		err = create_tiled_nv12(drv, bo, width, height, format);
		if (err == 0)
			return 0;
		drv_logi("Tiled %s %dx%d not allocated (%d), allocating it linear",
			 format == DRM_FORMAT_P010 ? "P010" : "NV12", width, height, err);
	}

	bool sw_mask = unmask64(&use_flags, BO_USE_SW_MASK);
	/* A client target with screens on two GPUs (gbm_mesa_resolve_format_and_use_flags). */
	bool linear = unmask64(&use_flags, BO_USE_LINEAR);

	/* The mouse pointer's buffer as big as nouveau's cursor plane takes (#229). */
	bool cursor = get_cursor_plane_size(*drv, use_flags, &width, &height);

	struct alloc_args alloc_args = {
		.gbm = drv->gbm_dev,
		.width = width,
		.height = height,
		.drm_format = wr->get_gbm_format(format) ? format : 0,
		.use_scanout = unmask64(&use_flags, BO_USE_SCANOUT | BO_USE_CURSOR),
		/* Cursor planes scan out linear buffers only. */
		.force_linear = sw_mask || cursor || linear,
		/* Android draws the pointer in the top left corner only: the rest of the plane's
		 * square is shown too and must be transparent, not what was left in video memory. */
		.clear = cursor,
	};

	/* Alignment for RPI4 CSI camera. Since we do not care about other cameras, keep this
	 * globally for now.
	 * TODO: Create/use constraints table for camera/codecs */
	const bool camera = unmask64(&use_flags, BO_USE_CAMERA_READ | BO_USE_CAMERA_WRITE);
	if (camera) {
		scanout_strong = true;
		alloc_args.use_scanout = true;
		alloc_args.width = ALIGN(alloc_args.width, 32);
		size_align = 4096;
	}

	/* hwcodecs with c2.ffmpeg's vaapi drm */
	if (unmask64(&use_flags, BO_USE_HW_VIDEO_DECODER | BO_USE_HW_VIDEO_ENCODER)) {
		scanout_strong = false;
		alloc_args.force_linear = true;
		alloc_args.use_scanout = true;
		alloc_args.width = ALIGN(alloc_args.width, 32);
	}

	if (drv->is_software && alloc_args.drm_format != 0)
		alloc_args.width = align_width_for_softpipe(format, alloc_args.width);

	if (alloc_args.drm_format == 0) {
		/* AMD GPUs from GFX9 on (radeonsi) import a linear plane only when its pitch is a multiple
		 * of 256 bytes, and YV12's chroma stride is half the luma stride: a 1280 pixel wide video
		 * frame had a 640 byte chroma stride, SurfaceFlinger could not make a texture of it and
		 * aborted. A luma stride that is a multiple of 512 keeps YV12's layout and suits every GPU,
		 * as minigbm's amdgpu backend does it. */
		if (format == DRM_FORMAT_YVU420_ANDROID)
			alloc_args.width = ALIGN(alloc_args.width, 512);
		/* NV12 (camera preview, flexible YUV) has the same problem: the interleaved UV
		 * plane has the luma stride, so a 640 pixel wide frame had a 640 byte pitch on both
		 * planes and radeonsi could not import it as an EGLImage ("Could not create EGL
		 * image", SurfaceFlinger abort). A multiple of 256 bytes fixes both pitches and
		 * keeps the UV plane offset (stride * height) aligned. */
		/* A camera writes NV12 with its own pitch, by DMA, with the chroma plane right after
		 * the luma rows: Intel's IPU3 ImgU (ipu3-imgu) with lines of ALIGN(width, 64) bytes. Its
		 * frames went into a 256 byte pitch (1792 bytes for 1600 pixels, 768 for 640) and came
		 * out as slanted stripes (#466). On an Intel GPU, which takes a 64 byte pitch (Mesa,
		 * the display), a camera buffer gets the camera's pitch. */
		if (format == DRM_FORMAT_NV12 && camera && drv->is_i915)
			alloc_args.width = ALIGN(alloc_args.width, 64);
		else if (format == DRM_FORMAT_NV12)
			alloc_args.width = ALIGN(alloc_args.width, 256);
		/* P010 is NV12 with two bytes a sample (and a pitch of twice the width): the same
		 * 256 byte pitch is 128 pixels. HEVC Main 10 decodes into it. */
		if (format == DRM_FORMAT_P010)
			alloc_args.width = ALIGN(alloc_args.width, 128);
		/* Always use linear for spoofed format allocations. */
		/* The stride is the first plane's, in bytes: P010 has two a pixel. */
		drv_bo_from_format(bo, alloc_args.width * drv_bytes_per_pixel_from_format(format, 0),
				   1, alloc_args.height, format);
		bo_layout_ready = true;
		bo->meta.total_size = ALIGN(bo->meta.total_size, size_align);
		alloc_args.drm_format = DRM_FORMAT_R8;
		alloc_args.width = bo->meta.total_size;
		alloc_args.height = 1;
		alloc_args.force_linear = true;

		drv_logv("Unable to allocate 0x%08x format, allocate as 1D buffer", format);
	}

	if (alloc_args.drm_format == DRM_FORMAT_R8 && alloc_args.height == 1) {
		/* Some mesa drivers may not support 1D allocations.
		 * Use 2D texture with 4096 width instead.
		 */
		alloc_args.height = DIV_ROUND_UP(alloc_args.width, 4096);
		alloc_args.width = 4096;
		drv_logv("Allocate 1D buffer as %dx%d R8 2D texture", alloc_args.width,
			 alloc_args.height);
	}

	/* GBM API will always return a buffer that can be used by the GPU */
	unmask64(&use_flags, BO_USE_CURSOR | BO_USE_TEXTURE | BO_USE_RENDERING);

	if (use_flags != 0) {
		char use_str[128] = { 0 };
		drv_use_flags_to_string(use_flags, use_str, sizeof(use_str));
		drv_loge("Unsupported use flags: %s", use_str);
		return -EINVAL;
	}

	if (test_only)
		return 0;

	err = wr->alloc(&alloc_args);

	if (err && !scanout_strong) {
		drv_loge("Failed to allocate for scanout, trying non-scanout");
		alloc_args.use_scanout = false;
		err = wr->alloc(&alloc_args);
	}

	if (err) {
		drv_loge("Failed to allocate buffer");
		return err;
	}

	if (!bo_layout_ready)
		drv_bo_from_format(bo, alloc_args.out_stride, 1, alloc_args.height, format);

	char use_str[128];
	use_str[0] = 0;

	drv_use_flags_to_string(use_flags_copy, use_str, sizeof(use_str));
	char format_str[5] = { 0 };
	memcpy(format_str, &format, 4);

	drv_logv("Allocate buffer: %s %dx%d, stride %d, total_size: %llu, use: %s", format_str,
		 width, height, alloc_args.out_stride, bo->meta.total_size, use_str);

	auto priv = new GbmMesaBoPriv();
	bo->inode = drv_get_inode(alloc_args.out_fd);
	/* Each plane closes its own descriptor: the same one in all of them would be closed as many
	 * times, taking what another thread had just opened with that number. */
	priv->fds[0] = UniqueFd(alloc_args.out_fd);
	for (size_t plane = 1; plane < bo->meta.num_planes; plane++) {
		priv->fds[plane] = UniqueFd(dup(alloc_args.out_fd));
	}

	bo->meta.format_modifier = alloc_args.out_modifier;

	bo->priv = priv;
	priv->drv = drv;

	return 0;
}

int gbm_mesa_bo_import(struct bo *bo, struct drv_import_fd_data *data)
{
	if (bo->priv) {
		drv_loge("%s bo isn't empty", __func__);
		return -EINVAL;
	}
	auto priv = new GbmMesaBoPriv();
	for (size_t plane = 0; plane < bo->meta.num_planes; plane++) {
		priv->fds[plane] = UniqueFd(dup(data->fds[plane]));
	}

	bo->priv = priv;

	/* Defer GBM import to gbm_mesa_bo_map */
	return 0;
}

/* A decoder's NV12 or P010 made by create_tiled_nv12(): two planes of one tiled R8 texture. */
static bool is_tiled_decoder_bo(const struct bo *bo)
{
	const bool is_decoder_format =
		bo->meta.format == DRM_FORMAT_NV12 || bo->meta.format == DRM_FORMAT_P010;
	const bool is_tiled = bo->meta.format_modifier == I915_FORMAT_MOD_Y_TILED ||
			      bo->meta.format_modifier == I915_FORMAT_MOD_4_TILED;
	return is_decoder_format && is_tiled && bo->meta.strides[0] != 0;
}

static int gbm_mesa_gbm_bo_import(struct bo *bo)
{
	auto priv = (GbmMesaBoPriv *)bo->priv;

	auto drv = gbm_mesa_get_or_init_driver(bo->drv, true);
	auto wr = drv->wrapper;

	uint32_t s_format = bo->meta.format;
	int s_height = bo->meta.height;
	int s_width = bo->meta.width;
	int s_stride = bo->meta.strides[0];
	if (is_tiled_decoder_bo(bo)) {
		/* The R8 texture create_tiled_nv12() allocated, as wide as its pitch: imported as a 1D
		 * buffer of 4096 bytes a row, Mesa detiled it with the wrong pitch (#281). */
		s_width = s_stride;
		s_height = bo->meta.total_size / s_stride;
		s_format = DRM_FORMAT_R8;
	} else if (wr->get_gbm_format(s_format) == 0) {
		s_width = bo->meta.total_size;
		s_height = 1;
		s_format = DRM_FORMAT_R8;
	}

	if (s_format == DRM_FORMAT_R8 && s_height == 1) {
		/* Some mesa drivers(lima) may not support large 1D buffers.
		 * Use 2D texture (width=4096) instead.
		 */
		s_height = DIV_ROUND_UP(s_width, 4096);
		s_width = s_stride = 4096;
		priv->is_byte_layout = true;
	}

	/* A pointer's buffer is mapped whole, as it was allocated. */
	uint32_t cursor_width = s_width;
	uint32_t cursor_height = s_height;
	if (get_cursor_plane_size(*drv, bo->meta.use_flags, &cursor_width, &cursor_height)) {
		s_width = cursor_width;
		s_height = cursor_height;
	}

	priv->drv = drv;
	priv->gbm_width = s_width;
	priv->gbm_height = s_height;
	priv->gbm_stride = s_stride;
	priv->gbm_row_bytes = s_width * drv_bytes_per_pixel_from_format(s_format, 0);
	int fd = priv->fds[0].Get();
	priv->gbm_bo = wr->import(drv->gbm_dev, fd, s_width, s_height, s_stride,
				  bo->meta.format_modifier, s_format);

	if (!priv->gbm_bo) {
		drv_loge("Failed to import buffer: %dx%d fd(%d), s_format(0x%x), "
			 "modifier(0x%" PRIx64 "), stride(%d), into GBM",
			 s_width, s_height, fd, s_format, bo->meta.format_modifier, s_stride);
		return -EINVAL;
	}

	return 0;
}

int gbm_mesa_bo_destroy(struct bo *bo)
{
	if (bo->priv) {
		delete (GbmMesaBoPriv *)(bo->priv);
		bo->priv = nullptr;
	}
	return 0;
}

int gbm_mesa_bo_get_plane_fd(struct bo *bo, size_t plane)
{
	return dup(((GbmMesaBoPriv *)bo->priv)->fds[plane].Get());
}

/*
 * The transfer a lock asks Mesa for. A read of a buffer in video or write-combined memory goes
 * through a copy: radeonsi makes a staging texture, blits the buffer into it and waits, and when
 * the map also writes it blits the copy back at unmap. Every lock asked for both, so the camera
 * HAL, which only writes its frames, paid two GPU blits and a wait on every frame, 30 a second
 * (#351). A lock now gets only what it asked for.
 *
 * Only the 4096 byte wide R8 layout of YUV and BLOB buffers. An RGB buffer keeps the read and
 * write map it always had: a driver that maps a write directly but a read through a copy (iris on
 * a write-combined buffer) would give the same buffer other pitches from one lock to the next.
 */
static uint32_t get_transfer_flags(const GbmMesaBoPriv &priv, uint32_t map_flags)
{
	if (!priv.is_byte_layout)
		return GBM_BO_TRANSFER_READ | GBM_BO_TRANSFER_WRITE;

	uint32_t flags = 0;
	if (map_flags & BO_MAP_READ)
		flags |= GBM_BO_TRANSFER_READ;
	if (map_flags & BO_MAP_WRITE)
		flags |= GBM_BO_TRANSFER_WRITE;
	return flags;
}

/*
 * A CPU map as the caller walks it. Gralloc hands out one stride per buffer, fixed when it is
 * allocated: the pixel stride and the plane layout are both the buffer's pitch (bo->meta.strides),
 * the one gbm_bo is imported with. Mesa may map through a copy with a pitch of its own: nouveau
 * maps a buffer in video memory through a staging copy with rows as wide as the texture, 6720
 * bytes for 1680 pixels of a buffer with 6912 byte rows. The software video encoder walked that
 * copy with 6912 bytes a row and the screen recording came out with diagonal streaks (#340). When
 * the pitches differ the caller gets rows laid out with the buffer's pitch, copied from Mesa's map
 * and copied back at unmap when the lock writes. A map whose pitch is the buffer's is handed out
 * as it is.
 */
struct GbmMesaMapping {
	void *map_data = nullptr;
	/* Only when Mesa's pitch is not the buffer's: Mesa's map and the copy the caller gets. */
	uint8_t *mesa_addr = nullptr;
	uint32_t mesa_stride = 0;
	uint8_t *rows = nullptr;
	size_t rows_size = 0;
	bool write_back = false;
	/* A map of the buffer's own pages (map_i915_direct()), not Mesa's: munmap()ed at unmap. */
	void *direct_addr = nullptr;
	size_t direct_size = 0;
	/* The DMA_BUF_SYNC_* access to end at unmap (write-back maps), 0 for write-combined ones. */
	uint64_t sync_flags = 0;
};

static void copy_rows(uint8_t *dst, uint32_t dst_stride, const uint8_t *src, uint32_t src_stride,
		      uint32_t rows, uint32_t row_bytes)
{
	for (uint32_t row = 0; row < rows; row++)
		memcpy(dst + (size_t)row * dst_stride, src + (size_t)row * src_stride, row_bytes);
}

static uint32_t get_row_bytes(const GbmMesaBoPriv &priv, uint32_t mesa_stride)
{
	return std::min({ priv.gbm_row_bytes, priv.gbm_stride, mesa_stride });
}

static void *map_with_buffer_stride(const GbmMesaBoPriv &priv, struct vma *vma,
				    GbmMesaMapping *mapping, uint32_t transfer_flags)
{
	const size_t rows_size = std::max(vma->length, (size_t)priv.gbm_stride * priv.gbm_height);
	void *rows = mmap(nullptr, rows_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
			  -1, 0);
	if (rows == MAP_FAILED) {
		drv_loge("Failed to allocate %zu bytes for a map with the buffer's pitch", rows_size);
		return MAP_FAILED;
	}

	mapping->rows = (uint8_t *)rows;
	mapping->rows_size = rows_size;
	mapping->write_back = transfer_flags & GBM_BO_TRANSFER_WRITE;
	if (transfer_flags & GBM_BO_TRANSFER_READ)
		copy_rows(mapping->rows, priv.gbm_stride, mapping->mesa_addr, mapping->mesa_stride,
			  priv.gbm_height, get_row_bytes(priv, mapping->mesa_stride));
	return rows;
}

/* Waits for the GPU, moves the object to the domain the map works in and maps it. */
static void *map_i915_handle(int fd, uint32_t handle, bool is_cached, struct bo *bo,
			     uint32_t map_flags, GbmMesaMapping *mapping)
{
	auto priv = (GbmMesaBoPriv *)bo->priv;
	const bool is_read = map_flags & BO_MAP_READ;
	const bool is_write = map_flags & BO_MAP_WRITE;
	const bool is_encoder_input = bo->meta.use_flags & BO_USE_HW_VIDEO_ENCODER;
	if (!is_cached && is_read && !is_encoder_input)
		return nullptr;

	/* A write-back map syncs through the dma-buf, which also waits for other devices' fences;
	 * a write-combined one moves the object to the WC domain, without the CPU cache flushes of
	 * the dma-buf's CPU domain. */
	struct dma_buf_sync sync = {
		.flags = (is_read ? DMA_BUF_SYNC_READ : 0u) | (is_write ? DMA_BUF_SYNC_WRITE : 0u),
	};
	struct dma_buf_sync start = { .flags = sync.flags | DMA_BUF_SYNC_START };
	struct drm_i915_gem_set_domain domain = {
		.handle = handle,
		.read_domains = I915_GEM_DOMAIN_WC,
		.write_domain = is_write ? I915_GEM_DOMAIN_WC : 0u,
	};
	const int sync_fd = priv->fds[0].Get();
	const bool is_synced = is_cached ? drmIoctl(sync_fd, DMA_BUF_IOCTL_SYNC, &start) == 0
					 : drmIoctl(fd, DRM_IOCTL_I915_GEM_SET_DOMAIN, &domain) == 0;
	if (!is_synced)
		return nullptr;

	struct drm_i915_gem_mmap_offset offset = {
		.handle = handle,
		.flags = static_cast<__u64>(is_cached ? I915_MMAP_OFFSET_WB : I915_MMAP_OFFSET_WC),
	};
	void *addr = MAP_FAILED;
	if (drmIoctl(fd, DRM_IOCTL_I915_GEM_MMAP_OFFSET, &offset) == 0)
		addr = mmap(nullptr, bo->meta.total_size, drv_get_prot(map_flags), MAP_SHARED, fd,
			    offset.offset);

	if (addr == MAP_FAILED) {
		struct dma_buf_sync end = { .flags = sync.flags | DMA_BUF_SYNC_END };
		if (is_cached)
			drmIoctl(sync_fd, DMA_BUF_IOCTL_SYNC, &end);
		return nullptr;
	}

	mapping->direct_addr = addr;
	mapping->direct_size = bo->meta.total_size;
	mapping->sync_flags = is_cached ? sync.flags : 0;
	return addr;
}

/*
 * A CPU map of an i915 buffer straight on its pages, the way minigbm's i915 backend maps, instead
 * of through Mesa. iris maps a buffer it imported (every buffer of another process) through a
 * staging copy: it does not know how the exporter caches it, so the import gets IRIS_MMAP_NONE
 * (iris_bo_import_dmabuf), and the copy is written back into the buffer only at unmap, by a blit
 * nobody waits for. Codec2 keeps an encoder's input mapped until after the component has the frame
 * (MediaCodec drops the buffer after queueInputBuffer), so the hardware H.264 encoder sometimes
 * read a buffer the blit had not filled yet: green frames in Messenger video calls (#558).
 *
 * The kernel says how the GPU reads the object (I915_GEM_GET_CACHING). Through the LLC (cached,
 * the default on LLC parts): a write-back map is coherent with it and fast to read. Uncached (no
 * LLC, or once displayed): a write-combined map, whose writes reach memory by the next locked
 * instruction. Reading write-combined memory is slow, so a lock that reads an uncached buffer stays
 * on Mesa's path, except an encoder's input, which the CPU fills and the encoder reads.
 *
 * Linear buffers only: Mesa detiles a tiled one. NULL when the buffer cannot be mapped this way (no
 * i915, discrete memory, which takes only fixed maps), and Mesa's path is taken.
 */
static void *map_i915_direct(GbmMesaDriver &drv, struct bo *bo, struct vma *vma,
			     uint32_t map_flags, GbmMesaMapping *mapping)
{
	auto priv = (GbmMesaBoPriv *)bo->priv;
	const bool is_linear = bo->meta.format_modifier == DRM_FORMAT_MOD_LINEAR ||
			       bo->meta.format_modifier == DRM_FORMAT_MOD_INVALID;
	if (!drv.map_node_fd || !is_linear || !priv->fds[0])
		return nullptr;

	const int fd = drv.map_node_fd.Get();
	std::lock_guard<std::mutex> lock(drv.map_lock);
	uint32_t handle = 0;
	if (drmPrimeFDToHandle(fd, priv->fds[0].Get(), &handle) != 0)
		return nullptr;

	void *addr = nullptr;
	struct drm_i915_gem_caching caching = { .handle = handle };
	if (drmIoctl(fd, DRM_IOCTL_I915_GEM_GET_CACHING, &caching) == 0)
		addr = map_i915_handle(fd, handle, caching.caching == I915_CACHING_CACHED, bo, map_flags,
				       mapping);

	/* The map holds the object: the handle is not needed past this point. */
	struct drm_gem_close close_arg = { .handle = handle };
	drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close_arg);
	if (!addr)
		return nullptr;

	vma->length = bo->meta.total_size;
	return addr;
}

static void unmap_i915_direct(struct bo *bo, GbmMesaMapping *mapping)
{
	auto priv = (GbmMesaBoPriv *)bo->priv;
	if (mapping->sync_flags) {
		struct dma_buf_sync sync = { .flags = mapping->sync_flags | DMA_BUF_SYNC_END };
		drmIoctl(priv->fds[0].Get(), DMA_BUF_IOCTL_SYNC, &sync);
	}
	/* Write-combined stores are in memory before the GPU is told to read. */
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	munmap(mapping->direct_addr, mapping->direct_size);
}

void *gbm_mesa_bo_map(struct bo *bo, struct vma *vma, uint32_t map_flags)
{
	if (!(bo->meta.use_flags & BO_USE_SW_MASK)) {
		drv_loge("Can't map buffer without BO_USE_SW_MASK");
		return MAP_FAILED;
	}

	auto priv = (GbmMesaBoPriv *)bo->priv;
	auto drv = gbm_mesa_get_or_init_driver(bo->drv, true);
	if (drv == nullptr)
		return MAP_FAILED;

	auto direct = std::make_unique<GbmMesaMapping>();
	void *direct_addr = map_i915_direct(*drv, bo, vma, map_flags, direct.get());
	if (direct_addr) {
		vma->priv = direct.release();
		return direct_addr;
	}

	if (!priv->gbm_bo) {
		if (gbm_mesa_gbm_bo_import(bo) != 0)
			return MAP_FAILED;
	}

	auto wr = drv->wrapper;

	vma->length = bo->meta.total_size;

	void *buf = MAP_FAILED;
	void *map_data = nullptr;
	const uint32_t transfer_flags = get_transfer_flags(*priv, map_flags);

	/* Map the texture as it was imported: a YV12 or BLOB buffer is a 4096 wide R8 texture, and
	 * a total_size x 1 region falls outside it, so Mesa refused the map. */
	uint32_t mapped_stride = 0;
	wr->map(priv->gbm_bo, priv->gbm_width, priv->gbm_height, transfer_flags, &buf, &map_data,
		&mapped_stride);
	if (buf == MAP_FAILED)
		return MAP_FAILED;

	auto mapping = new GbmMesaMapping();
	mapping->map_data = map_data;
	vma->priv = mapping;

	/* softpipe on kms_swrast maps the dumb buffer itself and only reports a pitch of its own
	 * (align_width_for_softpipe): its rows are the buffer's. */
	if (mapped_stride == priv->gbm_stride || mapped_stride == 0 || drv->is_software)
		return buf;

	/* Compared with the pitch of the texture as imported: a YUV buffer of 1280 byte rows is
	 * a 4096 byte wide R8 texture, and its map's 4096 is right (18.8k lines a call, #351). */
	if (!priv->stride_mismatch_logged) {
		priv->stride_mismatch_logged = true;
		drv_logi("The map has a pitch of %u bytes, the buffer's is %u: its rows are copied",
			 mapped_stride, priv->gbm_stride);
	}

	mapping->mesa_addr = (uint8_t *)buf;
	mapping->mesa_stride = mapped_stride;
	void *rows = map_with_buffer_stride(*priv, vma, mapping, transfer_flags);
	if (rows == MAP_FAILED) {
		wr->unmap(priv->gbm_bo, map_data);
		delete mapping;
		vma->priv = nullptr;
	}
	return rows;
}

int gbm_mesa_bo_unmap(struct bo *bo, struct vma *vma)
{
	if (!(bo->meta.use_flags & BO_USE_SW_MASK)) {
		drv_loge("Can't unmap buffer without BO_USE_SW_MASK");
		return -EINVAL;
	}

	auto drv = gbm_mesa_get_or_init_driver(bo->drv, true);
	auto wr = drv->wrapper;

	auto priv = (GbmMesaBoPriv *)bo->priv;
	auto mapping = (GbmMesaMapping *)vma->priv;
	if (mapping != nullptr && mapping->direct_addr != nullptr) {
		unmap_i915_direct(bo, mapping);
		delete mapping;
		vma->priv = nullptr;
		return 0;
	}

	if (mapping == nullptr || priv->gbm_bo == nullptr) {
		drv_loge("Buffer internal state is invalid");
		return -EINVAL;
	}

	if (mapping->rows) {
		if (mapping->write_back)
			copy_rows(mapping->mesa_addr, mapping->mesa_stride, mapping->rows,
				  priv->gbm_stride, priv->gbm_height,
				  get_row_bytes(*priv, mapping->mesa_stride));
		munmap(mapping->rows, mapping->rows_size);
	}

	wr->unmap(priv->gbm_bo, mapping->map_data);
	delete mapping;
	vma->priv = nullptr;
	return 0;
}
