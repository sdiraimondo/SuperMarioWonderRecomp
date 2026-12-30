// The VkImage behind an NVN texture, and its layout transitions (split from nvn_vk.cpp). Under the GPU lock.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <memory>
#include <tuple>

#include "nvn_vk.h"
#include "platform.h"

namespace nx::nvn {

using namespace nx::vk;

namespace {

bool check(VkResult r, const char* what) {  // as nvn_vk.cpp's
    if (r >= 0) return true;
    log("nvn/vk: %s failed (%d)", what, int(r));
    if (r == VK_ERROR_DEVICE_LOST) gpu_hung(what);
    return false;
}

// Whether the device can make this image. An unsupported format or usage is undefined behaviour in vkCreateImage:
// NVIDIA's driver divided by zero on one (WINDOWS-PLAN.md). Usages the device refuses (storage, attachment) are
// dropped first; a format it cannot make at all is logged once and the texture gets no image (the dummy).
bool image_supported(VkImageCreateInfo& ci, uint32_t nvn_format) {
    auto ok = [&] {
        VkImageFormatProperties p{};
        return p_vkGetPhysicalDeviceImageFormatProperties(vk_physical(), ci.format, ci.imageType, ci.tiling, ci.usage,
                                                          ci.flags, &p) == VK_SUCCESS &&
               ci.mipLevels <= p.maxMipLevels && ci.arrayLayers <= p.maxArrayLayers &&
               ci.extent.width <= p.maxExtent.width && ci.extent.height <= p.maxExtent.height &&
               ci.extent.depth <= p.maxExtent.depth;
    };
    if (ok()) return true;
    static std::map<std::pair<uint32_t, uint32_t>, bool> logged;
    const VkImageUsageFlags wanted = ci.usage;
    for (VkImageUsageFlags drop : {VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT),
                                   VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)}) {
        ci.usage = wanted & ~drop;
        if (ok()) {
            if (!logged[{nvn_format, ci.usage}]) {
                logged[{nvn_format, ci.usage}] = true;
                log("nvn/vk: format %#x (Vulkan %d): usage %#x not supported, made with %#x", nvn_format,
                    int(ci.format), wanted, ci.usage);
            }
            return true;
        }
    }
    ci.usage = wanted;
    if (!logged[{nvn_format, 0}]) {
        logged[{nvn_format, 0}] = true;
        log("nvn/vk: format %#x (Vulkan %d) %ux%ux%u, %u levels, %u layers, type %d, flags %#x: not supported by this "
            "GPU, texture left without an image",
            nvn_format, int(ci.format), ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
            ci.arrayLayers, int(ci.imageType), ci.flags);
    }
    return false;
}

}  // namespace

// The VkImage behind an NVN texture, made on first use. NVN texture targets (GL order): 0 1D, 1 2D, 2 3D, 3 1D array,
// 4 2D array, 5 2D multisample, 6 2D multisample array, 7 rectangle, 8 cube map, 9 cube map array, 10 buffer.
// Arrays and cube maps keep their layer count in the builder's depth.
// Live textures over the same storage share one image: the game renders through one NVNtexture and samples the same
// memory through another (UI capture and blur chains, agl filters). With an image per object the sampled one was a
// stale upload of guest memory: no blur behind the menus, missing UI masks (docs/nvn/DEBUG.md #36).
struct StorageKey {
    uint64_t memory = 0;
    uint32_t format = 0, width = 0, height = 0, depth = 0, levels = 0, target = 0, samples = 0, swizzle = 0;
    bool operator<(const StorageKey& o) const {
        return std::tie(memory, format, width, height, depth, levels, target, samples, swizzle) <
               std::tie(o.memory, o.format, o.width, o.height, o.depth, o.levels, o.target, o.samples, o.swizzle);
    }
};
std::map<StorageKey, std::weak_ptr<GpuImage>> g_live_images;
// Every GpuImage made, for the cold-image sweep (weak: the textures and graveyard own them).
std::vector<std::weak_ptr<GpuImage>> g_all_images;
uint64_t g_evicted_count = 0, g_evicted_bytes = 0;
uint64_t g_images_built = 0, g_images_built_bytes = 0;
uint64_t g_images_build_failures = 0;
uint64_t g_images_freed = 0, g_images_freed_bytes = 0;
uint64_t g_images_evicted_rendered_count = 0, g_images_evicted_rendered_bytes = 0;
std::atomic<uint64_t> g_texture_inits{0}, g_texture_finalizes{0};
void note_texture_init() { g_texture_inits++; }
void note_texture_finalize() { g_texture_finalizes++; }

namespace {

// An R8 texture always read as (1, 1, 1, R) (a glyph cache) is stored as RGBA8 (255, 255, 255, R) and sampled
// without swizzle only where the Vulkan port needed it (MoltenVK returned alpha 0 for that view swizzle on a 2D-array
// view). Elsewhere the view component mapping (ONE, ONE, ONE, R) is native and the image stays R8 (1 byte/texel,
// 4x smaller: the 2048x8192 glyph atlas goes from 67 MB to 16.8 MB). NX_R8_WIDEN=1 restores the RGBA8 path.
bool r8_widen(uint32_t format, uint32_t pool_swizzle) {
    if (format != 0x1 || pool_swizzle != 0x02010101u) return false;
#if defined(__APPLE__)
    return true;
#else
    static const bool widen = std::getenv("NX_R8_WIDEN") != nullptr;
    return widen;
#endif
}

// Fill `img` and create its VkImage, memory and whole-image view. On failure img is left empty.
bool build_image(GpuImage& img, const Texture& t, uint64_t guest) {
    img = GpuImage{};
    img.format = bc_host_decode(t.format) ? bc_decoded_format(t.format) : vk_format(t.format);  // nvn_bc.cpp
    img.nvn_format = t.format;
    img.uw = t.uw;
    if (r8_widen(t.format, t.pool_swizzle.load())) {
        img.format = VK_FORMAT_R8G8B8A8_UNORM;
        img.alpha_from_r = true;
    }
    uint32_t aspect = format_aspect(t.format);
    img.aspect = aspect == 0 ? VK_IMAGE_ASPECT_COLOR_BIT
                 : aspect == 1 ? VK_IMAGE_ASPECT_DEPTH_BIT
                 : aspect == 2 ? VK_IMAGE_ASPECT_STENCIL_BIT
                               : VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    bool one_d = vk_1d_images() && (t.target == 0 || t.target == 3);  // else 2D images of height 1 (G8)
    img.width = std::max(1u, t.width);
    img.height = (t.target == 0 || t.target == 3) && !one_d ? 1u : std::max(1u, t.height);
    img.levels = std::max(1u, t.levels);
    uint32_t depth = std::max(1u, t.target == 3 && !one_d && t.depth <= 1 ? t.height : t.depth);  // GL-style layers
    bool is3d = t.target == 2, cube = t.target == 8 || t.target == 9;
    bool array = t.target == 3 || t.target == 4 || t.target == 6 || t.target == 9;
    img.layers = is3d ? 1 : (array || cube) ? depth : 1;
    img.depth = is3d ? depth : 1;
    if (cube && img.layers < 6) img.layers = 6;
    // NVN takes more levels than the size allows (a 1x1 texture with 5), Metal aborts on it (DEBUG.md #27).
    uint32_t largest = std::max({img.width, img.height, img.depth}), fit = 1;
    while (largest >>= 1) fit++;
    img.levels = std::min(img.levels, fit);
    img.view_type = is3d             ? VK_IMAGE_VIEW_TYPE_3D
                    : t.target == 9 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                    : cube           ? VK_IMAGE_VIEW_TYPE_CUBE
                    : one_d          ? (t.target == 0 ? VK_IMAGE_VIEW_TYPE_1D : VK_IMAGE_VIEW_TYPE_1D_ARRAY)
                    : array          ? VK_IMAGE_VIEW_TYPE_2D_ARRAY  // 1D array (G8), 2D array, 2D MS array
                                     : VK_IMAGE_VIEW_TYPE_2D;
    if (img.format == VK_FORMAT_UNDEFINED) {
        log("nvn/vk: texture %llx has format %#x with no Vulkan equivalent", (unsigned long long)guest, t.format);
        img.format = VK_FORMAT_R8G8B8A8_UNORM;
        img.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        aspect = 0;
    }
    bool compressed = false;
    {
        uint32_t bw = 1, bh = 1, bytes = 4;
        format_block(t.format, bw, bh, bytes);
        compressed = bw > 1 || bh > 1;
    }
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    // 3D textures are rendered one slice at a time (a colour-grading LUT): 2D views of a slice need this flag
    // (Metal otherwise refuses a 2D view of a 3D texture).
    ci.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : is3d ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0;
    // Colour images may be viewed in another format of the same size (an sRGB view of RGBA8, docs/nvn/DEBUG.md #29).
    // With ubwc_flags (Android): only where a view can differ, and with the list of those formats, as Adreno keeps
    // its framebuffer compression (UBWC) on an image whose views are listed; MUTABLE_FORMAT alone turns it off
    // (docs/nvn/android-perf/PHASE4.md G1a). In every run the only reinterpretation was RGBA8 viewed as sRGB.
    VkFormat listed[2] = {};
    VkImageFormatListCreateInfo list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    img.mutable_format = aspect == 0 && !img.alpha_from_r;
    if (img.mutable_format && ubwc_flags()) {
        auto pair = [&](VkFormat a, VkFormat b) {
            if (img.format != a && img.format != b) return false;
            listed[0] = a, listed[1] = b;
            return true;
        };
        if (pair(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB) ||
            pair(VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB)) {
            list.viewFormatCount = 2, list.pViewFormats = listed;
            ci.pNext = &list;
        } else {
            img.mutable_format = compressed;  // block formats: no UBWC to keep, views of the sRGB variant as before
        }
    }
    if (img.mutable_format) ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ci.imageType = is3d ? VK_IMAGE_TYPE_3D : one_d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
    ci.format = img.format;
    ci.extent = {img.width, ci.imageType == VK_IMAGE_TYPE_1D ? 1 : img.height, is3d ? depth : 1};
    ci.mipLevels = img.levels;
    ci.arrayLayers = img.layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!compressed) ci.usage |= aspect ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    {
        VkFormatProperties fp{};
        p_vkGetPhysicalDeviceFormatProperties(vk_physical(), ci.format, &fp);
        img.storage = !compressed && !aspect && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        if (img.storage) ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!image_supported(ci, t.format)) {
        g_images_build_failures++;
        img = GpuImage{};
        return false;
    }
    VkImage image = VK_NULL_HANDLE;
    if (!check(p_vkCreateImage(vk_device(), &ci, nullptr, &image), "vkCreateImage")) {
        g_images_build_failures++;
        img = GpuImage{};
        return false;
    }
    VkMemoryRequirements req{};
    p_vkGetImageMemoryRequirements(vk_device(), image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (!check(p_vkAllocateMemory(vk_device(), &ai, nullptr, &memory), "vkAllocateMemory")) {
        p_vkDestroyImage(vk_device(), image, nullptr);
        g_images_build_failures++;
        img = GpuImage{};
        return false;
    }
    if (!check(p_vkBindImageMemory(vk_device(), image, memory, 0), "vkBindImageMemory")) {
        p_vkFreeMemory(vk_device(), memory, nullptr);
        p_vkDestroyImage(vk_device(), image, nullptr);
        g_images_build_failures++;
        img = GpuImage{};
        return false;
    }
    constexpr VkComponentSwizzle kSwizzle[] = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R,
                                               VK_COMPONENT_SWIZZLE_G,    VK_COMPONENT_SWIZZLE_B,   VK_COMPONENT_SWIZZLE_A};
    img.swizzle = {kSwizzle[t.swizzle[0]], kSwizzle[t.swizzle[1]], kSwizzle[t.swizzle[2]], kSwizzle[t.swizzle[3]]};
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = img.view_type;
    vi.format = img.format;
    // A sampled depth/stencil view reads depth.
    vi.subresourceRange = {aspect == 3 ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : img.aspect, 0, img.levels, 0,
                           img.layers};
    VkImageView view = VK_NULL_HANDLE;
    if (!check(p_vkCreateImageView(vk_device(), &vi, nullptr, &view), "vkCreateImageView")) {
        p_vkFreeMemory(vk_device(), memory, nullptr);
        p_vkDestroyImage(vk_device(), image, nullptr);
        g_images_build_failures++;
        img = GpuImage{};
        return false;
    }
    img.image = image;
    img.memory = memory;
    img.view = view;
    img.alloc_size = req.size;
    img.last_used_ns = plat::monotonic_ns();
    img.guest = guest;
    img.created_ns = img.last_used_ns;
    img.target = t.target;
    img.bc_decoded = bc_host_decode(t.format);
    g_images_built++, g_images_built_bytes += req.size;
    note_image_allocated(req.size);
    static uint64_t created = 0;
    if (g_trace || ++created % 1000 == 0)  // a sample of what keeps being created
        log("nvn/vk: image %llu for texture %llx (memory %llx): %ux%u x%u layers, %u levels, target %u format %#x -> %d%s",
            (unsigned long long)created, (unsigned long long)guest, (unsigned long long)t.memory,
            img.width, img.height, img.layers, img.levels, t.target, t.format, int(img.format),
            img.bc_decoded ? " (BC decoded)" : "");
    return true;
}

}  // namespace

GpuImage* image_of(uint64_t guest) {
    Texture* t = get<Texture>(guest);
    if (!t) return nullptr;
    const uint64_t now = plat::monotonic_ns();
    if (t->image) {
        GpuImage* img = t->image.get();
        if (img->image) {
            img->last_used_ns = now;
            return img;
        }
        // Evicted cold image: recreate its Vulkan resources in place; ensure_contents uploads it again.
        if (!build_image(*img, *t, guest)) {
            t->image.reset();
            return nullptr;
        }
        img->last_used_ns = now;
        return img;
    }
    uint32_t swizzle = uint32_t(t->swizzle[0]) | uint32_t(t->swizzle[1]) << 8 | uint32_t(t->swizzle[2]) << 16 |
                  uint32_t(t->swizzle[3]) << 24;
    // Swizzles apply when sampling (sampled_view, #44): neither the key's nor a pool view's keeps textures from sharing.
    // With them, the shadow map and the UI's text strips were sampled as stale uploads (#46). Env: bisecting.
    static const bool key_swizzle = std::getenv("NX_KEY_SWIZZLE") != nullptr;
    if (!key_swizzle) swizzle = 0;
    StorageKey key{t->memory, t->format, t->width, t->height, t->depth, t->levels, t->target, t->samples, swizzle};
    static const bool share = std::getenv("NX_NO_IMAGE_SHARE") == nullptr;  // bisecting
    // An R8 image widened for alpha-from-red keeps its own.
    static const bool old_rule = std::getenv("NX_SHARE_NO_POOL_SWIZZLE") != nullptr;  // bisecting
    bool widened = r8_widen(t->format, t->pool_swizzle.load());
    if (share && t->memory && (old_rule ? t->pool_swizzle.load() == 0 : !widened))
        if (auto it = g_live_images.find(key); it != g_live_images.end())
            if (auto shared = it->second.lock(); shared && !shared->alpha_from_r) {
                if (shared->image) {
                    static uint64_t shares = 0;
                    if (++shares % 1000 == 1) log("nvn/vk: %llu textures shared an image with another", (unsigned long long)shares);
                    shared->last_used_ns = now;
                    t->image = shared;
                    return shared.get();
                }
                if (build_image(*shared, *t, guest)) {  // evicted shared image: recreate in place
                    shared->last_used_ns = now;
                    t->image = shared;
                    return shared.get();
                }
            }
    if ((t->image = reuse_image(*t))) {
        t->image->last_used_ns = now;
        return t->image.get();
    }
    auto img = std::make_shared<GpuImage>();
    if (!build_image(*img, *t, guest)) return nullptr;
    img->last_used_ns = now;
    t->image = img;
    if (t->memory) g_live_images[key] = img;
    g_all_images.push_back(img);
    return img.get();
}

void transition(VkCommandBuffer cb, GpuImage& img, VkImageLayout to) {
    if (img.layout == to) return;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
    img.layout = to;
}

// NX_EVICT_SECONDS (default 15, 0 disables): cold uploaded images are freed; their GpuImage stays with its texture
// (possibly shared by several), and image_of recreates it and ensure_contents uploads it again on the next use.
// Only images never rendered and never given nvnTextureWriteTexels are candidates, so no GPU-only content is lost.
// NX_EVICT_RENDERED_SECONDS (default 5 on Android, 0 elsewhere, disables): cold rendered images (VkImage written by
// the GPU) are freed when they have been idle for this many seconds. image_of rebuilds them in place and the GPU
// re-renders into them on the next use. Content that was rendered into them is lost, so only use this for targets
// whose content is regenerated every frame (most course render targets are); never for images that hold persistent
// gameplay data. On Android rendered images a live Texture still references are evicted too
// (NX_EVICT_RENDERED_LIVE=0 disables): Wonder keeps earlier scenes' render targets alive in Texture objects it never
// finalizes, and they are what pushed the 3 GB Shield into OOM.
void evict_cold_images() {
    static const uint64_t threshold_ns = [] {
        const char* e = std::getenv("NX_EVICT_SECONDS");
        double s = e ? std::atof(e) : 15.0;
        if (s < 0) s = 0;
        return uint64_t(s * 1e9);
    }();
    static const uint64_t threshold_rendered_ns = [] {
        const char* e = std::getenv("NX_EVICT_RENDERED_SECONDS");
#if defined(__ANDROID__)
        // Android (Shield 3 GB): Wonder keeps the render targets of earlier scenes in Texture objects it never
        // finalizes; on the Shield they held ~300 MB of GPU memory and caused the OOM at scene loads. Default 5 s.
        double s = e ? std::atof(e) : 5.0;
#else
        double s = e ? std::atof(e) : 0.0;
#endif
        if (s < 0) s = 0;
        return uint64_t(s * 1e9);
    }();
    static const bool logged = [] {
        if (threshold_ns)
            log("nvn/vk: cold uploaded images evicted after %.1f s without use (NX_EVICT_SECONDS)", double(threshold_ns) / 1e9);
        if (threshold_rendered_ns)
            log("nvn/vk: cold rendered images evicted after %.1f s without use (NX_EVICT_RENDERED_SECONDS)", double(threshold_rendered_ns) / 1e9);
        return true;
    }();
    (void)logged;
    if (!threshold_ns && !threshold_rendered_ns) return;
    static uint64_t last_sweep = 0;
    const uint64_t now = plat::monotonic_ns();
    if (last_sweep && now - last_sweep < 1'000'000'000ull) return;
    last_sweep = now;
    // Also evict rendered images a live Texture still points at (Wonder retains render targets of earlier scenes in
    // Texture objects it never finalizes; those are idle for many seconds). The image is rebuilt in place and
    // re-rendered on next use; content that was never regenerated would be lost. On by default on Android
    // (NX_EVICT_RENDERED_LIVE=0 disables), off elsewhere.
    static const bool evict_live = [] {
        const char* e = std::getenv("NX_EVICT_RENDERED_LIVE");
#if defined(__ANDROID__)
        return !e || std::atoi(e) != 0;
#else
        return e && std::atoi(e) != 0;
#endif
    }();
    uint64_t evicted = 0, bytes = 0, evicted_rendered = 0, bytes_rendered = 0;
    for (size_t i = 0; i < g_all_images.size();) {
        auto img = g_all_images[i].lock();
        if (!img) {
            g_all_images[i] = std::move(g_all_images.back());
            g_all_images.pop_back();
            continue;
        }
        i++;
        if (!img->image || !img->memory) continue;
        bool is_rendered = img->rendered;
        if (is_rendered) {
            if (!threshold_rendered_ns) continue;
            // A live Texture still holds this image: never evict, its GPU content may be needed.
            if (img.use_count() > 1 && !evict_live) continue;
            if (now - img->last_used_ns < threshold_rendered_ns) continue;
        } else if (img->texels || !img->uploaded) {
            continue;
        } else {
            if (now - img->last_used_ns < threshold_ns) continue;
        }
        const uint64_t sz = img->alloc_size;
        auto dead = std::make_shared<GpuImage>(*img);  // keeps its handles until the submit retires
        *img = GpuImage{};                            // this GpuImage is rebuilt in place by image_of
        defer_image_release(std::move(dead));
        evicted++, bytes += sz;
        if (is_rendered) {
            evicted_rendered++, bytes_rendered += sz;
            g_images_evicted_rendered_count++, g_images_evicted_rendered_bytes += sz;
        }
    }
    if (evicted) {
        g_evicted_count += evicted, g_evicted_bytes += bytes;
        log("nvn/vk: evicted %llu cold images (%.1f MB); total evicted %llu (%.1f MB)", (unsigned long long)evicted,
            double(bytes) / 1e6, (unsigned long long)g_evicted_count, double(g_evicted_bytes) / 1e6);
    }
    if (evicted_rendered) {
        log("nvn/vk: evicted %llu cold RENDERED images (%.1f MB); total rendered evicted %llu (%.1f MB)",
            (unsigned long long)evicted_rendered, double(bytes_rendered) / 1e6,
            (unsigned long long)g_images_evicted_rendered_count,
            double(g_images_evicted_rendered_bytes) / 1e6);
    }
}

ImageMemoryStats image_memory_stats() {
    ImageMemoryStats s;
    s.evicted_count = g_evicted_count, s.evicted_bytes = g_evicted_bytes;
    s.built_count = g_images_built, s.built_bytes = g_images_built_bytes;
    s.build_failures = g_images_build_failures;
    s.freed_count = g_images_freed, s.freed_bytes = g_images_freed_bytes;
    s.texture_inits = g_texture_inits.load();
    s.texture_finalizes = g_texture_finalizes.load();
    s.evicted_rendered_count = g_images_evicted_rendered_count;
    s.evicted_rendered_bytes = g_images_evicted_rendered_bytes;
    for (auto& w : g_all_images)
        if (auto img = w.lock(); img && img->image && img->alloc_size) {
            if (img->rendered) s.rendered_bytes += img->alloc_size, s.rendered_count++;
            else if (img->uploaded || img->texels) s.sampled_bytes += img->alloc_size, s.sampled_count++;
            else s.other_bytes += img->alloc_size, s.other_count++;
            if (img->bc_decoded) s.bc_bytes += img->alloc_size, s.bc_count++;
        }
    return s;
}

// NX_LOG_IMAGES=1: the largest live images still holding Vulkan memory, with their guest texture, target and
// whether they store CPU-decoded BC texels. Called from the frame log (nvn_frames.cpp).
void image_log_details() {
    if (!std::getenv("NX_LOG_IMAGES")) return;
    const uint64_t now = plat::monotonic_ns();
    struct Entry {
        const GpuImage* img;
        uint64_t bytes;
    };
    std::vector<Entry> v;
    v.reserve(g_all_images.size());
    uint64_t total = 0;
    // Age buckets (seconds without image_of use): 0 <1, 1 <5, 2 <15, 3 <60, 4 >=60.
    uint64_t age_bytes[2][5] = {}, age_count[2][5] = {};
    struct Group {
        uint64_t count = 0, bytes = 0, age_min = UINT64_MAX, age_max = 0;
    };
    // key: state (0 rendered, 1 uploaded, 2 idle), format, width, height, layers, target, levels.
    using Key = std::tuple<uint32_t, int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    std::map<Key, Group> groups;
    for (auto& w : g_all_images)
        if (auto img = w.lock(); img && img->image && img->alloc_size) {
            v.push_back({img.get(), img->alloc_size});
            total += img->alloc_size;
            uint64_t age = now > img->last_used_ns ? now - img->last_used_ns : 0;
            uint32_t state = img->rendered ? 0u : (img->uploaded ? 1u : 2u);
            int b = age < 1'000'000'000ull ? 0 : age < 5'000'000'000ull ? 1 : age < 15'000'000'000ull ? 2
                    : age < 60'000'000'000ull ? 3 : 4;
            if (state < 2) age_bytes[state][b] += img->alloc_size, age_count[state][b]++;
            auto& g = groups[Key{state, int(img->format), img->width, img->height, img->layers, img->target, img->levels}];
            g.count++, g.bytes += img->alloc_size;
            g.age_min = std::min(g.age_min, age), g.age_max = std::max(g.age_max, age);
        }
    std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.bytes > b.bytes; });
    if (v.empty()) return;
    size_t n = std::min<size_t>(v.size(), 15);
    log("nvn/vk: top-%zu live images (%.1f MB total of %zu; textures %llu inits, %llu finalizes)", n,
        double(total) / 1e6, v.size(), (unsigned long long)g_texture_inits.load(),
        (unsigned long long)g_texture_finalizes.load());
    for (size_t k = 0; k < n; k++) {
        const GpuImage& img = *v[k].img;
        const char* state = img.rendered ? "rendered" : (img.uploaded ? "uploaded" : "idle");
        const char* bc = img.bc_decoded ? " bc-decoded" : "";
        log("nvn/vk:   #%zu %.1f MB %ux%ux%u target %u fmt %d %s%s guest %llx created %.1f s ago, idle %.1f s",
            (unsigned long long)(k + 1), double(img.alloc_size) / 1e6, img.width, img.height, img.layers,
            img.target, int(img.format), state, bc, (unsigned long long)img.guest,
            double((now - img.created_ns)) / 1e9, double(now - img.last_used_ns) / 1e9);
    }
    for (int state = 0; state < 2; state++) {
        log("nvn/vk:   age %s (MB/count): <1s %.1f/%llu, <5s %.1f/%llu, <15s %.1f/%llu, <60s %.1f/%llu, >=60s "
            "%.1f/%llu",
            state ? "uploaded" : "rendered", double(age_bytes[state][0]) / 1e6,
            (unsigned long long)age_count[state][0], double(age_bytes[state][1]) / 1e6,
            (unsigned long long)age_count[state][1], double(age_bytes[state][2]) / 1e6,
            (unsigned long long)age_count[state][2], double(age_bytes[state][3]) / 1e6,
            (unsigned long long)age_count[state][3], double(age_bytes[state][4]) / 1e6,
            (unsigned long long)age_count[state][4]);
    }
    std::vector<std::pair<const Key*, const Group*>> gv;
    gv.reserve(groups.size());
    for (auto& [k, g] : groups) gv.push_back({&k, &g});
    std::sort(gv.begin(), gv.end(), [](const auto& a, const auto& b) { return a.second->bytes > b.second->bytes; });
    log("nvn/vk:   %zu groups (top 24):", groups.size());
    for (size_t k = 0; k < gv.size() && k < 24; k++) {
        auto& [state, fmt, w, h, layers, target, levels] = *gv[k].first;
        const Group& g = *gv[k].second;
        const char* s = state == 0 ? "rendered" : state == 1 ? "uploaded" : "idle";
        log("nvn/vk:     %s fmt %d %ux%ux%u lv%u tgt%u: %llu img, %.1f MB, idle %.1f-%.1f s", s, fmt, w, h, layers,
            levels, target, (unsigned long long)g.count, double(g.bytes) / 1e6, double(g.age_min) / 1e9,
            double(g.age_max) / 1e9);
    }
}

}  // namespace nx::nvn
