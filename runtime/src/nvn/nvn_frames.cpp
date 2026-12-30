// Submits that are not waited for (the design, and what stays synchronous and why:
// private/wonder/patches/async_submit.md). The synchronous path waits for every submit's fence before returning to
// the game, so the submitting thread stalls for the whole GPU time of each frame. Here a submit or a present takes one
// of a few slots (command buffers, fences, descriptor pool, the stretch of the upload ring its replay filled, the
// compute results to copy back) and returns once queued. A slot is retired (its fences waited, 2 s at most, as the
// synchronous path) when it is reused, when the ring needs its memory back, or when something waits for it.
//
// Replays copy everything the GPU reads from guest memory into the ring at submit time, so the game may change its
// memory while a submit runs. Only compute results flow back (write-backs). Two modes use the slots:
//
// NX_PIPELINED (the default since DEBUG.md #61; docs/nvn/PERF-PLAN.md step 3): "pipelined fences". The
// replay and vkQueueSubmit stay on the submitting thread; the fence of the frame's work is not waited for. A submit
// with dispatches is split after its last DispatchCompute into two command buffers: the first part is queued at the
// split, while the rest is still being replayed, and only its fence is waited for, after the rest is queued. Its
// write-backs are copied before gpu_submit returns, so guest memory holds the compute results exactly when it does
// synchronously, and nothing the game waits on (nvnSyncWait, nvnQueueFinish, pool invalidation and finalization) has
// anything left to wait for: gpu_serial() is 0, as synchronously, and those calls never take the GPU lock. At most
// g_max_replays submits are in flight (the oldest is waited for before another is queued).
// NX_PIPELINED_NO_SPLIT=1: no split (a submit with write-backs is waited for whole).
//
// Chunks (docs/nvn/android-perf/PLAN.md R1): a submit's replay is also queued in parts while it is recorded, at the
// first point with no render pass open after NX_SUBMIT_CHUNK_DRAWS draws (at twice that, a pass is ended for it), so
// the GPU starts on a frame a few milliseconds into its replay instead of at its end (or at the split). At most
// kMaxParts command buffers per submit; each begins with the barrier that orders it after everything queued before.
// Default 150 on Android, 0 (off) elsewhere: MoltenVK encodes Metal inside each vkQueueSubmit.
//
// NX_ASYNC_GPU=<frames in flight> (the older experiment): a submit that has write-backs is retired before the next
// replay begins (it may read them) and before a wait on it returns; the game's waits retire slots under the GPU lock.
//
// Also the images of destroyed textures (freed once the submits that could use them are retired) are handled here, in
// every mode.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include <nx/vamm_ffi.h>

#include "nvn_shaders.h"
#include "nvn_vk.h"
#include "platform.h"

namespace nx::nvn {

using namespace nx::vk;

VkQueue vk_queue();                // nvn_vk.cpp
std::recursive_mutex& gpu_lock();  // nvn_vk.cpp

namespace {

constexpr uint32_t kMaxSlots = 8;
constexpr uint32_t kMaxParts = 16;  // command buffers per submit: chunks, ring flushes, the split, the last part
constexpr uint64_t kFenceTimeout = 2'000'000'000ull;  // a frame's work takes milliseconds; longer is a hung shader
// Arena block size for persistent_alloc.
 // Host-visible blocks used for compute-written copies that live until submit retires.
 // Shield: 2 MiB blocks, retain 32 MiB in the shared free pool (same as portable).
 // Other Android / platforms: same defaults, overridable via env or build flag.
 // Set NX_TARGET_SHIELD=1 to force Shield-tuned values if different.
 constexpr uint64_t kArenaBlockSize = 1ull << 20;     // host-visible block for persistent_alloc
 constexpr uint64_t kArenaRetainBytes = 32ull << 20;  // most memory kept in the shared free pool

// Host-visible arena for allocations that live until a submit retires (persistent_alloc: compute-written copies).
// A block is a VkBuffer + VkDeviceMemory mapped once; a submit bump-allocates in its own blocks, which return to the
// shared free pool when it retires. This avoids creating, mapping and freeing a buffer per range every frame.
struct ArenaBlock {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint8_t* ptr = nullptr;
    uint64_t size = 0;      // buffer size (usable bytes)
    uint64_t mem_size = 0;  // Vulkan allocation size (live-memory accounting)
};
struct ArenaUse {
    std::vector<ArenaBlock*> blocks;  // blocks held by this scope (slot, or the synchronous submit)
    ArenaBlock* cur = nullptr;        // block being bump-allocated
    uint64_t used = 0;                // bytes used in cur
};

struct Slot {
    VkCommandPool pool = VK_NULL_HANDLE;  // its own (the parts reset together), unless NX_CB_RESET=1
    bool pool_used = false;               // parts were begun since the pool's last reset
    VkCommandBuffer cbs[kMaxParts] = {};  // the parts, queued in order
    VkFence fences[kMaxParts] = {};
    uint32_t part = 0;                    // the part being recorded
    uint32_t queued = 0;                  // bit k: part k was queued (its fence will signal)
    uint32_t waited = 0;                  // parts below this were waited for (the ring may reuse their data)
    int split_part = -1;                  // pipelined: the part that ends with the last dispatch
    bool ok = true;                       // the current part is recording (a failed begin leaves nothing to queue)
    VkSemaphore acquired = VK_NULL_HANDLE;  // a present's swapchain image
    std::vector<VkDescriptorPool> descriptors;  // made on first use (presents need none); chained when one fills
    bool descriptors_used = false;
    bool need_flush = false;  // an upload went to staging: flush the ring at the next command boundary (frame_chunk)
    std::atomic<bool> reset_done{true};  // the janitor reset its pools (nvn_janitor.cpp); frame_begin waits for it
    uint64_t serial = 0;    // in flight until retired; 0: free
    uint64_t ring_end = 0;  // the ring position after this submit's data
    std::vector<WriteBack> write_backs;
    bool replay = false;  // a submit's replay (not a present)
    uint64_t binds_at_split = 0;  // replay::written_bind_count() at the split
    uint64_t begin_ns = 0;
    ArenaUse arena;  // persistent_alloc blocks of this submit
};

Slot g_slots[kMaxSlots];
uint32_t g_slot_count = 0, g_next = 0;
Slot* g_current = nullptr;               // the slot being recorded
VkSemaphore g_rendered[kMaxSlots] = {};  // per swapchain image: signaled for its present
std::atomic<uint64_t> g_submitted{0}, g_completed{0};
std::atomic<uint64_t> g_barrier{0};  // NX_ASYNC_GPU: the last submit with write-backs, retired before the next replay
FrameTimes g_times;
uint32_t g_max_replays = 2;                       // pipelined: submits in flight
uint32_t g_plan_dispatches = 0, g_seen_dispatches = 0;  // pipelined: the submit's DispatchCompute commands, replayed
// Pipelined, per log period: submits, split ones, write-backs after the first part's fence / after the whole submit,
// waits for the oldest submit (two in flight), and how far into the replay the split came.
struct Stats {
    uint64_t submits = 0, splits = 0, waited_first = 0, waited_whole = 0, throttled = 0, first_ns = 0, replay_ns = 0;
    uint64_t chunks = 0, flushes = 0;
} g_stats;
// A command pool per slot, reset whole when the slot is taken again (PHASE3.md C2): resetting each part's command
// buffer was 6-9% of the replay thread on Adreno (it frees the driver's per-pass objects). NX_CB_RESET=1: as before.
bool g_slot_pools = false;
uint64_t g_chunk_draws = 0;           // NX_SUBMIT_CHUNK_DRAWS (frame_init); 0: no chunks
bool g_chunking = false;              // this submit is chunked (frame_plan_split)
uint64_t g_chunk_from = UINT64_MAX;   // the draw count at the last part's start (UINT64_MAX: the next call's)
std::atomic<uint64_t> g_game_waits{0}, g_game_wait_ns{0};
uint64_t g_staging_count = 0, g_staging_bytes = 0;  // staging_alloc's buffers, per log period (PHASE4.md U1)
uint64_t g_arena_blocks_created = 0, g_arena_bytes_created = 0;  // persistent arena blocks, per log period
uint64_t g_persistent_count = 0, g_persistent_bytes = 0;         // persistent_alloc ranges, per log period
std::atomic<uint64_t> g_staging_live_bytes{0}, g_staging_live_count{0};  // staging + arena memory currently alive
std::atomic<uint64_t> g_image_live_bytes{0}, g_image_live_count{0};      // VkDeviceMemory behind live images
std::vector<std::unique_ptr<ArenaBlock>> g_arena_all;  // every live block (owned here)
std::vector<ArenaBlock*> g_arena_free;                 // blocks currently idle in the shared pool
uint64_t g_arena_free_bytes = 0;
ArenaUse g_sync_arena;  // synchronous path: released at the end of its submit

// The upload ring (the synchronous path's upload buffer). Positions only grow; position p is byte p % size. What
// lies before g_tail belongs to retired submits; g_begin is where the submit being recorded started.
VkBuffer g_ring = VK_NULL_HANDLE;
uint8_t* g_ring_ptr = nullptr;
uint64_t g_ring_size = 0, g_head = 0, g_tail = 0, g_begin = 0;

// Images of destroyed textures, with the serial of the last submit that may still use them.
std::mutex g_grave_lock;
std::vector<std::pair<uint64_t, std::shared_ptr<GpuImage>>> g_grave;
// Host-visible buffers of their own (big texture uploads, compute-written storage). Freed when the submit that
// reads them retires, or earlier for an upload's buffer once its part completed (owner != nullptr, free_staging_for_parts).
struct Staging {
    uint64_t release = 0;  // submit serial that may read it
    void* owner = nullptr; // Slot recording it (nullptr: lives until the submit retires)
    uint32_t part = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t size = 0;     // allocation size (the live counter's bytes)
};
std::vector<Staging> g_staging;

// GPU-written images of destroyed textures, kept a few submits for a new texture over the same memory with the same
// shape. Wonder re-creates ~180 NVNtexture objects per frame over the same render-target memory: each got a new
// image, and its first draw ended the render pass to set it up (most of the ~300 passes per frame, each reloading
// and storing its targets; docs/nvn/DEBUG.md #34).
struct ReuseKey {
    uint64_t memory = 0;
    uint32_t format = 0, width = 0, height = 0, depth = 0, levels = 0, target = 0, samples = 0, swizzle = 0;
    bool operator<(const ReuseKey& o) const {
        return std::tie(memory, format, width, height, depth, levels, target, samples, swizzle) <
               std::tie(o.memory, o.format, o.width, o.height, o.depth, o.levels, o.target, o.samples, o.swizzle);
    }
};
ReuseKey reuse_key(const Texture& t) {
    uint32_t swizzle = uint32_t(t.swizzle[0]) | uint32_t(t.swizzle[1]) << 8 | uint32_t(t.swizzle[2]) << 16 |
                  uint32_t(t.swizzle[3]) << 24;
    static const bool key_swizzle = std::getenv("NX_KEY_SWIZZLE") != nullptr;  // as image_of's key (#46)
    if (!key_swizzle) swizzle = 0;
    return {t.memory, t.format, t.width, t.height, t.depth, t.levels, t.target, t.samples, swizzle};
}
std::map<ReuseKey, std::pair<uint64_t, std::shared_ptr<GpuImage>>> g_reusable;  // key -> (kept at, image)
uint64_t g_reuse_clock = 0, g_reused = 0;

void wait_fences(const VkFence* fences, uint32_t n) {
    if (!n) return;
    uint64_t t0 = plat::monotonic_ns();
    VkResult r = p_vkWaitForFences(vk_device(), n, fences, VK_TRUE, kFenceTimeout);
    if (r == VK_TIMEOUT) gpu_hung("a submit did not finish in 2 s");
    if (r == VK_ERROR_DEVICE_LOST) gpu_hung("vkWaitForFences");
    if (r != VK_SUCCESS) log("nvn/vk: vkWaitForFences failed (%d)", int(r));
    g_times.fence_ns += plat::monotonic_ns() - t0;
}

void destroy_staging(const Staging& st) {
    if (st.buffer) p_vkDestroyBuffer(vk_device(), st.buffer, nullptr);
    if (st.memory) p_vkFreeMemory(vk_device(), st.memory, nullptr);
    g_staging_live_bytes -= st.size;
    g_staging_live_count--;
}

ArenaBlock* arena_make_block(uint64_t size) {
    VkDevice d = vk_device();
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = kUploadUsage;  // every binding/copy use of a written range
    VkBuffer buffer = VK_NULL_HANDLE;
    if (p_vkCreateBuffer(d, &bi, nullptr, &buffer) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements req{};
    p_vkGetBufferMemoryRequirements(d, buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* p = nullptr;
    if (p_vkAllocateMemory(d, &ai, nullptr, &memory) != VK_SUCCESS ||
        p_vkBindBufferMemory(d, buffer, memory, 0) != VK_SUCCESS ||
        p_vkMapMemory(d, memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        p_vkDestroyBuffer(d, buffer, nullptr);
        if (memory) p_vkFreeMemory(d, memory, nullptr);
        return nullptr;
    }
    auto block = std::make_unique<ArenaBlock>();
    block->buffer = buffer;
    block->memory = memory;
    block->ptr = static_cast<uint8_t*>(p);
    block->size = size;
    block->mem_size = req.size;
    ArenaBlock* b = block.get();
    g_arena_all.push_back(std::move(block));
    g_arena_blocks_created++, g_arena_bytes_created += req.size;
    g_staging_live_bytes += req.size, g_staging_live_count++;
    return b;
}

void arena_destroy_block(ArenaBlock* b) {
    p_vkUnmapMemory(vk_device(), b->memory);
    p_vkDestroyBuffer(vk_device(), b->buffer, nullptr);
    p_vkFreeMemory(vk_device(), b->memory, nullptr);
    g_staging_live_bytes -= b->mem_size;
    g_staging_live_count--;
    auto it = std::find_if(g_arena_all.begin(), g_arena_all.end(),
                           [b](const std::unique_ptr<ArenaBlock>& p) { return p.get() == b; });
    if (it != g_arena_all.end()) g_arena_all.erase(it);
}

ArenaBlock* arena_take_block(uint64_t size) {
    uint64_t need = std::max<uint64_t>(kArenaBlockSize,
                                       (size + kArenaBlockSize - 1) / kArenaBlockSize * kArenaBlockSize);
    size_t best = g_arena_free.size();
    for (size_t k = 0; k < g_arena_free.size(); k++)
        if (g_arena_free[k]->size >= need &&
            (best == g_arena_free.size() || g_arena_free[k]->size < g_arena_free[best]->size))
            best = k;
    if (best != g_arena_free.size()) {
        ArenaBlock* b = g_arena_free[best];
        g_arena_free[best] = g_arena_free.back();
        g_arena_free.pop_back();
        g_arena_free_bytes -= b->mem_size;
        return b;
    }
    return arena_make_block(need);
}

void arena_release(ArenaUse& a) {
    for (ArenaBlock* b : a.blocks) {
        if (b->mem_size <= kArenaRetainBytes && g_arena_free_bytes + b->mem_size <= kArenaRetainBytes) {
            g_arena_free.push_back(b);
            g_arena_free_bytes += b->mem_size;
        } else {
            arena_destroy_block(b);
        }
    }
    a.blocks.clear();
    a.cur = nullptr;
    a.used = 0;
}

// Frees the staging buffers of the slot's parts below `upto_part` (they have been waited for).
void free_staging_for_parts(Slot& s, uint32_t upto_part) {
    std::vector<Staging> freed;
    {
        std::lock_guard lk(g_grave_lock);
        auto first = std::stable_partition(g_staging.begin(), g_staging.end(), [&](const Staging& e) {
            return !(e.owner == &s && e.part < upto_part);
        });
        for (auto it = first; it != g_staging.end(); ++it) freed.push_back(*it);
        g_staging.erase(first, g_staging.end());
    }
    for (const Staging& st : freed) destroy_staging(st);
}

// Compute results to guest memory: after the fence of the part that holds the submit's dispatches.
void apply_write_backs(Slot& s) {
    for (const WriteBack& w : s.write_backs) {
        replay::trace_nan_write_back(w.from, w.to, w.size);
        apply_write_back(w);
    }
    s.write_backs.clear();
}

// Waits for the oldest submit in flight and finishes it: compute results to guest memory (if not there yet), its
// descriptor pool and ring stretch free again, images destroyed before it freed. False when nothing is in flight.
// Fences complete in submission order on the one queue, so retiring oldest first keeps write-backs in order.
// The fences of the queued parts below `upto`.
uint32_t queued_fences(const Slot& s, uint32_t upto, VkFence* out) {
    uint32_t n = 0;
    for (uint32_t k = 0; k < upto && k < kMaxParts; k++)
        if (s.queued >> k & 1) out[n++] = s.fences[k];
    return n;
}

bool retire_oldest() {
    Slot* s = nullptr;
    for (uint32_t k = 0; k < g_slot_count; k++)
        if (g_slots[k].serial && (!s || g_slots[k].serial < s->serial)) s = &g_slots[k];
    if (!s) return false;
    VkFence fences[kMaxParts];
    wait_fences(fences, queued_fences(*s, kMaxParts, fences));
    gpu_busy_retired(uint32_t(s - g_slots), s->queued);  // NX_GPU_PROFILE=3
    apply_write_backs(*s);
    arena_release(s->arena);  // its write-backs are done; blocks go back to the shared pool
    // Its command and descriptor pools: reset on the janitor thread (PHASE4.md C2b), or here (NX_JANITOR=0).
    if (janitor_on()) {
        s->reset_done.store(false, std::memory_order_relaxed);
        janitor_run([s] {
            if (g_slot_pools && s->pool_used) p_vkResetCommandPool(vk_device(), s->pool, 0);
            if (s->descriptors_used) reset_descriptor_pools(s->descriptors);
            s->pool_used = s->descriptors_used = false;
            s->reset_done.store(true, std::memory_order_release);
        });
    } else {
        if (s->descriptors_used) reset_descriptor_pools(s->descriptors);
        s->descriptors_used = false;
    }
    g_tail = std::max(g_tail, s->ring_end);
    g_completed = s->serial;
    s->serial = 0;
    // Pipelined: gpu_submit and gpu_present free the images, where the synchronous path does (the reuse clock ticks
    // there, so a destroyed target's image is kept for the same number of submits and presents).
    if (!pipelined()) free_retired_images(g_completed);
    return true;
}

void retire_through(uint64_t serial) {
    while (g_completed < serial && retire_oldest()) {
    }
}

uint32_t replays_in_flight() {
    uint32_t n = 0;
    for (uint32_t k = 0; k < g_slot_count; k++) n += g_slots[k].serial && g_slots[k].replay;
    return n;
}

bool begin_part(VkCommandBuffer cb) {
    if (!g_slot_pools) p_vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (p_vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        log("nvn/vk: vkBeginCommandBuffer failed");
        return false;
    }
    // Earlier submits (and this submit's first part) may still run: their writes come before anything here (image
    // layouts are tracked in submission order, so the images already are where these commands expect them).
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    return true;
}

// Ends `cb` and queues it (Metal encoding happens inside vkQueueSubmit: MoltenVK's synchronous submits). False:
// nothing was queued, `fence` will not signal.
bool submit_part(VkCommandBuffer cb, VkFence fence, VkSemaphore wait, VkSemaphore signal) {
    uint64_t t0 = plat::monotonic_ns();
    // The host reads compute results after the fence.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                           nullptr);
    p_vkEndCommandBuffer(cb);
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (wait) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &wait;
        si.pWaitDstStageMask = &stage;
    }
    if (signal) {
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &signal;
    }
    p_vkResetFences(vk_device(), 1, &fence);
    VkResult r = p_vkQueueSubmit(vk_queue(), 1, &si, fence);
    g_times.encode_ns += plat::monotonic_ns() - t0;
    if (r == VK_ERROR_DEVICE_LOST) gpu_hung("vkQueueSubmit");
    if (r != VK_SUCCESS) log("nvn/vk: vkQueueSubmit failed (%d)", int(r));
    return r == VK_SUCCESS;
}

// As replay_list walks it. A list's own commands are scanned once (a recorded list does not change): the walk over
// every command of the frame took ~4% of the replay thread on the S23.
uint32_t count_dispatches(const CmdList& list, int depth) {
    auto& l = const_cast<CmdList&>(list);
    if (l.scanned_size != l.cmds.size()) {
        l.own_dispatches = 0, l.calls.clear();
        for (const Cmd& c : l.cmds) {
            if (c.op == Cmd::DispatchCompute) l.own_dispatches++;
            if (c.op == Cmd::CallList) l.calls.push_back(c.a[0]);
        }
        l.scanned_size = l.cmds.size();
    }
    uint32_t n = l.own_dispatches;
    if (depth < 8)
        for (uint64_t h : l.calls)
            if (auto called = submit_command_list(h)) n += count_dispatches(*called, depth + 1);
    return n;
}

int env_int(const char* name) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : 0;
}

// Ends the part being recorded (and its render pass; pending clears stay pending, as they are not tied to a command
// buffer: the next pass on their targets takes them as load operations), queues it, and begins the next one.
VkCommandBuffer next_part(Slot& s) {
    pass_end_only(s.cbs[s.part], 0);
    gpu_busy_part_end(uint32_t(&s - g_slots), s.part, s.cbs[s.part]);
    if (s.ok && submit_part(s.cbs[s.part], s.fences[s.part], VK_NULL_HANDLE, VK_NULL_HANDLE)) s.queued |= 1u << s.part;
    s.part++;
    s.ok = begin_part(s.cbs[s.part]);
    if (s.ok) gpu_busy_part_begin(uint32_t(&s - g_slots), s.part, s.cbs[s.part]);
    if (!s.ok) log("nvn/vk: a part of a submit could not begin: it is lost");
    g_chunk_from = UINT64_MAX;
    return s.cbs[s.part];
}

// The ring filled up: wait for the parts queued so far and every older submit, then reuse the ring from g_head.
// Every submit-level cache that holds ring offsets (dedup, the descriptor-set cache) starts over; compute-written
// storage lives in persistent staging buffers (written_bind), so it survives the flush.
void flush_ring(Slot& s) {
    VkFence fences[kMaxParts];
    wait_fences(fences, queued_fences(s, s.part, fences));
    s.waited = std::max(s.waited, s.part);
    while (retire_oldest()) {
    }
    free_retired_images(g_completed);
    free_staging_for_parts(s, s.part);
    g_tail = g_head;
    replay::dedup_reset();
    replay::sets_invalidate_uploads();
}

}  // namespace

void note_image_allocated(uint64_t bytes) {
    g_image_live_bytes += bytes;
    g_image_live_count++;
}

void note_image_freed(uint64_t bytes) {
    g_image_live_bytes -= bytes;
    g_image_live_count--;
    g_images_freed++, g_images_freed_bytes += bytes;  // nvn_image.cpp
}

uint64_t image_live_bytes() { return g_image_live_bytes.load(); }
uint64_t image_live_count() { return g_image_live_count.load(); }

// On by default on macOS only (course 1-1 headless: ~50 -> ~59 fps there; DEBUG.md #61): MoltenVK encodes Metal inside
// vkQueueSubmit, which is what the overlap hides. With native drivers (Windows, NVIDIA) the synchronous path played
// at 58 fps against 40 and had none of the exploded meshes the pipelined one shows in course 1-1 (DEBUG-2 #76).
// NX_PIPELINED=0: synchronous; 1..4: pipelined, that many submits in flight (2 at least). NX_ASYNC_GPU wins.
bool pipelined() {
    static const bool on = [] {
        if (env_int("NX_ASYNC_GPU") > 0) return false;
        const char* e = std::getenv("NX_PIPELINED");
#if defined(__APPLE__)
        return !e || std::atoi(e) > 0;
#else
        // An integrated GPU shares the CPU's memory and is the long side of a frame: with the fences not waited for,
        // the Intel UHD went from 26.2 to 31.3 fps docked and 37.8 to 40.1 at 720p in the Flower Kingdom intro
        // (docs/nvn/studies/intel-igpu-1710.md). Pipelined is the default there; NX_PIPELINED=0 turns it off.
        if (!e) return gpu_is_integrated();
        return std::atoi(e) > 0;
#endif
    }();
    return on;
}

bool async_gpu() {
    static const bool on = pipelined() || env_int("NX_ASYNC_GPU") > 0;
    return on;
}

FrameTimes& frame_times() { return g_times; }
uint64_t frame_completed() { return g_completed; }

void frame_init(VkCommandPool pool, uint32_t family, VkBuffer ring, uint8_t* ring_ptr, uint64_t ring_size) {
    // NX_ASYNC_GPU=1 (or 2): two frames in flight; 3 or 4: that many. A frame is a submit and a present, a slot each.
    // NX_PIPELINED likewise (at most that many submits in flight, whatever the slots).
    uint32_t frames = uint32_t(std::clamp(env_int(pipelined() ? "NX_PIPELINED" : "NX_ASYNC_GPU"), 2, 4));
    g_max_replays = frames;
    g_slot_count = std::min(kMaxSlots, frames * 2);
    VkDevice d = vk_device();
    g_slot_pools = std::getenv("NX_CB_RESET") == nullptr;
    for (uint32_t k = 0; k < g_slot_count; k++) {
        if (g_slot_pools) {
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.queueFamilyIndex = family;
            g_slot_pools = p_vkCreateCommandPool(d, &pci, nullptr, &g_slots[k].pool) == VK_SUCCESS;
        }
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = g_slot_pools ? g_slots[k].pool : pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = kMaxParts;
        p_vkAllocateCommandBuffers(d, &cai, g_slots[k].cbs);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        for (VkFence& f : g_slots[k].fences) p_vkCreateFence(d, &fci, nullptr, &f);
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        p_vkCreateSemaphore(d, &sci, nullptr, &g_slots[k].acquired);
    }
    g_ring = ring, g_ring_ptr = ring_ptr, g_ring_size = ring_size;
#if defined(__ANDROID__)
    g_chunk_draws = std::getenv("NX_SUBMIT_CHUNK_DRAWS") ? uint64_t(env_int("NX_SUBMIT_CHUNK_DRAWS")) : 150;
#else
    g_chunk_draws = uint64_t(env_int("NX_SUBMIT_CHUNK_DRAWS"));
#endif
    if (g_chunk_draws) log("nvn/vk: submits queued in parts every %llu draws (NX_SUBMIT_CHUNK_DRAWS)",
                           (unsigned long long)g_chunk_draws);
    if (pipelined())
        log("nvn/vk: pipelined fences (NX_PIPELINED): %u submits in flight, %u slots", frames, g_slot_count);
    else
        log("nvn/vk: asynchronous submits (NX_ASYNC_GPU): %u frames in flight, %u slots", frames, g_slot_count);
}

VkCommandBuffer frame_begin(bool replay) {
    // NX_ASYNC_GPU: this replay may read the results of the last submit that had write-backs. Pipelined: they are
    // in guest memory since that submit returned.
    if (!pipelined() && replay && g_barrier > g_completed) retire_through(g_barrier);
    Slot& s = g_slots[g_next];
    if (s.serial) retire_through(s.serial);
    janitor_wait(s.reset_done);
    arena_release(s.arena);  // defensive: a failed/empty submit leaves none, retire already returned them
    if (g_slot_pools && s.pool_used) p_vkResetCommandPool(vk_device(), s.pool, 0);  // none of its parts is in flight
    s.pool_used = true;
    g_next = (g_next + 1) % g_slot_count;
    g_begin = g_head;
    s.replay = replay, s.part = s.queued = s.waited = 0, s.split_part = -1, s.ok = true, s.need_flush = false;
    s.begin_ns = plat::monotonic_ns();
    g_plan_dispatches = g_seen_dispatches = 0;
    g_chunking = false;
    if (!begin_part(s.cbs[0])) {
        g_current = nullptr;
        return VK_NULL_HANDLE;
    }
    g_current = &s;
    gpu_busy_part_begin(uint32_t(&s - g_slots), 0, s.cbs[0]);  // NX_GPU_PROFILE=3
    return s.cbs[0];
}

// ---- pipelined: the split after the last dispatch ----------------------------------------------------------------

size_t frame_plan_split(const std::vector<std::shared_ptr<CmdList>>& lists) {
    static const bool off = std::getenv("NX_PIPELINED_NO_SPLIT") != nullptr;
    g_plan_dispatches = g_seen_dispatches = 0;
    g_chunking = g_chunk_draws && g_current, g_chunk_from = UINT64_MAX;  // not with the profile (not called then)
    // NX_COMPUTE_SEPARATE's write-backs are not counted by written_bind_count(): such a submit is waited for whole.
    if (!pipelined() || off || !g_current || replay::written_separate()) return SIZE_MAX;
    size_t last = SIZE_MAX;
    for (size_t k = 0; k < lists.size(); k++)
        if (uint32_t n = count_dispatches(*lists[k], 0)) g_plan_dispatches += n, last = k;
    return last;
}

VkCommandBuffer frame_cb(VkCommandBuffer cb) { return g_current ? g_current->cbs[g_current->part] : cb; }

VkCommandBuffer frame_split(VkCommandBuffer cb) {
    Slot* s = g_current;
    if (!pipelined() || !s || s->split_part >= 0 || cb != s->cbs[s->part] || s->part + 1 >= kMaxParts)
        return frame_cb(cb);
    s->split_part = int(s->part);
    s->binds_at_split = replay::written_bind_count();
    g_stats.splits++, g_stats.first_ns += plat::monotonic_ns() - s->begin_ns;
    VkCommandBuffer next = next_part(*s);
    if (!(s->queued >> s->split_part & 1))
        log("nvn/vk: the part with a split submit's dispatches was not queued: its compute results are lost");
    return next;
}

VkCommandBuffer frame_chunk(VkCommandBuffer cb, uint64_t draws, bool pass_open) {
    Slot* s = g_current;
    // Two parts are kept for the split and the last one.
    if (!s || cb != s->cbs[s->part] || s->part + 2 >= kMaxParts) return cb;
    if (s->need_flush) {  // an upload went to staging: queue this part and reuse the ring from the start
        s->need_flush = false;
        g_stats.flushes++;
        VkCommandBuffer next = next_part(*s);
        flush_ring(*s);
        return next;
    }
    if (!g_chunking) return cb;
    if (g_chunk_from == UINT64_MAX) g_chunk_from = draws;
    uint64_t since = draws - g_chunk_from;
    if (since < g_chunk_draws || (pass_open && since < 2 * g_chunk_draws)) return cb;
    g_stats.chunks++;
    return next_part(*s);
}

VkCommandBuffer frame_after_dispatch(VkCommandBuffer cb) {
    if (!g_plan_dispatches || ++g_seen_dispatches != g_plan_dispatches) return frame_cb(cb);
    return frame_split(cb);
}

VkSemaphore frame_acquire_semaphore() {  // the next slot's (frame_begin takes that slot)
    Slot& s = g_slots[g_next];
    if (s.serial) retire_through(s.serial);  // its last present waited on it
    return s.acquired;
}

VkSemaphore frame_rendered_semaphore(uint32_t image) {
    if (image >= kMaxSlots) image = kMaxSlots - 1;
    if (!g_rendered[image]) {
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        p_vkCreateSemaphore(vk_device(), &sci, nullptr, &g_rendered[image]);
    }
    return g_rendered[image];
}

void frame_submit(VkSemaphore wait, VkSemaphore signal, std::vector<WriteBack> write_backs, bool wait_done) {
    if (!g_current) return;
    Slot& s = *g_current;
    g_current = nullptr;
    if (pipelined() && s.replay) {
        g_stats.submits++;
        if (s.split_part >= 0) g_stats.replay_ns += plat::monotonic_ns() - s.begin_ns;
    }
    if (s.ok) gpu_busy_part_end(uint32_t(&s - g_slots), s.part, s.cbs[s.part]);
    const bool has_last = s.ok && submit_part(s.cbs[s.part], s.fences[s.part], wait, signal);
    if (has_last) s.queued |= 1u << s.part;
    if (!s.queued) {  // nothing ran: no results to copy back, the slot stays free
        arena_release(s.arena);
        return;
    }
    s.serial = ++g_submitted;
    s.ring_end = g_head;
    s.write_backs = std::move(write_backs);
    // The dispatches were in a part that never ran: the buffers hold no results, and copying them back would put the
    // inputs (or older data) over guest memory.
    const bool has_first = s.split_part >= 0 && (s.queued >> s.split_part & 1);
    if (s.split_part >= 0 && !has_first) s.write_backs.clear();
    if (pipelined()) {
        // At most g_max_replays submits in flight, this one included: the oldest are waited for once this one is
        // queued (before, the rest waited behind them and the GPU idled between the two parts).
        struct Throttle {
            Slot& s;
            ~Throttle() {
                if (!s.replay) return;
                bool waited = false;
                while (replays_in_flight() > g_max_replays && retire_oldest()) waited = true;
                g_stats.throttled += waited;
            }
        } throttle{s};
        // Debug features read this submit's results right after it: all of it is waited for. Otherwise only compute
        // results are: they are in the first part when the split came after the last dispatch that wrote storage.
        if (wait_done) {
            retire_through(s.serial);
        } else if (!s.write_backs.empty()) {
            if (has_first && has_last && replay::written_bind_count() == s.binds_at_split) {
                VkFence fences[kMaxParts];
                wait_fences(fences, queued_fences(s, uint32_t(s.split_part) + 1, fences));
                apply_write_backs(s);
                g_stats.waited_first++;
            } else {
                retire_through(s.serial);
                g_stats.waited_whole++;
            }
        }
        return;
    }
    if (!s.write_backs.empty()) g_barrier = s.serial;
    // NX_ASYNC_COMPUTE_WAIT=1: submits with compute results are waited for at once, as synchronously (the game then
    // finds them in its memory right after nvnQueueSubmitCommands, without waiting on a sync).
    static const bool compute_wait = std::getenv("NX_ASYNC_COMPUTE_WAIT") != nullptr;
    if (wait_done || (compute_wait && !s.write_backs.empty())) retire_through(s.serial);
}

void frame_wait_all() {
    retire_through(g_submitted);
    for (uint32_t k = 0; k < g_slot_count; k++) janitor_wait(g_slots[k].reset_done);
}

uint64_t frame_upload_used() { return g_head - g_begin; }
uint64_t frame_ring_size() { return async_gpu() ? g_ring_size : 0; }
VkBuffer frame_ring_buffer() { return g_ring; }

void frame_log(uint64_t frames) {
    gpu_busy_log(frames);
    if (uint64_t waits = g_game_waits.exchange(0))
        log("nvn/vk: the game's waits (syncs, finish, pool invalidate/finalize): %llu blocked, %.2f ms per frame",
            (unsigned long long)waits, double(g_game_wait_ns.exchange(0)) / 1e6 / double(frames));
    if (g_staging_count || g_arena_blocks_created)
        log("nvn/vk: staging: %llu buffers, %.1f MB, %llu arena blocks, %.1f MB created over %llu frames",
            (unsigned long long)g_staging_count, double(g_staging_bytes) / 1e6,
            (unsigned long long)g_arena_blocks_created, double(g_arena_bytes_created) / 1e6,
            (unsigned long long)frames);
    g_staging_count = g_staging_bytes = g_arena_blocks_created = g_arena_bytes_created = 0;
    if (g_persistent_count)
        log("nvn/vk: persistent: %llu ranges, %.1f MB over %llu frames (%.1f ranges, %.2f MB per frame); arena %zu "
            "blocks, %llu free (%.1f MB)",
            (unsigned long long)g_persistent_count, double(g_persistent_bytes) / 1e6, (unsigned long long)frames,
            double(g_persistent_count) / double(frames), double(g_persistent_bytes) / 1e6 / double(frames),
            g_arena_all.size(), (unsigned long long)g_arena_free.size(), double(g_arena_free_bytes) / 1e6);
    g_persistent_count = g_persistent_bytes = 0;
    ImageMemoryStats im = image_memory_stats();
    image_hold_stats(im);
    log("nvn/vk: memory: images %.1f MB (%llu live: rendered %.1f MB/%llu, uploaded-only %.1f MB/%llu, other %.1f "
        "MB/%llu; evicted %llu, %.1f MB), staging %.1f MB (%llu buffers), shaders %zu cached",
        double(image_live_bytes()) / 1e6, (unsigned long long)image_live_count(), double(im.rendered_bytes) / 1e6,
        (unsigned long long)im.rendered_count, double(im.sampled_bytes) / 1e6, (unsigned long long)im.sampled_count,
        double(im.other_bytes) / 1e6, (unsigned long long)im.other_count, (unsigned long long)im.evicted_count,
        double(im.evicted_bytes) / 1e6, double(g_staging_live_bytes.load()) / 1e6,
        (unsigned long long)g_staging_live_count.load(), shader_cache_count());
    log("nvn/vk: images: live %.1f MB/%llu = tex %.1f MB/%llu, reusable %.1f MB/%llu, grave %.1f MB/%llu, orphan %.1f "
        "MB/%llu; bc-decoded %.1f MB/%llu; built %llu (%.1f MB) / freed %llu (%.1f MB) / failed %llu",
        double(im.live_bytes) / 1e6, (unsigned long long)im.live_count,
        double(im.tex_bytes) / 1e6, (unsigned long long)im.tex_count,
        double(im.reusable_bytes) / 1e6, (unsigned long long)im.reusable_count,
        double(im.grave_bytes) / 1e6, (unsigned long long)im.grave_count,
        double(im.orphan_bytes) / 1e6, (unsigned long long)im.orphan_count,
        double(im.bc_bytes) / 1e6, (unsigned long long)im.bc_count,
        (unsigned long long)im.built_count, double(im.built_bytes) / 1e6,
        (unsigned long long)im.freed_count, double(im.freed_bytes) / 1e6,
        (unsigned long long)im.build_failures,
        (unsigned long long)im.evicted_rendered_count, double(im.evicted_rendered_bytes) / 1e6);
    image_log_details();
    guest_mem_log();
    command_memory_log();
    shader_cache_log();
    nx_vamm_sweep();
    if (!pipelined() || !g_stats.submits) return;
    const Stats& t = g_stats;
    log("nvn/vk: pipelined: %llu submits, %llu split (first part: %.0f%% of the replay), write-backs after the first "
        "part %llu, after the whole submit %llu, %llu waited for the oldest in flight, %llu chunks queued early, "
        "%llu ring flushes",
        (unsigned long long)t.submits, (unsigned long long)t.splits,
        t.replay_ns ? 100.0 * double(t.first_ns) / double(t.replay_ns) : 0.0, (unsigned long long)t.waited_first,
        (unsigned long long)t.waited_whole, (unsigned long long)t.throttled, (unsigned long long)t.chunks,
        (unsigned long long)t.flushes);
    g_stats = {};
}

Upload staging_alloc_impl(uint64_t size, bool& ok);  // below

Upload frame_upload_alloc(uint64_t size, uint64_t align) {
    // The upload does not fit without overwriting data earlier parts of this submit (or older submits) still read:
    // a staging buffer of its own for this upload, freed once its part completes, and the next command boundary
    // flushes the ring (frame_chunk). A staging buffer never wraps over live ring data (DEBUG-2 #72).
    bool staged = size > g_ring_size;
    uint64_t at = 0;
    if (!staged) {
        at = (g_head + align - 1) & ~(align - 1);
        if (at % g_ring_size + size > g_ring_size) at += g_ring_size - at % g_ring_size;  // never split: the next lap
        while (at + size > g_tail + g_ring_size) {  // the oldest submits' data is still read: wait for them
            if (!retire_oldest()) {
                staged = true;
                break;
            }
        }
    }
    if (!staged) {
        g_head = at + size;
        uint64_t off = at % g_ring_size;
        return {g_ring, off, g_ring_ptr + off};
    }
    bool ok = false;
    Upload u = staging_alloc_impl(size, ok);
    if (!ok) {
        log("nvn/vk: staging allocation failed for %llu bytes (ring %llu bytes): cannot upload",
            (unsigned long long)size, (unsigned long long)g_ring_size);
        std::abort();
    }
    if (g_current) g_current->need_flush = true;
    return u;
}

VkDescriptorSet frame_descriptor_set(VkDescriptorSetLayout layout) {
    if (!g_current) return VK_NULL_HANDLE;
    Slot& s = *g_current;
    s.descriptors_used = true;
    return alloc_descriptor_set(s.descriptors, layout);
}

// nvn.h: what nvnQueueFenceSync records and nvnSyncWait / nvnQueueFinish wait for. The synchronous path has nothing
// in flight when the game gets control back: 0, and no wait. Pipelined submits are in flight, but nothing the game
// can observe depends on them: compute results are in guest memory when gpu_submit returns, the GPU reads its inputs
// from the ring (never from guest memory), and images, descriptor pools and ring stretches are kept until their
// submit is retired. So it is 0 there too, and those calls neither wait nor take the GPU lock.
uint64_t gpu_serial() { return async_gpu() && !pipelined() ? g_submitted.load() : 0; }
uint64_t gpu_write_back_serial() { return async_gpu() && !pipelined() ? g_barrier.load() : 0; }

bool gpu_wait(uint64_t serial) {
    if (!serial || pipelined() || g_completed >= serial) return false;
    uint64_t t0 = plat::monotonic_ns();
    std::lock_guard lk(gpu_lock());
    if (g_completed < serial) retire_through(serial);
    g_game_waits++, g_game_wait_ns += plat::monotonic_ns() - t0;
    return true;
}

void free_retired_images(uint64_t completed) {
    std::vector<std::shared_ptr<GpuImage>> dead;
    {
        std::lock_guard lk(g_grave_lock);
        g_reuse_clock++;  // once per submit and present
        for (auto it = g_reusable.begin(); it != g_reusable.end();)
            if (it->second.first + 8 < g_reuse_clock) {
                g_grave.push_back({g_submitted + 1, std::move(it->second.second)});
                it = g_reusable.erase(it);
            } else {
                ++it;
            }
        if (g_reuse_clock % 3600 == 0 && g_reused) log("nvn/vk: %llu images reused", (unsigned long long)g_reused);
        auto done = std::stable_partition(g_grave.begin(), g_grave.end(),
                                          [&](const auto& e) { return e.first > completed; });
        for (auto it = done; it != g_grave.end(); ++it) dead.push_back(std::move(it->second));
        g_grave.erase(done, g_grave.end());
    }
    std::vector<Staging> staging;
    {
        std::lock_guard lk(g_grave_lock);
        auto first = std::stable_partition(g_staging.begin(), g_staging.end(),
                                           [&](const Staging& e) { return e.release > completed; });
        for (auto it = first; it != g_staging.end(); ++it) staging.push_back(*it);
        g_staging.erase(first, g_staging.end());
    }
    for (const Staging& st : staging) destroy_staging(st);
    for (auto& img : dead) {
        if (!img || (!img->image && !img->memory)) continue;
        if (img.use_count() > 1) continue;  // another live texture shares it (image_of): freed with the last one
        forget_image_views(*img);
        if (img->view) p_vkDestroyImageView(vk_device(), img->view, nullptr);
        if (img->image) p_vkDestroyImage(vk_device(), img->image, nullptr);
        if (img->memory) {
            note_image_freed(img->alloc_size);
            p_vkFreeMemory(vk_device(), img->memory, nullptr);
        }
        img->image = VK_NULL_HANDLE, img->memory = VK_NULL_HANDLE, img->view = VK_NULL_HANDLE, img->alloc_size = 0;
    }
}

// A GpuImage whose backing resources were taken off a live (cold, evicted) image (nvn_image.cpp): freed once no
// submit can still use them, like those of destroyed textures below.
void defer_image_release(std::shared_ptr<GpuImage> img) {
    std::lock_guard lk(g_grave_lock);
    g_grave.push_back({g_submitted + 1, std::move(img)});
}

// Images of destroyed textures are freed once no submit can use them: the one being recorded now included (a replay
// on another thread may hold it), hence the serial after the last submitted. Before the graveyard no image was ever
// freed: the opening creates textures continuously and the process reached 85 GB (the machine froze).
Texture::~Texture() {
    if (watched) plat::write_watch_remove(memory);
    if (!image) return;
    std::lock_guard lk(g_grave_lock);
    if (image->rendered && image->image && memory) {
        auto& slot = g_reusable[reuse_key(*this)];
        if (slot.second) g_grave.push_back({g_submitted + 1, std::move(slot.second)});
        slot = {g_reuse_clock, std::move(image)};
        return;
    }
    g_grave.push_back({g_submitted + 1, std::move(image)});
}

// Ownership breakdown of the images still holding Vulkan memory: live (g_image_live_*), referenced by a live
// Texture (tex), waiting in g_reusable / g_grave, and orphan (in g_all_images but held by nothing above).
// Called under no lock from the frame log; each sub-scan takes only one lock at a time to avoid lock ordering.
void image_hold_stats(ImageMemoryStats& s) {
    s.live_bytes = g_image_live_bytes.load();
    s.live_count = g_image_live_count.load();
    // reusable and graveyard images, collected as raw pointers (one lock only).
    std::set<GpuImage*> reserved;
    {
        std::lock_guard lk(g_grave_lock);
        for (auto& [k, v] : g_reusable)
            if (v.second && v.second->image && v.second->alloc_size) {
                s.reusable_count++, s.reusable_bytes += v.second->alloc_size;
                reserved.insert(v.second.get());
            }
        for (auto& e : g_grave)
            if (e.second && e.second->image && e.second->alloc_size) {
                s.grave_count++, s.grave_bytes += e.second->alloc_size;
                reserved.insert(e.second.get());
            }
    }
    // live textures: images referenced by at least one live Texture object.
    std::set<GpuImage*> held;
    {
        std::shared_lock lk(objects_lock());
        for (auto& [guest, obj] : objects()) {
            auto* t = dynamic_cast<Texture*>(obj.get());
            if (!t) continue;
            s.texture_objects++;
            if (!t->image || !t->image->image || !t->image->alloc_size) continue;
            GpuImage* p = t->image.get();
            if (held.insert(p).second) {
                s.tex_count++, s.tex_bytes += p->alloc_size;
                if (p->bc_decoded) s.bc_bytes += p->alloc_size, s.bc_count++;
            }
        }
    }
    // orphan: live images in g_all_images held by neither a texture nor the graveyard/reusable.
    for (auto& w : g_all_images)
        if (auto img = w.lock(); img && img->image && img->alloc_size) {
            GpuImage* p = img.get();
            if (held.count(p) || reserved.count(p)) continue;
            s.orphan_count++, s.orphan_bytes += img->alloc_size;
        }
}

// A host-visible buffer of its own: for a big texture upload that does not fit the ring without overwriting data its
// part still reads (DEBUG-2 #72). Released when the submit that uses it retires; an upload's buffer earlier, once
// its part completes.
Upload staging_alloc_impl(uint64_t size, bool& ok) {
    ok = false;
    g_staging_count++, g_staging_bytes += size;
    VkDevice d = vk_device();
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (p_vkCreateBuffer(d, &bi, nullptr, &buffer) != VK_SUCCESS) return {};
    VkMemoryRequirements req{};
    p_vkGetBufferMemoryRequirements(d, buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* p = nullptr;
    if (p_vkAllocateMemory(d, &ai, nullptr, &memory) != VK_SUCCESS || p_vkBindBufferMemory(d, buffer, memory, 0) ||
        p_vkMapMemory(d, memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        p_vkDestroyBuffer(d, buffer, nullptr);
        if (memory) p_vkFreeMemory(d, memory, nullptr);
        return {};
    }
    Staging st;
    st.release = g_submitted + 1;
    st.owner = g_current;
    st.part = g_current ? g_current->part : 0;
    st.buffer = buffer;
    st.memory = memory;
    st.size = req.size;
    {
        std::lock_guard lk(g_grave_lock);
        g_staging.push_back(st);
    }
    g_staging_live_bytes += req.size;
    g_staging_live_count++;
    ok = true;
    return {buffer, 0, static_cast<uint8_t*>(p)};
}

Upload staging_alloc(uint64_t size) {
    bool ok = false;
    Upload u = staging_alloc_impl(size, ok);
    if (ok) return u;
    return upload_alloc(size, 16);
}

// Lives until the submit using it retires (compute-written storage, nvn_written.cpp), or until the end of the
// synchronous submit (persistent_release_sync). Allocated from the reusable arena above, alignment included.
// Shield: the arena uses kArenaBlockSize=2 MiB / kArenaRetainBytes=32 MiB (defined above).
// Other platforms use the same defaults; NX_TARGET_SHIELD guards device-specific tuning.
Upload persistent_alloc(uint64_t size, uint64_t align) {
    ArenaUse& a = g_current ? g_current->arena : g_sync_arena;
    if (!align) align = 1;
    uint64_t off = (a.used + align - 1) / align * align;
    if (!a.cur || off + size > a.cur->size) {
        ArenaBlock* b = arena_take_block(size);
        if (!b) {
            log("nvn/vk: persistent allocation failed for %llu bytes", (unsigned long long)size);
            std::abort();
        }
        a.blocks.push_back(b);
        a.cur = b, a.used = 0, off = 0;  // block starts are aligned to every offset alignment
    }
    a.used = off + size;
    g_persistent_count++, g_persistent_bytes += size;
    return {a.cur->buffer, off, a.cur->ptr + off};
}

void persistent_release_sync() { arena_release(g_sync_arena); }

std::shared_ptr<GpuImage> reuse_image(const Texture& t) {
    // Off unless NX_IMAGE_REUSE=1: a CPU-written texture placed over a freed render target's memory would sample the
    // old render, and swizzle/alpha_from_r come from the old texture (review of #34). The pass breaks it avoided came
    // mostly from destroyed pool textures (fixed separately).
    // On by default (NX_IMAGE_REUSE=0 turns it off): the course's player samples AO/ambient targets of a destroyed
    // texture object two frames later (DEBUG.md #39); without the reused image they were black (a dark Mario).
    static const bool off = [] {
        const char* e = std::getenv("NX_IMAGE_REUSE");
        return e && e[0] == '0';
    }();
    if (!t.memory || off) return nullptr;
    std::lock_guard lk(g_grave_lock);
    auto it = g_reusable.find(reuse_key(t));
    if (it == g_reusable.end()) return nullptr;
    std::shared_ptr<GpuImage> img = std::move(it->second.second);
    g_reusable.erase(it);
    g_reused++;
    return img;
}

}  // namespace nx::nvn
