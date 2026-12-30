// Non-Android fallback for the Rust VAMM policy/bookkeeping (runtime/src/vamm.rs).
// Keeps the same disabled-by-default P2 behaviour and C ABI (nx/vamm_ffi.h).
//
// WARNING (before enabling P2): the fault path runs in the SIGSEGV handler and takes a
// std::mutex, as the previous C++ implementation did. It is not async-signal-safe and P2 stays
// off by default until that path is redesigned.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <nx/runtime.h>
#include <nx/vamm_ffi.h>

#include "platform.h"

namespace {

constexpr uint64_t kSweepIntervalNs = 5'000'000'000ull;

struct VammBlock {
    uint64_t size = 0;
    uint64_t alloc_ns = 0;
    uint64_t last_access_ns = 0;  // last known access (allocation or fault)
    bool protected_ = false;       // pages currently PROT_NONE
};

std::atomic<bool> g_vamm_enabled{false};
uint64_t g_vamm_idle_ns = 0;      // seconds -> nanoseconds, 0 disables protection
uint64_t g_vamm_protect_ns = 0;   // seconds -> nanoseconds, 0 disables decommit of protected blocks
std::mutex g_vamm_lock;
std::map<uint64_t, VammBlock> g_vamm_blocks;  // addr -> block
uint64_t g_vamm_last_sweep = 0;
uint64_t g_vamm_protected_count = 0, g_vamm_protected_bytes = 0;
uint64_t g_vamm_decommitted_count = 0, g_vamm_decommitted_bytes = 0;

uint64_t env_seconds_ns(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
    double s = std::atof(e);
    if (!(s > 0) || !std::isfinite(s)) return 0;
    double ns = s * 1e9;
    return ns >= double(UINT64_MAX) ? UINT64_MAX : uint64_t(ns);
}

uint64_t page_size() {
    static const uint64_t p = [] {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return uint64_t(si.dwPageSize ? si.dwPageSize : 4096);
#else
        long v = sysconf(_SC_PAGESIZE);
        return v > 0 ? uint64_t(v) : 4096ull;
#endif
    }();
    return p;
}

struct PageRange {
    uint64_t start = 0;
    uint64_t len = 0;
};

PageRange page_bounds(uint64_t addr, uint64_t size) {
    uint64_t ps = page_size();
    if (ps <= 1) return {addr, size};
    uint64_t mask = ps - 1;
    uint64_t start = addr & ~mask;
    uint64_t end = (addr + size + mask) & ~mask;
    if (end < start) end = start;
    return {start, end - start};
}

enum class Protection { None, ReadWrite };

bool set_protection(uint64_t addr, uint64_t len, Protection p) {
#if defined(_WIN32)
    DWORD old = 0;
    DWORD prot = p == Protection::None ? PAGE_NOACCESS : PAGE_READWRITE;
    return VirtualProtect(reinterpret_cast<void*>(addr), size_t(len), prot, &old) != 0;
#else
    int prot = p == Protection::None ? PROT_NONE : (PROT_READ | PROT_WRITE);
    return mprotect(reinterpret_cast<void*>(addr), size_t(len), prot) == 0;
#endif
}

void note_protected(uint64_t size) {
    g_vamm_protected_count++;
    g_vamm_protected_bytes += size;
}

void forget_protected(uint64_t size) {
    if (g_vamm_protected_count) g_vamm_protected_count--;
    g_vamm_protected_bytes = g_vamm_protected_bytes > size ? g_vamm_protected_bytes - size : 0;
}

}  // namespace

extern "C" void nx_vamm_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        g_vamm_idle_ns = env_seconds_ns("NX_VAMM_IDLE_SECONDS");
        g_vamm_protect_ns = env_seconds_ns("NX_VAMM_PROTECT_SECONDS");
        bool on = g_vamm_idle_ns > 0 || g_vamm_protect_ns > 0;
        g_vamm_enabled.store(on, std::memory_order_release);
        if (on)
            nx::log("vamm: enabled (idle %.3f s, protect %.3f s)", double(g_vamm_idle_ns) / 1e9,
                    double(g_vamm_protect_ns) / 1e9);
        else
            nx::log("vamm: disabled (P2 off by default; NX_VAMM_IDLE_SECONDS / NX_VAMM_PROTECT_SECONDS unset or 0)");
    });
}

extern "C" void nx_vamm_track_map(uint64_t addr, uint64_t size) {
    if (!g_vamm_enabled.load(std::memory_order_acquire)) return;
    uint64_t now = nx::plat::monotonic_ns();
    std::lock_guard lk(g_vamm_lock);
    auto it = g_vamm_blocks.find(addr);
    if (it != g_vamm_blocks.end() && it->second.protected_) forget_protected(it->second.size);
    g_vamm_blocks[addr] = VammBlock{size, now, now, false};
}

extern "C" void nx_vamm_track_unmap(uint64_t addr) {
    if (!g_vamm_enabled.load(std::memory_order_acquire)) return;
    std::lock_guard lk(g_vamm_lock);
    auto it = g_vamm_blocks.find(addr);
    if (it != g_vamm_blocks.end()) {
        if (it->second.protected_) forget_protected(it->second.size);
        g_vamm_blocks.erase(it);
    }
}

extern "C" bool nx_vamm_fault(void* at) {
    if (!g_vamm_enabled.load(std::memory_order_acquire)) return false;
    uint64_t a = reinterpret_cast<uint64_t>(at);
    uint64_t now = nx::plat::monotonic_ns();
    std::lock_guard lk(g_vamm_lock);
    auto it = g_vamm_blocks.upper_bound(a);
    if (it == g_vamm_blocks.begin()) return false;
    --it;
    uint64_t addr = it->first;
    VammBlock& b = it->second;
    if (a < addr || a >= addr + b.size) return false;
    b.last_access_ns = now;
    if (b.protected_) {
        PageRange r = page_bounds(addr, b.size);
        if (set_protection(r.start, r.len, Protection::ReadWrite)) {
            b.protected_ = false;
            forget_protected(b.size);
        }
    }
    return true;
}

extern "C" void nx_vamm_sweep() {
    if (!g_vamm_enabled.load(std::memory_order_acquire)) return;
    uint64_t now = nx::plat::monotonic_ns();
    uint64_t protected_now = 0, protected_bytes = 0;
    uint64_t decommitted_now = 0, decommitted_bytes = 0;
    uint64_t total_protected = 0, total_protected_bytes = 0;
    {
        std::lock_guard lk(g_vamm_lock);
        if (g_vamm_last_sweep && now - g_vamm_last_sweep < kSweepIntervalNs) return;  // max once per 5 s
        g_vamm_last_sweep = now;
        for (auto it = g_vamm_blocks.begin(); it != g_vamm_blocks.end();) {
            uint64_t addr = it->first;
            VammBlock& b = it->second;
            uint64_t idle = now > b.last_access_ns ? now - b.last_access_ns : 0;
            if (!b.protected_ && g_vamm_idle_ns > 0 && idle >= g_vamm_idle_ns) {
                // Protect the block's pages: first access will fault and refresh last_access.
                PageRange r = page_bounds(addr, b.size);
                if (set_protection(r.start, r.len, Protection::None)) {
                    b.protected_ = true;
                    note_protected(b.size);
                    protected_now++;
                    protected_bytes += b.size;
                }
            } else if (b.protected_ && g_vamm_protect_ns > 0 && idle >= g_vamm_protect_ns) {
                // Decommit for good: the block hasn't been touched even after being faulted back.
                PageRange r = page_bounds(addr, b.size);
                set_protection(r.start, r.len, Protection::ReadWrite);
                nx::decommit(addr, b.size);
                nx::vm_set(addr, b.size, nx::kMemFree, 0);
                forget_protected(b.size);
                g_vamm_decommitted_count++;
                g_vamm_decommitted_bytes += b.size;
                decommitted_now++;
                decommitted_bytes += b.size;
                it = g_vamm_blocks.erase(it);
                continue;
            }
            ++it;
        }
        total_protected = g_vamm_protected_count;
        total_protected_bytes = g_vamm_protected_bytes;
    }
    if (protected_now || decommitted_now) {
        nx::log("nvn/vk: vamm sweep: protected %llu blocks (%.1f MB), decommitted %llu blocks (%.1f MB); "
                "currently %llu protected (%.1f MB)",
                (unsigned long long)protected_now, double(protected_bytes) / 1e6,
                (unsigned long long)decommitted_now, double(decommitted_bytes) / 1e6,
                (unsigned long long)total_protected, double(total_protected_bytes) / 1e6);
    }
}
