// Guest address space on the host: fixed reserved ranges, commit on demand, and a Horizon-style memory map
// for svcQueryMemory.
#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

#include <nx/runtime.h>

#include "platform.h"

namespace nx {

uint64_t g_alias_base = kAliasBase;  // memory_init() moves it when kAliasBase is taken (Shield: linker64 sits there)

namespace {

std::mutex g_vm_lock;
std::map<uint64_t, VmInfo> g_vm;  // start -> block (non-overlapping; gaps are free)
uint64_t g_kernel_next = kKernelBase;

void reserve(uint64_t addr, uint64_t size, const char* what) {
    if (!plat::reserve(addr, size))
        fatal("cannot reserve %s at %llx (+%llx): the range is in use", what, (unsigned long long)addr,
              (unsigned long long)size);
}

// The first stretch of at least `size` bytes with no mapping at all in [lo, hi), read from /proc/self/maps;
// 0 when the process has no such gap. Used to place the alias region where the device left it free.
uint64_t find_free_gap(uint64_t lo, uint64_t hi, uint64_t size) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return 0;
    std::vector<std::pair<uint64_t, uint64_t>> m;
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long s = 0, e = 0;
        if (std::sscanf(line, "%llx-%llx", &s, &e) == 2) m.push_back({s, e});
    }
    std::fclose(f);
    std::sort(m.begin(), m.end());
    uint64_t cur = lo;
    for (auto& b : m) {
        if (b.second <= cur) continue;  // entirely below
        if (b.first >= hi) break;       // entirely above (sorted)
        if (b.first > cur) {
            uint64_t gap_end = std::min(b.first, hi);
            if (gap_end - cur >= size) return cur;
        }
        cur = std::max(cur, b.second);
        if (cur >= hi) break;
    }
    if (hi > cur && hi - cur >= size) return cur;
    return 0;
}

}  // namespace

void memory_init() {
    reserve(kModuleBase, 0x20000000, "modules");
    reserve(kHeapBase, kHeapMax, "heap");
#ifdef NX_TARGET_SHIELD
    // Shield: the alias region has a fixed base at 0xebad7000 and is file-backed
    // (wonder_alias_sparse). MAP_FIXED_NOREPLACE is used so that if something is
    // already mapped at that address, the range is refused and we fall back to
    // finding a free gap below the stack, as the Shield's linker64 lives at
    // 0x2d7… inside 0x20..0x30.
    if (!plat::reserve(kShieldAliasBase, kShieldAliasSize)) {
        // Something is mapped at kShieldAliasBase on this Shield device configuration:
        // take the first free gap of the same size below the stack region instead.
        g_alias_base = find_free_gap(kAddressSpaceBase, kStackBase, kAliasSize);
        if (!g_alias_base || !plat::reserve(g_alias_base, kAliasSize))
            fatal("cannot reserve alias at %llx (+%llx): the range is in use", (unsigned long long)kAliasBase,
                  (unsigned long long)kAliasSize);
        log("memory: Shield alias region %llx (+%llx) is in use on this device: using %llx (+%llx) instead",
            (unsigned long long)kShieldAliasBase, (unsigned long long)kShieldAliasSize,
            (unsigned long long)g_alias_base, (unsigned long long)kAliasSize);
    } else {
        g_alias_base = kShieldAliasBase;
        log("memory: Shield alias region reserved at 0x%llx (+%llx KiB)",
            (unsigned long long)kShieldAliasBase, (unsigned long long)kShieldAliasSize / 1024);
    }
#else
    // Portable: try the default alias base first; if occupied, fall back to finding
    // a free gap below the stack region. This applies to other Android devices and
    // desktop Linux hosts.
    if (!plat::reserve(kAliasBase, kAliasSize)) {
        // Something is mapped at kAliasBase on this device: the Shield's 4.9 kernel puts linker64 at 0x2d7…,
        // inside 0x20..0x30 (and there MAP_FIXED_NOREPLACE acts as a hint, so an occupied range is refused).
        // The guest learns the alias region from svcGetInfo, so take the first free gap of the same size
        // below the stack region instead.
        g_alias_base = find_free_gap(kAddressSpaceBase, kStackBase, kAliasSize);
        if (!g_alias_base || !plat::reserve(g_alias_base, kAliasSize))
            fatal("cannot reserve alias at %llx (+%llx): the range is in use", (unsigned long long)kAliasBase,
                  (unsigned long long)kAliasSize);
        log("memory: alias region %llx (+%llx) is in use on this device: using %llx (+%llx) instead",
            (unsigned long long)kAliasBase, (unsigned long long)kAliasSize, (unsigned long long)g_alias_base,
            (unsigned long long)kAliasSize);
    }
#endif
    reserve(kStackBase, kStackSize, "stack");
    reserve(kKernelBase, kKernelSize, "kernel");
    // The thunk range only names HLE functions: calls to it are dispatched by address (loader.cpp) and nothing is ever
    // mapped, read or run there, so a host mapping already in it is harmless. On a POCO F6 (Android 15, Adreno 735,
    // Xiaomi 24069PC21G) something sat at 0x6F00000000 and this was fatal: the app closed as soon as the game started.
    if (!plat::reserve(kThunkBase, kThunkSize))
        log("memory: thunk range %llx (+%llx) already in use on this device: not reserved (only an address range for "
            "HLE calls, never mapped)", (unsigned long long)kThunkBase, (unsigned long long)kThunkSize);
    // Only the alias and stack regions are free for the guest to pick addresses in (nn::os maps shared memory,
    // transfer memory and thread stacks at random free addresses); everything else is reported inaccessible.
    uint64_t end = kAddressSpaceBase + kAddressSpaceSize;
    vm_set(kAddressSpaceBase, g_alias_base - kAddressSpaceBase, kMemInaccessible, 0);
    if (g_alias_base + kAliasSize < kStackBase)  // Android: the alias sits below the modules (runtime.h)
        vm_set(g_alias_base + kAliasSize, kStackBase - (g_alias_base + kAliasSize), kMemInaccessible, 0);
    vm_set(kStackBase + kStackSize, end - (kStackBase + kStackSize), kMemInaccessible, 0);
}

bool commit(uint64_t addr, uint64_t size) {
    return plat::commit(addr, size);
}

void decommit(uint64_t addr, uint64_t size) {
    plat::decommit(addr, size);
}

uint64_t kernel_alloc(uint64_t size, uint64_t align) {
    std::lock_guard lk(g_vm_lock);
    uint64_t a = (g_kernel_next + align - 1) & ~(align - 1);
    size = (size + 0xFFF) & ~0xFFFull;
    if (a + size > kKernelBase + kKernelSize) fatal("kernel region exhausted");
    g_kernel_next = a + size;
    if (!commit(a, size)) fatal("kernel_alloc commit failed");
    return a;
}

void vm_set(uint64_t addr, uint64_t size, uint32_t state, uint32_t perm) {
    std::lock_guard lk(g_vm_lock);
    uint64_t end = addr + size;
    // Cut overlapping blocks.
    auto it = g_vm.lower_bound(addr);
    if (it != g_vm.begin()) {
        auto p = std::prev(it);
        if (p->second.addr + p->second.size > addr) it = p;
    }
    while (it != g_vm.end() && it->second.addr < end) {
        VmInfo b = it->second;
        it = g_vm.erase(it);
        if (b.addr < addr) g_vm[b.addr] = {b.addr, addr - b.addr, b.state, b.perm};
        if (b.addr + b.size > end) g_vm[end] = {end, b.addr + b.size - end, b.state, b.perm};
    }
    if (state != kMemFree) g_vm[addr] = {addr, size, state, perm};
}

VmInfo vm_query(uint64_t addr) {
    std::lock_guard lk(g_vm_lock);
    auto it = g_vm.upper_bound(addr);
    uint64_t gap_end = it == g_vm.end() ? kAddressSpaceBase + kAddressSpaceSize : it->first;
    if (it != g_vm.begin()) {
        auto p = std::prev(it);
        if (addr < p->second.addr + p->second.size) return p->second;
        uint64_t gap_start = p->second.addr + p->second.size;
        return {gap_start, gap_end - gap_start, kMemFree, 0};
    }
    uint64_t gap_start = addr < kAddressSpaceBase ? 0 : kAddressSpaceBase;
    if (addr < kAddressSpaceBase) gap_end = kAddressSpaceBase;
    return {gap_start, gap_end - gap_start, kMemFree, 0};
}

}  // namespace nx
