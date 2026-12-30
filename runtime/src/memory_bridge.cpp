// Bridge between the existing C++ nx:: memory API and the Rust port in memory.rs.
// Each nx::* function delegates to the corresponding nx_memory_* extern "C" function.
// This allows memory.cpp to be replaced incrementally by the Rust implementation.

#include <nx/runtime.h>
#include <nx/memory_ffi.h>

#include "platform.h"

namespace nx {

uint64_t g_alias_base = kAliasBase;  // mirrors the Rust static G_ALIAS_BASE

// Called from Rust (memory.rs) to log diagnostics on the host.
extern "C" void nx_memory_log(const char* msg) {
    nx::log("%s", msg);
}

void memory_init() {
    nx_memory_init();
    // The Rust side moves the alias region when kAliasBase is occupied (Shield: linker64);
    // keep the C++ g_alias_base in sync, since svcGetInfo and kernel accounting read it.
    // On Shield, kAliasBase is kShieldAliasBase (see memory.cpp: NX_TARGET_SHIELD guard).
    g_alias_base = nx_memory_alias_base();
}

bool commit(uint64_t addr, uint64_t size) {
    return nx_memory_commit(addr, size);
}

void decommit(uint64_t addr, uint64_t size) {
    nx_memory_decommit(addr, size);
}

uint64_t kernel_alloc(uint64_t size, uint64_t align) {
    return nx_memory_kernel_alloc(size, align);
}

void vm_set(uint64_t addr, uint64_t size, uint32_t state, uint32_t perm) {
    nx_memory_vm_set(addr, size, state, perm);
}

struct VmInfo vm_query(uint64_t addr) {
    NxVmInfo info = nx_memory_vm_query(addr);
    return VmInfo{info.addr, info.size, info.state, info.perm};
}

}  // namespace nx
