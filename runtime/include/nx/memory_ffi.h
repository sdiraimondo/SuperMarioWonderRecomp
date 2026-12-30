// FFI declarations for the Rust port of memory.cpp.
// The Rust library exports these extern "C" functions; the C++ side (memory_bridge.cpp)
// implements the nx::* API by calling them.

#ifndef NX_MEMORY_FFI_H
#define NX_MEMORY_FFI_H

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// Mirror of nx::VmInfo from nx/runtime.h.
struct NxVmInfo {
    uint64_t addr;
    uint64_t size;
    uint32_t state;
    uint32_t perm;
};

// Memory states (mirror nx::MemState).
enum NxMemState : uint32_t {
    NxMemFree = 0x00,
    NxMemHeap = 0x05,
    NxMemAlias = 0x0E,
    NxMemInaccessible = 0x10,
};

// Initialize the guest address space (reserve all regions).
void nx_memory_init(void);

// The alias region base chosen by nx_memory_init().
uint64_t nx_memory_alias_base(void);

// Commit [addr, addr+size) as read/write. Returns true on success.
bool nx_memory_commit(uint64_t addr, uint64_t size);

// Decommit [addr, addr+size) (madvise DONTNEED + PROT_NONE; punch-holes the sparse file when the
// range is inside the file-backed alias region).
void nx_memory_decommit(uint64_t addr, uint64_t size);

// Allocate from the kernel region (TLS, stacks). Returns the allocated address.
uint64_t nx_memory_kernel_alloc(uint64_t size, uint64_t align);

// Set the memory state of [addr, addr+size).
void nx_memory_vm_set(uint64_t addr, uint64_t size, uint32_t state, uint32_t perm);

// Query the memory state at addr.
struct NxVmInfo nx_memory_vm_query(uint64_t addr);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NX_MEMORY_FFI_H
