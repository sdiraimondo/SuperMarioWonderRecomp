// C ABI for the VAMM (MapPhysicalMemory) policy and bookkeeping.
// Android: implemented in Rust (runtime/src/vamm.rs, linked in libwonder_runtime.a).
// Other hosts: implemented in vamm_fallback.cpp with the same disabled-by-default behaviour.
#ifndef NX_VAMM_FFI_H
#define NX_VAMM_FFI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Parse/cache NX_VAMM_IDLE_SECONDS and NX_VAMM_PROTECT_SECONDS and log the state.
// P2 is off unless one of the values is positive.
void nx_vamm_init(void);

// Track a VAMM block allocated/freed by MapPhysicalMemory/UnmapPhysicalMemory (no-op when P2 is off).
void nx_vamm_track_map(uint64_t addr, uint64_t size);
void nx_vamm_track_unmap(uint64_t addr);

// Cold-block sweep, called periodically from the frame log (rate-limited to one every 5 s).
void nx_vamm_sweep(void);

// Called from the SIGSEGV/SIGBUS handler: true if `at` belongs to a tracked VAMM block.
// For a protected block, makes it writable again and refreshes its last-access time.
bool nx_vamm_fault(void* at);

#ifdef __cplusplus
}
#endif

#endif  // NX_VAMM_FFI_H
