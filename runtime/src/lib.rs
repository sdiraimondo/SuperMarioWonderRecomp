// Rust runtime pieces shared by the C++ runtime on Android (linked as a staticlib).
//
// memory: guest address space, commit/decommit and Horizon-style memory map (fallback: memory.cpp).
// vamm:   policy and accounting for MapPhysicalMemory blocks, P2 disabled by default
//         (fallback on non-Android: vamm_fallback.cpp).

pub mod memory;
pub mod vamm;
