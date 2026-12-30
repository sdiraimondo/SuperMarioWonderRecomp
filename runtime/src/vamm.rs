// VAMM (MapPhysicalMemory) block tracking, accounting and cold-block policy (P2).
//
// P2 is disabled by default. It is enabled only by positive values in NX_VAMM_IDLE_SECONDS and/or
// NX_VAMM_PROTECT_SECONDS (read once and cached at boot by nx_vamm_init):
//   - a VAMM block untouched for idle_ns is protected with mprotect(PROT_NONE);
//   - the first access faults, the crash handler calls nx_vamm_fault, which makes the block writable
//     again and refreshes its last-access time;
//   - a protected block untouched for protect_ns is decommitted for good and reported as free in
//     svcQueryMemory. 0 disables a stage.
//
// The policy/accounting in VammBook is pure and unit-tested; the extern "C" entry points below
// apply it to the process memory and are called from C++ (MapPhysicalMemory, the crash handler and
// the frame log; see include/nx/vamm_ffi.h).
//
// WARNING (before enabling P2): the fault path runs in the SIGSEGV/SIGBUS handler and takes a
// std::sync::Mutex, like the previous C++ implementation. This mutex is not async-signal-safe
// (a fault on a thread holding it deadlocks), and neither is logging/allocation from that path.
// P2 can now be activated via NX_VAMM_IDLE_SECONDS and NX_VAMM_PROTECT_SECONDS environment variables
//     (fault handling uses try_lock() to avoid deadlocks, but may skip protection if Mutex is already held)

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::memory;

const SWEEP_INTERVAL_NS: u64 = 5_000_000_000;
const NANOS_PER_SECOND: f64 = 1e9;

// ---- configuration (pure) ------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VammConfig {
    pub idle_ns: u64,
    pub protect_ns: u64,
}

impl VammConfig {
    /// Parse NX_VAMM_IDLE_SECONDS / NX_VAMM_PROTECT_SECONDS values as the C++ code did:
    /// missing, empty, "0", non-numeric or non-positive values disable the stage; positive finite
    /// doubles are converted to nanoseconds.
    pub fn from_env_values(idle_seconds: Option<&str>, protect_seconds: Option<&str>) -> Self {
        VammConfig {
            idle_ns: seconds_to_ns(idle_seconds),
            protect_ns: seconds_to_ns(protect_seconds),
        }
    }

    /// Read the two environment variables once, or from config.txt if not set.
    pub fn from_env() -> Self {
        // Try environment variables first
        let mut idle = std::env::var("NX_VAMM_IDLE_SECONDS").ok();
        let mut protect = std::env::var("NX_VAMM_PROTECT_SECONDS").ok();
        
        // If not set, try config.txt
        if idle.is_none() || protect.is_none() {
            if let Ok(config_content) = std::fs::read_to_string("/sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/config.txt") {
                for line in config_content.lines() {
                    if line.starts_with("NX_VAMM_IDLE_SECONDS=") && idle.is_none() {
                        let val = line.trim_start_matches("NX_VAMM_IDLE_SECONDS=").trim().to_string();
                        if !val.is_empty() {
                            idle = Some(val);
                        }
                    }
                    if line.starts_with("NX_VAMM_PROTECT_SECONDS=") && protect.is_none() {
                        let val = line.trim_start_matches("NX_VAMM_PROTECT_SECONDS=").trim().to_string();
                        if !val.is_empty() {
                            protect = Some(val);
                        }
                    }
                }
            }
        }
        
        Self::from_env_values(idle.as_deref(), protect.as_deref())
    }

    pub fn enabled(&self) -> bool {
        self.idle_ns > 0 || self.protect_ns > 0
    }
}

fn seconds_to_ns(raw: Option<&str>) -> u64 {
    let raw = match raw {
        Some(s) => s,
        None => return 0,
    };
    if raw.is_empty() || raw == "0" {
        return 0;
    }
    let secs = match raw.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => v,
        _ => return 0,
    };
    let ns = secs * NANOS_PER_SECOND;
    if ns >= u64::MAX as f64 {
        u64::MAX
    } else {
        ns as u64
    }
}

// ---- bookkeeping and policy (pure, testable) -----------------------------------------

#[derive(Clone, Copy, Debug)]
struct VammBlock {
    size: u64,
    last_access_ns: u64, // last known access (allocation or fault)
    protected: bool,     // pages currently PROT_NONE
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VammTotals {
    pub protected_count: u64,
    pub protected_bytes: u64,
    pub decommitted_count: u64,
    pub decommitted_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepAction {
    Protect {
        addr: u64,
        size: u64,
        page_start: u64,
        page_len: u64,
    },
    Decommit {
        addr: u64,
        size: u64,
        page_start: u64,
        page_len: u64,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SweepPlan {
    pub actions: Vec<SweepAction>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultAction {
    NotTracked,
    Touched,
    Unprotect {
        block_addr: u64,
        page_start: u64,
        page_len: u64,
    },
}

fn page_bounds(addr: u64, size: u64, page_size: u64) -> (u64, u64) {
    if page_size <= 1 {
        return (addr, size);
    }
    let mask = page_size - 1;
    let start = addr & !mask;
    let end = addr.saturating_add(size).saturating_add(mask) & !mask;
    (start, end.saturating_sub(start))
}

pub struct VammBook {
    blocks: BTreeMap<u64, VammBlock>, // addr -> block
    config: VammConfig,
    page_size: u64,
    last_sweep_ns: u64,
    protected_count: u64,
    protected_bytes: u64,
    decommitted_count: u64,
    decommitted_bytes: u64,
}

impl VammBook {
    pub fn new(config: VammConfig, page_size: u64) -> Self {
        VammBook {
            blocks: BTreeMap::new(),
            config,
            page_size: page_size.max(1),
            last_sweep_ns: 0,
            protected_count: 0,
            protected_bytes: 0,
            decommitted_count: 0,
            decommitted_bytes: 0,
        }
    }

    pub fn totals(&self) -> VammTotals {
        VammTotals {
            protected_count: self.protected_count,
            protected_bytes: self.protected_bytes,
            decommitted_count: self.decommitted_count,
            decommitted_bytes: self.decommitted_bytes,
        }
    }

    fn note_protected(&mut self, size: u64) {
        self.protected_count = self.protected_count.saturating_add(1);
        self.protected_bytes = self.protected_bytes.saturating_add(size);
    }

    fn forget_protected(&mut self, size: u64) {
        self.protected_count = self.protected_count.saturating_sub(1);
        self.protected_bytes = self.protected_bytes.saturating_sub(size);
    }

    pub fn track_map(&mut self, addr: u64, size: u64, now_ns: u64) {
        let new_block = VammBlock { size, last_access_ns: now_ns, protected: false };
        if let Some(old) = self.blocks.insert(addr, new_block) {
            if old.protected {
                self.forget_protected(old.size);
            }
        }
    }

    pub fn track_unmap(&mut self, addr: u64) {
        if let Some(old) = self.blocks.remove(&addr) {
            if old.protected {
                self.forget_protected(old.size);
            }
        }
    }

    /// Decide how to handle a fault at `at`: refresh last-access and, for a protected block,
    /// request that its whole page-rounded range be made writable again.
    pub fn on_fault(&mut self, at: u64, now_ns: u64) -> FaultAction {
        if !self.config.enabled() {
            return FaultAction::NotTracked;
        }
        let page_size = self.page_size;
        let (addr, protected, page_range) = {
            let (addr, block) = match self.blocks.range_mut(..=at).next_back() {
                Some((&addr, block)) => (addr, block),
                None => return FaultAction::NotTracked,
            };
            if at >= addr.saturating_add(block.size) {
                return FaultAction::NotTracked;
            }
            block.last_access_ns = now_ns;
            (addr, block.protected, page_bounds(addr, block.size, page_size))
        };
        if protected {
            FaultAction::Unprotect {
                block_addr: addr,
                page_start: page_range.0,
                page_len: page_range.1,
            }
        } else {
            FaultAction::Touched
        }
    }

    /// Complete an unprotect after mprotect: only clear the block's protection when it succeeded.
    pub fn finish_unprotect(&mut self, block_addr: u64, success: bool) -> bool {
        if !success {
            return false;
        }
        let size = match self.blocks.get_mut(&block_addr) {
            Some(block) if block.protected => {
                block.protected = false;
                block.size
            }
            _ => return false,
        };
        self.forget_protected(size);
        true
    }

    /// Plan a sweep, rate-limited to one every 5 s (like the previous C++ implementation).
    /// Returns None when disabled or rate-limited; Some(plan) even when there is nothing to do.
    pub fn plan_sweep(&mut self, now_ns: u64) -> Option<SweepPlan> {
        if !self.config.enabled() {
            return None;
        }
        if self.last_sweep_ns != 0 && now_ns.saturating_sub(self.last_sweep_ns) < SWEEP_INTERVAL_NS {
            return None;
        }
        self.last_sweep_ns = now_ns;

        let mut actions = Vec::new();
        for (&addr, block) in self.blocks.iter() {
            let idle = now_ns.saturating_sub(block.last_access_ns);
            if !block.protected && self.config.idle_ns > 0 && idle >= self.config.idle_ns {
                let (page_start, page_len) = page_bounds(addr, block.size, self.page_size);
                actions.push(SweepAction::Protect {
                    addr,
                    size: block.size,
                    page_start,
                    page_len,
                });
            } else if block.protected && self.config.protect_ns > 0 && idle >= self.config.protect_ns {
                let (page_start, page_len) = page_bounds(addr, block.size, self.page_size);
                actions.push(SweepAction::Decommit {
                    addr,
                    size: block.size,
                    page_start,
                    page_len,
                });
            }
        }
        Some(SweepPlan { actions })
    }

    /// Mark a planned protection as active when mprotect(PROT_NONE) succeeded.
    pub fn complete_protect(&mut self, addr: u64, success: bool) -> bool {
        if !success {
            return false;
        }
        let size = match self.blocks.get_mut(&addr) {
            Some(block) if !block.protected => {
                block.protected = true;
                block.size
            }
            _ => return false,
        };
        self.note_protected(size);
        true
    }

    /// Complete a planned decommit: account for the removed block and free its range.
    pub fn complete_decommit(&mut self, addr: u64) -> bool {
        let (size, was_protected) = match self.blocks.remove(&addr) {
            Some(block) => (block.size, block.protected),
            None => return false,
        };
        if was_protected {
            self.forget_protected(size);
        }
        self.decommitted_count = self.decommitted_count.saturating_add(1);
        self.decommitted_bytes = self.decommitted_bytes.saturating_add(size);
        true
    }
}

// ---- process policy (Android backend) -------------------------------------------------

static ENABLED: AtomicBool = AtomicBool::new(false);
static CONFIG: OnceLock<VammConfig> = OnceLock::new();
static BOOK: Mutex<Option<VammBook>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

fn set_protection(addr: u64, len: u64, prot: libc::c_int) -> bool {
    unsafe { libc::mprotect(addr as *mut c_void, len as usize, prot) == 0 }
}

fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// Parse and cache the P2 configuration, create the book and log the resulting state.
/// P2 is off unless NX_VAMM_IDLE_SECONDS or NX_VAMM_PROTECT_SECONDS is positive.
#[no_mangle]
pub extern "C" fn nx_vamm_init() {
    let config = *CONFIG.get_or_init(VammConfig::from_env);
    if config.enabled() {
        if let Ok(mut guard) = BOOK.try_lock() {
            *guard = Some(VammBook::new(config, memory::page_size()));
        }
        ENABLED.store(true, Ordering::Release);
        memory::log(&format!(
            "vamm: enabled (idle {:.3} s, protect {:.3} s)",
            config.idle_ns as f64 / NANOS_PER_SECOND,
            config.protect_ns as f64 / NANOS_PER_SECOND
        ));
    } else {
        ENABLED.store(false, Ordering::Release);
        *lock(&BOOK) = None;
        memory::log("vamm: disabled (P2 off by default; NX_VAMM_IDLE_SECONDS / NX_VAMM_PROTECT_SECONDS unset or 0)");
    }
}

#[no_mangle]
pub extern "C" fn nx_vamm_track_map(addr: u64, size: u64) {
    if !enabled() {
        return;
    }
    let now = monotonic_ns();
    if let Ok(mut guard) = BOOK.try_lock() {
        if let Some(book) = guard.as_mut() {
            book.track_map(addr, size, now);
        }
    }
}

#[no_mangle]
pub extern "C" fn nx_vamm_track_unmap(addr: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut guard) = BOOK.try_lock() {
        if let Some(book) = guard.as_mut() {
            book.track_unmap(addr);
        }
    }
}

#[no_mangle]
pub extern "C" fn nx_vamm_sweep() {
    if !enabled() {
        return;
    }
    let now = monotonic_ns();
    let mut guard = match BOOK.try_lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let book = match guard.as_mut() {
        Some(book) => book,
        None => return,
    };
    let plan = match book.plan_sweep(now) {
        Some(plan) => plan,
        None => return,
    };

    let mut protected_now: u64 = 0;
    let mut protected_bytes: u64 = 0;
    let mut decommitted_now: u64 = 0;
    let mut decommitted_bytes: u64 = 0;

    for action in plan.actions {
        match action {
            SweepAction::Protect { addr, size, page_start, page_len } => {
                let ok = set_protection(page_start, page_len, libc::PROT_NONE);
                if book.complete_protect(addr, ok) {
                    protected_now += 1;
                    protected_bytes += size;
                }
            }
            SweepAction::Decommit { addr, size, page_start, page_len } => {
                // Decommit for good: the block hasn't been touched even after being faulted back.
                let _ = set_protection(page_start, page_len, libc::PROT_READ | libc::PROT_WRITE);
                // Decommit (MADV_DONTNEED + PROT_NONE); punch-holes the sparse alias file when the
                // range is inside the file-backed alias region.
                memory::decommit(addr, size);
                memory::vm_set(addr, size, memory::K_MEM_FREE, 0);
                if book.complete_decommit(addr) {
                    decommitted_now += 1;
                    decommitted_bytes += size;
                }
            }
        }
    }
    let totals = book.totals();
    drop(guard);

    if protected_now > 0 || decommitted_now > 0 {
        memory::log(&format!(
            "nvn/vk: vamm sweep: protected {} blocks ({:.1} MB), decommitted {} blocks ({:.1} MB); currently {} protected ({:.1} MB)",
            protected_now,
            protected_bytes as f64 / 1e6,
            decommitted_now,
            decommitted_bytes as f64 / 1e6,
            totals.protected_count,
            totals.protected_bytes as f64 / 1e6
        ));
    }
}

/// Called by the SIGSEGV/SIGBUS handler. Returns true when `at` belongs to a tracked VAMM block;
/// a protected block is made writable again (whole page-rounded block) and its access time refreshed.
#[no_mangle]
pub extern "C" fn nx_vamm_fault(at: *mut c_void) -> bool {
    if !enabled() {
        return false;
    }
    let addr = at as u64;
    let now = monotonic_ns();
    let mut guard = match BOOK.try_lock() {
        Ok(g) => g,
        Err(_) => return false,
    };
    let book = match guard.as_mut() {
        Some(book) => book,
        None => return false,
    };
    match book.on_fault(addr, now) {
        FaultAction::NotTracked => false,
        FaultAction::Touched => true,
        FaultAction::Unprotect { block_addr, page_start, page_len } => {
            let ok = set_protection(page_start, page_len, libc::PROT_READ | libc::PROT_WRITE);
            book.finish_unprotect(block_addr, ok);
            true
        }
    }
}

// ---- tests ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 4096;

    fn cfg(idle_ns: u64, protect_ns: u64) -> VammConfig {
        VammConfig { idle_ns, protect_ns }
    }

    fn defaults() -> VammConfig {
        VammConfig { idle_ns: 60_000_000_000, protect_ns: 300_000_000_000 }
    }

    #[test]
    fn config_is_disabled_by_default_and_parses_stages() {
        let off = VammConfig::from_env_values(None, None);
        assert!(!off.enabled());
        assert_eq!(off, VammConfig::default());
        assert!(!VammConfig::from_env_values(Some(""), Some("0")).enabled());
        assert!(!VammConfig::from_env_values(Some("0"), Some("-5")).enabled());
        assert!(!VammConfig::from_env_values(Some("nope"), Some("nan")).enabled());
        assert!(!VammConfig::from_env_values(Some("inf"), Some("")).enabled());

        let idle = VammConfig::from_env_values(Some("60"), None);
        assert!(idle.enabled());
        assert_eq!(idle.idle_ns, 60_000_000_000);
        assert_eq!(idle.protect_ns, 0);

        let protect = VammConfig::from_env_values(None, Some(" 0.5 "));
        assert!(protect.enabled());
        assert_eq!(protect.idle_ns, 0);
        assert_eq!(protect.protect_ns, 500_000_000);
    }

    #[test]
    fn disabled_config_never_sweeps_or_handles_faults() {
        let mut book = VammBook::new(VammConfig::default(), PAGE);
        book.track_map(0x10000, 0x2000, 0);
        assert_eq!(book.plan_sweep(1_000_000_000), None);
        assert_eq!(book.on_fault(0x10000, 1_000_000_000), FaultAction::NotTracked);
    }

    #[test]
    fn map_unmap_and_remap_keep_protected_accounting() {
        let mut book = VammBook::new(defaults(), PAGE);
        book.track_map(0x10000, 0x3000, 0);
        book.track_map(0x20000, 0x1000, 0);
        assert_eq!(book.blocks.len(), 2);

        let plan = match book.plan_sweep(60_000_000_000) {
            Some(p) => p,
            None => panic!("first sweep should run"),
        };
        assert_eq!(plan.actions.len(), 2);
        for action in plan.actions {
            if let SweepAction::Protect { addr, .. } = action {
                assert!(book.complete_protect(addr, true));
            } else {
                panic!("expected protect actions only");
            }
        }
        assert_eq!(
            book.totals(),
            VammTotals { protected_count: 2, protected_bytes: 0x4000, decommitted_count: 0, decommitted_bytes: 0 }
        );

        // Re-mapping a protected block while P2 is active replaces it and adjusts the counters.
        book.track_map(0x10000, 0x2000, 70_000_000_000);
        assert_eq!(
            book.totals(),
            VammTotals { protected_count: 1, protected_bytes: 0x1000, decommitted_count: 0, decommitted_bytes: 0 }
        );
        let remapped = book.blocks.get(&0x10000);
        assert!(remapped.is_some());
        if let Some(b) = remapped {
            assert!(!b.protected);
            assert_eq!(b.size, 0x2000);
        }

        book.track_unmap(0x20000);
        assert_eq!(book.totals().protected_count, 0);
        assert_eq!(book.totals().protected_bytes, 0);
        book.track_unmap(0x99999); // unknown address is ignored
        assert_eq!(book.blocks.len(), 1);
    }

    #[test]
    fn sweep_protects_then_decommits_with_page_rounded_actions() {
        let mut book = VammBook::new(cfg(60_000_000_000, 120_000_000_000), PAGE);
        book.track_map(0x1800, 0x2800, 0); // page-rounded range [0x1000, 0x4000)
        book.track_map(0x10000, 0x2000, 10_000_000_000);

        let plan = match book.plan_sweep(60_000_000_000) {
            Some(p) => p,
            None => panic!("sweep expected"),
        };
        assert_eq!(
            plan.actions,
            vec![SweepAction::Protect {
                addr: 0x1800,
                size: 0x2800,
                page_start: 0x1000,
                page_len: 0x3000
            }]
        );
        assert!(book.complete_protect(0x1800, true));
        assert_eq!(book.totals().protected_count, 1);
        assert_eq!(book.totals().protected_bytes, 0x2800);

        // A failed mprotect leaves the block unprotected and the counters unchanged.
        assert!(!book.complete_protect(0x10000, false));
        assert_eq!(book.totals().protected_count, 1);

        // At 130 s: block 0x1800 (protected, idle 130 s) is decommitted, block 0x10000 (idle 120 s) protected.
        let plan = match book.plan_sweep(130_000_000_000) {
            Some(p) => p,
            None => panic!("second sweep expected"),
        };
        assert_eq!(
            plan.actions,
            vec![
                SweepAction::Decommit {
                    addr: 0x1800,
                    size: 0x2800,
                    page_start: 0x1000,
                    page_len: 0x3000
                },
                SweepAction::Protect {
                    addr: 0x10000,
                    size: 0x2000,
                    page_start: 0x10000,
                    page_len: 0x2000
                }
            ]
        );
        assert!(book.complete_decommit(0x1800));
        assert_eq!(
            book.totals(),
            VammTotals { protected_count: 0, protected_bytes: 0, decommitted_count: 1, decommitted_bytes: 0x2800 }
        );
        assert!(book.complete_protect(0x10000, true));
        assert_eq!(
            book.totals(),
            VammTotals { protected_count: 1, protected_bytes: 0x2000, decommitted_count: 1, decommitted_bytes: 0x2800 }
        );
        assert!(!book.blocks.contains_key(&0x1800));
        assert!(book.blocks.contains_key(&0x10000));
    }

    #[test]
    fn sweep_is_rate_limited_to_five_seconds() {
        let mut book = VammBook::new(cfg(1_000_000_000, 0), PAGE);
        book.track_map(0x20000, 0x1000, 0);

        let first = match book.plan_sweep(10_000_000_000) {
            Some(p) => p,
            None => panic!("first sweep must run"),
        };
        assert_eq!(first.actions.len(), 1);
        assert!(book.complete_protect(0x20000, true));

        assert_eq!(book.plan_sweep(14_999_999_999), None);
        let second = match book.plan_sweep(15_000_000_000) {
            Some(p) => p,
            None => panic!("sweep at 5 s must run"),
        };
        assert!(second.actions.is_empty());
        assert_eq!(book.plan_sweep(19_999_999_999), None);
        assert!(book.plan_sweep(20_000_000_000).is_some());
    }

    #[test]
    fn fault_refreshes_access_and_unprotects_the_whole_block() {
        let mut book = VammBook::new(cfg(60_000_000_000, 300_000_000_000), PAGE);
        book.track_map(0x1800, 0x2800, 0);

        // A fault while unprotected only refreshes last_access.
        assert_eq!(book.on_fault(0x1820, 50_000_000_000), FaultAction::Touched);
        let plan = match book.plan_sweep(100_000_000_000) {
            Some(p) => p,
            None => panic!("sweep expected"),
        };
        assert!(plan.actions.is_empty()); // idle 50 s < 60 s

        let plan = match book.plan_sweep(120_000_000_000) {
            Some(p) => p,
            None => panic!("sweep expected"),
        };
        assert_eq!(plan.actions.len(), 1);
        assert!(book.complete_protect(0x1800, true));
        assert_eq!(book.totals().protected_count, 1);

        let expected_unprotect = FaultAction::Unprotect {
            block_addr: 0x1800,
            page_start: 0x1000,
            page_len: 0x3000,
        };
        assert_eq!(book.on_fault(0x2000, 130_000_000_000), expected_unprotect);
        // mprotect failed: the block stays protected and accounted for.
        assert!(!book.finish_unprotect(0x1800, false));
        assert_eq!(book.totals().protected_count, 1);

        assert_eq!(book.on_fault(0x2000, 131_000_000_000), expected_unprotect);
        assert!(book.finish_unprotect(0x1800, true));
        assert_eq!(book.totals().protected_count, 0);
        assert_eq!(book.totals().protected_bytes, 0);
        match book.blocks.get(&0x1800) {
            Some(b) => {
                assert!(!b.protected);
                assert_eq!(b.last_access_ns, 131_000_000_000);
            }
            None => panic!("block must remain tracked"),
        }

        assert_eq!(book.on_fault(0x5000, 132_000_000_000), FaultAction::NotTracked);
        assert_eq!(book.on_fault(0x4000, 132_000_000_000), FaultAction::NotTracked);
    }

    #[test]
    fn protect_stage_alone_never_decommits() {
        let mut book = VammBook::new(cfg(10_000_000_000, 0), PAGE);
        book.track_map(0x30000, 0x1000, 0);
        let plan = match book.plan_sweep(11_000_000_000) {
            Some(p) => p,
            None => panic!("sweep expected"),
        };
        assert_eq!(plan.actions.len(), 1);
        assert!(book.complete_protect(0x30000, true));
        let plan = match book.plan_sweep(1_000_000_000_000) {
            Some(p) => p,
            None => panic!("sweep expected"),
        };
        assert!(plan.actions.is_empty());
        assert_eq!(book.totals().decommitted_count, 0);
    }
}
