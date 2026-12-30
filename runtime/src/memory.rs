// Guest address space on the host: fixed reserved ranges, commit on demand, and a Horizon-style memory map
// for svcQueryMemory. Port of src/runtime/src/memory.cpp to Rust (Android backend; the non-Android
// hosts keep memory.cpp).
// Functions are exposed with `extern "C"` ABI so the existing C++ code can call them via FFI.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::ops::Bound;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use libc::{
    c_char, madvise, mprotect, mmap, munmap, MADV_DONTNEED, MAP_ANONYMOUS, MAP_NORESERVE, MAP_PRIVATE, MAP_SHARED,
    PROT_NONE, PROT_READ, PROT_WRITE,
};

// MAP_FIXED_NOREPLACE may not be in libc for all targets; define it manually (Linux value).
const MAP_FIXED_NOREPLACE: i32 = 0x100000;

// ---------- File-backed alias region (build 32 OOM fix, corrected in build 33) ----------
// FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE (Linux UAPI).
const FALLOC_FL_KEEP_SIZE: libc::c_int = 0x01;
const FALLOC_FL_PUNCH_HOLE: libc::c_int = 0x02;

/// Sparse file mapped MAP_SHARED over the whole alias region. Kept open for the process lifetime so
/// decommit can punch holes in the same file.
struct AliasBacking {
    file: fs::File,
    base: u64,
}

static ALIAS_BACKING: OnceLock<Option<AliasBacking>> = OnceLock::new();

// Counters for rate-limited diagnostics (one line per decommit would spam the log).
static PUNCH_OK_COUNT: AtomicU64 = AtomicU64::new(0);
static PUNCH_OK_BYTES: AtomicU64 = AtomicU64::new(0);
static PUNCH_ERR_COUNT: AtomicU64 = AtomicU64::new(0);

fn alias_backing() -> Option<&'static AliasBacking> {
    ALIAS_BACKING.get().and_then(|b| b.as_ref())
}

/// Create (or recreate) the sparse file at `path` with length K_ALIAS_SIZE. Starting from a fresh
/// file each boot releases any blocks left over by the previous session.
fn create_sparse_alias_file(path: &str) -> std::io::Result<fs::File> {
    let p = std::path::Path::new(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(p)?;
    file.set_len(K_ALIAS_SIZE)?;
    let len = file.metadata()?.len();
    if len != K_ALIAS_SIZE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("sparse file is {} bytes, expected {}", len, K_ALIAS_SIZE),
        ));
    }
    Ok(file)
}

/// Map the sparse file at `base` with MAP_SHARED (PROT_NONE; commit() mprotects ranges RW on demand).
fn map_alias_file(file: &fs::File, base: u64) -> bool {
    unsafe {
        let p = mmap(
            base as *mut libc::c_void,
            K_ALIAS_SIZE as usize,
            PROT_NONE,
            MAP_SHARED | MAP_FIXED_NOREPLACE,
            file.as_raw_fd(),
            0,
        );
        if p as isize == -1 {
            return false;
        }
        if p as u64 != base {
            // Old kernels ignore MAP_FIXED_NOREPLACE and treat base as a hint.
            munmap(p, K_ALIAS_SIZE as usize);
            return false;
        }
        true
    }
}

/// Punch a hole in the alias file at [offset, offset+len); offset and len must be filesystem-block
/// aligned (page aligned here: 4 KiB pages are a multiple of ext4/f2fs blocks).
fn punch_hole(file: &fs::File, offset: u64, len: u64) -> std::io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let r = unsafe {
        libc::fallocate(
            file.as_raw_fd(),
            FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
            offset as libc::off_t,
            len as libc::off_t,
        )
    };
    if r == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Page-aligned (offset, len) inside the alias region covered by [addr, addr+size), if any.
/// Only whole pages are returned so punch-hole never discards bytes outside the decommit range.
fn alias_punch_range(addr: u64, size: u64, base: u64, page: u64) -> Option<(u64, u64)> {
    if size == 0 || page == 0 {
        return None;
    }
    let end = addr.checked_add(size)?;
    let alias_end = base.checked_add(K_ALIAS_SIZE)?;
    let lo = addr.max(base);
    let hi = end.min(alias_end);
    if lo >= hi {
        return None;
    }
    let page_mask = page - 1;
    let off = (lo - base).saturating_add(page_mask) & !page_mask;
    let end = (hi - base) & !page_mask;
    if off < end {
        Some((off, end - off))
    } else {
        None
    }
}

struct AliasReservation {
    base: u64,
    backing: Option<fs::File>,
}

/// Map the alias region: a sparse file under the app's internal data dir (file-backed) when
/// `sparse_path` is set and works, else anonymous memory. Picks K_ALIAS_BASE_DEFAULT or the first
/// free gap below the stack region, as the guest learns the base from svcGetInfo.
fn reserve_alias_region(sparse_path: Option<&str>) -> AliasReservation {
    if let Some(path) = sparse_path {
        match create_sparse_alias_file(path) {
            Ok(file) => {
                let alloc = file.metadata().map(|m| m.blocks()).unwrap_or(0) * 512;
                log(&format!(
                    "memory: sparse alias file ready at {} ({:.1} GiB, {} KiB allocated)",
                    path,
                    K_ALIAS_SIZE as f64 / 1_073_741_824f64,
                    alloc / 1024
                ));
                let mut base = K_ALIAS_BASE_DEFAULT;
                let mut mapped = map_alias_file(&file, base);
                if !mapped {
                    log("memory: alias default in use, searching for free gap");
                    let found = find_free_gap(K_ADDRESS_SPACE_BASE, K_STACK_BASE, K_ALIAS_SIZE);
                    log(&format!("memory: found free gap at 0x{:x}", found));
                    if found != 0 && map_alias_file(&file, found) {
                        log(&format!(
                            "memory: alias region 0x{:x} (+0x{:x}) is in use on this device: using 0x{:x} (+0x{:x}) instead",
                            K_ALIAS_BASE_DEFAULT, K_ALIAS_SIZE, found, K_ALIAS_SIZE
                        ));
                        base = found;
                        mapped = true;
                    }
                }
                if mapped {
                    log(&format!(
                        "memory: alias mapped MAP_SHARED file-backed at 0x{:x} (+0x{:x}); decommit uses MADV_DONTNEED + mprotect(PROT_NONE) + fallocate(PUNCH_HOLE)",
                        base, K_ALIAS_SIZE
                    ));
                    return AliasReservation { base, backing: Some(file) };
                }
                log("memory: file-backed alias mapping failed; falling back to anonymous alias");
            }
            Err(e) => log(&format!(
                "memory: cannot prepare sparse alias file at {}: {}; falling back to anonymous alias",
                path, e
            )),
        }
    } else {
        log("memory: NX_ALIAS_SPARSE_PATH not set; using anonymous alias (fallback)");
    }

    log(&format!(
        "memory: reserving alias at 0x{:x} (+0x{:x})",
        K_ALIAS_BASE_DEFAULT, K_ALIAS_SIZE
    ));
    let base = if plat_reserve(K_ALIAS_BASE_DEFAULT, K_ALIAS_SIZE) {
        log("memory: alias reserved at default address OK");
        K_ALIAS_BASE_DEFAULT
    } else {
        log("memory: alias default in use, searching for free gap");
        let found = find_free_gap(K_ADDRESS_SPACE_BASE, K_STACK_BASE, K_ALIAS_SIZE);
        log(&format!("memory: found free gap at 0x{:x}", found));
        if found == 0 || !plat_reserve(found, K_ALIAS_SIZE) {
            fatal("cannot reserve alias at 0x2000000000 (+0x1000000000): the range is in use");
        }
        log(&format!(
            "memory: alias region 0x{:x} (+0x{:x}) is in use on this device: using 0x{:x} (+0x{:x}) instead",
            K_ALIAS_BASE_DEFAULT, K_ALIAS_SIZE, found, K_ALIAS_SIZE
        ));
        found
    };
    AliasReservation { base, backing: None }
}

/// Decommit [addr, addr+size): MADV_DONTNEED + PROT_NONE, and punch a hole in the sparse file for
/// the part inside the file-backed alias region so the kernel frees its page-cache blocks.
pub(crate) fn decommit(addr: u64, size: u64) {
    if size == 0 {
        return;
    }
    unsafe {
        madvise(addr as *mut libc::c_void, size as usize, MADV_DONTNEED);
        mprotect(addr as *mut libc::c_void, size as usize, PROT_NONE);
    }
    let Some(backing) = alias_backing() else { return };
    let Some((offset, len)) = alias_punch_range(addr, size, backing.base, page_size()) else { return };
    match punch_hole(&backing.file, offset, len) {
        Ok(()) => {
            let count = PUNCH_OK_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            let bytes = PUNCH_OK_BYTES.fetch_add(len, Ordering::Relaxed) + len;
            if count <= 8 || count.is_power_of_two() {
                log(&format!(
                    "memory: decommit punch-hole 0x{:x}+0x{:x} (file offset 0x{:x}+0x{:x}); {} ok, {:.1} MB freed",
                    addr, size, offset, len, count, bytes as f64 / 1_048_576.0
                ));
            }
        }
        Err(e) => {
            let count = PUNCH_ERR_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if count <= 8 || count.is_power_of_two() {
                log(&format!(
                    "memory: decommit punch-hole 0x{:x}+0x{:x} (file offset 0x{:x}+0x{:x}) failed: {} ({} errors)",
                    addr, size, offset, len, e, count
                ));
            }
        }
    }
}

// ---- End file-backed alias region ----

// Constants from nx/runtime.h and nx/cpu.h (must match the C++ values; Android branch).
// Written as full 16-digit hex to avoid grouping mistakes.
pub const K_ADDRESS_SPACE_BASE: u64 = 0x0000000008000000;
pub const K_ADDRESS_SPACE_SIZE: u64 = 0x0000007FF8000000;
pub const K_MODULE_BASE: u64 = 0x0000004000000000; // NX_BASE
pub const K_HEAP_BASE: u64 = 0x0000005000000000;
pub const K_HEAP_MAX: u64 = 0x0000000180000000; // 6 GiB
pub const K_ALIAS_BASE_DEFAULT: u64 = 0x0000002000000000;
pub const K_ALIAS_SIZE: u64 = 0x0000001000000000;
pub const K_STACK_BASE: u64 = 0x0000006800000000;
pub const K_STACK_SIZE: u64 = 0x0000000100000000;
pub const K_KERNEL_BASE: u64 = 0x0000006A00000000;
pub const K_KERNEL_SIZE: u64 = 0x0000000100000000;
pub const K_THUNK_BASE: u64 = 0x0000006F00000000;
pub const K_THUNK_SIZE: u64 = 0x0000000000100000;

// Horizon memory states (nx/runtime.h MemState enum).
pub const K_MEM_FREE: u32 = 0x00;
pub const K_MEM_HEAP: u32 = 0x05;
pub const K_MEM_ALIAS: u32 = 0x0E;
pub const K_MEM_INACCESSIBLE: u32 = 0x10;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmInfo {
    pub addr: u64,
    pub size: u64,
    pub state: u32,
    pub perm: u32,
}

// The alias region's base, chosen by memory_init(). Atomic so no static mut is shared across threads.
static G_ALIAS_BASE: AtomicU64 = AtomicU64::new(K_ALIAS_BASE_DEFAULT);

// ---- memory map (pure, testable) ------------------------------------------------------

#[derive(Default)]
struct VmMap {
    blocks: BTreeMap<u64, VmInfo>, // start -> block (non-overlapping; gaps are free)
}

impl VmMap {
    const fn new() -> Self {
        VmMap { blocks: BTreeMap::new() }
    }

    fn set(&mut self, addr: u64, size: u64, state: u32, perm: u32) {
        let end = addr.saturating_add(size);
        let mut to_remove: Vec<u64> = Vec::new();
        let mut to_insert: Vec<VmInfo> = Vec::new();

        for (&start, block) in self.blocks.iter() {
            if start >= end {
                break; // sorted: no further block can overlap
            }
            let block_end = start.saturating_add(block.size);
            if block_end <= addr {
                continue;
            }
            to_remove.push(start);

            // Left piece: [start, addr) if the block starts before addr.
            if start < addr {
                to_insert.push(VmInfo {
                    addr: start,
                    size: addr - start,
                    state: block.state,
                    perm: block.perm,
                });
            }
            // Right piece: [end, start+block_size) if the block extends beyond end.
            if block_end > end {
                to_insert.push(VmInfo {
                    addr: end,
                    size: block_end - end,
                    state: block.state,
                    perm: block.perm,
                });
            }
        }

        for start in to_remove {
            self.blocks.remove(&start);
        }
        for block in to_insert {
            self.blocks.insert(block.addr, block);
        }

        // Insert the new block unless it is free.
        if state != K_MEM_FREE && size > 0 {
            self.blocks.insert(addr, VmInfo { addr, size, state, perm });
        }
    }

    fn query(&self, addr: u64) -> VmInfo {
        let space_end = K_ADDRESS_SPACE_BASE.saturating_add(K_ADDRESS_SPACE_SIZE);
        let gap_end = match self.blocks.range((Bound::Excluded(addr), Bound::Unbounded)).next() {
            Some((&next_start, _)) => next_start,
            None => space_end,
        };

        if let Some((_, prev)) = self.blocks.range(..=addr).next_back() {
            let prev_end = prev.addr.saturating_add(prev.size);
            if addr < prev_end {
                return *prev;
            }
            return VmInfo {
                addr: prev_end,
                size: gap_end.saturating_sub(prev_end),
                state: K_MEM_FREE,
                perm: 0,
            };
        }

        let gap_start = if addr < K_ADDRESS_SPACE_BASE { 0 } else { K_ADDRESS_SPACE_BASE };
        let gap_end = if addr < K_ADDRESS_SPACE_BASE { K_ADDRESS_SPACE_BASE } else { gap_end };
        VmInfo {
            addr: gap_start,
            size: gap_end.saturating_sub(gap_start),
            state: K_MEM_FREE,
            perm: 0,
        }
    }
}

// ---- internal state ------------------------------------------------------------------

struct VmState {
    _lock: Mutex<()>,
    g_vm: Mutex<VmMap>,
    g_kernel_next: Mutex<u64>,
}

static VM_STATE: VmState = VmState {
    _lock: Mutex::new(()),
    g_vm: Mutex::new(VmMap::new()),
    g_kernel_next: Mutex::new(K_KERNEL_BASE),
};

// Recover a poisoned lock instead of panicking across the C ABI.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The host page size (cached; 4096 if sysconf fails).
pub(crate) fn page_size() -> u64 {
    static PAGE_SIZE: OnceLock<u64> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if v > 0 {
            v as u64
        } else {
            4096
        }
    })
}

// ---- plat::reserve / commit / decommit (called directly via libc, no C++ dependency) ----

fn plat_reserve(addr: u64, size: u64) -> bool {
    unsafe {
        let p = mmap(
            addr as *mut libc::c_void,
            size as usize,
            PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE,
            -1,
            0,
        );
        if p as isize == -1 {
            return false;
        }
        if p as u64 != addr {
            // Old kernels ignore the flag and treat addr as a hint.
            munmap(p, size as usize);
            return false;
        }
        true
    }
}

fn plat_commit(addr: u64, size: u64) -> bool {
    let ps = page_size();
    let a = addr & !(ps - 1);
    let e = addr.saturating_add(size).saturating_add(ps - 1) & !(ps - 1);
    unsafe { mprotect(a as *mut libc::c_void, (e - a) as usize, PROT_READ | PROT_WRITE) == 0 }
}

// ---- logging ------------------------------------------------------------------------

// Called from memory_bridge.cpp (C++), which forwards to nx::log (nx/runtime.h).
// In host unit tests the C++ bridge is not linked: provide a no-op stub instead.
#[cfg(not(test))]
extern "C" {
    fn nx_memory_log(msg: *const c_char);
}

#[cfg(test)]
#[no_mangle]
pub extern "C" fn nx_memory_log(_msg: *const c_char) {}

#[cfg(not(test))]
fn forward_log(msg: *const c_char) {
    unsafe { nx_memory_log(msg) };
}

#[cfg(test)]
fn forward_log(msg: *const c_char) {
    nx_memory_log(msg);
}

/// Log a diagnostic line through the C++ runtime logger.
pub(crate) fn log(msg: &str) {
    if let Ok(c_msg) = CString::new(msg) {
        forward_log(c_msg.as_ptr());
    }
}

fn fatal(fmt: &str) -> ! {
    log(&format!("[memory FATAL] {}", fmt));
    // Fallback: write to stderr too, in case nx::log isn't flushed before abort.
    eprintln!("[memory FATAL] {}", fmt);
    std::process::abort();
}

// ---- memory_init --------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn nx_memory_init() {
    log("memory: init start");

    // reserve(kModuleBase, 0x20000000, "modules")
    log(&format!("memory: reserving modules at 0x{:x} (+0x20000000)", K_MODULE_BASE));
    if !plat_reserve(K_MODULE_BASE, 0x2000_0000) {
        fatal("cannot reserve modules at 0x4000000000 (+0x20000000): the range is in use");
    }
    log("memory: modules reserved OK");

    // reserve(kHeapBase, kHeapMax, "heap")
    log(&format!("memory: reserving heap at 0x{:x} (+0x180000000)", K_HEAP_BASE));
    if !plat_reserve(K_HEAP_BASE, K_HEAP_MAX) {
        fatal("cannot reserve heap at 0x5000000000 (+0x180000000): the range is in use");
    }
    log("memory: heap reserved OK");

    // Alias region: sparse file-backed when NX_ALIAS_SPARSE_PATH is set (from android_main),
    // anonymous fallback otherwise. The file lets the kernel reclaim cold pages to storage and
    // decommit punches holes to release the blocks.
    let sparse_path = std::env::var("NX_ALIAS_SPARSE_PATH").ok();
    if let Some(path) = &sparse_path {
        log(&format!("memory: NX_ALIAS_SPARSE_PATH={}", path));
    }
    let reservation = reserve_alias_region(sparse_path.as_deref());
    let alias_base = reservation.base;
    if let Some(file) = reservation.backing {
        let _ = ALIAS_BACKING.set(Some(AliasBacking { file, base: alias_base }));
    }
    G_ALIAS_BASE.store(alias_base, Ordering::Release);

    // reserve(kStackBase, kStackSize, "stack")
    log(&format!("memory: reserving stack at 0x{:x} (+0x100000000)", K_STACK_BASE));
    if !plat_reserve(K_STACK_BASE, K_STACK_SIZE) {
        fatal("cannot reserve stack at 0x6800000000 (+0x100000000): the range is in use");
    }
    log("memory: stack reserved OK");

    // reserve(kKernelBase, kKernelSize, "kernel")
    log(&format!("memory: reserving kernel at 0x{:x} (+0x100000000)", K_KERNEL_BASE));
    if !plat_reserve(K_KERNEL_BASE, K_KERNEL_SIZE) {
        fatal("cannot reserve kernel at 0x6A00000000 (+0x100000000): the range is in use");
    }
    log("memory: kernel reserved OK");

    // thunk range: non-fatal if already in use
    if !plat_reserve(K_THUNK_BASE, K_THUNK_SIZE) {
        log(&format!(
            "memory: thunk range 0x{:x} (+0x100000) already in use on this device: not reserved",
            K_THUNK_BASE
        ));
    } else {
        log("memory: thunk range reserved OK");
    }

    // Mark everything inaccessible except alias and stack regions.
    let end = K_ADDRESS_SPACE_BASE + K_ADDRESS_SPACE_SIZE;
    vm_set(K_ADDRESS_SPACE_BASE, alias_base - K_ADDRESS_SPACE_BASE, K_MEM_INACCESSIBLE, 0);
    if alias_base + K_ALIAS_SIZE < K_STACK_BASE {
        vm_set(
            alias_base + K_ALIAS_SIZE,
            K_STACK_BASE - (alias_base + K_ALIAS_SIZE),
            K_MEM_INACCESSIBLE,
            0,
        );
    }
    vm_set(K_STACK_BASE + K_STACK_SIZE, end - (K_STACK_BASE + K_STACK_SIZE), K_MEM_INACCESSIBLE, 0);
}

/// First stretch of at least `size` bytes with no mapping in [lo, hi), from /proc/self/maps text.
/// Pure helper so the gap search is unit-tested. Returns 0 when no gap is large enough.
fn find_free_gap_from_maps(maps: &str, lo: u64, hi: u64, size: u64) -> u64 {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for line in maps.lines() {
        let range = match line.split_whitespace().next() {
            Some(r) => r,
            None => continue,
        };
        let (s, e) = match range.split_once('-') {
            Some(pair) => pair,
            None => continue,
        };
        if let (Ok(start), Ok(end)) = (u64::from_str_radix(s, 16), u64::from_str_radix(e, 16)) {
            ranges.push((start, end));
        }
    }
    ranges.sort_unstable();

    let mut cur = lo;
    for (b_start, b_end) in ranges {
        if b_end <= cur {
            continue; // entirely below
        }
        if b_start >= hi {
            break; // entirely above (sorted)
        }
        if b_start > cur {
            let gap_end = b_start.min(hi);
            if gap_end.saturating_sub(cur) >= size {
                return cur;
            }
        }
        cur = cur.max(b_end);
        if cur >= hi {
            break;
        }
    }
    if hi > cur && hi - cur >= size {
        return cur;
    }
    0
}

fn find_free_gap(lo: u64, hi: u64, size: u64) -> u64 {
    match std::fs::read_to_string("/proc/self/maps") {
        Ok(content) => find_free_gap_from_maps(&content, lo, hi, size),
        Err(_) => 0,
    }
}

// ---- commit / decommit ----------------------------------------------------------------

// The alias base chosen by nx_memory_init() (moved when kAliasBase is occupied on this device).
#[no_mangle]
pub extern "C" fn nx_memory_alias_base() -> u64 {
    G_ALIAS_BASE.load(Ordering::Acquire)
}

#[no_mangle]
pub extern "C" fn nx_memory_commit(addr: u64, size: u64) -> bool {
    plat_commit(addr, size)
}

/// Decommit [addr, addr+size) (MADV_DONTNEED + PROT_NONE; punch-holes the sparse file when the
/// range lies inside the file-backed alias region).
#[no_mangle]
pub extern "C" fn nx_memory_decommit(addr: u64, size: u64) {
    decommit(addr, size);
}

// ---- kernel_alloc ---------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn nx_memory_kernel_alloc(size: u64, align: u64) -> u64 {
    let _guard = lock(&VM_STATE._lock);
    let mut next = lock(&VM_STATE.g_kernel_next);
    let align = align.max(1);
    let a = (*next + align - 1) & !(align - 1);
    let s = (size + 0xFFF) & !0xFFF;
    if a + s > K_KERNEL_BASE + K_KERNEL_SIZE {
        fatal("kernel region exhausted");
    }
    *next = a + s;
    drop(next);
    drop(_guard);
    if !plat_commit(a, s) {
        fatal("kernel_alloc commit failed");
    }
    a
}

// ---- vm_set / vm_query ---------------------------------------------------------------

/// Set the memory state of [addr, addr+size) in the Horizon map (also used by the VAMM policy).
pub(crate) fn vm_set(addr: u64, size: u64, state: u32, perm: u32) {
    let _guard = lock(&VM_STATE._lock);
    let mut g_vm = lock(&VM_STATE.g_vm);
    g_vm.set(addr, size, state, perm);
}

#[no_mangle]
pub extern "C" fn nx_memory_vm_set(addr: u64, size: u64, state: u32, perm: u32) {
    vm_set(addr, size, state, perm);
}

#[no_mangle]
pub extern "C" fn nx_memory_vm_query(addr: u64) -> VmInfo {
    let g_vm = lock(&VM_STATE.g_vm);
    g_vm.query(addr)
}

// ---- tests ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn block(addr: u64, size: u64, state: u32, perm: u32) -> VmInfo {
        VmInfo { addr, size, state, perm }
    }

    #[test]
    fn vm_set_splits_block_on_free_hole() {
        let mut vm = VmMap::new();
        vm.set(0x1000, 0x3000, K_MEM_HEAP, 3);
        assert_eq!(vm.query(0x1800), block(0x1000, 0x3000, K_MEM_HEAP, 3));

        vm.set(0x2000, 0x1000, K_MEM_FREE, 0);
        assert_eq!(vm.query(0x1000), block(0x1000, 0x1000, K_MEM_HEAP, 3));
        assert_eq!(vm.query(0x2000), block(0x2000, 0x1000, K_MEM_FREE, 0));
        assert_eq!(vm.query(0x3000), block(0x3000, 0x1000, K_MEM_HEAP, 3));
    }

    #[test]
    fn vm_set_overwrites_straddling_blocks_and_keeps_edges() {
        let mut vm = VmMap::new();
        vm.set(0x1000, 0x1000, K_MEM_HEAP, 3);
        vm.set(0x4000, 0x2000, K_MEM_ALIAS, 3);

        vm.set(0x1800, 0x3000, K_MEM_INACCESSIBLE, 0);
        assert_eq!(vm.query(0x1000), block(0x1000, 0x800, K_MEM_HEAP, 3));
        assert_eq!(vm.query(0x1800), block(0x1800, 0x3000, K_MEM_INACCESSIBLE, 0));
        assert_eq!(vm.query(0x4800), block(0x4800, 0x1800, K_MEM_ALIAS, 3));

        // Freeing the middle removes it entirely and leaves a free gap between the edges.
        vm.set(0x1800, 0x3000, K_MEM_FREE, 0);
        assert_eq!(vm.query(0x2000), block(0x1800, 0x3000, K_MEM_FREE, 0));
    }

    #[test]
    fn vm_query_handles_before_base_and_tail_gaps() {
        let mut vm = VmMap::new();
        let start = K_ADDRESS_SPACE_BASE + 0x1000;
        let end = K_ADDRESS_SPACE_BASE + K_ADDRESS_SPACE_SIZE;
        vm.set(start, 0x1000, K_MEM_HEAP, 3);
        assert_eq!(vm.query(0x100), block(0, K_ADDRESS_SPACE_BASE, K_MEM_FREE, 0));
        assert_eq!(vm.query(K_ADDRESS_SPACE_BASE), block(K_ADDRESS_SPACE_BASE, 0x1000, K_MEM_FREE, 0));
        let gap_start = start + 0x1000;
        assert_eq!(vm.query(gap_start), block(gap_start, end - gap_start, K_MEM_FREE, 0));

        vm.set(start, K_ADDRESS_SPACE_SIZE - 0x1000, K_MEM_HEAP, 3);
        assert_eq!(vm.query(start + 0x1000), block(start, K_ADDRESS_SPACE_SIZE - 0x1000, K_MEM_HEAP, 3));
        assert_eq!(vm.query(end - 1), block(start, K_ADDRESS_SPACE_SIZE - 0x1000, K_MEM_HEAP, 3));
        assert_eq!(vm.query(end), block(end, 0, K_MEM_FREE, 0));
    }

    #[test]
    fn free_gap_search_uses_maps_and_respects_bounds() {
        let maps = "\
1000-2000 r-xp 00000000 00:00 0
3000-5000 rw-p 00000000 00:00 0
9000-a000 r--p 00000000 00:00 0
";
        assert_eq!(find_free_gap_from_maps(maps, 0x1000, 0x8000, 0x1000), 0x2000);
        assert_eq!(find_free_gap_from_maps(maps, 0x2000, 0x3000, 0x1000), 0x2000);
        assert_eq!(find_free_gap_from_maps(maps, 0x2000, 0x3000, 0x1001), 0);
        assert_eq!(find_free_gap_from_maps(maps, 0x1000, 0x9000, 0x4000), 0x5000);
        assert_eq!(find_free_gap_from_maps(maps, 0x5000, 0x6000, 0x1000), 0x5000);
        assert_eq!(find_free_gap_from_maps("", 0x1000, 0x1000, 0x1000), 0);
    }

    #[test]
    fn free_gap_search_handles_tail_and_unsorted_maps() {
        let maps = "\
5000-6000 rw-p 00000000 00:00 0
2000-3000 r-xp 00000000 00:00 0
";
        assert_eq!(find_free_gap_from_maps(maps, 0x1000, 0x9000, 0x2000), 0x3000);
        assert_eq!(find_free_gap_from_maps(maps, 0x6000, 0x8000, 0x2000), 0x6000);
        assert_eq!(find_free_gap_from_maps("", 0x1000, 0x5000, 0x4000), 0x1000);
        assert_eq!(find_free_gap_from_maps("", 0x1000, 0x5000, 0x4001), 0);
    }

    #[test]
    fn alias_punch_range_only_covers_pages_inside_the_alias() {
        let base = K_ALIAS_BASE_DEFAULT;
        let end = base + K_ALIAS_SIZE;
        assert_eq!(alias_punch_range(base + 0x3000, 0x2000, base, 0x1000), Some((0x3000, 0x2000)));
        assert_eq!(alias_punch_range(base, K_ALIAS_SIZE, base, 0x1000), Some((0, K_ALIAS_SIZE)));
        // Outside the alias (heap shrink, stack, transfer memory): nothing to punch.
        assert_eq!(alias_punch_range(K_HEAP_BASE, 0x3000, base, 0x1000), None);
        assert_eq!(alias_punch_range(end, 0x1000, base, 0x1000), None);
        // Straddles both edges: clamped to the alias and rounded to whole pages.
        assert_eq!(
            alias_punch_range(base - 0x1000, 0x5000, base, 0x1000),
            Some((0, 0x4000))
        );
        assert_eq!(
            alias_punch_range(end - 0x3000, 0x5000, base, 0x1000),
            Some((K_ALIAS_SIZE - 0x3000, 0x3000))
        );
        // Sub-page / unaligned: no whole page fully inside, so no punch.
        assert_eq!(alias_punch_range(base + 0x1001, 0x1000, base, 0x1000), None);
        assert_eq!(alias_punch_range(base, 0, base, 0x1000), None);
    }

    #[test]
    fn punch_hole_frees_blocks_keeps_size_and_zeroes_reads() {
        use std::io::{Read, Seek, SeekFrom, Write};

        let path = std::env::temp_dir().join(format!("wonder_alias_punch_{}.bin", std::process::id()));
        let _ = fs::remove_file(&path);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create temp file");
        let page = page_size();
        let len = page * 4;
        let total = len * 4;
        file.set_len(total).expect("set_len");
        {
            let mut w = file.try_clone().expect("clone");
            w.seek(SeekFrom::Start(len)).expect("seek");
            w.write_all(&vec![0xABu8; len as usize]).expect("write");
            w.sync_all().expect("sync");
        }
        let blocks_before = fs::metadata(&path).expect("meta").blocks();
        assert!(
            blocks_before >= len / 512,
            "expected {}+ allocated 512B blocks before punch, got {}",
            len / 512,
            blocks_before
        );

        punch_hole(&file, len, len).expect("fallocate(PUNCH_HOLE)");
        let meta = fs::metadata(&path).expect("meta");
        assert_eq!(meta.len(), total, "PUNCH_HOLE must keep the file size");
        assert!(
            meta.blocks() + len / 512 <= blocks_before + 8,
            "blocks should drop after punch: {} -> {}",
            blocks_before,
            meta.blocks()
        );

        let mut buf = vec![0u8; len as usize];
        let mut r = file.try_clone().expect("clone");
        r.seek(SeekFrom::Start(len)).expect("seek");
        r.read_exact(&mut buf).expect("read back");
        assert!(buf.iter().all(|&b| b == 0), "punched range must read as zeros");
        let _ = fs::remove_file(&path);
    }
}