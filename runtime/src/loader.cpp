// Module loader and dynamic linker (what rtld does on Horizon), indirect-call dispatch and HLE thunks.
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <nx/runtime.h>

#include "platform.h"

namespace nx {

bool g_trace = false;
std::atomic<uint64_t> g_frame{0};

namespace {

std::mutex g_log_lock;
FILE* g_log_file = nullptr;

std::vector<LoadedModule> g_modules;
std::unordered_map<std::string, uint64_t> g_exports;

struct Thunk {
    std::string name;
    HleFn fn;
};
std::vector<Thunk> g_thunks;
std::unordered_map<std::string, uint64_t> g_thunk_by_name;

std::unordered_map<std::string, HleFn>& registry() {
    static std::unordered_map<std::string, HleFn> r;
    return r;
}

thread_local const char* t_missing_name = nullptr;

}  // namespace

// ---- logging --------------------------------------------------------------------------------------------------

void log(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::lock_guard lk(g_log_lock);
    if (!g_log_file) {
        const char* path = std::getenv("NX_LOG");
#if defined(__ANDROID__)
        std::string def = plat::data_root() + "/nx.log";  // next to the data, readable from the phone
#else
        std::string def = plat::data_root() + "/../nx.log";
#endif
        std::string file = path ? path : def;
        // Keep the previous session's log (a problem report should survive reopening the game).
        std::remove((file + ".prev").c_str());
        std::rename(file.c_str(), (file + ".prev").c_str());
        g_log_file = std::fopen(file.c_str(), "w");
    }
    plat::log_line(buf);
    if (g_log_file) {
        std::fprintf(g_log_file, "%s\n", buf);
        std::fflush(g_log_file);
    }
}

void fatal(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log("FATAL: %s", buf);
    plat::exit_process(1);
}

// ---- HLE registry ---------------------------------------------------------------------------------------------

HleRegistrar::HleRegistrar(const char* name, HleFn fn) { registry()[name] = fn; }

HleFn hle_lookup(const char* name) {
    auto it = registry().find(name);
    return it == registry().end() ? nullptr : it->second;
}

static void missing_stub(CPU& c) {
    // Name comes from the thunk that dispatched here.
    log("missing import called: %s (lr %s) -> 0", t_missing_name, describe(c.x[30]).c_str());
    c.x[0] = 0;
}

uint64_t hle_address_or(const char* name, HleFn fallback) {
    static std::mutex lock;  // NVN hands out procs by name at run time, from any thread
    std::lock_guard lk(lock);
    // Other threads index g_thunks while we add to it: never reallocate (one entry per 16 bytes of the region).
    if (g_thunks.capacity() < kThunkSize / 16) g_thunks.reserve(kThunkSize / 16);
    auto it = g_thunk_by_name.find(name);
    if (it != g_thunk_by_name.end()) return it->second;
    if (g_thunks.size() == kThunkSize / 16) fatal("out of HLE thunks");
    HleFn fn = hle_lookup(name);
    uint64_t addr = kThunkBase + g_thunks.size() * 16;
    g_thunks.push_back({name, fn ? fn : fallback});
    g_thunk_by_name[name] = addr;
    return addr;
}

uint64_t hle_address(const char* name) { return hle_address_or(name, missing_stub); }

const char* hle_current_name() { return t_missing_name; }

// ---- dispatch -------------------------------------------------------------------------------------------------

const LoadedModule* module_at(uint64_t addr) {
    for (auto& m : g_modules)
        if (addr - m.base < m.size) return &m;
    return nullptr;
}

std::string describe(uint64_t addr) {
    char buf[512];
    if (addr - kThunkBase < kThunkSize) {
        size_t i = (addr - kThunkBase) / 16;
        snprintf(buf, sizeof buf, "hle:%s", i < g_thunks.size() ? g_thunks[i].name.c_str() : "?");
        return buf;
    }
    const LoadedModule* m = module_at(addr);
    if (!m) {
        snprintf(buf, sizeof buf, "%llx", (unsigned long long)addr);
        return buf;
    }
    uint64_t off = addr - m->base;
    // Nearest preceding function symbol.
    const Symbol* best = nullptr;
    for (size_t k = 0; k < m->info->symbol_count; k++) {
        const Symbol& s = m->info->symbols[k];
        if (s.imported || s.type != 2 || s.value > off) continue;
        if (!best || s.value > best->value) best = &s;
    }
    if (best && off - best->value < 0x10000)
        snprintf(buf, sizeof buf, "%s+%llx (%s+%llx)", m->info->name, (unsigned long long)off, best->name,
                 (unsigned long long)(off - best->value));
    else
        snprintf(buf, sizeof buf, "%s+%llx", m->info->name, (unsigned long long)off);
    return buf;
}

void backtrace(CPU& c);

// Indirect calls (every blr of the game) look the target up here: the modules' text ranges in a small flat array.
// The dense table (one Fn per 4 bytes of text) was ~80 MB of zeroed heap on Wonder; each 256-byte text chunk now
// gets a small sorted entry list on first indirect call instead (most chunks have 1-4 functions), or its dense
// 64-slot table only when it has more than 8 functions. Bit 0 of the chunk pointer marks the dense form.
struct FuncChunk {
    uint8_t n = 0;
    uint8_t slot[8] = {};
    Fn fn[8] = {};
};
struct FuncTable {
    static constexpr uint32_t kChunkShift = 8;
    static constexpr uint32_t kChunkBytes = 1u << kChunkShift;
    static constexpr uint32_t kSlots = kChunkBytes / 4;
    const FuncEntry* funcs = nullptr;
    size_t func_count = 0;
    uint64_t text_size = 0;
    uint32_t chunk_count = 0;
    std::atomic<void*>* chunks = nullptr;  // FuncChunk*, or Fn* | 1 (dense 64-slot table)
    ~FuncTable() {
        if (!chunks) return;
        for (uint32_t i = 0; i < chunk_count; i++) {
            void* p = chunks[i].load(std::memory_order_relaxed);
            if (!p) continue;
            if (reinterpret_cast<uintptr_t>(p) & 1)
                delete[] reinterpret_cast<Fn*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(1));
            else
                delete static_cast<FuncChunk*>(p);
        }
        delete[] chunks;
    }
};
struct FastModule {
    uint64_t base, text_size;
    FuncTable* table;
};
FastModule g_fast[4];
size_t g_fast_count = 0;

// The chunk's function entries, from the module's offset-sorted funcs table. Called once per chunk.
void* build_chunk(const FuncTable& ft, uint32_t ci) {
    uint64_t lo = uint64_t(ci) << FuncTable::kChunkShift, hi = lo + FuncTable::kChunkBytes;
    size_t l = 0, r = ft.func_count;
    while (l < r) {  // lower_bound by offset
        size_t m = l + (r - l) / 2;
        if (ft.funcs[m].offset < lo) l = m + 1;
        else r = m;
    }
    size_t n = 0;
    for (size_t k = l; k < ft.func_count && ft.funcs[k].offset < hi; k++) n++;
    if (n > 8) {
        Fn* dense = new Fn[FuncTable::kSlots]();
        for (size_t k = l; k < ft.func_count && ft.funcs[k].offset < hi; k++) {
            uint64_t o = ft.funcs[k].offset - lo;
            if ((o & 3) == 0 && o / 4 < FuncTable::kSlots) dense[o / 4] = ft.funcs[k].fn;
        }
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dense) | 1);
    }
    auto* ch = new FuncChunk();
    for (size_t k = l; k < ft.func_count && ft.funcs[k].offset < hi; k++) {
        uint64_t o = ft.funcs[k].offset - lo;
        if ((o & 3) == 0 && o / 4 < FuncTable::kSlots) ch->slot[ch->n] = uint8_t(o / 4), ch->fn[ch->n] = ft.funcs[k].fn, ch->n++;
    }
    return ch;
}

void* chunk_of(const FuncTable& ft, uint32_t ci) {
    void* fresh = build_chunk(ft, ci);
    void* expected = nullptr;
    if (ft.chunks[ci].compare_exchange_strong(expected, fresh, std::memory_order_release, std::memory_order_acquire))
        return fresh;
    if (reinterpret_cast<uintptr_t>(fresh) & 1)  // another thread won the race
        delete[] reinterpret_cast<Fn*>(reinterpret_cast<uintptr_t>(fresh) & ~uintptr_t(1));
    else
        delete static_cast<FuncChunk*>(fresh);
    return expected;
}

void call(CPU& c, uint64_t t) {
    for (size_t k = 0; k < g_fast_count; k++) {
        FastModule& m = g_fast[k];
        uint64_t off = t - m.base;
        if (off < m.text_size) [[likely]] {
            const FuncTable& ft = *m.table;
            void* p = ft.chunks[off >> FuncTable::kChunkShift].load(std::memory_order_acquire);
            if (!p) [[unlikely]] p = chunk_of(ft, uint32_t(off >> FuncTable::kChunkShift));
            uint32_t sub = uint32_t((off & (FuncTable::kChunkBytes - 1)) >> 2);
            Fn fn = nullptr;
            if (reinterpret_cast<uintptr_t>(p) & 1) {
                fn = reinterpret_cast<Fn*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(1))[sub];
            } else {
                const FuncChunk* ch = static_cast<const FuncChunk*>(p);
                for (uint32_t i = 0; i < ch->n; i++)
                    if (ch->slot[i] == sub) {
                        fn = ch->fn[i];
                        break;
                    }
            }
            if (!fn) [[unlikely]] {
                for (int k = 0; k < 31; k += 4)
                    log("  x%-2d %016llx %016llx %016llx %016llx", k, (unsigned long long)c.x[k],
                        (unsigned long long)c.x[k + 1], (unsigned long long)c.x[k + 2],
                        (unsigned long long)(k + 3 < 31 ? c.x[k + 3] : c.x[31]));
                backtrace(c);
                fatal("call into the middle of a function: %s (lr %s)", describe(t).c_str(), describe(c.x[30]).c_str());
            }
            fn(c);
            return;
        }
    }
    uint64_t off = t - kThunkBase;
    if (off < kThunkSize && off / 16 < g_thunks.size()) {
        const Thunk& th = g_thunks[off / 16];
        if (g_trace) log("hle %s", th.name.c_str());
        const char* prev = t_missing_name;
        t_missing_name = th.name.c_str();
        th.fn(c);
        t_missing_name = prev;
        return;
    }
    fatal("call to %llx (%s), lr %s", (unsigned long long)t, describe(t).c_str(), describe(c.x[30]).c_str());
}

void trace_sp(CPU& c, uint64_t pc) {
    log("sp %llx x19 %llx at %s", (unsigned long long)c.x[31], (unsigned long long)c.x[19], describe(pc).c_str());
}

[[noreturn]] void unimpl(CPU& c, uint64_t pc, const char* what) {
    for (int k = 0; k < 31; k += 4)
        log("  x%-2d %016llx %016llx %016llx %016llx", k, (unsigned long long)c.x[k], (unsigned long long)c.x[k + 1],
            (unsigned long long)c.x[k + 2], (unsigned long long)(k + 3 < 32 ? c.x[k + 3] : 0));
    backtrace(c);
    fatal("unimplemented instruction at %s: %s (lr %s)", describe(pc).c_str(), what, describe(c.x[30]).c_str());
}

// ---- loading and linking --------------------------------------------------------------------------------------

uint64_t find_symbol(const char* name) {
    auto it = g_exports.find(name);
    return it == g_exports.end() ? 0 : it->second;
}

void load_modules(const ModuleInfo* const* mods, size_t count, const std::string& data_dir) {
    // Map every module first so symbols of all of them are known before relocating.
    for (size_t i = 0; i < count; i++) {
        const ModuleInfo* mi = mods[i];
        uint64_t image = mi->data + mi->data_size;
        uint64_t size = ((mi->bss + mi->bss_size) + 0xFFF) & ~0xFFFull;
        if (!commit(mi->base, size)) fatal("cannot commit module %s", mi->name);
        std::string path = data_dir + "/" + mi->name + ".bin";
        std::ifstream f(path, std::ios::binary);
        if (!f) fatal("missing %s (run tools/nso2bin.py)", path.c_str());
        f.read(reinterpret_cast<char*>(mi->base), std::streamsize(image));
        if (uint64_t(f.gcount()) != image) fatal("%s: expected %llx bytes", path.c_str(), (unsigned long long)image);
        vm_set(mi->base + mi->text, mi->text_size, kMemCode, 5);
        vm_set(mi->base + mi->ro, mi->ro_size, kMemCode, 1);
        vm_set(mi->base + mi->data, size - mi->data, kMemCodeData, 3);

        auto* ft = new FuncTable();
        ft->funcs = mi->funcs, ft->func_count = mi->func_count, ft->text_size = mi->text_size;
        ft->chunk_count = uint32_t((mi->text_size + FuncTable::kChunkBytes - 1) / FuncTable::kChunkBytes);
        ft->chunks = ft->chunk_count ? new std::atomic<void*>[ft->chunk_count] : nullptr;
        for (uint32_t c = 0; c < ft->chunk_count; c++) ft->chunks[c].store(nullptr, std::memory_order_relaxed);
        LoadedModule lm{mi, mi->base, size, ft};
        g_modules.push_back(lm);
        if (g_fast_count < 4) g_fast[g_fast_count++] = {lm.base, mi->text_size, ft};

        for (size_t k = 0; k < mi->symbol_count; k++) {
            const Symbol& s = mi->symbols[k];
            if (s.imported || !s.name[0] || s.bind == 0) continue;  // skip locals
            auto it = g_exports.find(s.name);
            if (it == g_exports.end() || s.bind == 1)  // global beats weak; first global wins
                if (it == g_exports.end()) g_exports[s.name] = mi->base + s.value;
        }
        log("loaded %s at %llx (%llu functions, %llu relocs)", mi->name, (unsigned long long)mi->base,
            (unsigned long long)mi->func_count, (unsigned long long)mi->reloc_count);
    }

    size_t hle = 0, missing = 0, linked = 0;
    for (auto& lm : g_modules) {
        const ModuleInfo* mi = lm.info;
        for (size_t k = 0; k < mi->reloc_count; k++) {
            const Reloc& r = mi->relocs[k];
            uint64_t* slot = reinterpret_cast<uint64_t*>(lm.base + r.offset);
            if (r.type == R_AARCH64_RELATIVE) {
                *slot = lm.base + uint64_t(r.addend);
                continue;
            }
            if (r.type != R_AARCH64_GLOB_DAT && r.type != R_AARCH64_JUMP_SLOT && r.type != R_AARCH64_ABS64) {
                log("%s: relocation type %u at %llx not handled", mi->name, r.type, (unsigned long long)r.offset);
                continue;
            }
            const Symbol& s = mi->symbols[r.sym];
            uint64_t target = 0;
            if (s.type == 2 || s.imported) {
                if (hle_lookup(s.name)) {
                    target = hle_address(s.name);
                    hle++;
                }
            }
            if (!target) {
                target = find_symbol(s.name);
                if (target) linked++;
            }
            if (!target && !s.imported) target = lm.base + s.value;
            if (!target) {
                // Unresolved: functions get a logging stub; data stays null.
                if (s.type == 2 || s.type == 0) target = hle_address(s.name);
                missing++;
            }
            *slot = target + uint64_t(r.addend);
        }
    }
    log("linked: %zu to HLE, %zu across modules, %zu unresolved", hle, linked, missing);
}

}  // namespace nx
