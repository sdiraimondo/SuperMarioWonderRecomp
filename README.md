# Super Mario Bros. Wonder (Nintendo Switch) on NVIDIA Shield TV

A fork of the static recompilation of **Super Mario Bros. Wonder** (Nintendo Switch, 1.0.0,
title ID `010015100B514000`) into a native Android TV build for the **NVIDIA Shield TV**
(Tegra X1, 3 GB RAM). The game's AArch64 machine code is recompiled to C++ and runs on
native **Vulkan 1.1**; no emulator runs. This fork adds memory optimizations and a Rust
memory-management port tuned for the Shield's constrained memory.

Upstream project: [BelmanteGu/SuperMarioWonderRecomp](https://github.com/BelmanteGu/SuperMarioWonderRecomp)
(a [Projeto Belmante](https://www.youtube.com/@belmante) project). This fork focuses on
Shield TV / Android TV only.

> [!IMPORTANT]
> **This repository contains no game code or assets.** You need your own legally dumped
> copy of Wonder 1.0.0, plus your own keys and firmware. Everything derived from the game
> (the extracted data, the translated shaders, the built APK) stays in `private/`
> (gitignored) and is produced locally. Instructions on how to obtain the game are **not**
> provided.

Status: **v0.3.0-shield**. Tested on an NVIDIA Shield TV (foster_e, Tegra X1, 3 GB RAM)
with Android 11, in 20+ minute gameplay sessions with no crash, ANR or OOM.

## Status

The game boots to its title screen and plays: title, user select, character select, the
world map and a full course (Pipe-Rock Plateau) render and run correctly, with the elephant
power-up, movement, jumping and block effects.

| Milestone | Goal | Status |
|---|---|---|
| 1 | The game boots and reaches gameplay on Shield TV | ✅ Done |
| 2 | Stable 30 fps: no crash in a 20-minute session, no OOM/ANR | ✅ Done |
| 3 | Memory: staging reduced from 47.8 MB to 4.2 MB per frame (P1) | ✅ Done |
| 4 | Rust memory port (guest address space, VAMM accounting) | ✅ Done, VAMM disabled by default |
| 5 | 60 fps on the Shield's Tegra X1 | ❌ Not met (see below) |
| 6 | Release: APK published, no game file in the repository | ✅ Done |

### What works

- **CPU:** the game's `main` and SDK are recompiled to C++ and run natively on arm64.
- **Graphics:** Wonder draws through **NVN**, Nintendo's own graphics API. The `nvn*`
  functions are implemented on native Vulkan 1.1 for the Tegra X1. All 12,751 Maxwell
  shader blocks were translated to SPIR-V ahead of time with the Ryujinx translator (MIT).
- **Textures:** untiled from the block-linear layout; ASTC and BCn are sampled natively.
- **P1 memory optimizations:**
  - Host-visible arena for persistent compute copies (`persistent_alloc`), 2 MiB blocks,
    32 MiB shared retain pool: staging memory drops from 47.8 MB to 4.2 MB per frame.
  - Adaptive buffer padding: 16 bytes where the device has `robustBufferAccess`
    (VK_EXT_robustness2, present on the Shield), 64 KiB otherwise.
- **Rust memory port:** guest address space (commit/decommit, Horizon-style memory map)
  and VAMM block accounting ported to Rust behind a stable `extern "C"` ABI. No panics
  across the FFI boundary: no `static mut`, no runtime `unwrap()`, poisoned mutexes
  recovered.
- **Shield TV memory strategy:** a 64 GiB sparse file (`wonder_alias_sparse`) mapped
  `MAP_SHARED` as the guest alias region; decommit uses `MADV_DONTNEED` + `mprotect` +
  `fallocate(PUNCH_HOLE|KEEP_SIZE)`, so guest memory lives in the page cache and is
  reclaimable under pressure instead of anonymous/zram pages.
- **Audio:** the SDK's own AudioRenderer runs in process.
- **Input:** gamepad (USB/Bluetooth) and on-screen touch controls (can be disabled, see
  below).

### Known limits

- **60 fps is not met on the Shield.** The Tegra X1 holds a stable 30 fps (`NX_FPS_CAP=30`)
  in course play; scene transitions cause brief hitches (down to ~15 fps for one frame
  window, ~50-80 ms replays) while assets stream in. These hitches are not caused by the
  arena or the padding changes.
- **VAMM (P2) is disabled by default.** The cold-block policy works, but its fault path
  runs in the SIGSEGV/SIGBUS handler and takes a mutex that is not async-signal-safe;
  enabling it (`NX_VAMM_IDLE_SECONDS` / `NX_VAMM_PROTECT_SECONDS` positive) can deadlock.
  It stays off until the fault path is made async-signal-safe.
- **Memory headroom is tight.** With the game running, ~730-756 MB stay available on the
  3 GB device; the sparse alias file occupies ~1 GiB of `/data` while playing and is
  recreated fresh at every boot.
- **Android TV only.** This fork is built and tested for the Shield's arm64/Android 11
  target; other Android devices should work through the portable fallbacks but are not
  tested here.

## Controls

- **Gamepad:** the usual face buttons, D-pad/analog stick, shoulders and triggers.
- **Touch (on-screen):** A/B/X/Y around the bottom right, ZR/R/L/+/− along the top; the
  left half of the screen is a virtual stick (pushed far, it also holds Y, so running needs
  no second thumb).
- **Disable the touch overlay** (TV/controller-only mode): add `NX_TOUCH_SHOW=0` to
  `config.txt` in the app's data directory.

## Quick start (release archive)

1. Download `wonder-shield.apk` from the
   [Releases](https://github.com/sdiraimondo/SuperMarioWonderRecomp-ShieldTV/releases) page.
2. Install it on your Shield TV:
   `adb install -r wonder-shield.apk`
3. Provide your own game data (extracted Wonder 1.0.0 files) in the app's data directory,
   then launch the game.

The APK needs an arm64 device with a Vulkan 1.1 driver and at least 3 GB of RAM.

### Configuration

`config.txt` (in `/sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/`) holds the
runtime settings. The shipped build uses exactly:

```
NX_HANDHELD=1
NX_FPS_CAP=30
NX_GPU_TURBO=1
NX_MEM_LIMIT_GB=6
NX_RENDER_RES=960x540
```

## Building from source

Requirements: `git`, `cmake`, `ninja`, the Android SDK with NDK 28.2 and build-tools 35,
Vulkan headers, a Rust toolchain (for the `wonder-runtime` crate), and your own legally
dumped copy of Wonder 1.0.0 (extracted data + translated shaders, kept in `private/`,
never committed).

```sh
git clone https://github.com/sdiraimondo/SuperMarioWonderRecomp-ShieldTV.git
cd SuperMarioWonderRecomp-ShieldTV
# Place your extracted game data and shaders under private/wonder/ (gitignored), then:
bash android/build_apk.sh --game wonderrecomp
```

The build script compiles the Rust runtime crate (`cargo build --release`, staticlib),
then the C++ runtime and the recompiled game code with the NDK, and packages the signed
APK. The translated shaders (SPIR-V, shader id `354ebc2742ff8d8c`) come from your own
dump; they are not part of this repository.

## How it works

1. The game's AArch64 code was statically recompiled to C++ (upstream project); the
   recompiled code and the SPIR-V shaders are generated from your own dump and never
   committed.
2. The runtime implements Nintendo's NVN API on Vulkan: command buffers are recorded and
   replayed per submit, textures are untiled and uploaded, shaders are looked up by hash.
3. This fork adds, on top of upstream:
   - `runtime/src/nvn/nvn_frames.cpp`: the host-visible arena for persistent compute
     copies and the per-frame staging/persistent accounting logs.
   - `runtime/src/nvn/nvn_sets.cpp` / `nvn_written.cpp`: adaptive buffer padding driven by
     the device's `robustBufferAccess` feature.
   - `runtime/src/memory.rs`, `vamm.rs`, `lib.rs` + `memory_bridge.cpp`: the Rust guest
     memory and VAMM port behind the `extern "C"` FFI (`memory_ffi.h`, `vamm_ffi.h`),
     with the Shield's sparse-file alias region and punch-hole decommit.
   - `NX_TARGET_SHIELD` build flag: guards the Shield-specific alias address and sparse
     file; other platforms fall back to the portable paths.

## Repository layout

- `runtime/`: the C++ runtime (NVN-on-Vulkan implementation, kernel, audio, input) and the
  Rust crates (`src/lib.rs`, `src/memory.rs`, `src/vamm.rs`).
- `runtime/src/nvn/`: the NVN translation layer (frames, sets, draws, images, shaders,
  upload, written ranges).
- `android/`: the APK build script and the Wonder manifest/launcher.
- `docs/nvn/android-perf/MEMORY.md`: memory design notes and build validation logs.
- `private/` (gitignored): your extracted game data, translated shaders and built APK.
  Never committed.
- `tools/`: shader translator harness and utilities.

## Legal

- Super Mario Bros. Wonder is a trademark and copyright of Nintendo. This project is
  **not affiliated with, endorsed by or sponsored by Nintendo.**
- The repository contains only original code, configuration values and third-party code
  under its own license. It contains **no** copyrighted game code, assets, keys or
  firmware, and no build made from them.
- The release APK contains the **recompiled game code** (a translation of the game's
  AArch64 code) and shaders derived from your dump, but not the game's data. Using and
  distributing it is your responsibility, under the copyright law of your country.
- Do not open issues or pull requests containing game files, or links to download the game.
- Please support the official release: buy the game.

## Credits

- [BelmanteGu/SuperMarioWonderRecomp](https://github.com/BelmanteGu/SuperMarioWonderRecomp)
  (Projeto Belmante): the upstream static recompilation, the runtime and the shader
  translation pipeline this fork is built on.
- [Ryujinx](https://github.com/Ryujinx/Ryujinx) (MIT): the Maxwell-to-SPIR-V shader
  translator used for the 12,751 shader blocks.
- Nintendo: Super Mario Bros. Wonder.

## License

The project's own code and documentation are under the MIT License (Copyright BelmanteGu),
as in the upstream repository. See [LICENSE](LICENSE). The game is not part of this
repository and is not covered by this license.