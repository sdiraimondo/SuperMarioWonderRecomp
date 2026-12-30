# Wonder on Android: where the memory goes (Galaxy S23, course 1-1)

Code and data study only (no build, no run). Inputs: `private/wonder/phone_{rec,pipe1,sync1,gpu1}/memory.txt`
(`tools/wonder_phone_memwatch.sh`, every 20 s) and the matching `nx.log`. "Est." means inferred, not measured.

## 1. What was measured

| run | title/map (t=60-120 s) | course (end) | Graphics end | Native end | MemAvailable end | guard Pss (nx.log) |
|---|---|---|---|---|---|---|
| rec | 2.09 GB | 3.63 GB | 1.17 GB | 0.09 GB | 0.94 GB | 1.34 peak, then 0.54 → 0.48 |
| pipe1 | 2.43 GB | 3.62 GB | 1.14 GB | 0.11 GB | 0.93 GB | similar |
| sync1 | 2.07 GB | 3.23 GB | 1.02 GB | 0.07 GB | 1.12 GB | similar |

Growth comes in steps at scene loads (title → map → course: +0.4, +0.5, +0.7 GB) and then stays flat, so it is
not a steady per-frame leak. Graphics grows at each step too (0.69 → 0.80 → 1.02 → 1.14 GB).

## 2. Why the guard sees 0.5-1.3 GB and dumpsys 3.6 GB

`memguard_android.cpp` reads only the `Pss:` line of `/proc/self/smaps_rollup`. dumpsys `TOTAL PSS` is
`Debug.MemoryInfo.getTotalPss()` = smaps Pss **+ SwapPss** + memtrack (GL/EGL mtrack). Two parts are invisible to it:

1. **GPU memory (~1.1 GB, "Graphics").** Adreno Vulkan allocations are kgsl buffers. Device-local ones are not
   CPU-mapped at all, and mapped ones (`/kgsl-3d0` VMAs, PFN-mapped) contribute no Pss. dumpsys gets them from the
   memtrack HAL (kgsl per-process accounting).
2. **Swapped-out anonymous memory (est. ~1.9 GB at the end).** The S23 swaps to zram. Under pressure, cold guest
   pages (heap, module data, the font, cold malloc) leave RAM. `Pss` drops, `SwapPss` rises, dumpsys TOTAL does not
   change. The evidence is the shape of the curve: guard Pss *fell* from 1.34 to 0.48 GB at the course load while dumpsys
   rose to 3.6 GB. 3.63 - 1.17 (Graphics) - 0.48 (Pss) ≈ 1.9 GB of SwapPss. Verify this with the `TOTAL SWAP PSS`
   field (item 4).

Consequences: the guard (5 GB limit in `config.txt`, 60 % of RAM by default) can never fire. dumpsys TOTAL also
overstates physical use, because zram pages cost ~1/2-1/3 of their size (ASTC/texture bytes compress poorly, ~1:1).
GPU memory is never swapped. **MemAvailable is the signal the LMK actually acts on.**

### 2.1 How the guard should measure (Android only; Mac/Windows untouched)

3. Track `vk_bytes` in the runtime: an atomic that each `vkAllocateMemory`/`vkFreeMemory` site updates (nvn_image.cpp:177,
   nvn_vk.cpp:440, nvn_frames.cpp:559, nvn_present.cpp:430, nvn_pipeline.cpp:615, nvn_dummy.cpp:44, nvn_debug.cpp).
   This is exact, costs nothing, and works on every platform (also log it on the Mac). Optional cross-checks:
   `VK_EXT_memory_budget` `heapUsage` when the driver exposes it, and `/sys/class/kgsl/kgsl/proc/<pid>/gpumem_*` when
   SELinux allows it (often denied to untrusted_app, so it must never be required).
4. Measure total = `Pss + SwapPss` (both lines of smaps_rollup) + `vk_bytes` + ~60 MB of driver/swapchain slack. This
   is the dumpsys-equivalent. Also log `MemAvailable` (`/proc/meminfo` is readable) and **act on it**: below 700 MB,
   trim (drop `g_reusable`, idle descriptor pools, cold images per item 12); below 350 MB, log and exit cleanly
   before the LMK does. Every 30 s, log a per-region split from `/proc/self/smaps` (Rss+Swap of the heap VMA at
   0x50_0000_0000, alias 0x20_..., modules, kernel region, `libwonder.so`, `[anon:libc_malloc]`): that turns the
   estimates below into measurements. Add `TOTAL SWAP PSS` (last field of the `TOTAL PSS:` line) to
   `wonder_phone_memwatch.sh`.

## 3. Budget (course 1-1 end state, ~3.6 GB dumpsys)

| category | est. MB | how estimated |
|---|---|---|
| **Graphics (measured 1,140-1,170)** | | |
| upload ring | 256 | `make_upload_buffer(256 << 20)`, nvn_vk.cpp:237, host-visible, allocated up front |
| texture + render-target images | ~750-800 | remainder of Graphics; ~1-2k images created per run (log counter); ASTC is native on Adreno 740 (0 decoded, log), BC not used |
| of which render targets | ~150-250 | Wonder's chain at handheld res; R11G11B10F stored as RGBA16F (8 B/px), D24S8 → D32S8 (5 B/px) |
| swapchain | ~50 | 5 images × 1080×2340×4 (log: "5 images"; asks 3, driver gives 5) |
| descriptor pools | ~20-55 | up to 4 slot pools (log: "4 slots"), each 65,536 UBO + 65,536 CIS + 16,384 SSBO…, maxSets 32,768; Adreno ~64-128 B/descriptor |
| pipelines / driver | ~30-60 | cache blob is 6.7 MB of binaries; per-pipeline driver objects |
| staging (`staging_alloc`) | 0 steady, 100-300 peak | ≥ 1 MB textures each get their own buffer, freed at retire; this is the spike at each scene load |
| **Non-GPU (dumpsys - Graphics ≈ 2,450, mostly swapped)** | | |
| guest heap, touched pages | ~1,800-2,000 | remainder; the game gets 3.2 GiB (`svc_process.cpp` info 6/21); it holds the *tiled copy of every packaged texture* (~same bytes as the GPU textures), models, archives, audio |
| guest module images + bss | ~60-80 | exefs main 28 MB / sdk 6 MB compressed, decompressed into the module range |
| `libwonder.so` resident text | ~60-120 | 173 MB r-x mapping (phone_maps.txt); file-backed, clean, reclaimable |
| shared font 5 | 23 | `hle_pl.cpp` `kernel_alloc` + memcpy of 22.9 MB shared_5.ttf (Arial Unicode based) |
| native heap | ~100 visible (+ swapped) | dumpsys Native Heap 0.07-0.11 GB at the end (0.4 GB at boot); SPIR-V words kept in `ShaderInfo` for every used shader (~35 KB each), `VkShaderModule` cache (nvn_pipeline.cpp:61), results.tsv map (2.6 MB raw), pipeline cache 6.7 MB |
| ART, system libs, stacks | ~100-150 | typical for a NativeActivity |
| RomFS caching (hle_fs.cpp) | ~0 | reads go straight to guest buffers, no cache |
| command lists, logs | < 20 | per-frame lists are recycled; logs are files |

## 4. Findings

5. **Textures exist twice.** The tiled copy stays in guest memory (the game loaded it there, and it is authoritative
   for re-uploads) and the untiled copy sits in a `VkImage`. On the phone, the guest copy is the main thing pushed
   to zram, and it compresses poorly.
6. **Fixed-size buffers sized for the Mac's worst case.** The 256 MB ring carries ~3.6 MB per frame in the course
   ("upload 3.6 MB" per frame in the log); the measured busy-submit peak was 67 MB on the Mac, and that was before
   ≥ 1 MB uploads moved to `staging_alloc`. No "upload buffer full" was logged on the phone.
7. **Scene loads spike.** Every ≥ 1 MB texture gets its own host-visible staging buffer (nvn_upload.cpp:225). A
   course load can hold hundreds of MB until the submit retires, exactly when MemAvailable is lowest.
8. **Possible image retention across scenes (hypothesis).** `MemoryPoolFinalize` (nvn_objects.cpp:114) does not drop the
   images of `Texture` objects over that pool. If Wonder frees a pool without `nvnTextureFinalize` for every
   texture, those images live until the object is re-initialised. Graphics stepping up by scene fits this, and
   also fits real content growth: item 4's live-image log decides.
9. Already fine: no ASTC/BC CPU decode on Adreno 740; `g_reusable` keeps images only 8 submits; kept/snapshot
   textures expire in 2 s; decommit does `MADV_DONTNEED`; frame-dump buffers exist only with `NX_DUMP_FRAMES`.
10. D24 → D32F costs nothing (4 B either way); D24S8 → D32S8 costs +1 B/px. Not worth the risk.

## 5. Ranked reductions

Target: dumpsys ≤ 2.5 GB and MemAvailable ≥ 2 GB. GPU cuts count 1:1 against MemAvailable; guest/native cuts count
partly (zram). Gate every change by `#ifdef __ANDROID__` or by a config default that only Android's `config.txt`
sets, so the Mac/Windows defaults do not change. Verify each one with `tools/wonder_phone_memwatch.sh <serial> out.txt`
over the same scripted pipe1 input (config in `phone_pipe1/config.txt`): compare the end-of-course TOTAL/Graphics/
MemAvailable with the baseline (3.62 GB / 1.14 GB / 0.93 GB), plus a frame-dump diff (`NX_DUMP_FRAMES`) for visual ones.

11. **Measurement first** (`memguard_android.cpp`, the `vk_bytes` counter, `wonder_phone_memwatch.sh`). Saves 0 MB, risk none.
    It makes every later number real (heap Rss+Swap, live image bytes by kind, staging peak). Verify: guard total within
    ±10 % of dumpsys TOTAL.
12. **Upload ring 256 → 64 MB on Android** (`nvn_vk.cpp:237`, new `NX_UPLOAD_RING_MB`, Android default 64). Saves
    **192 MB GPU**. Risk low: wrap waits on the oldest submit, logged as "upload buffer full". Verify: no such log line
    over the course run, fps unchanged.
13. **Release images when their pool is finalized** (`MemoryPoolFinalize`: move images of textures whose
    `memory` lies in [pool.memory, +size) to `g_grave`), only if item 11 shows growth across scenes. Saves **0-300 MB
    GPU** (unknown until measured). Risk medium (DEBUG.md #38/#42: slots sampling finalized textures; the dummy
    then applies). Verify: Graphics no longer steps up on map → course → map; frame-dump diff of 1-1.
14. **Evict cold sampled-only images** (cut 4 of ANDROID-PORT §6): images of CPU-uploaded, never-rendered
    textures not sampled for N s (e.g. 10 s, using `last_sampled`) are freed and re-uploaded from guest memory on
    the next use. Render targets are never evicted. Saves **150-300 MB GPU**. Risk medium-high: re-upload hitches,
    and a re-upload pages guest bytes back in from zram. Verify: Graphics after 2 min on the course, the log's upload
    MB/frame, frame-time spikes.
15. **Bound staging at scene loads** (`staging_alloc`, nvn_frames.cpp:544): above 64 MB staged in one submit, split
    the submit (or retire it) before allocating more; reuse a small pool of staging buffers. Saves **100-300 MB of
    peak** (none steady). Risk medium (DEBUG-2 #72 wrap bug class). Verify: Graphics at t=160/220 s no longer
    overshoots the plateau; MemAvailable minimum during the load.
16. **Native R11G11B10F on Adreno** (`nvn_format.cpp:51`, the widen paths in nvn_upload.cpp:20/125 and
    nvn_pipeline.cpp). Keep RGBA16F on MoltenVK, where Metal writes NaN/Inf. Saves **~30-60 MB GPU**. Risk medium
    (NaN bloom/blur regressions): diff the dialog blur and bloom frames.
17. **Right-size descriptor pools** (`make_descriptor_pool`, nvn_vk.cpp:414): log the per-submit peak, size to 2×
    that, and chain a second pool on exhaustion instead of failing. Saves **~20-40 MB**. Risk low. Verify: no
    "descriptor pool exhausted".
18. **Drop SPIR-V after pipeline creation** (`ShaderInfo` words in nvn_shaders.cpp; module cache nvn_pipeline.cpp:61):
    keep reflection only; on a module-cache miss, re-read `<hash>.spv` (~35 KB, cheap). Saves **~40-80 MB native**.
    Risk low-medium (patched_spirv needs the words: reload them). Verify: Native Heap, pipelines/s in the log.
19. **Smaller shared font 5**: ship a subset TTF (only the PUA/button glyphs and the ranges the game asks for) as
    `fonts/shared_5.ttf`. Data-only change, no code. Saves **~22 MB**. Risk low: check the button prompts and the menus.
20. **Swapchain**: render the present pass into a 1280×720-class buffer (`ANativeWindow_setBuffersGeometry`, the
    compositor scales) or a 3-image request the driver honours. Saves **~20-35 MB**. Risk low-medium (scaling
    quality, rotation transform 2).
21. **Guest heap (research, last).** The floor is the game's own working set. Do not shrink `TotalMemoryAvailable`
    (svc_process.cpp) without proof: the game may size fixed heaps from it and abort. Measure heap Rss+Swap first (item 11).

**Expected:** items 12+16+17+18+19+20 (low/medium risk) ≈ **330-430 MB**, of which ~260-330 MB is GPU. Adding items
13+14 gives ≈ **0.5-1.0 GB**, putting the course at ~2.6-3.1 GB dumpsys and ~1.4-1.9 GB MemAvailable. Reaching
≤ 2.5 GB dumpsys probably also needs the guest-heap story (item 21) or accepting that ~1.9 GB of it is
zram-backed SwapPss. **MemAvailable ≥ 2 GB is the better acceptance metric** for an 8 GB phone, and the GPU cuts
move it the most.

---

## Annexe : Shield TV (Tegra X1, 3 Go) — mesures 2026-12-27

Ce document a été rédigé pour la Galaxy S23 (8 Go). La Shield TV (3 Go, zram ~512 Mo, pas de swap efficace sous
pression) est une machine très différente : le jeu meurt par `signal 9 (Killed)` après ~4–5 min de jeu continu.

### Ce qui a été mesuré sur la Shield (build 10, instrumentation complète)

| Métrique | Valeur |
|---|---|
| `textureCompressionBC` | 1 — BC échantillonné en natif, **0 décodage CPU** |
| ASTC | natif, 0 décodé |
| Cache shaders | ~7,6 MB (4 232 entrées) — négligeable |
| Commandes (Cmd/handles) | ~0,5 MB — négligeable |
| Ring upload | 32 MB — faible |
| Images "rendered" (GPU-only) | ~335–500 MB, **non évictables** sans corrompre l'image |
| Images uploadées-only (évictables) | ~170 MB, libérées par `NX_EVICT_SECONDS` |
| VAMM guest (`MapPhysicalMemory`) | ~998 MB live — usage authentique du jeu, pas de duplication |
| RSS processus au décès | ~1,5 GB |
| MemAvailable au décès | ~180–240 MB ; SwapFree ~0 ; NvMapMemFree ~0 |

### Tests de réglages de rendu (résultat : aucun gain usable)

- `NX_RENDER_RES=720x405` (vs 960×540) : **images "rendered" inchangées** (~517 MB). Les cibles de rendu internes sont
  à la résolution native de Wonder (~1280×720), pas à `NX_RENDER_RES`.
- `NX_EVICT_SECONDS=5` : libère seulement les uploadées froides (~136 MB cumulés) ; les ~335 MB "rendered" restent.
- BC/ASTC natifs : pas de décodage hôte à supprimer.

### Conclusion Shield TV

Le working set (~1,5 GB RSS + ~0,7 GB NvMap) dépasse fondamentalement la marge d'une Shield 3 Go sous pression
système. **Aucun réglage de rendu simple ne permet une tenue en continu.** Les cibles de correction réelles
exigent des modifications de code structurelles (réduire le nombre de cibles de rendu simultanées, les rendre
évictables avec reconstruction, ou réduire le working set guest VAMM) — hors scope des réglages `config.txt`.

Le jeu reste **jouable par sessions de quelques minutes** (rendu, sauvegarde, texte, chargement de scène, gameplay
tous vérifiés fonctionnels).

### Mise à jour 2026-12-28 — OOM résolu (builds 29–30, portage Rust de `memory.cpp`)

La conclusion ci-dessus était valable avant l'instrumentation détaillée des images et l'éviction des cibles rendues
froides. Mesures du build 28 avec `NX_LOG_IMAGES=1` au gameplay :

- **527 Mo d'images GPU vivantes** : 353 Mo de cibles `rendered` (312 images, dont ~299 Mo inutilisées depuis > 5 s)
  et 174 Mo d'images `uploaded-only`. Le jeu conserve les cibles de rendu des scènes/menus précédents dans des objets
  `Texture` qu'il ne finalise jamais (`13 664` inits / `11 215` finalizes au diagnostic).
- **Atlas de glyphes 2048×8192 en RGBA8 = 67,1 Mo** (format Vulkan 37) : le contournement MoltenVK élargissait toutes
  les textures R8 en RGBA8, alors que le Tegra X1 stocke R8 nativement (16,8 Mo, facteur 4).
- Le reste (~174 Mo) était déjà évictable, mais seules les images jamais rendues l'étaient ; les cibles de rendu
  n'avaient pas de seuil d'éviction.

**Corrections (builds 29–30)**

1. **R8 natif** (`nvn_image.cpp`, `r8_widen()`) : l'élargissement RGBA8 n'est plus appliqué que sur `__APPLE__`
   (MoltenVK). Ailleurs, l'image reste R8 et la vue d'échantillonnage utilise le composant mapping Vulkan
   `(ONE, ONE, ONE, R)` (`nvn_pipeline.cpp`). `NX_R8_WIDEN=1` restaure l'ancien chemin. Vérifié : titre, menus et
   dialogues lisibles ; atlas 67,1 → **16,8 Mo**.
2. **Éviction des images rendues froides** (`nvn_image.cpp`, `evict_cold_images()`) : sur Android, une image rendue
   non utilisée depuis **5 s** est libérée, y compris si un objet `Texture` vivant la référence encore
   (`NX_EVICT_RENDERED_SECONDS=0` / `NX_EVICT_RENDERED_LIVE=0` désactivent). `image_of` la recrée en place et le GPU
   la re-rend au prochain usage. Désactivé par défaut hors Android (0 s).
3. **Portage Rust de `memory.cpp`** : `src/runtime/src/memory.rs` (crate `wonder-runtime`, staticlib liée à
   `libwonder.so`), ABI C dans `include/nx/memory_ffi.h`, pont `memory_bridge.cpp`, `run_build.sh` lance `cargo`
   avant CMake. Le P1 (`SetHeapSize` rétréci → `decommit` `MADV_DONTNEED` + `PROT_NONE`) et la recherche dynamique de
   la base alias sont conservés ; validé sur Shield.
4. **Pipelined par défaut** : sur GPU intégré (Tegra X1), `pipelined()` est déjà actif sans `NX_PIPELINED`
   (2 submits en vol, 4 slots). `NX_PIPELINED` n'est donc pas nécessaire dans `config.txt`. P2 VAMM reste inactif.

**Résultats mesurés**

| Métrique | Build 28 (avant) | Build 29/30 (après) |
|---|---|---|
| Images GPU vivantes (gameplay) | 527,0 Mo / 461 | **172–187 Mo** / 194–234 |
| dont cibles rendues | 352,8 Mo / 312 | **52–56 Mo** / 55–69 |
| dont uploaded-only | 174,1 Mo / 149 | 120–126 Mo / 139–161 |
| Atlas de glyphes | 67,1 Mo RGBA8 | **16,8 Mo R8** |
| `MemAvailable` au gameplay | ~185–274 Mo (OOM ~7 min avant) | **~350–408 Mo** |
| `NvMapMemUsed` | ~610–695 Mo | **~408–420 Mo** |
| RSS processus | ~1,56 Go | **~1,58–1,61 Go**, stable |
| Tenue continue | OOM vers ~7 min | **48/48 échantillons vivants** sur 8 min de surveillance, processus > 14 min |

Gameplay réel vérifié visuellement (titre, menus, chargement, champ de fleurs 3D, HUD, caméra, déplacement au stick
virtuel jusqu'à la fontaine, saut, dialogue de fleur, texte lisible). Build 30 testé avec les seuls défauts
automatiques (config de base + `NX_INPUT_SCRIPT` temporaire) : images 181 Mo, `MemAvailable` ~388–408 Mo, puis
lancement propre avec `config.txt` final à 5 lignes (titre à 30 FPS, `MemAvailable` ~1,24 Go).
APK final : build 30, `lastUpdateTime=2026-12-28 03:31:30`, shader id `354ebc2742ff8d8c` inchangé, données et
raccourci `fr.stephane.wondershortcut` préservés, `/data` ~2,1 Go libres.

## Mise à jour 2026-12-28 (suite) — build 31 : consolidation Rust + VAMM en Rust (P2 off)

### Build 32 (sparse inactif) → build 33 (correctif validé) — Shield TV, 2026-12-28

**Contexte** : la démo d'ouverture (build 31) montrait une saturation progressive :
- `VAMM live` 952 Mo → 1140,2 Mo (alias `0xebad7000..+64GB`, 1272 mappings, 287,7 Mo RSS) ;
- `MemAvailable` ~388–408 Mo → ~188 Mo, FPS 30 → 7,8, ANR puis mort signal 9 (~7 min) ;
- cause : alias VAMM `MAP_ANONYMOUS | MAP_NORESERVE`, non réclamable par le kernel.

**Build 32 : mécanisme jamais actif.** Le code livré n'a jamais créé ni mappé de fichier :
- double suffixe (`NX_ALIAS_SPARSE_PATH` se terminait déjà par `/wonder_alias_sparse`) → `alias_sparse_file_path()`
  produisait `.../wonder_alias_sparse/wonder_alias_sparse` ; `create_dir_all` visait le mauvais parent ;
- `setup_file_backed_alias()` ignorait les erreurs, loguait « ensured » sans fichier, et son retour était ignoré (aucun mapping) ;
- `try_punch_hole()` sous `cfg(target_os = "linux")` seulement (absent sur Android) et sans `FALLOC_FL_KEEP_SIZE` ;
- `nx_memory_decommit` : 3 paramètres Rust contre 2 dans `memory_ffi.h`.
Mesures build 32 en jeu (16 min) : alias anonyme (`file-backed=false`), fichier absent, `MemAvailable` ~385–411 Mo,
swap saturé (`SwapFree` ~20 Ko/512 Mo), RSS ~1,46–1,51 Go, `NvMap` 368–372 Mo, `/data` 2,37 Go libres, FPS ~29,4,
images 176,4 Mo/211 (2247 évincées, 3217,7 Mo).

**Build 33 : correctif.**
1. `runtime/src/memory.rs` : `create_sparse_alias_file()` crée le fichier tel quel sous `NX_ALIAS_SPARSE_PATH`, recréé
   neuf à chaque boot (`truncate` + `set_len(K_ALIAS_SIZE)` = **64 GiB**, 68 719 476 736 o, 0 bloc alloué au départ) ;
   `map_alias_file()` le mappe `MAP_SHARED | MAP_FIXED_NOREPLACE`, `PROT_NONE`, à `K_ALIAS_BASE_DEFAULT` ou dans le
   premier trou libre (`0xebad7000` sur Shield) ; le `File` reste ouvert dans `ALIAS_BACKING: OnceLock<Option<AliasBacking>>`.
   `decommit(addr, size)` fait `madvise(MADV_DONTNEED)` + `mprotect(PROT_NONE)`, détecte la portion dans l'alias et appelle
   `fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, len)` page-aligné (borné à l'alias) ;
   logs limités (8 premiers + puissances de 2, cumul Mo) ; repli anonyme si création/mapping échoue ; code mort supprimé ;
   aucun `unwrap()` hors tests, poison des mutex récupéré, pas de `static mut`.
2. ABI : `nx_memory_decommit(addr, size)` à 2 arguments partout (`memory_ffi.h`, `memory_bridge.cpp`, `memory.rs`, `vamm.rs`).
3. `platform_android.cpp` : `NX_ALIAS_SPARSE_PATH = internalDataPath + "/wonder_alias_sparse"` (inchangé, désormais utilisé).
4. `config.txt` : exactement 5 lignes ; `$D/frames` absent.

**Mécanisme** : les écritures invitées dans l'alias vont dans le page cache du fichier sparse (`MAP_SHARED`, compté
`Cached`, réclamable/écrit sur `/data` sous pression) au lieu de pages anonymes/zram ; `commit()` = `mprotect(RW)` ;
`decommit()` = `MADV_DONTNEED` + `PROT_NONE` + punch-hole qui libère les blocs du fichier.

**Validation build 33 (Shield, 2026-12-28)** :
- `cargo test` hôte : **14/14** (dont punch-hole réel sur fichier temporaire : blocs libérés, taille conservée, lecture à
  zéro ; bornes/alignement d'`alias_punch_range`) ; build APK 172 Mo, shader id `354ebc2742ff8d8c` inchangé, 0 warning Rust.
- `$D/frames` absent, `/data` 2 357 576 KiB libres avant install (> 1,5 Go) ; `adb install -r` `Success`,
  `lastUpdateTime=2026-12-28 18:22:49` ; données (`analysis`, `extract`, `spirv`, `user`), stamp `.apk-shaders`
  (`354ebc2742ff8d8c`) et raccourci `fr.stephane.wondershortcut` préservés.
- Boot : fichier sparse 64,0 GiB / 0 KiB alloué, alias mappé `MAP_SHARED` file-backed à `0xebad7000`,
  `vamm: disabled (P2 off by default; ...)`.
- Gameplay validé par captures (titre → L+R → 6× A → Peach/Daisy → HUD + déplacement stick droit) ; session PID 4650
  >23 min (18:22:49→18:46) dont 13 min de monitoring /30 s, aucun OOM/ANR/crash :
  - `MemAvailable` **1,01–1,05 Go** (vs 385–411 Mo build 32), `SwapFree` ~170 Mo (vs ~20 Ko), `Cached` ~1 Go ;
  - RSS **829–918 Mo** (vs 1,46–1,51 Go), `NvMap` 414–420 Mo ;
  - FPS moyen **29,6** (677 échantillons, max 30,2, un 0,0 au chargement, min hors chargement 13,6), 300 hitches ;
  - images 176,2 Mo/210 (1050 évincées, 1273,1 Mo) ;
  - sparse : 1 958 032 blocs × 512 = **956 Mio** alloués, constants sur 13 min ; 13 lignes de log punch-hole
    (256–511 événements, 12,1 Mo libérés au dernier log), 0 échec ;
  - `/data` 1 379 204–1 380 264 KiB libres en jeu (~1,32 GiB) ; fichier tronqué/recréé au prochain boot (espace rendu
    entre deux lancements). Vigilance : ~1 Go de RAM est déplacé vers `/data` pendant le jeu ; surveiller `/data` si le
    working set alias augmente.

**VAMM P2** : reste désactivé par défaut (`NX_VAMM_IDLE_SECONDS`/`NX_VAMM_PROTECT_SECONDS` positifs requis ; aucun
`vamm sweep` dans le log) ; le mutex pris dans le handler `SIGSEGV`/`SIGBUS` n'est pas async-signal-safe (documenté dans
`vamm.rs` et `vamm_fallback.cpp`) et doit être sécurisé avant toute activation future.

**Docs** : `ORCH_BRIEF.md` et ce fichier corrigés (la description build 32 précédente — fichier « 1 GiB », mécanisme
actif, 6,38 Go libres — était erronée).

## Mise à jour 2026-12-28 (suite) — build 31 : consolidation Rust + VAMM en Rust (P2 off)

### Étape 1 — consolidation du portage Rust
- Crate `wonder-runtime` restructuré : `runtime/src/lib.rs` expose `memory` et `vamm` ; `Cargo.toml` utilise
  `path = "src/lib.rs"` et `crate-type = ["staticlib", "rlib"]` (staticlib Android et tests hôte).
- `memory.rs` : `VmMap` pur (set/split/trou/free/query), `find_free_gap_from_maps` pur, base alias en `AtomicU64`,
  verrous récupérant le poison, aucun `unwrap()` runtime ; ABI C `include/nx/memory_ffi.h` et pont `memory_bridge.cpp`
  inchangés.
- Lien multi-plateforme (`src/CMakeLists.txt`) : Android lie `memory_bridge.cpp` + `libwonder_runtime.a` ;
  Apple/Unix/Windows compilent `memory.cpp` + `vamm_fallback.cpp` (portable, `VirtualProtect` Windows).
- Tests : 12 tests unitaires Rust passent via
  `cargo test --manifest-path src/runtime/Cargo.toml` (x86_64 hôte) : carte mémoire, gap search, config VAMM,
  compteurs, sweep page-aligné/rate-limit 5 s, fautes. Syntaxe C++ du repli vérifiée (`g++ -std=c++20 -fsyntax-only`).

### Étape 2 — VAMM bookkeeping/politique en Rust
- `runtime/src/vamm.rs` : `VammConfig` (env parsée/cachée par `OnceLock`), fast-path `AtomicBool` désactivé par
  défaut, `VammBook` pur (track map/unmap, compteurs, plan sweep, protect/decommit, fault/unprotect), ABI C
  `include/nx/vamm_ffi.h`. `nx_vamm_init()` appelé au boot ; code VAMM retiré de `kernel.cpp` ; `vamm_fallback.cpp`
  pour non-Android.
- P2 reste désactivé par défaut (`NX_VAMM_IDLE_SECONDS`/`NX_VAMM_PROTECT_SECONDS` positifs requis) ; le boot log
  `vamm: disabled (...)` et aucun `vamm sweep` n'apparaît. Le mutex du handler SIGSEGV/SIGBUS est documenté comme
  non async-signal-safe avant activation future.
- Cohérence corrigée : compteurs protégé sur remap/unmap/decommit, et fault déprotégeant toute la plage page-alignée
  du bloc (au lieu d'une page) ; `mprotect` en échec conserve l'état protégé.

### Validation Shield (build 31)
- `adb install -r` : `Success`, `lastUpdateTime=2026-12-28 11:21:40` ; stamp SPIR-V `354ebc2742ff8d8c` inchangé ;
  données (`analysis` 67 Mo, `extract` 3,5 Go, `spirv` 400 Mo, `user` 40 Ko) et raccourci préservés ; `frames` absent ;
  `/data` ~2,1 Go libres.
- Titre à 30 FPS (794 Mo), chargement puis gameplay atteints (champ de fleurs, HUD 30 FPS, images 175,2 Mo/203,
  `MemAvailable` 382–423 Mo, `NvMap` 413 Mo) ; déplacement au stick virtuel jusqu'à la fontaine et dialogue de fleur
  « Hey there! ». Aucun log d'activation/sweep VAMM.
- Config finale remise exactement à 5 lignes, fichier temporaire supprimé ; app relancée sur l'écran titre
  (pid 16389, `MemAvailable` ~1,0 Go, `NvMap` ~458 Mo).

## Build 34 / P1 — Notes mémoire Shield TV (2026-12-28)

### Décisions P1

- **Pool/arène host-visible** : `kArenaBlockSize = 2 MiB`, `kArenaRetainBytes = 32 MiB`. allocation bump alignée. Remplacement d'un `VkBuffer`+`VkDeviceMemory` par une plage compute persistante. 2 blocs d'arène créés depuis le boot, pas de churn gameplay.
- **Padding adaptatif** : `buffer_pad_min(0x10000)` : 16 octets si `vk_features().robustBufferAccess` dispo (NVIDIA, Intel, Adreno), `0x10000` (64 Ko) sinon. Fallback `NX_PAD_BUFFERS=1` pour Metal/Apple.
- **Logs** :
  - `staging:` inclut buffers dédiés + blocs d'arène créés.
  - Nouvelle ligne `persistent:` pour plages/octets par période et état de l'arène.
  - `memory: ... staging` compte la mémoire réelle vivante (buffers + blocs).
- **`memory.cpp` reste backend de repli non-Android** : Android utilise `memory.rs` via `memory_bridge.cpp` + staticlib `wonder-runtime`.
- **Build 33** : alias VAMM `64 GiB sparse` `<internalDataPath>/wonder_alias_sparse`, recréé/tronqué à chaque boot, mappé `MAP_SHARED | MAP_FIXED_NOREPLACE` à `0xebad7000` ; `decommit` = `MADV_DONTNEED` + `mprotect(PROT_NONE)` + `fallocate(PUNCH_HOLE|KEEP_SIZE)`.
- **ABI `nx_memory_decommit(uint64_t addr, uint64_t size)`** unifiée à 2 arguments ; `NX_ALIAS_SPARSE_PATH` posé dans `android_main()`.
- **Aucune modification P1 n'est commitée** : le dépôt local a de nombreux changements Rust/Android/docs non commités à isoler du futur patch upstream.
- **Upstream `origin/main` (= HEAD local `4da5430`, clone grafted/shallow)** contient déjà async/pipelined/chunks/`staging_alloc`/`pad_min`/`upload_alloc`, mais pas `persistent_alloc` ni `flush_ring` ; le patch upstream P1 devra donc être adapté à cette base sans embarquer les correctifs privés (ring flush, Rust, Android, images).

### Bilan build 34 / P1

- **Stabilité** : 20 min monitoring, PID 12940 (`:game`) stable, aucun crash/ANR/OOM.
- **FPS** : 29.0–30.1 sur la quasi-totalité, un échantillon à 14.9 FPS (replay 48.58 ms).
- **Mémoire** : `staging: 4.2 MB (2 buffers)` (gain ~91 % vs build 33 : 47.8 Mo/60 frames) ; `persistent: 720 ranges, 0.6 MB /60 frames` (12 ranges/frame, 0.01 Mo/frame).
- **Arena** : 2 blocs d'arène de 2 MiB depuis le boot, 0 free blocks pendant le gameplay (pas de churn).
- **Config** : exactement 5 lignes, pas de variable de test.
- **SPIR-V** : inchangé (stamp `354ebc2742ff8d8c`).
- **Écart vs build 33** : `MemAvailable` ~730–756 Mo vs ~1,01–1,05 Go ; `RSS` ~950–1013 Mo vs ~830–920 Mo ; pas de croissance sur 10 min ; écart probablement lié à état/scènes chargées, pas à l'arène.
- **Hitches** : 1er déplacement 3 FPS / 342 ms (chargement scène) ; monitoring 14.9 FPS / 48.58 ms ; aucune création bloc arène pendant hitches.
- **Portabilité** : padding adaptatif selon `robustBufferAccess` ; Shield derrière `NX_TARGET_SHIELD` ; autres Android fallback portable.

### Commandes de validation build 34

```bash
# Vérifier config.txt exactement 5 lignes
adb shell "cat /sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/config.txt | wc -l"

# Vérifier stamp SPIR-V
adb shell "cat /sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/spirv/.apk-shaders"

# Vérifier /data libre avant install
adb shell "df -k /data | tail -1 | awk '{print \$4}'"

# Installer build34
adb install -r wonderrecomp.apk
# Vérifier Success et lastUpdateTime

# Vérifier $D/frames absent
adb shell "ls -la /sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/frames 2>&1 | head -1"

# Vérifier sparse et données préservées
adb shell "ls -l /sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/wonder_alias_sparse 2>&1 | head -1"
adb shell "ls -d /sdcard/Android/data/io.github.belmantegu.wonderrecomp/files/analysis /extract /spirv /user 2>&1"

# Arêter proprement
adb shell "am force-stop io.github.belmantegu.wonderrecomp"

# Vérifier /data libre après arrêt
adb shell "df -k /data | tail -1 | awk '{print \$4}'"
```

**Limitations** : sans device non-Shield, FPS/mémoire réels impossibles à certifier. Le code est conçu portable first ; les bénéfices mémoire (~91 % staging gain) devraient se traduire sur tout device Vulkan avec mémoire limitée.
