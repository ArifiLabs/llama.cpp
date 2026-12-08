# ArifiLabs `llama.cpp` — Upstream Rebase Playbook

> **Goal:** Rebase cleanly onto any future `ggml-org/llama.cpp` release (`b13xxx+`) in under an hour with **zero lost wins**, **zero silent regressions**, and **green Windows + Linux CI**.

---

## Repository Remotes (Keep Exactly Two)
- `origin` → `https://github.com/ArifiLabs/llama.cpp.git` (ArifiLabs release fork)
- `upstream` → `https://github.com/ggml-org/llama.cpp.git` (official upstream)

Never add random throwaway fork remotes to `source/`. Study third-party forks in a temporary scratch clone outside `products/llama.cpp/source/`.

---

## Step-by-Step Rebase Procedure

### 1. Snapshot Before Touching Anything
```bash
git fetch upstream --tags
git tag backup/pre-rebase-$(date +%Y%m%d) HEAD
```

### 2. Inspect What Upstream Absorbed
Compare upstream commits since our last base tag (`b12898` / `441d045986`) against `docs/WIN-INVENTORY.md`:
```bash
git log --oneline 441d045986..upstream/master -- ggml/src/ggml-vulkan/ src/models/ common/speculative.cpp
```
- Check if upstream merged any PRs we carried early (`#32528`, `#33197`, `#32915`, `#33373`, `#33488`, `hy_v4_next_dfly`, etc.).
- Note which modules in `docs/WIN-INVENTORY.md` are now upstream-native so you accept upstream's version cleanly instead of keeping duplicate hunks.

### 3. Rebase (or Clean Merge) on a Staging Branch
```bash
git checkout -b rebase/bXXXXX main
git rebase upstream/master
# (Because main carries only clean release commits on top of the last upstream base,
#  conflicts are localized to the few Vulkan/speculative files listed in WIN-INVENTORY.md.)
```

### 4. Verify Portability & Compile (Windows + Linux)
1. Run OS boundary guard:
   ```bash
   python scripts/os-check.py
   ```
2. Build on Windows (`build-win`) and run unit tests:
   ```powershell
   ctest --test-dir build-win -R "test-speculative-adaptive|test-quantize-fns" --output-on-failure
   .\build-win\bin\arifi-mmv-width.exe
   ```
3. Push `rebase/bXXXXX` as a PR (or branch) to GitHub to verify **both Windows x64 Vulkan AND Linux x64 Vulkan CI pass green**.

### 5. Hardware Verification Gate (Settled X1 & SER7 Boxes)
Run our canonical end-to-end `llama-server` smoke check against the previous release (`v1.2.3` baselines in `docs/arifi/PERFORMANCE.md`):
- **Qwen4-35B-A3B** (Plain `pp2k` >= `615`, DFlash2 coding >= `43.0`, D-MTP `10.2K` warm >= `62.0` `6/6` exact, `50K` sparse >= `535` `3/3` needles, `128K` PHOTON-512+K8V4 >= `560` pp `5/5+7747`, `--cache-disk-dir` hard-restart bit-exact SHA)
- **PHOTON-Hopfield Dense** (`--photon-open 1.0` == `EXACT_MATCH` stock; `--photon-open 0.05` 28K `>= 1.45×` 890M / `>= 1.30×` 780M, `36/36` needles)
- **Native Vulkan `F8_E4M3` KV** (`-ctk f8_e4m3 -ctv f8_e4m3`: `0` aborts across Qwen4/Inkling/Ornith/MiniCPM5, Qwen4 PPL delta <= `+0.5%` vs `f16`)
- **Flint-v1.1 NVFP4** (Plain short >= `39.4`, server `pp2k` >= `710`, Q4_K_M >= `800`, `36K` `3/3` needles >= `400`, `221K` `5/5+7747`)
- **Inkling-2-Mini GSQ-RCO IQ3_S** (`DFlash2` ceil >= `47.0`, `pp2k` >= `382`, `32K` `3/3` needles >= `320`, `0× CONT`)
- **Ornith-1.5-35B** (Plain `pp2k` >= `800` Q4 / `825` IQ2, `32K` >= `495` `3/3` needles, DFlash2 ceil >= `108.0`)
- **DeepSeek-V4.1-Flash-1017 763B** (Auto NVMe MoE pool + Hyperflare + 0-KV DFly2-B6 >= `15.0` ceil / `8.4` code / `72.0` pp2k, bit-exact to Plain)
- **Linux SER7 780M Mesa RADV `wave64` + Zen 4 CPU:** `test-backend-ops` (`16,733/16,733` PASS incl. `TOP_K` 534, `LIGHTNING_INDEXER` 294, `F8_E4M3` 169), `0` AMDGPU resets, `0` env vars.

### 6. Promote & Tag Release
> **Build-Number Hygiene:** Always commit all README/docs/asset changes FIRST, read the exact `N = git rev-list --count HEAD`, verify README matches `vX.Y.Z-bN`, and then tag `vX.Y.Z-bN` so README and GitHub tag never drift by 1 commit.
```bash
git checkout main
git merge --ff-only rebase/bXXXXX
N=$(git rev-list --count HEAD)
git tag -a v1.2.3-b${N} -m "ArifiLabs llama.cpp v1.2.3-b${N}"
git push origin main --tags
```
Pushing the `v*` tag automatically triggers `.github/workflows/arifi-release.yml` to build and publish **both Windows `.zip` and Linux `.tar.gz`** binaries with SHA-256 checksums on GitHub Releases!
