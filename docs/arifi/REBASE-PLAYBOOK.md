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

### 5. Hardware Verification Gate (Settled X1 Box)
Run our canonical 5-model smoke check against the previous release (`v1.0.0-b12898` baselines in `docs/PERFORMANCE.md`):
- **Ornith-1.5-35B** (Plain `pp2k` ≥ `739`, DFlash2 Bellman DP coding ≥ `41.5`, chat ≥ `44.0`, `TOKENS_EXACT`)
- **Qwen3.8-Flash-Next 125B** (Plain `pp2k` ≥ `253`, DFlash2 chat ≥ `27.5`, `TOKENS_EXACT`)
- **Qwen3.8-27B Dense** (Plain ≥ `4.68`, DFlash2 chat ≥ `14.0`, `TOKENS_EXACT`)
- **Tencent Hy4-Flash 220B** (Plain load + lazy Engram ≥ `8.8`, Native 0-KV `DFly2` coding ≥ `12.0` / ceil ≥ `22.0`)
- **DeepSeek-V4.1-Flash-1017 763B** (Auto NVMe MoE pool + DSpark chat ≥ `14.0`, bit-exact to Plain)

### 6. Promote & Tag Release
```bash
git checkout main
git merge --ff-only rebase/bXXXXX
git tag -a v1.1.0-bXXXXX -m "ArifiLabs llama.cpp v1.1.0-bXXXXX"
git push origin main --tags
```
Pushing the `v*` tag automatically triggers `.github/workflows/arifi-release.yml` to build and publish **both Windows `.zip` and Linux `.tar.gz`** binaries with SHA-256 checksums on GitHub Releases!
