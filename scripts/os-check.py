#!/usr/bin/env python3
"""
ArifiLabs llama.cpp — Windows/Linux Portability Boundary Guard.

Verifies that ArifiLabs-added source files keep OS-specific headers/APIs
strictly inside the documented boundary files (docs/arifi/PLATFORMS.md)
and properly guarded with #ifdef _WIN32 / #ifdef __linux__.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# ArifiLabs-owned files to audit
ARIFI_FILES = [
    "common/arifi-profile.cpp",
    "common/arifi-profile.h",
    "common/speculative-adaptive.h",
    "ggml/src/ggml-backend-moe-cache.h",
    "src/llama-arifi-power.cpp",
    "src/llama-arifi-power.h",
    "src/llama-loop-adapter.cpp",
    "src/llama-loop-adapter.h",
    "src/llama-moe-disk.h",
    "src/llama-moe-pool.cpp",
    "src/llama-moe-pool.h",
    "src/models/dfly2-glm53.cpp",
    "src/models/dfly2-hy4.cpp",
]

# Files explicitly permitted to contain guarded OS-specific APIs
OS_BOUNDARY_ALLOWLIST = {
    "src/llama-arifi-power.cpp",
    "src/llama-moe-disk.h",
    "src/llama-moe-pool.cpp",
}

WIN_PAT = re.compile(r'#\s*include\s*<windows\.h>|CreateFileW|timeBeginPeriod|SetProcessInformation|GlobalMemoryStatusEx', re.I)
LINUX_PAT = re.compile(r'/proc/meminfo|io_uring|pread64', re.I)
GUARD_PAT = re.compile(r'#\s*if(def)?\s+.*(_WIN32|__linux__|__unix__)')

errors: list[str] = []
checked = 0

for rel in ARIFI_FILES:
    p = ROOT / rel
    if not p.exists():
        continue
    checked += 1
    txt = p.read_text(encoding="utf-8", errors="replace")
    has_win = bool(WIN_PAT.search(txt))
    has_lin = bool(LINUX_PAT.search(txt))
    if (has_win or has_lin) and rel not in OS_BOUNDARY_ALLOWLIST:
        errors.append(f"OS-specific API leaked outside boundary allowlist: {rel}")
    if (has_win or has_lin) and not GUARD_PAT.search(txt):
        errors.append(f"OS-specific API missing #ifdef _WIN32 / __linux__ guard: {rel}")

if errors:
    print("OS-CHECK FAILED:")
    for e in errors:
        print("  -", e)
    sys.exit(1)

print(f"OS-CHECK OK ({checked} ArifiLabs files audited; OS boundaries clean for Windows + Linux)")
