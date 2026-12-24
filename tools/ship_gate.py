#!/usr/bin/env python3
"""
ArifiLabs llama.cpp Spec-as-Code Ship Gate (aligned with llama-voice.cpp @ 40a449d)
===================================================================================
Single-command executable verification gate driven directly by
`docs/facts/capabilities.json` (schema v2).

Usage:
    python tools/ship_gate.py --generate-docs   # regenerate docs/CAPABILITIES.md
    python tools/ship_gate.py --quick           # fast pre-push / commit gate (~5-15s)
    python tools/ship_gate.py --full            # full release gate (adds heavy TBO + site checks)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any

SRC_ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC_PATH = SRC_ROOT / "docs" / "facts" / "capabilities.json"
DOCS_OUT = SRC_ROOT / "docs" / "CAPABILITIES.md"
PARENT_ROOT = SRC_ROOT.parent


def find_build_bin() -> pathlib.Path | None:
    candidates = [
        PARENT_ROOT / "build-win-v131" / "bin",
        SRC_ROOT / "build" / "bin",
        SRC_ROOT / "build" / "bin" / "Release",
    ]
    env_dir = os.environ.get("ARIFI_BUILD_BIN")
    if env_dir:
        candidates.insert(0, pathlib.Path(env_dir))
    for c in candidates:
        if c.exists() and (any(c.glob("test-*.exe")) or any(c.glob("test-*"))):
            return c
    return None


def resolve_bin(bin_dir: pathlib.Path, name: str) -> pathlib.Path:
    for cand in (bin_dir / f"{name}.exe", bin_dir / name):
        if cand.exists():
            return cand
    return bin_dir / name


def render_capabilities_md(spec: dict[str, Any]) -> str:
    lines: list[str] = [
        "<!-- AUTO-GENERATED FROM docs/facts/capabilities.json BY tools/ship_gate.py --generate-docs -->",
        "<!-- DO NOT HAND-EDIT THIS FILE: tools/ship_gate.py FAILS ON ANY DRIFT -->",
        "",
        f"# {spec.get('product', 'ArifiLabs llama.cpp')} — Verified Capabilities (Spec-as-Code v{spec.get('schema_version', 2)})",
        "",
        f"- **Branch:** `{spec.get('branch', 'v1.3.1-dev')}`",
        f"- **License:** `{spec.get('license', 'MITNC-1.0')}`",
        f"- **Total Verified Capabilities:** `{len(spec.get('capabilities', []))}`",
        "",
        "| ID | Area | User Promise | Owner Files | Automated Checks |",
        "|---|---|---|---|---|",
    ]
    for cap in spec.get("capabilities", []):
        cid = cap["id"]
        area = cap["area"]
        promise = cap["user_promise"].replace("|", "\\|")
        owners = ", ".join(f"`{p}`" for p in cap.get("owner_files", [])[:4])
        if len(cap.get("owner_files", [])) > 4:
            owners += f" (+{len(cap['owner_files']) - 4})"
        checks = ", ".join(
            f"`{c['target']}` ({c['mode']})" for c in cap.get("checks", [])
        )
        lines.append(f"| `{cid}` | {area} | {promise} | {owners} | {checks} |")
    lines.append("")
    lines.append("## Machine-Readable Requirements Summary")
    lines.append("")
    for cap in spec.get("capabilities", []):
        lines.append(f"### `{cap['id']}` ({cap['area']})")
        lines.append(f"- **Promise:** {cap['user_promise']}")
        req = cap.get("requirements") or {}
        if req:
            lines.append(f"- **Requirements:** `{json.dumps(req, sort_keys=True)}`")
        lines.append("- **Owner files:** " + ", ".join(f"`{p}`" for p in cap.get("owner_files", [])))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def check_owner_files(spec: dict[str, Any]) -> tuple[bool, str]:
    missing: list[str] = []
    total = 0
    for cap in spec.get("capabilities", []):
        for rel in cap.get("owner_files", []):
            total += 1
            if not (SRC_ROOT / rel).exists():
                missing.append(f"{cap['id']}:{rel}")
    if missing:
        return False, f"Missing {len(missing)} owner files: {', '.join(missing[:8])}"
    return True, f"{total}/{total} owner files verified on disk"


def check_docs_drift(spec: dict[str, Any]) -> tuple[bool, str]:
    expected = render_capabilities_md(spec).replace("\r\n", "\n")
    if not DOCS_OUT.exists():
        return False, f"{DOCS_OUT.relative_to(SRC_ROOT)} missing (run --generate-docs)"
    actual = DOCS_OUT.read_text(encoding="utf-8").replace("\r\n", "\n")
    if actual != expected:
        return False, "docs/CAPABILITIES.md drifted from docs/facts/capabilities.json (run --generate-docs)"
    return True, "docs/CAPABILITIES.md matches capabilities.json byte-for-byte"


def check_claude_trailers() -> tuple[bool, str]:
    p = subprocess.run(
        ["git", "-C", str(SRC_ROOT), "log", "-n", "15", "--format=%h %B"],
        capture_output=True, text=True, errors="replace", check=False,
    )
    if p.returncode != 0:
        return False, f"git log failed: {p.stderr.strip()}"
    if re.search(r"Co-Authored-By:\s*Claude", p.stdout, re.IGNORECASE):
        return False, "Forbidden Co-Authored-By: Claude trailer found in recent commits!"
    return True, "0 Claude trailers in last 15 commits"


def check_dl_api_hygiene() -> tuple[bool, str]:
    """Postmortem-to-Gate Ratchet (SER7 Linux BUILD_SHARED_LIBS + GGML_BACKEND_DL catch):
    1. Every public C declaration in custom ggml/src/ggml-{exl3,ftq,backend-moe-cache}.h MUST carry GGML_API.
    2. Custom tests (test-exl3, test-ftq, test-df11) MUST NOT call static ggml_backend_{vk,cpu}_* init/setter APIs directly.
    """
    issues: list[str] = []
    headers = [
        "ggml/src/ggml-exl3.h",
        "ggml/src/ggml-ftq.h",
        "ggml/src/ggml-backend-moe-cache.h",
    ]
    decl_rx = re.compile(r"^\s*(?:const\s+)?(?:bool|void|float|double|int|size_t|uint\d+_t|int\d+_t|struct\s+\w+\s*\*?|ggml_\w+)\s*\*?\s+(ggml_\w+)\s*\(")
    for rel in headers:
        p = SRC_ROOT / rel
        if not p.exists():
            issues.append(f"missing {rel}")
            continue
        for lineno, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith(("//", "/*", "*", "#", "static ", "typedef ", "GGML_API ")):
                continue
            m = decl_rx.match(s)
            if m:
                issues.append(f"{rel}:{lineno} missing GGML_API on {m.group(1)}")

    dl_tests = [
        "tests/test-exl3.cpp",
        "tests/test-ftq.cpp",
        "tests/test-df11.cpp",
    ]
    bad_call_rx = re.compile(r"\b(ggml_backend_vk_init|ggml_backend_cpu_init|ggml_backend_cpu_set_n_threads)\s*\(")
    for rel in dl_tests:
        p = SRC_ROOT / rel
        if not p.exists():
            continue
        for lineno, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if raw.lstrip().startswith("//"):
                continue
            m = bad_call_rx.search(raw)
            if m:
                issues.append(f"{rel}:{lineno} direct static backend call {m.group(1)}() breaks GGML_BACKEND_DL=ON")

    if issues:
        return False, "; ".join(issues[:6])
    return True, f"3 headers GGML_API-clean + {len(dl_tests)} custom tests DL-clean"


def check_tidy_hygiene() -> tuple[bool, str]:
    """StashMail-aligned tidy-check: block stray .bak/.orig/.tmp/.log/.swp junk inside source/."""
    p = subprocess.run(
        ["git", "-C", str(SRC_ROOT), "status", "--porcelain", "-uall"],
        capture_output=True, text=True, errors="replace", check=False,
    )
    if p.returncode != 0:
        return False, f"git status failed: {p.stderr.strip()}"
    bad_exts = (".bak", ".orig", ".tmp", ".log", ".swp", ".rej")
    junk = []
    for ln in p.stdout.splitlines():
        if not ln.startswith("?? "):
            continue
        rel = ln[3:].strip().strip('"')
        low = rel.lower()
        if low.endswith(bad_exts) or "/__pycache__/" in low or low.startswith("__pycache__/"):
            junk.append(rel)
    if junk:
        return False, f"Stray junk files in source/: {', '.join(junk[:6])}"
    return True, "0 stray .bak/.orig/.tmp/.log/__pycache__ files in source/"


def check_strings_hygiene() -> tuple[bool, str]:
    """StashMail-aligned strings-check: ensure prod site JSON leaks zero -dev tags or local user paths."""
    prod_json = PARENT_ROOT / "docs" / "llamacpp-benchmarks.json"
    if not prod_json.exists():
        return True, "standalone repo (no prod JSON)"
    txt = prod_json.read_text(encoding="utf-8", errors="replace")
    forbidden = [
        (r"C:\\\\?Users\\\\?", "local Windows user path"),
        (r"C:/Users/", "local Windows user path"),
        (r"/home/ahmed/", "local SER7 home path"),
        (r"127\.0\.0\.1:\d+", "loopback URL"),
    ]
    hits = []
    for pat, lbl in forbidden:
        if re.search(pat, txt, re.IGNORECASE):
            hits.append(lbl)
    if hits:
        return False, f"Prod JSON leak detected ({', '.join(hits)}) in {prod_json.name}"
    return True, f"{prod_json.name} clean (0 local-path/loopback leaks)"


def build_runtime_env(bin_dir: pathlib.Path | None) -> dict[str, str]:
    """Return a clean subprocess env (no leaked tuning vars) with the build's compiler runtime DLL dir first on PATH."""
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("GGML_ARIFI", "ARIFI_", "GGML_VK_", "LLAMA_"))
    }
    if os.name == "nt" and bin_dir is not None:
        prepend: list[str] = [str(bin_dir)]
        for cache_cand in (bin_dir.parent / "CMakeCache.txt", bin_dir.parent.parent / "CMakeCache.txt"):
            if not cache_cand.exists():
                continue
            try:
                for line in cache_cand.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("CMAKE_CXX_COMPILER:") and "=" in line:
                        cxx_dir = pathlib.Path(line.split("=", 1)[1].strip()).parent
                        if cxx_dir.is_dir() and str(cxx_dir) not in prepend:
                            prepend.append(str(cxx_dir))
                        break
            except OSError:
                pass
            break
        path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
        cur_path = env.get(path_key, "")
        env[path_key] = os.pathsep.join(prepend + ([cur_path] if cur_path else []))
    return env


def check_python_lint_and_tools(
    full: bool,
    bin_dir: pathlib.Path | None = None,
    runtime_env: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """StashMail/X1 audit gate: strict ruff --no-cache, gitleaks, hooksPath/tokensave health, binary --version timeout smoke, plus tool_versions_audit on --full."""
    notes: list[str] = []
    ruff_exe = shutil.which("ruff")
    if ruff_exe:
        targets = [str(SRC_ROOT / "tools" / "ship_gate.py")]
        for rel in (
            "scripts/truth_brief.py",
            "scripts/tool_versions_audit.py",
            "scripts/make_slim_trunk.py",
            "scripts/arifi_bench.py",
            "scripts/perf_canary.py",
            "docs/catalog/site_data_validator.py",
        ):
            p = PARENT_ROOT / rel
            if p.exists():
                targets.append(str(p))
        p = subprocess.run(
            [ruff_exe, "check", "--no-cache", "--select", "E9,F,W,PLW1510,BLE001,FURB167", "--quiet"] + targets,
            capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=False,
        )
        if p.returncode != 0:
            return False, f"ruff lint errors: {(p.stdout + p.stderr).strip()[:280]}"
        notes.append(f"ruff({len(targets)} files) OK")
    gl_exe = shutil.which("gitleaks") or str(pathlib.Path.home() / "AppData/Local/Microsoft/WinGet/Links/gitleaks.exe")
    if pathlib.Path(gl_exe).exists():
        p = subprocess.run(
            [gl_exe, "git", "--log-opts=-n5", "--no-banner", "--redact", str(SRC_ROOT)],
            capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=False,
        )
        if p.returncode != 0:
            return False, f"gitleaks detected secret in last 5 commits: {(p.stdout + p.stderr).strip()[-240:]}"
        notes.append("gitleaks(-n5) OK")
    # StashMail Trap #6: guard core.hooksPath == .githooks and non-empty local tokensave graph DB.
    if (SRC_ROOT / ".githooks").is_dir():
        hp = subprocess.run(
            ["git", "-C", str(SRC_ROOT), "config", "--get", "core.hooksPath"],
            capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=10, check=False,
        ).stdout.strip()
        if hp != ".githooks":
            return False, f"git core.hooksPath={hp!r} != '.githooks' (run: git -C source config core.hooksPath .githooks)"
        notes.append("hooksPath OK")
    ts_dir = SRC_ROOT / ".tokensave"
    if ts_dir.is_dir():
        import sqlite3
        db_name = "tokensave.db"
        meta = ts_dir / "branch-meta.json"
        if meta.exists():
            try:
                db_name = json.loads(meta.read_text(encoding="utf-8")).get("db_file", db_name)
            except (OSError, ValueError):
                pass
        ts_db = ts_dir / db_name
        if not ts_db.exists():
            return False, f"tokensave DB missing: {ts_db}"
        try:
            con = sqlite3.connect(f"file:{ts_db}?mode=ro", uri=True)
            n_nodes = con.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            con.close()
        except sqlite3.Error as exc:
            return False, f"tokensave DB unreadable: {exc}"
        if n_nodes <= 0:
            return False, f"tokensave DB has 0 nodes ({ts_db}); run tokensave sync"
        notes.append(f"tokensave({n_nodes}) OK")
    # StashMail Trap #1: every built release CLI binary must exit cleanly within 5s (zero stdin hang / crash).
    if bin_dir is not None:
        ver_specs = [
            ("llama-server", "--version", {0}),
            ("llama-cli", "--version", {0}),
            ("llama-bench", "--version", {0}),
            ("llama-perplexity", "--version", {0}),
            ("llama-speculative", "--version", {0}),
            ("llama-quantize-exl3", "--help", {0}),
            ("llama-quantize", "--help", {0, 1}),
            ("llama-df11", "--help", {0, 1}),
        ]
        checked = 0
        for bn, flag, ok_rcs in ver_specs:
            exe = resolve_bin(bin_dir, bn)
            if not exe.exists():
                continue
            try:
                vp = subprocess.run(
                    [str(exe), flag],
                    env=runtime_env, capture_output=True, text=True, errors="replace",
                    stdin=subprocess.DEVNULL, timeout=5, check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"binary {flag} HANG (>5s): {exe.name}"
            if vp.returncode not in ok_rcs or not (vp.stdout + vp.stderr).strip():
                return False, f"binary {flag} rc={vp.returncode}: {exe.name}"
            checked += 1
        if checked == 0:
            return False, f"no release CLI binaries found in {bin_dir}"
        notes.append(f"ver-smoke({checked}) OK")
    if full:
        audit = PARENT_ROOT / "scripts" / "tool_versions_audit.py"
        if audit.exists():
            p = subprocess.run(
                [sys.executable, str(audit), "--strict"],
                capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=False,
            )
            if p.returncode != 0:
                return False, f"tool_versions_audit failed: {(p.stdout + p.stderr).strip()[-240:]}"
            notes.append("tool-audit OK")
    return True, ", ".join(notes) if notes else "ruff not installed"


def check_parent_ledger_and_site(full: bool) -> tuple[bool, str]:
    rq_path = PARENT_ROOT / "bench-ledger" / "catalog" / "rd-queue.json"
    notes: list[str] = []
    if rq_path.exists():
        rq_raw = rq_path.read_text(encoding="utf-8")
        rq = json.loads(rq_raw)
        items = rq.get("items", [])
        valid_st = {"ACTIVE", "QUEUED", "SHIPPED", "WATCHLIST", "DEFERRED", "REJECTED"}
        bad = [i.get("id", "?") for i in items if i.get("status") not in valid_st or not i.get("title")]
        if bad or len(items) < 10:
            return False, f"rd-queue.json invalid (items={len(items)}, bad={bad})"
        n_open = sum(1 for i in items if i.get("status") in ("ACTIVE", "QUEUED"))
        # Zero-miss backlog/drop ratchet: every arXiv ID in RD-BACKLOG + x-drops MUST have a disposition in rd-queue.json,
        # and zero X drops in x-drops-read-later.md may remain unreviewed "(queued by President...".
        rd_md = PARENT_ROOT / "docs" / "RD-BACKLOG-AND-DROPS.md"
        xd_md = PARENT_ROOT / "docs" / "research" / "x-drops-read-later.md"
        if rd_md.exists():
            arx_re = re.compile(r"arXiv[:\s/]+(\d{4}\.\d{4,5})", re.IGNORECASE)
            rq_arx = set(arx_re.findall(rq_raw))
            src_txt = rd_md.read_text(encoding="utf-8", errors="replace")
            if xd_md.exists():
                xd_txt = xd_md.read_text(encoding="utf-8", errors="replace")
                src_txt += "\n" + xd_txt
                untouched = [ln.strip() for ln in xd_txt.splitlines() if "(queued by President" in ln and "REVIEWED" not in ln]
                if untouched:
                    return False, f"x-drops-read-later.md has {len(untouched)} unreviewed X drop(s): {untouched[0][:90]}"
            missing_arx = sorted(set(arx_re.findall(src_txt)) - rq_arx)
            if missing_arx:
                return False, f"{len(missing_arx)} arXiv ID(s) in RD-BACKLOG/x-drops missing from rd-queue.json: {', '.join(missing_arx[:8])}"
            notes.append(f"rd-queue({len(items)} total, {n_open} open, 0 missed arXiv/X-drops)")
        else:
            notes.append(f"rd-queue({len(items)} total, {n_open} open)")
        ckpt_script = PARENT_ROOT / "scripts" / "kv_checkpoint_bench.py"
        if not ckpt_script.exists():
            return False, "scripts/kv_checkpoint_bench.py missing (NVMe KV+RS checkpoint runner)"
        notes.append("kv-ckpt OK")

    db_script = PARENT_ROOT / "scripts" / "arifi_bench_db.py"
    if (PARENT_ROOT / "bench-ledger").exists():
        if not db_script.exists():
            return False, f"missing {db_script} (refusing silent skip)"
        p = subprocess.run([sys.executable, str(db_script), "validate"], capture_output=True, text=True, errors="replace", check=False)
        if p.returncode != 0:
            return False, f"arifi_bench_db validate failed: {(p.stdout + p.stderr).strip()[-300:]}"
        notes.append("bench-db+EQP OK")

    bench_cli = PARENT_ROOT / "scripts" / "arifi_bench.py"
    if bench_cli.exists():
        p = subprocess.run([sys.executable, str(bench_cli), "--selftest"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=False)
        if p.returncode != 0:
            return False, f"arifi_bench selftest failed: {(p.stdout + p.stderr).strip()[-240:]}"
        notes.append("arifi-bench OK")

    canary_cli = PARENT_ROOT / "scripts" / "perf_canary.py"
    if canary_cli.exists():
        p = subprocess.run([sys.executable, str(canary_cli), "--selftest"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=False)
        if p.returncode != 0:
            return False, f"perf_canary selftest failed: {(p.stdout + p.stderr).strip()[-240:]}"
        notes.append("perf-canary OK")

    val_script = PARENT_ROOT / "docs" / "catalog" / "site_data_validator.py"
    prod_json = PARENT_ROOT / "docs" / "llamacpp-benchmarks.json"
    dev_json = PARENT_ROOT / "bench-ledger" / "local" / "hq-live-benchmarks.json"
    if val_script.exists() and prod_json.exists():
        p = subprocess.run(
            [sys.executable, str(val_script), "--channel", "prod", str(prod_json)],
            capture_output=True, text=True, errors="replace", check=False,
        )
        if p.returncode != 0:
            return False, f"site_data_validator prod failed: {(p.stdout + p.stderr).strip()[-300:]}"
        notes.append("site-prod OK")
    if full and val_script.exists() and dev_json.exists():
        p = subprocess.run(
            [sys.executable, str(val_script), "--channel", "dev", str(dev_json)],
            capture_output=True, text=True, errors="replace", check=False,
        )
        if p.returncode != 0:
            return False, f"site_data_validator dev failed: {(p.stdout + p.stderr).strip()[-300:]}"
        notes.append("site-dev OK")

    return True, ", ".join(notes) if notes else "standalone repo (no parent ledger)"


def main() -> int:
    ap = argparse.ArgumentParser(description="ArifiLabs llama.cpp Spec-as-Code Ship Gate")
    ap.add_argument("--generate-docs", action="store_true", help="Regenerate docs/CAPABILITIES.md from capabilities.json")
    ap.add_argument("--quick", action="store_true", help="Run quick checks (default)")
    ap.add_argument("--full", action="store_true", help="Run full checks (quick + full)")
    args = ap.parse_args()

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    if args.generate_docs:
        DOCS_OUT.write_text(render_capabilities_md(spec), encoding="utf-8", newline="\n")
        print(f"WROTE {DOCS_OUT} ({len(spec.get('capabilities', []))} capabilities)")
        if not args.quick and not args.full:
            return 0

    full = bool(args.full)
    mode_lbl = "full" if full else "quick"
    bin_dir = find_build_bin()
    clean_env = build_runtime_env(bin_dir)

    t0 = time.time()
    results: list[tuple[str, bool, float, str]] = []
    print(f"=== ARIFILABS LLAMA.CPP SHIP GATE ({mode_lbl}) | bin={bin_dir} ===", flush=True)

    # Collect checks, partitioning GPU/heavy bin checks (serial for GPU isolation) from fast builtins (parallel).
    tasks: list[tuple[str, dict[str, Any]]] = []
    for cap in spec.get("capabilities", []):
        for chk in cap.get("checks", []):
            cmode = chk.get("mode", "quick")
            if not full and cmode != "quick":
                continue
            tasks.append((f"{cap['id']}:{chk['target']}", chk))

    def run_one(cname: str, chk: dict[str, Any]) -> tuple[str, bool, float, str]:
        ts = time.time()
        kind = chk.get("kind", "bin")
        timeout_s = int(chk.get("timeout_s", 300 if full else 120))
        if kind == "builtin":
            tgt = chk["target"]
            if tgt == "owner_files":
                ok, msg = check_owner_files(spec)
            elif tgt == "docs_drift":
                ok, msg = check_docs_drift(spec)
            elif tgt == "claude_trailers":
                ok, msg = check_claude_trailers()
            elif tgt == "dl_api_hygiene":
                ok, msg = check_dl_api_hygiene()
            elif tgt == "tidy_hygiene":
                ok, msg = check_tidy_hygiene()
            elif tgt == "strings_hygiene":
                ok, msg = check_strings_hygiene()
            elif tgt == "python_lint_and_tools":
                ok, msg = check_python_lint_and_tools(full, bin_dir, clean_env)
            elif tgt == "parent_ledger_and_site":
                ok, msg = check_parent_ledger_and_site(full)
            else:
                ok, msg = False, f"unknown builtin {tgt}"
        elif kind == "bin":
            if bin_dir is None:
                ok, msg = False, "build bin dir not found (set ARIFI_BUILD_BIN)"
            else:
                exe = resolve_bin(bin_dir, chk["target"])
                if not exe.exists():
                    ok, msg = False, f"binary missing: {exe}"
                else:
                    try:
                        p = subprocess.run(
                            [str(exe)] + list(chk.get("args", [])),
                            env=clean_env, capture_output=True, text=True, errors="replace",
                            stdin=subprocess.DEVNULL, cwd=str(SRC_ROOT), timeout=timeout_s, check=False,
                        )
                        out = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", p.stdout + "\n" + p.stderr)
                        rx = chk.get("expect_regex") or ""
                        rx_ok = True if not rx else bool(re.search(rx, out, re.IGNORECASE))
                        ok = (p.returncode == 0) and rx_ok
                        msg = "PASS" if ok else f"rc={p.returncode} rx_ok={rx_ok} tail={out.strip()[-200:]}"
                    except subprocess.TimeoutExpired:
                        ok, msg = False, f"TIMEOUT after {timeout_s}s"
        else:
            ok, msg = False, f"unsupported check kind {kind}"
        return cname, ok, time.time() - ts, msg

    builtin_tasks = [t for t in tasks if t[1].get("kind", "bin") == "builtin"]
    bin_tasks = [t for t in tasks if t[1].get("kind", "bin") != "builtin"]

    # Run all fast builtin/static checks in parallel while GPU/binary tests run cleanly without contention.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, max(1, len(builtin_tasks)))) as pool:
        futs = [pool.submit(run_one, cn, ch) for cn, ch in builtin_tasks]
        for cn, ch in bin_tasks:
            res = run_one(cn, ch)
            results.append(res)
            tag = "PASS" if res[1] else "FAIL"
            print(f"  [{tag}] {res[0]:46s} ({res[2]:5.2f}s) :: {res[3]}", flush=True)
        for f in futs:
            res = f.result()
            results.append(res)
            tag = "PASS" if res[1] else "FAIL"
            print(f"  [{tag}] {res[0]:46s} ({res[2]:5.2f}s) :: {res[3]}", flush=True)

    passed = sum(1 for r in results if r[1])
    total = len(results)
    wall = time.time() - t0
    # Append trend telemetry (StashMail ship-trends.jsonl pattern) when parent bench-ledger/local exists
    trends_path = PARENT_ROOT / "bench-ledger" / "local" / "ship-trends.jsonl"
    if trends_path.parent.exists():
        try:
            head_sha = subprocess.check_output(
                ["git", "-C", str(SRC_ROOT), "rev-parse", "--short=10", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
            bin_kb: dict[str, int] = {}
            if bin_dir is not None:
                for bn in ("llama-server", "llama-cli", "llama-quantize-exl3"):
                    bp = resolve_bin(bin_dir, bn)
                    if bp.exists():
                        bin_kb[bn] = int(bp.stat().st_size // 1024)
            rec = {
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "head": head_sha,
                "mode": mode_lbl,
                "passed": passed,
                "total": total,
                "wall_s": round(wall, 2),
                "bin_kb": bin_kb,
            }
            with trends_path.open("a", encoding="utf-8", newline="\n") as tf:
                tf.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except (subprocess.SubprocessError, OSError):
            print("  [WARN] failed to append ship-trends.jsonl", flush=True)
    print(f"=== SHIP GATE ({mode_lbl}): {passed}/{total} PASS in {wall:.2f}s ===", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
