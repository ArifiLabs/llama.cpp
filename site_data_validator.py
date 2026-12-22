#!/usr/bin/env python3
"""
Arifi Labs Shared Site-Data Validator (Single Source of Validation Law)
=======================================================================
Zero external dependencies (Python 3.10+ stdlib only).

Shipped verbatim inside `origin/site-data/<release>` alongside
`llamacpp-benchmarks.json` and `model-lab-ui-contract.json` so BOTH:
  - X1 pre-push (`export_site_benchmarks.py` & `arifi_publish_pipeline.py`)
  - SER7 pre-deploy (`deploy_arifilabs.py`)
execute the EXACT SAME validation bytes -> zero two-rig gate drift forever.

Usage:
  python site_data_validator.py <path/to/llamacpp-benchmarks.json> [--channel prod|dev|preview] [--json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any

VALIDATOR_VERSION = "2.1.0"

CANONICAL_CTX_BUCKETS = {
    "2K",
    "32K",
    "64K",
    "128K",
    "221K",
    "234K",
    "246K",
    "256K",
    "472K",
    "512K",
    "944K",
}

PUBLIC_JARGON_RE = re.compile(
    r"(curvek|t1-\d+|ser7recipe|\bnp2\b|-np\s*2|\braha\b|q8_0-ple|iq3_xxs-ple|live-np2|coexec|dmtp_conf_probe|\bdebug\b|\bprobe\b)",
    re.I,
)

FORBIDDEN_PUBLIC_PATTERNS: list[tuple[str, str]] = [
    (r"\bGGML_ARIFI_[A-Z0-9_]+", "raw GGML_ARIFI_ env var"),
    (r"\bARIFI_[A-Z0-9_]+", "raw ARIFI_ env var"),
    (r"\bGGML_VK_[A-Z0-9_]+", "raw GGML_VK_ env var"),
    (r"\u2014", "em dash"),
    (r"\u2013", "en dash"),
    (r"\bMandate\b", "internal Mandate note"),
    (r"\bPresident\b", "internal President reference"),
    (r"\bHQ\d{2,3}\b", "internal HQ seat ID"),
    (r"\blane-\d+\b", "internal lane ID"),
    (r"\bcache/[a-z0-9_.*-]+", "internal cache/ path"),
    (r"\bboard/[a-z0-9_.*-]+", "internal board/ path"),
    (r"\bOWED:", "internal OWED placeholder"),
    (r"64GB LPDDR5X", "wrong RAM spec 64GB LPDDR5X"),
    (r"\bv\d+\.\d+\.\d+-rc\d+\b", "internal RC version tag"),
    (r"\boffmprobe-", "internal probe ID"),
    (r"\brace-client-", "internal client ID"),
    (r"\bre-race owed\b", "internal re-race note"),
    (r"C:\\ArifiLabs", "local Windows path"),
    (r",\s*D:\)", "local drive letter D:"),
    (r"\bpubgate\b", "internal pubgate note"),
    (r"\btruth cell\b", "internal truth cell note"),
    (r"\bRELEASE-ROWS\b", "internal RELEASE-ROWS note"),
    (r"\bnever mix files\b", "internal file warning"),
    (r"\bsince\s*\)", "broken truncated since clause"),
    (r"\barifi_auto_moe_pool\b", "raw internal C symbol arifi_auto_moe_pool"),
]

PROD_ONLY_FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"\bv\d+\.\d+\.\d+-dev\b", "unreleased -dev version tag in prod export"),
    (r'"status"\s*:\s*"dev"', "unreleased status=dev entry in prod export"),
    (r"\bv1\.4\.\d+", "unreleased v1.4.x tag in prod export"),
]


def check_semantic_truth(payload: dict[str, Any]) -> list[str]:
    """Hard semantic truth gate: refuse mislabeled drafters, hidden active flags, dropped suffixes, or stitched headlines."""
    errors: list[str] = []
    ml = payload.get("model_lab") or {}
    models = ml.get("models") or []
    for m in models:
        mid = str(m.get("id") or "")
        bk = str(m.get("bench_key") or "")
        mname = str(m.get("name") or "")
        if bk == "dsv41" and ("-1017" not in mname and "-1214" not in mname):
            errors.append(f"[{mid}] Missing checkpoint version suffix (-1017 / -1214) in display name: {mname!r}")
        if bk == "qwen4" and "35B" not in mname:
            errors.append(f"[{mid}] Missing size suffix (35B) in display name: {mname!r}")
        if bk == "q27" and "27B" not in mname:
            errors.append(f"[{mid}] Missing size suffix (27B) in display name: {mname!r}")
        if bk == "fn" and ("Flash-Next" not in mname and "125B" not in mname):
            errors.append(f"[{mid}] Missing variant suffix (Flash-Next / 125B) in display name: {mname!r}")
        series = m.get("series") or []
        sp = m.get("star_pick") or {}
        sp_id = str(sp.get("series_id") or "")
        star_s = next((s for s in series if s.get("id") == sp_id), None)
        if series and not star_s:
            errors.append(f"[{mid}] star_pick.series_id={sp_id!r} not found in series[]!")
        if star_s:
            hw = str(m.get("headline_win") or "")
            if "Pending" not in hw:
                sp_pts = star_s.get("points") or {}
                sp_high = [
                    p
                    for p in sp_pts.values()
                    if p.get("ctx_k", 0) >= 32
                    and p.get("quality") != "boundary"
                    and (p.get("code") or p.get("long"))
                ]
                if sp_high:
                    sp_top = max(sp_high, key=lambda p: p.get("ctx_k", 0))
                    sp_lbl = sp_top.get("ctx")
                    if sp_lbl and f"@ {sp_lbl}" not in hw and f"{sp_lbl}" not in hw:
                        errors.append(f"[{mid}] headline_win {hw!r} does not reference star_pick max verified ctx {sp_lbl!r}")
        for s in series:
            sid = str(s.get("id") or "")
            fl = str(s.get("flags") or "").lower()
            dr = str(s.get("drafter_clean") or "")
            ot = str(s.get("option_tag") or "")
            if "--spec-type draft-" in fl and dr == "Plain":
                errors.append(f"[{mid}/{sid}] flags specify --spec-type draft-* but drafter_clean='Plain'! flags={fl[:100]!r}")
            if (
                any(flag in fl for flag in ("--photon-open", "--qsa-photon-topk", "--ple-df11", "--kv-tail", "--spec-prompt-copy"))
                and ot == "Standard"
            ):
                errors.append(f"[{mid}/{sid}] flags enable active optimizer(s) but option_tag='Standard'! flags={fl[:120]!r}")
            if bk in ("dsv41", "glm", "hy4", "hydra1") and ot == "Standard":
                errors.append(f"[{mid}/{sid}] Giant MoE missing 'Auto NVMe' in option_tag={ot!r}")
            for c_lbl, pt in (s.get("points") or {}).items():
                pfl = str(pt.get("flags") or "").lower()
                if "--qsa-photon-topk 512" in pfl and "PHOTON-512" not in ot:
                    errors.append(f"[{mid}/{sid}@{c_lbl}] Point runs PHOTON-512 but series option_tag={ot!r}")
                if "--photon-open" in pfl and "PHOTON" not in ot:
                    errors.append(f"[{mid}/{sid}@{c_lbl}] Point runs --photon-open but series option_tag={ot!r}!")
                if "--spec-type draft-" in pfl and dr == "Plain":
                    errors.append(f"[{mid}/{sid}@{c_lbl}] Point runs --spec-type draft-* but series drafter={dr!r}!")
    return errors


def check_public_leaks(payload_json: str, channel: str = "prod") -> list[str]:
    """Scan serialized JSON for internal studio markers, env vars, em/en dashes, and unreleased dev tags."""
    patterns = list(FORBIDDEN_PUBLIC_PATTERNS)
    if channel == "prod":
        patterns.extend(PROD_ONLY_FORBIDDEN_PATTERNS)
    leaks: list[str] = []
    for pat, desc in patterns:
        m = re.search(pat, payload_json)
        if m:
            leaks.append(f"{desc}: {m.group(0)!r}")
    return leaks


def _num_close(a: Any, b: Any, tol: float = 0.06) -> bool:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return abs(float(a) - float(b)) <= tol


def check_data_integrity(payload: dict[str, Any]) -> list[tuple[Any, ...]]:
    """
    Unified hard-blocking benchmark, schema, per-rig Star Pick, Hero-vs-ModelLab,
    and UI-contract integrity check shared identically by X1 and SER7.
    """
    violations: list[tuple[Any, ...]] = []
    for cfg in payload.get("configs") or []:
        for fld in ("id", "mode_label", "quant", "model", "method"):
            val = str(cfg.get(fld) or "")
            if PUBLIC_JARGON_RE.search(val):
                violations.append(("CONFIG_JARGON", cfg.get("id"), fld, val[:80]))

    ml = payload.get("model_lab") or {}
    models = ml.get("models") or []

    # 1. Required UI contract & schema surfaces
    for req_k in ("models", "features", "releases", "metric_meta", "ui_defaults", "hero_facts", "ram_tier_picks", "verification"):
        if not ml.get(req_k):
            violations.append(("MISSING_MODEL_LAB_FIELD", req_k))
    verif = ml.get("verification") or {}
    for vk in ("latest_x1", "latest_ser7"):
        if not isinstance(verif.get(vk), dict) or not verif[vk].get("release"):
            violations.append(("MISSING_VERIFICATION_POINTER", vk))

    models_by_id: dict[str, dict[str, Any]] = {}
    models_by_bk: dict[str, dict[str, Any]] = {}
    actual_active_series = 0
    actual_total_series = 0
    actual_ser7_active = 0

    for m in models:
        mid = str(m.get("id") or "")
        bk = str(m.get("bench_key") or "")
        models_by_id[mid] = m
        models_by_bk[bk] = m
        series_list = m.get("series") or []
        actual_total_series += len(series_list)
        seen_active: set[tuple[Any, ...]] = set()
        rigs_active: set[str] = set()
        sp_by_rig = m.get("star_picks_by_rig") or {}
        hl_by_rig = m.get("headline_win_by_rig") or {}
        tt_by_rig = m.get("tab_takeaways_by_rig") or {}
        expected_star_ids = {str(v.get("series_id")) for v in sp_by_rig.values() if isinstance(v, dict) and v.get("series_id")}

        for s in series_list:
            sid = str(s.get("id") or "")
            rig = str(s.get("rig") or "")
            opt = str(s.get("option_tag") or "")
            is_act = s.get("status", "active") == "active"
            if is_act:
                actual_active_series += 1
                if rig:
                    rigs_active.add(rig)
                if rig == "linux_780m":
                    actual_ser7_active += 1
                # Active non-modifier series MUST have complete WikiText-2 quality metrics (PPL, KLD, Top-1%)
                if not s.get("has_modifier"):
                    for qf in ("ppl", "kld", "top1_pct"):
                        if not isinstance(s.get(qf), (int, float)):
                            violations.append(("MISSING_QUALITY_METRIC", mid, sid, s.get("quant_short"), qf))
            if PUBLIC_JARGON_RE.search(opt):
                violations.append(("JARGON_OPT", mid, sid, opt))
            opt_norm = " + ".join(p.strip() for p in opt.split("+") if p.strip() not in ("", "kv-tail 256", "Native QSA"))
            key_a = (rig, s.get("quant_short"), s.get("quant_source"), s.get("drafter_clean"), opt_norm)
            if is_act:
                if key_a in seen_active:
                    violations.append(("DUPLICATE_SERIES", mid, sid, key_a))
                seen_active.add(key_a)
            if bool(s.get("is_best")) != (sid in expected_star_ids):
                violations.append(("STAR_IS_BEST_MISMATCH", mid, sid, bool(s.get("is_best")), sid in expected_star_ids))
            s_note = str(s.get("note") or "")
            if s.get("drafter_clean") == "Plain" and re.search(r"\b(dflash2?|d-mtp|dmtp|dfly2|dspark)\b", s_note, re.I):
                violations.append(("MIXED_DRAFTER_IN_PLAIN", mid, sid, "series_note", s_note[:80]))
            pts = s.get("points") or {}
            p2 = pts.get("2K") or {}
            ples: set[str] = set()
            for ctx, pt in pts.items():
                setup = str(pt.get("setup") or "")
                if PUBLIC_JARGON_RE.search(setup):
                    violations.append(("JARGON_SETUP", mid, sid, ctx, setup[:80]))
                if ctx not in CANONICAL_CTX_BUCKETS:
                    violations.append(("NON_CANON_CTX", mid, sid, ctx))
                if "df11" in setup.lower():
                    ples.add("df11")
                if "q8_0-ple" in setup.lower() or "iq4_nl" in setup.lower():
                    ples.add("non-df11")
                if s.get("drafter_clean") == "Plain" and any(k in setup.lower() for k in ("dflash", "d-mtp", "dmtp", "dfly2")):
                    violations.append(("MIXED_DRAFTER_IN_PLAIN", mid, sid, ctx, setup[:60]))
                if not any(isinstance(pt.get(k), (int, float)) for k in ("code", "edit", "chat", "long", "peak")):
                    violations.append(("EMPTY_DECODE_PT", mid, sid, ctx))
                if (
                    ctx != "2K"
                    and pt.get("code") is not None
                    and pt.get("long") is not None
                    and pt["code"] == pt["long"]
                    and str(pt.get("ver") or "").startswith(("v1.2.", "v1.1."))
                ):
                    violations.append(("CODE_LONG_BACKFILL", mid, sid, ctx, pt["code"], pt.get("ver")))
                is_canon_spec = bool(pt.get("canonical_verified")) and str(s.get("drafter_clean") or "") != "Plain"
                spike_lim = 1.70 if is_canon_spec else 1.35
                if pt.get("chat") and pt.get("code") and float(pt["chat"]) > float(pt["code"]) * spike_lim:
                    violations.append(("CHAT_GT_CODE", mid, sid, ctx, pt["chat"], pt["code"]))
                if ctx != "2K" and p2:
                    e2, ep = p2.get("edit"), pt.get("edit")
                    pk2, pkp = p2.get("peak"), pt.get("peak")
                    if e2 and ep and pk2 and pkp:
                        if float(ep) < float(e2) * 0.45 and float(pkp) > float(pk2) * 1.25:
                            violations.append(("EDIT_PEAK_INVERSION", mid, sid, ctx, f"edit {e2}->{ep} peak {pk2}->{pkp}"))
                    for mk in ("code", "chat", "peak"):
                        v2, vp = p2.get(mk), pt.get(mk)
                        if v2 and vp and float(vp) > float(v2) * spike_lim:
                            violations.append(("SPIKE_VS_2K", mid, sid, ctx, mk, v2, vp))
                co = pt.get("callout")
                if co is not None:
                    if not isinstance(co, dict) or not co.get("badge") or not co.get("short") or not co.get("detail"):
                        violations.append(("MALFORMED_CALLOUT", mid, sid, ctx))
            if len(ples) > 1:
                violations.append(("MIXED_PLE", mid, sid, sorted(ples)))

        # 2. Per-rig Star Pick, summary length, headline, and zero cross-rig contamination
        for rk_req in sorted(rigs_active):
            sp_r = sp_by_rig.get(rk_req)
            if not isinstance(sp_r, dict) or not sp_r.get("series_id"):
                violations.append(("MISSING_RIG_STAR_PICK", mid, rk_req))
                continue
            sshort = str(sp_r.get("summary_short") or "")
            if not sshort:
                violations.append(("EMPTY_STAR_SUMMARY_SHORT", mid, rk_req))
            elif len(sshort) > 160:
                violations.append(("STAR_SUMMARY_TOO_LONG", mid, rk_req, len(sshort)))
            if not hl_by_rig.get(rk_req):
                violations.append(("MISSING_RIG_HEADLINE", mid, rk_req))
            if rk_req == "linux_780m":
                # Linux 780M Star summary, headline & takeaways MUST NEVER mention 890M or Windows!
                if re.search(r"\b(890m|windows)\b", sshort, re.I):
                    violations.append(("CROSS_RIG_CONTAMINATION", mid, rk_req, "summary_short", sshort[:80]))
                if re.search(r"\b(890m|windows)\b", str(hl_by_rig.get(rk_req) or ""), re.I):
                    violations.append(("CROSS_RIG_CONTAMINATION", mid, rk_req, "headline_win", str(hl_by_rig.get(rk_req))[:80]))
                for tk_m, tk_txt in (tt_by_rig.get(rk_req) or {}).items():
                    if re.search(r"\b(890m|windows)\b", str(tk_txt or ""), re.I):
                        violations.append(("CROSS_RIG_CONTAMINATION", mid, rk_req, f"tab_takeaway:{tk_m}", str(tk_txt)[:80]))

    # 3. Hero facts & summary counts MUST match live models[] (zero Hero-vs-ModelLab drift!)
    hf = ml.get("hero_facts") or {}
    if hf:
        if hf.get("families_total") != len(models):
            violations.append(("HERO_FACT_MISMATCH", "families_total", hf.get("families_total"), len(models)))
        if hf.get("active_series") != actual_active_series:
            violations.append(("HERO_FACT_MISMATCH", "active_series", hf.get("active_series"), actual_active_series))
        if hf.get("total_series") != actual_total_series:
            violations.append(("HERO_FACT_MISMATCH", "total_series", hf.get("total_series"), actual_total_series))
        if hf.get("ser7_active_curves") != actual_ser7_active:
            violations.append(("HERO_FACT_MISMATCH", "ser7_active_curves", hf.get("ser7_active_curves"), actual_ser7_active))

        def _star_pt(bk_k: str, rig_k: str, ctx_k: str) -> dict[str, Any]:
            m_obj = models_by_bk.get(bk_k) or {}
            sid_k = ((m_obj.get("star_picks_by_rig") or {}).get(rig_k) or {}).get("series_id")
            s_obj = next((x for x in (m_obj.get("series") or []) if x.get("id") == sid_k), None)
            return ((s_obj or {}).get("points") or {}).get(ctx_k) or {}

        q4_944 = _star_pt("qwen4", "win_890m", "944K")
        q4_780_944 = _star_pt("qwen4", "linux_780m", "944K")
        hy4_944 = _star_pt("hy4", "win_890m", "944K")
        glm_944 = _star_pt("glm", "win_890m", "944K")
        hydra_128 = _star_pt("hydra1", "win_890m", "128K")
        hero_checks = [
            ("qwen4_944k_code_tps", q4_944.get("code")),
            ("qwen4_944k_edit_tps", q4_944.get("edit")),
            ("qwen4_944k_prefill_tps", q4_944.get("prefill")),
            ("qwen4_780m_944k_long_tps", q4_780_944.get("long")),
            ("qwen4_780m_944k_edit_tps", q4_780_944.get("edit")),
            ("hy4_944k_tps", hy4_944.get("code") or hy4_944.get("long")),
            ("glm_944k_tps", glm_944.get("code") or glm_944.get("long")),
            ("hydra_128k_code_tps", hydra_128.get("code")),
        ]
        for hk, live_v in hero_checks:
            if live_v is not None and not _num_close(hf.get(hk), live_v):
                violations.append(("HERO_FACT_MISMATCH", hk, hf.get(hk), live_v))

    # 4. RAM-tier picks MUST reference real models & rigs present in models[]
    for rp in ml.get("ram_tier_picks") or []:
        if not isinstance(rp, dict):
            violations.append(("RAM_TIER_PICK_INVALID", "non-dict"))
            continue
        rmid = str(rp.get("model_id") or "")
        rrig = str(rp.get("rig") or "")
        m_obj = models_by_id.get(rmid)
        if not m_obj:
            violations.append(("RAM_TIER_PICK_INVALID", rp.get("tier_id"), "unknown_model_id", rmid))
        elif rrig and rrig not in (m_obj.get("rigs_available") or []):
            violations.append(("RAM_TIER_PICK_INVALID", rp.get("tier_id"), "missing_rig", rmid, rrig))
        if not str(rp.get("headline") or "").strip():
            violations.append(("RAM_TIER_PICK_INVALID", rp.get("tier_id"), "empty_headline"))

    # 5. Summary counts consistency
    summ = payload.get("summary") or {}
    if summ:
        if summ.get("total_families") != len(models):
            violations.append(("SUMMARY_MISMATCH", "total_families", summ.get("total_families"), len(models)))
        if summ.get("total_series") != actual_total_series:
            violations.append(("SUMMARY_MISMATCH", "total_series", summ.get("total_series"), actual_total_series))

    return violations


def validate_all(
    payload: dict[str, Any],
    payload_json: str | None = None,
    channel: str | None = None,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Run all 3 hard walls (semantic truth, data+UI integrity, public leaks) and return a structured report."""
    ch = channel or str(payload.get("channel") or "prod")
    sem_errors = check_semantic_truth(payload)
    integrity_violations = check_data_integrity(payload)
    raw_text = payload_json if payload_json is not None else json.dumps(payload, indent=2, ensure_ascii=False)
    leaks = check_public_leaks(raw_text, channel=ch)

    ml = payload.get("model_lab") or {}
    models = ml.get("models") or []
    active_series = sum(1 for m in models for s in (m.get("series") or []) if s.get("status", "active") == "active")
    total_series = sum(len(m.get("series") or []) for m in models)
    h2h = payload.get("head_to_head") or []
    h2h_wins = sum(1 for h in h2h if (h.get("delta_pct") or 0) > 0)

    passed = (not sem_errors) and (not leaks) and (not integrity_violations or (allow_pending and ch != "prod"))
    return {
        "validator_version": VALIDATOR_VERSION,
        "channel": ch,
        "passed": passed,
        "semantic_errors": sem_errors,
        "integrity_violations": [list(v) for v in integrity_violations],
        "integrity_counts": dict(Counter(v[0] for v in integrity_violations)),
        "public_leaks": leaks,
        "stats": {
            "families": len(models),
            "active_series": active_series,
            "total_series": total_series,
            "h2h_wins": h2h_wins,
            "h2h_total": len(h2h),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"Arifi Labs Shared Site-Data Validator v{VALIDATOR_VERSION}")
    ap.add_argument("json_path", help="Path to llamacpp-benchmarks.json (or hq-live-benchmarks.json)")
    ap.add_argument("--channel", choices=["prod", "preview", "dev"], default=None, help="Override channel (defaults to payload.channel)")
    ap.add_argument("--allow-pending", action="store_true", help="Warn on integrity violations in dev/preview only (NEVER prod)")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report")
    args = ap.parse_args(argv)

    p = pathlib.Path(args.json_path)
    raw_text = p.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    report = validate_all(payload, payload_json=raw_text, channel=args.channel, allow_pending=args.allow_pending)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        st = report["stats"]
        tag = "PASS" if report["passed"] else "FAIL"
        print(
            f"[site_data_validator v{VALIDATOR_VERSION}] {tag} | {p.name} (channel={report['channel']}) | "
            f"{st['families']} families, {st['total_series']} series ({st['active_series']} active), "
            f"{st['h2h_wins']}/{st['h2h_total']} H2H | "
            f"semantic={len(report['semantic_errors'])}, integrity={len(report['integrity_violations'])}, leaks={len(report['public_leaks'])}"
        )
        for e in report["semantic_errors"][:25]:
            print(f"  [SEMANTIC ] {e}")
        for v in report["integrity_violations"][:25]:
            print(f"  [INTEGRITY] {v}")
        for l in report["public_leaks"][:25]:
            print(f"  [LEAK     ] {l}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
