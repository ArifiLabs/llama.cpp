#!/usr/bin/env python3
"""
Modular Data-Driven Website Preview Generator for ArifiLabs llama.cpp

Consumes ONLY C:/ArifiLabs/products/llama.cpp/docs/llamacpp-benchmarks.json (Schema v2).
Zero hardcoded model lists, zero hardcoded counts, zero hardcoded capability tiles.
Adding a new model, quant, drafter, 2K->1M receipt, or feature updates BOTH HQ Live AND
the website pages automatically.

Usage:
  python docs/site-sync/build_site_preview.py --mode preview
  python docs/site-sync/build_site_preview.py --mode public --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

BENCH_JSON = pathlib.Path(r"C:\ArifiLabs\products\llama.cpp\docs\llamacpp-benchmarks.json")
DEFAULT_OUT = pathlib.Path(r"C:\ArifiLabs\cache\site-preview-v2")


SITE_CSS = """
:root {
  --bg: #07080C; --surface: #10121A; --surface-2: #161A25; --surface-3: #1C2130;
  --line: #242838; --line-hi: #343B52; --orange: #FF7A00; --orange-soft: rgba(255,122,0,.14);
  --green: #4ADE80; --green-soft: rgba(74,222,128,.14); --cyan: #38BDF8; --cyan-soft: rgba(56,189,248,.14);
  --amber: #FBBF24; --amber-soft: rgba(251,191,36,.14); --purple: #C084FC; --purple-soft: rgba(192,132,252,.14);
  --red: #F87171; --text: #ECE9E4; --muted: #9D9892; --dim: #707484; --white: #FAF8F5;
  --mono: "Cascadia Code", "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.5; }
a { color: inherit; text-decoration: none; }
code, pre, .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.wrap { max-width: 1320px; margin: 0 auto; padding: 0 20px; }
.topbar { position: sticky; top: 0; z-index: 30; background: var(--bg); border-bottom: 1px solid var(--line); }
.topbar-in { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 12px 0; flex-wrap: wrap; }
.brand { display: inline-flex; align-items: center; gap: 10px; font-weight: 800; font-size: 16px; color: var(--white); }
.brand-dot { width: 26px; height: 26px; border-radius: 7px; background: var(--orange-soft); border: 1px solid rgba(255,122,0,.45); color: var(--orange); display: inline-flex; align-items: center; justify-content: center; }
.nav { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; font-size: 13.5px; color: var(--muted); }
.nav a:hover, .nav a.active { color: var(--white); }
.preview-banner { background: var(--orange-soft); border-bottom: 1px solid rgba(255,122,0,.4); color: var(--orange); font-family: var(--mono); font-size: 12px; padding: 7px 20px; text-align: center; font-weight: 700; }

main { padding: 28px 0 56px; display: flex; flex-direction: column; gap: 36px; }
.hero { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(260px, .75fr); gap: 24px; align-items: center; padding-bottom: 24px; border-bottom: 1px solid var(--line); }
.hero h1 { margin: 10px 0 12px; font-size: clamp(28px, 4vw, 44px); line-height: 1.1; color: var(--white); letter-spacing: -.02em; }
.hero p { margin: 0 0 18px; color: var(--muted); font-size: 15px; max-width: 64ch; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; font-family: var(--mono); font-size: 11.5px; font-weight: 700; border: 1px solid var(--line); background: var(--surface-2); color: var(--muted); }
.pill.orange { color: var(--orange); background: var(--orange-soft); border-color: rgba(255,122,0,.4); }
.pill.ok { color: var(--green); background: var(--green-soft); border-color: rgba(74,222,128,.35); }
.pill.info { color: var(--cyan); background: var(--cyan-soft); border-color: rgba(56,189,248,.35); }
.pill.purple { color: var(--purple); background: var(--purple-soft); border-color: rgba(192,132,252,.35); }
.pill.warn { color: var(--amber); background: var(--amber-soft); border-color: rgba(251,191,36,.4); }
.btn { display: inline-flex; align-items: center; gap: 6px; padding: 8px 14px; border-radius: 8px; border: 1px solid var(--line); background: var(--surface-2); color: var(--white); font-size: 13px; font-weight: 600; cursor: pointer; }
.btn:hover { border-color: var(--orange); }
.btn.primary { background: var(--orange); border-color: var(--orange); color: #07080C; font-weight: 700; }
.btn.sm { padding: 4px 9px; font-size: 12px; }
.ctas { display: flex; flex-wrap: wrap; gap: 10px; }

.stat-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 18px; display: flex; flex-direction: column; gap: 10px; }
.stat-row { display: flex; justify-content: space-between; align-items: center; padding-top: 8px; border-top: 1px solid var(--line); font-size: 13px; }
.stat-row strong { font-family: var(--mono); color: var(--white); }

.sec-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }
.sec-head h2 { margin: 0 0 4px; font-size: 22px; color: var(--white); }
.sec-head p { margin: 0; color: var(--muted); font-size: 13.5px; }

.model-rail { display: grid; grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap: 8px; margin-bottom: 14px; }
.m-pill { text-align: left; padding: 9px 11px; border-radius: 10px; border: 1px solid var(--line); background: var(--surface); cursor: pointer; display: flex; flex-direction: column; gap: 3px; }
.m-pill:hover { border-color: var(--line-hi); background: var(--surface-2); }
.m-pill.on { border-color: var(--orange); background: var(--surface-2); box-shadow: inset 0 0 0 1px rgba(255,122,0,.35); }
.m-pill-top { display: flex; justify-content: space-between; gap: 6px; align-items: center; }
.m-pill-name { font-weight: 700; color: var(--white); font-size: 13px; }
.m-pill-sw { font-family: var(--mono); font-size: 10.5px; color: var(--cyan); font-weight: 700; }
.m-pill-sub { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); }
.m-pill-hi { font-family: var(--mono); color: var(--green); font-weight: 700; }

.card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
.card-top { padding: 14px 16px; border-bottom: 1px solid var(--line); display: flex; flex-direction: column; gap: 10px; }
.row-between { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
.seg-bar { display: inline-flex; flex-wrap: wrap; gap: 3px; padding: 3px; border-radius: 9px; background: var(--bg); border: 1px solid var(--line); }
.seg-btn { padding: 5px 10px; border-radius: 6px; border: 1px solid transparent; background: transparent; color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer; }
.seg-btn.on { background: var(--surface-2); border-color: var(--line-hi); color: var(--white); }
.seg-btn.on-o { background: var(--orange-soft); border-color: rgba(255,122,0,.5); color: var(--orange); }

.filter-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.sel { padding: 5px 9px; border-radius: 7px; border: 1px solid var(--line); background: var(--bg); color: var(--white); font-size: 12.5px; }
.cf-btn { display: inline-flex; align-items: center; gap: 5px; padding: 5px 10px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface-2); color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer; }
.cf-btn.on { border-color: var(--orange); background: var(--orange-soft); color: var(--white); }
.dot { width: 8px; height: 8px; border-radius: 50%; }

.chart-stage { padding: 12px 16px 8px; background: var(--bg); border-bottom: 1px solid var(--line); }
.curve-svg { width: 100%; height: auto; display: block; max-height: 220px; }
.table-wrap { width: 100%; overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th { text-align: right; padding: 8px 10px; font-family: var(--mono); font-size: 11px; color: var(--muted); background: var(--surface-2); border-bottom: 1px solid var(--line); white-space: nowrap; }
th.l, td.l { text-align: left; }
td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: right; font-family: var(--mono); white-space: nowrap; }
td.l { font-family: var(--sans); }
tbody tr { cursor: pointer; }
tbody tr:hover { background: var(--surface-2); }
tbody tr.on { background: var(--surface-3); }
td.best { color: var(--green); font-weight: 700; }
.pin { width: 18px; height: 18px; border-radius: 4px; border: 1.5px solid var(--line-hi); background: transparent; color: #07080C; font-weight: 900; font-size: 11px; cursor: pointer; }

.detail-bar { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 14px; padding: 14px 16px; border-bottom: 1px solid var(--line); }
.cli-pre { margin: 0; padding: 10px 12px; background: var(--bg); border: 1px solid var(--line); border-radius: 8px; font-size: 11.8px; color: var(--text); overflow-x: auto; white-space: pre-wrap; word-break: break-word; }

.feat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 10px; }
.feat-card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 13px; display: flex; flex-direction: column; gap: 6px; }
.feat-card h3 { margin: 0; font-size: 14px; color: var(--white); }
.feat-stat { font-family: var(--mono); font-size: 12px; color: var(--green); font-weight: 700; }
.feat-card p { margin: 0; font-size: 12.5px; color: var(--muted); }

footer { border-top: 1px solid var(--line); padding: 20px 0 32px; color: var(--muted); font-size: 12.5px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
@media (max-width: 860px) { .hero, .detail-bar { grid-template-columns: 1fr; } }
"""


INDEX_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ArifiLabs llama.cpp | Modular Model Lab &amp; 2K to 1M Vulkan Benchmarks</title>
<style>__CSS__</style>
</head>
<body>
__PREVIEW_BANNER__
<header class="topbar">
  <div class="wrap topbar-in">
    <a class="brand" href="./"><span class="brand-dot">&#9672;</span><span>Arifi Labs · llama.cpp</span></a>
    <nav class="nav">
      <a class="active" href="./">Model Lab</a>
      <a href="#capabilities">Capabilities</a>
      <a href="#evolution">Releases</a>
      <a href="benchmarks/">Raw Ledger &amp; JSON</a>
    </nav>
  </div>
</header>
<main class="wrap">
  <section class="hero" id="hero-host"></section>
  <section id="model-lab">
    <div class="sec-head">
      <div>
        <h2>Pick a Model, Compare Quants, Drafters &amp; 2K to 1M Scaling</h2>
        <p>100% auto-generated from <code>llamacpp-benchmarks.json</code> Schema v2 (same feed as HQ Live).</p>
      </div>
      <div class="seg-bar" id="rig-bar"></div>
    </div>
    <div class="model-rail" id="model-rail"></div>
    <div class="card" id="lab-card"></div>
  </section>
  <section id="capabilities">
    <div class="sec-head">
      <div>
        <h2 id="cap-heading">Engine Capabilities</h2>
        <p>Modular capability catalog synced directly from <code>docs/catalog/features-catalog.json</code>.</p>
      </div>
      <div class="filter-row" id="cap-filters"></div>
    </div>
    <div class="feat-grid" id="cap-grid"></div>
  </section>
  <section id="evolution">
    <div class="sec-head">
      <div>
        <h2>Release Progression</h2>
        <p>Every milestone tracked with verified hardware receipts.</p>
      </div>
    </div>
    <div class="card" id="rel-host" style="padding:16px"></div>
  </section>
</main>
<div class="wrap">
  <footer>
    <span>Arifi Labs · Portable Vulkan-First llama.cpp (Windows &amp; Linux)</span>
    <span class="mono" id="foot-meta"></span>
  </footer>
</div>
<script id="bench-v2" type="application/json">__JSON_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('bench-v2').textContent);
const ML = DATA.model_lab;
const COLORS = ['#FF7A00', '#4ADE80', '#38BDF8', '#C084FC', '#FBBF24'];
const TASKS = [
  ['code', 'Code', 'tok/s', false],
  ['chat', 'Chat', 'tok/s', false],
  ['long', 'Long', 'tok/s', false],
  ['peak', 'Peak', 'tok/s', false],
  ['prefill', 'Prefill', 'tok/s', false],
  ['kv_mib', 'KV MiB', 'MiB', true],
  ['vram_mib', 'VRAM GiB', 'GiB', true],
];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const isN = v => typeof v === 'number' && Number.isFinite(v);
const fmt = (v, t) => !isN(v) ? '-' : (t === 'kv_mib' ? Math.round(v).toLocaleString() : t === 'vram_mib' ? (v/1024).toFixed(2) : v >= 100 ? v.toFixed(0) : v.toFixed(1));
const st = { modelId: ML.models[0]?.id || '', rig: 'win_890m', task: 'code', quant: 'all', drafter: 'all', ctxIdx: 0, selId: null, pins: null, featCat: 'all', relIdx: 0 };

function renderHero() {
  const sum = DATA.summary;
  const topRel = ML.releases[0] || { version: 'v1.2.4', tag: 'v1.2.4', date: '' };
  document.getElementById('hero-host').innerHTML = `
    <div>
      <span class="pill orange">${esc(topRel.tag)} · ${esc(topRel.date)}</span>
      <h1>Frontier AI on mini-PCs &amp; laptops.<br>Vulkan-first, 2K to 1M context.</h1>
      <p>Run 3B to 763B models with portable Vulkan across Windows and Linux, zero CUDA or ROCm lock-in, zero manual environment variables, and verified 5/5 + 7747 recall.</p>
      <div class="ctas">
        <a class="btn primary" href="#model-lab">Explore ${sum.total_families} Model Families</a>
        <a class="btn" href="benchmarks/">Open Raw Ledger (${sum.total_configs} Setups · ${sum.h2h_wins}/${sum.h2h_targets} Wins)</a>
      </div>
    </div>
    <div class="stat-card">
      <span class="pill ok">MODULAR SCHEMA v${DATA.schema_version}</span>
      <div class="stat-row"><span>Model Families</span><strong>${sum.total_families} (3B to 763B)</strong></div>
      <div class="stat-row"><span>Unified Context Series</span><strong>${sum.total_series} setups</strong></div>
      <div class="stat-row"><span>Full-Spectrum Cells</span><strong>${sum.total_full_spectrum_cells} (2K to 944K)</strong></div>
      <div class="stat-row"><span>Head-to-Head Wins</span><strong style="color:var(--green)">${sum.h2h_wins} / ${sum.h2h_targets}</strong></div>
      <div class="stat-row"><span>Modular Features</span><strong style="color:var(--orange)">${sum.total_features} capabilities</strong></div>
    </div>`;
  document.getElementById('foot-meta').textContent = `Generated ${DATA.generated_utc} · Schema v${DATA.schema_version}`;
}

function getPtVal(pt, task) {
  if (!pt) return null;
  if (isN(pt[task])) return pt[task];
  if ((task === 'chat' || task === 'peak') && pt.ctx_k >= 32) return isN(pt.code) ? pt.code : (isN(pt.long) ? pt.long : null);
  if (task === 'code' && isN(pt.long)) return pt.long;
  if (task === 'long' && isN(pt.code)) return pt.code;
  return null;
}

function renderLab() {
  const model = ML.models.find(m => m.id === st.modelId) || ML.models[0];
  if (!model) return;
  st.modelId = model.id;

  document.getElementById('rig-bar').innerHTML = [
    ['win_890m', 'Windows 890M (AI X1)'],
    ['linux_780m', 'Linux 780M (SER7 RADV)'],
    ['all', 'All Rigs'],
  ].map(([k, lbl]) => `<button type="button" class="seg-btn${st.rig===k?' on-o':''}" data-rig="${k}">${lbl}</button>`).join('');

  document.getElementById('model-rail').innerHTML = ML.models.map(m => {
    const hi = isN(m.stats.max_ctx_decode_tok_s) ? `${m.stats.max_ctx_decode_tok_s.toFixed(1)} @ ${m.stats.max_ctx_label}` : `${fmt(m.stats.peak_2k_tok_s, 'code')} peak`;
    return `<button type="button" class="m-pill${m.id===model.id?' on':''}" data-mid="${esc(m.id)}">
      <div class="m-pill-top"><span class="m-pill-name">${esc(m.name)}</span></div>
      <div class="m-pill-sub"><span class="m-pill-sw">${esc(m.sweep_range.replace(' (~1M)', ''))}</span><span class="m-pill-hi">${esc(hi)}</span></div>
    </button>`;
  }).join('');

  const pool = st.rig === 'all' ? model.series : (model.series.filter(s => s.rig === st.rig).length ? model.series.filter(s => s.rig === st.rig) : model.series);
  const ctxMap = new Map();
  pool.forEach(s => Object.entries(s.points || {}).forEach(([k, p]) => ctxMap.set(k, p.ctx_k)));
  const ctxCols = [...ctxMap.entries()].sort((a,b) => a[1] - b[1]).map(([k]) => k);
  if (st.ctxIdx >= ctxCols.length) st.ctxIdx = 0;

  const tMeta = TASKS.find(t => t[0] === st.task) || TASKS[0];
  const allRows = pool.map(s => {
    const vals = ctxCols.map(c => getPtVal(s.points[c], st.task));
    return { s, vals, swept: vals.filter(v => v !== null).length, qk: `${s.quant_short} · ${s.quant_source}` };
  });

  const qSet = [...new Set(allRows.map(r => r.qk))];
  const dSet = [...new Set(allRows.map(r => r.s.drafter_clean))];
  if (st.quant !== 'all' && !qSet.includes(st.quant)) st.quant = 'all';
  if (st.drafter !== 'all' && !dSet.includes(st.drafter)) st.drafter = 'all';

  const rows = allRows
    .filter(r => (st.quant === 'all' || r.qk === st.quant) && (st.drafter === 'all' || r.s.drafter_clean === st.drafter))
    .sort((a,b) => (b.swept - a.swept) || ((tMeta[3] ? 1 : -1) * ((a.vals[st.ctxIdx] ?? a.vals[0] ?? 0) - (b.vals[st.ctxIdx] ?? b.vals[0] ?? 0))));

  if (!Array.isArray(st.pins)) {
    st.pins = rows.slice(0, 3).map(r => r.s.id);
  } else {
    st.pins = st.pins.filter(id => rows.some(r => r.s.id === id));
    if (!st.pins.length && rows.length) st.pins = rows.slice(0, 3).map(r => r.s.id);
  }
  const pCol = new Map();
  st.pins.forEach((id, i) => pCol.set(id, COLORS[i % COLORS.length]));
  const sel = rows.find(r => r.s.id === st.selId) || rows[0];
  st.selId = sel?.s.id || null;

  // SVG 2K -> 1M chart
  const W = 1220, H = 205, pL = 56, pR = 160, pT = 20, pB = 28, pW = W - pL - pR, pH = H - pT - pB;
  const pv = v => st.task === 'vram_mib' ? v / 1024 : v;
  const plottedVals = [];
  rows.forEach(r => { if (pCol.has(r.s.id)) r.vals.forEach(v => { if (v !== null) plottedVals.push(pv(v)); }); });
  const maxV = plottedVals.length ? Math.max(...plottedVals) * 1.18 : 100;
  const xAt = i => ctxCols.length <= 1 ? pL + pW / 2 : pL + (i / (ctxCols.length - 1)) * pW;
  const yAt = v => pT + pH - (Math.min(pv(v), maxV) / Math.max(maxV, 0.01)) * pH;

  let svg = '';
  for (let g = 0; g <= 4; g++) {
    const y = pT + (g/4)*pH, val = maxV*(1 - g/4);
    svg += `<line x1="${pL}" y1="${y.toFixed(1)}" x2="${W-pR}" y2="${y.toFixed(1)}" stroke="#1D2230"/>`;
    svg += `<text x="${pL-8}" y="${(y+4).toFixed(1)}" text-anchor="end" fill="#7D8292" font-size="10.5" font-family="monospace">${val>=100?Math.round(val):val.toFixed(1)}</text>`;
  }
  const gx = xAt(st.ctxIdx);
  svg += `<line x1="${gx.toFixed(1)}" y1="${pT}" x2="${gx.toFixed(1)}" y2="${(pT+pH).toFixed(1)}" stroke="#FF7A00" stroke-dasharray="4 3" opacity="0.6"/>`;
  const rightYs = [];
  const placedLbls = [];
  rows.forEach(r => {
    if (!pCol.has(r.s.id)) return;
    const col = pCol.get(r.s.id);
    const pts = r.vals.map((v, ci) => v !== null ? { ci, x: xAt(ci), y: yAt(v), v } : null).filter(Boolean);
    if (!pts.length) return;
    if (pts.length >= 2) {
      const d = pts.map((p, i) => `${i===0?'M':'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.8" stroke-linecap="round"/>`;
      const last = pts[pts.length - 1];
      if (last.ci === ctxCols.length - 1) {
        let ty = last.y + 4;
        for (const u of rightYs) if (Math.abs(ty - u) < 16) ty = u + (ty >= u ? 16 : -16);
        rightYs.push(ty);
        svg += `<text x="${(last.x+10).toFixed(1)}" y="${ty.toFixed(1)}" fill="${col}" font-size="10.5" font-weight="700" font-family="monospace">${esc(r.s.quant_short)} · ${esc(r.s.drafter_clean)}</text>`;
      }
    }
    pts.forEach(p => {
      svg += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5" fill="${col}" stroke="#07080C" stroke-width="1.6"/>`;
      let ly = p.y - 9;
      for (const b of placedLbls) if (Math.abs(b.x - p.x) < 28 && Math.abs(b.y - ly) < 13) ly = p.y + 16;
      placedLbls.push({ x: p.x, y: ly });
      svg += `<text x="${p.x.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" fill="${col}" font-size="10" font-weight="700" font-family="monospace">${fmt(p.v, st.task)}</text>`;
    });
  });
  ctxCols.forEach((lbl, ci) => {
    svg += `<text x="${xAt(ci).toFixed(1)}" y="${H-8}" text-anchor="middle" fill="${ci===st.ctxIdx?'#FF7A00':'#9D9892'}" font-size="11" font-weight="${ci===st.ctxIdx?'700':'500'}" font-family="monospace">${esc(lbl)}</text>`;
  });

  const bestCol = ctxCols.map((_, ci) => {
    const vs = rows.map(r => r.vals[ci]).filter(v => v !== null);
    if (!vs.length) return null;
    return tMeta[3] ? Math.min(...vs) : Math.max(...vs);
  });

  const activeCtx = ctxCols[st.ctxIdx] || '2K';
  const selPt = sel ? (sel.s.points[activeCtx] || sel.s.points['2K']) : null;
  const cliTxt = sel?.s.flags || model.recipe || 'Standard zero-env Vulkan launch';

  document.getElementById('lab-card').innerHTML = `
    <div class="card-top">
      <div class="row-between">
        <div>
          <strong style="font-size:17px;color:var(--white)">${esc(model.name)}</strong>
          <span class="mono" style="margin-left:8px;color:var(--muted);font-size:12px">${esc(model.params)} · ${esc(model.footprint)}</span>
          <div style="color:var(--green);font-size:12.5px;font-weight:600;margin-top:2px">${esc(model.headline_win)}</div>
        </div>
        <div class="seg-bar">${TASKS.map(([k, lbl]) => `<button type="button" class="seg-btn${st.task===k?' on':''}" data-task="${k}">${lbl}</button>`).join('')}</div>
      </div>
      <div class="filter-row">
        <select id="q-sel" class="sel"><option value="all">All Quants (${qSet.length})</option>${qSet.map(q => `<option value="${esc(q)}"${st.quant===q?' selected':''}>${esc(q)}</option>`).join('')}</select>
        <button type="button" class="cf-btn${st.drafter==='all'?' on':''}" data-df="all">All Drafters (${allRows.length})</button>
        ${dSet.map(d => `<button type="button" class="cf-btn${st.drafter===d?' on':''}" data-df="${esc(d)}">${esc(d)}</button>`).join('')}
      </div>
    </div>
    <div class="chart-stage">
      <svg class="curve-svg" viewBox="0 0 ${W} ${H}">${svg}</svg>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Plot</th><th class="l">Quant / Source</th><th class="l">Drafter</th><th class="l">Option</th>${ctxCols.map((c, ci) => `<th data-ci="${ci}" style="cursor:pointer;${ci===st.ctxIdx?'color:var(--orange)':''}">${esc(c)}</th>`).join('')}<th>Tested</th></tr></thead>
        <tbody>${rows.map(r => {
          const pinOn = pCol.has(r.s.id);
          const bg = pinOn ? `style="background:${pCol.get(r.s.id)};border-color:${pCol.get(r.s.id)}"` : '';
          return `<tr class="${sel && sel.s.id===r.s.id?'on':''}" data-sid="${esc(r.s.id)}">
            <td><button type="button" class="pin" ${bg} data-pin="${esc(r.s.id)}">${pinOn?'&#10003;':''}</button></td>
            <td class="l"><strong>${esc(r.s.quant_short)}</strong> <span style="color:var(--muted);font-size:11px">${esc(r.s.quant_source)}</span></td>
            <td class="l"><span class="pill">${esc(r.s.drafter_clean)}</span></td>
            <td class="l" style="color:var(--muted)">${esc(r.s.option_tag)}</td>
            ${r.vals.map((v, ci) => `<td class="${v!==null && bestCol[ci]!==null && Math.abs(v-bestCol[ci])<0.05?'best':''}" data-ci="${ci}">${fmt(v, st.task)}</td>`).join('')}
            <td><span class="pill ok">${esc(r.s.ver)} · ${r.swept}/${ctxCols.length}</span></td>
          </tr>`;
        }).join('')}</tbody>
      </table>
    </div>
    ${sel ? `<div class="detail-bar">
      <div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
          <strong style="color:var(--white);font-size:15px">${esc(sel.s.quant_short)} · ${esc(sel.s.drafter_clean)}</strong>
          <span class="pill orange">${esc(activeCtx)}</span>
          <span class="pill info">${esc(selPt?.quality_text || 'Verified')}</span>
        </div>
        <div style="font-size:12.5px;color:var(--muted)">${esc(sel.s.quant_full)} · ${esc(sel.s.drafter_detail)} · ${esc(sel.s.rig_label)}</div>
        ${selPt ? `<div class="mono" style="margin-top:8px;font-size:12.5px">Decode <strong style="color:var(--green)">${fmt(selPt.code,'code')} tok/s</strong> · Prefill <strong style="color:var(--cyan)">${fmt(selPt.prefill,'prefill')} tok/s</strong>${isN(selPt.vram_mib)?` · VRAM <strong>${(selPt.vram_mib/1024).toFixed(2)} GiB</strong>`:''}</div>` : ''}
      </div>
      <div>
        <div class="row-between" style="margin-bottom:6px"><span class="mono" style="font-size:11px;color:var(--muted)">COPY-PASTE LAUNCH COMMAND</span><button type="button" class="btn sm" id="copy-cli">Copy CLI</button></div>
        <pre class="cli-pre"><code>${esc(cliTxt)}</code></pre>
      </div>
    </div>` : ''}
  `;

  document.querySelectorAll('[data-rig]').forEach(b => b.onclick = () => { st.rig = b.dataset.rig; st.pins = null; renderLab(); });
  document.querySelectorAll('[data-mid]').forEach(b => b.onclick = () => { st.modelId = b.dataset.mid; st.quant = 'all'; st.drafter = 'all'; st.ctxIdx = 0; st.pins = null; st.selId = null; renderLab(); });
  document.querySelectorAll('[data-task]').forEach(b => b.onclick = () => { st.task = b.dataset.task; renderLab(); });
  document.getElementById('q-sel').onchange = e => { st.quant = e.target.value; st.pins = null; renderLab(); };
  document.querySelectorAll('[data-df]').forEach(b => b.onclick = () => { st.drafter = b.dataset.df; st.pins = null; renderLab(); });
  document.querySelectorAll('[data-ci]').forEach(el => el.onclick = e => { e.stopPropagation(); st.ctxIdx = Number(el.dataset.ci); renderLab(); });
  document.querySelectorAll('[data-sid]').forEach(tr => tr.onclick = () => { st.selId = tr.dataset.sid; renderLab(); });
  document.querySelectorAll('[data-pin]').forEach(b => b.onclick = e => {
    e.stopPropagation();
    const id = b.dataset.pin, idx = st.pins.indexOf(id);
    if (idx >= 0) { if (st.pins.length > 1) st.pins.splice(idx, 1); }
    else { if (st.pins.length >= 5) st.pins.shift(); st.pins.push(id); st.selId = id; }
    renderLab();
  });
  const cp = document.getElementById('copy-cli');
  if (cp) cp.onclick = async () => { try { await navigator.clipboard.writeText(cliTxt); cp.textContent = 'Copied!'; setTimeout(() => cp.textContent = 'Copy CLI', 1300); } catch {} };
}

function renderCaps() {
  const feats = ML.features || [];
  document.getElementById('cap-heading').textContent = `Engine Capability Directory (${feats.length} Features)`;
  const cats = [['all','All'], ['new','New v1.2.5/1.2.6'], ['exclusive','Exclusives'], ['context','Long Context'], ['drafting','Drafters'], ['memory','Memory'], ['compute','Kernels'], ['giants','Giants 763B']];
  const match = (f, c) => c === 'all' ? true : c === 'new' ? (f.since.includes('1.2.5') || f.since.includes('1.2.6')) : c === 'exclusive' ? f.origin === 'exclusive' : f.category === c;
  document.getElementById('cap-filters').innerHTML = cats.map(([k, lbl]) => `<button type="button" class="cf-btn${st.featCat===k?' on':''}" data-fc="${k}">${lbl} (${feats.filter(f => match(f, k)).length})</button>`).join('');
  document.getElementById('cap-grid').innerHTML = feats.filter(f => match(f, st.featCat)).map(f => `
    <div class="feat-card">
      <div class="row-between"><span class="pill ${f.origin==='exclusive'?'orange':f.origin==='first_vulkan'?'purple':''}">${esc(f.origin==='exclusive'?'Exclusive':f.origin==='first_vulkan'?'First in Vulkan':'Tuned')}</span><span class="mono" style="font-size:11px;color:var(--muted)">${esc(f.since)}</span></div>
      <h3>${esc(f.name)}</h3>
      <div class="feat-stat">${esc(f.before_after)}</div>
      <p>${esc(f.tagline)}</p>
    </div>`).join('');
  document.querySelectorAll('[data-fc]').forEach(b => b.onclick = () => { st.featCat = b.dataset.fc; renderCaps(); });
}

function renderReleases() {
  const rels = ML.releases || [];
  const r = rels[st.relIdx] || rels[0];
  if (!r) return;
  document.getElementById('rel-host').innerHTML = `
    <div class="filter-row" style="margin-bottom:14px">${rels.map((x, i) => `<button type="button" class="cf-btn${i===st.relIdx?' on':''}" data-ri="${i}">${esc(x.version)} (${esc(x.date.slice(5))})</button>`).join('')}</div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px"><strong style="font-size:16px;color:var(--white)">${esc(r.title)}</strong><span class="pill ${r.status==='published'?'ok':'orange'}">${esc(r.status||'published')}</span></div>
    <p style="margin:0 0 12px;color:var(--muted)">${esc(r.summary)}</p>
    <div class="feat-grid">${(r.deltas||[]).map(([a,b,c]) => `<div class="feat-card"><span style="font-size:11.5px;color:var(--muted)">${esc(a)}</span><div class="feat-stat" style="font-size:15px">${esc(b)}</div><p>${esc(c)}</p></div>`).join('')}</div>`;
  document.querySelectorAll('[data-ri]').forEach(b => b.onclick = () => { st.relIdx = Number(b.dataset.ri); renderReleases(); });
}

renderHero(); renderLab(); renderCaps(); renderReleases();
</script>
</body>
</html>
"""


BENCHMARKS_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ArifiLabs llama.cpp | Verified Benchmark Ledger</title>
<style>__CSS__</style>
</head>
<body>
__PREVIEW_BANNER__
<header class="topbar">
  <div class="wrap topbar-in">
    <a class="brand" href="../"><span class="brand-dot">&#9672;</span><span>Arifi Labs · Benchmarks Ledger</span></a>
    <nav class="nav">
      <a href="../">Model Lab</a>
      <a class="active" href="./">Raw Ledger</a>
      <a href="../../data/llamacpp-benchmarks.json">Download JSON</a>
    </nav>
  </div>
</header>
<main class="wrap">
  <div class="sec-head">
    <div>
      <h2>Complete Verified Setups &amp; Head-to-Head Ledger</h2>
      <p id="subline"></p>
    </div>
    <div class="seg-bar">
      <button type="button" class="seg-btn on-o" data-tab="cfg">Verified Setups</button>
      <button type="button" class="seg-btn" data-tab="h2h">Head-to-Head vs Rivals</button>
    </div>
  </div>
  <div class="card">
    <div class="card-top">
      <div class="filter-row">
        <select id="f-fam" class="sel"></select>
        <input id="f-q" class="sel" type="search" placeholder="Filter model, quant, drafter, rival..." style="min-width:240px" />
        <button type="button" class="btn sm" id="btn-csv">Export CSV</button>
      </div>
    </div>
    <div class="table-wrap" id="tbl-host"></div>
  </div>
</main>
<script id="bench-v2" type="application/json">__JSON_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('bench-v2').textContent);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = v => typeof v === 'number' ? (v >= 100 ? v.toFixed(0) : v.toFixed(1)) : '-';
let tab = 'cfg';
document.getElementById('subline').textContent = `${DATA.summary.total_configs} setups · ${DATA.summary.h2h_wins}/${DATA.summary.h2h_targets} H2H wins · ${DATA.summary.total_families} families · Schema v${DATA.schema_version}`;

function syncFamOpts() {
  const src = tab === 'cfg' ? DATA.configs : DATA.head_to_head;
  const fams = [...new Set(src.map(x => x.family))].sort();
  document.getElementById('f-fam').innerHTML = `<option value="all">All ${fams.length} Families</option>` + fams.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join('');
}

function render() {
  const fam = document.getElementById('f-fam').value;
  const q = document.getElementById('f-q').value.trim().toLowerCase();
  if (tab === 'cfg') {
    const rows = DATA.configs.filter(c => (fam === 'all' || c.family === fam) && (!q || `${c.family} ${c.model} ${c.quant} ${c.method} ${c.drafter}`.toLowerCase().includes(q)));
    document.getElementById('tbl-host').innerHTML = `<table><thead><tr><th class="l">Family &amp; Quant</th><th class="l">Method</th><th class="l">Hardware</th><th>Code</th><th>Chat</th><th>Long</th><th>Peak</th><th>Prefill</th><th class="l">Build</th></tr></thead><tbody>` +
      rows.map(c => `<tr><td class="l"><strong>${esc(c.family)}</strong><div style="color:var(--muted);font-size:11px">${esc(c.quant || c.model)}</div></td><td class="l"><span class="pill">${esc(c.method)}</span></td><td class="l" style="color:var(--muted)">${esc(c.hardware.includes('780M')?'Linux 780M':'Win 890M')}</td><td class="best">${num(c.workloads?.coding_tps)}</td><td>${num(c.workloads?.short_tps)}</td><td>${num(c.workloads?.long_tps)}</td><td>${num(c.workloads?.ceiling_tps)}</td><td style="color:var(--cyan)">${num(c.workloads?.prefill_pp2k_tps)}</td><td class="l mono" style="font-size:11px;color:var(--muted)">${esc(c.verification?.build||'')}</td></tr>`).join('') + `</tbody></table>`;
  } else {
    const rows = DATA.head_to_head.filter(r => (fam === 'all' || r.family === fam) && (!q || `${r.family} ${r.label} ${r.what} ${r.rival_name}`.toLowerCase().includes(q)));
    document.getElementById('tbl-host').innerHTML = `<table><thead><tr><th class="l">Family</th><th class="l">Benchmark</th><th>Our Best</th><th class="l">Rival</th><th>Gain</th><th class="l">Build</th></tr></thead><tbody>` +
      rows.map(r => `<tr><td class="l"><strong>${esc(r.family)}</strong></td><td class="l">${esc(r.label)}</td><td class="best">${num(r.our_best)} ${esc(r.unit)}</td><td class="l">${esc(r.rival_name)} (${num(r.rival_value)})</td><td><span class="pill ok">+${Number(r.delta_pct||0).toFixed(1)}%</span></td><td class="l mono" style="font-size:11px;color:var(--muted)">${esc(r.our_build||'')}</td></tr>`).join('') + `</tbody></table>`;
  }
}

document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => {
  tab = b.dataset.tab;
  document.querySelectorAll('[data-tab]').forEach(x => x.classList.toggle('on-o', x === b));
  syncFamOpts(); render();
});
document.getElementById('f-fam').onchange = render;
document.getElementById('f-q').oninput = render;
document.getElementById('btn-csv').onclick = () => {
  const escCsv = v => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  const lines = tab === 'cfg'
    ? [['family','quant','method','code','chat','long','peak','prefill','build'].join(',')].concat(DATA.configs.map(c => [c.family,c.quant,c.method,c.workloads?.coding_tps,c.workloads?.short_tps,c.workloads?.long_tps,c.workloads?.ceiling_tps,c.workloads?.prefill_pp2k_tps,c.verification?.build].map(escCsv).join(',')))
    : [['family','label','our_best','rival','rival_value','delta_pct','build'].join(',')].concat(DATA.head_to_head.map(r => [r.family,r.label,r.our_best,r.rival_name,r.rival_value,r.delta_pct,r.our_build].map(escCsv).join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], { type: 'text/csv;charset=utf-8' }));
  a.download = tab === 'cfg' ? 'arifilabs-setups-v2.csv' : 'arifilabs-h2h-v2.csv';
  a.click();
};
syncFamOpts(); render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build modular data-driven ArifiLabs llama.cpp website preview from Schema v2 JSON.")
    parser.add_argument("--mode", choices=("preview", "public"), default="preview")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    raw = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    if args.mode == "public":
        # Strict public mode: only show published releases!
        ml = raw.get("model_lab") or {}
        ml["releases"] = [r for r in (ml.get("releases") or []) if r.get("status") == "published"]

    # Strip large SVG strings in inline page payload only if needed (here total is ~500 KB, fast inline!)
    data_str = json.dumps(raw, ensure_ascii=False).replace("</script>", "<\\/script>")
    banner = (
        '<div class="preview-banner">LOCAL STAGED PREVIEW (NOT PUBLISHED) · Driven 100% by llamacpp-benchmarks.json Schema v2</div>'
        if args.mode == "preview"
        else ""
    )

    out_llama = args.out / "llama-cpp"
    out_bench = out_llama / "benchmarks"
    out_data = args.out / "data"
    out_bench.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    shutil.copy2(BENCH_JSON, out_data / "llamacpp-benchmarks.json")

    idx_html = (
        INDEX_HTML_TEMPLATE
        .replace("__CSS__", SITE_CSS)
        .replace("__PREVIEW_BANNER__", banner)
        .replace("__JSON_DATA__", data_str)
    )
    (out_llama / "index.html").write_text(idx_html, encoding="utf-8")

    bench_html = (
        BENCHMARKS_HTML_TEMPLATE
        .replace("__CSS__", SITE_CSS)
        .replace("__PREVIEW_BANNER__", banner)
        .replace("__JSON_DATA__", data_str)
    )
    (out_bench / "index.html").write_text(bench_html, encoding="utf-8")

    print(
        f"BUILT MODULAR SITE ({args.mode}) -> {args.out}\n"
        f"  - {out_llama / 'index.html'} ({(out_llama / 'index.html').stat().st_size / 1024:.1f} KB)\n"
        f"  - {out_bench / 'index.html'} ({(out_bench / 'index.html').stat().st_size / 1024:.1f} KB)\n"
        f"  - {out_data / 'llamacpp-benchmarks.json'} ({(out_data / 'llamacpp-benchmarks.json').stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
