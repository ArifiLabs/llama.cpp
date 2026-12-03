#!/usr/bin/env python3
"""lane-304 D1243 (HQ141 11:32): one-command F-218 check of the coopmat1 FLIP prefill path (64+ query rows, RADV RDNA3/4 or NVIDIA).
    python3 tools/arifi-op-probe/flip_deadv_check.py <build dir>          (needs <build dir>/bin/arifi-fa-rowcmp from this tree)
Runs arifi-fa-rowcmp at nb 64 / 96 / 128 with the masked pad cells refilled (FARC_PAD_FILL) and compares every row bitwise to
the zero-pad run, GGML_ARIFI_FA_FLIP_DEADV off (official behaviour) and on. Rules, written before any run:
  ENGAGED : GGML_ARIFI_FA_TRACE shows flip=1 (and deadv=1, flip_direct=0 in the ON arm); else NOT-ENGAGED = RED, nothing proven.
  PLANT   : V-only NaN fill, switch OFF, must MOVE rows (0 x NaN reaches the sum on any device); else PLANT-BLIND = RED.
  ON      : every fill (V NaN, K+V -3.5, K+V 3.5), every row equal, rc 0 = GREEN.
  OFF     : finite fills that move rows = LEAK-SEEN (the fix is needed here); none = NO-FINITE-LEAK (reported, not RED).
Exit 0 only on ENGAGED + PLANT seen + ON GREEN. --selftest checks the verdict logic on canned rows."""
import json, os, subprocess, sys

SHAPES = [dict(hs=128, nhkv=8, gqa=1), dict(hs=256, nhkv=2, gqa=4), dict(hs=256, nhkv=4, gqa=6)]
FILLS = [('vnan', 'nan', 'V'), ('neg', '-3.5', None), ('pos', '3.5', None)]


def run(exe, shape, fill, only, on):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GGML_ARIFI_', 'GGML_VK_FA', 'FAGC_', 'FARC_'))}
    env.update(FAGC_HS=str(shape['hs']), FAGC_NHKV=str(shape['nhkv']), FAGC_GQA=str(shape['gqa']), FAGC_KV='1000', FAGC_PAD='24',
               FAGC_NB='64,96,128', FARC_PAD_FILL=fill, FARC_SKIP_ALONE='1', GGML_ARIFI_FA_TRACE='1')
    if only:
        env['FARC_PAD_FILL_ONLY'] = only
    if on:
        env['GGML_ARIFI_FA_FLIP_DEADV'] = '1'
    try:
        p = subprocess.run([exe], env=env, capture_output=True, text=True, timeout=600)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, err, rc = '', 'TIMEOUT', -9
    rows = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    trace = [l for l in err.splitlines() if l.startswith('ARIFI_FA_TRACE')]
    return dict(rows=rows, trace=trace, rc=rc)


def judge(res):
    """res[(shape_i, fill, on)] = run() dict -> (lines, verdict)"""
    lines, red = [], []
    for key, r in sorted(res.items(), key=lambda kv: str(kv[0])):
        si, fill, on = key
        flip = [t for t in r['trace'] if 'flip=1' in t]
        eng = bool(flip) and (not on or any('deadv=1' in t and 'flip_direct=0' in t for t in flip))
        moved = [x for x in r['rows'] if x.get('padfill_equal') != x['nb']]
        ok_rows = bool(r['rows']) and r['rc'] == 0 and all(x['rc'] == 0 for x in r['rows'])
        lines.append(f"shape{si} {fill:4s} {'ON ' if on else 'OFF'} engaged={int(eng)} rc={r['rc']} rows={len(r['rows'])} moved={len(moved)}"
                     + ''.join(f" nb{x['nb']}:{x.get('padfill_equal')}" for x in r['rows']))
        if not eng:
            red.append(f'NOT-ENGAGED shape{si} {fill} {"on" if on else "off"}')
        elif on and (moved or not ok_rows):
            red.append(f'ON-MOVED shape{si} {fill}')
        elif not on and fill == 'vnan' and not moved:
            red.append(f'PLANT-BLIND shape{si}')
    leak = any(not on and fill != 'vnan' and any(x.get('padfill_equal') != x['nb'] for x in r['rows']) for (si, fill, on), r in res.items())
    lines.append(f"OFF finite fills: {'LEAK-SEEN (fix needed on this device)' if leak else 'NO-FINITE-LEAK (fix not shown needed here)'}")
    v = 'GREEN' if not red else 'RED: ' + ', '.join(red)
    return lines + [f'FLIP-DEADV VERDICT {v}'], v


def selftest():
    T_OFF = ['ARIFI_FA_TRACE path=1 flip=1 flip_direct=0 Br=64 Bc=32 hsk=128 hsv=128 flags=0x46 deadv=0']
    T_ON = ['ARIFI_FA_TRACE path=1 flip=1 flip_direct=0 Br=64 Bc=32 hsk=128 hsv=128 flags=0x346 deadv=1']
    eq = [dict(nb=64, padfill_equal=64, rc=0)]
    mv = [dict(nb=64, padfill_equal=10, rc=0)]
    def case(off_nan=mv, on_rows=eq, on_trace=T_ON, off_trace=T_OFF, off_fin=eq):
        res = {}
        for f, _, _ in FILLS:
            res[(0, f, False)] = dict(rows=off_nan if f == 'vnan' else off_fin, trace=off_trace, rc=0)
            res[(0, f, True)] = dict(rows=on_rows, trace=on_trace, rc=0)
        return judge(res)[1]
    assert case() == 'GREEN'
    assert case(on_rows=mv).startswith('RED: ON-MOVED')
    assert case(off_nan=eq).startswith('RED: PLANT-BLIND')
    assert case(on_trace=['ARIFI_FA_TRACE path=1 flip=0 flip_direct=0 Br=32 Bc=64 hsk=128 hsv=128 flags=0x302 deadv=1']).startswith('RED: NOT-ENGAGED')
    assert case(off_trace=[]).startswith('RED: NOT-ENGAGED')
    assert 'LEAK-SEEN' in '\n'.join(judge({(0, 'neg', False): dict(rows=mv, trace=T_OFF, rc=0)})[0])
    print('selftest GREEN (GREEN, ON-MOVED, PLANT-BLIND, NOT-ENGAGED x2, LEAK-SEEN)')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest(); sys.exit(0)
    exe = os.path.join(sys.argv[1], 'bin', 'arifi-fa-rowcmp' + ('.exe' if os.name == 'nt' else ''))
    if not os.path.exists(exe):
        sys.exit(f'MISSING {exe}')
    res = {(si, f, on): run(exe, s, val, only, on) for si, s in enumerate(SHAPES) for f, val, only in FILLS for on in (False, True)}
    lines, v = judge(res)
    print('\n'.join(lines))
    sys.exit(0 if v == 'GREEN' else 1)
