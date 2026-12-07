"""F724: F720's six cells without the output fill before timed launches, and the software over unit ratios with the light kernel.
Per process (3, alternating cell order): base kernel (F720's unit kernel, G142 W28 R8) with the F720 protocol (fill before every timed launch of ours) and with --noclear; light kernel chldR (G142 W16 R14) --noclear;
software tracer variant 3 leaf 1 (best) and variant 0, with its 8 MB clear before every timed launch (F720) and with SWRT_NOCLEAR. Every unit ray against OptiX (STOP on any wrong ray); software up to 100 per million.
Run after: run.py build/gate/small for base and chldR. set -o pipefail; never piped."""
import importlib.util, json, os, sys
_sp = importlib.util.spec_from_file_location('light_run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); L = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(L)
S = L.S; GB = (142, 28, 8); GR = (142, 16, 14)
rows = []
def unit(kind, g, sc, k, noclear):
    os.environ.pop('LIGHT_NOCLEAR', None); os.environ.pop('LIGHT_OXCLEAR', None)
    if noclear: os.environ['LIGHT_NOCLEAR'] = '1'
    r = L.unit(kind, sc, k, g); return dict(who=kind, noclear=noclear, ms=r['ours_ms'], optix_ms=r['optix_ms'], wrong=r['bad_hit'] + r['bad_t'] + r['bad_prim'])
def sw(sc, k, v, leaf, noclear):
    os.environ.pop('SWRT_NOCLEAR', None)
    if noclear: os.environ['SWRT_NOCLEAR'] = '1'
    j = S.swrun(sc, k, v, 128, 11, 0, 'swnf', leaf); return dict(who='sw_v%d_leaf%d' % (v, leaf or 4), noclear=noclear, ms=j['ms_med'], wrong=j['bad_hit'] + j['bad_prim'] + j['bad_t'])
for ps in (1, 2, 3):
    cells = [(sc, k) for sc in S.SCENES for k in ('rnd', 'cam')]
    for sc, k in (cells if ps % 2 else cells[::-1]):
        seq = [lambda: unit('base', GB, sc, k, False), lambda: unit('base', GB, sc, k, True), lambda: unit('chldR', GR, sc, k, True),
               lambda: sw(sc, k, 3, 1, False), lambda: sw(sc, k, 3, 1, True), lambda: sw(sc, k, 0, None, False), lambda: sw(sc, k, 0, None, True)]
        for f in (seq if ps != 2 else seq[::-1]):
            r = f(); r.update(proc=ps, scene=sc, raykind=k); rows.append(r)
            print('ROW proc %d %s %s %s noclear %s: %.4f ms (wrong %d)' % (ps, sc, k, r['who'], r['noclear'], r['ms'], r['wrong']), flush=True)
json.dump(rows, open('%s/nofill_f720_%s.json' % (L.RAW, S.stamp()), 'x'))
