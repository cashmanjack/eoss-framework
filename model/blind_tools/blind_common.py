"""Shared helpers for the blind test tools (model v1, model/FROZEN.md, model/blind/RULE.md). CPU and git only; no GPU code here."""
import os, re, sys, json, hashlib, subprocess, tempfile, shutil, time
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
SM_TABLE = {'NVIDIA RTX 6000 Ada Generation': 142, 'NVIDIA GeForce RTX 4090': 128, 'NVIDIA GeForce RTX 4070 Ti': 60}   # chip specification; the only GPU dependent quantity (FROZEN.md)
CLK = 2.5e9                                                                                                              # frozen constant (FROZEN.md), never changed

def sh(cmd, **kw): return subprocess.run(cmd, capture_output=True, text=True, **kw)
def sha12(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:12]          # 12 hex digits: the push scan refuses longer hex runs
def short_head(): return sh(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD']).stdout.strip()

def verify_frozen():
    """Every tracked file hashed in the FIRST code block of model/FROZEN.md must still have that hash (first 12 hex digits of sha256). Returns the list checked."""
    txt = open(os.path.join(REPO, 'model', 'FROZEN.md')).read()
    block = txt.split('```')[1]; checked = []
    for line in block.strip().splitlines():
        m = re.fullmatch(r'([0-9a-f]{12})  (\S+)', line.strip())
        if not m: continue
        want, rel = m.groups(); got = sha12(os.path.join(REPO, rel))
        if got != want: raise SystemExit('FROZEN file changed: %s (recorded %s, now %s). The blind test is void until a new freeze is committed.' % (rel, want, got))
        checked.append(rel)
    if not checked: raise SystemExit('no frozen hashes found in model/FROZEN.md')
    return checked

def sm_for(gpu_index, override=None):
    if override: return int(override)
    name = sh(['nvidia-smi', '-i', str(gpu_index), '--query-gpu=name', '--format=csv,noheader']).stdout.strip()
    if name not in SM_TABLE: raise SystemExit('GPU %r has no SM count in the frozen table (FROZEN.md); pass --sm explicitly' % name)
    return SM_TABLE[name]

def committed_and_pushed(relpath):
    """True if relpath is tracked, unmodified, and its last commit is contained in origin/main."""
    if sh(['git', '-C', REPO, 'ls-files', '--error-unmatch', relpath]).returncode != 0: return False, 'not tracked'
    if sh(['git', '-C', REPO, 'diff', '--quiet', 'HEAD', '--', relpath]).returncode != 0: return False, 'modified since its commit'
    c = sh(['git', '-C', REPO, 'log', '-1', '--format=%H', '--', relpath]).stdout.strip()
    if sh(['git', '-C', REPO, 'merge-base', '--is-ancestor', c, 'origin/main']).returncode != 0: return False, 'commit %s not in origin/main' % c[:7]
    return True, c[:7]

def pull():
    """RULE.md revision 2.11: merge origin/main (never a rebase) before any push."""
    r = sh(['git', '-C', REPO, 'fetch', '-q', 'origin', 'main'])
    if r.returncode != 0: raise SystemExit('fetch failed: ' + r.stderr[-300:])
    r = sh(['git', '-C', REPO, 'merge', '--no-edit', '-m', 'Merge origin/main\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>', 'origin/main'])
    if r.returncode != 0:
        sh(['git', '-C', REPO, 'merge', '--abort']); raise SystemExit('merge of origin/main failed, not pushed: ' + (r.stdout + r.stderr)[-500:])

def commit(paths, msg, push=True):
    rel = [os.path.relpath(p, REPO) for p in paths]
    sh(['git', '-C', REPO, 'add'] + rel)
    r = sh(['git', '-C', REPO, 'commit', '-q', '-m', msg + '\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>', '--'] + rel)
    if r.returncode != 0: raise SystemExit('commit failed: ' + r.stdout + r.stderr)
    h = short_head()
    if push:
        pull()
        tethys = sh(['git', '-C', REPO, 'rev-parse', '--abbrev-ref', 'HEAD']).stdout.strip() == 'tethys'
        r = sh([os.path.join(REPO, 'notes', *(['tethys'] if tethys else []), 'push.sh')]); tail = (r.stdout + r.stderr).strip().splitlines()
        print('push:', tail[-1] if tail else 'no output', flush=True)
        if r.returncode != 0: raise SystemExit('push failed (scan not clean?): ' + '\n'.join(tail[-5:]))
    return h

def six(x):
    """6 significant digits (the push scan flags long digit runs)."""
    return float('%.6g' % x) if isinstance(x, float) else x

# ---------------------------------------------------------------- RTNN builds (RULE.md revision 2.7): no probe or recorder code in anything that is timed
CLEAN_RTNN = os.path.expanduser('~/thirdparty/blind/rtnn_clean_20261204T203117')   # k5, k50, k128 and k5_stub, k50_stub, k128_stub (built with notes/rebuild/rtnn_clean.sh)
def clean_rtnn(K, stub=False, cal=False): return '%s/k%d%s/bin/optixNSearch' % (CLEAN_RTNN, K, '_stub' if stub else '_cal' if cal else '')   # cal: no termination (RULE.md revision 2.12)

def require_clean(exe):
    """Refuse an RTNN build that holds probe or recorder code: host strings of the binary, and the device sources it compiles at run time. Returns the hashes recorded."""
    if not os.path.exists(exe): raise SystemExit('no such RTNN build: %s: refusing' % exe)
    data = open(exe, 'rb').read()
    hit = [s for s in (b'LHOUT', b'LHSAMPLE', b'RTNN_REC', b'RTNN_QCAP') if s in data]
    cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(exe))), 'sampleConfig.h')
    m = re.search(r'#define SAMPLES_DIR "([^"]+)"', open(cfg).read()) if os.path.exists(cfg) else None
    if not m: raise SystemExit('%s: cannot find the source tree of this build (sampleConfig.h): refusing' % exe)
    src = {}
    for n in ('geometry.cu', 'camera.cu'):
        p = os.path.join(m.group(1), 'optixNSearch', n); text = open(p, 'rb').read()
        hit += [s for s in (b'CB_BEGIN', b'lh_enter', b'rec_cand', b'rec_clk', b'cbclk') if s in text]
        src[n] = sha12(p)
    if hit: raise SystemExit('%s is a probe or recorder build (%s): refusing (RULE.md revision 2.7)' % (exe, ', '.join(sorted({h.decode() for h in hit}))))
    return dict(binary_sha12=sha12(exe), device_sources=src)

# ---------------------------------------------------------------- RTNN input (RULE.md revision 2.4, F604): comma conversion and load check
# RTNN reads each line with sscanf "%lf,%lf,%lf" into a 1024 byte buffer and does not check the result: on a space separated file it silently builds (x, 0, 0).

def read_source(path):
    """Strict reader of a dataset file: every non blank line has exactly 3 finite numbers separated by commas or white space. Returns (token rows, float32 points)."""
    toks = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            s = line.strip()
            if not s: continue
            t = re.split(r'\s*,\s*|\s+', s)
            if len(t) != 3 or len(s) > 1000: raise SystemExit('%s line %d: need exactly 3 values per line, got %r: refusing' % (path, n, s[:80]))
            toks.append(t)
    try: pts = np.array(toks, dtype=np.float64).astype(np.float32)
    except ValueError as e: raise SystemExit('%s: not a number (%s): refusing' % (path, e))
    if not len(pts) or not np.isfinite(pts).all(): raise SystemExit('%s: empty or non finite values: refusing' % path)
    return toks, pts

def to_comma(src, dst):
    """Write src as a comma separated file for RTNN (same number text, blank lines dropped). dst must not exist. Returns the float32 points of src."""
    toks, pts = read_source(src)
    with open(dst, 'x') as f: f.write(''.join(','.join(t) + '\n' for t in toks))
    return pts

def _rows(a):
    a = np.ascontiguousarray(a, np.float32)
    return a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))].tobytes()

def check_dump(d, points, queries):
    """Every point RTNN built (points.bin) and every query it launched (rays0.bin) must equal the source, as float32, as a multiset (RTNN reorders both). Refuses on any mismatch."""
    for name, width, want in (('points.bin', 3, points), ('rays0.bin', 8, queries)):
        f = os.path.join(d, name)
        if not os.path.exists(f): raise SystemExit('load check: RTNN wrote no %s in %s (a build without RTNN_DUMP, or it failed): refusing' % (name, d))
        raw = np.fromfile(f, np.float32)
        if raw.size % width: raise SystemExit('load check: %s is truncated: refusing' % name)
        got = raw.reshape(-1, width)[:, :3]
        if len(got) != len(want): raise SystemExit('load check FAILED: %s holds %d rows, the source has %d: refusing' % (name, len(got), len(want)))
        if _rows(got) != _rows(want):
            bad = [int((np.sort(got[:, i]) != np.sort(want[:, i])).sum()) for i in range(3)]
            raise SystemExit('load check FAILED: %s differs from the source (differing values per column %s of %d rows): refusing' % (name, bad, len(want)))
    return dict(points=int(len(points)), queries=int(len(queries)), all_equal=True)

def load_check(cmd, cwd, env, points, queries, tmo=600):
    """Run RTNN only to build and dump (no timing: output discarded, process killed through its own handle once the query file is complete), compare, delete the dump."""
    d = tempfile.mkdtemp(prefix='blind_load_', dir='/dev/shm'); p = None
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=dict(env, RTNN_DUMP=d), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        f = os.path.join(d, 'rays0.bin'); t0 = time.time(); last = -1
        while time.time() - t0 < tmo and p.poll() is None:
            size = os.path.getsize(f) if os.path.exists(f) else -1
            if size >= len(queries) * 32 and size == last: break
            last = size; time.sleep(0.2)
        p.kill(); p.wait()
        return check_dump(d, points, queries)
    finally:
        if p is not None and p.poll() is None: p.kill(); p.wait()
        shutil.rmtree(d, ignore_errors=True)

# ---------------------------------------------------------------- RULE.md revision 2.5: v2 and density rule predictions, made before any measurement
def verify_frozen_v2():
    """The model v2 files (the code block of model/FROZEN.md that lists model_v2_rtnn.py) must still have their recorded hashes."""
    blocks = open(os.path.join(REPO, 'model', 'FROZEN.md')).read().split('```')[1::2]; checked = []
    block = next((b for b in blocks if 'model/diag/model_v2_rtnn.py' in b), '')
    for line in block.strip().splitlines():
        m = re.fullmatch(r'([0-9a-f]{12})  (\S+)', line.strip())
        if not m: continue
        want, rel = m.groups()
        if sha12(os.path.join(REPO, rel)) != want: raise SystemExit('FROZEN v2 file changed: %s: refusing' % rel)
        checked.append(rel)
    if not any(r.endswith('model_v2_rtnn.py') for r in checked): raise SystemExit('no v2 model hash found in model/FROZEN.md')
    return checked

def verify_frozen_v3():
    """The model v3 files (the code block of model/FROZEN.md that lists model_v3_rtnn.py) must still have their recorded hashes."""
    blocks = open(os.path.join(REPO, 'model', 'FROZEN.md')).read().split('```')[1::2]; checked = []
    block = next((b for b in blocks if 'model/v3/model_v3_rtnn.py' in b), '')
    for line in block.strip().splitlines():
        m = re.fullmatch(r'([0-9a-f]{12})  (\S+)', line.strip())
        if not m: continue
        want, rel = m.groups()
        if sha12(os.path.join(REPO, rel)) != want: raise SystemExit('FROZEN v3 file changed: %s: refusing' % rel)
        checked.append(rel)
    if not any(r.endswith('model_v3_rtnn.py') for r in checked): raise SystemExit('no v3 model hash found in model/FROZEN.md')
    return checked

def out_dir(name, dry): return os.path.join(REPO, 'model', 'blind', ('dry_run_' if dry else '') + name)

def refuse_if_late(out, own_prefix):
    """A prediction of this kind is made once, and before any timed file of this dataset exists."""
    fs = os.listdir(out) if os.path.isdir(out) else []
    if any(f.startswith(own_prefix) for f in fs): raise SystemExit('%s already has %s files: made once' % (out, own_prefix))
    late = [f for f in fs if f.startswith(('calibration_', 'measured_', 'primary_measured_'))]
    if late: raise SystemExit('measurements exist already (%s): a prediction now would not be blind: refusing' % late[0])

def need_v2(out, label, data_sha, radii, ver='v2'):
    """For the measure tools: v2 predictions must be committed and pushed, for this label and data file, and cover every K of radii at that radius."""
    fs = sorted(f for f in os.listdir(out) if f.startswith(ver + '_predictions_') and f.endswith('.json')) if os.path.isdir(out) else []
    if not fs: raise SystemExit('no %s predictions in %s: run blind_predict_%s.py first: refusing to measure' % (ver, out, ver))
    path = os.path.join(out, fs[0]); rel = os.path.relpath(path, REPO); ok, why = committed_and_pushed(rel)
    if not ok: raise SystemExit('%s is not committed and pushed (%s): refusing to measure' % (rel, why))
    P = json.load(open(path))
    if P['label'] != label or P['data_sha256_12'] != data_sha: raise SystemExit('%s predictions are for another label or data file: refusing' % ver)
    for K, r in radii.items():
        v = P['pred'].get(str(K))
        if v is None: raise SystemExit('%s predictions have no K %s: refusing' % (ver, K))
        if abs(v['radius'] - r) > 1e-5 * r: raise SystemExit('%s radius for K %s differs (%g against %g): refusing' % (ver, K, v['radius'], r))
    return dict(file=rel, commit=why)

# ---------------------------------------------------------------- clock (RULE.md revisions 2.6 and 2.11): a timed run that misses the full clock test is repeated; the last attempt is KEPT, used and flagged
CLOCK_TRIES = 4

def run_full(B, cmd, cwd, env, tmo, warm=True):
    """B.run (a warmup kernel, then the program) until a run meets the full clock test of ttu/bench/Base_1/base_common.py (lowest sampled SM clock, after the first 3 samples, at least 2,400 MHz),
    at most CLOCK_TRIES attempts. Returns the last attempt, with 'attempts' and 'rejected_clocks' (lowest clock of each earlier attempt). A failed program run is returned at once."""
    rejected = []
    for i in range(CLOCK_TRIES):
        x = B.run(cmd, cwd, env, tmo, warm=warm)
        if x['rc'] != 0 or x['clock']['full_clock'] or i == CLOCK_TRIES - 1: break
        rejected.append(x['clock']['min_after_start'])
    x['attempts'] = len(rejected) + 1; x['rejected_clocks'] = rejected
    return x

def used(x):
    """A run that counts: it succeeded (a low clock only flags it, revision 2.11)."""
    return x['rc'] == 0

def n_below(runs):
    return sum(1 for x in runs if x['rc'] == 0 and not x['clock']['full_clock'])

def all_full(runs):
    good = [x for x in runs if used(x)]
    return bool(good) and n_below(good) == 0
