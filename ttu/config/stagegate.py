"""Mechanical stage gating (Jack, 2026-12-04, HARD RULE): a stage 1 build runs only if a stage 0 pass marker exists for that exact file's sha256.

The marker is written only by suite(): it removes any old marker, runs every stage 0 case itself through the launch wrapper, stops at the first failure, and writes
the marker only when every case passed. Each stage 0 binary must be a twin of the stage 1 binary: the two files may differ only where stage 0 has a NOP and stage 1
has a traversal unit instruction, and in the immediate of the loop's round counter (MOV/IADD3 R118, RZ, rounds). Both must have passed check_seq.
The wrappers (ttu/harness/setup3/run.py, ttu/rehost/rtnn_run.py) call require() before they launch anything. A host binary run by hand is not covered: never do that.
Markers: notes/stagepass/<sha256 of the stage 1 file>.json (private). A marker is tied to the driver version it was made on.

    suite(s1, cases, wrapper)    cases: list of (s0 build, [wrapper arguments after the build]); wrapper: path of the wrapper script
    stagegate.py suite S1 WRAPPER CASES.json     CASES.json: [[s0, [args...]], ...]
    stagegate.py show S1"""
import hashlib, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.dirname(ROOT)); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "ttu", "harness", "setup3"))   # the repo root is the eoss package
MARKS = os.path.join(ROOT, 'notes', 'stagepass')


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def driver():
    return open('/sys/module/nvidia/version').read().strip()


def meta(path):
    return json.load(open(path + '.layout.json'))


def checked(path):
    return os.path.exists(path + '.checked') and open(path + '.checked').read().strip() == sha(path)


def twin_problem(s0, s1):
    """None if s0 is the stage 0 twin of s1, else why not."""
    from check_seq import TTU
    from eoss.binary.patcher import BinaryPatcher
    from eoss.binary import elf
    from eoss.enc import control as ctrl
    if meta(s0).get('stage') != 0 or meta(s1).get('stage') != 1: return 'layouts do not say stage 0 and stage 1'
    if not checked(s0) or not checked(s1): return 'check_seq has not passed on both files'
    a, b = open(s0, 'rb').read(), open(s1, 'rb').read()
    if len(a) != len(b): return 'file sizes differ'
    low = lambda x: int.from_bytes(x[:2], 'little') & 0xfff
    nop = low(ctrl.NOP_BYTES)
    allowed = set()
    p = BinaryPatcher(s1); sec = [s for s in p.sections if s[2] == meta(s1)['section']][0]
    for off, ins1 in elf.iter_instructions(p.data, sec):
        ins0 = a[off:off + 16]
        if ins0 == b[off:off + 16]: continue
        w0, w1 = int.from_bytes(ins0, 'little'), int.from_bytes(b[off:off + 16], 'little')
        group = low(ins0) == nop and low(ins1) in TTU
        rounds = low(ins0) == low(ins1) == 0x810 and (w0 ^ w1) & ~(0xffffffff << 32) == 0 and (w1 >> 16) & 0xff == 118 and (w1 >> 24) & 0xff == 255
        if not (group or rounds): return 'instruction at file offset %#x differs and is neither a NOP in place of a traversal instruction nor the round count' % off
        allowed.update(range(off, off + 16))
    other = [i for i in range(len(a)) if a[i] != b[i] and i not in allowed]
    if other: return 'bytes differ outside ttu_one (first at %#x)' % other[0]
    return None


def marker(s1):
    return os.path.join(MARKS, sha(s1) + '.json')


def require(build):
    """Called by the launch wrappers. Stage 0 passes; stage 1 needs the marker of this exact file."""
    st = meta(build).get('stage')
    if st == 0: return
    if st != 1: sys.exit('refused (stage gate): %s has no stage in its layout file' % build)
    m = marker(build)
    if not os.path.exists(m): sys.exit('refused (stage gate): no stage 0 pass marker for this stage 1 build (%s). Run its stage 0 cases through ttu/config/stagegate.py.' % sha(build)[:16])
    j = json.load(open(m))
    if j.get('s1') != sha(build) or j.get('driver') != driver(): sys.exit('refused (stage gate): the marker is for another file or driver (%s, driver %s)' % (j.get('s1', '')[:16], j.get('driver')))


def bad_result(stdout):
    """Reason a case failed although the wrapper exited 0, from the raw json the wrapper names."""
    m = re.search(r'raw file (\S+)', stdout)
    if not m: return None
    try:
        j = json.load(open(m[1]))
    except ValueError:
        return 'raw file is not complete json'
    if j.get('ttu_status', 'no error') != 'no error': return 'ttu_status %s' % j['ttu_status']
    wrong = {k: v for k, v in j.items() if (k.startswith('bad_') or k == 'unfinished') and v}
    return str(wrong) if wrong else None


def suite(s1, cases, wrapper, env=None):
    if not cases: sys.exit('stage gate: no stage 0 cases')
    os.makedirs(MARKS, exist_ok=True)
    if os.path.exists(marker(s1)): os.remove(marker(s1))
    done = []
    for s0, args in cases:
        why = twin_problem(s0, s1)
        if why: sys.exit('stage gate: %s is not the stage 0 twin of %s: %s' % (s0, s1, why))
        p = subprocess.run([sys.executable, wrapper, s0] + list(args), capture_output=True, text=True, env=env, timeout=120)
        why = 'exit %d' % p.returncode if p.returncode else bad_result(p.stdout)
        if why: sys.exit('stage gate: STAGE 0 FAILED (%s %s): %s\n%s\n%s' % (s0, ' '.join(args), why, p.stdout[-3000:], p.stderr[-2000:]))
        done.append(dict(s0=sha(s0), args=list(args)))
    with open(marker(s1), 'w') as f:
        json.dump(dict(s1=sha(s1), driver=driver(), host=os.uname().nodename, when=time.strftime('%Y-%m-%dT%H:%M:%S'), cases=done), f, indent=1)
    return len(done)


if __name__ == '__main__':
    if sys.argv[1] == 'suite':
        print('stage 0 passed, %d cases' % suite(sys.argv[2], json.load(open(sys.argv[4])), sys.argv[3]))
    elif sys.argv[1] == 'show':
        print(open(marker(sys.argv[2])).read() if os.path.exists(marker(sys.argv[2])) else 'no marker')
