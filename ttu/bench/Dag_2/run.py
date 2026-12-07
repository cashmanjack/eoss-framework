"""Dag_2 (predictions: model/predictions_dag_cycle.md): DAG and cycle edits of OptiX's GAS, observed with the host driven session path (--resume K --cands 1: every session's words logged), ONE warp, RTX 6000 Ada GPU 1.
Own plain build of setup3 (`words`: OptiX's group copy, one session per launch, check_seq), --aabb box scene so every leaf slot a ray enters is returned as a candidate (F657). setup3 --poke FILE writes the edit
(symbolic node paths, poke.h) AFTER the OptiX reference launch; OptiX never traverses an edited tree. Stage gate before every stage 1; every launch under ttu/harness/setup3/run.py (timeout -k 2 30, TTU_TIMEOUT shortens it).

    run.py build | prep | gate | run LABEL RAYFILE POKE|none RESUME [TIMEOUT]       (/usr/bin/python3; stops at the first fault, hang or unexpected result)"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'TPCShare')); sys.path.insert(0, os.path.join(ROOT, 'ttu', 'config'))
import common as C  # noqa: E402
import stagegate  # noqa: E402
TOP = '/dev/shm/dag2'; RAW = os.path.join(ROOT, 'notes', 'dag2'); BOX = TOP + '/box'; WRAP = os.path.join(C.S3, 'run.py')
NPTS, RAD = 20000, 0.03
SCENE = 'pts:%s/pts.f32:%r' % (TOP, RAD)


def wbin(stage): return '%s/words_s%d' % (BOX, stage)


def build():
    os.makedirs(BOX, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    inc = '-I' + os.path.expanduser('~/optix_sdk/include')
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', inc, '-o', BOX + '/setup3', C.S3 + '/setup3.cu', '-lcuda', '-lnvidia-ml'], check=True, env=C.ENV, capture_output=True)
    subprocess.run(['nvcc', '-O2', '-arch=sm_89', '-ptx', inc, '-o', BOX + '/setup3_dev.ptx', C.S3 + '/setup3_aabb_dev.cu'], check=True, env=C.ENV, capture_output=True)
    sys.path.insert(0, os.path.join(ROOT, 'ttu', 'bench', 'Trav_sem'))
    import importlib.util
    sp = importlib.util.spec_from_file_location('tsem', os.path.join(ROOT, 'ttu', 'bench', 'Trav_sem', 'run.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    open(BOX + '/words.txt', 'w').write(' '.join(T.words_of('none')) + '\n')
    for stage in (0, 1):
        out = wbin(stage)
        p = subprocess.run([C.VENV, C.S3 + '/build_patch.py', '--stage', str(stage), '--bin', BOX + '/setup3', '--out', out], capture_output=True, text=True, env=C.ENV)
        if p.returncode: sys.exit(out + '\n' + p.stdout[-2000:] + p.stderr[-2000:])
        c = subprocess.run([C.VENV, C.S3 + '/check_seq.py', out], capture_output=True, text=True, env=C.ENV)
        if c.returncode or 'ALL PASS' not in c.stdout.strip().splitlines()[-1]: sys.exit('check_seq FAILED %s\n%s' % (out, c.stdout[-3000:]))
        print('words stage', stage, 'check_seq ALL PASS', open(out + '.checked').read().strip()[:16], flush=True)
    np.random.default_rng(7).random((NPTS, 3)).astype('<f4').tofile(TOP + '/pts.f32')


def sargs(extra): return ['--scene', SCENE, '--aabb', '--warps', '1'] + list(extra)


def s0run(rayfile, tag, extra):
    """stage 0 run (no TTU instruction), returns the process"""
    C.idle()
    out = '%s/s0_%s_%s.json' % (RAW, tag, C.stamp())
    return subprocess.run([C.VENV, WRAP, wbin(0), 'file:' + rayfile, 'zero', out] + sargs(extra), capture_output=True, text=True, env=C.ENV, timeout=120)


def s1run(label, rayfile, poke, resume, timeout=30, dump=None):
    C.idle()
    out = '%s/%s_%s.json' % (RAW, label, C.stamp()); assert not os.path.exists(out)
    ex = ['--resume', str(resume), '--cands', '1']
    if poke != 'none': ex += ['--poke', poke] + (['--poke-allow-cycle'] if 'cycle' in os.path.basename(poke) else [])
    if dump: ex += ['--dump-gas', dump]
    env = dict(C.ENV, TTU_TIMEOUT=str(timeout))
    t = time.time()
    p = subprocess.run([C.VENV, WRAP, wbin(1), 'file:' + rayfile, 'zero', out] + sargs(ex), capture_output=True, text=True, env=env, timeout=timeout + 60)
    return p, out, time.time() - t

if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
