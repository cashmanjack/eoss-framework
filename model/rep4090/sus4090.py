"""Triton's Sus_1 driver, rates arm only, on a 128 SM GPU: block 64 (not 71) lands on SM 1; own output directories. usage: python3 sus4090.py RAWDIR"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'ttu', 'bench', 'TPCShare'))
sp = importlib.util.spec_from_file_location('sus', os.path.join(HERE, '..', '..', 'ttu', 'bench', 'Sus_1', 'run.py')); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
S.G, S.BLOCK_OF_SM, S.TOP, S.RAW = 65, {0: 0, 1: 64, 2: 1}, '/dev/shm/c3sus', sys.argv[1]
os.makedirs(S.RAW, exist_ok=True)
S.build()
for w in (20,):
    S.run('s0_par_w%d' % w, S.PAR, 0.0, '0,1', w, stage=0, repeat=2)
    S.run('s0_soup', S.SOUP, 1.0, '0,2', w, stage=0, repeat=2)
print('stage 0 ok', flush=True)
for scene, s in ((S.PAR, 0.0), (S.SOUP, 0.0), (S.SOUP, 1.0)):
    r = S.run('first_%s_%g' % (scene.replace(':', ''), s), scene, s, '0,0', repeat=1); print(scene, s, 'ok: hit %.2f, %.2f ms' % (r['hit'], r['ms']), flush=True)
S.go('rep', ['rates'])
