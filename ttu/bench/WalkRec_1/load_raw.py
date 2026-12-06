"""Build the compact words file from the raw per launch json files of capture.py (CPU only): load_raw.py SET OUT.npz [N_CHUNKS]. Takes the latest raw file of each chunk number."""
import glob, json, os, sys
import numpy as np
name, out = sys.argv[1], sys.argv[2]; nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
DS = [os.path.expanduser('~/eoss/notes/tethys/walkrec/' + name), '/dev/shm/walkrec_raw/' + name]; words, gases = [], []
for i in range(nmax):
    fs = sorted(f for D in DS for f in glob.glob('%s/c%05d_*.json' % (D, i)))
    if not fs: break
    j = json.load(open(fs[-1])); g = int(j['gas'], 16)
    for w in j['cands'][0]['lanes']: words.append(np.array(w, np.uint32)); gases.append(g)
off = np.concatenate([[0], np.cumsum([len(w) for w in words])])
if os.path.exists(out): sys.exit('exists ' + out)
np.savez_compressed(out, words=np.concatenate(words), off=off, ses=np.array([len(w) // 13 for w in words]), gas=np.array(gases, np.uint64)); print('queries', len(words))
