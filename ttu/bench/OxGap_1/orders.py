"""OxGap_1 ray orders.  orders.py cam: row order (32 x 1 per warp) of the camera ray set that is stored in 8 x 4 pixel tile order.
orders.py gen: write a copy of Treelet_2's generator that also saves the primary pixel of every surviving ray (/dev/shm/oxg/src, not in git).
orders.py rung: regroup the Rungholt bounce rays by primary 8 x 4 pixel tile (8192 x 4096 image), after checking that the copy reproduced the original rays byte for byte."""
import os, sys
import numpy as np
D = '/dev/shm/oxg/data'; ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))


def new(path, a):
    with open(path, 'xb') as f: f.write(a.tobytes())


if sys.argv[1] == 'cam':
    r = np.fromfile(D + '/cam_rays.bin', np.float32).reshape(-1, 8); n = len(r); W = 1024
    px = np.arange(n); tile, lane = px // 32, px % 32
    i = (tile % (W // 8)) * 8 + lane % 8; j = (tile // (W // 8)) * 4 + lane // 8
    new(D + '/cam_rows_rays.bin', r[np.argsort(j * W + i, kind='stable')]); print('rows', n)
elif sys.argv[1] == 'gen':
    T = os.path.join(ROOT, 'ttu', 'bench', 'Treelet_2'); s = open(T + '/treelet2.cu').read()
    def sub(a, b):
        global s; assert s.count(a) == 1, a; s = s.replace(a, b)
    sub('std::mt19937 rb(seed + 4242); std::vector<Ray8> cur = r0; ', 'std::mt19937 rb(seed + 4242); std::vector<Ray8> cur = r0; std::vector<unsigned> pid(r0.size()); std::iota(pid.begin(), pid.end(), 0u); ')
    sub('std::vector<Ray8> nx; for (size_t i = 0; i < cur.size(); ++i) if (o[i].hit) nx.push_back(bounce_ray(tris[o[i].prim], cur[i], o[i].t, rb, eps));',
        'std::vector<Ray8> nx; std::vector<unsigned> npid; for (size_t i = 0; i < cur.size(); ++i) if (o[i].hit) { nx.push_back(bounce_ray(tris[o[i].prim], cur[i], o[i].t, rb, eps)); npid.push_back(pid[i]); } pid.swap(npid);')
    sub('save(tag, cur); return 0;', 'save(tag, cur); { std::vector<RefOut> o = trace_full(pp, full.h, cur); std::vector<unsigned> k; for (size_t i = 0; i < cur.size(); ++i) if (o[i].hit) k.push_back(pid[i]); k.resize(k.size() / 32 * 32); write_bin(work + "/" + tag + "_pid.bin", k); } return 0;')
    sub('#include "treelet2_params.h"', '#include "%s/treelet2_params.h"' % T)
    open('/dev/shm/oxg/src/treelet2_ids.cu', 'w').write(s)
elif sys.argv[1] == 'rung':
    a, b = open(D + '/rg_cam3x_rays.bin', 'rb').read(), open('/dev/shm/oxg/ids/rg_cam3x_rays.bin', 'rb').read(); assert a == b, 'copy did not reproduce the rays'
    r = np.frombuffer(a, np.float32).reshape(-1, 8); p = np.fromfile('/dev/shm/oxg/ids/rg_cam3x_pid.bin', np.uint32).astype(np.int64); assert len(p) == len(r) and (np.diff(p) > 0).all()
    x, y = p % 8192, p // 8192; key = ((y // 4) * (8192 // 8) + x // 8) * 32 + (y % 4) * 8 + x % 8
    o = np.argsort(key, kind='stable'); new(D + '/rg_tile_rays.bin', r[o]); new(D + '/rg_tile_ref.bin', np.fromfile(D + '/rg_cam3x_ref.bin', np.uint8).reshape(len(r), -1)[o])
    t = (key[o] // 32)[:len(o) // 32 * 32].reshape(-1, 32); print('tile order: rays %d, distinct 8 x 4 pixel tiles per warp mean %.2f (F440 order %.2f)' % (len(o), np.mean([len(np.unique(w)) for w in t[::97]]), np.mean([len(np.unique(w)) for w in (key // 32)[:len(o) // 32 * 32].reshape(-1, 32)[::97]])))
