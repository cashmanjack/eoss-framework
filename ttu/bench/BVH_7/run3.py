"""BVH_7 part 3 (predictions: model/predictions_pad_occupancy.md, committed first): bits 0 to 23 of node word +0x14 (scene win, setup3 --poke-pad).
ONE warp, GPU 1, stage 0 gate (every case) before stage 1, launches under ttu/harness/setup3/run.py (timeout -k 2 30), stops at the first fault or hang. Reuses run2.py.
    run3.py build | prep | gate | go LABEL RAYFILE EDIT|none | analyze     (/usr/bin/python3; raw results notes/bvh7, timestamped)"""
import glob, json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run2 as R, stagegate  # noqa: E402
PAT = {'p1_pad_a5': 0xA5A5A5, 'p2_pad_ff': 0xFFFFFF}
R.EDITS = {k: ('win', '--poke-pad') for k in PAT}
_old = R.edit_file
def edit_file(name, gas):
    if name not in PAT: return _old(name, gas)
    root = struct.unpack_from('<Q', gas, 0x20)[0]; old = struct.unpack_from('<I', gas, root + 0x14)[0]; assert old & 0xffffff == 0, hex(old)
    nw = (old & 0xff000000) | PAT[name]; path = '%s/pk_%s.txt' % (R.TOP, name); open(path, 'w').write('%d %d\n' % (root + 0x14, nw - (1 << 32) if nw >= 1 << 31 else nw)); return path
R.edit_file = edit_file


def gate():
    cases = []
    def case(rays, name, tag):
        pf = R.edit_file(name, R.ensure_gas('win')); out = '%s/s0_%s_%s.json' % (R.RAW, tag, R.C.stamp())
        cases.append((R.wbin(0), ['file:%s/rays_win_%s.bin' % (R.TOP, rays), 'zero', out] + R.sargs('win', (['--poke', pf, R.EDITS[name][1]] if pf else []))))
    case('set', 'none', 'p_ctl_set'); case('miss', 'none', 'p_ctl_miss')
    for e in PAT:
        for r in ('set', 'hit', 'miss'): case(r, e, e + '_' + r)
    n = stagegate.suite(R.wbin(1), cases, R.WRAP, env=R.C.ENV); print('stage 0 passed, %d cases' % n, flush=True)


def analyze():
    newest = lambda label: sorted(glob.glob('%s/%s_2*.json' % (R.RAW, label)))[-1]
    P = json.load(open(R.TOP + '/pred.json'))['win']['none']
    for rays, ctl in (('set', 'p_ctl_set'), ('hit', 'p_ctl_hit'), ('miss', 'p_ctl_miss')):
        c = json.load(open(newest(ctl)))['out']
        for e in PAT:
            j = json.load(open(newest('%s_%s' % (e, rays)))); o = j['out']
            RES = (32, 33, 44, 45)   # result words; the other words of the lane block hold per process leftovers (a control differs from another control there)
            diff = [i for i in range(32) if any(o[i][k] != c[i][k] for k in RES)]; full = [i for i in range(32) if o[i] != c[i]]
            L = R.lanes(j); bad = 0
            if rays == 'set':
                for i in range(32):
                    got = L[i] is not None
                    if P[i]['hit'] != got or (got and (abs(L[i]['t'] - P[i]['t']) / P[i]['t'] > 1e-5 or max(abs(L[i]['u'] - P[i]['uv'][0]), abs(L[i]['v'] - P[i]['uv'][1])) > 1e-5)): bad += 1
            print('%-10s %-5s hits %2d | lanes whose result words 32 33 44 45 differ from the control: %d %s | lanes whose whole out differs: %d | differing from CPU prediction: %s' % (e, rays, sum(x is not None for x in L), len(diff), diff[:8], len(full), bad if rays == 'set' else 'n/a'))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'build': R.build()
    elif a == 'prep': R.prep()
    elif a == 'gate': gate()
    elif a == 'go': R.go(sys.argv[2], 'win', sys.argv[3], sys.argv[4])
    elif a == 'analyze': analyze()
