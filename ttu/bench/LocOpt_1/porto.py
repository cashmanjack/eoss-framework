"""LocOpt_1 task 4 (part): Warp_1's checked radius search kernels on Porto, (a) F730's radius and (b) four times it. Reuses ttu/bench/Warp_1/run.py with its data, cap, rounds and folders changed.
    /usr/bin/python3 porto.py setup | time a|b VARIANT... | profile b VARIANT...        (never piped; stop at the first fault)
Raw: /dev/shm/locopt/w4/raw_a, raw_b. (b) is built in /dev/shm/locopt/w4 with cap 4096 and 4,000 session rounds; (a) reuses the builds of /dev/shm/warp1."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sp = importlib.util.spec_from_file_location('w1run', ROOT + '/ttu/bench/Warp_1/run.py'); W = importlib.util.module_from_spec(sp); sys.modules['w1run'] = W; sp.loader.exec_module(W)
R0 = 4.290468041290296e-06


def use(which):
    if which == 'b':
        W.TOP = '/dev/shm/locopt/w4'; W.CAP = 4096; W.DATA = W.DATA[:-1] + [str(4 * R0)]
        sh = W.sh
        W.sh = lambda cmd, **kw: sh([('4000' if c == '1000' and i and cmd[i - 1] == '--rounds' else c) for i, c in enumerate(cmd)], **kw)
    W.RAW = '/dev/shm/locopt/w4/raw_' + which; os.makedirs(W.RAW, exist_ok=True)


if __name__ == '__main__':
    f = sys.argv[1]
    if f == 'setup':
        use('b'); os.makedirs(W.TOP, exist_ok=True); W.setup()
    else:
        use(sys.argv[2]); {'time': W.time_, 'profile': W.profile}[f](*sys.argv[3:])
