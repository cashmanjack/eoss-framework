"""rounds.py build | run. Task 2: the original with the fix, per round. Two extra builds from /var/tmp/cashman3_tk/tkorig_build/fix:
lt = a timer around the launch alone (printed per round); pc = after each round the host reads the whole buffer and prints active queries and the intersection
program calls of the queries that were active (counter already in the program's buffer). pc perturbs timing (managed memory): only its counts are used."""
import json, os, re, shutil, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util
sp = importlib.util.spec_from_file_location('orig1', HERE + '/run.py'); O = importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
R, B, D, OUT = O.R, O.B, O.D, O.OUT
HOME = os.path.expanduser('~'); TS = time.strftime('%Y%m%dT%H%M%S')
LAUNCH = '    owlLaunch2D(rayGen, fbSize.x, fbSize.y, lp);\n    cudaDeviceSynchronize();\n'


def build():
    env = dict(os.environ); env['PATH'] = HOME + '/opt/cuda-12.8/bin:' + env['PATH']; env['CUDACXX'] = HOME + '/opt/cuda-12.8/bin/nvcc'
    for name in ('lt', 'pc'):
        T = D + '/' + name
        shutil.copytree(D + '/fix/src', T + '/src')
        p = T + '/src/samples/s01-trueknn/hostCode.cpp'; s = open(p).read()
        assert s.count(LAUNCH) == 1
        if name == 'lt':
            s = s.replace(LAUNCH, '    auto l0_ = std::chrono::steady_clock::now();\n' + LAUNCH + '    printf("LAUNCH %d %.4f\\n", numRounds, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0_).count());\n')
        else:
            s = s.replace(LAUNCH, LAUNCH + '''    {
      static std::vector<long long> prev_; static std::vector<char> act_;
      if (prev_.empty()) { prev_.assign(Spheres.size(), 0); act_.assign(Spheres.size(), 1); }
      const Neigh *b_ = (const Neigh *)owlBufferGetPointer(frameBuffer, 0);
      std::vector<long long> c_; long long left_ = 0;
      for (size_t j = 0; j < Spheres.size(); j++) {
        const long long n_ = b_[j * knn].intersections;
        if (act_[j]) c_.push_back(n_ - prev_[j]);
        prev_[j] = n_;
      }
      long long sum_ = 0; for (auto x_ : c_) sum_ += x_;
      std::sort(c_.begin(), c_.end());
      for (size_t j = 0; j < Spheres.size(); j++) { act_[j] = b_[j * knn].numNeighbors > 0; left_ += act_[j]; }
      printf("COUNT %d radius %.9g active %zu left %lld calls_sum %lld calls_median %lld calls_max %lld\\n", numRounds, radius, c_.size(), left_, sum_, c_[c_.size() / 2], c_.back());
      if (getenv("STILL") && numRounds == 20) { FILE *s_ = fopen(getenv("STILL"), "wbx"); fwrite(act_.data(), 1, act_.size(), s_); fclose(s_); }
    }
''')
        open(p, 'w').write(s)
        cm = ['cmake', '-S', T + '/src', '-B', T + '/build', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DCMAKE_CXX_COMPILER=' + HOME + '/thirdparty/div1/cxx.sh',
              '-DOptiX_INSTALL_DIR=' + HOME + '/optix_sdk', '-DOptiX_ROOT_DIR=' + HOME + '/optix_sdk']
        for cmd, log in ((cm, 'cmake.log'), (['make', '-C', T + '/build', '-j16', 'sample01-trueknn'], 'make.log')):
            with open(T + '/' + log, 'x') as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
        exe = subprocess.run(['find', T + '/build', '-name', 'sample01-trueknn', '-type', 'f'], capture_output=True, text=True, check=True).stdout.split()
        shutil.copy(exe[0], D + '/bin/' + name)
        print('built', name)


def proc(build, tag, k, extra={}):
    path, r0 = R.DATA['porto1m']; tf = '%s/t_%s_%s' % (D, tag, TS)
    p = B.run([D + '/bin/' + build, path, '1000000', '3', r0, str(k), tf], D, B.env(extra=extra), 30)
    with open('%s/%s_%s.log' % (OUT, tag, TS), 'x') as f:
        f.write(p['stdout'] + p['stderr'])
    if p['rc'] != 0:
        sys.exit('STOP %s rc %d %s' % (tag, p['rc'], p['stderr'][-1500:]))
    os.remove(tf)
    return p['stdout']


def run():
    res = {}
    P = R.points(R.DATA['porto1m'][0])
    for k in (5, 50):
        still = '%s/still_k%d_%s.bin' % (D, k, TS)
        o = proc('pc', 'rounds_pc_k%d' % k, k, {'STILL': still})
        counts = [dict(zip(['round'] + l.split()[2::2], map(float, [l.split()[1]] + l.split()[3::2]))) for l in o.splitlines() if l.startswith('COUNT ')]
        lt = []
        for i in range(3):
            o = proc('lt', 'rounds_lt_k%d_p%d' % (k, i), k)
            lt.append([float(l.split()[2]) for l in o.splitlines() if l.startswith('LAUNCH ')])
        lt = np.median(np.array(lt), 0)
        whole = {}
        for build in ('orig', 'fix'):   # the program's own per round times, from the 5 clean timing processes of run.py time
            import glob
            v = [[float(x) for x in re.findall(r'Round: \d+ Time: (\S+) seconds', open(f).read())] for f in sorted(glob.glob('%s/time_porto1m_k%d_%s_p*.log' % (OUT, k, build)))]
            assert len(v) == 5
            whole[build] = [1000 * float(x) for x in np.median(np.array(v), 0)]
        ids = np.flatnonzero(np.fromfile(still, np.uint8)); os.remove(still)
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(P).query(P[ids], k + 1)
        r20 = float(np.float32(R.DATA['porto1m'][1]) * 2 ** 19)
        # points inside the round 21 box (half width 2 r20) around each active query
        inbox = [int((np.abs(P[:, :2] - P[i, :2]) <= 2 * r20).all(1).sum()) for i in ids]
        warps = len(set(int(i) // 32 for i in ids))
        res[k] = dict(counts=counts, launch_ms=[float(x) for x in lt], round_ms=whole, active21=len(ids), warps21=warps, true_kth_beyond_r20=int((dd[:, k] > r20).sum()),
                      true_kth_min_med_max=[float(dd[:, k].min()), float(np.median(dd[:, k])), float(dd[:, k].max())], box_points_min_med_max=[min(inbox), float(np.median(inbox)), max(inbox)] if inbox else None)
        print('K', k, 'active in round 21', len(ids), 'warps', warps, 'true kth beyond r20', res[k]['true_kth_beyond_r20'], 'box points', res[k]['box_points_min_med_max'])
        for c, l, a, b in zip(counts, lt, whole['orig'] + [0] * 9, whole['fix']):
            print('  round %2d radius %.3g active %7d calls/query mean %10.0f median %8d | launch %8.2f ms | round time orig %8.2f fix %8.2f' % (c['round'], c['radius'], c['active'], c['calls_sum'] / c['active'], c['calls_median'], l, a, b))
    with open('%s/rounds_%s.json' % (OUT, TS), 'x') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    dict(build=build, run=run)[sys.argv[1]]()
