"""NVML sampler for Energy_2: a thread reads the SM clock, board power and utilization of one GPU every 10 ms (same library as nvidia-smi) with time.monotonic()
(CLOCK_MONOTONIC, the clock the hosts' windows use). energy(t0, t1) interpolates the counter (not used: see energy())."""
import bisect, ctypes as C, os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'config'))
import gpucfg


class Sampler:
    def __init__(self, period=0.01, poll_energy=False, poll_util=True):
        self.poll_energy, self.poll_util = poll_energy, poll_util
        self.nv = C.CDLL('libnvidia-ml.so.1'); self.nv.nvmlInit_v2(); self.h = C.c_void_p()
        if self.nv.nvmlDeviceGetHandleByIndex_v2(int(os.environ.get('TTU_GPU', '1')), C.byref(self.h)): raise SystemExit('NVML handle')   # GPU 1 (same order as nvidia-smi); gpucfg alone would pick GPU 0 here
        self.period, self.t, self.e, self.p, self.c, self.u = period, [], [], [], [], []; self.stop = False; self.th = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop:
            e, p, c, u = C.c_ulonglong(), C.c_uint(), C.c_uint(), C.c_uint()
            t = time.monotonic()
            if self.poll_energy: self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h, C.byref(e))
            self.nv.nvmlDeviceGetPowerUsage(self.h, C.byref(p)); self.nv.nvmlDeviceGetClockInfo(self.h, 1, C.byref(c))
            class Ut(C.Structure): _fields_ = [('g', C.c_uint), ('m', C.c_uint)]
            ut = Ut()
            if self.poll_util: self.nv.nvmlDeviceGetUtilizationRates(self.h, C.byref(ut))
            self.t.append(t); self.e.append(e.value); self.p.append(p.value / 1000.0); self.c.append(c.value); self.u.append(ut.g)
            time.sleep(self.period)

    def __enter__(self): self.th.start(); time.sleep(0.2); return self
    def __exit__(self, *a): self.stop = True; self.th.join()

    def energy(self, t0, t1):
        """mJ between t0 and t1 = the integral of the instantaneous power samples (NVML power usage every 10 ms). The total energy counter is NOT polled: polling it at 100 Hz made it
        read 80 W where the same process read 275 W without polling (2026-12-06); the hosts' own start and end reads (setup3 --energy) are unaffected by this sampler."""
        i0, i1 = bisect.bisect_left(self.t, t0), bisect.bisect_right(self.t, t1)
        if i1 - i0 < 3: return None
        return sum(0.5 * (self.p[k] + self.p[k + 1]) * (self.t[k + 1] - self.t[k]) for k in range(i0, i1 - 1)) * 1000 * (t1 - t0) / (self.t[i1 - 1] - self.t[i0])

    def window(self, t0, t1):
        i0, i1 = bisect.bisect_left(self.t, t0), bisect.bisect_right(self.t, t1)
        return self.c[i0:i1], self.p[i0:i1], self.u[i0:i1]


def idle(sec=4.0):
    """mean of the instantaneous power samples over sec seconds with nothing running (the energy counter does not agree with the power reading at idle: 6 W against 26 to 29 W, 2026-12-06)."""
    with Sampler() as s:
        t = time.monotonic()
        while time.monotonic() - t < 60 and (not s.p or s.p[-1] > 40): time.sleep(0.5)   # settle: the board stays at 70 to 80 W for a while after a load
        n0 = len(s.p); time.sleep(sec); s.p = s.p[n0:]
        k = len(s.p); return sum(s.p[k // 4:]) / (k - k // 4)
