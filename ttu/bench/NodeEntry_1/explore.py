import sys, json, glob, struct
sys.path.insert(0,'..'+'/WalkRec_1')
import numpy as np, recon
T = recon.Tree('/dev/shm/walkrec/gas_s1000.bin')
print('nodes', len(T.off))
# fan-out profile
for n in range(min(len(T.off),12)):
    print(n, 'par',T.par[n],'pslot',T.pslot[n],[(s,k,t) for (s,k,t,*_) in T.slots[n]])
fs=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/walkrec/s1000/c0*.json'))
j=json.load(open(fs[0])); g=int(j['gas'],16)
rays=np.fromfile('/dev/shm/walkrec/s1000.rays','<f4').reshape(-1,8)
for lane in range(3):
    w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3]
    Sc,Nc=T.walk(p); print('lane',lane,'cpu nodes',Nc,'leaves',Sc)
    for i in range(0,len(w),13):
        a=w[i:i+13]; print([hex(x) for x in a[:3]], ' '.join('%08x:%08x'%(a[k],a[k+1]) for k in (5,7,9,11)))
        d=recon.decode_session(T,a,g,p); print('   cand',d[0],'leaves',d[1],'nodes',d[2],'climb',d[3])
