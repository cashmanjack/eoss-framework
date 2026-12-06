import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
tab=collections.Counter()
for name in ('s100','s1000','s10000','s100000'):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16); rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    slot_of={lid:(n,s) for (n,s),lid in T.lid.items()}
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3].astype(np.float32)
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            if d[0] is None or isinstance(d[0],tuple): continue
            last=d[1][-1] if d[1] else d[0]
            if not isinstance(last,int): continue
            ln,ls=slot_of[last]; path={}; n=ln; s=ls
            while n>=0: path[n]=s; s=T.pslot[n]; n=T.par[n]
            for (n,cur) in d[2]:
                if isinstance(n,tuple): continue
                if cur==16: tab['fresh (16)']+=1; continue
                if n in path: tab['cursor == slot of last returned item on the path' if path[n]==cur else 'cursor != path slot']+=1
                else: tab['entry node not on the path']+=1
print(dict(tab))
