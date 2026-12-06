import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
tab=collections.Counter()
for name in ('s100','s1000','s10000','s100000'):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16); rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3].astype(np.float32)
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            if d[0] is None or isinstance(d[0],tuple): continue
            cn=T.slot_node[d[0]]; sl=[s for (s,k,t,*_) in T.slots[cn] if k=='l' and T.lid.get((cn,s))==d[0]][0]
            # C1: later non empty slot at any ancestor level (including the leaf's own node, after its slot) 
            later=False; n=cn; ps=sl
            while n>=0:
                if any(s>ps for (s,*_) in T.slots[n]): later=True
                ps=T.pslot[n]; n=T.par[n]
            # C2: later non empty slot in strict ancestors only
            later2=False; n=T.par[cn]; ps=T.pslot[cn]
            while n>=0:
                if any(s>ps for (s,*_) in T.slots[n]): later2=True
                ps=T.pslot[n]; n=T.par[n]
            # C3: current node is root
            first=next((int(a[k+1]) for k in (5,7,9,11) if a[k] or a[k+1]),0); cl=first>>31
            tab[('C1',later,cl)]+=1; tab[('C2',later2,cl)]+=1; tab[('root',cn==0,cl)]+=1
for k in sorted(tab,key=str): print(k,tab[k])
