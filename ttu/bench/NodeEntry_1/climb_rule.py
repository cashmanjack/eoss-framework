import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
tab=collections.Counter(); ex=[]
for name in ('s100','s1000','s10000','s100000'):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16); rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3].astype(np.float32); A=[w[i:i+13] for i in range(0,len(w),13)]
        snaps=[]; st=[('n',0)]
        while st:
            k,v=st.pop()
            if k=='l': snaps.append((v,sum(1 for kk,_ in st if kk=='n'))); continue
            for (s,kind,t,lid) in reversed(T.hits(v,p)): st.append(('n',t) if kind=='n' else ('l',lid))
        D=[recon.decode_session(T,a,g,p) for a in A]; Sw=[d[0] for d in D if d[0] is not None]
        if Sw!=[s for s,_ in snaps]: continue
        for a,d,(L,wn) in zip([a for a in A if a[0]],[d for d in D if d[0] is not None],snaps):
            ents=d[2]
            if not ents and not d[1]: continue
            first=next(int(a[k+1]) for k in (5,7,9,11) if a[k] or a[k+1]); cl=first>>31
            fresh=all(c==16 for n,c in ents)
            tab[('all fresh' if fresh else 'has cursor entry', 'W==len(entries)' if wn==len(ents) else ('W<len' if wn<len(ents) else 'W>len'), 'climb=%d'%cl)]+=1
for k in sorted(tab): print(k,tab[k])
