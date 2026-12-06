"""F534 on OptiX trees with a same-process dump: climb bit (bit 31 of the first pending word) against the number of waiting NODES in the exact CPU walk's stack when each candidate is returned.
Only queries whose leaf sequence equals the exact CPU walk."""
import sys,json,collections
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
def run(name,gasf,jf,tab,tab2):
    T=recon.Tree(gasf); j=json.load(open(jf)); g=int(j['gas'],16); ci=int(jf.split('_c')[-1].split('_')[0])
    rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[ci*32+lane,:3].astype(np.float32); A=[w[i:i+13] for i in range(0,len(w),13)]
        # CPU walk with stack snapshots at each leaf emission
        snaps=[]; st=[('n',0)]
        while st:
            k,v=st.pop()
            if k=='l': snaps.append((v,sum(1 for kk,_ in st if kk=='n'),sum(1 for kk,_ in st if kk=='l'))); continue
            for (s,kind,t,lid) in reversed(T.hits(v,p)): st.append(('n',t) if kind=='n' else ('l',lid))
        D=[recon.decode_session(T,a,g,p) for a in A]; Sw=[d[0] for d in D if d[0] is not None]
        if Sw!=[s for s,_,_ in snaps]: continue
        for a,(L,wn,wl),d in zip([a for a in A if a[0]],snaps,[d for d in D if d[0] is not None]):
            first=next(((int(a[k+1])) for k in (5,7,9,11) if a[k] or a[k+1]),0); cl=first>>31
            tab[(min(wn,6),min(wl,6),cl)]+=1
            tab2[(wn>3,cl)]+=1
tab=collections.Counter(); tab2=collections.Counter()
import glob
for name in ('s100','s1000','s10000','s100000'):
    run(name,sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1],sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1],tab,tab2)
print('waiting nodes (6 = 6 or more), climb bit: count'); 
for k in sorted(tab): print(k,tab[k])
print('waiting > 3 vs climb bit',dict(tab2))
