import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
shown=0; tab=collections.Counter()
for name in ('s1000',):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16); rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    slot_of={lid:(n,s) for (n,s),lid in T.lid.items()}
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3].astype(np.float32); A=[w[i:i+13] for i in range(0,len(w),13)]
        Sc,Nc=T.walk(p)
        for a in A:
            d=recon.decode_session(T,a,g,p)
            if d[0] is None or isinstance(d[0],tuple): continue
            first=next((int(a[k+1]) for k in (5,7,9,11) if a[k] or a[k+1]),0); cl=first>>31
            n,s=slot_of[d[0]]
            # later hit slots (exact) at each ancestor level incl own node after the slot
            lat=[]; pn,ps=n,s
            while pn>=0:
                lat.append([(sl,kind) for (sl,kind,t,lid) in T.hits(pn,p) if sl>ps]); ps=T.pslot[pn]; pn=T.par[pn]
            nl=sum(len(x) for x in lat)
            tab[('later exact hits',min(nl,3),'climb',cl)]+=1
            if cl==0 and shown<4 : shown+=1; print('CLIMB0 q',lane,'cand',d[0],'node',n,'slot',s,'list',d[1],'entries',d[2],'later hits per level',lat, 'words',[hex(first)])
for k in sorted(tab): print(k,tab[k])
