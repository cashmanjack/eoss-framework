"""Test: climb bit (bit 31 of the first pending word) = a pending entry was dropped because the unit's stack (capacity 3) overflowed, and not yet re-found.
Models: S0 'sticky': max stack size so far > 3. S1 'live': the stack with capacity C (drop oldest when full), the drop marker stays while the stack has not been emptied past it.
Stack counts nodes + leaf slots (a) or nodes only (b). CPU only, exact walk queries."""
import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
def model(T,p,cap,count_leaves,mode):
    """-> list of climb predictions at each leaf emission (stack state right after the leaf is popped)"""
    out=[]; st=[('n',0)]; marker=False; peak=0   # st[0] is the bottom
    sticky=False
    while st:
        k,v=st.pop()
        if k=='l':
            out.append(sticky if mode=='sticky' else marker); continue
        kids=[('n',t) if kind=='n' else ('l',lid) for (s,kind,t,lid) in T.hits(v,p)]
        for it in reversed(kids): st.append(it)
        n=len([x for x in st if count_leaves or x[0]=='n'])
        if n>cap: marker=True; sticky=True
        if mode=='live' and n<=cap and not any(True for x in st): marker=False
    return out
res=collections.defaultdict(lambda:[0,0])
for name in ('s100','s1000','s10000','s100000'):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16); rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[lane,:3].astype(np.float32); A=[w[i:i+13] for i in range(0,len(w),13)]
        D=[recon.decode_session(T,a,g,p) for a in A]; Sw=[d[0] for d in D if d[0] is not None]; Sc,_=T.walk(p)
        if Sw!=Sc: continue
        act=[]
        for a in A:
            if not a[0]: continue
            first=next((int(a[k+1]) for k in (5,7,9,11) if a[k] or a[k+1]),0); act.append(first>>31)
        for cap in (3,):
          for cl in (True,False):
            for mode in ('sticky','live'):
                pr=model(T,p,cap,cl,mode)
                for x,y in zip(pr,act): r=res[(cap,'leaves+nodes' if cl else 'nodes',mode)]; r[0]+=(int(x)==y); r[1]+=1
base=[0,0]
for k,v in sorted(res.items()): print(k,'%d/%d = %.1f%%'%(v[0],v[1],100*v[0]/v[1]))

