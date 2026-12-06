import sys,json,collections,glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
for name in ('s100','s1000','s10000','s100000'):
    T=recon.Tree(sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]); jf=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    j=json.load(open(jf)); g=int(j['gas'],16)
    depth=[0]*len(T.off)
    for n in range(1,len(T.off)): depth[n]=depth[T.par[n]]+1
    height=[0]*len(T.off)
    for n in reversed(range(len(T.off))):
        if T.par[n]>=0: height[T.par[n]]=max(height[T.par[n]],height[n]+1)
    low=collections.Counter(); cnt=collections.Counter(); curchk=collections.Counter()
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]
        for i in range(0,len(w),13):
            a=w[i:i+13]; nent=[]
            for k in (5,7,9,11):
                lo,hi=a[k],a[k+1]
                if (hi>>16)&0xff==0x48:
                    off=((lo<<7)-(g&((1<<39)-1)))%(1<<39); n=T.idx.get(off); nent.append((n,hi))
            for pos,(n,hi) in enumerate(nent):
                low[(hi&0x3ff,'depth',depth[n],'height',height[n])]+=1
                if pos==0: cnt[(len(nent),hi>>24)]+=1
            if a[0] and nent:
                # cursor vs the cand's slot when the entry node is the cand's node
                cand=recon.decode_session(T,a,g,T_pt:=np.zeros(3,np.float32))[0] if False else None
    print(name,'(count of node entries, top byte of first entry):',dict(cnt))
    print('   low10 by depth/height:',dict(sorted(low.items(),key=str)))
