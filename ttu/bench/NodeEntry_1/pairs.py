import sys,json,glob,struct,collections
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
T=recon.Tree('/dev/shm/walkrec/gas_s1000.bin'); root=T.off[0]
mem=lambda n:(T.off[n]-root)//128
def pend_nodes(c,p):
    """pending internal nodes (visit order) after the current leaf's node c: later hit sibling nodes up the chain"""
    out=[]; n=c
    while T.par[n]>=0:
        par=T.par[n]; ps=T.pslot[n]
        for (s,kind,t,lid) in T.hits(par,p):
            if s>ps and kind=='n': out.append(t)
        n=par
    return out
fs=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/walkrec/s1000/c0*.json'))
rays=np.fromfile('/dev/shm/walkrec/s1000.rays','<f4').reshape(-1,8)
pairs=collections.Counter(); n_ok=n_tot=0
for ci,f in enumerate(fs):
    j=json.load(open(f)); g=int(j['gas'],16)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[ci*32+lane,:3]
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            if d[0] is None or isinstance(d[0],tuple): continue
            cn=T.slot_node[d[0]]
            ents=[(n,c) for n,c in d[2] if not isinstance(n,tuple)]
            if not ents or any(c!=16 for n,c in ents): continue
            P=pend_nodes(cn,p)[:len(ents)]
            n_tot+=1; n_ok+= [n for n,c in ents]==P
            if len(P)==len(ents):
                for (e,_),x in zip(ents,P): pairs[(x,e)]+=1
print('sessions with all-fresh entries',n_tot,'equal to CPU pending',n_ok)
for (x,e),c in sorted(pairs.items(),key=lambda t:t[0]):
    print('expected node mem %3d (par mem %3d slot %2d, blockbase of par %3d)  entry mem %3d (par %3d slot %2d)  x%d %s'%(mem(x),mem(T.par[x]),T.pslot[x],mem(T.par[x])+struct.unpack_from('<i',T.g,T.off[T.par[x]]+0x1c)[0],mem(e),mem(T.par[e]),T.pslot[e],c,'' if x==e else '<<'))
