import sys, json, glob
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
T = recon.Tree('/dev/shm/walkrec/gas_s1000.bin')
fs=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/walkrec/s1000/c0*.json'))
rays=np.fromfile('/dev/shm/walkrec/s1000.rays','<f4').reshape(-1,8)
shown=0
for ci,f in enumerate(fs):
    j=json.load(open(f)); g=int(j['gas'],16)
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[ci*32+lane,:3]
        Sc,Nc=T.walk(p); S=set(Nc)
        bad=False
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            if any(n not in S for n,c in d[2]): bad=True
        if not bad or shown>=3: continue
        shown+=1
        print('=== query',ci*32+lane,'cpu nodes',Nc)
        print('    slotnode of leaves', [(l,T.slot_node[l]) for l in Sc])
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            cn = T.slot_node[d[0]] if isinstance(d[0],int) else None
            print(' cand',d[0],'in node',cn,'anc',T.ancestors(cn) if cn is not None else '', 'list',d[1],'entries',[(n,c,'par',T.par[n],'ps',T.pslot[n]) for n,c in d[2]],'clmb',d[3])
