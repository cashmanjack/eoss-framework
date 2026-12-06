import sys,json,glob,struct,collections,hashlib
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
def load(path): return recon.Tree(path)
def stats(name, gasfile, jsonfile):
    T=load(gasfile); j=json.load(open(jsonfile)); g=int(j['gas'],16)
    rays=np.fromfile('/dev/shm/walkrec/%s.rays'%name,'<f4').reshape(-1,8)
    ci=int(jsonfile.split('_c')[-1].split('_')[0])
    ent=inw=sess=ok=0
    for lane in range(32):
        w=j['cands'][0]['lanes'][lane]; p=rays[ci*32+lane,:3]
        Sc,Nc=T.walk(p); S=set(Nc)
        for i in range(0,len(w),13):
            a=w[i:i+13]; d=recon.decode_session(T,a,g,p)
            sess+=1
            for n,c in d[2]: ent+=1; inw+= (n in S)
            if d[0] is None: continue
            # F524 rebuild of remaining leaf order
            truth=None
    return T,ent,inw,sess
for name in ('s100','s1000','s10000','s100000'):
    new=sorted(glob.glob('/dev/shm/nodeentry/same_%s_c0_*.gas'%name))[-1]
    js=sorted(glob.glob('/home/min/a/cashman3/eoss/notes/tethys/nodeentry/same_%s_c0_*.json'%name))[-1]
    old='/dev/shm/walkrec/gas_%s.bin'%name
    a=open(new,'rb').read(); b=open(old,'rb').read()
    # compare nodes ignoring absolute addresses: tree shape by structure
    Tn,e1,i1,s1=stats(name,new,js); To,e2,i2,s2=stats(name,old,js)
    same_hdr = a[:0x20]==b[:0x20]
    print(name,'size',len(a),len(b),'identical bytes',a==b,'| same process dump: entries %d in walk %d (%.1f%%) | old dump: entries %d in walk %d (%.1f%%)'%(e1,i1,100*i1/max(e1,1),e2,i2,100*i2/max(e2,1)))
