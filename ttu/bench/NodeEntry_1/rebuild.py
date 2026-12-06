"""F524 decode (list + node entries with cursor + parent climb, climb flag = bit 31 of first pending word) against the leaves the unit returned next, with a SAME PROCESS GAS dump.
    rebuild.py SET GAS JSON [--show N]"""
import sys,json
sys.path.insert(0,'../WalkRec_1')
import numpy as np, recon
name,gasf,jf=sys.argv[1:4]; show=int(sys.argv[sys.argv.index('--show')+1]) if '--show' in sys.argv else 0
T=recon.Tree(gasf); j=json.load(open(jf)); g=int(j['gas'],16); ci=int(jf.split('_c')[-1].split('_')[0])
rays=np.fromfile({'uni':'/dev/shm/sessx/pool.rays'}.get(name,'/dev/shm/walkrec/%s.rays'%name),'<f4').reshape(-1,8)
res=[]
for lane in range(32):
    w=j['cands'][0]['lanes'][lane]; p=rays[ci*32+lane,:3].astype(np.float32); A=[w[i:i+13] for i in range(0,len(w),13)]
    Sc,Nc=T.walk(p); D=[recon.decode_session(T,a,g,p) for a in A]
    Sw=[d[0] for d in D if d[0] is not None]
    res.append(dict(q=lane,sess=len(A),Sw=Sw,Sc=Sc,Nc=Nc,D=D,pt=p,bad=sum(1 for s in Sw if isinstance(s,tuple))+sum(1 for d in D for n,c in d[2] if isinstance(n,tuple)),p=p))
C=recon.analyze(T,res)
keep=['queries','sessions','cat_exact','cat_extras_only','cat_missing_only','cat_other','named_entries','named_in_own_cpu_walk','state_sessions','state_list_ok','state_climb_ok','state_rays_ok','items_sessions','items_prefix_ok','bad_words','dead_end_nodes','nodes_cpu','exact_state_rays_ok','extra_slots','extra_outside','extra_inside']
out={k:C.get(k,0) for k in keep}; print(name,'chunk',ci,out)
if '--json' in sys.argv: print('JSON',json.dumps(out))
if show:
    n=0
    for r in res:
        for k,d in enumerate(r['D']):
            truth=r['Sw'][k+1:] if d[0] is not None else []
            if recon.remaining(T,d,r['pt'],'climb')!=truth and n<show:
                n+=1; cn=T.slot_node[d[0]] if isinstance(d[0],int) else None
                print('MISS q',r['q'],'sess',k,'cand',d[0],'node',cn,'entries',d[2],'list',d[1],'climb',d[3],'truth',truth,'got',recon.remaining(T,d,r['pt'],'climb'))
