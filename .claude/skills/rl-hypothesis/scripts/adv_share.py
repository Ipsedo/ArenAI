import sys, numpy as np, pandas as pd
p=pd.read_csv(sys.argv[1],sep=";",usecols=["episode","step","tank","aim_p","value","p_zoom"])
r=pd.read_csv(sys.argv[2],sep=";")
d=p.merge(r,on=["episode","step","tank"],how="inner").sort_values(["episode","tank","step"])
g,lam,c=0.998,0.95,100.0
G,V,F,R,ends=[],[],[],[],[]
for _,t in d.groupby(["episode","tank"]):
    P=t.aim_p.values; v=t.value.values; rw=t.reward.values; n=len(P)
    if n<3: continue
    alive=np.ones(n); alive[-1]=0
    Pn=np.append(P[1:],0)
    F.append(g*Pn*alive-P)
    ret=np.zeros(n); acc=0
    for i in range(n-1,-1,-1): acc=rw[i]+g*acc; ret[i]=acc
    G.append(ret); V.append(v); R.append(rw)
G=np.concatenate(G); Vn=np.concatenate(V)
sig=np.dot(G,Vn)/np.dot(Vn,Vn)  # raw return per normalised value unit
print(f"rows {len(G)}  steps/rollout seg ok; fitted sigma_R={sig:.4f}  corr(G,V)={np.corrcoef(G,Vn)[0,1]:.3f}")
EA,FS=[],[]
for P,v,rw,f in zip([None]*len(V),V,R,F):
    vr=sig*v; n=len(vr); vn=np.append(vr[1:],0)
    alive=np.ones(n); alive[-1]=0
    delta=rw+g*vn*alive-vr
    a=np.zeros(n); acc=0
    for i in range(n-1,-1,-1): acc=delta[i]+g*lam*acc*alive[i]; a[i]=acc
    EA.append(a); FS.append(c*f)
EA=np.concatenate(EA); FS=np.concatenate(FS)
ve,vf=EA.var(),FS.var(); vt=(EA+FS).var()
print(f"std event GAE (raw) {EA.std():.4f}  std c*F {FS.std():.4f}  share of Var(A) from c*F {vf/vt:.3f}  event weight after norm sqrt(ve/vt) {np.sqrt(ve/vt):.3f}  corr(EA,cF) {np.corrcoef(EA,FS)[0,1]:.3f}")
