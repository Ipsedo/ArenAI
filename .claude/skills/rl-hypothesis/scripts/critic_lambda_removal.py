"""Removal test of 'critic targets with their own lambda_V': approximate the critic that would fit
lambda_V targets as V' = V + E[G^lambda_V - V | reserve, time bin] (cross-fitted on the other half
of the episodes), then recompute the trigger's GAE(0.95) advantage on V' and read the armed fire gap
E[A|fired] - E[A|held] by angle. Observational: the reserve also tracks the tank's situation."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
save=Path(sys.argv[1]); GAMMA=0.998
sd=float(dict(torch.jit.load(str(save/"return_scaler.pt")).named_buffers())["var"])**0.5
def gae(r,v,cut,lam):
    n=len(r); out=np.empty(n); acc=0.0
    for t in range(n-1,-1,-1):
        vn=0.0 if (cut[t] or t==n-1) else v[t+1]
        acc=r[t]+GAMMA*vn-v[t]+GAMMA*lam*(0.0 if cut[t] else acc); out[t]=acc
    return out
rows=[]
for j,path in enumerate(sys.argv[2:]):
    path=Path(path); stem=path.parent/path.stem
    p=pd.read_csv(path,sep=";",usecols=["episode","step","tank","shells","can_fire","fire","best_angle","value"])
    w=pd.read_csv(f"{stem}_rewards.csv",sep=";",usecols=["episode","step","tank","reward","done","truncated"])
    d=p.merge(w,on=["episode","step","tank"]).sort_values(["episode","tank","step"]); d["episode"]+=1000*j
    for _,g in d.groupby(["episode","tank"]):
        dead=g.done.to_numpy()>0; g=g.iloc[:(int(np.argmax(dead)) if dead.any() else len(g)-1)+1].copy()
        g["cut"]=(g.done.to_numpy()>0)|(g.truncated.to_numpy()>0); rows.append(g)
d=pd.concat(rows,ignore_index=True)
d["n"]=(d.shells*30).round().clip(upper=16).astype(int)
d["tb"]=np.minimum(d.step//30,10)
eps=sorted(d.episode.unique()); half={e:i%2 for i,e in enumerate(eps)}; d["half"]=d.episode.map(half)
def per_tank(fn):
    out=[]
    for _,g in d.groupby(["episode","tank"],sort=False):
        out.append(pd.Series(fn(g),index=g.index))
    return pd.concat(out)

for lamV in [0.95,0.99,0.995,1.0]:
    res=per_tank(lambda g:(gae(g.reward.to_numpy()/sd,g.value.to_numpy(),g.cut.to_numpy(),lamV)))
    d["res"]=res
    corr=np.zeros(len(d))
    for h in [0,1]:
        m=d[d.half!=h].groupby(["n","tb"]).res.mean()
        idx=d.half==h
        corr[idx.to_numpy()]=[m.get((a,b),0.0) for a,b in zip(d.n[idx],d.tb[idx])]
    d["v2"]=d.value+corr
    A=per_tank(lambda g:gae(g.reward.to_numpy()/sd,g.v2.to_numpy(),g.cut.to_numpy(),0.95))*sd
    d["A"]=A
    arm=d[d.can_fire>0.5]; cells=[]
    for lab,sel in [("<5",arm.best_angle<5),("5-20",(arm.best_angle>=5)&(arm.best_angle<20)),(">=20",arm.best_angle>=20)]:
        x=arm[sel]; tk=x.groupby(["episode","tank"]).apply(lambda g:g[g.fire>0.5].A.mean()-g[g.fire<0.5].A.mean(),include_groups=False).dropna()
        cells.append(f"{lab}: {x[x.fire>0.5].A.mean()-x[x.fire<0.5].A.mean():+.3f}±{tk.std()/np.sqrt(len(tk)):.3f}")
    slope=np.polyfit(d.n[(d.n>=1)&(d.n<=10)&(d.step<100)],(d.v2*sd)[(d.n>=1)&(d.n<=10)&(d.step<100)],1)[0]
    print(f"  critic fitted on lambda_V {lamV}: critic reserve slope 0-10 s {slope:+.3f}/shell | actor GAE 0.95 fire gap "+"  ".join(cells))
