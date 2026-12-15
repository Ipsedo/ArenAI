"""Flank turn under train rules: the probe twin of game-match/scripts/flank_turn.py.

Usage: flank_turn_probe.py <name>=<probe decisions csv> ...   (~1 s per export)

Rows: step >= 10, nearest enemy off the gun by >= 45 deg, < 60 m / 60-150 m. The command is the
joystick of the mean action, tanh(mu_canon_x)^3 (cubic aim response, b38d906d onwards); toward = it
reduces |yaw|. Mean +- se over episodes. save_0 is the null control (no command).
"""
import sys, numpy as np, pandas as pd
def se(x): x=np.asarray(x,float); return x.mean(), x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
rows={}
for a in sys.argv[1:]:
    name,p=a.split("=")
    d=pd.read_csv(p,sep=";",usecols=["episode","step","tank","distance","yaw","mu_canon_x","act_canon_x","shells"])
    d=d[d.step>=10].sort_values(["episode","tank","step"]).reset_index(drop=True)
    d["ay"]=d.yaw.abs(); d["toward"]=-np.tanh(d.mu_canon_x)**3*np.sign(d.yaw)
    R={}
    for lab,m in (("<60m flank>=45",(d.distance<60)&(d.ay>=45)),("60-150m flank>=45",(d.distance>=60)&(d.distance<150)&(d.ay>=45))):
        g=d[m]
        R[f"{lab} | n"]=len(g)
        for k,f in (("cmd toward",lambda x:(x.toward>0.05).mean()),("cmd away",lambda x:(x.toward<-0.05).mean()),("mean cmd toward (deg/decision)",lambda x:18*x.toward.mean())):
            v=se([f(x) for _,x in g.groupby("episode") if len(x)>=20]); R[f"{lab} | {k}"]=f"{v[0]:.3f}±{v[1]:.3f}"
        res=[]
        for (e,t),x in d.groupby(["episode","tank"]):
            c=m[x.index].to_numpy(); st=x.step.to_numpy(); ay=x.ay.to_numpy()
            start=np.flatnonzero(c&~np.r_[False,c[:-1]]); last=-1e9
            for i in start:
                if st[i]-last<100: continue
                last=st[i]; j=np.searchsorted(st,st[i]+100)
                if j>=len(st): continue
                res.append((ay[i:j]<10).any())
        R[f"{lab} | gun <10deg within 10 s (n)"]=f"{np.mean(res):.3f} ({len(res)})" if res else "nan"
    rows[name]=R
print(pd.DataFrame(rows).to_string())
