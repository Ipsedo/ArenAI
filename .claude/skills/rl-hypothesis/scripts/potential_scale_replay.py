"""Turret credit of the event reward plus the aim-potential shaping scaled by c, critic-free.

Usage: potential_scale_replay.py <probe prefix> <save folder> [potential lambdas 0,0.8,0.95] [scales 0,1,3,10,30,1e6] [event lambda, default = potential's]
Credit = sum_l (gamma lambda)^l (event + c (gamma P' - P)) / sqrt(return var); corr with z toward the nearest, < 100 m.
"""
import sys, numpy as np, pandas as pd, torch
pre, save = sys.argv[1], sys.argv[2]
LAMBDAS = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,0.8,0.95').split(',')]
EVENT_LAMBDA = float(sys.argv[5]) if len(sys.argv) > 5 else None
SCALES = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '0,1,3,10,30,1e6').split(',')]
GAMMA=0.998
var=float(dict(torch.jit.load(f"{save}/return_scaler.pt").named_buffers())["var"])
cols=["episode","step","tank","distance","yaw","mu_canon_x","sigma_canon_x","act_canon_x","shells","aim_p"]
d=pd.read_csv(pre+".csv",sep=";",usecols=cols).merge(pd.read_csv(pre+"_rewards.csv",sep=";"),on=["episode","step","tank"],how="left")
d=d.sort_values(["episode","tank","step"]).reset_index(drop=True)
nxt=d.groupby(["episode","tank"]).shift(-1)
end=((d.done>0)|(d.truncated>0)|nxt.step.isna()|(nxt.step!=d.step+1)).values
key=d.episode.values*1000+d.tank.values
def lam_sum(x,lam):
    out=np.zeros(len(x));run=0.
    for i in range(len(x)-1,-1,-1):
        if i==len(x)-1 or key[i]!=key[i+1] or end[i]: run=0.
        run=x[i]+GAMMA*lam*run; out[i]=run
    return out
corr=lambda a,b: float(np.corrcoef(a,b)[0,1])
z=(np.arctanh(d.act_canon_x.clip(-0.999999,0.999999))-d.mu_canon_x)/d.sigma_canon_x
turn=((nxt.yaw-d.yaw+180)%360)-180
live=(d.distance>0)&(nxt.distance>0)&~end
small=live&(turn.abs()<40)
toward=z*(-np.sign(corr(d.act_canon_x[small],turn[small]))*np.sign(d.yaw))
armed=live&(d.shells>0)&(z.abs()<4)
shaping=(np.where(end,0.,GAMMA*nxt.aim_p.fillna(0))-d.aim_p).values/ np.sqrt(var)
event=d.reward.fillna(0).values/np.sqrt(var)
print("var",var,"| sd per step: event",event.std(),"shaping(x1)",shaping.std())
for lam in LAMBDAS:
    E=lam_sum(event,lam if EVENT_LAMBDA is None else EVENT_LAMBDA); S=lam_sum(shaping,lam)
    print(f"potential lam {lam}, event lam {lam if EVENT_LAMBDA is None else EVENT_LAMBDA}: scale (x code 0.3) | 30-90 | 90-180")
    for c in SCALES:
        A=E+c*S
        cells=[]
        for lo,hi in ((30,90),(90,181)):
            m=(armed&(d.distance<100)&(d.yaw.abs()>=lo)&(d.yaw.abs()<hi)).values
            cells.append(f"{corr(toward[m],A[m]):+.3f} (n {m.sum()})")
        print(f"  x{c:g} | "+" | ".join(cells))
