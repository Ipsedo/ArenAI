"""Correlation of the turret action noise with the lambda-return (events, events + aim shaping).

Usage: turret_credit.py <probe prefix>...   (needs <prefix>.csv with aim_p and <prefix>_rewards.csv)
z = (atanh(act_canon_x) - mu) / sigma, read along the sweep (sign of mu) and toward the nearest enemy;
A = sum_l (gamma lambda)^l r_{t+l} within the life, critic-free. Noise floor of a cell: 1 / sqrt(n).
"""
import sys, numpy as np, pandas as pd
g, lam, H = 0.998, 0.95, 60
def corr(a,b):
    return np.corrcoef(a,b)[0,1] if len(a)>30 else np.nan
for prefix in sys.argv[1:]:
    d=pd.read_csv(prefix+'.csv',sep=';'); r=pd.read_csv(prefix+'_rewards.csv',sep=';')
    d=d.merge(r,on=['episode','step','tank'],how='left').sort_values(['episode','tank','step']).reset_index(drop=True)
    grp=d.groupby(['episode','tank'])
    nxt=grp.shift(-1)
    end=(d.done>0)|(d.truncated>0)|nxt.step.isna()|(nxt.step!=d.step+1)
    shaped=d.reward+np.where(end,0.0,g*nxt.aim_p.fillna(0))-d.aim_p
    def lam_sum(x):
        out=np.zeros(len(x)); run=0.0
        xv=x.values; ev=end.values
        key=(d.episode.values*1000+d.tank.values)
        for i in range(len(x)-1,-1,-1):
            if i==len(x)-1 or key[i]!=key[i+1] or ev[i]: run=0.0
            run=xv[i]+g*lam*run; out[i]=run
        return out
    A_ev=lam_sum(d.reward.fillna(0)); A_sh=lam_sum(shaped.fillna(0))
    act=d.act_canon_x.clip(-0.999999,0.999999)
    z=(np.arctanh(act)-d.mu_canon_x)/d.sigma_canon_x
    turn=((nxt.yaw-d.yaw+180)%360)-180
    ok=(d.distance>0)&(nxt.distance>0)&~end
    k=np.sign(corr(d.act_canon_x[ok&(turn.abs()<40)],turn[ok&(turn.abs()<40)]))
    z_rot=z*np.sign(d.mu_canon_x); z_tow=z*(-k*np.sign(d.yaw))
    armed=ok&(d.shells>0)&z.abs().lt(4)
    print('#####',prefix.split('/')[-1],'n',armed.sum(),'| z sd %.2f'%z[armed].std())
    print('  all armed: corr(z along the sweep, A) events %+.3f  events+shaping %+.3f'%(corr(z_rot[armed],A_ev[armed]),corr(z_rot[armed],A_sh[armed])))
    print('  nearest_m offset n | toward nearest: events, +shaping | along sweep: events, +shaping')
    for lo,hi in ((0,60),(60,100),(100,200),(200,9999)):
        for a,b in ((0,5),(5,30),(30,90),(90,181)):
            m=armed&(d.distance>=lo)&(d.distance<hi)&(d.yaw.abs()>=a)&(d.yaw.abs()<b)
            print('  %4d-%-4d %3d-%-3d %6d | %+.3f %+.3f | %+.3f %+.3f'%(lo,hi,a,b,m.sum(),corr(z_tow[m],A_ev[m]),corr(z_tow[m],A_sh[m]),corr(z_rot[m],A_ev[m]),corr(z_rot[m],A_sh[m])))
