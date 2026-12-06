"""First-life outcomes of a probe export: events before each tank's first empty reserve or death."""
import sys, numpy as np, pandas as pd
for prefix in sys.argv[1:]:
    d=pd.read_csv(prefix+'.csv',sep=';'); r=pd.read_csv(prefix+'_rewards.csv',sep=';')
    d=d.merge(r,on=['episode','step','tank'],how='left').sort_values(['episode','tank','step'])
    d['cut']=((d.done>0)|(d.truncated>0)).astype(int)
    d['life']=d.groupby(['episode','tank']).cut.cumsum()-d.cut
    f=d[(d.life==0)&(d.distance>0)]
    secs=len(f)*0.1
    hits=(f.reward>0.05).sum()
    out=dict(tank_s=round(secs), fire_per_s=f.fire.sum()/secs, pos_reward_events_per_s=hits/secs,
             reward_per_s=f.reward.sum()/secs, pos_reward_per_s=f.reward.clip(lower=0).sum()/secs,
             within5=(f.best_angle<5).mean(), near_within5=(f[f.distance<60].yaw.abs()<5).mean(),
             near_over90=(f[f.distance<60].yaw.abs()>90).mean(), mu_one_dir=max((f.mu_canon_x>0).mean(),(f.mu_canon_x<0).mean()),
             abs_mu_p50=f.mu_canon_x.abs().median(), aim_p=f.aim_p.mean(),
             first_life_s=f.groupby(['episode','tank']).size().median()*0.1)
    print(prefix.split('/')[-1]); print('  '+'  '.join(f'{k} {v:.3f}' if isinstance(v,float) else f'{k} {v}' for k,v in out.items()))
