# Idea round on the whole training formulation (2026-12-24)

The developer asked for a round of ideas after test F0 (`../runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/probes/f0_gated_half.md`:
a tank that fires only under 5° of an enemy earns more of the training's return than a free one, and the policy
does not find it). Agent `idea-scout` redesigned the whole of what teaches the tank — the pay, the training
world, the episode end, the credit — with the game, the senses and the commands as they are. Brief: the
objective in the game stated on 2026-12-24 (aim and hit even from far, save its shells, turn toward the near
enemy, not end without shells; ranked on damage dealt minus received), the symptoms of 588, F0 and the facts
measured about the emptied reserve, the developer's principles and standing refusals; blind to the reward's
form and to the remedies tried. Agent `archivist` on each. Nothing trained, nothing launched.

## Verdict

Four rival designs on one common base; none was trained as stated, none is closed by a refusal as a whole. Each
names where the cost of a wasted shell comes from.

| candidate | what it is | archive | reading on 588's exports |
|---|---|---|---|
| the break-even world | the arena's upper side follows the tanks' own hits per shell $h$: $L_{k+1} = \mathrm{clip}(L_k\,e^{\eta (h_k - 1/2)}, L_{min}, 1000)$, each episode's side drawn in $[L_{min}, L_k]$; a hit gives 2 shells back, so a shell begets shells from $h = 0.5$ | close but different: a hits-per-shell bar of 0.34 drove the side in 564 / 565, stalled at 400 m for 357 k; dropped on measurement (shots within 2° hit 0.81 at 30–45 m, 0.31 at 110–150 m, `docs/decisions.md` 2026-12-03); evidence weakened, the curriculum code is gone | save_5 ungated: no fire rank reaches 0.5 (0.45 at most, side 550; 0.30, side 1000); F0's gated half 0.37 / 0.22 hit per shell fired at save_5, 0.38 / 0.24 at save_20. Its own check (the critic's price of a shell where $h \ge 0.5$) not run |
| the lay is earned, never given | guns north as the game builds them, tank count drawn in 2–16 and side log-uniform up to 1000 m from the first episode, no stages | tried in part: guns north without stages is 581–583, at the untrained level (582: 0.022 / 0.031 / 0.020 hits per tank-episode at saves 3–5; 581, 16 tanks: hit 0.0006); fewer tanks dropped before training (random hit per shell 0.005–0.007, 2026-12-19); a drawn count never trained | the first shell hits at 0.43 / 0.30, the second at 0.19 / 0.04, the tenth at 0.44 / 0.13 (sides 550 / 1000): the given lay is the first shell's. Guns under 5° of an enemy at the first decision: 0.69 / 0.71 born laid, 0.42 / 0.45 north-facing among 32 tanks |
| the shell priced at the game's exchange rate | every shell fired is charged half the mean pay of a hit, $r_t = D_t - E_t - \tfrac{\bar D}{2} F_t$; a shot pays from 0.5 hit per shell, where the reserve holds | close but different: a cost on every shell trained at 0.03–0.2 in older worlds (345, 465, 471, 487, 490: trigger extinguished or flat dump, void); in HEAD's world a cost on the missed shell at any size sets the level, not the angle (`../runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/probes/miss_cost_removal.md`); half a hit on every shell at the shot never trained nor replayed. A price on a shell is re-opened (2026-12-23), its form the developer's | armed fire probability under 5° / at 20° or more: 0.91 / 0.86 (side 550), 0.87 / 0.79 (side 1000): the gap it needs exists, 0.05–0.08 wide, all of it above 0.5 |
| the pay booked to the shot that earned it | a hit's and a kill's pay is dated at the decision that fired the shell; a decision enters learning once its shell has landed | measured, not tried: `2026-12-22_fire-step-pay-replay.md`, untrained saves of 576 and 582, +0.5 to +1.1 se, none beyond 2, the shot already gets 0.74–0.87 of its pay; flights of 8 decisions or more not judged. Needs the fire rank read by training: the row of 2026-12-22 accepts it « read by the probe alone » under the 2026-08-17 boundary | its own check (the trainer's advantage of the shot under 5° by range) needs stored rollouts: not run |

Common base of the four: pay per decision = own hits and kills − damage received, death included (the ranking
the developer stated, unweighted); no aim potential; all-dry end worth 0; the time limit continued by the value
network; γ 0.998. At HEAD the all-dry end already cuts the value to 0 (2026-12-01, runs 564–589) and what it
still pays is the aim potential's closing, +0.41 to +0.49 per living tank
(`../runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/probes/save_5_cut_payment.md`). An events-only pay
under the no-refill rule: no run found.

Closed by the scout: a longer credit horizon alone and an episode that outlives the all-dry end (0.97 / 0.88 of
the pay arrives before the first dry decision; the one-shot reading stays null in F0's long episodes), a charge
raised until tanks stop going dry (holding without selecting earns less, slope −0.59), scripted tanks in the
episode (refusals).

The scout's separating measurement between the two most opposed designs (the world is too hard for a shell to pay
for itself / too generous at the first second) is the hit rate by fire rank: flat and under 0.5 for the first,
high then falling for the second. Read: high on the first shell, collapsed on the second, then rising and flat
under 0.5 — it separates neither.

`ev=d7bac787 on=reward,episode,loss,hyperparams,action,probe`

## Readings

The scripts named below were disposable and are not in the repo, `gated_vs_free.py` excepted, without its replay
under other pays.

`shot_rank_hit_rate.py` on
`outputs/train_588_ppo_liquid/probes/save_5_side{550,1000}_laid_drawn_64ep` (training's spawn, train rules,
sampled, 32 tanks, 10 shells), save_5 = 135 k. Landed shells with exact pairing; rank = order of fire in the
tank-episode; se over episodes; known answer: ranked shells = rows of the shots file (37 304, 27 481).

| hit rate of the landed shell, by fire rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | later |
|---|---|---|---|---|---|---|---|---|---|---|---|
| side 550 (se 0.009–0.013) | 0.431 | 0.193 | 0.280 | 0.374 | 0.406 | 0.448 | 0.445 | 0.450 | 0.445 | 0.439 | 0.225 |
| side 1000 (se 0.005–0.011) | 0.302 | 0.040 | 0.046 | 0.081 | 0.096 | 0.124 | 0.128 | 0.138 | 0.140 | 0.132 | 0.289 |

Armed fire probability under 5° / 5–20° / 20° or more: 0.912 / 0.864 / 0.859 (side 550), 0.870 / 0.787 / 0.793
(side 1000). Guns under 5° at the first decision under the game's spawn: `save_5_side{550,1000}_built_32ep`,
0.422 / 0.449. In F0's episodes at save_20, side 550 (gated and free together) the ranks 1–10 hit at 0.43–0.58.
Scope: the policy as trained, not one retrained under a candidate.

## One measurement per design (2026-12-24, asked by the developer: « les quatre »)

Exports of `outputs/train_588_ppo_liquid/probes/`; `ungated` = `save_5_side{550,1000}_laid_drawn_64ep`, `F0` =
`save_{5,20}_side{550,1000}_laid_drawn_gate5_32ep`. Each script
under 10 s. Scope of all: the policy and critic as trained under HEAD's pay, not retrained under a design.

**Break-even world — the critic's price of one shell where a shell pays for itself** (`shell_price_by_cell.py`;
gun under 2° of an enemy under 150 m, reserve under the cap; scaled-return units, ± se over episodes):

| price of one shell | save_5, 550 | save_5, 1000 | save_20, 550 (F0) | save_20, 1000 (F0) |
|---|---|---|---|---|
| where a shell returns one or more | −0.0003 ± 0.00004 | +0.0003 ± 0.0001 | −0.0036 ± 0.0004 | +0.0010 ± 0.0004 |
| elsewhere | −0.0002 ± 0.00002 | +0.00003 ± 0.00002 | +0.0007 ± 0.00005 | +0.0009 ± 0.0001 |
| sd of the value over the armed decisions | 0.657 | 0.527 | 0.304 | 0.256 |

The scout's rule (« still 0 there: refuted ») is met: at most 0.012 of the value's sd, of either sign. Weak: the
column lowers the reserve input alone; through the critic's memory the price read 4 times larger on 586 save_8
(`../runs/2026-12-20-09-42-24_ElMatador_train_586_ppo_liquid/probes/save_8_critic_memory.md`, instrument not at
HEAD), and the price stays 0 in F0's episodes where restraint earns +0.25 to +0.75.

**Shell at half a hit, and the common base — F0's halves under each pay** (`gated_vs_free.py`; return at γ 0.998
replayed from the exported components; price = half the mean hit-and-kill pay of a hit, 0.095–0.104 per shell):

| gated − free, return | save_5, 550 | save_5, 1000 | save_20, 550 | save_20, 1000 |
|---|---|---|---|---|
| HEAD's pay | +0.487 ± 0.180 | +0.254 ± 0.124 | +0.752 ± 0.183 | +0.380 ± 0.159 |
| events alone (hit + kill + received + death) | +0.284 ± 0.098 | +0.052 ± 0.075 | +0.326 ± 0.106 | +0.113 ± 0.092 |
| events − price per shell fired | +0.536 ± 0.069 | +0.108 ± 0.052 | +0.329 ± 0.070 | +0.057 ± 0.065 |
| under the price: gated / free | −1.49 / −2.02 | −1.26 / −1.37 | −1.77 / −2.10 | −1.37 / −1.43 |
| own hits and kills − price × shells, gated | −0.385 ± 0.029 | −0.710 ± 0.023 | −0.403 ± 0.046 | −0.769 ± 0.018 |
| hit per shell fired, gated / free | 0.366 / 0.293 | 0.219 / 0.165 | 0.376 / 0.323 | 0.238 / 0.183 |

Under events alone the gated half's lead holds at side 550 (2.9 and 3.1 se) and is under 2 se at side 1000.
Under the price the gated half leads at side 550 and at save_5 side 1000 (2.1 se), and its own shooting nets a
loss in the four cells: a tank that fires only under 5° stays under 0.5 hit per shell, so not firing at all earns
more than it. A tank that never fires was not played.

**Pay booked to the shot — what the credit window keeps of a laid shot, by range** (`fire_advantage_by_range.py`,
ungated save_5; advantage recomputed as the trainer does; gun under 5°; fire signal = E[A | fired] − E[A | held],
mean over episodes of the within-episode difference; known answer: the return rebuilt at λ 1 to 1e-14):

| range of the enemy | signal at λ 0.95, side 550 | at λ 1, side 550 | signal at λ 0.95, side 1000 | at λ 1, side 1000 |
|---|---|---|---|---|
| under 100 m | +0.179 ± 0.044 | +0.173 ± 0.075 | +0.187 ± 0.239 | +0.381 ± 0.385 |
| 100–150 m | +0.103 ± 0.070 | +0.157 ± 0.122 | +0.261 ± 0.045 | +0.467 ± 0.085 |
| 150–250 m | +0.074 ± 0.050 | +0.061 ± 0.087 | +0.055 ± 0.042 | +0.084 ± 0.077 |
| beyond 250 m | +0.150 ± 0.041 | +0.154 ± 0.106 | +0.028 ± 0.023 | +0.070 ± 0.044 |

The scout's rule (« equal at far range: refuted »): equal beyond 250 m at side 550 (0.150 against 0.154); at side
1000 the window keeps 0.41–0.66 of the λ 1 signal, a gap under 1 se of the λ 1 column in the far band and 2.4 se
at 100–150 m. The λ 1 signal holds everything a shot changes afterwards, not its own hit alone: the gap is not
the flight's. Not read: the pay actually re-dated, on a trained save.

**Lay earned — what an untrained network collects with guns north, by tank count** (`start_signal_by_count.py`;
588 save_0, `--spawn built`, train rules, sampled, 10 shells, 1 024 tank-episodes per cell, 09:37 – 10:06, 29 min;
counts under 32 played from a copy of the run folder with `nb_tanks` edited; se over episodes). Rule written
before the launch: hits left at a small count, at least the 32-tank level that did not start in 582 ⟹ the design
stands; hits falling toward 0 ⟹ its world gives less to start from.

| tanks | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| hits per tank-episode, side 550 | 0.0000 | 0.0029 ± 0.0017 | 0.0088 ± 0.0032 | 0.035 ± 0.006 | 0.106 ± 0.011 |
| hits per tank-episode, side 1000 | 0.0000 | 0.0000 | 0.0020 ± 0.0014 | 0.0068 ± 0.0025 | 0.024 ± 0.006 |
| hit per shell fired, side 550 | 0.0000 | 0.0003 | 0.0009 | 0.0035 | 0.0104 |
| guns under 5° of an enemy at the first decision, 550 / 1000 | 0.020 / 0.020 | 0.062 / 0.073 | 0.160 / 0.153 | 0.270 / 0.304 | 0.411 / 0.439 |

Second branch: no hit in 1 024 tank-episodes at 2 tanks on either side, 3 at 4 tanks; every count under 32 is
under the level of 582's world (0.109 ± 0.015 / 0.017 ± 0.004 at its save_0, reproduced here at 0.106 / 0.024),
which stayed at the untrained level for 136 k. Its premise holds: the lay given by chance comes from the crowd,
0.02 of the guns at 2 tanks against 0.41–0.44 at 32. Not read: sides under 550 m, where the design expects its
first hits.
