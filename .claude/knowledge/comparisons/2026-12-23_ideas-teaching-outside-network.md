# Idea round on the teaching outside the network (2026-12-23)

The developer asked for solutions to the problems the agent still shows in the game. Neither cause chain being
closed (reserve: the shell has no price at the trigger; turn: the turn's pay is drowned in the one advantage), and
the network being closed by the refusal of 2026-12-13, agent `idea-scout` redesigned everything that teaches the tank
outside its network: the pay, its credit over time, the training world. Brief: the five game criteria, the twelve
game symptoms, the facts of runs 582 / 588 / 589 and the standing refusals of principle; blind to the reward in the
code and to the remedies tried. Nothing trained, nothing launched.

## Verdict

Four candidates, none passes: two stop at a decision of the developer, two are contradicted on recorded exports.

| candidate | what it is | archive | removal reading |
|---|---|---|---|
| worth of the reserve where the gun points | potential $\Phi = c\,(1-\rho^{n})\max_j v_j (1-\epsilon_j/\pi)$ in the reward | close but different: its slope is HEAD's aim potential; a max over enemies in sight saturated (562); a dominating scale replayed (588 s5 × 10: off-view turret-noise correlation 0.012–0.036, 0.027–0.090 with Φ kept at the cut, ceiling 0.096–0.233) | stopped: the factor $(1-\rho^{n})$ charges each shell fired, at the edge of the 2026-11-09 refusal of a price on the shot |
| thinned matches | events only, tank count drawn in 2–17 and spacing in 50–243 m per match, guns north | close but different: never trained; guns north at these spacings stayed at the random floor (581, 582) | fails on 588 s5 (32 tanks): own hits and kills removed from the advantage, off-view turret-noise correlation 0.008–0.027 (as trained 0.008–0.030); events alone 0.000–0.008. Not measured: the same reading in a duel |
| the match met with few shells | events only, starting reserve drawn in 1–10 | close but different: 589 drew 1–19 jointly with the fire button's birth, trigger flat in the shells left at save_3 | fails on 588 s5, table below |
| campaign of re-deals | living tanks re-placed on a fresh spawn every T seconds, reserve carried | close but different: every archived respawn refilled (491–563) | stopped: brings back the teleport removed by the decision of 2026-12-01 (« no refill, no teleport »), training-only |

`ev=d7bac787 on=reward,episode,loss,hyperparams,probe`

## Few shells left: an off-target shot still costs nothing (588 save_5)

Reading for « the match met with few shells », whose mechanism predicts a negative fired − held once few shells are
left and the gun is 10–20° off (the shell fired on the way is missing on arrival). Exports
`outputs/train_588_ppo_liquid/probes/save_5_side{550,1000}_built_32ep` (game's spawn, 10 shells, 32 tanks,
32 episodes, sampled). Per armed decision, $G_3 = \sum_{k<30} \gamma^k e_{t+k}$, $\gamma$ = 0.998, $e$ the events
alone (3 × hit + kill + received + death, no aim potential), 30 decisions = 3 s; fired − held = mean $G_3$ of the
decisions that fired minus mean of those that held, ± se, inside a cell of (angle off the best-aligned enemy,
shells left). Known answers: fire label shuffled, 200 draws, −0.004 ± 0.033 (side 550) and −0.001 ± 0.013
(side 1000); the aligned shot reads +0.11 to +0.81. Inline script, 1 s, not kept.

| side | angle | 1–3 shells left | 4–6 | 7 and more |
|---|---|---|---|---|
| 550 | < 5° | +0.426 ± 0.076 | +0.813 ± 0.088 | +0.479 ± 0.079 |
| 550 | 10–20° | +0.094 ± 0.068 | +0.059 ± 0.072 | +0.050 ± 0.110 |
| 550 | 20° or more | −0.008 ± 0.039 | +0.019 ± 0.042 | −0.039 ± 0.037 |
| 1000 | < 5° | +0.220 ± 0.046 | +0.285 ± 0.047 | +0.111 ± 0.027 |
| 1000 | 10–20° | −0.009 ± 0.019 | −0.002 ± 0.019 | +0.003 ± 0.017 |
| 1000 | 20° or more | +0.028 ± 0.017 | −0.002 ± 0.015 | −0.008 ± 0.011 |

Counts per cell 127–3 942 decisions. To the end of the episode the same cells read +0.137 ± 0.078 and
−0.016 ± 0.020 at 1–3 shells left, 10–20° off. With 1–3 shells left a shot 10° or more off earns the same as a held
shell, as at 7 and more: on this policy scarcity of the reserve does not price the shot. Not measured: tanks that
start a match with 1–3 shells; a policy trained on drawn low reserves alone.
`ev=d7bac787 on=reward,episode,probe`

## The scout's reading of the two chains

As the agent lives a match, no later moment is better than now: a kept shell is refired 1–2 s later at no better
hit rate, and a turned gun buys only time. The four candidates differ in where a better later would come from
(a potential, thinner matches, a scarcer reserve, a second deal). A hypothesis, not measured as such.

## Next measurements of the two problems

- Turn: the turret head's update off view against in view (64 episodes read +59 ± 71 / −21 ± 53 against a known
  answer of +1255 / +1341, about 40 times the export needed).
- Trigger: what raises the fire probability at every angle while off-target fire earns zero (gradient attribution
  on the fire head, the entropy bonus's push on the fire logit, fired − held over index 0–60 k).
