# Idle duel: the archived cause of the trigger that does not wait, put to the test

2026-12-28, `outputs/idle_duel_001`–`007_ppo_liquid`, then the trainings `008`–`010` (§ Result of the training) and `011`–`013`
(§ Guns born in any direction). 78 batches of 64
duels, births as in training, sampled play: 001 (images) saves 1, 2, 4, 7, 10; 002–004 (angle as numbers, game reward)
saves 1, 2, 4, 10; 005–007 (angle as numbers, shortened future) saves 0, 1, 2, 4, 10. save_K = K × 10 k index. One seed
for 001.

## Verdict

**The archived cause does not hold as the cause. The spill of the on-target shots is real, but 001 has the same one at
10 k (0.68 against 0.57–0.72) and learns to wait. The cause is the rarity of the off-target
decisions: with guns born 30° or more off, three seeds of three wait at 100 k, and hit 0.88–0.89 per shell against
0.59–0.62. Guns born in any direction do the same, 3 of 3. Both waits are partly a clock: a gun born on target holds its fire too.**
Shown for the agents given the angle as numbers, on the idle duel.

Second fact: in the runs given numbers, more than half of what looked like a trigger reading the angle is a trigger
reading the time since birth.

| log-odds of firing, under 3° minus over 18° | raw | at the same moment of the duel |
|---|---|---|
| 005–007, 10 k | +0.17 to +0.19 | +0.05 to +0.06 |
| 005–007, 100 k | +0.82 to +0.91 | +0.37 to +0.39 |
| 002–004, 100 k | +1.05 to +1.25 | +0.29 to +0.47 |
| 001, 100 k | +4.34 ± 0.21 | +4.40 ± 0.25 |

At 100 k, over 18° off, 005 fires at 0.82 in the first 4 decisions and 0.94–0.96 after the tenth; 001 at 0.59, then 0.27–0.31.

## The trajectory

| probability to fire when armed, < 3° / 18–60° | 10 k | 20 k | 40 k | 70 k | 100 k |
|---|---|---|---|---|---|
| 001 | 0.67 / 0.62 | 0.78 / 0.67 | 0.88 / 0.54 | 0.94 / 0.44 | 0.96 / 0.36 |
| 002–004, mean | 0.57 / 0.56 | 0.67 / 0.62 | 0.79 / 0.70 | — | 0.93 / 0.81 |
| 005–007, mean | 0.70 / 0.66 | 0.82 / 0.76 | 0.88 / 0.82 | — | 0.94 / 0.86 |

- Every run first raises the trigger at every angle. 001 turns back off target between 20 and 40 k; the six others do not.
- 005–007, each save replayed on the same recorded states: 0.53–0.67 of the climb at 18–60° is done by 20 k. From 90 to
  100 k: +0.21, +0.17, −0.24, no common sign.

## Rival causes

| candidate | measurement | outcome |
|---|---|---|
| spill of the on-target shots | R at 10 k: 001 0.68, 002–004 0.57–0.72, 005–007 0.67–0.68. Later 001 0.54 / 0.33 / 0.23 / 0.30, the others 0.53–0.74 | the step is real, not enough to keep a trigger from waiting; the low R of 001 comes with the learning, not before it |
| turret and drive push the trigger | real update replayed (4 passes, clipped ratio, norm clip, saved Adam), whole minus whole without them, ×1000: +0.7 ± 1.8 at 10 k, −0.1 ± 1.0 at 100 k; on-target shots +5.4 ± 2.2 at 10 k | within noise; the −1054 of the plain step is removed by the norm clip (factor 0.24 / 0.036). A steady drift under 0.002 per update is not excluded |
| firing off target costs nothing | 005–007 at 10 k, true cost by decision of the duel (0–3, 4–9, 10+): −24 ± 5, −15 ± 5, −22 ± 9 % of the value | refuted |
| bug in how the angle enters | a small network reads on / off target from the five columns at AUC 1.00 | refuted |
| the older pay | 002–004 and 005–007 differ by the pay, neither waits | refuted as the cause |
| the memory cell is late | AUC on / off target of its output, decisions 0–3 / 4–9 / 10+, 10 k: 005–007 0.48 / 0.57 / 0.85; same cell left to settle on the same input 0.88 / 0.82 / 0.88; 001 0.71 / 0.86 / 0.93 | established as a fact; not enough alone: a cell that sees one second per decision still ends at +3.4 log-odds in the replay |
| too few off-target decisions | share over 18° at 10 k: 001 0.18, 002–004 0.08–0.10, 005–007 0.09–0.10; training 008–010 at 0.37–0.58 | **established**: gap on / off target at 100 k 1.01–1.53 against 0.37–0.39 in 005–007 |
| not trained long enough | expected push over four trainings: under 0 on 1 seed of 3 | undecided |
| saturation | removing the slope p(1−p) makes the replay diverge | not measured |

The game has the same pattern (`2026-12-25_opening-fire-and-trigger-push.md`): off-target share 0.20–0.32 in 591, which
sorts, 0.12 in 590, which does not.

## The replay that failed its rule

Expected push (measured fire-less-hold advantage per angle class, Adam's recorded speeds) from save_1 to 100 k. Rule: 001
under +1 at 18–60°, the others above. Got 001 at +2.9, −0.0, −3.5 over three draws of the advantage: 128 duels leave it
at ± 0.06 to 0.20. 007 at +0.97, just under the limit. Its outcomes above are leads.

The whole replayed update gives +9.5 ± 3.3 (×1000, 18–60°) at 10 k, about half the recorded pace, and −2.6 ± 1.6 at 100 k
where the runs show about 0: the net push at 100 k stays undecided.

## The rule of the 2026-12-28 idea round

« R ≤ 0.10 » was the wrong question. 001 waits with R at 0.68 at 10 k and never under 0.23. A design that failed it is not
shown unable to make the trigger wait.

## Not separated, and the next measurement

001 differs from the others by the images, the unscaled state vector, a cell fed by 576 numbers against 66, the seed, and
the off-target share. The training below changes the off-target share alone.

The share alone is put to the test by a training: `outputs/idle_duel_008`–`010_ppo_liquid`, the command of 005–007 (seeds
1, 2, 3, same binary) with `--min_offset_deg 30` as the one variable. That spawn gives 0.43 of off-target armed decisions
at 10 k, 0.28 at 100 k, played by the saves of 005–007. Protocol validated by the developer before the launch.

Reading: 128 duels per save, births at any angle as for the reference, sampled play, decisions over 18° off.

| | 20 k → 40 k, decisions 4–9 | log-odds gap on / off target at the same moment, 40 k |
|---|---|---|
| 001 | 0.67 → 0.55 | 2.03 |
| 005–007 | 0.77–0.79 → 0.82–0.87 | 0.15–0.19 |

- A seed waits: the probability falls by 0.05 or more and the gap reaches 1.0. The gap sets aside a trigger that waits by
  the time since birth.
- A seed counts if its off-target share at 10 k, under its own births, is 0.18 or more.

| outcome at 40 k | says | next |
|---|---|---|
| 2 or 3 seeds wait | the rarity of the off-target decisions is the cause | ask the developer how the game's training makes them more frequent |
| no seed waits, every gap under 0.5 | the rarity is ruled out; the input is not shown by it | measure what the agent receives, one difference with 001 at a time |
| between | undecided | run on to 100 k, same rule, stop there |

### Result of the training

2026-12-28, 128 duels per save (seeds 9101, 9102), sampled play, births at any angle. Off-target share at 10 k under their
own births: 008 0.37, 009 0.47, 010 0.58. Gap: log-odds on / off target at the same moment of the duel.

| | gap 40 k | 70 k | 100 k | over 18°, decisions 4–9: 40 k | 70 k | 100 k | waits at 100 k |
|---|---|---|---|---|---|---|---|
| 008 | 0.17 ± 0.04 | 0.59 ± 0.09 | 1.41 ± 0.18 | 0.41 | 0.17 | 0.06 | yes |
| 009 | 0.16 ± 0.04 | 0.33 ± 0.07 | 1.01 ± 0.15 | 0.51 | 0.22 | 0.08 | yes, at the limit |
| 010 | 0.10 ± 0.03 | 0.60 ± 0.14 | 1.53 ± 0.16 | 0.41 | 0.16 | 0.04 | yes |
| 005–007 | 0.15–0.19 | — | 0.37–0.39 | 0.82–0.87 | — | 0.87–0.92 | no |
| 001 | 2.03 ± 0.08 | 3.03 ± 0.14 | 4.40 ± 0.25 | 0.55 | 0.48 | 0.38 | yes |

**First row of the rule at 100 k: the rarity of the off-target decisions is the cause.** At 40 k the same rule gave its second
row (no seed waits, every gap under 0.5): 40 k was too early, the trigger first drops at every angle and sorts afterwards.

| hit per shell / killed at 100 k | 005 | 006 | 007 | 008 | 009 | 010 |
|---|---|---|---|---|---|---|
| bench, born 30° or more off, deterministic | 0.61 / 0.82 | 0.61 / 0.81 | 0.62 / 0.80 | 0.89 / 0.91 | 0.89 / 0.93 | 0.88 / 0.94 |
| births at any angle, sampled | 0.78 / 0.89 | 0.80 / 0.90 | 0.78 / 0.88 | 0.85 / 0.98 | 0.82 / 0.90 | 0.85 / 0.95 |

Bench: 005 and 008–010 read the same day; 006, 007 from `2026-12-27_ideas-whole-recipe.md` (005 there: 0.59 / 0.73).

- Part of the waiting is by the time since birth: in the first 4 decisions these agents fire at 0.07–0.08 on target too
  (005–007: 0.78–0.85), a habit fit for guns always born off. Duels last 40–42 decisions against 31–32.
- The cell stays late: AUC on / off target in the first 4 decisions 0.56–0.61 at 100 k, 0.95–0.98 once left to settle.
- Only save_10 was read by the bench; whether the gap still widens past 100 k is not measured.
- 001 waits with a share of 0.18: which share is enough is not measured, nor the effect with images or in the game.
- Python replay against the played probabilities: within 2e-7 on the 30 batches.

## Guns born in any direction

`outputs/idle_duel_011`–`013_ppo_liquid`: the command of 005–007, seeds 1, 2, 3, guns born uniformly over the circle, the one
variable (0.82 at 30° or more on each seed). 001–010 were trained by the log-uniform draw, half of the guns within about 4°,
cut below 30° for 008–010. Question: does the trigger wait for the angle without waiting by the time since birth?

Read at 100 k only, 128 duels per save (seeds 9101, 9102), sampled play, births by the log-uniform draw. Rule written before
the launch: a seed waits when its gap at the same moment is ≥ 1.0, without the clock when it also fires on target at ≥ 0.5 in
the first 4 decisions.

| 100 k | gap at the same moment | on target, first 4 decisions | over 18°, first 4 | on / over 18°, decisions 10–19 | waits | without the clock |
|---|---|---|---|---|---|---|
| 011 | 1.27 ± 0.24 | 0.06 | 0.05 | 0.58 / 0.08 | yes | no |
| 012 | 1.37 ± 0.25 | 0.10 | 0.08 | 0.53 / 0.14 | yes | no |
| 013 | 2.79 ± 0.44 | 0.07 | 0.04 | 0.59 / 0.03 | yes | no |
| 008–010 | 1.01–1.53 | 0.07–0.08 | 0.04 | 0.56–0.67 / 0.14–0.23 | yes | no |
| 005–007 | 0.37–0.39 | 0.78–0.85 | 0.75–0.82 | 0.93–0.96 / 0.89–0.94 | no | — |
| 001 | 4.40 ± 0.25 | 0.88 | 0.59 | 0.97 / 0.31 | yes | yes |

**Second row of the rule: 3 of 3 wait, none without the clock; next, ask the developer for a mix with the log-uniform draw.**

- The clock is in the trigger, not in the turret: guns born on target and still on it fire at 0.06–0.10 in the first 4
  decisions, 0.48–0.52 at 10–14, 0.61–0.78 at 15–19; guns born over 18° off that have reached the target fire at 0.25–0.42,
  then 0.59–0.68.
- Too few guns born on target is the reading the rule gives to this row, not a measured cause. 012's cell separates on from
  off target poorly in the first 4 decisions (AUC 0.56; 011 0.65, 013 0.59; 0.94–0.96 once settled): the
  late cell can feed the same silence, and a mix does not remove it.

| hit per shell / killed at 100 k | 011 | 012 | 013 | 008–010 | 005 |
|---|---|---|---|---|---|
| bench, born 30° or more off by the log-uniform draw, deterministic | 0.91 / 0.95 | 0.87 / 0.91 | 0.89 / 0.92 | 0.88–0.89 / 0.91–0.94 | 0.61 / 0.82 |
| births by the log-uniform draw, sampled | 0.86 / 0.95 | 0.80 / 0.89 | 0.86 / 0.95 | 0.82–0.85 / 0.90–0.98 | 0.78 / 0.89 |

The bench's `--min_offset_deg 30` readings from `5c2cc7e0` on draw uniformly above 30°: not comparable with these, played by
the binary before it. Controls: labels shuffled −0.23 to +0.10; Python replay within 2e-7 on the 6 batches.

## Known answers

- Python replay of the network: probabilities within 2e-7 of the played ones on 78 batches; pushes equal to the C++ export
  at four digits on 9 rollouts.
- Probability over 18°, 005–007: 0.66 / 0.85 against 0.66 / 0.86 archived.
- On / off labels shuffled inside a moment of the duel: gap −0.09 to +0.05.
- Same pay at every angle: the replay still opens a gap of 0.4–1.3; the gap criterion was struck, the sign alone read.

`ev=3f41b43e on=reward,network,loss,probe` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
