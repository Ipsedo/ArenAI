# Idea round on the whole recipe, inputs and actions alone fixed (2026-12-27)

Agent `idea-scout`, web access, blind to the current form, for step 1 of `.claude/plans/2026-12-27_baseline-first.md`; then
soundness, agent `archivist`, exact values on an idealised duel, and a trial of three seeds.

## Verdict

**The developer picked the shortened future: a hit pays 1, each shell fired multiplies what is left to earn by 0.9, each
decision by 0.99, nothing else is paid; first trial on the idle duel as it is: 0.59 / 0.61 / 0.62 hit per shell
against 0.48 / 0.48 / 0.51, the trigger still blind to the angle (« Trial, readings »).** The other designs are not refuted.

| design | pay | what carries restraint | outcome |
|---|---|---|---|
| shortened future | $G = \sum_j h_j\,0.9^{n_j}\,0.99^{t_j}$, $h_j$ = 1 if shell $j$ hits, $n_j$ shells fired before it, $t_j$ decisions until it lands | the pay | picked |
| last shell first | 1 per duel won | births: 1 shell, target one hit from death, gun 0–15° off, widened where the tank wins 0.1–0.9 of its duels | not picked; restraint may fade with a full reserve |
| whole gesture | shells in hand / 30 at the kill | value of 4-decision gestures, learned from replay | not picked; grids the turret and commits fire 0.4 s ahead |
| predict one's own hits and shells, then choose | none | regression on later measurements | stopped at the edge of the 2026-12-16 refusal of any supervised signal |
| same instant played twice, fire and hold | as the gesture | the difference of outcomes | set aside: copies a whole match per decision, no physics save in the code |

Dropped before: two candidates that added to today's reward (hit paid by the shells in hand; price of a shell at the mean
damage per shell), withdrawn as amendments of a solution the developer wants replaced.

## Readings on an idealised duel

Exact values by dynamic programming, not the agent and no network: gun turning 5.5° per decision with 4° of jitter, hit
rate by angle of the idle duel, 15 hits to kill (median of the training duels of 002–004, 11–20 from the 10th to the 90th
percentile), 10 shells, +2 per hit. The shares below are the same with 1, 5, 10 or 15 hits left. Known answers, births 30°
or more off: no shot over 18° 0.76 hit per shell / 1.00 killed (measured 0.62 / 0.92); trigger blind at 0.5 0.58 / 0.81
(measured 0.46 / 0.65): orders of magnitude only.

| value of firing less holding, trigger blind, 10 shells left, share of the duel's value | under 3° | 18–60° |
|---|---|---|
| today's pay (hit, kill), 0.998 per decision | +0.006 | −0.000 |
| shortened future, 0.9 per shell | +0.090 | −0.105 |
| same, 0.8 per shell | +0.182 | −0.250 |
| same, 1.0 per shell (its limit) | +0.035 | +0.000 |

- The best trigger under today's pay already waits (0.87 hit per shell; 0.98 under the shortened future): what lacks is
  the push toward it. **Lead**, the link to the network's learning is unmeasured.
- A chain of targets, as the scout proposed it, adds nothing here (−0.111 against −0.105).
- A trigger that moves all angles as one block: at 0.9, pushed up once it fires 1 time in 20; at 0.8, only nearer 1 in 100.
- Time at 0.998 per decision leaves the push at 18–60° (−0.101) and halves the one under 3° (+0.046).

## Soundness

A discount that depends on the action is a consistent objective (Pitis 2019, https://arxiv.org/abs/1902.02893). On one
duel the hit is paid $0.9^{n_j}$ outright, its fire rank read at landing: the learner is unchanged and the shells fired
during the flight charge nothing. $n_j$ is not in the inputs; the memory cell must hold it. In a long match this form
fades to 0: there the discount goes into the learner ($\gamma \cdot 0.9^{f_t}$), which reads the fire rank in training,
against row 2026-12-22 of `docs/decisions.md` (« read by the probe alone »): the developer's to settle.

The bench holds it: `--shell_discount 0.9` with `--gamma 0.99` in `arenai_agent_idle_duel`. Known answer: the pay of 96
duels equals the sum rebuilt from `shots.csv` within 1e-5 (agent at 0.9 and 1.0, perfect shooter at 0.9: 5.9 per duel
against 2.4 for 002 save_10).

No agent trained with a per-shell discount was found, in the archive or in publications.

`ev=54ea12e5 on=reward,probe`

## Trial, rule written before the run

`outputs/idle_duel_005`–`007_ppo_liquid`: seeds 1, 2, 3, `--given_angle --shell_discount 0.9`, `--gamma 0.99`, 100 k index.
Reference `idle_duel_002`–`004` (0.44 / 0.48 / 0.48 hit per shell). Pay and time discount move together, as one design.
Read by the bench's 128 duels per save (seeds 1337, 1, 2, 3, 30° or more off). A seed passes at hit per shell and killed
both ≥ 0.80 on two consecutive saves.

| outcome | condition | next |
|---|---|---|
| passed | 2 seeds of 3 pass | step 2 of the plan, the real images |
| failed | 2 seeds of 3 at 0.60 hit per shell or under at 100 k | the pay was not the wall: learner and network |
| between | anything else | shells per decision over 18° off against under 3°, before any extension |

## Trial, readings

2026-12-27, `outputs/idle_duel_005`–`007_ppo_liquid`, save_10 (100 k), 128 duels each, deterministic agent; 002–004 read
again the same day by the same program. ± is one standard error over duels.

**Between by the rule: 0.59 / 0.61 / 0.62 hit per shell, one seed of three at 0.60 or under, none at 0.80. The gun comes
to the target faster; the trigger still ignores the angle.** The 0.60 limit is within one standard error of all three.

| run | hit per shell | killed | shells per decision, under 3° | 18–60° | over 60° | gun nearer per decision, 18–60° | missed shells fired over 18° off |
|---|---|---|---|---|---|---|---|
| 002 | 0.48 | 0.64 | 0.48 | 0.50 | 0.53 | 5.2° | 0.55 |
| 003 | 0.48 | 0.71 | 0.51 | 0.51 | 0.53 | 6.3° | 0.52 |
| 004 | 0.51 | 0.69 | 0.52 | 0.51 | 0.52 | 5.5° | 0.60 |
| 005 | 0.59 ± 0.02 | 0.73 | 0.49 | 0.52 | 0.54 | 6.8° | 0.68 |
| 006 | 0.61 ± 0.02 | 0.81 | 0.49 | 0.52 | 0.54 | 7.6° | 0.70 |
| 007 | 0.62 ± 0.02 | 0.80 | 0.49 | 0.53 | 0.53 | 7.6° | 0.74 |

- save_9: 0.57 / 0.60 / 0.61 hit per shell, 0.73 / 0.80 / 0.81 killed. save_1 to save_8 were not read by the 128 duels;
  the training duels born 30° or more off never pass 0.62 hit per shell, on any seed, at any index.
- The trigger fires at the most the cooldown allows (0.5) in every class of angle. The push the idealised duel gives
  against a shot at 18–60° (−0.105 of the duel's value) did not make it wait: that lead is not confirmed.
- Those training duels gain 0.02–0.03 hit per shell from 60–70 k to 90–100 k: a slow rise, on the gun's side.
- Not measured: which of the two changes (0.9 per shell, 0.99 per decision) sped up the gun; the advantage the learner
  computes for a shot by angle; the probability of the trigger (the deterministic agent shows only which side of 0.5).

`ev=56b6d13d on=reward,probe`
