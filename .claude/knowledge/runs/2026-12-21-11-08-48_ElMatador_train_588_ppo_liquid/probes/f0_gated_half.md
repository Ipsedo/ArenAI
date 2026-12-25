# train_588 saves 5 and 20 — F0: half the tanks under an imposed selective trigger

Test F0 of `.claude/plans/2026-12-24_formulation-from-objective.md`: does the problem as posed ask for what the
game asks. Run 588 (`d7bac787`), save_5 (135 k) and save_20 (540 k, the last save), measured 2026-12-24
03:03 – 04:41 with the `build/` binaries at `78602931` (`--fire_under 5`). In every episode or match a random half
of the tanks has its own shot blocked while its gun is 5° or more off an enemy; the other half is free; the aim
is the policy's for all.

- Probe, train rules: training's spawn (`--spawn laid_drawn`), 32 tanks, 10 shells, sampled, 32 episodes per
  cell, sides 550 / 1000; angle = gun axis off the launch direction on the best enemy. 20 / 23 / 14 / 12 min.
  `probes/save_{5,20}_side{550,1000}_laid_drawn_gate5_32ep`.
- Match, game rules: 16 tanks, deterministic, idle player, 8 matches per side (seeds 0–7), sides 1000 / 500;
  angle = canon axis off the straight line to the nearest-by-angle living target, the player included.
  11 / 9 / 6 / 4 min. `matches/save_{5,20}_side{1000,500}_gate5`.
- Read by `rl-hypothesis/scripts/gated_vs_free.py` (gated − free = mean over episodes or matches of the
  within-episode difference, ± se over episodes) and `fire_vs_hold.py`.

## Verdict

Rule written before the launch: gated earn more return ⟹ the problem asks for restraint and the failure is in
learning; more hits and kills without more return ⟹ the reward ranks the emptied reserve first; no more on either
count ⟹ the world is the piece. Read beyond 2 se.

**The gated half earns more return at γ 0.998 in the four probe cells (+0.25 to +0.75, 2.1 to 4.1 se), and more
hits and kills.** First branch of the rule, inside the scope below.

## Train rules (probe), per tank-episode

| gated − free | save_5, 550 | save_5, 1000 | save_20, 550 | save_20, 1000 |
|---|---|---|---|---|
| return, γ 0.998 from the first decision | +0.487 ± 0.180 | +0.254 ± 0.124 | +0.752 ± 0.183 | +0.380 ± 0.159 |
| gated / free | 2.159 / 1.672 | 1.178 / 0.925 | 2.730 / 1.979 | 1.456 / 1.077 |
| damage dealt − received (health fractions) | +0.293 ± 0.084 | +0.038 ± 0.062 | +0.339 ± 0.079 | +0.133 ± 0.072 |
| hits | +1.37 ± 0.39 | +0.97 ± 0.26 | +2.20 ± 0.37 | +1.40 ± 0.29 |
| gated / free | 6.97 / 5.60 | 3.36 / 2.39 | 8.81 / 6.61 | 4.20 / 2.80 |
| kills | +0.092 ± 0.031 | +0.057 ± 0.021 | +0.115 ± 0.034 | +0.055 ± 0.026 |
| shells fired | −0.09 ± 0.73 | +0.84 ± 0.56 | +2.96 ± 0.74 | +2.30 ± 0.55 |
| gated / free | 19.07 / 19.15 | 15.37 / 14.52 | 23.42 / 20.46 | 17.64 / 15.35 |
| own hit and kill pay (3 hit + kill) before 10 s | +0.19 ± 0.16 | +0.30 ± 0.11 | +0.38 ± 0.17 | +0.35 ± 0.15 |
| own hit and kill pay from 10 s | +0.46 ± 0.08 | +0.17 ± 0.05 | +0.70 ± 0.09 | +0.28 ± 0.05 |
| free tanks' own pay from 10 s | 0.005 | 0.004 | 0.000 | 0.000 |
| died | −0.049 ± 0.029 | +0.006 ± 0.022 | −0.041 ± 0.037 | +0.018 ± 0.025 |
| decisions lived | +89 ± 43 | −8 ± 32 | +45 ± 43 | +23 ± 25 |

Episodes: median 1800 decisions (the 180 s limit) at save_5 on both sides, 1018 / 812 at save_20; the last armed
decision of a free tank is at 7.6 – 8.6 s (median per episode); dry share of living decisions, free / gated:
0.96 / 0.70, 0.98 / 0.80, 0.93 / 0.69, 0.95 / 0.77.

Known answers, in the cell order of the table: gated shots fired at 5° or more 0 of 9 601 / 7 759 / 11 665 /
8 873; hits rebuilt from the shots file equal the rewards file's (6 440, 2 945, 7 894, 3 588); labels shuffled
within the episode, return: +0.002 ± 0.184, −0.003 ± 0.130, +0.008 ± 0.206, −0.001 ± 0.145 (sd over 200 draws, the
size of the se).

## Game rules (match), per tank-match

| gated − free | save_5, 1000 | save_5, 500 | save_20, 1000 | save_20, 500 |
|---|---|---|---|---|
| hits | +0.73 ± 0.44 | +2.09 ± 0.49 | +0.98 ± 0.68 | +2.44 ± 1.03 |
| gated / free | 0.80 / 0.06 | 3.27 / 1.17 | 1.27 / 0.28 | 4.75 / 2.31 |
| kills | +0.047 ± 0.033 | +0.125 ± 0.047 | +0.031 ± 0.021 | +0.063 ± 0.071 |
| shells fired | −1.56 ± 0.77 | +0.41 ± 1.27 | +1.41 ± 1.52 | +3.19 ± 2.09 |
| living tanks dry at 10 s, gated / free | 0.38 / 1.00 | 0.30 / 1.00 | 0.40 / 1.00 | 0.43 / 1.00 |
| alive at the end | +0.02 ± 0.05 | +0.02 ± 0.07 | +0.05 ± 0.07 | +0.06 ± 0.08 |

Hits beyond 2 se at side 500 (4.3 and 2.4 se), within 2 se at side 1000 (1.7 and 1.5 se); kills beyond 2 se in
one cell (save_5, 500). Matches reaching the 300 s limit: 8 / 6 of 8 at save_5, 2 / 1 at save_20, the others
ending all dry (22 – 275 s). The ungated matches of save_5 are all dry within 22 s (`../matches/save_5.md`). No
damage per tank in the match export: the developer's ranking (damage dealt minus received) is read under train
rules only.

## A shot against a held shell in these episodes

`fire_vs_hold.py`, free tanks, armed decisions, G to the episode's end at γ 0.998, fire − hold as the mean over
episodes of the within-episode difference. The method reproduces `K589/probes/save_3_fire_vs_hold.md` on its
ungated exports (`save_5_side{550,1000}_built_32ep`): +0.586 ± 0.061 / +0.184 ± 0.056 under 5°, +0.045 ± 0.047 /
+0.010 ± 0.020 at 20° or more, critic's price of a shell −0.0001 ± 0.0016.

| fire − hold, free tanks | save_5, 550 | save_5, 1000 | save_20, 550 | save_20, 1000 |
|---|---|---|---|---|
| under 5° | +0.591 ± 0.089 | +0.667 ± 0.091 | +0.985 ± 0.167 | +0.920 ± 0.127 |
| 5–20° | +0.361 ± 0.132 | +0.095 ± 0.049 | +0.201 ± 0.100 | +0.048 ± 0.097 |
| 20° or more | +0.200 ± 0.108 | −0.118 ± 0.062 | −0.049 ± 0.071 | +0.094 ± 0.088 |
| critic, value − value with one shell less (sd) | −0.0001 ± 0.0007 | +0.0000 ± 0.0007 | +0.0004 ± 0.0051 | +0.0009 ± 0.0039 |

Held decisions per cell at 20° or more: 118 – 190 (fired 751 – 1 195).

## Reading

- Established on these saves, under train rules: a tank that fires only under 5° earns more of the training's
  own return than a free tank of the same episode, with as many shells fired at save_5 (19.1 against 19.2, side
  550) and more hits. Restraint is not a smaller pay under HEAD's reward.
- Established: the gated half loses nothing in the first 10 s (own pay +0.19 to +0.38, 1.1 to 2.7 se) and is alone
  to collect afterwards; the free half is dry by 7.6 – 8.6 s and collects 0.000 – 0.005 from 10 s.
- Established: the per-decision reading does not see it. In the same episodes the free tanks' shot at 20° or more
  reads within 2 se of a held shell in the four cells and the critic prices a shell at 0. « A shell has no price »
  (`K589/probes/save_3_fire_vs_hold.md`) is the reading of one shot against one held shell under the policy's own
  draw; the imposed trigger changes every shot of a tank-episode.
- Under game rules the gated half scores more hits at side 500; at side 1000 the gap is under 2 se with 8 matches.

## Scope

- Half the tanks are gated: the gate makes the world it is read in. Episodes last 81 – 180 s (median per cell) against 10 s
  ungated, because a living tank with a shell holds the all-dry end off. Not read: one gated tank among 31 free
  ones, the case of a single tank that deviates during training.
- The policy was never trained under the gate; its aim and drive are those learnt while emptying the reserve.
- The two angles differ: launch direction (probe), straight line and the player included (match).

## Next worth running

- One gated tank per episode among free ones, train rules, same saves: what a lone deviating tank earns (needs a
  share other than one half in `--fire_under`).
- The match at side 1000 with more matches if the game's count there is to be decided.

## Correction, 2026-12-25

The table of « A shot against a held shell in these episodes » is void.
The fire probability follows the situation inside an angle band, and the mean difference between fired and held decisions reads that: on 588 save_5 (550, born laid) it gives +0.40 ± 0.06 under 5° for shots
redrawn at random with the same probability, which have no consequence. The shuffled labels did not catch it: they
erase the link between the situation and the probability. Read from the shot's own draw (`fire_vs_hold.py`, repaired;
method in `comparisons/2026-12-25_opening-fire-and-trigger-push.md`):

| fire − hold | < 5° | 5–20° | 20° or more |
|---|---|---|---|
| save_5, 550 | +0.095 ± 0.079 | −0.079 ± 0.081 | −0.029 ± 0.091 |
| save_5, 1000 | +0.119 ± 0.075 | +0.012 ± 0.033 | −0.152 ± 0.097 |
| save_20, 550 | −0.009 ± 0.101 | +0.004 ± 0.054 | +0.010 ± 0.086 |
| save_20, 1000 | −0.050 ± 0.096 | −0.066 ± 0.074 | +0.056 ± 0.092 |

- Stands: the free tanks' shot at 20° or more reads within 2 se of a held shell in the four cells. The shot under 5°
  does too.
- The gated − free readings and the verdict of this note are untouched: the gate is drawn at random.
- The lone gated tank listed under « Next worth running » is read in `lone_selective_tank.md`.
