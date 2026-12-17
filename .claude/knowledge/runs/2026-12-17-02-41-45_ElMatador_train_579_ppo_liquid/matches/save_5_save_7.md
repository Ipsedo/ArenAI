# Run 579, save_5 and save_7 — game match vs 580 at the same saves

| | |
|---|---|
| saves | save_5 (≈ 135 k), save_7 (≈ 189 k); 579 opened bin 1 at 110 k |
| binary | `build/arenai_agent/arenai_agent_match` built at `6c06b0fd`; 579's code differs only by `66e9a1a0` (episode cut, training path; model additions only) |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 580 |
| exports | `outputs/train_579_ppo_liquid/matches/save_{5,7}_side{1000,500}_*` |
| question | does the episode cut of 580 cause its reserve dump? 579 = 580 without the cut |
| decision rule (written before) | cut is the cause ⟹ 579 alive dry at 10 s 0.12–0.37 (as 570); not ⟹ 0.53–0.72 (as 580) |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 579 s5 | 580 s5 | 579 s7 | 580 s7 | 570 s9 |
|---|---|---|---|---|---|
| alive dry at 10 s (↓) | 0.78 / 0.79 | 0.72 / 0.65 | 0.30 / 0.47 | 0.56 / 0.63 | **0.20** / **0.37** |
| hit / shell (↑) | 0.01 / 0.07 | 0.02 / 0.19 | 0.07 / 0.22 | 0.05 / 0.21 | **0.14** / **0.25** |
| kills / tank (↑) | 0.01 / 0.04 | 0.02 / 0.17 | 0.05 / 0.18 | 0.02 / 0.22 | **0.13** / **0.23** |
| gun elevation armed, median (°) | 3.9 / 4.3 | −2.8 / −1.1 | −24.6 / −12.7 | −3.8 / −1.7 | −0.9 / 0.1 |
| armed gun < −5° (↓) | **0.05** / **0.05** | 0.31 / 0.24 | 0.68 / 0.43 | 0.41 / 0.25 | 0.19 / 0.14 |

## Reading

- Decision rule at s5: 579 dry at 10 s 0.78 / 0.79, inside the « not the cause » band: the cut is
  not necessary for the dump. At s7: 0.30 / 0.47, between the bands, lower than 580 s7 by about
  1.5 sd: undecided, one seed per run.
- 579 s7 holds the gun low without the cut (−24.6 / −12.7°): the cut is not necessary for the low
  gun either.
- 579 s5 dumps with the gun up (+3.9 / +4.3°): the dump does not need a low gun.
