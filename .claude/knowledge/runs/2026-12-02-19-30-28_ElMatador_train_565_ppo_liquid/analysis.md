# train_565_ppo_liquid — CSV analysis at 406 k (running)

## Header

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-02 19:30 → 2026-12-03 07:48, running |
| final index | 406 k (save_15), D 400 |
| throughput | 33.1 k steps/h, 1.06 M tank-steps/h |
| effective commit | `a925dac4` (code ≡ `7530019f`), high confidence: tree clean, `cmake-build-release` binary 2026-12-02 17:30 < launch 19:30, code commits after it none (`f0d30c75` is CI) |

Commit-dating pitfall: history was rebased on 2026-12-03 00:19 (all committer dates from
`b4737915` on are 00:19:48), so `analyze_run.py` and `run_identity.py` report `55607970` as commit
at launch. Author dates place `7530019f` (09:04) … `a925dac4` (11:56) before the launch. Hashes
cited in the 564 notes (`fe4dd322`, `55078d56`, `235b7f9a`, `1e4321f8`) are pre-rebase; now
`d0b6048f`, `4ef77141`, `31f30dc9`, `b1d02cc0`.

## What this run tests

Single change vs 564: default `--final_spawn_width/height` 1000 → 1414 (`7530019f`, config confirms
1414; code diff `d0b6048f..a925dac4` outside docs = `main.cpp` default only). The final side only
caps the curriculum ($D \le$ final side). Below $D = 1000$ the run is **the same code and config as
564** — a second sample of 564, not a new formulation. The developer declared it not comparable at
equal index to earlier runs (2026-12-03); vs 564 it is comparable at equal D and at equal index.

## CSV reading

D milestones (index of first appearance):

| D | 564 | 565 |
|---|---|---|
| 300 | **148 k** | 232 k |
| 350 | **220 k** | 259 k |
| 400 | **257 k** | 287 k |
| 450 | never (stopped 614 k) | 408 k |

Means per D level, 565 vs 564:

| D | hit 564 / 565 | kill/ep 564 / 565 | fire 564 / 565 | ep (s) 564 / 565 | dry 564 / 565 |
|---|---|---|---|---|---|
| 250 | 0.265 / **0.291** | 9.9 / **11.2** | 0.89 / 0.93 | 27.3 / 28.3 | 0.77 / 0.75 |
| 300 | 0.337 / **0.358** | 14.9 / **15.7** | 0.95 / 0.86 | 30.8 / 37.9 | 0.73 / 0.70 |
| 350 | 0.353 / 0.354 | **16.0** / 15.4 | 1.04 / 0.90 | 32.3 / 39.2 | 0.67 / 0.67 |
| 400 | 0.354 / 0.349 | 15.3 / 15.1 | 0.58 / 0.68 | 65.9 / 56.9 | 0.71 / 0.66 |

Phases (565):

1. 0–150 k, D 250: hit 0.06 → 0.33, kill 0 → 14, r peaks 0.0126 at 149 k; α decays to its floor
   1e-4 by 172–184 k (all six dims).
2. 135–200 k, D 250: skip 0.4 % → 3 %, kl 0.024 → 0.027, Hc −0.18 → −0.26 as α reaches its floor;
   hit dips 0.33 → 0.31 (165–180 k) then back; miss 15.9 → 13.6 m. D 250 held 231 k (564: 147 k).
3. 232–287 k: D 300 → 400 in 55 k once hit crosses ≈ 0.35 (consistent with the 564 law
   $\rho \approx 0.45\,h/(1-2h)$, D rises iff $h > 0.34$).
4. **287–406 k, D 400 stall**: hit flat 0.34–0.36, kill/ep flat 14.3–16.0 ($\rho$ = 0.45–0.50 < 0.5),
   while fire 0.97 → 0.61, ep 40 → 80 s, s 8.2 → 13.3 s, Hd 0.50 → 0.47 (fire less sampled),
   skip 1.2 % → 4.5 %, r 0.0110 → 0.0064, r_hit and |r_rcv| both ÷1.7.

Break at ≈ 320–335 k (cross_windows, 15 k windows): ep (+9 s, sd 2) leads, with s, fire (−0.1,
sd 0.4: within-window noise but monotone over 8 windows), skip (+0.7 pt, sd 0.3), r / r_hit / r_rcv
(per-decision rewards fall because episodes lengthen with unchanged kills per episode). Flat: hit,
kill, miss, ev (0.80–0.86), aim_p (0.20), dry (0.63–0.70), Hc (−0.34 … −0.44).

## Diagnosis

Established:
- 565 reproduces 564: same code below D 1000, same D 400 stall signature (564: D 400 from 257 k to
  614 k, fire 0.83 → 0.32, ep 41 → 104 s, hit 0.35–0.37 flat). The raised final side 1414 is
  inert: it acts only once D > 1000, which neither sample approaches.
- Curriculum milestone spread between two samples of the same code: 84 k at D 300 (148 vs 232 k),
  30 k at D 400. The ±30 k D-milestone noise floor of `docs/rl_method.md` underestimates it at D 250
  under the game shell rule.
- Falling r at D 400 is not a combat regression per episode: kills/episode and hit stay flat; the
  same outcomes spread over longer episodes (fewer shots per second, later all-dry end).

Within noise: 565 vs 564 at D 250–400 on hit/kill (differences ≤ 0.03 / 1.3 kills, inside the
16-episode sd 0.03–0.04 of $\rho$).

Undecided (CSV blind): whether the slower trigger at D 400 is selectivity (fewer off-axis shots) or
withdrawal (fewer engagements); whether hit 0.35 at D 400 is the aligned-shot ceiling at
$d_{min}$ ≈ 42 m (564 s8/s9 probes: aligned < 2° hit 0.48–0.55 at 60–110 m).

## Options (no decision)

- Stop 565: in its reachable regime it is a replicate of 564, which stayed at D 400 for 357 k.
  Its value is the seed-spread measurement above, already obtained.
- Probe 565 s15 at side 400 (`probe-checkpoint`, G7): trigger vs alignment, shots per engagement,
  aligned-shot ceiling by distance vs 564 s9. Prediction if selectivity: off-axis trigger floor
  < 0.27 (564 s9) with hit/shell ≈ 0.35; if withdrawal: floor unchanged, fewer engaged decisions.
- Any remedy for the D 400 stall (curriculum signal, shot economy) goes through `rl-hypothesis`
  and G3/G4; the curriculum signal choice is recorded in `docs/decisions.md` 2026-12-02.

Markers: D 450 before 500 k (564 never); ep > 100 s and fire < 0.35 (564's end state at 550 k+).

## Update — run stopped at ≈ 423 k (2026-12-03 ~08:10)

Bad news first: D 450 appeared at 408 k, two rows after the 406 k reading above; the run was stopped
at ≈ 423 k by the developer on Claude's recommendation (« il rejoue 564, ne dépassera pas D 400 »),
which was wrong for 565. At 408–422 k hit 0.366–0.384, kill/ep 16.9–18.2. 564 also showed 20 k
windows with $\rho$ > 0.5 at D 400 (537–557 k, 0.51–0.54) without advancing: at $h \approx 0.35$
the 8-episode probe crosses 0.5 by fluctuation, so leaving D 400 is a draw, not a mastery signal.
Offline replay of a plateau rule (advance when two consecutive 20 k means of $\rho$ differ by
< their sd, approximated on the 16-episode CSV `kill`): fires at 140 k / 120 k (D 250) and
317 k / 326 k (D 400) in 564 / 565.
