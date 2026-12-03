# Frontier-opening spawn curriculum

## Status

`validated` — 2026-12-03. The developer asked « le run avec le nouveau curriculum a pas l'air top […]
Trouve pourquoi et quelle solution envisager », chose the direction « A — front qui s'ouvre » and
answered the four pieces through `AskUserQuestion` on 2026-12-03 (answers under **Validated
pieces**). Not decided: the tactical training (E4) — a G4 question at its own time, and a G5
typed imposition if both changes (opening rule + geometric bins) are trained in one run.

## Why

- Run 566 (`5b481cf0`, `LearningProgressCurriculum`, single change vs 565). Knowledge base:
  `.claude/knowledge/runs/2026-12-03-11-09-39_ElMatador_train_566_ppo_liquid/` (`run.md`,
  `probes/save_7.md`).
- Experience budget at 189–198 k (CSV `p_bin_*`): 54 k of uniform bootstrap over 250–1414 at
  hit 0.011–0.018; then mean `p_bin_0` 0.53 ⟹ 47 % of post-bootstrap episodes outside bin 0
  (hit ≈ 0.03–0.07 there). Hit progress follows the bin-0 share: +0.040 at 80–100 k
  (`p_bin_0` 0.63), −0.004 at 100–120 k (0.36), +0.019 at 120–140 k (0.66).
- Probe 566 s7 vs 565 s7 (both 189 k; 565 trained at side 250 only), sides 250 / 444, 4 episodes:
  hit/shell 0.243 / 0.119 vs 0.333 / 0.186. 565 is ahead at 444 without having trained there ⟹
  near practice transfers outward, far practice of an untrained agent buys nothing measurable.
  566 at side 250 = 565's CSV level at ≈ 30–45 k index. Turret < 5° equal (0.44–0.48 vs
  0.47–0.49); 566's trigger is less selective (p_fire aligned 0.57 vs 0.77). hit/shell falls with
  the side for both runs (565: 0.333 → 0.186 from 250 to 444).
- Teacher rule replayed offline (`.claude/skills/rl-hypothesis/scripts/curriculum_teacher_replay.py`,
  40 seeds): sound when a bin progresses at the 565 rate ($p$ 0.55 on it), but the five flat
  bins keep 0.45 by construction ($\varepsilon$ 0.2 + $|\beta|$ of noise). Refuted: « the teacher
  locks on noise » (noise alone gives `p_bin_0` 0.32, observed 0.53–0.68).
- Cause: the teacher pays a uniform bootstrap and a permanent exploration share on sides where
  the hit signal does not exist yet; the fixed bar $h > 0.34$ of the earlier rule
  (`docs/decisions.md` 2026-12-02) is the other failure. Remedy: sides open from near to far, the
  next one when the current one stops progressing.
- Plateau test sized on 565's real curve at side 250 (CSV 0–232 k, 828 episodes, per-episode sd
  0.027; `.claude/skills/rl-hypothesis/scripts/curriculum_frontier_replay.py`, 200 noise draws,
  rule $\hat\beta \le 0$): window 32 opens at 34 k (hit 0.18–0.24, still rising); 64 at 78 k with
  16 % of openings before 60 k (54 % at sd 0.04); 128 at 125 k [120–152], never before 60 k, at
  both sds. 565's curve: 0.179 / 0.240 / 0.281 / 0.300 / 0.326 / 0.332 at 20 / 40 / 60 / 80 /
  100 / 150 k; the earlier rule left side 250 at 232 k (565) and 148 k (564).

## Design

```mermaid
flowchart TD
  T["Frontier-opening curriculum — evaluated at every episode end"]:::title
  S["Bins 0..f open: teacher draws the side among them"]:::state
  Q1{"bin f holds M = 128 episodes?"}:::test
  Q2{"slope of hit/shell over the last M episodes of bin f <= 0?"}:::test
  O["open bin f+1 (never closes); f += 1"]:::action
  F["uniform over open bins until the new bin holds m = 32 episodes"]:::state
  T ~~~ S
  S --> Q1
  Q1 -- no --> S
  Q1 -- yes --> Q2
  Q2 -- no --> S
  Q2 -- yes --> O --> F --> S
  classDef title fill:none,stroke:none
  classDef state fill:#E1F5EE,stroke:#0F6E56
  classDef test fill:#F1EFE8,stroke:#5F5E5A
  classDef action fill:#EEEDFE,stroke:#534AB7
```
Legend: green = sampling state (which sides can be drawn); grey diamond = test; purple = action.
$f$ = index of the farthest open bin, 0 at start.

Bins $b = 0..K-1$, geometric edges over $[s_0, s_1]$ ($s_0$ = initial spawn side, $s_1$ = final):

$$e_b = s_0\,(s_1/s_0)^{b/K},\quad b = 0..K \qquad (K = 6:\ 250, 334, 446, 595, 794, 1060, 1414)$$

Side of an episode: draw $b \sim p$, then $s \sim U[e_b, e_{b+1}]$ (uniform in side, as today).
Episode $e$ with global episode counter $t_e$, played in bin $b$ with at least one shell fired,
gives $x_e$ = hits / shells. Slope of a bin over its last $n$ pairs $(t_e, x_e)$:

$$\hat\beta_b(n) = \frac{\sum_e (t_e - \bar t)(x_e - \bar x)}{\sum_e (t_e - \bar t)^2}$$

Opening ($M$ = plateau window, $n_f$ = episodes with a shell fired recorded in bin $f$):

$$f \leftarrow f + 1 \iff f < K-1 \ \wedge\ n_f \ge M \ \wedge\ \hat\beta_f(M) \le 0$$

Sampling ($m$ = slope window, $\varepsilon$ = uniform share):

$$p_b = \begin{cases} (1-\varepsilon)\,\dfrac{|\hat\beta_b(m)|}{\sum_{b' \le f} |\hat\beta_{b'}(m)|} + \dfrac{\varepsilon}{f+1} & b \le f \\[2mm] 0 & b > f \end{cases}$$

While any open bin holds fewer than $m$ episodes, or $\sum_{b' \le f} |\hat\beta_{b'}(m)| = 0$:
$p_b = 1/(f+1)$ on the open bins. With $f = 0$ every episode is in bin 0 ⟹ no uniform bootstrap
over the whole range. Minimum dwell per bin: $M$ = 128 episodes ≈ 27 k index.

Validated declarations (verbatim; `sample_side`, `on_episode_end`, `get_csv_only_metrics`
unchanged):

```cpp
class LearningProgressCurriculum {
public:
    LearningProgressCurriculum(
        float min_side, float max_side, int nb_bins,
        int slope_window, int plateau_window,
        float uniform_proba, std::uint64_t seed);

    float sample_side();
    void on_episode_end(const EpisodeShooting &shooting);
    std::vector<std::shared_ptr<AbstractMetric>>
    get_csv_only_metrics() const;
};

// train.h, EnvironmentOptions
int curriculum_slope_window;
int curriculum_plateau_window;

// main.cpp
--curriculum_plateau_window  default 128
```

Surface measured: `LearningProgressCurriculum` is built in `arenai_agent/src/train.cpp` only
(+ `tests_curriculum.cpp`); `EnvironmentOptions` (`train.h`) is filled in `main.cpp` and read in
`train.cpp` ⟹ its new field is the shared surface. No new metric: `p_bin_b` = 0 on a closed bin
already shows the frontier. Private state is free: per-bin ring of the last
$\max(m, M)$ pairs, bin edges, frontier index.

## Validated pieces

- Direction A (2026-12-03, « A — front qui s'ouvre »): only the nearest bin is drawn at start,
  the next bin opens at the plateau of the current one, the learning-progress teacher shares the
  episodes among open bins. Re-opens P4 of the previous plan (« ε 0.2, départ uniforme ») on the
  run-566 evidence above.
- P1 (G3) opening test $\hat\beta_f(M) \le 0$, no added constant (2026-12-03, « Pente ≤ 0 »).
  Set aside: $\hat\beta \le 1$ standard error.
- P2 (G1 / G2) two windows: teacher keeps `slope_window` 32, plateau test gets `plateau_window`
  128 — constructor parameter, `EnvironmentOptions::curriculum_plateau_window`,
  `--curriculum_plateau_window` 128 (2026-12-03, « Deux fenêtres »). Set aside: one window of 128.
- P3 (G3) a freshly opened bin: uniform over the open bins until it holds 32 episodes
  (2026-12-03, « Uniforme sur les bins ouverts »). Set aside: the new bin alone.
- P4 (G3) geometric bins 250–334–446–595–794–1060–1414, ratio 1.335, $K$ = 6 kept (2026-12-03,
  « Bins géométriques »), chosen knowing the question stated that the opening rule and the bin
  layout are then not separable in one run against 566. Re-opens P2 of the previous plan
  (« K = 6, 194 m ») on the probe evidence (hit/shell 0.333 → 0.186 from side 250 to 444).

## Open pieces

- E4 tactical training: G4 question before it (the developer launches it). Trained at the final
  commit it differs from 566 by two changes ⟹ G5: no button; either the developer types that they
  impose the confounded run, or the isolating run is done first at the commit of step 1 (opening
  rule alone, linear bins). Steps 1 and 2 are separate commits for that reason.

## Steps

1. `arenai_agent/src/core/curriculum.{h,cpp}`: frontier index, opening test, sampling restricted
   to open bins, ring of $\max(m, M)$ pairs per bin with the slope computed on the last $n$;
   constructor parameter `plateau_window`. `arenai_agent/src/train.{h,cpp}`, `main.cpp`:
   `curriculum_plateau_window` option, `save_run_config`. Tests (step 3) for this part. Commit
   « opening rule ». Verification: `final-check`.
2. `curriculum.{h,cpp}`: geometric bin edges (private). Tests for the edges. Separate commit
   « geometric bins ». Verification: `final-check`.
3. `arenai_agent/tests/src/tests_curriculum/tests_curriculum.cpp`: sides inside bin 0 until the
   first opening; a rising series fed for ≥ $M$ episodes keeps the frontier closed; a flat or
   falling series opens once $n_f \ge M$; closed bins have `p_bin` 0; after an opening the draw is
   uniform over open bins until the new bin holds $m$; the last bin never opens anything;
   zero-shell episode ignored; seeded determinism; edges = $s_0 (s_1/s_0)^{b/K}$.
4. Docs in the same commits: `docs/USAGE.md` (`--curriculum_plateau_window`, wording of
   `--curriculum_bins` / `_slope_window`), `docs/ARCHITECTURE.md` if it describes the rule,
   `docs/decisions.md` (row: uniform start and linear bins replaced, why, run 566 evidence),
   `.claude/skills/analyze-run/SKILL.md` if it describes `p_bin_*`.
5. Disposable smoke run into the scratchpad: no NaN, `side` within 250–334, `p_bin_0` 1 and
   `p_bin_1..5` 0, `config.json` holds `curriculum_plateau_window`.

## Evaluators

- E0 (done 2026-12-03): teacher replay, plateau replay on 565's curve, probes 566 s7 / 565 s7 —
  numbers in **Why**.
- E1 (unit, step 3): the tests listed there. Any failing ⟹ the rule coded is not the rule validated.
- E2 (offline, free, < 10 s): `curriculum_frontier_replay.py` on 565 — window 128, rule
  $\hat\beta \le 0$ ⟹ median opening within 110–160 k and 0 % before 60 k. Already met (125 k
  [120–152], 0 %); rerun only if the estimator changes.
- E3 (smoke, step 5): as listed.
- E4 (G4 + G5, tactical training, the developer launches): hypothesis « opening sides from near to
  far removes the bootstrap and far-episode cost of 566 without the fixed bar of 565 ». Read on
  the CSV: index of the first row with `p_bin_1` > 0 — confirmed side if within 100–180 k with
  hit ≥ 0.28 on the rows before it, refuted if before 60 k or if hit there < 0.20. Read at save_7
  (189 k), probe sides 250 / 444 (4 episodes, G7): confirmed if hit/shell ≥ 0.30 at 250 (565 s7
  0.333, 566 s7 0.243) and > 0.15 at 444 (566 s7 0.119); refuted if ≤ 0.243 at 250; else
  undecided. Then `game-match` on the save where bin 3 or beyond is open, against 565 s15 — only
  that supports a game verdict (M7).

## Out of scope

Reward, shell economy, network, game shell rule, spaced spawn law; the teacher's estimator
($|\hat\beta|$ against the global episode index, $\varepsilon$ 0.2, $m$ 32); closing a bin again;
the reserve dump at sides ≥ 707; whether run 566 keeps running (the developer's call).
