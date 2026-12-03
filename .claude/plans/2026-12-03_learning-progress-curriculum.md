# Learning-progress spawn curriculum

## Status

`validated` — 2026-12-03. The developer decided to replace the spawn curriculum rule (« passons à une
amelioration du curriculum ») and answered every piece through `AskUserQuestion` on 2026-12-03
(answers under **Validated pieces**). Not decided: nothing open; the tactical training (E3) is a
G4 question at its own time, launched by the developer.

## Why

- Current rule (`arenai_agent/src/core/spawn_curriculum.cpp`, `ProgressCurriculum`): with
  probability `boundary_proba` 0.5 an episode is played at the upper bound $u$, otherwise at
  $u \cdot U(0,1)$; after 8 bound episodes $u \mathrel{+}= \delta$ iff $\rho > 0.5$,
  $u \mathrel{-}= \delta$ iff $\rho < 0.3$, $\rho = \sum \text{kills} / \sum \text{tanks}$.
- Under the game shell rule (no refill, 10 shells, +2 per hit) $\rho \approx 0.45\,h/(1-2h)$
  (run 564 CSV 30–245 k, r 0.97, $h$ = CSV `hit`) ⟹ the rule is a fixed bar $h > 0.34$ at every
  side (`docs/decisions.md` 2026-12-02).
- Achievable $h$ falls with distance: 564 s8 side 300, shots < 2° off the best-aligned target hit
  0.81 / 0.64 / 0.55 / 0.48 / 0.31 at 30–45 / 45–60 / 60–80 / 80–110 / 110–150 m
  (`.claude/knowledge/runs/2026-12-01-23-57-05_ElMatador_train_564_ppo_liquid/run.md`). Final side
  1414 ⟹ $d_{min}$ 150 m: the bar is out of reach even for aligned shots.
- Runs 564 and 565 (same code below D 1000): D 400 held 357 k (564, 257–614 k) and 121 k (565,
  287–408 k) at $h$ 0.34–0.38; 564 had 20 k windows with $\rho$ 0.51–0.54 without advancing ⟹ at
  the plateau leaving D 400 is a draw on 8 episodes, not mastery
  (`.claude/knowledge/runs/2026-12-02-19-30-28_ElMatador_train_565_ppo_liquid/analysis.md`).
  Milestone spread between the two samples: 84 k at D 300.
- Profile of 565 s15 (≈ 405 k, D 400), probe 2026-12-03: kills/tank 0.54 / 0.12 / 0 / 0, hit/shell
  0.374 / 0.199 / 0.047 / 0.012, hits per episode 284–316 / 62–141 / 13–20 / 1–7 at sides 400 /
  707 / 1000 / 1414 (`…/train_565…/probes/save_15.md`) ⟹ a kill-based signal is exactly 0 at
  sides ≥ 1000; hit/shell still moves there.
- Noise sizing (565 CSV): $h$ 0.12 → 0.33 over ≈ 535 episodes, per-episode sd $\sigma_h$ ≈ 0.017
  at side 400 (binomial, ≈ 800 shells) ⟹ a progress estimate needs ≳ 32 episodes per bin.

## Design

```mermaid
classDiagram
  class TrainTankEnvironment {
    +episode_shooting() EpisodeShooting
  }
  class EpisodeShooting {
    <<value>>
    +int nb_hits
    +int nb_shells
  }
  class LearningProgressCurriculum {
    +sample_side() float
    +on_episode_end(EpisodeShooting)
    +get_csv_only_metrics()
  }
  TrainTankEnvironment ..> EpisodeShooting : produces
  LearningProgressCurriculum ..> EpisodeShooting : consumes
  note for LearningProgressCurriculum "train.cpp: side = sample_side(); env.reset(side, side); on_episode_end(env.episode_shooting())"
```
Legend: dotted arrow = dependency; `<<value>>` = immutable value handed over whole. The curriculum
decides alone to ignore an episode without a shell fired.

Bins $b = 0..K-1$ over $[s_0, s_1]$, $s_0 = \sqrt{w_0 h_0}$ (initial spawn), $s_1 = \sqrt{w_1 h_1}$
(final spawn), width $w = (s_1 - s_0)/K$. Episode $e$ (global episode counter $t_e$) in bin $b$
with $\text{nb\_shells} > 0$ gives $x_e = \text{nb\_hits}/\text{nb\_shells}$; each bin keeps its
last $m$ pairs $(t_e, x_e)$ (ring buffer).

$$\beta_b = \frac{\sum_e (t_e - \bar t)(x_e - \bar x)}{\sum_e (t_e - \bar t)^2},\qquad
\text{ALP}_b = |\beta_b|,\qquad
p_b = (1-\varepsilon)\,\frac{\text{ALP}_b}{\sum_{b'} \text{ALP}_{b'}} + \frac{\varepsilon}{K}$$

$\beta_b$ = least-squares slope of hit/shell against training time in bin $b$; $\varepsilon$ =
uniform share. Bootstrap: while any bin holds fewer than $m$ episodes, $p_b = 1/K$;
$\sum \text{ALP} = 0$ ⟹ $p_b = 1/K$. `sample_side()`: draw $b \sim p$, then $s \sim U[s_0 + bw,
s_0 + (b+1)w]$; the bin of the last draw is remembered for `on_episode_end`.

Validated declarations (verbatim):

```cpp
struct EpisodeShooting {
    int nb_hits;
    int nb_shells;
};

// TrainTankEnvironment
EpisodeShooting episode_shooting() const;

class LearningProgressCurriculum {
public:
    LearningProgressCurriculum(
        float min_side, float max_side, int nb_bins,
        int slope_window, float uniform_proba,
        std::uint64_t seed);

    float sample_side();
    void on_episode_end(const EpisodeShooting &shooting);
    std::vector<std::shared_ptr<AbstractMetric>>
    get_csv_only_metrics() const;
};
```

## Validated pieces

- Principle A, learning-progress teacher over side bins (2026-12-03, « A · Prof. progrès »).
- P1 signal $x_e$ = hit/shell of the episode (2026-12-03, « hits/obus »).
- P2 $K$ = 6 bins of 194 m over 250–1414 (2026-12-03, « K = 6, 194 m »).
- P3 ALP = |least-squares slope| over the bin's last $m$ episodes (2026-12-03, « Pente linéaire »).
- P4 $\varepsilon$ 0.2, uniform start (2026-12-03, « ε 0.2, départ uniforme »).
- P5 CLI: remove `--curriculum_delta`, `--curriculum_ratio_low`, `--curriculum_ratio_high`,
  `--curriculum_probe_window`, `--curriculum_boundary_proba`; add `--curriculum_bins` 6,
  `--curriculum_slope_window` 32, `--curriculum_uniform_proba` 0.2; min / max side from
  `--initial_spawn_*` / `--final_spawn_*` (2026-12-03, « bins 6, window 32, uniform 0.2 »).
- P6 CSV-only metrics `p_bin_0` … `p_bin_5` (probability of each bin at the last episode); `side`
  kept, `D` removed (2026-12-03, « p_b par tranche »).
- P7 (G1) `EpisodeShooting` value, `episode_shooting()` replaces `episode_nb_kills()` (deleted)
  (2026-12-03, « Valeur EpisodeShooting »); flat constructor as above, `ProgressCurriculum`
  deleted, no mode flag (2026-12-03, « Constructeur à plat »).

## Open pieces

None.

## Steps

1. `arenai_agent/src/core/curriculum.{h,cpp}`: `EpisodeShooting` (placement: `curriculum.h` or
   its own header in `src/core/`), `LearningProgressCurriculum`; delete `spawn_curriculum.cpp`
   and `ProgressCurriculum`; CMake source list.
2. `arenai_agent/src/core/train_environment.{h,cpp}`: `episode_shooting()` from
   `nb_hits_episode` / `nb_fires_episode` (read before the next reset, as `episode_nb_kills()`
   today); delete `episode_nb_kills()` and `nb_kills_episode` if the kill metric no longer needs
   it (check).
3. `arenai_agent/src/train.{h,cpp}`, `main.cpp`: options P5, `save_run_config`, loop:
   `sample_side()` → `env->reset(side, side, …)`, `on_episode_end(env->episode_shooting())`,
   `D` metric removed, curriculum CSV-only metrics appended.
4. `arenai_agent/tests/src/tests_curriculum/`: replace tests — sides inside $[s_0, s_1]$ and
   inside the drawn bin; uniform during bootstrap; zero-shell episode ignored; a bin fed a rising
   $x$ gets the largest $p_b$, flat bins tend to $\varepsilon/K$; seeded determinism.
5. Docs: `docs/USAGE.md` (options), `docs/ARCHITECTURE.md` (training flow, if it names the
   curriculum), `docs/decisions.md` (row: rule replaced, why, refs above),
   `.claude/skills/analyze-run/SKILL.md` column table (`D` gone, `p_bin_*`), `analyze_run.py`
   (D milestones / per-D means must not crash without `D`).
6. `final-check`; disposable smoke run into the scratchpad (no NaN, CSV has `p_bin_*`, sides
   spread over all bins during bootstrap).

## Evaluators

- E0 (done 2026-12-03): probe 565 s15 profile above.
- E1 (unit, synthetic, step 4): bin with a rising $x$ (slope 4e-4 per episode, noise sd 0.017) vs
  five flat bins ⟹ after bootstrap its $p_b$ ≥ 0.5 within 200 episodes; flat bins $p_b$ within
  $\varepsilon/K \pm$ noise. If false: the estimator cannot separate real progress at the 565 rate.
- E2 (smoke, step 6): bins all visited during bootstrap (≈ 192 episodes ≈ 55 k index).
- E3 (G4, tactical training, the developer launches): hypothesis « the absolute bar is what holds
  the training distribution at side ≤ 450 »; single variable vs 565 code; read at the save ≈ 400 k:
  share of episodes at side ≥ 707 and hit/shell there vs 565 s15 probe (0.199 at 707, 0.047 at
  1000); then `game-match` (sides 500 / 1000) of that save vs 565 s15: kept iff kills/tank and
  hit/shell exceed 565 s15 beyond both sds without more tanks dry at 10 s / 30 s.

## Out of scope

Reward, shell economy, network, the game shell rule, the spaced spawn law ($\kappa$ 0.6), the
reserve dump at sides ≥ 707.
