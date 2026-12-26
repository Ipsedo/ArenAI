# Plan — one solution per problem seen in the game

## Goal

Each of the five problems the developer sees when playing — the reserve emptied in the first seconds, no turn
toward an enemy on the flank, no aim or hit from far, the turret sweeping without end, the gun held low — is gone
in a game match and in the developer's play of a checkpoint trained under the solution they stated for it, or
carries a recorded decision to leave it.

## How a step runs

One step per problem, in the order of « Steps left ». A step ends on a solution judged in the game, never on a
comparison between two trainings.

1. **Pin.** The problem's game-match reading on the labelled checkpoints and on the checkpoint the previous step
   validated. The reading ranks the labels as the developer did (`.claude/knowledge/game_labels.md`); where it does
   not, the instrument is fixed first.
2. **Cause**, on saves already on disk: scripts on existing exports first, then probes and matches through the
   launch gate, the budget of launches said in chat before the first one (skill `rl-hypothesis`). Agent `archivist`
   before each measurement. A new or patched instrument returns its known answer first.
3. **Report.** The chain ended on a piece of the formulation, taken apart — or « cause not found », with the link
   left unmeasured and the tool it would need. Either way the developer states the solution (formulation gate, one
   question per piece; agent `idea-scout` on their request).
4. **Solution.** Removal test on recorded exports where it replays; code (skill `design-gate` on a shared
   surface), `final-check`, smoke run in the scratchpad, `docs/ARCHITECTURE.md` and `docs/USAGE.md` in the same
   commit; the training gate; the developer launches.
5. **Verdict.** Game match on ≥ 3 saves, sides 1000 / 500, 8 matches, against the step's reference; the rows of the
   problems already solved are read again; the developer plays; their words go to `game_labels.md`. Solved, or a row
   in `docs/decisions.md` to leave it. The next step trains from the defaults this one validated.

Archive, under `.claude/knowledge/`: `R<n>` = `runs/*_train_<n>_ppo_liquid/`, `KT` =
`comparisons/2026-12-23_ideas-trigger.md`, `KF` = `comparisons/2026-12-24_ideas-formulation.md`. Game-match figures
are side 1000 / side 500, 8 matches, 16 tanks, one seed per run. Run folders on this machine's `outputs/`: 570, 571,
575, 579, 580, 582, 584, 587–591; the labelled 553, 557, 562 and 567 are not, and 567's is lost.

## The formulation at HEAD

Training code = run 588's (`d7bac787`) plus the exact shot pairing (`742a9431`) and the per-tank reserve options at
10 / 10. Reward per decision of a living tank (`JoltEnemyTank::get_reward` in `arenai_model`, scales and shaping in
`arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t + c\,(\gamma\Phi_{t+1}(1 - \text{end}_t) - \Phi_t)$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the health fraction shell
$k$ removes, $K_t$ = 1 on a kill, $M_t$ = 1 on its death, $\Phi = -\varepsilon/\pi$ the aim potential ($\varepsilon$ the
gun axis off the launch direction to the nearest living enemy), $c$ = 1, $\gamma$ = 0.998, λ 0.95 for actor and critic,
$\text{end}_t$ = death or the all-dry cut.

| piece | training | game |
|---|---|---|
| shells | 10 at start, +2 per hit, 30 at most, no refill; no term of the reward on a shell | same economy |
| fire button | one draw per decision, born at 0.5, sampled | fires when its probability is above 0.5 |
| tanks | 32 | 16, idle player tank |
| arena side | drawn in 500–1000 m per episode, no curriculum | 1000 and 500 in matches |
| guns at the first observation | laid on the nearest reachable enemy, yaw offset 0.1°–180° log-uniform (`reset_laid`) | north-facing |
| end | all dead, all dry (no living tank can still hit), or 180 s | 300 s |
| panorama | `uint8 [3, 64, 1024]`, four 90° views, gun-relative, encoded end to end (`292d916c`) | same |

No change since run 570 is validated by a game match: the aim potential in the reward, the all-dry cut's short
wait, the sides without curriculum, the born-laid spawn.

## Decided

- The plan (2026-12-25, « sur des étapes succéssives tu trouves des solutions à tous les problèmes du jeu (une
  étape par pb). Si il te manque des informations […] tu dois chercher des outils pour »): the five problems, one
  step each (« Ces cinq »); order reserve → flank turn → far aim → sweep → low gun (« Réserve d'abord »); the cause
  of a problem is searched on saves already on disk, a training tests only a solution the developer stated
  (« Checkpoints existants »). One exception, accepted by the developer on 2026-12-26: the idle duel of step 0.
- Scope of any solution (formulation gate, 2026-12-24), the developer's principles verbatim: « tout sauf mes
  principes : que du rl, pas de magie noire avec du supervisé, que de la vision et proprioception en guise
  d'observation. En gros les memes input et action que le joueur si possible. Le jeu doit ne pas bouger de tel qu'il
  est ». The game column of the table above is fixed; so are the observation and the action space.
- The objective in the game (formulation gate, 2026-12-24, from the developer's recorded words). A tank must: aim
  and hit, even from far (« vise et touche de loin ») · save its shells (« économiser ses obus ») · turn toward the
  near enemy · not end without shells. A tank is ranked at the end of a match on the damage it dealt minus the
  damage it received; the weights of that count were not asked.
- Standing refusals of principle (`docs/decisions.md`), binding on every solution unless the developer re-opens
  one: a training-only signal in `arenai_model` (2026-08-17) · a long fire cooldown (10-25) · on-screen information
  duplicated in the proprioception (11-03) · shell regeneration (11-06) · a reward changed for one agent, a
  non-potential aim reward (11-11) · training under assisted or oracle aim (11-16) · privileged critic inputs
  (11-18) · a hard σ floor or a faster entropy regulator (11-22) · a separate aim credit on a potential, an aim
  gradient through Q or latent dynamics (11-24) · supervised target range (11-28) · panorama mask supervision
  (12-01) · any network change (12-13) · supervision of any kind (12-16) · a learning signal of its own for one head
  or a subset of heads (12-23). On evidence: an absolute gun position command (09-24). None covers the curriculum
  or the spawn.
- A price on a shell is re-opened (row 2026-12-23).
- The born-laid guns stay (formulation gate, 2026-12-25, « Garder nés pointés »; `docs/decisions.md` row
  2026-12-25): the emptied reserve they bring is treated in step 1's solution.
- Validity guard: a reserve reading counts only if the run hits in a match as 580 does, 0.19–0.25 hit per shell at
  side 500 (training gate, 2026-12-25, « Touche en match, tel qu'écrit »).
- A save goes to the developer's play for the reserve when its living tanks dry at 10 s read under 0.30 at both
  sides, the guard met (behaviour gate, 2026-12-25, « Sous 30 % », against 570 save_36's level and against no
  threshold): under everything they called emptied.
- « De loin » is a shooter beyond 60 m of its target (behaviour gate, 2026-12-25, « Au-delà de 60 m », against
  100 m and 150 m): the reach of 567 save_32's impacts on the player, median 60 / 32 m, 9 in 10 under 80 / 90 m.
- Run 567's folder is lost (2026-12-25, « Non, il est perdu »): its match note `R567/matches/save_32.md` is all
  that judges the instruments of steps 3 to 5 on the one good label.
- Refuted or dropped, not offered again: death at an empty reserve (run 585), 3 shells per hit (586), the distance
  potential (583), a cost on the missed shell and a muzzle-judged shot (removal tests), one hidden fire draw per
  tank (588 save_5), fire button born at 0.1 with starting reserves 1–19 (589), γ 0.9995 (572), critic λ 0.995
  (587), the landed-shell bell (574), the virtual shell (575), decor shapes in the spawn square (576 / 577), the
  cubic command (571), the heading jump (573), game-world sides with guns north (581–583), a hold imposed 5 s in
  game (585 save_9).

## Open

| piece | step | gate | options |
|---|---|---|---|
| the game reading that sends a save to the developer's play | 2–5 | behaviour | asked when the step's instrument has returned its known answer and read the references; step 3's is a hit per shell beyond 60 m |
| the solution of each problem | 1–5 | formulation, one question per piece | the developer's own; step 1 also holds the four designs of `KF` |
| the standing refusals | 1–5 | — | none re-opened · the ones the developer names |
| the fire rank read by training | 1 | shared surface, boundary of 2026-08-17 | needed by « pay booked to the shot » of `KF` only |
| the one-frame lag of the model matrix (`.claude/plans/2026-12-08_model-matrix-fixed-step-lag.md`, draft) | 3 | its own plan | fix before step 3's cause search · leave and name it as a rival cause |

## Steps left

### → 0. Can the learner reach a known optimum? (the idle duel)

One tank with 10 shells against one motionless target that never fires, trained from zero to 100 k index:
`outputs/idle_duel_001_ppo_liquid`, launched by the developer on 2026-12-26. It comes before the five problems
because its outcome says whether training can be counted on to solve them. Rule, references and the reading of each
save: `.claude/knowledge/comparisons/2026-12-26_idle-duel.md`.

**Outcome: failed**, 0.54 ± 0.02 hit per shell and 0.63 killed at 100 k, one seed. Next, by the rule: look for the
fault in the learner. It starts with the sort of `save_10`'s missed shells (fired before the gun reaches the target,
gun settled off the target, gun not going toward it), which says where to look.

```mermaid
flowchart TD
    R["Idle duel, up to 100 k index<br/>hit per shell, gun born 30° or more off"]
    R --> P["Passed: hit ≥ 0.80 and killed ≥ 0.80<br/>on two consecutive saves"]
    R --> B["Between: anything else at 100 k"]
    R --> F["Failed: hit ≤ 0.60 at 100 k"]
    P --> PM["Same test, moving target"]
    B --> BS["Split the missed shells"]
    F --> FL["Look for the fault in the learner"]
    PM -.->|passed| P1["Target that fires back"]
    PM -.->|failed| P2["The wall is aiming at a mover"]
    BS -.->|fired too early| B1["The wall is the trigger"]
    BS -.->|aimed off| B2["The wall is the gun"]
    FL --> FS["Sort the missed shells of save_10"]
    FS -.-> F1["1. Bug: fix, relaunch"]
    F1 -.->|none found| F2["2. Settings: one changed at a time"]
    F2 -.->|no effect| F3["3. Network: a standing refusal,<br/>the developer alone re-opens it"]
```

- Solid arrows: the rule the developer validated. Dotted arrows: a proposal, not decided; each new training passes
  its own training gate.
- Proposal: a run that ends at 0.60 or under while still rising is read as « learns too slowly », and the settings
  come right after the search for a bug.
- One seed, a motionless target: passing says nothing about a match.

### 1. The reserve emptied in the first seconds

**In game.** « il vide sa réserve tout de suite » (575 save_41), « il a l'air de vider sa reserve très vite »
(567 save_32). Living tanks dry at 10 s (`match_metrics.py`: living tank rows at the sample nearest 10 s with an
empty reserve, mean over matches):

| checkpoint | dry at 10 s | hit per shell | the developer's words on the reserve |
|---|---|---|---|
| 553 save_36 | 0.30 / 0.48 | 0.30 / 0.35 | « pourri en jeu » |
| 567 save_32 | 0.33 / 0.44 | 0.13 / 0.30 | « vider sa reserve très vite » |
| 575 save_41 | 0.35 / 0.30 | 0.08 / 0.31 | « vide sa réserve tout de suite » |
| 570 save_36 | 0.12 / 0.17 | 0.14 / 0.33 | none |
| 580 save_26 | 0.26 / 0.30 | 0.12 / 0.34 | not played |
| 588 save_11 | 1.00 / 1.00 | 0.01 / 0.11 | not played |
| 590 save_11 | 1.00 / 0.99 | 0.01 / 0.13 | not played |
| 591 save_11 | 0.69 / 0.78 | 0.04 / 0.22 | not played |

What the developer called emptied reads 0.30–0.48. No checkpoint carries a label saying the reserve is kept.

**Measured.**

- By run and index (`R570/matches/`, `R580/matches/`, `R588/matches/`, `R590/matches/`, `R591/matches/`):

  | run | training world | 135 k | 189–216 k | 243–297 k | 513 k | later |
  |---|---|---|---|---|---|---|
  | 570 | curriculum (mean side 290–480 m), guns north | 0.61 / 0.61 | 0.39 / 0.48 | 0.20 / 0.37 | 0.24 / 0.31 | 0.12 / 0.17 (985 k) |
  | 580 = 570 + potential in the reward + liquid-state restart + short all-dry wait | same | 0.72 / 0.65 | 0.56 / 0.63 | 0.53 / 0.58 | 0.40 / 0.42 | 0.26 / 0.30 (702 k) |
  | 582 = 580 − curriculum | sides 500–1000 m, guns north | 1.00 / 1.00 | ends at 136 k, training hit 0.007 | | | |
  | 588 = 582 + born-laid guns | sides 500–1000 m | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | | free half 1.00 / 1.00 (540 k) |
  | 590 = 588 in small sides | sides 250–445 m, born laid | 1.00 / 0.99 | 1.00 / 0.99 | 1.00 / 0.99 | | |
  | 591 = 582 in small sides | sides 250–445 m, guns north | 0.73 / 0.83 | 0.43 / 0.59 | 0.69 / 0.78 | match not played | stopped at 533 k |

  Every run empties at 135 k. The born-laid guns are the one variable between 590 and 591 (shot pairing and drawn
  reserves equal by value, unmeasured); one seed; side 500 at 0.78 ± 0.08.
- The opening salvo is in every run: each save of 570 and 571 fires its ≈ 10 starting shells in 10 s at side 500
  (`comparisons/2026-12-11_shell-economy-dump-timeline.md`). What moves is where the shells go, then the reserve
  holds by refunds (584 save_1 → save_4: 10th shell at 2.4 → 2.2 s, emptied 0.91 → 0.71, hit per shell 0.22 →
  0.30).
- The emptied reserve is the fire off target (`comparisons/2026-12-25_opening-fire-and-trigger-push.md`, first 10 s
  of a match, side 500, sd over matches): on an enemy every run fires 3 to 6 shells per second; in the void 588 and
  590 fire 5.2–5.3, the cooldown's ceiling, 591 1.2–1.8, 580 1.5 → 0.4 and 570 1.0 → 0.3 over their saves. No tank
  of 588 or 590 holds its fire when it finds nobody, a third do on 570 save_36 and 580 save_26.
- Hits per shell do not decide whether the trigger learns to hold (same note, training curves): 590 lands 0.35–0.37
  and never leaves the dump (episodes of 12–14 s to 405 k); 591 leaves it at 0.32–0.35 (351–405 k; episodes of 51 s
  at 513 k); 587 at 0.23–0.27.
- The push of the played return on the trigger, all angles, × 1000 (same note, the shot's own draw): 591 −5.8 ± 1.3 and
  570 −8.0 ± 2.4, the runs that learn to hold; 588 +1.2 ± 0.6 and 590 −1.0 ± 1.3, those that do not. The price of a
  shot at 20° or more does not separate 590 (−0.086 ± 0.043) from 591 (−0.112 ± 0.022).
- With the trigger near its ceiling (588, 590: 0.86–0.92 at 20° or more past save_5) a held shell leaves 0.1 s later,
  still off target in 0.90–0.96 of the cases; an off-target decision weighs 3 to 4 times less in the lesson than on 591.
- One tank alone that holds its shots at 5° or more, among 31 free ones, 588, side 550
  (`R588/probes/lone_selective_tank.md`): return +0.54 ± 0.21 at save_5, +0.35 ± 0.26 at save_20 (undecided), in hits
  and kills, none of it the payment at the episode's end.
- One hold per match, opened by the first shot at 5° or more, then released (`R588/probes/timed_hold.md`, 588, side
  550): no gain at 0.5, 1, 2 or 5 s (−0.09 to +0.07, se 0.08, saves 5 and 20); at 10 s +0.17 ± 0.08 at save_5 and
  +0.17 ± 0.09 at save_20 (undecided), 0.42–0.44 of these lasting to the tank's end. Two released tanks in three fire
  off target again within 1 s.
- The fire button off an enemy (armed fire probability 20° or more off, sampled probes): the curriculum runs go
  from 0.5 to selective over 0.2–0.6 M (580: 0.32 / 0.37 at 189 k, 0.21 / 0.13 at 297 k; 570: 0.05 at 513 k); 588
  stays at 0.86 / 0.79 (135 k) and 0.88 (540 k); 570 0.45 (108 k), 0.25 (243 k), 0.06 (513 k). The critic's price
  of a shell: +0.018–0.028 (580), +0.005–0.019 (570), −0.0001 with sd 0.0016 (588).
- 588's trigger: its rise is done by 27 k; the fire head reads the part of the cell output common to all armed
  decisions (+1.71 of +1.81 logit), so a push on-axis moves the off-axis logit by 0.83–1.02 of its own move
  (`R588/run.md`). That rise is the fire head's own lesson, carried by the shots within 5° of an enemy; with guns
  north the same push is null at birth (`R588/probes/saves_0_1_trigger_birth.md`).
- On HEAD's formulation, 588 save_5, sides 550 / 1000, the game's spawn:
  - One shot against one held shell, discounted reward to the episode end: nothing at 20° or more off (−0.021 ± 0.015,
    saves 5 and 20 at the training's spawn, side 550), +0.057 ± 0.019 under 5°.
  - Nothing is left to buy with a kept shell: 0.968 / 0.883 of a tank's own hit and kill pay arrives before its
    first dry decision, the episode ends 0.0 / 0.1 s after the last armed living tank, training episodes last 10 s
    (`KT`). The cut pays 0.477 / 0.481 per living tank, 0.35 / 0.78 of all collected reward.
  - An unselective hold earns less: own pay against the share of shells kept, slope −0.59 ± 0.11, side 550
    (`R588/probes/save_5_fire_draw_held.md`). A cost per missed shell moves the trigger's level at every angle
    alike (`R588/probes/miss_cost_removal.md`).
  - F0 (`R588/probes/f0_gated_half.md`), saves 5 and 20, a random half of each episode's tanks firing only under
    5° of an enemy: under train rules the gated half earns more return (+0.25 to +0.75, 2.1 to 4.1 se), more hits
    and kills; under game rules more hits at side 500 (2.4 and 4.3 se), under 2 se at side 1000. Scope: half
    gated, episodes of 81–180 s against 10 s ungated, a policy never trained under the gate.
- By construction the reserve holds from 0.5 hit per shell (2 shells back per hit). Training hit per shell peaks
  at 0.43 (570, 513 k) and 0.38 (580). A hit pays 0.478 / 0.490 (571 save_48), 0.422 / 0.427 (588 save_5).
- On 570 save_36 without the decor shapes, side 1000: shots in the void 0.58 → 0.23, dry at 30 s 0.40 → 0.15
  (`R570/matches/save_36_void_fire.md`). On 571 save_48 one tank in four given an oracle gun hits 0.78–0.88 per
  shell and never empties (`R571/matches/save_48_dump_root_cause.md`). 575 save_41 at its trained spacing reads as
  at game spacings (0.53 dry at 30 s against 0.51 / 0.50): the burst is tied to the start.
- The four designs of `KF`, none trained, none conclusive on its one measurement: break-even world (the critic's
  shell price reads 0 where a shell repays, on an instrument that also reads 0 where restraint earns) · lay earned
  (untrained guns north score no hit at 2 tanks, sides under 550 m unread) · shell at half a hit (the gated half
  keeps its lead, its own shooting nets a loss in four cells) · pay booked to the shot (credit window equal beyond
  250 m at side 550, undecided at side 1000).

**Missing, and its tool.**

| missing | tool | cost |
|---|---|---|
| 591 at 513 k (save_19), against 580 save_19's 0.40 / 0.42 | its game match, by the session that holds run 591: note in `R591/matches/save_19.md`, its row added to the two tables above; bundled in the game as « PPO Liquid (debug) » for the developer to play | not played |

No tool on existing saves reads: a second seed of any run; what the curriculum's world itself teaches, apart from
the policies it left; whether a trigger kept off its ceiling learns to hold, which only a training shows.

**Cause.** The reserve empties by the fire in the void ← the trigger sits near its ceiling at every angle, lifted as
one block by the on-axis hits before 27 k when the guns are born laid ← there, holding once shows no gain up to 5 s,
the trigger firing off target again at its release, while holding all through the episode pays (save_5; undecided at
save_20) ← **the fire button is drawn afresh at every decision and learned one decision at a time.** A solution meets
three archived results: one hold of 5 s or less does not show that restraint pays (`R588/probes/timed_hold.md`), one
hidden fire draw per tank per match gives the off-target shot no price (`R588/probes/save_5_fire_draw_held.md`), and a
button born at 0.1 climbs back to 0.86 (589).

**Solution.** The developer's: their own, one of the four designs, or leave. In game: under 0.30 dry at 10 s at
both sides on ≥ 3 saves, the guard met, then the developer plays.

### 2. No turn toward an enemy on the flank (the panorama)

**In game.** « le panorama n'est pas utilisé : je suis arrivé sur le flanc d'un ennemi et même de près il ne se
retourne pas vers le joueur » (575 save_41), « il l'utilise mais que de près » (570 save_36), « la vue panoramique
devrait l'en prévenir » (562). Nearest target 45–135° off the gun, under 60 m, side 500 (`flank_turn.py` on
`_tanks.csv`; `R575/matches/save_41.md`):

| checkpoint | turret command toward / away | gun within 10° in 10 s |
|---|---|---|
| 570 save_36 | 0.42 ± 0.03 / 0.39 ± 0.06 | 0.40 (n 45) |
| 575 save_41 | 0.19 / 0.20 | |
| 580, 588, 590, 591 | never read; exports on disk | |

Train rules: swapped panoramas move the turret within 5° of a target by −0.151 on 570 save_36
(`R570/probes/save_36_panorama.md`), never read after run 574. 588 save_5, game's spawn, side 550: a gun starting
30° or more off does not close in 1.5 s (35.5 → 37.6°); the command toward an off-view enemy under 100 m reads at
chance, AUC 0.506 ± 0.005 (0.765 in view), as at saves 3, 11 and 20 (`R588/probes/save_5_why_no_turn.md`).

**Measured**, 588 save_5 unless said.

| link | figure | reading |
|---|---|---|
| the image holds the enemy's side | supervised bench on panorama columns (567 save_32 export): AUC 0.92 / 0.93 / 0.81 / 0.62 at 0–60 / 60–100 / 100–200 / 200–400 m | enough under 100 m, undecided at 100–200 m |
| the heads' input carries it | 0.682 ± 0.021 / 0.615 ± 0.012 under 100 m (untrained 0.483 / 0.516); 570 save_36 0.78 / 0.69 / 0.66 | present, 0.14–0.24 under the bench |
| the turret head acts on it | command AUC 0.493 ± 0.012 off view, 0.573 ± 0.013 where the side is read confidently | no |
| the turn is paid | +0.125 ± 0.044 sd per 2 s window; its push on the turret +0.005 to +0.025 of the advantage's sd; advantage against the turret's noise 0.008–0.030 for a ceiling of 0.096–0.233; critic absorption slope −0.04 ± 0.03 | paid, drowned by every part of the advantage |
| the situation is met | off view on 0.58–0.64 of decisions, 0.60–0.71 of them dry; nobody within 30° at the first decision for 0.06 of tanks against 0.22 at the game's spawn | supported, not established |

Tried, each failed or removed: the mask-supervised encoder (556), the bearing as an input (548), the potential at
scale 100 (568), the heading jump (573), the bell (574), the virtual shell (575). The aim potential at $c$ = 1
trains since run 577: no turn learned from 81 k to 540 k on 588.

**Missing, and its tool.**

| missing | tool | cost |
|---|---|---|
| the flank reading in game on 580 save_26, 588 save_11, 590 save_11, 591 saves 11 and 19 | `flank_turn.py` on the exports on disk | free |
| the known answer of `flank_turn.py` | a match under `--acquire_oracle` (toward ≈ 1) and one of save_0 (toward = away) | 2 short matches (launch gate) |
| whether the turn appears once tanks stay armed (0.60–0.71 of off-view decisions are dry) | `flank_turn.py` and `flank_turn_probe.py` on the checkpoint step 1 validated | free once that checkpoint has its match |
| the panorama's use under game rules | to build: a panorama swap option in `match.cpp` (the probe's `--swap_panorama` exists under train rules) | measurement code, then matches (launch gate) |
| the turn's signal against the rest of the advantage on that checkpoint | `turret_push_parts.py`, `aim_signal_dilution.py`, `turret_head_step.py` (≈ 770 episodes per side for the head's step off view) | probes with `--features` (launch gate) |
| the image at 100–200 m | `bench_panorama_columns.py` on a fresh panorama export | a probe export (launch gate) |

No tool reads the enemy's range or its bearing finer than left / right from the latent.

**Decision rule of the cause.** On the checkpoint step 1 validated: toward above away beyond the sd in the flank
cells ⟹ the turn came with the reserve and the step goes to its verdict; at chance ⟹ the chain is re-read link by
link on that checkpoint and ends on the first link that fails.

**Solution.** The developer's. In game: asked when the instrument has its known answer.

### 3. No aim or hit from far

**In game.** « ne vise que de près des fois » (557 save_14), « il me vise enfin et encore que de près »
(575 save_41), « même à faible distance il ne vise pas le joueur ou les ennemis » (562); the one good label,
567 save_32: « vise et touche de loin ».

| checkpoint | hit per shell | tanks without a hit | armed gun under 5° of a target | by distance |
|---|---|---|---|---|
| 567 save_32 | 0.13 / 0.30 | 0.83 / 0.44 | 0.16 / 0.35 | impacts on the idle player: median 60 / 32 m, 9 in 10 under 80 / 90 m |
| 570 save_36 | 0.14 / 0.33 | 0.82 / 0.34 | 0.29 / 0.25 | impacts on the player: median 67 m (side 500) |
| 575 save_41 | 0.08 / 0.31 | 0.91 / – | 0.15 / 0.12 | nearest target median 179 / 128 m |
| 580 save_26 | 0.12 / 0.34 | 0.88 / 0.36 | 0.17 / 0.18 | none |
| 588 save_11 | 0.01 / 0.11 | 0.98 / 0.83 | 0.26 / 0.39 | none; no impact on the player |
| 591 save_11 | 0.04 / 0.22 | 0.94 / 0.55 | 0.18 / 0.33 | none |

The match rows do not set the good label apart: 567 save_32 reads as 570 save_36 and 580 at side 1000. No reading
by distance exists on these checkpoints (`match_gun_reading.py` ran on 574 and 575 only: 575 save_15 hits 0.59 /
0.16 / 0.10 per shell under 100 / 100–150 / beyond 150 m). In a match the nearest target is beyond 150 m on 0.81 /
0.41 of the armed time (570 save_36).

**Measured**, 570 save_36, train rules, side 500 (`R570/probes/save_36_far_cause.md`), a policy of the curriculum's
world.

| link | figure | reading |
|---|---|---|
| it sees | fine yaw error at the heads' input 1.5–1.6°, flat from save_4 to save_36; the same encoder supervised 0.88° | the image holds it, the reward has not shaped the encoder |
| it lays | on a clear path 0.70 / 0.53 / 0.33 hit per shell at 0–60 / 60–100 / 100–150 m against 0.97 / 0.93 / 0.81 for a settled oracle gun; median yaw error 1.8–2.1° at every distance, fires at 2.2–2.9°; at 100–150 m 0.61 under 0.5° against 0.12 at 3–5° | a constant angular error: the miss grows with the distance; exploration noise is not the cause |
| it is paid | under 100 m the hit is flat within ± 2° of yaw; a far shot nets −0.34 to −0.63 shell | « sweep and fire on the pass » is a candidate, its last link unmeasured |
| it meets it | terrain blocks 0.50–0.57 of the fire lines beyond 100 m | the training share of far targets is unread in HEAD's world |
| the trigger | fire probability follows hit probability, rank 0.93 | not blind to far targets |

588 save_5: gun within 1° of the enemy 0.155 / 0.099 of the time; hit per shell fired under 2°, side 550, 0.876 /
0.796 / 0.578 / 0.351 / 0.251 from under 60 m to beyond 250 m (`KT`). The match geometry is one physics frame late
(plan `2026-12-08_model-matrix-fixed-step-lag.md`, never fixed). Tried, none validated in game: forced zoom
(514–518), the supervised aim mask (558), the potential at scale 100 (568), the cubic command (571), the bell
(574), the virtual shell (575), game-world sides and the distance potential (581–583), a hit paid by its precision
(replay on 571 save_48: no credit at 100–250 m).

**Missing, and its tool.**

| missing | tool | cost |
|---|---|---|
| the far aim by distance in a match on 570 save_36, 575 save_41, 580 save_26, 588 save_11, 590 save_11, 591 saves 11 and 19 | `match_gun_reading.py` with a band cut at 60 m, `lay_by_distance.py`, on the exports on disk | measurement code, free |
| the same on 567 save_32, the label that judges the instrument | out of reach: its folder is lost; the label check rests on its impacts on the player | |
| the distance of a hit between tanks: `_impacts.csv` holds the idle player's only | to build: the shot-to-landing pairing in `match.cpp`'s exports (training pairs shots since `742a9431`) | measurement code, then matches (launch gate, 18 min per checkpoint) |
| the chain sees / lays / clear path on a policy of HEAD's formulation, on the checkpoint step 2 validated | probe `--oracle`, `far_aim_reading.py`, `fire_line_clearance.py`, `servo_near_target.py`, `fine_error_readout.py` | probes (launch gate) |
| the aim error from the true pose: the probe that read it was a throw-away build | to build again, or the lag fixed (Open) | measurement code |
| the share of far targets in HEAD's training world | `game_situation_shares.py` on a probe export of that checkpoint | free |
| the elevation error split into bias and spread | `lay_by_distance.py` extended to the pitch | measurement code, free |

`far_miss_decomposition.py` failed its known case: repaired or deleted before use. No tool reads a moving player.

**Decision rule of the cause.** On the checkpoint step 2 validated, per distance band: the oracle gun on a clear
path hits and the policy does not ⟹ the chain ends in the lay; both miss ⟹ in the path or the ballistics; the far
target is absent from training ⟹ in the world.

**Solution.** The developer's. In game: hit per shell beyond 60 m; its level is asked when that reading exists on
the references.

### 4. The turret sweeping without end

**In game.** « l'agent balaie du canon sans cesse » (562), « tourne de la tourelle » (557 save_14); good label,
567 save_32: « balaie très lentement voir quasi pas ». `match_metrics.py`: per tank the majority-sign share of its
non-zero turret commands, armed and dry pooled (floor 0.54–0.56), and the median |command| (1 = 180°/s).

| checkpoint | commands in one direction | median \|command\| |
|---|---|---|
| 567 save_32 | 0.66 / 0.63 | 0.17 / 0.17 |
| 570 save_36 | 0.54 / 0.54 | 0.13 / 0.15 |
| 580 save_5 → save_26 | 0.65 / 0.64 → 0.81 / 0.72 | 0.18 / 0.18 → 0.60 / 0.46 |
| 588 save_11 | 0.69 / 0.65 | 0.03–0.06 |
| 590 save_11 | 0.60 / 0.56 | 0.11–0.14 |
| 591 save_8 → save_11 | 0.74 / 0.69 → 0.62 / 0.60 | 0.27 / 0.16 → 0.16 / 0.13 |

The one-direction share does not set the good label apart from 580 save_5; the command's speed does. 557 and 562,
the labelled sweepers, have no sweep row in a match and are not on disk. 570 never swept in a match.

**Measured.** 562 save_15, train rules: a 360° oracle multiplies hits by 2.1–2.7, the sweep removed divides them
by 5–7, swapped panoramas change nothing (`R562/probes/sweep_origin.md`): the sweep was the search of a tank blind
off view. 588 save_5: the heads read the off-view side (step 2) and the command stays at chance. A σ cap brings
the sweep back through the mean command (529). 580's fast sweep comes with the potential in the reward and the
liquid-state restart together, never isolated.

**Missing, and its tool.**

| missing | tool | cost |
|---|---|---|
| the sweep read as a rotation, armed and dry apart, with and without an enemy in view | `match_metrics.py` sweep rows extended (`turret`, `out_of_shells`, `best_angle` are exported) | measurement code, free on the exports on disk |
| the sweep on the checkpoint step 3 validated | those rows; a match under `--acquire_oracle` for what the search still buys | matches (launch gate) |
| what makes 580 sweep fast | out of reach on saves on disk: its two differences from 570 are never apart | |

**Decision rule.** On the checkpoint step 3 validated, ≥ 3 saves: at 567 save_32's level ⟹ the developer plays and
the step closes on their words, no solution; above ⟹ the cause on that checkpoint, then the developer's solution.

### 5. The gun held low

**In game.** « tourne de la tourelle le canon bas » (557 save_14); good label, 567 save_32: « il a pas le canon
baissé ». Share of the armed tank-decisions with the gun axis under −5° of the horizon (chassis tilt included):

| checkpoint | armed gun under −5° |
|---|---|
| 557 save_14 | 0.68 / 0.65 |
| 567 save_32 | 0.26 / 0.18 |
| 570 save_36 → save_56 | 0.14 / 0.12 → 0.44 / 0.38 |
| 580 save_11 → save_26 | 0.74 / 0.64 → 0.19 / 0.17 |
| 588 saves 5–11, 590 saves 5–11 | 0.05–0.12 |
| 591 save_5 → save_8 → save_11 | 0.58 / 0.56 → 0.58 / 0.50 → 0.14 / 0.16 |

**Measured.** It comes and goes with the save under every lever read (561, 563, 568, 570, 571, 574, 575), and no
remedy ever aimed at it. Independent of the reserve both ways: emptied with a level gun (579 save_5, 588, 590),
low with the reserve kept (552 save_10, 574 save_20). A mean command, not noise: 580 save_11 deterministic −30.5°
against −13.0° sampled; armed 0.14–0.16 against 0.03–0.04 dry (`R580/probes/elevation_bias_timeline.md`). Not a
drift of the entropy floor: the mean is restored save to save (`R580/probes/elevation_mu_restoring.md`). The aim
potential pays raising a gun under −10° (+0.008 to +0.016). No link to the target's elevation (|corr| ≤ 0.08).
Leads: the target centred in the zoomed image (556 save_21, under 110 m), the zoom (570 save_36, zoom forced off:
gun 7° under the target).

**Missing, and its tool.**

| missing | tool | cost |
|---|---|---|
| whether it exists under the born-laid spawn once the reserve is kept (588 and 590 are armed for seconds) | `match_metrics.py`, `match_gun_reading.py` on the checkpoint step 4 validated | free once it has its match |
| the zoom state and the chassis tilt of the low-gun decisions | to build: two columns in `match.cpp`'s `_tanks.csv` | measurement code, then matches (launch gate) |
| how a mean command near 0 becomes −30° | the deterministic probe by error bucket on the save where it appears | a probe (launch gate) |

**Decision rule.** As step 4's, against 567 save_32's 0.26 / 0.18.

## Tests

Written before any code; launches through the launch gate.

- **Known answer of an instrument**, before any reading, stop if not met: a quantity rebuilt from an export equals
  the exported one; shuffled labels read zero within the stated se; `save_0` reads the random floor; an oracle
  episode reads the ceiling.
- **Label check**: every game reading ranks the labelled checkpoints as the developer did; a reading that does
  not is fixed before it judges a run.
- **Removal test of a stated solution** on recorded exports, at its limit value then at its proposed value, on
  every population where the problem is observed (skill `rl-hypothesis`). Step 1: firing minus holding 20° or more
  off turns negative beyond 2 se and stays positive beyond 2 se under 5° (`fire_vs_hold.py`; as trained, 588 save_5
  reads −0.021 ± 0.021 and +0.061 ± 0.023 on 256 episodes). A piece that changes the world or the episode end does not replay: it is
  read on an export played under it. A passed replay did not predict learning on run 577.
- **Training of a stated solution**, rule through the training gate, against the step's reference at equal index:
  the step's game reading on ≥ 3 saves beyond the match-to-match sd of both, the validity guard met, no row of an
  earlier step worse beyond the sd.
- **The developer plays** the save the game reading sends them; their words close the step.
