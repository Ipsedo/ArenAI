# 571 save_48 — why the gun does not close the last 3° (2026-12-13, existing exports, nothing launched)

Question (developer, « Oui, mesure »): after the miss-cost removal test (573 `probes/save_16.md`) a gun 2–5° off its target is
still ≈ 3° off 1 s and 3 s later. Budget written first: no launch, readings < 1 min, stop at a named link or after three
readings. Exports `outputs/train_571_ppo_liquid/probes/save_48_side500_{det,sto}` (8 episodes each, side 500, 32 tanks) and
`save_48_side500_sto_feat`. Scratch `lay2.py`, `lay3.py`; committed `fine_error_readout.py` (31 s).

Population: armed, step ≥ 10, nearest = best-aligned living enemy (so the tracked target is unambiguous), same target at the
next decision (distance change < 1.5 m), 60–250 m, |pitch| < 8°. Command step = $18°\,a^3$ ($a$ = `act_canon_x`), « toward » =
its sign closes the yaw error. Shell path = low ballistic arc against the height map (`fire_line_clearance.py` geometry).

Ruled out, deterministic export:
- **Target and chassis drift**: median 0.07–0.14° per decision in the gun frame (≈ 1°/s).
- **Actuation**: realised gun turn = 0.88 × commanded step, corr 0.98 (sampled 0.92).
- **Turret speed**: 18° per decision available, 1.8–5° needed.

Terrain (environment fact, same order as 570 §6): the shell path to that target is blocked on 0.18 of decisions at 60–100 m
and 0.40 at 100–250 m (sampled 0.16 / 0.48); on blocked targets the command is toward on 0.48–0.58 = chance — the policy
does not lay on a target it cannot reach. Far-aim counts on « the nearest » mix reachable and unreachable targets.

Reachable targets only (clearance > 1 m), deterministic (sampled in brackets):

| distance | yaw error | n | command toward | closing commanded, median °/dec | needed ° | error 1 s later, median | within 1° 1 s later |
|---|---|---|---|---|---|---|---|
| 60–100 m | 1–3° | 867 | 0.54 (0.61) | +0.00 (+0.02) | 1.9 | 2.7° | 0.17 |
| 60–100 m | 3–10° | 683 | 0.73 (0.73) | +0.63 (+1.54) | 4.6 | 3.2° | 0.14 |
| 100–250 m | 1–3° | 292 | 0.60 (0.56) | +0.01 (+0.01) | 1.8 | 2.3° | 0.27 |
| 100–250 m | 3–10° | 290 | 0.80 (0.68) | +2.29 (+1.90) | 5.0 | 3.3° | 0.18 |

- **Named link**: beyond 3° the command turns toward the target and closes; under 3° it is null in the median and blind to the
  side (0.54–0.60, chance 0.50). The gun stops ≈ 3° short; from 0–1° it is back at 1.5° a second later (all targets).
- Where 3° sits: hit / shell by gun-to-target angle at the shot, deterministic, 60–100 m: 0.80 / 0.69 / 0.60 / 0.38 at 0–1 /
  1–2 / 2–3 / 3–5° — a shot 2–3° off still clears the reserve's 0.5; 100–150 m: 0.61 / 0.59 / 0.26 / 0.09; 150–250 m:
  0.66 / 0.51 / 0.28 / 0.11. The stop is where the 60–100 m shot stays sustaining (reading, not an established cause).
- **What the aim head receives** (`fine_error_readout.py`, sampled feat export, rule written in the script: head-input yaw
  RMSE ≥ 1.2° at 100–150 m ⟹ the error is not there; controls met: shuffled R² 0.00, μ from head inputs R² 1.000): yaw RMSE
  1.59 / 1.62 / 1.82 / 2.13° at 0–60 / 60–100 / 100–150 / 150–250 m for a target sd of 2.03–2.17° (R² 0.39 / 0.42 / 0.30 /
  0.03); pitch 1.49 / 1.04 / 1.20 / 1.39°. **Rule met: not there** — beyond 150 m the head inputs carry nothing of the side
  within 5°. The command follows what they carry (corr(μ, decoded) −0.49 to −0.65). Same level as 570 s36 before the cubic
  command (1.5°, R² 0.45–0.47): the cubic command quietened the gun, not the reading.
- With 570 §11 (the same frames train a from-scratch encoder to 0.88°): the image carries the fine error, the vision trained
  by the reward does not extract it. The remaining link is on the learning side; no environment link survives
  (drift, actuation, speed, terrain measured).
- Scope: one run, one save, train rules; exported errors carry the one-frame gun lag (≈ 0.1° for this gun's 0.3°/dec motion).

## Leads outside the network (2026-12-13 late; the developer: « on ne touche plus au réseau de neurones […] Cherche d'autres trucs »)

Prior chain reused, not re-measured: 570 `probes/save_36_far_cause.md` §17–§19 — under 100 m the event reward is flat inside
± 2° of yaw (hit 0.75 / 0.72 / 0.73 / 0.75 at 0–0.5 / … / 1.5–2° at 60–100 m), so nothing in the signal asks for a finer
yaw at the trained distances; §18: opening the far sides does not tighten it (s56 / s72); §20 lead L2 (shot dispersion
with gun speed) is moot since the cubic command (gun motion 0.3°/dec).

Candidate tested: **hit paid by its precision** — hit reward × $w(\rho)$, $\rho = d\,\sin(\text{gun-to-target angle at the
shot})/3.75\,\text{m}$ (aim-line offset at the target over the tank half-size; proxy: the exported `group_miss` of a hit is
3–7 m whatever the aim, it measures the hull surface to the chassis origin), $w$ normalised to mean 1 over hits (mean hit
reward unchanged). Scratch `graded_hit.py` on `save_48_side500_sto_feat` (32 ep., sampled), 1.3 s. Rule written before the
reading: signal present iff the credit of a fine correction toward the target is ≥ +2 se at 60–100 m and above today's.

Reward of a shot by gun error at the shot, target < 100 m (0–1 / 1–2 / 2–3 / 3–5°): today 0.379 / 0.359 / 0.313 / 0.241;
graded ($w = 1-\rho$) 0.867 / 0.534 / 0.230 / 0.068; limit (inner quarter only) 2.149 / 0.073 / 0.012 / 0.005. Target
100–250 m: today 0.264 / 0.222 / 0.120 / 0.065; graded 0.445 / 0.091 / 0 / 0.

Credit of a fine correction (slope of the 3 s critic-free return on the turret exploration noise signed toward the target,
per sd; armed, nearest = best-aligned, same target; mean of per-episode slopes):

| cell | n | today | graded | limit |
|---|---|---|---|---|
| 60–100 m, error 1–3° | 4 065 | +0.069 (+2.4 se) | +0.124 (+3.4 se) | +0.226 (+3.9 se) |
| 60–100 m, error 3–6° | 2 093 | −0.077 (−2.0 se) | −0.080 (−1.5 se) | −0.085 (−1.1 se) |
| 100–250 m, error 1–3° | 1 725 | −0.031 (−1.5 se) | −0.037 (−1.5 se) | −0.066 (−1.6 se) |
| < 60 m, error 1–3° | 1 787 | +0.004 (+0.1 se) | −0.024 (−0.4 se) | +0.028 (+0.2 se) |

- Rule met at 60–100 m (× 1.8, limit × 3.3). **No effect at 100–250 m nor under 60 m** ⟹ partial: by M6 the lever does not
  pass on every population of the symptom; reported as a lead, not put as an option. Whether a yaw reading sharpened at
  60–100 m carries to far targets is a learning claim no replay decides.
- The negative credit at 3–6° (turning toward the tracked target is credited against, today and graded) is not explained.
- Not re-opened: curriculum toward far sides (570 §18), miss cost (573 note), resolution / zoom (570 §10–§11: not the bound).

## Reward leads, several at once (2026-12-13 night; the developer: « c'est qu'il y a un problème plus général dans la récompense, cherche plusieurs pistes »)

Circle named first (prior notes: `comparisons/2026-11-30_reward-landscape-557-558.md`, same question asked on 11-30;
`comparisons/2026-12-11_shell-economy-dump-timeline.md`): the event reward $3\,d_{dealt} + k - d_{recv} - D$ has not changed
since `34d2928d` (11-10); everything varied around it is (a) a price on the shot or the reserve — fire / miss cost, empty
penalty, refill, starvation — each extinguished the trigger or moved the dump, (b) a state signal for the aim — the aim
potential, ≥ 8 trials then four forms from 11-30 to 12-06, off in practice since $c$ = 1. Never varied: what one hit is worth.

Reward read at HEAD: a hit pays 3 × damage / the health of the **part** hit — chassis 10 points ⟹ 0.3, wheel / turret /
canon 5 points ⟹ 0.6; the tank dies when any part is at 0. Scratch `part_pay.py`, `reward_variants.py` on
`save_48_side500_sto_feat` (32 ep., sampled; 7 221 single hits, reward found at the landing step for 0.95), < 3 s each.

New fact — **the hit pays more off the centre**: hits 0.575 chassis / 0.347 small part / 0.078 kill, mean 0.495. Reward per
hit (kill excluded) by gun-to-chassis-centre angle at the shot, 0–1 / 1–2 / 2–3 / 3–5°: 0.356 / 0.404 / 0.421 / 0.460 under
60 m, 0.381 / 0.413 / 0.417 / 0.440 at 60–100 m (se 0.005–0.009), small-part share 0.19–0.26 → 0.46–0.54; aiming 1–3° above
the centre (turret) 0.447–0.479 per hit against 0.341–0.359 at the centre. Reward per **shot**: under 60 m 0.408 / 0.425 /
0.399 / 0.365 (maximum at 1–2°), 60–100 m 0.366 / 0.359 / 0.290 / 0.210 ⟹ inside 2–3° the premium of the small parts cancels
the hits lost. Every aim error of the knowledge base, and the aim potential, are measured to the chassis centre.

Variants replayed, rule written before (lead iff the credit of a fine correction at 60–100 m gains ≥ 1 se unit over today,
or the far cell turns positive). Credit in se units, 3 s return: fine correction 60–100 m · fine correction 100–250 m ·
firing near aligned · firing far 2–5° · firing at nothing:

| variant | 571 s48 | 573 s16 |
|---|---|---|
| today | +2.4 · −1.5 · +2.5 · −0.5 · +1.2 | +1.9 · −0.8 · +1.1 · +1.0 · +1.0 |
| no kill bonus (kill = 0.15 / 0.13 of the positive reward) | +1.9 · −1.6 · +2.3 · −0.3 · +1.1 | +1.5 · −0.7 · +1.1 · +0.9 · +1.4 |
| same pay for every part | +2.4 · −1.2 · +2.5 · −0.7 · +1.2 | +2.1 · −0.6 · +1.3 · +0.8 · +0.9 |
| hits and kills only (damage taken + death = 0.30 of Σ\|r\|) | +2.2 · −1.3 · +2.4 · −0.6 · +0.9 | +1.7 · −0.7 · +1.6 · +0.4 · +0.2 |
| hit paid by its precision (section above) | +3.4 · −1.5 | – |

- **None of the three is a lead**: the kill bonus carries signal (removing it lowers the credit), the damage taken is not
  the noise, equal pay per part moves nothing in the trainer's credit although the premium exists.
- Standing: only « hit paid by its precision » moves the credit, at 60–100 m only; miss cost discarded (573 note).
- Why event-reward variants have so little grip: a reward is non-zero on 0.012 of decisions (positive on 0.006) in this
  export; 11-19 rule recorded then: credit on events alone caps near a correlation of 0.02 for the turret.

## Dense bell on the shell's passing distance (2026-12-13 night; the developer: « une sorte de cloche autour de chaque ennemi qui décroit avec la distance de l'obus […] pour être négatif si l'obus est loin de tout »)

Prior: the miss-distance shot reward existed 07-21 → 11-06 (`comparisons/2026-11-02_ammo-dump-is-the-reward-optimum.md`:
tolerance 10 m + 6°·D = 68 m at D 550, a 26 m miss paid 0.068 against 0.1 for a hit ⟹ a shot bonus; run 477 centred
version ⟹ mute trigger). Recorded law (11-04): mean value of a shot negative ⟹ trigger absorbed to 0 (465, 471, 487),
positive ⟹ dump. The candidate differs by its width (metres, not tens of metres) and its negative floor.

Candidate, added to today's reward, per shell: $B(d) = (A + c)\,e^{-d^2/2\sigma^2} - c$, $A$ = 0.3, $\sigma$ the width, $c$ the
floor. Scratch `bell.py` ($d$ = exported closest approach, 3–7 m for any hit: grades near misses only) and `bell_line.py`
($d$ = passing distance of the gun line to the best-aligned enemy's centre at the shot: grades hits too). Exports 571
`save_0_side300_sto`, `save_2_side300`, `save_4_side300`, `save_48_side500_sto_feat`. Rules written before the reading:
aim signal iff the fine-correction credit at 60–100 m is ≥ +3.4 se and the far one ≥ +1 se; extinction flag iff the mean
value of a fired shot is < 0 on the untrained save.

`bell_line.py`, credit in se units (3 s return), save_48 unless said:

| | today | 2 m, floor 0 | 2 m, floor −0.02 | 2 m, floor −0.1 | 4 m, floor −0.1 |
|---|---|---|---|---|---|
| fine correction 60–100 m | +2.4 | +2.4 | +2.4 | +2.6 | +1.9 |
| fine correction 100–250 m | −1.5 | −1.1 | −1.1 | −1.2 | −1.2 |
| firing, near and gun < 2° | +2.5 | +3.1 | +3.1 | +3.1 | +3.0 |
| same, save_4 | +3.8 | +5.2 | +5.2 | +4.9 | +5.0 |
| firing, far and gun 2–5° | −0.5 | −0.8 | −1.0 | **−2.1** | −1.8 |
| firing at nothing within 5° | +1.2 | +1.0 | +0.6 | −0.8 | −0.6 |
| same, save_4 | −2.9 | −3.1 | −3.3 | −4.3 | −3.7 |
| mean value of a shot, save_0 (hit / shell 0.071) | +0.034 | +0.052 | +0.033 | **−0.042** | +0.003 |
| same, save_2 | +0.063 | +0.089 | +0.071 | −0.002 | +0.048 |

- **Aim rule not met**: the credit of a fine turret correction does not rise (+2.4 → +2.4 / +2.6), the far one stays ≤ 0.
  With `bell.py` (closest approach) it falls to +2.0 / +2.1: paying near misses like hits flattens the hit.
- **Trigger sharpened**: firing aligned is credited more (+2.5 → +3.1, early +3.8 → +5.2); with a floor of −0.1 firing far
  and misaligned becomes discouraged (−0.5 → −2.1 se) and firing at nothing is no longer encouraged — what the flat miss
  cost alone did not do (573 note).
- **Extinction flag** at floor −0.1 with the 2 m bell (mean shot −0.042 on the untrained save, −0.002 at save_2); none at
  −0.02 (effect on far shots halved, −1.0 se) nor with the 4 m bell (+0.003: at the edge).
- Verdict: partial — acts on the trigger, not on the fine lay; reported, not put as an option (M6). Policy not retrained.
- **Correction of the 573 note**: the trigger extinctions of runs 465, 471, 487 happened under scarcity without refill
  (timeline note, era 1), not under the refill rule; the « no extinction predicted » of the miss-cost replay is therefore
  contradicted by history and stands only as « the one-decision credit does not show it ».

## The bell improved for the aim: peak in a well, then read at every decision (2026-12-13 night; the developer: « tu as mon idée, améliore là pour régler la visée »)

Why the narrow bell left the aim untouched: 0.71–0.83 of misses pass > 10 m from any enemy (median 24–35 m) ⟹ flat floor,
no direction to correct. Rules written before each reading: aim met iff the fine-correction credit is ≥ +3.4 se at
60–100 m and ≥ +1 se at 100–250 m; firing far and misaligned ≤ −2 se; mean shot > 0 on the untrained save; for step 2,
trigger credits within 1 unit of step 1.

**Step 1 — peak in a well, on the shell** (`bell2.py`): $R(d) = A\,e^{-d^2/2\sigma_1^2} - c\,(1 - e^{-d^2/2\sigma_2^2})$, $d$ the
passing distance of the gun line to the best-aligned enemy's centre at the shot. Best variant: replaces the damage pay of a
hit (kill kept), $A$ 1.0, $\sigma_1$ 2 m, $c$ 0.1, $\sigma_2$ 15 m (mean value of a hit 0.53). save_48, credit in se units, today →
variant: firing near aligned +2.5 → +4.2 (save_4 +3.8 → +6.8), firing far within 1° +3.2 → +5.7, firing far 2–5° −0.5 →
−2.0, firing at nothing +1.2 → −1.0; mean shot on the untrained save +0.023 (today +0.034; flat floor −0.1: −0.036).
**Fine correction: +2.4 → +1.9, far −1.5 → 0.0 — aim rule not met by any shell-attached variant** (8 tried): one
decision of turret noise moves the passing point by 0.1–0.7 m, the 11-19 cap again (credit on events alone ≈ 0.02).

**Step 2 — the same bell at every decision** (`bell3.py`, `bell3b.py`): $\Phi_t = e^{-d_t^2/2\sigma_p^2}$ on the shell that
would be fired now, $F_t = \gamma\Phi_{t+1} - \Phi_t$, signal = 3 s return of step 1 + $w F_t$. save_48, $\sigma_p$ 2 m:

| weight $w$ (share of the variance) | fine 60–100 m | fine 100–250 m | 3–10° | fire near aligned | fire far < 1° | fire far 2–5° | fire at nothing |
|---|---|---|---|---|---|---|---|
| today's reward | +2.4 | −1.5 | −1.4 / −0.3 | +2.5 | +3.2 | −0.5 | +1.2 |
| 0 (step 1 alone) | +1.9 | +0.0 | −0.8 | +4.2 | +5.7 | −2.0 | −1.0 |
| 3 (0.05) | +2.8 | +0.7 | −0.1 | +3.9 | +4.7 | −1.8 | −0.6 |
| 10 (0.38) | **+3.6** | **+1.4** | +1.0 | +2.5 | +2.6 | −1.3 | −0.1 |
| 30 (0.84) | +3.8 | +1.7 | +1.9 | +0.9 | +1.0 | −0.7 | +0.5 |
| 100 (0.98) | +3.7 | +1.7 | +2.2 | +0.1 | +0.3 | −0.2 | +0.8 |

$\sigma_p$ 4 m: far aim higher (+2.2 at $w$ 10), fine 60–100 m lower (+2.6).

- **The trade-off of the lineage, measured in one table**: the aim term and the shell term share one signal; aim credit
  rises with $w$ while the trigger's falls to nothing (run 568: aim term at 0.86–0.90 of the variance, reserve dumped;
  run 570: 0.0007, no aim signal). At a share ≈ 0.4 the aim rule is met and the trigger sits at today's level with the
  waste signs right; the « within 1 unit of step 1 » rule is not met, nor « far misaligned ≤ −2 » (−1.3).
- Weights are not transferable to the trainer (its advantage uses the critic, the replay a critic-free 3 s return): the
  quantity to carry is the share of the variance.
- Family: step 2 is the aim potential again (≥ 12 trials). New in it: metric narrow shape (slope in the last degrees,
  where the knee of 15° has 0.56 × the credit per degree), a middle share never trained, and a priced shot (step 1).
- Not established: any learning. Verdict: lead with a measured trade-off, not put as an option (pre-stated rules met in
  part); refused levers it touches — separate aim credit (2026-11-24), per-head credit (removed 2026-12-06) — not proposed.
