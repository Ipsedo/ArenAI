# Shell economy / reserve dump — timeline of what was tried (2026-10-23 → 2026-12-11)

Cross-run synthesis from `INDEX.md`, `docs/decisions.md`, `game_labels.md`, run notes 571 / 572.
Nothing launched. Asked by the developer on 2026-12-11: « il me faut une timeline de ce qu'on a
testé, des avancées et des regréssions […] le dump qui est revenu alors qu'on avait réglé ce pb
avant. Je me dis qu'on a pas trouvé la root cause du pb de mon économie ».

**Dump** = the starting reserve fired in the first ≈ 10 s. Two instruments, never comparable:
train-rule indicators (CSV, probe; refill at empty reserve until 2026-12-01) and the game match
(from 2026-11-25; « dry at 10 s » = share of living tanks with an empty reserve at 10 s, sides
1000 / 500).

## Era 1 — scarcity + costs, no refill (10-23 → 11-07), train-rule indicators only

| run | change | outcome |
|---|---|---|
| 430 | no regen, reserve 20 | dump: ~18 shells in ~7 s |
| 437 | empty reserve = suicide −1 | dump unchanged (20 shells at 0.82/s) |
| 465, 471, 487, 488, 490 | fire / shot cost (0.03–0.09, flat or $C(1-\varphi)$) | trigger extinguished |
| 489 | fire cost 0.03, p_init 0.5 | dump = fixed point (net / shell ≈ 0) |
| 474 | reserve 30 / +20 / max 60 | dump in 11 s, « dump = optimum » |
| 479 | empty-reserve death −1 | trigger extinguished in 100 k |

Arithmetic recorded then: 10-27 break-even hit ≥ 20 % vs ceiling 5–6 % ⟹ dumping rational;
11-02 « ammo dump = reward optimum ». Decisions: fire / miss cost removed 11-07, fire-rate
constraint refused 11-09, slow regen refused 11-06, long cooldown refused 10-25.

## Era 2 — refill at empty reserve, truncated (11-07 → 12-01), train-rule indicators

| run | change | outcome |
|---|---|---|
| 491–493 | respawn in place at empty reserve | head learns then extinction; dump persists (492) |
| 494 | bootstrap cut at truncation | **first « fixed »**: reserve 9.3 s, hit/shell 18 % |
| 495 | + entropy 0.01 | dump back |
| 499 | log α clamp | dump 3 s |
| 511 | no respawn at empty reserve | dump 2.3 s, collective dry equilibrium; reverted |
| 513 | economy 5 / 30 | dump resolved |
| 520 | discrete entropy target 0.01 | α_fire at floor, dump gone |
| 522 | + empty-reserve penalty −D/1000 | disarmed ~1 %, hit/shell 35–46 % |
| 526 | actor batch 2400 | kills via volume: dump |
| 543 | constant empty penalty 0.5 | dump not resorbed at D 250–450 |
| 550 | single advantage, penalty 0.25 | « KL and dump fixed » |

What the game match then showed (instrument validated 11-25): 552 s41 dry at 10 s 0.06 / 0.08
(reference), 553 s36 0.30 / 0.48 with over half of its hits after a free refill (« pourri en
jeu »), 556 s17 / s21 0.27 / 0.48, 557 s14 time alive dry 0.51 / 0.67, 561 s21 dry at 30 s
0.28 / 0.37, 563 s10 (nearest-enemy potential + λ 0.8) 0.91–0.94. Audit of 563 s15 (12-01): the
refill priced a shell at ≤ 0.04 raw against 0.3–0.6 per hit and its teleport delivered 53–58 % of
the hits ⟹ every « dump fixed » of this era was read under a rule where a shell is nearly free;
it never established restraint under the game rule.

## Era 3 — game shell rule in training, spaced spawn (12-01 →), judged by game match

| run | change (single variable unless said) | dry at 10 s, sides 1000 / 500 | reading |
|---|---|---|---|
| 564 / 565 | game rule + spaced spawn (confounded) | 565 s15 0.14 at side 1000 | reserve held at the trained side (probe side 300), dumped in ≈ 4 s on 97–99 % beyond it |
| 567 | frontier curriculum + geometric bins | s25 0.27 (side 1000); s32 dry at 30 s 0.67 | s25 saves shells with a stingy trigger; s32 label: aims and hits far, « vide sa reserve très vite » |
| 568 | aim shaping out of GAE, $c$ 100 | s11 0.84 / 0.94, s13 0.85 / 0.77 | dump (shaping = 0.86–0.90 of Var($\hat A$)) |
| 569 | per-head credit | ≡ 568 s6 (0.98 / 1.00) | dump; removed |
| 570 | $c$ 100 → 1 | s9 0.20 / 0.37, s19 0.24 / 0.31, s36 0.12 / 0.17 | lowest of the era |
| 571 | cubic aim response | s32 0.37 / 0.37, s48 0.24 / 0.30 | regression vs 570 s36; more shots ≥ 20° off axis (0.23 vs 0.03) |
| 572 | γ 0.998 → 0.9995 | no match | probe s24: no reserve effect; stopped at 804 k, decision rule unread |

Fact that reframes « réglé »: in **every** save of 570 and 571 the starting reserve (≈ 10 shells)
is fired in the first 10 s at side 500; what moves between saves is the share of tanks left dry,
i.e. whether the opening shots hit (dry tanks hit/shell 0.12 vs 0.58, balance $-1 + 2h$). 570
did not remove the salvo, it hit more with it.

## Diagnostics on 571 s48 (12-10 / 12-11)

- Collective gates (no shot ≥ 5° off or > 100 m; then ≥ 10° off only): reserve kept, hits per
  tank not higher (+0.40, +1.3 se at side 687).
- Half gate, alternating parity (side 687, 64 episodes): individual price exists, +1.19 hits
  (+2.9 se) / +0.60 return per tank, ≈ 0.16 per withheld shell, earned after 30 s; discounted
  +0.24 (+1.6 se) at γ 0.998, +0.44 (+2.3 se) at 0.9995. Per-tank return sd ≈ 5 per episode.
- Training removes waste shots (4.85 → 1.56 per tank in 0–10 s, saves 10 → 48, side 300), not
  mid shots (5.4 → 4.0).
- Withdrawn the same day: « the return pays the salvo », « the horizon is not the cause ».

## Reading

Constant across the three eras, read in the code at each commit: the reward pays a hit and
carries no term on a shell; firing pays for any $h > 0$ while the reserve holds only for
$h \ge 0.5$ (2 shells per hit; 0.20 in era 1). A shell's price is only the later hit it could
buy. Every change that « fixed » the dump moved something else: a substitute price (refill +
penalty, era 2), the trigger level (α_fire floor 520, shaping scale 570), or the hit rate of the
salvo (570). None was shown to make the policy price a shell. Measured the same evening on 571 s48 (root-cause note M16–M18): the critic prices a shell
0.054 raw (0.13 at reserve 8–10 in the opening), equal to its individual worth at the run's
discount (0.063); a hit is worth 0.48 raw to its shooter ⟹ break-even
$h^\ast = \lambda/(g+2\lambda)$ = 0.09–0.17 (0.20 at $\gamma$ 1), under the 0.5 that holds the reserve for
any finite shell price $\lambda$; the trigger is ordered by the expected
gain. The salvo follows the learning signal. Why a kept shell buys only ≈ 0.31 later hit (M19–M21,
2026-12-12): not the game — one tank in four given an oracle gun in the policy's arena lands
4.61 hits with its shots of after 30 s (policy 0.21–1.52), hits 0.78–0.88 per shell and never
empties ⟹ the dump is downstream of gun laying / target acquisition (hittable nearest out of
the main view on 0.62 of the time). Open: the confident waste shots, the 10 Hz leak of a closed
trigger, why the gun is not laid on a target that exists.

Regressions with an attributed trigger: 495 (entropy 0.01), 511 (no respawn), 553 (spatial aim,
game), 563 (nearest potential + λ 0.8, confounded), 568 / 569 ($c$ 100), 571 (cubic aim).
