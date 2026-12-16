# Dense simulated-shot reward and shell cost paid at landing, removal test on 570 (2026-12-16)

The developer's two pieces (2026-12-16): « le reward dense doit etre une simulation du tir qui note
a quel point on peut potentiellement toucher une cible (tenant compte du relief), pour le cout
d'obus il faut qu'il soit calcule a l'impact avec une penalité systematique et une recompense selon
la distance de l'impact face a la cible potentielle ». Forms fixed by their answers: the note is a
smooth bell, paid while the tank holds a shell; the cost's distance is the closest approach of the
shell to the nearest enemy.

Reward replayed, per tank and decision:

$$r' = r + w\,a\,q + \sum_{\text{shells landing}} \big(A\,g(d) - c\big)$$

- $r$: the run's reward; $a$: 1 while the tank holds a shell.
- $q = e^{-m^2 / 2 s_q^2}$, $m$ the passing distance of the shell that would leave now (ballistic
  arc, every living enemy continued at its velocity, the enemy it passes closest to), 0 when the
  terrain blocks the arc ([method](save_36_reward_ideas.md), §4); $w$ its weight.
- $g = e^{-d^2 / 2 s_g^2}$, $d$ the closest approach of the real shell to the nearest enemy (export
  `group_miss`; 3–7 m for a hit); $A$ its height, $c$ the penalty of every shell.

Instrument `.claude/skills/rl-hypothesis/scripts/dense_shot_shell_cost_replay.py` (5 s, no launch),
on the exports and with the credit of [the muzzle note](save_36_muzzle_weight.md): saves 0 / 2 / 19
at side 500 on poses one frame late, save_36 on true poses (16 episodes); se robust inside a tank
life, episodes all / even / odd; trigger cells by the calibrated hit probability of that note.
Aim cells: gun noise toward the nearest enemy, armed, under 100 m — turn (30–150° off), fine lay
(< 5°), instant and held over 10 decisions. Scope: recorded policies, not retrained.

Rules stated before the reading. Dense: turn and fine lay (instant or held) credited beyond +2 se
at save_36 on all episodes and each parity, and on all episodes at saves 2 and 19. Cost: shots
under 0.3 charged beyond −2 se at saves 2 / 19 / 36, shots above 0.5 paid beyond +2 se at save_36,
mean shell of saves 0 and 2 paid 0 or more.

Known answers: at $w = A = c = 0$ the trigger cells equal the muzzle note's $w = 0$ column at the
four saves (save_36: −1.6 / −1.3 / −1.0 under 0.3, +5.7 / +4.5 / +3.7 above 0.5). The gun noise
moves the gun toward the nearest enemy at the next decision in the turn cell (−16.7 / −10.2 /
−21.8 se on |yaw|) and not in the fine-lay cell (−0.9 / +0.0 / −1.3 se).

## Dense note

Credit at save_36, se, all / even / odd ($s_q$ = 8 m; 2 and 4 m read lower):

| | run's reward | $w$ 0.003 | $w$ 0.01 | $w$ 0.03 | the note alone |
|---|---|---|---|---|---|
| turn | +0.3 / −0.1 / +0.6 | +0.3 / −0.1 / +0.6 | +0.4 / −0.0 / +0.7 | +0.5 / −0.0 / +0.8 | +1.4 / +0.3 / +1.6 |
| turn, held | +0.7 / +0.6 / +0.4 | +0.8 / +0.6 / +0.5 | +0.8 / +0.6 / +0.5 | +1.0 / +0.7 / +0.6 | +1.8 / +0.9 / +1.6 |
| fine lay | +0.5 / +0.7 / +0.0 | +0.5 / +0.7 / +0.0 | +0.5 / +0.7 / +0.1 | +0.6 / +0.7 / +0.1 | +1.1 / +0.4 / +1.1 |
| fine lay, held | +0.4 / +0.1 / +0.5 | +0.4 / +0.1 / +0.6 | +0.5 / +0.1 / +0.6 | +0.6 / +0.1 / +0.7 | +1.8 / +0.5 / +2.2 |

- The note alone at saves 2 / 19 (all episodes, 8 m): turn +0.3 / +1.4, fine lay +1.4 / −2.0.
- Mean note of an armed decision at 2 / 4 / 8 m: 0.009 / 0.030 / 0.082 at save_0, 0.063 / 0.139 /
  0.223 at save_36. At 30° off and 60 m the simulated shell passes at 30 m: an 8 m bell reads
  0.001 there (arithmetic), the note is flat through the turn.
- The note alone charges the trigger at save_0 (−2.0 to −2.6 se, all episodes): the last shell
  ends the rent. No effect at save_36 (≤ 0.6 se).

Verdict: fails at the limit on the turn. Fine lay undecided: its cell does not return the known
answer of the gun noise on this export (median passing distance in the cell 3.8 m, mean note
0.65, 0.25 of its arcs blocked).

## Shell cost at landing

| | save_0 | save_2 | save_19 | save_36 |
|---|---|---|---|---|
| hit / shell | 0.015 | 0.129 | 0.344 | 0.375 |
| $H$ | 0.42 | 0.46 | 0.49 | 0.47 |
| mean $g$, $s_g$ 4 m | 0.021 | 0.108 | 0.233 | 0.321 |
| mean $g$, $s_g$ 8 m | 0.072 | 0.246 | 0.468 | 0.538 |

Mean pay of a shell = hit / shell × $H$ + $A$ × mean $g$ − $c$: 0 or more up to $c$ = 0.008
($A$ 0.1, 4 m) to 0.028 ($A$ 0.3, 8 m) at save_0, 0.071 to 0.134 at save_2.

Credit of the trigger's noise under 0.3, se, all / even / odd ($s_g$ 4 m):

| $A$, $c$ | save_2 | save_19 | save_36 | mean shell of save_0 |
|---|---|---|---|---|
| 0, 0 | −1.1 / −0.2 / −1.4 | +0.3 / −0.6 / +0.8 | −1.6 / −1.3 / −1.0 | +0.006 |
| 0.1, 0.02 | −1.1 / −0.1 / −1.4 | −0.0 / −0.8 / +0.6 | −2.3 / −1.8 / −1.4 | −0.012 |
| 0.1, 0.05 | −1.3 / −0.2 / −1.6 | −0.6 / −1.2 / +0.2 | −3.6 / −2.7 / −2.4 | −0.042 |
| 0.1, 0.1 | −1.5 / −0.4 / −1.7 | −1.8 / −2.0 / −0.6 | −6.0 / −4.3 / −4.2 | −0.092 |
| 0.3, 0.1 | −1.3 / −0.2 / −1.6 | −1.3 / −1.8 / −0.3 | −4.9 / −3.6 / −3.3 | −0.087 |
| 0.3, 0.3 | −2.1 / −0.9 / −2.0 | −5.6 / −3.7 / −4.2 | −14.2 / −9.5 / −10.7 | −0.287 |
| the bell alone | −0.4 / +0.4 / −1.1 | +0.5 / −0.1 / +0.6 | −0.2 / −0.5 / +0.2 | +0.021 |
| the price alone | −0.8 / −0.9 / −0.4 | −4.6 / −2.8 / −3.6 | −10.9 / −7.9 / −7.5 | −1.000 |

- The shot above 0.5 stays paid at save_36 for every finite pair (+4.6 to +6.7 se, all episodes);
  the price alone charges it (−7.3 / −5.9 / −4.6).
- At $s_g$ 8 m the bell alone pays the shot under 0.3 at save_36 (+2.3 / +1.2 / +2.0).
- No pair credits the turn or the fine lay beyond 2 se replicated on both parities.

Verdict: no pair of the grid passes. Charging the shot under 0.3 asks $c \ge 0.05$ at save_36 and
0.3 at save_19, and no value up to 0.3 does it on both parities at save_2; the mean shell of save_0
bears 0.008 to 0.028. The mean shot of an untrained policy is a shot under 0.3.

Limits: saves 2 and 19 hold 4 episodes; saves 0 / 2 / 19 are on poses one frame late; save_0 has
7 armed decisions above 0.5. The condition on the mean shell does not rest on a se.
