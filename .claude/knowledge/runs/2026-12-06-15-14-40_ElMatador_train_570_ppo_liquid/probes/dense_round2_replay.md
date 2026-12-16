# Five whole dense rewards of idea-scout, round 2, replayed on 570 (2026-12-16)

Removal test T1 of plan `2026-12-16_dense-reward`, R1 second round (developer: « je sèche niveau idées »). Instrument
`.claude/skills/rl-hypothesis/scripts/dense_round2_replay.py` (29 s, no launch), same exports, cells and rule as
`dense_candidates_replay.md`; kernel blur $b = 0$; $\pi(r)$ the settled-gun hit chance of save_36 (0.97 / 0.93 / 0.81).
Known answer met (run's reward: aligned < 100 m +2.8 se, 20° off +0.5 se).

**None of the five passes at its limit. Every one charges the shot 20° off; none credits the fine lay under 100 m nor
keeps the aligned shot paid; the turn 60–100 m is credited at save_36 alone by A and E (+2.3 se).**

$s$ shells left / 30, $P$ union over visible enemies of $\exp(-m^2 / 2h^2)$, $m = r \tan e$, $D$ damage dealt.
A « firepower in hand » $sP + D$; B « perfect gunner's clock » $s \sum_j c_j \pi(r_j) e^{-\tau_j / 0.5\,s}$ + D;
C « every halving pays the same » $s \sum_j w_j c_j \ell_j + D$; D « firepower as a potential » $D + \gamma\Phi' - \Phi$,
$\Phi = sP$; E « ready-gun stream » $[\text{can fire}]\,P + D$. No kill, received or death term.

## At the limit, save_36 side 500, all / even / odd episodes, se

| cell | A | B | C | D | E |
|---|---|---|---|---|---|
| turn 0–60 (held) | +1.5 / +1.1 / +1.0 | +1.2 / +0.3 / +1.3 | +0.9 / +0.1 / +1.0 | −0.5 / −0.4 / −0.3 | +1.0 / +1.1 / +0.4 |
| turn 60–100 | +2.3 / +2.4 / +0.9 | +0.7 / −0.1 / +1.1 | +0.2 / −0.5 / +0.9 | −0.2 / +0.2 / −0.4 | +2.3 / +2.3 / +1.2 |
| lay 0–60 | −0.7 / +0.3 / −1.1 | −0.2 / −0.5 / +0.3 | +0.0 / −0.3 / +0.4 | +0.5 / +1.1 / −0.4 | −0.6 / +0.2 / −1.1 |
| lay 60–100 (held) | +1.7 / +0.9 / +1.8 | +1.2 / +0.4 / +1.6 | +1.5 / +0.8 / +1.6 | −0.2 / −0.3 / −0.0 | −0.1 / −0.9 / +1.0 |
| lay 100–150 | +2.4 / +1.6 / +1.8 | +1.4 / +0.3 / +1.9 | +1.3 / +0.3 / +1.6 | −0.7 / −1.0 / −0.1 | +2.1 / +1.6 / +2.1 |
| fire aligned < 100 m | +0.2 / +0.4 / −0.2 | −0.5 / +0.4 / −1.2 | +0.4 / +0.8 / −0.7 | +1.1 / +2.3 / −0.8 | −3.2 / −2.1 / −2.4 |
| fire aligned 100–150 m | −1.1 / −0.6 / −1.0 | −2.3 / −0.7 / −2.7 | −1.2 / −0.2 / −1.3 | +1.1 / +1.0 / +0.6 | −3.7 / −2.8 / −2.8 |
| fire 20° or more off | −2.9 / −1.8 / −2.5 | −5.2 / −5.0 / −2.6 | −5.5 / −4.7 / −3.1 | −2.1 / −1.6 / −1.3 | −3.4 / −2.4 / −2.5 |
| fire at a decor shape | −0.8 / −1.5 / −0.3 | −4.4 / −4.0 / −2.5 | −4.1 / −3.7 / −2.2 | −0.8 / −1.5 / −0.3 | −0.3 / −1.2 / +0.5 |
| fire at an empty centre | −0.8 / −0.3 / −1.6 | −0.8 / −0.2 / −1.0 | −1.0 / −0.2 / −1.3 | −0.8 / −0.3 / −1.6 | −0.2 / +0.1 / −0.8 |

Cells passed by the rule (save_36 and save_9 or save_19): fire 20° off, all five. At save_36 alone: turn 60–100 and
lay 100–150 (A, E), decor shape (B, C). Save_56 and side 1000: no lay or turn cell beyond 2 se replicated; E charges the
aligned shot < 100 m (−4.0 se at save_56). Far cells (150–250 m) unreadable at side 500.

## Archive (agent `archivist`, 12-16)

None trained. New: the $n/N$ weight (only gates $[n > 0]$ were tried), a reward with no death or received term (never
trained; replays without death on 570 / 571 / 573 / 574 fail too). The $n/N$ income prices each shot at $\kappa P / N$
per remaining decision, E at $\kappa P$ per cooldown decision: the family of the adaptive fire cost refused 2026-11-09
(`docs/decisions.md`). A, B, C, E are non-potential aim incomes (refused 2026-11-11, weakened by later rows).

## Reading

Eight whole dense rewards of two rounds, at their limit, on the same exports: the fine lay under 100 m credited by none,
the shot 20° off charged by all, the aligned shot kept paid by none. The level itself answers one decision of gun noise
(+0.5 / +2.9 / +4.5 se, `dense_candidates_replay.md`); the λ-return (γ 0.998, λ 0.95) does not carry it to 2 se.
