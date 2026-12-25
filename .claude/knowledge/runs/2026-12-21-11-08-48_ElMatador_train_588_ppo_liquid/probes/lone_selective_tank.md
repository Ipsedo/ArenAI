# train_588 saves 5 and 20 — one tank alone under an imposed selective trigger

Follow-up of `f0_gated_half.md`: what a single tank that holds its off-axis shots earns among 31 free ones. Run 588
(`d7bac787`), save_5 (135 k) and save_20 (540 k), measured 2026-12-25 20:32 – 21:52, probe built at `f45ea353`,
`--fire_under 5 --fire_under_tanks 1 --spawn laid_drawn --spawn_side 550`, 32 tanks, 10 shells, sampled, 256 and 192
episodes. Exports `save_5_side550_laid_drawn_lone5_256ep`, `save_20_side550_laid_drawn_lone5_192ep`, and ungated
`save_20_side550_laid_drawn_64ep`. Side 1000 not run (over 400 episodes needed to decide).

## Verdict

Rule written before the launch: the lone tank earns more beyond 2 se ⟹ the pay already asks for the selective trigger
and the block is in how the trigger learns; within 2 se ⟹ the reward and the episode end do not ask for it.

**First branch at save_5 (+0.54 ± 0.21, 2.6 se); undecided at save_20 (+0.35 ± 0.26, 1.3 se).** The two saves do not
differ from each other (0.19 ± 0.33). Their weighted mean, not in the rule, is +0.46 ± 0.16.

## Readings

Lone − free = mean over episodes of the within-episode difference, ± se (`rl-hypothesis/scripts/gated_vs_free.py`).

| per tank-episode | save_5 | save_20 |
|---|---|---|
| return, γ 0.998: lone / free | 2.346 / 1.806 | 2.522 / 2.176 |
| lone − free | +0.540 ± 0.211 | +0.345 ± 0.260 |
| lone − a tank of an ungated world | +0.534 ± 0.207 (ungated 1.812) | +0.353 ± 0.254 (ungated 2.169) |
| of lone − free: own hits (3 × damage) | +0.348 ± 0.157 | +0.370 ± 0.204 |
| own kills | +0.084 ± 0.032 | +0.070 ± 0.044 |
| damage received and death | +0.108 | −0.102 |
| aim potential, the payment at the episode's end included | +0.001 ± 0.017 | +0.008 ± 0.019 |
| hits | +1.28 ± 0.40 | +1.45 ± 0.56 |
| kills | +0.116 ± 0.035 | +0.097 ± 0.051 |
| shells fired | +0.24 ± 0.83 | +1.44 ± 1.20 |

Known answers: gated shots at 5° or more 0 of 4 829 and 0 of 4 079; hits of the shots file equal the rewards file's
(46 868, 42 479); labels shuffled within the episode, return +0.012 ± 0.194 and +0.010 ± 0.218.

- The gain is not the payment at the episode's end, which the aim potential carries.
- The free neighbours earn what a tank of an ungated world earns: the lone gate leaves the world as it is.
- The price of single shots (`../../../comparisons/2026-12-25_opening-fire-and-trigger-push.md`) times the free tanks'
  own shots at 5° or more (4.5 at 5–20°, 2.1 at 20° or more, save_5) predicts +0.16 ± 0.12 against +0.54 ± 0.21
  measured: 1.6 se apart, a lead and not a fact.

## Scope

The gate reads the true angle and holds for the whole episode; no policy trained under it. One seed.
