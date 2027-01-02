# Idle duel with images, the gun's height during the sweep is not what holds the rung

2027-01-02, `idle_duel_019` save_19 and save_20 (190 k and 200 k index), played deterministically, born 30° or more off, drawn sites:
the command of the 200 k readings, seeds 9101–9108, 256 duels per save and condition. Two conditions: as played, and
`--held_elevation_deg 40` (the agent's elevation command replaced by 0 while the target is over 40° off the gun in yaw; the stabilised
gun keeps the height it was laid at, which is the target's). Binary of `1a691aff`, saves trained at `9770bb8d`. Rule written before the
launch, applied as written. Raw data: `outputs/idle_duel_held_elevation_2027-01-02/`. Reading scripts disposable, not in the repo.

## Verdict

**Lead 3 of `2027-01-01_rival-causes-image-duel.md` is refuted as what holds the rung. With the gun's height held during the sweep the
gun arrives at the target's height (within 4° in 0.91 of the duels against 0.67) and nothing follows: killed 0.820 against 0.824
(−0.004 ± 0.024), hit per shell 0.783 against 0.762 (+0.021 ± 0.018), duels cut at 300 decisions 53 against 45 of 512. The height at
arrival marks the duels that are lost, it does not lose them.**

## The rule

| read | predicted if true | predicted if false | measured |
|---|---|---|---|
| killed, held − as played, both saves; true at +0.05 or more | +0.09 | 0 | −0.004 ± 0.024 |
| hit per shell, held − as played | +0.04 | 0 | +0.021 ± 0.018 |
| duels cut at 300 decisions | halved or more | unchanged | 45 → 53 of 512 |
| no conclusion if the gun moves again in height within the last 40° | | | within 4° of the target's height in 0.907 of the first passes: the hold took |

## The two conditions

Standard errors by bootstrap over duels.

| | save_19 as played | save_19 held | save_20 as played | save_20 held | both as played | both held |
|---|---|---|---|---|---|---|
| duels | 256 | 256 | 256 | 256 | 512 | 512 |
| killed | 0.797 ± 0.025 | 0.836 ± 0.023 | 0.852 ± 0.022 | 0.805 ± 0.025 | 0.824 ± 0.017 | 0.820 ± 0.017 |
| hit per shell | 0.752 ± 0.018 | 0.781 ± 0.018 | 0.772 ± 0.017 | 0.786 ± 0.017 | 0.762 ± 0.013 | 0.783 ± 0.013 |
| cut at 300 decisions | 25 | 21 | 20 | 32 | 45 | 53 |
| emptied, gun never within 18° | 10 | 3 | 4 | 3 | 14 | 6 |
| emptied after a pass within 18° | 12 | 15 | 13 | 11 | 25 | 26 |

Born over 40° off only (the duels the hold acts on): killed 0.825 / 0.826, hit per shell 0.763 / 0.789, 474 / 476 duels.

## What the hold did to the gun

| both saves | as played | held |
|---|---|---|
| height moved during the sweep (birth → target within 40°), sd | 5.71° | 0.84° |
| — moved by under 1° | 0.145 | 0.983 |
| — lowered by over 4° / raised by over 4° | 0.29 / 0.18 | 0.01 / 0.00 |
| target off in height at the first pass within 10° of yaw, sd | 5.54° | 2.71° |
| — within 4° | 0.669 | 0.907 |
| — over 8° | 0.084 | 0.014 |
| cut duels: passes within 18° | 10.1 | 6.4 |
| cut duels: height off at the closest pass, median | 6.6° | 4.8° |

- Held, 30 of the 53 cut duels had the gun within 4° of the target's height at their first pass.
- Arrived within 4° of the target's height: killed 0.931 and 0.817 hit per shell as played (333 duels), 0.880 and 0.804 held
  (451 duels). The duels brought to the right height by the hold are lost all the same.
- As played, by the height moved during the sweep: under 4° killed 0.888 (242 duels), lowered over 4° 0.830 (135), raised over 4°
  0.753 (85). On the 1408 duels of saves 10–20 already played, the move counted from the commands: 0.922 / 0.829 / 0.659
  (692 / 340 / 173 duels). The gun that rises costs more than the gun that drops.

## Zoom

The zoom command is on for 0.997 of the decisions in both conditions, 1.000 during the sweep; 94 and 93 duels of 512 release it at
least once. The camera reads ± 11.7° in height throughout (`docs/neural_architecture.md`).

## Controls

- The reader reproduces `016` save_10 (0.710 hit per shell, 0.750 killed, right side 0.55, 17 duels emptied without approaching) and
  the kinds of `019` save_19 / save_20 of `2027-01-02_idle-duel-200k.md` (cut 10 / 9, emptied without approaching 3 / 2).
- As played on the new binary, 8 seeds: 0.752 / 0.797 and 0.772 / 0.852 against 0.774 / 0.789 and 0.748 / 0.852 on 4 seeds.
- Held: no elevation command other than 0 while the target is over 40° off (one series checked row by row); the height still drifts by
  0.09° per decision, the tank's own motion.
- Archive asked before the launch: the hold was never played, the zoom never read on an idle duel.

## Limits

- One seed of the network, two saves.
- The sites are drawn unseeded: the two conditions share their birth angles, not their sites.
- `pitch_deg` of `aim.csv` is in the gun's own frame: far from the target in yaw it mixes the slope of the ground with the height.
  The earlier figures of lead 3 read far from the target (« settle at first entry within 4° / over 12° above ») carry that mix; the
  heights here are read within 10° of yaw, or on `elevation_deg`, the gun above the horizon.
- The hold leaves the last 40° to the agent: 0.09 of the first passes are still over 4° off in height.

`ev=1a691aff on=reward,episode,network,loss,noise,observation,probe`
