# Rival causes on the idle duel with images, six classes of explanation

2027-01-01, HEAD `fd88b07e` (agent code = `idle_duel_017` / `018`'s, `9770bb8d`). Six `cause-scout` agents, one per class, none told
of the others, on the exports of `idle_duel_012`, `014`–`018` and their benches; one recount by the session afterwards. No launch.
Scripts disposable, not in the repo. One seed per run everywhere (seed 1).

## Verdict

**No cause established. 6 classes → 22 chains → 13 distinct, all leads. One premise falls: at 100 k index the side of the turn is not
what holds `016` under the 0.80 bar. The duels it loses are those where the tank empties its reserve without ever bringing the gun
within 18° of the target (17 of 128) and those where it turns without end (6 of 128); without the first kind it kills 0.865 and hits
0.804 per shell. In training that kind is still disappearing when the run stops.**

## The recount

`016` save_9 and save_10 played (`outputs/idle_duel_bench_2026-12-31/`, 128 duels each, births 30° or more off, deterministic). Known
answer: the recount gives back 0.71 hit per shell, 0.75 killed and 0.194 of the shells over 18° off at save_10.

| duels, by how they end | save_9 | save_10 | shells fired, save_10 | hits, save_10 |
|---|---|---|---|---|
| target killed | 85 | 96 | 1171 | 1016 |
| reserve emptied, gun never within 18° | 25 | 17 | 170 | 0 |
| cut at 300 decisions, still turning | 14 | 6 | 8 | 0 |
| other | 4 | 9 | 102 | 14 |
| killed / hit per shell, all | 0.66 / 0.67 | 0.75 / 0.71 | | |
| killed / hit per shell, without the emptied ones | 0.83 / 0.83 | 0.865 / 0.80 | | |

Born 90° or more behind and arrived within 5° (save_10): by the short way 21 duels, killed 0.81, 0.76 hit per shell, arrival at
decision 14; by the long way 35 duels, killed 0.89, 0.82, arrival at decision 21. `014` save_10: emptied 6, cut at 300 decisions 21.

In training (sampled play, `duels.csv`), births 90° or more behind that end dry without a hit, by tenth of the run from 50 k:
`016` 0.89, 0.76, 0.55, 0.41, 0.32; `014` 0.86, 0.71, 0.55, 0.41, 0.25; `015` 0.84, 0.59, 0.45, 0.33, 0.24; `017` 0.98 throughout.

## The leads

Symptoms: S1 right side 0.49 behind; S2 0.71 hit per shell, 0.75 killed; S3 no credit of the turn up to 50 k; S4 one-way turn;
S5 the lasting noise does not learn to aim; S6 the frozen credit did not foretell the training; S7 fire held by the time since birth.

| # | lead | reaches | measured on | separated by |
|---|---|---|---|---|
| 1 | the run stops while climbing; an episode waits for its longest duel, so the index buys fewer duels | S2 | table above; live decisions per update 4950 → 3150 from 50 k to 90 k (`012`: 5300–5700); duels born behind per 10 k index 2795 → 1198 | the same run to 200 k index (training; resuming is not supported) |
| 2 | the reserve is emptied from birth: first shot at decision 3.5 with the gun 118° off; three rivals: a scenery shape of the target's apparent size in a random colour taken for it, the memory cell's birth draw, the time since birth | S2 S7 | 17 of 128; not tied to angle, distance or side; the critic's value at birth tells these duels apart (AUC 0.78); 0.152 of sampled duels against 0.010 for `012` save_2 | bench on replayed births, site written per duel, two cell draws, angle from the gun to each shape (probe, measurement code) |
| 3 | the gun drops during the sweep and the target passes above the band the camera reads | S2 | 6 of 128 (`014`: 21–25); settle at first entry 0.89 within 4°, 0.41 over 12° above; 0.1 % of sampled duels reach 300 decisions | elevation held at 0 while the target is over 40° off, zoom logged (diagnostic probe) |
| 4 | the one-way sweep feeds itself: it keeps 0.79 of the right side's pay and all the turn's credit | S1 S3 S4 | credit on the sweep's side / the other: +0.035 ± 0.011 / 0.000 ± 0.009 at save_10; mean command 5.3 spreads from zero at save_10, 1.4 at save_9 | held-noise reading on the wrong side at 5 times the spread, save_9 / 10 (probe) |
| 5 | the side is never taught where it pays: the camera gives it where the duel pays, the panorama alone where it pays nothing | S1 S3 | untrained pay by birth angle: 0.85 within 40°, 0.01 behind; the numbers twin is handed the side as one signed input valid at every angle (`idle_duel.cpp:419`) and has it at save_1 (0.94) | numbers twin born only behind, 4.4 h, or given the angle per sector without a sign (training) |
| 6 | the critic reads the side behind, nothing carries it to the turret command: separate encoders | S1 S4 | value at birth tells the side 0.61 / 0.68 / 0.70 at save_2 / 5 / 10, the command 0.50 / 0.51 / 0.54 | bearing read on the critic's panorama features against the actor's (probe) |
| 7 | the learner shuts the lasting noise down and the entropy regulator does not hold it | S5 S6 | `Hc` −0.60 against −0.36 at 20 k; `alpha_canon_x` up from 20 k; regulator at most × 4.2 over a run; `017`'s spread never read | spread of `017` by save and angle off (probe) |
| 8 | the policy step grows as the spread shrinks, one clip for six commands | S5 | `017` `kl` 0.038, `clip` 0.27, 3159 actor updates against 4643 | KL per command on `017` save_2 / 5 under its own noise (probe) |
| 9 | the exact score of the lasting noise keeps 0.18 of a sustained turn; the frozen reading counts it whole | S5 S6 | `lasting_noise.cpp:24-38`; row-gradient energy 5.0 times the one-term count | first-batch actor gradient projected on the turn, lasting against redrawn (probe, measurement code) |
| 10 | the lasting noise costs on guns born near the target, which the frozen readings never played | S5 S6 | from identical weights, index under 3 k, births 0–30°: 0.047 hit per shell (`017`) against 0.071 (`016`) | frozen `016` save_2 / 5, births 0–30°, lasting against redrawn (probe) |
| 11 | the numbers reference of the turn's credit already turned | S3 | `012` gun arrived 0.52 / 0.81 at save_1 / 2, `016` 0.06 / 0.16 | the credit on save_0 of both (probe) |
| 12 | behind, the trigger sets the duel's clock | S3 S5 | on the sweep's side, credit per duel +0.139 ± 0.056 trigger held against +0.037 ± 0.022 (1.7 se); against: the command doubled with the trigger still open at save_5 | — |
| 13 | the bar is read on 128 duels | S2 | killed by seed 0.84 / 0.69 / 0.69 / 0.78 | 512 duels (bench) |

`017` learned a one-way command before `016` and lost it: played mean command behind +0.21 at save_2 (`016` +0.05), −0.07 at save_5.

## Read and found sound

- At persistence 0 the trainer of `9770bb8d` scores as before: `016` against `017` differs by the flag alone; initial weights equal.
- Stored and recomputed probabilities agree (gap 0.0007 / 0.0040); noise memory and memory cell reset together at each birth.
- Duel bookkeeping: births uniform over the circle, finished duels masked out of the update, value cut at kill or dry.
- The panorama is continuous around the gun and its wrap matches the encoder's circular padding; the turret command's sign holds.
- The light fixed to each camera (`renderer.cpp:137`): real, no chain to a symptom. Paying hits and not the kill: no farming.
- A duel is cut at 301 decisions (`--max_episode_steps 900` counts frames).

## Limits

- The three rivals of lead 2 and the floor of its share (17 of 128) are not separated by any export.
- Leads 1 and 5 are decided by a training only.

`ev=9770bb8d on=reward,episode,network,loss,noise,observation`
