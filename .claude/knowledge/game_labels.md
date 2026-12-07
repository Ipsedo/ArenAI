# Game labels

The developer's verdicts after playing a checkpoint in the desktop game: the only ground truth
(`docs/rl_method.md` M7). One row per verdict, appended the day it is given, their words verbatim,
never reworded, never deleted. A game-match reading must rank these checkpoints as he did.

| date | checkpoint | commit | verdict (verbatim) | context |
|---|---|---|---|---|
| 2026-11-25 | run 553, save_36 | `95f1812c` | « pourri en jeu » | train-rule kill and `tour<5°` ranked it best of three runs; over half of its hits came after a free refill |
| 2026-11-27 | run 557, save_14 | `c6177f2a` | « tourne de la tourelle le canon bas et ne vise que de près des fois » | first play of 557; match: time alive dry 0.51 / 0.67, gun armed −8 / −11° |
| 2026-12-01 | run 562, latest save at play time (≤ save_15; number not stated) | `48b3ac5f` | « l'agent balaie du canon sans cesse alors que la vue panoramique devrait l'en prévenir ou du moins lui simplifier la tache pour pas qu'il n'ait à balayer le paysage. De plus même à faible distance il ne vise pas le joueur ou les ennemis » | knee aim potential + end-to-end panorama encoder; probe s12: turret command one-directional on 91 % of decisions, turns toward the nearest enemy at chance beyond 30° or 60 m |
| 2026-12-04 | run 567, save_32 | `1d6d7c31` (game `f3109a12`) | « là à la save 32 il a pas le canon baissé, balaie très lentement voir quasi pas, et vise et touche de loin. Genre là je me fais tuer à chaque fois (sans try hard mais n'empêche) ! » ; then « il a l'air de vider sa reserve très vite par contre... » | 864 k, frontier bin 3 (595–794) opened at 854 k; game default 16 tanks side 500; s32 never matched; matches s15/s20/s25 read « canon bas » (−3 / −4 / −8°) |
| 2026-12-07 | run 570, save_36 (preset « PPO Liquid - medium ») | `37d5f521` (game `267032b0`) | « en jeu j'ai remarqué qu'il l'utilise mais que de près » (le panorama) | 985 k, bins 0–3 open; match s36: dry at 10 s 0.12 / 0.17, combat = s19, gun level, no sweep; s4 panorama decoding: side < 60 m 0.84, 100–200 m 0.53 |
