# train_588 save_5 — fast checks of three candidate ideas against « does not turn to an off-view enemy »

Run 588 (`d7bac787`), save_5, read 2026-12-22 22:10 on `save_5_side550_built_64ep_feat` (game's spawn, side 550,
64 episodes, sampled) and `save_5_side{550,1000}_laid_drawn_64ep`. One-off readings written in the session's
scratchpad, not kept as scripts; each is the refuting observation its idea named. Off view = 30–150° off the
nearest enemy, under 100 m, decisions ≥ 10.

## Sharper sight (a reader of where the tanks are, learned apart)

Side reading from the heads' input (logistic, 8 folds by episode), AUC 0.635 on 80 977 decisions. Turret mean
command toward the enemy, AUC ± sd over episodes:

| decisions | n | reading right | command toward |
|---|---|---|---|
| all | 80 977 | 0.60 | 0.506 ± 0.005 |
| reading in its most confident fifth | 16 196 | 0.70 | 0.543 ± 0.009 |
| confident and right | 11 321 | 1.00 | 0.573 ± 0.013 |
| confident and wrong | 4 875 | 0.00 | 0.473 ± 0.019 |

In view the command follows at 0.765 (`save_5_offview_side_decoding.md`). Where the state reads the side
confidently and rightly the command follows at 0.573: sight alone is not what holds the turn.

## A shared reader per bearing column (designating a sector of the panorama)

The panorama encoding is 4 values per 5.625° column. A logistic reader of « the nearest enemy is in this column »
(the column and its two neighbours, against a column 11–28° away), trained on front columns (within 28° of the
gun) of half the episodes, read on the other half:

| read on | AUC | n |
|---|---|---|
| front columns | 0.772 | 10 902 |
| side columns, 34–90° | 0.785 | 19 889 |
| rear columns, 90–180° | 0.759 | 20 000 |
| ceiling: trained and read on side and rear | 0.777 | — |

What the encoder writes for an enemy in a front column reads the same in a side or rear column. Labels are the
nearest enemy only; with 32 tanks other columns hold tanks too, which lowers every cell alike.

## The reserve (a trigger taken from the agent)

Share of decisions made with an empty reserve: 0.62. Push of the advantage on the turret toward the off-view
nearest enemy, in sd(A) of the off-view decisions, dry against armed:

| export | dry | armed | armed, 5+ shells |
|---|---|---|---|
| game's spawn, side 550 | +0.0142 ± 0.0015 | +0.0102 ± 0.0070 | +0.0097 ± 0.0103 |
| training's spawn, side 550 | +0.0089 ± 0.0019 | +0.0066 ± 0.0073 | +0.0083 ± 0.0088 |
| training's spawn, side 1000 | +0.0103 ± 0.0019 | +0.0110 ± 0.0096 | +0.0051 ± 0.0148 |

The push is no larger while the tank is armed (within 1 sd, wide on the armed side): the empty reserve is not
what hides the turn.
