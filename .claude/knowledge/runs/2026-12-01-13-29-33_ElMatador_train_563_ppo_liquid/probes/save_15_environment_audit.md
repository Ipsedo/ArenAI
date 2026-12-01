# Run 563 save 15 — environment audit (life economy, engagement radius)

Date 2026-12-01. Request: audit of the environment and of the agent/environment interface from
the code alone, knowledge base deliberately not read beforehand (developer: unbiased reading).
Code read at `55afbf2c`. Measurements: existing probe exports only
(`outputs/train_563_ppo_liquid/probes/save_15_side{550,1000}{,_shots,_rewards}.csv`, train rules,
sampled actions, 4 episodes per side), inline pandas scripts under 1 s, no launch.
Everything below is a train-rule indicator (M7): no game verdict.

## Definitions

- Teleport = position jump > 30 m between two consecutive decisions of a tank (refill respawn).
  Life = the decisions of one tank between two teleports. "Ended by refill" = every life but the
  last of a tank-episode.
- Yaw tolerance of a target at distance d: atan(3.5 m / d). Tank ≈ 7 × 9.4 × 5 m (obj × 0.5).
- `distance`, `yaw`: nearest living enemy. `fire_best_*`: enemy closest to the gun axis at fire.
- Return scaler of save 15: σ_R = 1.889 (raw reward = scaled × σ_R).

## Facts (side 550 / side 1000)

1. Engagement radius ≈ 100 m. Median |yaw| to the nearest enemy by nearest-distance band:
   56° / 36° (< 50 m), 80° / 68° (50-100), 86° / 88° (100-150), 87-94° beyond (chance = 90°).
   Share of decisions aligned on the nearest: 0.30 / 0.38, 0.12 / 0.16, 0.03 / 0.03, < 0.01 beyond.
2. Hit/shell by distance of the best-aligned enemy at fire: 0.60 / 0.63 (< 50 m), 0.38 / 0.38
   (50-100), 0.07 / 0.06 (100-200), 0.04 / 0.01 (200-350), ≤ 0.03 beyond. Shots with no enemy
   within 5° of the gun axis: 60 % / 66 %. Overall hit/shell 0.21 / 0.13.
3. Lives. Teleports per tank-minute 4.4 / 3.8; duration of a life ended by refill, quartiles
   4.0 / 7.3 / 15.3 s and 4.7 / 10.0 / 20.4 s. Lives with zero hit: 65 % / 78 % (59 % / 72 % of
   the time). Lives whose nearest enemy never came under 100 m: 5 s / 5-9 s, 10.7 shots, 0.00-0.10
   hits, losses ≈ 0 (−0.00 to −0.03 raw): nobody shoots them, the reserve is emptied anyway.
4. Targets come by teleport, not by driving. Closing rate toward the nearest enemy at 100-300 m:
   +0.25 / +0.08 m/s (no approach; tank speed median 3.2 / 3.5 m/s). 53 % / 58 % of the hits are
   fired within 10 s after the shooter's own teleport (first life: 37 % / 27 % of hits). Share of
   teleports landing under 100 m of an enemy: 0.53 / 0.33.
5. Curriculum side does not set the engagement distance: nearest-enemy distance quartiles
   62 / 107 / 166 m at side 550, 106 / 147 / 205 m at side 1000 (uniform spawn of 32 tanks:
   0.5·D/√32 = 49 m / 88 m at the reset).
6. Critic price of a shell. Median V (scaled) by remaining shells, nearest > 100 m: −0.205 (1 shell)
   → −0.124 / −0.134 (9-10 shells): ≈ 0.008 scaled = 0.015 raw per shell. Fire rate there:
   0.15-0.19 / 0.11-0.14 per decision, not decreasing as the reserve falls.
   Structural price from the rule (code): refill of 10 shells for 0.25 + lost potential ≈ 0.17
   ⟹ ≤ 0.04 raw per shell, against 0.3-0.6 raw per hit (3 × damage fraction) ⟹ break-even hit
   probability ≈ 3-9 % under train rules; the game economy (no refill, +2 shells per hit) needs
   > 50 % to stay armed.

## Candidates checked and not retained

- Aim rate gain (turret 18°/decision, canon 7.2°/decision at full action) as the binding limit:
  not under 200 m — σ at lock 0.019-0.027 ⟹ jitter 0.34-0.47° yaw against a 1.6-4.9° tolerance.
  Beyond 200 m σ ≈ 0.2-0.3 with mean steps 7-11°/decision: the target is not tracked at all.
- Chase-camera pull-in (the agent's eye is the player's `CollisionCamera`, 20 m behind and 4 m
  above the gun): slope proxy (terrain behind the gun + gun elevation > 18°) on 1.8 % / 1.7 % of
  decisions. Proxy only, the camera distance itself is not exported.
- Dump as a rational exit from incoming fire: refuted, losses ≈ 0 in the lives without a near
  enemy.

## Structural, read in the code, not measured

- State vector (146): unnormalised, mixed frames (chassis velocity / forward / up in world frame),
  24 values are the spin phase of the six wheels, wheel angular velocity up to 15.7 rad/s, while
  one shell is a step of 1/30 on its input; bias-free Linear then LayerNorm.
- Every item (each tank part, each of the 120 shapes of 5-20 m, the terrain) gets an independent
  uniform colour per observing tank and per episode (`thread_pool.cpp`, env never seeded in
  training).
- Hit reward lands at impact: weight of the reward in the fire decision's GAE at λ 0.8, 10 Hz,
  (γλ)^(10·d/250): 0.41 at 100 m, 0.11 at 250 m, 0.012 at 500 m, the rest through the critic.
- Hidden state of the actor is not reset at a refill teleport.

## Sizing of candidate life rules (existing exports, no launch)

- First-life reading of the probe (before each tank's first refill; side 550 / 1000): first life
  ends dry for 60 % / 73 % of tanks; time to first dry, quartiles 3.7 / 8.7 / 15.2 s and
  4.5 / 11.9 / 20.4 s; first life over (dry or dead) by 30 s for 98 % / 95 % of tanks. Tanks with
  at least one hit in their first life: 56 % / 31 % (start nearest < 100 m: 59 % / 41 %,
  ≥ 100 m: 22 % / 15 %).
- A death after N s without a hit would remove 46 / 44 / 44 % (side 550) and 73 / 69 / 69 %
  (side 1000) of tanks at N = 10 / 20 / 30 s: nearly independent of N, the tanks without a hit at
  10 s do not get one later.
- Game rules (`matches/save_15_side{500,1000}_tanks.csv`, 8 matches per side, no refill): living
  tanks dry at 10 / 30 / 120 s: 51 / 83 / 84 % (side 500), 47 / 64 / 86 % (side 1000); 5 of 8
  matches end `all_dry` on each side. Hits fired in the first 10 s: 88 % / 61 % of all hits.
  After 30 s, the tanks still armed land 0.44 / 0.96 hit per armed tank-minute, their nearest
  enemy at a median 190 / 242 m: staying armed earns almost nothing at this checkpoint, for lack
  of approach and far aim, not for lack of shells.

## Open

Causality of fact 6 on facts 1-4 (cheap shells ⟹ unselective trigger ⟹ refill transport ⟹ no need
for far aim or approach) is not established: one checkpoint, one seed, no intervention.
