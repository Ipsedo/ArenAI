# 557 save_14 — probe: low gun and close-range-only aim (2026-11-27)

Run 557, save_14 ≈ 378 k, D 850. Binary `build/arenai_agent/arenai_agent_probe` built 13:37 from the working tree that
became `c6177f2a` (script labels it `62077f31`; `wreck_drawable_name` and hatched view present ⟹ `--force`). Train rules,
32 tanks, 4 episodes × sides 550/1000, GPU shared with the training. Trigger: The developer reported in game « tourne de la
tourelle, le canon bas, ne vise que de près des fois » on save_14.

## Facts

- Stochastic ≡ deterministic (σ_canon_y 0.08, |μ| canon_y 0.07-0.09, same elevation and hit profile): not a mode artefact.
- **Turret sweep**: μ canon_x mean +0.62/+0.73, |μ| p50 0.81-0.83 (tanh ≈ 0.67 of max slew), both modes: the turret turns
  one way almost permanently.
- **Elevation**: armed world elevation median −6.2/−7.0° (< −5° 0.58/0.63). Elevation error to the nearest target
  (`pitch`, + = target above axis), yaw < 5°: < 100 m median 0.2-1.8°, |err| < 2° 0.43-0.58; > 100 m median +4.1 to +7.3°,
  p90 +20-32°, |err| < 2° 0.11-0.26. Gun laid for close targets, stays low for far ones.
- **Far shots are off-axis**: at best-target distance 100-200 m, aligned < 3° share 0.13/0.15; hit/shell aligned 0.35/0.27,
  off-axis 0.03/0.01. At 50-100 m aligned share 0.53/0.56, hit aligned 0.72/0.67.
- **Elevation oracle** (`--oracle --oracle_fov 80 --oracle_policy_yaw --oracle_policy_fire`, `probes/oracle/save_14_side*_elev*`):
  hits/tank-s 0.069→0.075 (550), 0.042→0.054 (1000); 100-200 m aligned share 0.13→0.32 / 0.15→0.23, hit aligned
  0.35→0.43 / 0.27→0.45; 100-200 m hit/shell overall 0.01→0.04-0.05.

## Reading

Close-range-only aim is mainly a yaw lock at > 100 m (the sweeping turret does not settle on far targets: 85 % of far shots
off-axis), elevation second: perfect elevation alone gives +9 % / +31 % hits/tank-s. Same mechanism as
`comparisons/2026-11-23_turret-bimodal-per-pass-engagement.md` (reaction 40/19/11 % at < 60/60-100/100-200 m).
Train-rule indicators; game effect not measured beyond `matches/save_14.md`.
