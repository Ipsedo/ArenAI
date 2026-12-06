# train_565_ppo_liquid — probe save_7 (sides 250 / 444)

Reference side of the 566 save_7 probe; table, binary and reading in
`../../2026-12-03-11-09-39_ElMatador_train_566_ppo_liquid/probes/save_7.md`.

- save_7, 189 k, D 250. Binary `build/arenai_agent/arenai_agent_probe` built 2026-12-03 10:53 at
  `4296ec5a`: no inference diff vs the run code `7530019f` (the script reports `55607970`, wrong,
  see `run.md`), `--force`. 4 episodes per side, stochastic, GPU shared with training 566.
- Side 250 (in distribution): hit/shell 0.333 (CSV 0.324), h < 5° 0.434, p_al / p_off 0.82 / 0.47,
  turret < 5° 0.466, emptied 0.82, disarmed 0.51.
- Side 444 (never trained): hit/shell 0.186, h < 5° 0.254, p_al / p_off 0.79 (n 17) / 0.45,
  turret < 5° 0.493, emptied 0.98, disarmed 0.78 ⟹ the side-250 skill transfers outward with a
  loss of 0.15 hit/shell at ×1.8 the side.
