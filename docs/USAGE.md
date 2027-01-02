# Usage

Build first: [BUILD.md](BUILD.md). Code layout: [ARCHITECTURE.md](ARCHITECTURE.md).

All commands run from the repo root, on a `./build_linux.sh` tree (`build/`).

## Play

```bash
./build/arenai_desktop/arenai_desktop
```

```bash
./build/arenai_desktop/arenai_desktop --window_width 2560 --window_height 1440
```

| option | default |
|---|---|
| `--window_width` | `1920` |
| `--window_height` | `1080` |

Resources are read from `resources/` next to the executable (copied there by the build).

Bundled agents (picked in the menu):

```
resources/trained_models/ppo_liquid/config.json
resources/trained_models/ppo_liquid/save_3/actor.pt     # PPO Liquid (dummy)
resources/trained_models/ppo_liquid/save_19/config.json
resources/trained_models/ppo_liquid/save_19/actor.pt    # PPO Liquid (debug)
```

Your own agent: in the menu's AI page, pick the agent type (`ppo`, `ppo_liquid`, `ppg`) and a
`save_K/` folder holding `actor.pt`; `config.json` is taken from that folder or its parent.

## Train

Every training runs 32 tanks driven by the same agent in one arena, each seeing only its own
camera; each episode draws the spawn square side uniformly between 500 m and 1000 m, the game's
and the match's sides. Tanks spawn at least $0.6\sqrt{wh/N}$ apart ($w \times h$ spawn area, $N$
tanks): 53 m at 500 m, 106 m at 1000 m with 32 tanks. An episode starts with each gun turned to a
yaw offset, 0.1° to 180° on either side, from the direction that hits its nearest enemy reachable
on a low arc.

`ppo` — Proximal Policy Optimization, feed-forward actor and critic (CNN + MLP), default options:

```bash
./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_001_ppo \
    --resources_folder resources \
    --cuda \
    ppo
```

`ppo_liquid` — PPO with a recurrent liquid cell of 128 neurons as memory, trained by truncated
backpropagation through time on chunks of 30 steps, the liquid state restarting at each episode start as when acting:

```bash
./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_001_ppo_liquid \
    --resources_folder resources \
    --cuda \
    ppo_liquid --neuron_number 128 --chunk_size 30
```

`ppg` — Phasic Policy Gradient: 8 PPO policy phases, then one auxiliary phase distilling the
value into the actor's encoder:

```bash
./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_001_ppg \
    --resources_folder resources \
    --cuda \
    ppg --n_pi 8 --beta_clone 1.0
```

`sac` — Soft Actor-Critic, off-policy: a replay buffer of 200 000 transitions, 2 gradient steps
per environment step:

```bash
./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_001_sac \
    --resources_folder resources \
    --cuda \
    sac --buffer_size 200000 --gradient_steps 2
```

Common options go **before** the agent name, agent options **after**. No agent name = `ppo`.

```bash
./build/arenai_agent/arenai_agent_train --help
./build/arenai_agent/arenai_agent_train ppo_liquid --help
```

### Output

```
outputs/train_001_ppo/
├── config.json      # train + environment + agent options of the run
├── metrics.csv      # ';' separated
└── save_K/          # actor.pt, critic.pt, optimizers, …
```

The folder is exactly `--output_folder`; `train_NNN_<agent>` is only a naming convention.

### Common options

| option | default | meaning |
|---|---|---|
| `--output_folder` | required | run folder |
| `--resources_folder` | required | game assets folder |
| `--cuda` | off | networks on GPU |
| `--nb_episodes` | `30000` | episodes to play |
| `--max_episode_steps` | `5400` | step cap per episode |
| `--save_every` | `27000` | steps between two `save_K/` |
| `--nb_tanks` | `32` | tanks in the arena |
| `--wanted_frequency` | `0.0333` | physics step, seconds |
| `--action_repeat` | `3` | frames per agent decision |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--min_initial_shells` | `10` | lowest starting reserve; each tank's reserve is drawn uniformly on the integers of [min, max] each episode |
| `--max_initial_shells` | `10` | highest starting reserve |
| `--shells_per_hit` | `2` | shells gained per hit |
| `--max_shells` | `30` | shell reserve cap |
| `--min_spawn_side` | `500` | smallest spawn square side, metres; the side is drawn uniformly in [min, max] each episode and sets the minimal distance between tanks |
| `--max_spawn_side` | `1000` | largest spawn square side, metres |

### Agent options — `ppo`, `ppo_liquid`, `ppg`

| option | default | meaning |
|---|---|---|
| `--actor_learning_rate` | `1e-4` | actor learning rate |
| `--critic_learning_rate` | `3e-4` | critic learning rate |
| `--gamma` | `0.998` | discount factor |
| `--gae_lambda` | `0.95` | GAE λ of the advantage |
| `--critic_gae_lambda` | `0.95` | GAE λ of the critic's return target |
| `--clip_epsilon` | `0.2` | PPO clip range |
| `--target_kl` | `0.05` | KL early-stop threshold |
| `--grad_norm_max` | `0.5` | gradient norm clip |
| `--rollout_size` | `300` | steps per rollout |
| `--actor_epochs` | `4` | actor epochs per rollout |
| `--critic_epochs` | `8` | critic epochs per rollout |
| `--actor_batch_size` | `2400` | actor optimisation batch |
| `--critic_batch_size` | `512` | critic optimisation batch |
| `--actor_gpu_batch_size` | `512` (`ppg`: `256`) | actor forward chunk |
| `--critic_gpu_batch_size` | `512` (`ppg`: `256`) | critic forward chunk |
| `--initial_sigma` | `0.3` | initial action std |
| `--initial_fire_proba` | `0.5` | initial fire probability |
| `--initial_zoom_proba` | `0.5` | initial zoom probability |
| `--initial_alpha` | `0.001` | initial entropy coefficient |
| `--alpha_learning_rate` | `3e-4` | entropy coefficient learning rate |
| `--continuous_target_entropy` | `[-1,-1,-1,-1]` | target entropy per continuous action |
| `--noise_persistence` | `[0,0,0,0]` | share of its previous exploration draw each continuous action keeps, in $[0, 1[$ (`ppo_liquid`); sampled probes other than sigma gradients draw independently |
| `--discrete_target_proba` | `0.01` | discrete entropy target |
| `--hidden_size_sensors` | `64` | proprioception encoder width |
| `--actor_hidden_sizes` | `[256,128]` | actor MLP (`ppo`, `ppg`) |
| `--critic_hidden_sizes` | `[256,128]` | critic MLP (`ppo`, `ppg`) |
| `--vision_channels` | 7 conv layers | vision CNN `[in,out]` pairs |
| `--group_norm_nums` | `[2,4,8,16,16,16,16]` | groups per vision layer |
| `--panorama_channels` | `[[3,16],[16,32],[32,64],[64,64]]` | panorama CNN `[in,out]` pairs |
| `--panorama_group_norm_nums` | `[2,4,8,8]` | groups per panorama layer |
| `--panorama_output_channels` | `4` | panorama channels kept per bearing column by the height fold |
| `--metric_window_size` | `256` | metric averaging window |

`ppo_liquid` only:

| option | default | meaning |
|---|---|---|
| `--neuron_number` | `128` | liquid cell neurons |
| `--unfolding_steps` | `6` | ODE unfolding steps |
| `--delta_t` | `0.1` | liquid cell time step |
| `--chunk_size` | `30` | TBPTT chunk length |

`ppg` only:

| option | default | meaning |
|---|---|---|
| `--n_pi` | `8` | policy phases per auxiliary phase |
| `--actor_aux_epochs` | `4` | auxiliary actor epochs |
| `--critic_aux_epochs` | `4` | auxiliary critic epochs |
| `--beta_clone` | `1.0` | behaviour cloning weight |

### Agent options — `sac`

Shares the network and `--initial_*` options above.

| option | default | meaning |
|---|---|---|
| `--actor_learning_rate` | `3e-4` | actor learning rate |
| `--critic_learning_rate` | `3e-4` | critic learning rate |
| `--alpha_learning_rate` | `3e-5` | entropy coefficient learning rate |
| `--initial_alpha` | `5e-4` | initial entropy coefficient |
| `--gamma` | `0.99` | discount factor |
| `--n_step` | `10` | n-step return length |
| `--tau` | `0.005` | target network update rate |
| `--target_sigma` | `0.1` | continuous entropy target, as std |
| `--discrete_target_entropy_ratio` | `0.3` | discrete entropy target ratio |
| `--buffer_size` | `200000` | replay buffer capacity |
| `--armed_fraction` | `0.7` | batch share of armed transitions |
| `--learning_starts` | `5000` | transitions before first update |
| `--gradient_steps` | `2` | updates per environment step |
| `--batch_size` | `512` | optimisation batch |
| `--gpu_batch_size` | `1024` | forward chunk |

List options are JSON:

```bash
./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_002_ppo \
    --resources_folder resources \
    ppo --actor_hidden_sizes '[512,256]' --vision_channels '[[3,16],[16,32],[32,64]]' \
        --group_norm_nums '[2,4,8]'
```

Vision size (256×128) and panorama size (1024×64) are compile-time constants
(`arenai_core/include/arenai_core/types.h`).

Resuming a training from a checkpoint is not supported by the CLI.

## Evaluate

All three read `<run_folder>/config.json` and `<run_folder>/<save>/`. The gradient and replay
probes below take the run's shell economy from it, starting reserves drawn within
`min_initial_shells` and `max_initial_shells`: a run whose `config.json` lacks these keys is
probed with a binary built at its commit.

### Match — game rules

```bash
mkdir -p outputs/train_001_ppo_liquid/matches
./build/arenai_agent/arenai_agent_match ppo_liquid \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/matches/save_10 \
    --cuda
```

Positional agent: `ppo`, `ppo_liquid` or `ppg`. Writes `<output>_tanks.csv`,
`<output>_player.csv`, `<output>_impacts.csv` (shooter-to-impact distance of each shell hitting the player), `<output>_matches.csv`.

| option | default | meaning |
|---|---|---|
| `--nb_matches` | `8` | matches to play |
| `--nb_tanks` | `16` | enemy tanks |
| `--spawn_side` | `500` | spawn square side, metres; tanks at least $0.6\,\text{side}/\sqrt{N}$ apart |
| `--max_seconds` | `300` | match time limit |
| `--seed` | `0` | seed of the first match |
| `--vision_num_threads` | `8` | vision rendering threads |
| `--cuda` | off | agent on GPU |
| `--approach_oracle` | off | scripted chassis approach |
| `--approach_steer` | `-2` | oracle steering gain |
| `--approach_throttle` | `1` | oracle throttle |
| `--approach_stop_distance` | `40` | oracle stop distance, metres |
| `--acquire_oracle` | off | scripted off-field target acquisition |
| `--acquire_slew` | `-1` | oracle slew command |
| `--acquire_half_field` | `39.5` | oracle half field, degrees |
| `--hold_fire_seconds` | `0` (off) | a random half of the tanks, drawn per match from the seed, has its trigger released until that second; `fire_held` column of `<output>_tanks.csv` |
| `--fire_under` | `0` (off) | the same tanks have their trigger released while no living target is under N degrees of their canon axis (straight line); `fire_held` column |
| `--held_tanks` | `0` (half) | number of tanks `--hold_fire_seconds` and `--fire_under` act on, drawn per match from the seed |

### Probe — training rules

```bash
mkdir -p outputs/train_001_ppo_liquid/probes
./build/arenai_agent/arenai_agent_probe \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10.csv \
    --cuda
```

Agent family read from `config.json`: `ppo_liquid`, `ppg`, `sac`. Also writes
`save_10_shots.csv` and `save_10_rewards.csv` next to `--output`. The rewards CSV keeps the event reward and its model-side parts (`hit`, `kill`, `received`, `death`, `fired`,
`hits`). The shots CSV has one row per landed shell, paired with the decision that fired it:
`fire_step`, `land_step`, the aim geometry at the shot (`fire_*`), `shells_at_fire`, `hit` (0 or 1)
and `miss` (the shell's closest distance to an enemy, metres). A shell still in flight at the
episode's end, or landing after its tank's death, has no row.

| option | default | meaning |
|---|---|---|
| `--nb_episodes` | `4` | episodes to play |
| `--spawn_side` | `550` | spawn square side, metres; tanks at least $0.6\,\text{side}/\sqrt{N}$ apart |
| `--spawn` | `built` | the guns at the episode's first observation: `built` north-facing as the game spawns them, `laid` on the low-arc launch direction of each tank's nearest reachable enemy (training's `reset_laid`, every offset 0°), `laid_drawn` at training's drawn yaw offsets from it (0.1° to 180°, log-uniform, side drawn) |
| `--min_initial_shells` / `--max_initial_shells` | `10` / `10` | bounds of each tank's starting reserve, drawn as in training |
| `--shells_per_hit` / `--max_shells` | `2` / `30` | shells gained per hit, reserve cap |
| `--deterministic` | off | act at the distribution mode |
| `--zoom` | `policy` | `policy`, `on` or `off` |
| `--features <file>` | none | dump encoder features (binary) |
| `--panorama_features <file>` | none | dump the actor's panorama encoding per decision (binary, ppo_liquid) |
| `--frames <file>` | none | dump vision frames (binary) |
| `--panoramas <file>` | none | dump raw panoramas (binary, every `--frames_every` steps); header: nearest enemy, gun yaw and heading, then alive and position of every tank |
| `--shadow_save <save_K>` | none | second checkpoint of the same run fed the same observations without acting; its fire/zoom probabilities, μ and σ go to the `shadow_*` CSV columns; `cross_sigma_*` is the probed checkpoint's σ head on the shadow's liquid output, `shadow_cross_sigma_*` the shadow's σ head on the probed one's (ppo_liquid). Each starts from its own random liquid state: the two agree to float noise only some 30 decisions into an episode |
| `--frames_every` | `5` | frame dump period, steps |
| `--reset_hidden_at <step>` | `-1` (never) | re-draw every tank's recurrent state (actor, shadow, critic) at that step of each episode, as at an episode start (ppo_liquid) |
| `--jump_every <k>` | `0` (off) | one tank in four (index multiple of 4) starts, with probability 1/k per decision, a held turret turn at full rate toward or away (50 / 50) from its nearest enemy when that enemy is 30–150° off the gun; the policy drives everything else; jumps logged to `<output>_jumps.csv` |
| `--jump_deg` | `45` | size of a jump, degrees; ≤ 0 = the nearest enemy's bearing at the jump start |
| `--jump_sd` | `0` (off) | when > 0, each jump is a Gaussian draw of that sd in degrees, signed toward the nearest enemy (capped at 180°); overrides `--jump_deg` |
| `--oracle` | off | scripted aim and fire |
| `--oracle_fov` | `360` | oracle field of view, degrees |
| `--oracle_tolerance` | `1` | oracle fire tolerance, degrees |
| `--oracle_policy_yaw` | off | yaw left to the policy |
| `--oracle_policy_pitch` | off | pitch left to the policy |
| `--oracle_policy_fire` | off | fire left to the policy |
| `--oracle_camera_center` | off | oracle aims with the camera centre |
| `--detrend_canon_x_steps` | `0` | canon yaw detrending window |
| `--swap_panorama` | off | each tank reads the panorama of the previous one |
| `--sde_every` | `0` (off) | canon exploration noise as a fixed function of the actor features, its weights redrawn every N decisions per tank (same σ) |
| `--aim_period` | `1` | the canon actions are sampled every N decisions and held in between |
| `--brake_below` | `0` (off) | canon commands set to 0 once the yaw and pitch errors to the nearest enemy are both under N degrees |
| `--vernier` | `0` (off) | the oracle lays the canon once both errors are under N degrees, the policy elsewhere |
| `--idle_every` | `0` (off) | every N-th tank (index multiple of N) neither drives, aims nor fires |
| `--fire_within` | `0` (off) | fire blocked while the nearest living enemy is beyond N metres |
| `--fire_under` | `0` (off) | a random half of the tanks, drawn per episode, has its fire blocked while its gun is N degrees or more off the launch direction on its best enemy; `fire_gated` column |
| `--fire_under_tanks` | `0` (half) | number of tanks `--fire_under` acts on, drawn per episode |
| `--fire_hold_seconds` | empty (the whole episode) | how long `--fire_under` acts on its tanks, in seconds, one or several values dealt in turn to them (`0.5 1 2 5`): the hold opens on a tank's first shot at N degrees or more, blocks its shots at N degrees or more until its time is up, and never opens again in the episode; columns `fire_hold_seconds` (`-1`: no timed hold) and `fire_blocked` (a shot held back at that decision) |
| `--fire_draw_every` | `0` (off) | sampled play: a tank fires iff its fire probability exceeds a uniform number redrawn every N decisions per tank (`1`: a fresh draw per decision; N at or above the episode's decisions: one draw per tank per episode), exported as column `fire_draw` (`-1` when off) |
| `--max_steps` | `0` (off) | the episode stops after N decisions |
| `--seed` | `0` | seed of the probe's draws (actions, gun offsets, reserves, gated tanks); exports of the same command under different seeds are independent matches |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Sigma gradients — `ppo_liquid` only

```bash
./build/arenai_agent/arenai_agent_sigma_gradients \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10_sigma_gradients.csv \
    --cuda
```

| option | default | meaning |
|---|---|---|
| `--nb_episodes` | `2` | episodes to play |
| `--spawn_side` | `1000` | spawn square side, metres; tanks at least $0.6\,\text{side}/\sqrt{N}$ apart |
| `--critic_inputs <file>` | none | dump critic inputs (binary) |
| `--frames <file>` | none | dump vision frames (binary) |
| `--frames_every` | `3` | frame dump period, steps |
| `--frames_fired` | off | frame dump restricted to shots |
| `--kl_breakdown <file>` | none | per-action KL CSV |
| `--kl_record_every` | `4` | KL record period |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Trigger gradients — `ppo_liquid` only

Projects the gradient of each actor objective term (policy gradient and entropy bonus of drive, canon, fire, zoom; fire PG also split by angle × distance; canon PG per axis and by nearest-enemy distance; entropy bonus per continuous axis) on the gradient of a target mean: the fire logit (armed, aligned, off-axis ≥ 200 m), the canon log σ per axis with the nearest enemy < 100 m within 5° of the gun, and the canon yaw μ toward a nearest enemy < 100 m at 2.5–20°. Plain and Adam-preconditioned (the run's `actor_optim.pt`). Writes JSON.

```bash
./build/arenai_agent/arenai_agent_trigger_gradients \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10_trigger_gradients.json \
    --cuda
```

| option | default | meaning |
|---|---|---|
| `--nb_episodes` | `2` | episodes to play |
| `--spawn_side` | `1000` | spawn square side, metres; tanks at least $0.6\,\text{side}/\sqrt{N}$ apart |
| `--tanks_per_block` | `8` | tanks per GPU block of chunks |
| `--impact_scales <c…>` | `0` | counterfactual impact reward scales; the first is the reference, each other adds fire terms suffixed `@c` |
| `--impact_sigma` | `10` | impact reward length scale, metres: `c · exp(−miss / sigma)` per landed shell |
| `--scope` | `cell` | projected parameters: `cell` (liquid cell) or `actor` (every actor parameter the run's Adam has stepped) |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Panorama gradients — `ppo_liquid` only

Projects the policy gradient each actor head sends into actor parameter groups (`--projected`, the panorama encoder by default; one JSON entry per group under `groups`) (canon yaw, canon pitch, drive, fire, zoom; canon yaw also split by bucket of the nearest enemy; entropy bonus) on the gradient of the canon yaw μ toward the nearest enemy, per bucket: off the main field (30–150°) at 0–60 / 60–100 / 100–200 / ≥ 200 m, in field (5–30°) under 100 m. Three advantages: the run's (event GAE + aim shaping, as the trainer), an oracle paying the canon yaw noise toward an off-field nearest enemy (scaled to the run advantage's row sd), and the run's shuffled across rows. Adam-preconditioned (the run's `actor_optim.pt`), mean and standard error over rollouts. Writes JSON.

```bash
./build/arenai_agent/arenai_agent_panorama_gradients \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10_panorama_gradients.json \
    --cuda
```

| option | default | meaning |
|---|---|---|
| `--nb_episodes` | `8` | episodes to play |
| `--spawn_side` | `500` | spawn square side, metres |
| `--tanks_per_block` | `8` | tanks per GPU block of chunks |
| `--projected` | `panorama_encoder.` | actor parameter-name prefixes projected, one group each (e.g. `mu. liquid. panorama_encoder.`) |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Drive-cut replay — `ppo_liquid` only

Replays the actor update of the run from a save on rollouts played by that save, in two copies with the save's Adam state: the full loss, and the same loss with the drive outputs' gradient kept out of the trunk (liquid cell and encoders). Before training on each rollout, records per copy the fire probability of armed rows with a target within 5° (all, < 40 m), off-axis ≥ 20°, and the `dir_y` σ. Critic and entropy temperatures fixed at the save. Writes JSON.

```bash
./build/arenai_agent/arenai_agent_drive_cut_replay \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10_drive_cut_replay.json \
    --cuda
```

| option | default | meaning |
|---|---|---|
| `--nb_episodes` | `2` | episodes to play |
| `--spawn_side` | `1000` | spawn square side, metres; tanks at least $0.6\,\text{side}/\sqrt{N}$ apart |
| `--units_per_block` | `8` | (chunk, tank) units per GPU block |
| `--seed` | `0` | minibatch shuffling seed |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Chunk reset check — `ppo_liquid` only

Plays a save like the training collector (liquid state re-drawn at each episode start) and re-runs every chunk of
`chunk_size` decisions like the trainer (from the states the steps opened with, restarting at episode starts). Writes
one CSV row per decision and tank: log-ratio of the sampled continuous action, act-time and chunk fire probability,
sequential and chunk value, and whether an episode started inside the chunk before the row; every gap is float noise.

```bash
./build/arenai_agent/arenai_agent_chunk_reset_check \
    --run_folder outputs/train_001_ppo_liquid \
    --save save_10 \
    --resources_folder resources \
    --output outputs/train_001_ppo_liquid/probes/save_10_side500_chunk_reset.csv \
    --cuda
```

| option | default | meaning |
|---|---|---|
| `--nb_steps` | `1500` | decisions to play, across episodes |
| `--spawn_side` | `500` | spawn square side, metres |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--cuda` | off | agent on GPU |

### Idle duel

Trains the agent, or plays a save, against a motionless target that never fires, 30-60 m away on
a clear line: a diagnostic of the learner, not a training of the game. Each of the 32 shooters has
its own arena, 10 shells and 30 s, its gun born in any direction around the target, all equally
likely; a duel ends at the target's death or on an empty reserve.

```bash
./build/arenai_agent/arenai_agent_idle_duel \
    --output_folder outputs/idle_duel_001_ppo_liquid \
    --resources_folder resources \
    --cuda \
    ppo_liquid
```

Writes `duels.csv` (one row per duel), `config.json`, in training `metrics.csv` and `save_K/`, and for the
other shooters:

- `aim.csv`, one row per decision: `distance` (m), `yaw_deg` and `pitch_deg` from the gun to the launch that
  hits the target, in the gun's own frame, on the pose a shell fired by that decision leaves from;
  `elevation_deg` of the gun above the horizon; `aim_x`, `aim_y` the gun command as applied; `fired`; `zoom`
  the zoom command. A last row holds the gun at the end of the duel when the target is still alive.
- `shots.csv`, one row per shell: `offset_deg` the angle at birth, `rank` the firing order, `decision` and
  the gun's angles at the shot, `landed` (`0`: still in flight at the end of the duel), `hit`,
  `miss_distance` (m, closest pass to the target's centre, empty when not landed).

| option | default | meaning |
|---|---|---|
| `--output_folder` | required | folder written, refused when it already holds a `duels.csv` |
| `--shooter` | `learning` | `learning` trains; `saved` plays `--save` deterministically (ppo_liquid); `untrained` and `perfect` are the two references |
| `--save <save_K>` | none | folder of the save to play |
| `--nb_steps` | `100000` | decisions per shooter, the episode under way is finished |
| `--save_every` | `10000` | decisions between two `save_K/` |
| `--nb_duels` | `32` | shooters |
| `--min_offset_deg` | `0` | smallest angle between the gun at birth and the target |
| `--given_angle` | off | `ppo_liquid`: the learner gets the angle from the gun to the launch that hits as numbers, beside a scaled state vector, and no image; to pass again to play its saves. `perfect` then reads those numbers only |
| `--scaled_state` | off | each component of the state vector is centred on its usual value and divided by its usual spread, the images unchanged; to pass again to play its saves; refused with `--given_angle`, which already scales |
| `--shell_discount <x>` | off | the shooter's reward is 1 per hit, times x once per shell fired before the one that hits, and nothing else; without it, the game's training reward |
| `--held_elevation_deg <angle>` | off | a shooter that only plays has its elevation command replaced by 0 while `yaw_deg` is over this angle: the stabilised gun keeps its height; refused with `learning` |
| `--spawn_side` | `60` | side of the square the two tanks are drawn in, metres |
| `--site_reach` | `0` | the centre of that square is drawn uniformly within ± this distance of the map's centre on each axis, for each duel, metres; `0`: every duel on the same square. A tank dies past 2000 m, the props stop at 1000 m |
| `--max_episode_steps` | `900` | step cap per duel, physics frames |
| `--seed` | `1337` | seed of the actions and gun offsets; the arenas are not seeded |
| `--cuda` | off | networks on GPU; a save is played on the CPU |

### Render bench

```bash
./build/arenai_agent/arenai_agent_render_bench \
    --resources_folder resources \
    --frames /tmp/reset_frames.bin
```

Prints `startup_ms`, `step_mean_ms`, `step_p50_ms`, `step_p90_ms`, `step_p99_ms`, `max_rss_mib`.

| option | default | meaning |
|---|---|---|
| `--nb_tanks` | `32` | tanks |
| `--steps` | `300` | timed steps |
| `--warmup` | `20` | untimed steps first |
| `--action_repeat` | `3` | frames per step |
| `--vision_num_threads` | CPU threads | vision rendering threads |
| `--seed` | `42` | environment and action seed |
| `--frames <file>` | none | dump the reset visions and panoramas (raw `uint8`, per tank) |

## Python tooling

```bash
python -m venv .venv
.venv/bin/pip install -r arenai_agent/python/requirements.txt
```

### Plot metrics

```bash
cd arenai_agent/python
../../.venv/bin/python -m arenai_visualize_metrics \
    ../../outputs/train_001_ppo/metrics.csv -o metrics.png
```

`-o` defaults to `arenai_agent_metrics.png`.

### Convert old checkpoints

Both need `torch` (not in `requirements.txt`): `.venv/bin/pip install torch`.

`mu` head `Sequential(Linear)` → `Linear`, written to a `converted/` sibling folder:

```bash
.venv/bin/python arenai_agent/python/convert_mu_linear.py \
    outputs/train_001_ppo_liquid/save_*/actor.pt
```

Overwrite, original kept as `actor.pt.bak`:

```bash
.venv/bin/python arenai_agent/python/convert_mu_linear.py --in-place \
    outputs/train_001_ppo_liquid/save_9/actor.pt
```

`LiquidRecurrent` / `LiquidCell` fusion — set `OLD_CHECKPOINT` in the first cell:

```bash
.venv/bin/pip install jupyter
.venv/bin/jupyter notebook arenai_agent/python/notebooks/convert_liquid_cell_fusion.ipynb
```

## Environment variables

| variable | applies to | value |
|---|---|---|
| `ARENAI_VK_DEVICE` | agent vision (offscreen): game, training, probes | device index, or substring of the device name |
| `ARENAI_VK_DEVICE_WINDOW` | game window | device index, or substring of the device name |
| `ARENAI_VK_VALIDATION` | every Vulkan instance | set to anything: validation layers on, if installed |

```bash
ARENAI_VK_DEVICE=NVIDIA ./build/arenai_agent/arenai_agent_train \
    --output_folder outputs/train_001_ppo --resources_folder resources --cuda ppo
```

```bash
ARENAI_VK_DEVICE_WINDOW=0 ARENAI_VK_DEVICE=1 ./build/arenai_desktop/arenai_desktop
```

An out-of-range index or an unmatched name aborts at startup.
