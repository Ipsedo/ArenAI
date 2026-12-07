# Changelog

Notable changes per released version; unreleased work is not listed. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow the git tags.

## [1.3.7] - 2026-12-09

### Changed

- Cubic aim response: the turret command is the cube of the agent's canon action.
- Game presets: « PPO Liquid (easy) » and « PPO Liquid (medium) », both from the cubic-aim training.

### Removed

- « PPO Liquid (debug model) » preset.

## [1.3.4] - 2026-12-01

### Added

- `arenai_agent_match`: headless matches under the desktop game's rules, with approach and
  off-field acquisition oracles.
- Probe executables `arenai_agent_render_bench`, `arenai_agent_trigger_gradients` and
  `arenai_agent_drive_cut_replay`; probe exports of vision frames, critic value and per-step rewards.
- Full-turn panorama as a second vision input, its shared encoder trained by an enemy-visibility
  mask.
- Minimap with camera orientation, all gamepad buttons mapped, new graphics parameters in the menu.
- Dead tanks drawn as hatched wrecks in the agent's vision.
- Received hit direction in the proprioception; leaving the arena ends the episode.
- macOS build in CI (experimental).
- `docs/ARCHITECTURE.md`, `docs/BUILD.md`, `docs/USAGE.md`, `docs/decisions.md` and this changelog.

### Changed

- Reward shaped by a hit-probability potential; single advantage for all actions (separate aim
  credit removed).
- Vision encoder: flattened 7-block CNN instead of the spatial softmax.
- Value bootstrapped on the last state at the episode time limit.
- Agent vision size is a compile-time constant.
- Renderers share meshes, sky texture and scene pipelines; diffuse meshes drawn indexed.
- Trained `ppo_liquid` model.

### Fixed

- Each landed shell counted once in the probe shot metrics.
- Tanks spawning above the ground in tests.

## [1.3.2] - 2026-11-16

### Changed

- Turret and canon actions mapped through $a\,|a|$ (fine control near 0).
- Aim potential scored by the miss distance ratio, full score only through the target centre.
- Shell economy: 2 shells regained per hit, penalty on an empty reserve proportional to the
  curriculum.
- Trained `ppo_liquid` and `ppg` models.

## [1.3.1] - 2026-11-13

### Added

- `ppg` agent (phasic policy gradient) and `sac` agent (factorised hybrid actor, one temperature
  per action).
- `arenai_agent_probe` and `arenai_agent_sigma_gradients` executables.
- Gun laying: the canon is stabilised against the tank's movements.
- Shell economy: limited reserve, shells regained on hit.
- Parts health ratios in the proprioception.
- Victory event and maximum enemy score in the game.
- Redesigned menu: home page, loading page, animations, anti-aliasing, torch device toggle.
- Per-action entropy metrics.

### Changed

- `ppo`, `ppo_liquid` and `ppg` use a tanh Gaussian policy with one automatic entropy coefficient
  per action and a soft clamp on $\log\sigma$.
- Aim potential reward computed from the theoretical shell trajectory.
- Fire action and its entropy masked when the tank cannot fire.
- Returns normalised; gradients accumulated over the rollout for real epochs.
- Observation types split into vision, proprioception and metadata.

### Fixed

- Critic not learning (GPU batch size separated from the optimizer batch size).
- Gamepad navigation and screen scale in the menu.

## [1.2.6] - 2026-09-27

### Changed

- Vanilla PPO back to a truncated normal distribution (Beta needs a very high concentration).

### Fixed

- Continuous action inference of vanilla PPO.

## [1.2.5] - 2026-09-22

### Added

- `ppo_liquid` agent (liquid time-constant recurrent cell).
- Zoom action and Bernoulli head for discrete actions.
- Spawn-distance curriculum driven by the hit ratio (up to 2000 m).
- More objects on the map.
- Hyperparameters saved and loaded as JSON alongside the checkpoint.

### Changed

- Starvation ends the episode as a truncation, without penalty; win reward only with at least one
  kill.

### Removed

- SAC agent.

### Fixed

- Turret oscillation, object spawn raycast, gamepad navigation in the file explorer.

## [1.2.4] - 2026-09-02

### Added

- Hit marker for the player, controls and graphics configuration menus.
- Training configuration logged with each run.

### Changed

- Entropy regulated by a PID Lagrangian towards a constant target (annealing dropped).
- Hit reward $1/(1+r^2)$; enemy fire cooldown removed; longer horizon ($\gamma$, $\lambda$).

### Fixed

- Truncated normal mean at inference.

## [1.2.3] - 2026-08-25

### Changed

- Release archive naming.

## [1.2.2] - 2026-08-25

### Changed

- Hit reward tuning.

## [1.2.1] - 2026-08-25

### Added

- Reticle and score on the pause menu.

## [1.2.0] - 2026-08-21

### Added

- Shell reserve with regeneration; penalty on received hits.
- One entropy temperature per continuous action; PID Lagrangian entropy control for PPO.
- Heightmap loading cache.

### Changed

- Hit reward from the miss distance and angle.
- PPO: the KL early stop no longer stops the critic.

### Fixed

- Damage on shell contact, SAC target (expectation of the min), normalisation layers in eval mode.

## [1.1.2] - 2026-07-31

### Added

- PPO agent, end-to-end tests, game-over popup.

### Changed

- Physics engine Bullet → Jolt.
- Training module renamed `arenai_agent`, LibTorch encapsulated.
- Hit reward from the shell's closest approach to a tank.

## [1.1.1] - 2026-07-19

### Changed

- Menu style, gamepad navigation in menus, file explorer to pick a checkpoint.

### Removed

- ExecuTorch conversion.

## [1.1.0] - 2026-07-18

### Added

- RmlUi menu, Xbox gamepad support, dynamic shadows, post-processing, spring camera.
- GitHub Actions CI with golden image tests.

### Changed

- Renderer GLES → OpenGL → Vulkan; shaders embedded; backend-independent view headers.

### Removed

- Android application.

## [1.0.0] - 2026-07-02

### Added

- Battle-royale tank game in a physics world; SAC agent trained on its camera frame; desktop game
  and Android app.

[1.3.7]: https://github.com/Ipsedo/ArenAI/compare/v1.3.6...v1.3.7
[1.3.4]: https://github.com/Ipsedo/ArenAI/compare/v1.3.2...v1.3.4
[1.3.2]: https://github.com/Ipsedo/ArenAI/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/Ipsedo/ArenAI/compare/v1.2.6...v1.3.1
[1.2.6]: https://github.com/Ipsedo/ArenAI/compare/v1.2.5...v1.2.6
[1.2.5]: https://github.com/Ipsedo/ArenAI/compare/v1.2.4...v1.2.5
[1.2.4]: https://github.com/Ipsedo/ArenAI/compare/v1.2.3...v1.2.4
[1.2.3]: https://github.com/Ipsedo/ArenAI/compare/v1.2.2...v1.2.3
[1.2.2]: https://github.com/Ipsedo/ArenAI/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/Ipsedo/ArenAI/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/Ipsedo/ArenAI/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/Ipsedo/ArenAI/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/Ipsedo/ArenAI/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Ipsedo/ArenAI/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Ipsedo/ArenAI/releases/tag/v1.0.0
