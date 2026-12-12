# Premises

Audience: Claude. A **premise** names a part of the code a piece of evidence was produced under;
`stale_evidence.py` reads this table (backticked git pathspecs, glob allowed, `*` crosses `/`).
Paths are current paths; a glob is kept wide enough to also match the old names of renamed files.
`owner` has no path: the entry rests on the developer's preference, never on a measurement.

| premise | paths | covers |
|---|---|---|
| reward | `arenai_agent/src/core/train_environment*` `arenai_agent/src/core/*potential*` `arenai_agent/src/core/firing_solution*` `arenai_agent/src/core/episode_shooting*` | reward terms, shaping, potential, hit / kill / damage credit |
| episode | `arenai_agent/src/core/train_environment*` `arenai_core/src/environment*` `arenai_core/include/arenai_core/environment*` `arenai_model/include/arenai_model/shell_economy*` | episode end, refill, reserve, shell economy, time limit, truncation |
| curriculum | `arenai_agent/src/core/*curriculum*` `arenai_core/src/spawn*` | spawn zone, frontier bins, teacher rule |
| observation | `arenai_core/include/arenai_core/types.h` `arenai_core/src/environment*` `arenai_agent/src/core/train_environment*` `arenai_model/src/tank/panorama_camera*` `arenai_view/src/vulkan` | vision and panorama images, proprioception, sizes, camera |
| action | `arenai_model/src/tank` `arenai_core/src/environment*` `arenai_agent/src/agents/torch_types*` | action space, command semantics (delta, cubic response), turret / canon motors, gun laying |
| physics | `arenai_model/src` `arenai_model/include` | Jolt dynamics, ballistics, damage per part, terrain |
| network | `arenai_agent/src/networks` `arenai_agent/src/networks_utils` | actor / critic / encoders / recurrent cell architecture |
| distribution | `arenai_agent/src/distributions` | action distributions, log-prob, sampling, deterministic mode |
| entropy | `arenai_agent/src/agents/entropy_alphas*` `arenai_agent/src/networks/entropy*` | entropy targets, α regulators, σ clamps |
| loss | `arenai_agent/src/agents` | objectives, advantage / GAE, return scaling, minibatches, KL stop, update loop |
| hyperparams | `arenai_agent/src/agents/*hyperparams*` `arenai_agent/src/agents/agent_cli*` `arenai_agent/src/main.cpp` | defaults (γ, λ, lr, sizes, epochs) |
| probe | `arenai_agent/probe/probe.cpp` `arenai_agent/probe/main.cpp` `arenai_agent/probe/*gradients*` `arenai_agent/probe/*replay*` | the probe instrument and its exports |
| match | `arenai_agent/probe/match.cpp` | game-rule match instrument |
| owner | | the developer's preference or principle: never stale |
