# Neural architecture

Actor and critic of the four agents: `ppo`, `ppo_liquid`, `ppg`, `sac`. All share the three
encoders (vision, panorama, state), the encoding $z \in \mathbb{R}^{131}$ and the policy heads.
In every agent one panorama encoder is shared by all its networks and trained only by its own
[mask loss](#mask-loss). Each vision encoder is supervised by an [aim mask](#aim-mask-details) of
the enemies in sight and reaches the trunk only through the 3 values of its spatial softmax.

| agent | trunk | actor | critic | weights shared between actor and critic |
|---|---|---|---|---|
| `ppo` | MLP | [Actor](#actor) | [Critic](#critic), $V(s)$ | the panorama encoder |
| `ppo_liquid` | LTC cell | [Actor](#actor) | [Critic](#critic), $V(s)$ | the panorama encoder |
| `ppg` | MLP | [Actor](#actor) + auxiliary value head ([PPG](#ppg)) | [Critic](#critic), $V(s)$ | the panorama encoder |
| `sac` | MLP | trunk and heads on the critic's encoding ([SAC](#sac)) | twin $Q$ + target copy ([SAC](#sac)) | the three encoders; vision by the critic and the aim mask loss, state by the critic only, panorama by the mask loss only |

Sizes below are the defaults (`ppo_hyperparams.h`, `liquid_ppo_hyperparams.h`,
`ppg_hyperparams.h`, `sac_hyperparams.h`) and the compile-time constants of `arenai_core/types.h`
and `arenai_model/constants.h`. $B$ is the batch size.

## Inputs

| input | tensor | content |
|---|---|---|
| vision | `uint8` $[B, 3, 128, 256]$ | camera on the canon, 79° wide (45° zoomed) |
| panorama | `uint8` $[B, 3, 32, 512]$ | 4 level views of 90° above the turret, side by side, left to right; the middle column is the canon heading, both ends meet straight behind; the tank's own parts are not drawn |
| state | `float` $[B, 146]$ | proprioception (144) + remaining shells ratio + cooldown ratio |

Both images are scaled to $[-1, 1]$ at the entry of their encoder: $x \leftarrow 2x/255 - 1$.

## Actor

Actor of `ppo`, `ppo_liquid` and `ppg`. The `sac` actor has the same MLP trunk and the same heads
but reads $z$ from the critic's encoders ([SAC](#sac)). Dotted arrows carry no gradient or exist
at training time only. `ppo_liquid` splits the trunk in two cells reading the same $z$: the drive
cell feeds the `dir_x`, `dir_y` heads only, the aim cell the canon, fire and zoom heads (its
μ, σ then cover `canon_x`, `canon_y` only).

```mermaid
flowchart TB
    subgraph VE["Vision encoder — AimMaskNetwork"]
        direction TB
        V0["vision<br/>3 × 128 × 256"]
        V1["Conv 3×3, stride 2, pad 1 · GroupNorm(2) · SiLU<br/>16 × 64 × 128"]
        V2["Conv 3×3, stride 2, pad 1 · GroupNorm(4) · SiLU<br/>32 × 32 × 64"]
        V3["Conv 3×3, stride 2, pad 1 · GroupNorm(8) · SiLU<br/>64 × 16 × 32"]
        V4["Conv 3×3, stride 2, pad 1 · GroupNorm(16) · SiLU<br/>128 × 8 × 16"]
        VL["Conv 1×1<br/>aim mask logits ℓ, 8 × 16"]
        VF["Spatial softmax<br/>s = (x̄, ȳ, tanh(max ℓ / 4)) ∈ ℝ^3"]
        V0 --> V1 --> V2 --> V3 --> V4 --> VL --> VF
    end

    subgraph PE["Panorama encoder — PanoramaMaskNetwork, shared with the critic"]
        direction TB
        P0["panorama<br/>3 × 32 × 512"]
        P1["Conv 3×3, stride 2, circular pad in width · GroupNorm(2) · SiLU<br/>16 × 16 × 256"]
        P2["Conv 3×3, stride 2, circular pad in width · GroupNorm(4) · SiLU<br/>32 × 8 × 128"]
        P3["Conv 3×3, stride 2, circular pad in width · GroupNorm(8) · SiLU<br/>64 × 4 × 64"]
        P4["Conv 1×1<br/>4 × 4 × 64"]
        P5["Mean over the 4 rows<br/>4 × 64"]
        P6["Conv 1×1<br/>64 logits, one per bearing column"]
        PF["Sigmoid<br/>64 probabilities"]
        P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> PF
    end

    subgraph SE["State encoder"]
        direction TB
        S0["state<br/>146"]
        S1["Linear (no bias) · LayerNorm · SiLU<br/>64"]
        S0 --> S1
    end

    VF --> CAT["Concatenate<br/>z ∈ ℝ^131"]
    PF -. "stop-gradient" .-> CAT
    S1 --> CAT

    Y["Mask labels<br/>simulator state, training only"] -.-> ML["Mask loss<br/>binary cross-entropy per column"]
    P6 -.-> ML

    YA["Aim mask labels<br/>simulator state, training only"] -.-> AML["Aim mask loss ×1<br/>added to the actor loss"]
    VL -.-> AML

    CAT --> TRUNK["Trunk<br/>ppo_liquid : aim LTC cell, 128 neurons, state x_a ∈ ℝ^128<br/>ppo, ppg : MLP 131 → 256 → 128<br/>h ∈ ℝ^128"]
    X["x_(t−1) = (x_a, x_d) ∈ ℝ^256<br/>(ppo_liquid only)"] -.-> TRUNK
    TRUNK -.-> XN["x_t"]

    CAT --> DRIVE["Drive LTC cell, ppo_liquid only<br/>128 neurons, state x_d ∈ ℝ^128<br/>h_d ∈ ℝ^128"]
    X -.-> DRIVE
    DRIVE --> DMU["Linear<br/>μ of dir_x, dir_y"]
    DRIVE --> DSG["Linear · SoftClamp[−5, −0.357] · exp<br/>σ of dir_x, dir_y"]
    DMU --> A
    DSG --> A

    TRUNK --> MU["Linear<br/>μ ∈ ℝ^4"]
    TRUNK --> SG["Linear · SoftClamp[−5, −0.357] · exp<br/>σ ∈ ℝ^4"]
    TRUNK --> DP["Linear · Sigmoid<br/>p ∈ [0, 1]^2"]

    MU --> A["a = tanh(u), u ~ 𝒩(μ, σ)<br/>dir_x, dir_y, canon_x, canon_y"]
    SG --> A
    DP --> D["d ~ Bernoulli(p)<br/>fire, zoom"]
```

## Critic

Critic of `ppo`, `ppo_liquid` and `ppg`: same encoders and same trunk as the actor, ending on one
value. The vision encoder (with its own aim mask head and loss, added to the value loss), the
state encoder and the trunk have their own weights; the panorama encoder is the very instance the
actor holds.

```mermaid
flowchart TB
    V["vision<br/>3 × 128 × 256"] --> VE["Vision encoder<br/>4 × (Conv 3×3 s2 · GroupNorm · SiLU) · Conv 1×1 · spatial softmax<br/>3"]
    P["panorama<br/>3 × 32 × 512"] --> PE["Panorama encoder, shared with the actor<br/>3 × (circular Conv 3×3 s2 · GroupNorm · SiLU) · Conv 1×1 · mean over rows · Conv 1×1 · Sigmoid<br/>64"]
    S["state<br/>146"] --> SE["State encoder<br/>Linear (no bias) · LayerNorm · SiLU<br/>64"]

    VE --> CAT["Concatenate<br/>z ∈ ℝ^131"]
    PE -. "stop-gradient" .-> CAT
    SE --> CAT

    CAT --> TRUNK["Trunk<br/>ppo_liquid : LTC cell, 128 neurons, state x_t ∈ ℝ^128<br/>ppo, ppg : MLP 131 → 256 → 128<br/>h ∈ ℝ^128"]
    X["x_(t−1) ∈ ℝ^128<br/>(ppo_liquid only)"] -.-> TRUNK
    TRUNK -.-> XN["x_t"]

    TRUNK --> VAL["Linear<br/>V(s) ∈ ℝ"]
```

## Trunk

**LTC cell (`ppo_liquid`)**, `LiquidCell`. One decision integrates the state $x \in \mathbb{R}^{128}$
over $K = 6$ sub-steps of $\delta = \Delta t / K$, $\Delta t = 0.1$ s:

```math
f = \mathrm{SiLU}(W_r\, x + W_z\, z + b), \qquad
x \leftarrow \frac{x + \delta\, f \odot a}{1 + \delta\,(1/\tau + f)}
```

```math
h = \mathrm{SiLU}\big(\mathrm{LayerNorm}(W_o\, x)\big)
```

- $z \in \mathbb{R}^{131}$: the concatenated encodings; $W_z \in \mathbb{R}^{128 \times 131}$,
  $W_r \in \mathbb{R}^{128 \times 128}$, $W_o \in \mathbb{R}^{128 \times 128}$, none with a bias.
- $\tau = \mathrm{softplus}(\tau_{raw}) + 10^{-3} \in \mathbb{R}^{128}$: learned time
  constants, log-spaced at initialisation; $a \in \mathbb{R}^{128}$: learned, initialised at
  $1/\tau$.
- $x$ is carried from one decision to the next and redrawn from $0.1 \cdot \mathcal{N}(0, I)$ at
  each episode start.

**MLP (`ppo`, `ppg`, `sac`)**: two blocks `Linear (no bias) · LayerNorm · SiLU`,
$131 \to 256 \to 128$; no memory. The `sac` critics use the same two blocks on a wider input,
$135 \to 256 \to 128$ ([SAC](#sac)).

## Heads

- **Continuous actions** (direction joystick, canon joystick): $u \sim \mathcal{N}(\mu, \sigma)$,
  $a = \tanh(u) \in [-1, 1]^4$. $\log \sigma$ goes through a `SoftClamp` (a sigmoid between the
  bounds) on $[-5, -0.357]$, so $\sigma \in [0.0067, 0.70]$.
- **Discrete actions** (fire, zoom): independent Bernoulli with probability $p$. With
  $m \in \lbrace 0, 1\rbrace^2$ the effect mask ($m_{fire} = 1$ iff the tank can fire, $m_{zoom} = 1$), a fire
  without effect carries no log-probability, no entropy and no gradient; `sac` also samples it
  from $p \odot m$, so it is never engaged.
- **Value**: one linear output, no activation.

## PPG

`ppg` is `ppo` with one more output on the actor and one more training phase. The critic is
unchanged.

**Network difference**: the actor (`DistillationActor`) carries an auxiliary value head
$V_\pi(s) = w^\top h + b$, one `Linear` $128 \to 1$ on the trunk output $h$, beside $\mu$, $\sigma$
and $p$. It is not read when acting.

```mermaid
flowchart TB
    S["s = (vision, panorama, state)"]

    subgraph ACTOR["Actor — DistillationActor (optimiser: actor)"]
        direction TB
        AE["3 encoders · Concatenate<br/>z ∈ ℝ^131"]
        AT["MLP 131 → 256 → 128<br/>h ∈ ℝ^128"]
        PI["Policy heads<br/>μ, σ ∈ ℝ^4 · p ∈ [0, 1]^2"]
        VP["Auxiliary value head — Linear<br/>V_π(s) ∈ ℝ"]
        AE --> AT
        AT --> PI
        AT --> VP
    end

    subgraph CRITIC["Critic — ValueFunction (optimiser: critic)"]
        direction TB
        CE["3 encoders · Concatenate<br/>z ∈ ℝ^131"]
        CT["MLP 131 → 256 → 128"]
        CV["Linear<br/>V(s) ∈ ℝ"]
        CE --> CT --> CV
    end

    S --> AE
    S --> CE

    PI --> LPOL["Policy phase<br/>clipped surrogate + entropy bonus"]
    CV --> LV["Policy and auxiliary phases<br/>(V(s) − R)²"]
    VP --> LAUX["Auxiliary phase<br/>(V_π(s) − R)²"]
    PI --> LCLONE["Auxiliary phase<br/>β_clone · KL(π_old ‖ π)"]

    OLD["π_old = (μ_old, σ_old, p_old)<br/>actor outputs frozen before the phase"] -. "no gradient" .-> LCLONE
    GAE["R = GAE advantage + V_rollout(s)"] -. "no gradient" .-> LV
    GAE -. "no gradient" .-> LAUX
```

**Phases.** A policy phase runs on each rollout; after every `n_pi` $= 8$ policy phases an
auxiliary phase runs on the rows of that same rollout.

| phase | epochs | loss | weights updated |
|---|---|---|---|
| policy, actor | 4 | clipped surrogate + entropy bonus, as `ppo` | actor: encoders, trunk, $\mu$, $\sigma$, $p$ heads; $V_\pi$ head receives no gradient |
| policy, critic | 8 | $(V(s) - R)^2$ | critic |
| auxiliary, actor | 4 | $L_{aux}$ | the whole actor, $V_\pi$ head included |
| auxiliary, critic | 4 | $(V(s) - R)^2$ | critic |

**Auxiliary loss.** The return target $R$ is distilled into the actor's features through $V_\pi$
while a behaviour-cloning term holds the policy where it was:

```math
L_{aux} = \mathbb{E}_s\Big[\big(V_\pi(s) - R(s)\big)^2
+ \beta_{clone}\,\big(D_c(s) + D_d(s)\big)\Big]
```

```math
D_c = \sum_{i=1}^{4} \left[\log\frac{\sigma_i}{\sigma_i^{old}}
+ \frac{(\sigma_i^{old})^2 + (\mu_i^{old} - \mu_i)^2}{2\,\sigma_i^2} - \frac12\right],
\qquad
D_d = \sum_{j \in \{fire,\, zoom\}} m_j \left[p_j^{old} \log\frac{p_j^{old}}{p_j}
+ (1 - p_j^{old}) \log\frac{1 - p_j^{old}}{1 - p_j}\right]
```

- $R(s)$: the return of the rollout, GAE advantage plus the value the critic gave when the rollout
  was evaluated; the same target as the critic's, a constant for both networks.
- $(\mu^{old}, \sigma^{old}, p^{old})$: the actor's outputs on every row of the rollout, computed
  once without gradient when the auxiliary phase starts.
- $D_c$: $\mathrm{KL}(\pi_{old} \Vert \pi)$ of the normals before the squash, which the $\tanh$
  leaves unchanged; $D_d$: the same divergence for the Bernoulli heads, masked by $m$.
- $\beta_{clone} = 1$.
- Every phase adds the [aim mask loss](#aim-mask-loss) of the network it trains: policy and
  auxiliary phases the actor's, critic epochs the critic's.

No gradient crosses between the two networks in either phase: the critic never sees $V_\pi$, the
actor never sees $V$.

## SAC

`sac` replaces the value critic by action-value critics and trains the vision and state encoders
through them only, plus the [aim mask loss](#aim-mask-details) on the vision encoder; the panorama
encoder is trained by the [mask loss](#mask-loss) alone.

```mermaid
flowchart TB
    S["s = (vision, panorama, state)"]
    SN["s′, n steps later"]

    subgraph ONLINE["Online critic — TwinQNetwork (optimiser: critic)"]
        direction TB
        ENC["State encoder — StateEncoder<br/>3 encoders · Concatenate<br/>z ∈ ℝ^131"]
        QIN["Concatenate (z, a)<br/>ℝ^135"]
        Q1["Q1 — MLP 135 → 256 → 128 · Linear<br/>ℝ^4, one value per (fire, zoom)"]
        Q2["Q2 — same structure, own weights<br/>ℝ^4"]
        ENC --> QIN
        QIN --> Q1
        QIN --> Q2
    end

    subgraph ACTOR["Actor head — SacActor (optimiser: actor)"]
        direction TB
        AH["MLP 131 → 256 → 128<br/>h ∈ ℝ^128"]
        AP["Policy heads<br/>μ, σ ∈ ℝ^4 · p ∈ [0, 1]^2"]
        AS["a = tanh(μ + σ ε), ε ~ 𝒩(0, I)<br/>combination law π(k) from p ⊙ m"]
        AH --> AP --> AS
    end

    subgraph TARGET["Target critic — TwinQNetwork (no optimiser)"]
        direction TB
        TENC["Own state encoder<br/>(panorama encoder shared with the online one)"]
        TQ["Q̄1, Q̄2<br/>ℝ^4 each"]
        TENC --> TQ
    end

    S --> ENC
    ENC -. "stop-gradient<br/>(z detached)" .-> AH
    AS -- "a (reparameterised)" --> QIN

    SN --> TENC
    SN -. "no gradient: online encoder + actor head<br/>give a′ and π(k)" .-> TQ

    Q1 --> LQ["Critic loss<br/>(Q1 − y)² + (Q2 − y)²"]
    Q2 --> LQ
    TQ -. "no gradient: target y" .-> LQ

    Q1 --> LA["Actor loss<br/>min(Q1, Q2) under π, minus α-weighted log π"]
    Q2 --> LA
    AS --> LA

    ALPHA["α ∈ ℝ^6 (optimiser: alpha)"] -. "detached" .-> LQ
    ALPHA -. "detached" .-> LA
    AS -. "detached entropies" .-> LAL["Temperature loss"]
    ALPHA --> LAL

    ONLINE -. "Polyak, τ = 0.005 per gradient step" .-> TARGET
```

### Critics

- **State encoder**: the three encoders of the [Actor](#actor) diagram and their concatenation,
  $z \in \mathbb{R}^{131}$, one instance held by the online critic and read by the actor.
- **How actions enter**: the continuous action $a \in [-1, 1]^4$ (after $\tanh$) is concatenated to
  $z$ at the input; the discrete actions are not inputs but index the output. Each critic returns
  $Q(s, a, \cdot) \in \mathbb{R}^{4}$, one value per combination $k \in \lbrace 0, \dots, 3\rbrace$ of the
  $n_d = 2$ discrete actions, $k = d_{fire} + 2 d_{zoom}$.
- **Each critic** $Q_c$, $c \in \lbrace 1, 2\rbrace$: two blocks `Linear (no bias) · LayerNorm · SiLU`,
  $135 \to 256 \to 128$, then `Linear` $128 \to 4$. $Q_1$ and $Q_2$ have separate weights and share
  the state encoder.
- **Target critic** $\bar Q_1, \bar Q_2$: a full copy with its own state encoder (vision and state
  encoders copied, panorama encoder shared with the online critic), initialised equal
  to the online critic, never differentiated, moved after each gradient step by
  $\bar\theta \leftarrow \tau \theta + (1 - \tau) \bar\theta$, $\tau = 0.005$.

### Actor head

`SacActor`: the MLP trunk $131 \to 256 \to 128$ and the three heads of the [Actor](#actor) diagram,
applied to the critic's $z$. It owns no encoder weight: the actor optimiser holds only the trunk
and the heads.

### Losses and gradient stops

Notation: $\pi_i(a_i \mid s)$ the density of continuous axis $i$; $\pi_j(d \mid s)$ the Bernoulli
of discrete action $j$ with probability $p_j$; $\pi(k \mid s) = \prod_j \mathrm{Bern}(k_j; p_j m_j)$
the probability of combination $k$, $k_j$ its bit $j$; $\alpha^c \in \mathbb{R}^4$,
$\alpha^d \in \mathbb{R}^2$ the temperatures.

Soft value of a state, exact over the four discrete combinations, one sample
$a \sim \pi(\cdot \mid s)$ on the continuous actions:

```math
V_Q(s) = \sum_{k=0}^{3} \pi(k \mid s)\Big[\min_c Q_c(s, a, k)
- \sum_j \alpha^d_j\, m_j \log \pi_j(k_j \mid s)\Big] - \sum_{i=1}^{4} \alpha^c_i \log \pi_i(a_i \mid s)
```

**Critic.** With $(s_t, a_t, k_t)$ a replayed transition, $n' \le n = 10$ the steps actually summed
(the sum stops at an episode cut: death or truncation, after which nothing is bootstrapped), $\gamma = 0.99$, $r$ the reward and $\bar V$ the soft value
computed with $\bar Q_c$:

```math
y = \sum_{l=0}^{n'-1} \gamma^l r_{t+l} + \gamma^{n'} \bar V(s_{t+n'}) \cdot
\mathbb{1}[\text{no cut}],
\qquad
L_Q = \mathbb{E}\Big[\big(Q_1(s_t, a_t, k_t) - y\big)^2 + \big(Q_2(s_t, a_t, k_t) - y\big)^2\Big]
```

**Actor.** With $\bar z$ the detached encoding of $s$ and $a = \tanh(\mu + \sigma \varepsilon)$:

```math
L_\pi = \mathbb{E}\Big[\sum_{i=1}^{4} \alpha^c_i \log \pi_i(a_i \mid s)
+ \sum_{k=0}^{3} \pi(k \mid s)\Big(\sum_j \alpha^d_j\, m_j \log \pi_j(k_j \mid s)
- \min_c Q_c(\bar z, a, k)\Big)\Big]
```

| loss | weights updated | gradient stops |
|---|---|---|
| $L_Q + \mathcal{L}_{aim}$ | vision and state encoders, $Q_1$, $Q_2$ | $y$ is computed without gradient: target critic, actor head and online encoder on $s_{t+n'}$, temperatures |
| $L_\pi$ | actor trunk and heads | $z$ detached before the actor trunk and before the $Q$ heads: nothing reaches the encoders; the gradient crosses $Q_1$, $Q_2$ to $a$ and to $\pi(k \mid s)$ but the actor optimiser holds no critic weight; temperatures detached |
| $L_\alpha$ | $\log \alpha$ | log-probabilities and entropies detached |

### Entropy temperatures

One temperature per action, $\alpha = \exp(\log \alpha) \in \mathbb{R}^{6}$ (4 continuous axes,
then fire and zoom), $\log \alpha$ a free parameter without bound, initialised at
$\alpha = 5 \cdot 10^{-4}$, with its own optimiser.

```math
L_\alpha = -\sum_{i=1}^{4} \log \alpha^c_i \;\mathbb{E}\big[\log \pi_i(a_i \mid s) + \bar H_c\big]
- \sum_j \log \alpha^d_j \;\mathbb{E}\big[\bar H_d\, m_j - H_j(s)\big]
```

- $\bar H_c$: continuous target per axis, the entropy of $\tanh(u)$, $u \sim \mathcal{N}(0, 0.1^2)$
  (`target_sigma` $= 0.1$), estimated by sampling when the trainer is built.
- $\bar H_d = 0.3 \ln 2$: discrete target, a share (`discrete_target_entropy_ratio`) of the
  maximum Bernoulli entropy.
- $H_j(s) = -\sum_k \pi(k \mid s) m_j \log \pi_j(k_j \mid s)$: entropy of discrete action $j$,
  zero when it has no effect.
- A temperature rises when its action's entropy is under the target and falls otherwise.

## Aim mask details

`AimMaskNetwork`, one per actor and one per critic (`sac`: one, in the online critic's state
encoder). Four strided blocks bring the vision to a grid of $8 \times 16$ cells of 128 channels; a
$1 \times 1$ convolution gives one logit $\ell_{rc}$ per cell, $r \in \lbrace 0, \dots, 7\rbrace$ from the
top, $c \in \lbrace 0, \dots, 15\rbrace$ from the left. The trunk reads the vision only through

```math
\pi_{rc}=\frac{e^{\ell_{rc}}}{\sum_{r'c'} e^{\ell_{r'c'}}},\qquad
s=\Big(\sum_{rc}\pi_{rc}\,x_c,\ \sum_{rc}\pi_{rc}\,y_r,\ \tanh\big(\tfrac{1}{4}\max_{rc}\ell_{rc}\big)\Big)\in[-1,1]^3
```

with $x_c = (2c + 1)/16 - 1$ and $y_r = (2r + 1)/8 - 1$ the cell centres. $s$ is not detached:
the policy, value or $Q$ gradient flows through the softmax into the logits and the blocks, beside
the mask loss.

### Aim mask loss

Added with coefficient 1 (`AIM_MASK_COEFFICIENT`) to the loss of the network that owns the
encoder: actor loss (and the `ppg` auxiliary loss), value loss, $L_Q$.

```math
\mathcal{L}_{aim}=\frac{1}{\sum_{rc} m_{rc}}\sum_{r,c} m_{rc}\,\mathrm{BCE}\big(\ell_{rc},\ y_{rc}\big)
```

- $y_{rc} = 1$ when cell $(r, c)$ meets the projected footprint of an enemy in sight: a rectangle
  of half-length 3.5 m and half-height 1.5 m around the enemy's chassis, projected by the
  view-projection matrix the vision frame was rendered with (zoom and camera collision included).
  In sight: the segment from the vision camera to the chassis meets no obstacle farther than 8 m
  from the enemy.
- $m_{rc} = 0$ on a cell covered only by enemies out of sight, 1 elsewhere; a dead tank has
  $m = 0$ everywhere.
- The labels come from the simulator (`TrainTankEnvironment::view_sightings`, then the pure
  function `aim_mask_labels`), are handed to the collector before each act (`on_aim_mask`) and are
  stored with each transition in the rollout or replay buffer. The game runs the encoder on the
  image alone.

## Panorama encoder details

`PanoramaMaskNetwork`, one instance per agent, built by the agent's factory and injected into each
of its networks: it is written in both `actor.pt` and `critic.pt`, and the game needs `actor.pt`
only.

- The panorama covers the full turn, so its left and right borders are neighbours: each strided
  convolution pads the width with the columns of the other border (circular) and the height with
  zeros.
- After three blocks one column spans 5.625° of bearing. A $1 \times 1$ convolution keeps 4
  channels per cell, the mean over the 4 rows drops the height, and a second $1 \times 1$
  convolution gives one logit $\ell_j$ per bearing column $j \in \lbrace 0, \dots, 63\rbrace$. Column 0 starts
  straight behind and the index grows turning right; the canon heading is the border between
  columns 31 and 32.
- The trunks read $p_j = \sigma(\ell_j)$, detached: no policy, value or $Q$ loss sends a gradient
  to the encoder.

### Mask loss

The encoder is trained alone, by its own Adam optimiser (`PanoramaMaskLearner`, learning rate
$3 \cdot 10^{-4}$, batches of 512 panoramas, one pass), to predict which bearing columns hold a
visible enemy:

```math
\mathcal{L}_{mask}=\frac{1}{\sum_j m_j}\sum_{j=0}^{63} m_j\,\mathrm{BCE}\big(\ell_j,\ y_j\big)
```

- $y_j = 1$ when an enemy closer than 400 m, in sight, has its bearing in column $j$; else 0. In
  sight: the segment from the panorama camera to the top of the enemy's turret meets no obstacle,
  and its elevation is inside the panorama's vertical field ($\pm 14°$).
- $m_j = 0$ on an ambiguous column — one an enemy overlaps by its angular half-width
  $\arctan(4 \text{ m} / \text{distance})$ while being out of sight, too far, or centred in
  another column — and 1 elsewhere. A column with $y_j = 1$ always has $m_j = 1$.
- The labels come from the simulator state (`TrainTankEnvironment::enemy_sightings`, then the pure
  function `panorama_mask_labels`), at training time only: the game runs the encoder on the image
  alone.
- The training loop gives the learner every panorama with its sightings; each trainer calls
  `fit()` right after its own update, so a rollout is collected and optimised with the same
  encoder. `fit()` passes over the panoramas observed since the previous call, then forgets them.
