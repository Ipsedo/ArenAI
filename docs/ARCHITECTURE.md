# Architecture

ArenAI is a tank-arena game whose enemies are neural agents trained by reinforcement learning.
Each enemy tank only sees what its own camera renders, plus a few body sensors, and drives the
same controls as the human player.

This document explains how the code is organised: the modules and their dependencies, the public
types of the three foundation modules (model, view, controller), and how a frame flows through
the simulation core, the desktop game and the training program. The neural networks themselves
are described in [neural_architecture.md](neural_architecture.md).

## Contents

- [Modules](#modules)
- [Public interfaces](#public-interfaces)
  - [Controller](#controller--arenai_controller)
  - [View](#view--arenai_view)
  - [Model](#model--arenai_model)
- [Core: one simulation frame](#core-one-simulation-frame--arenai_core)
- [Desktop: the playable game](#desktop-the-playable-game--arenai_desktop)
- [Training](#training--arenai_agent)
- [Where to change what](#where-to-change-what)

## Modules

The repository is a set of CMake targets, one folder each. Every library exposes its contract in
`<module>/include/<module>/` and hides its implementation in `<module>/src/`: the physics engine
(Jolt), the renderer (Vulkan), the windowing library (GLFW) and the UI library (RmlUi) never
appear in a public header.

```mermaid
flowchart BT
    utils["<b>arenai_utils</b><br/>file reader, cache,<br/>double buffer, logging"]
    controller["<b>arenai_controller</b><br/>input events, user_input,<br/>Controller"]
    view["<b>arenai_view</b><br/>Vulkan rendering,<br/>window, cameras"]
    model["<b>arenai_model</b><br/>Jolt physics, tanks,<br/>items, shells"]
    core["<b>arenai_core</b><br/>BaseTanksEnvironment,<br/>vision thread pool"]
    agent["<b>arenai_agent</b><br/>agents, networks,<br/>training, probes"]
    desktop["<b>arenai_desktop</b><br/>playable game,<br/>menu, HUD"]

    view --> utils
    view --> controller
    model --> utils
    model --> view
    model --> controller
    core --> model
    core --> view
    agent --> core
    desktop --> agent
    desktop --> core
```

An arrow reads "depends on". Dependencies only go downward in this picture; a lower module never
includes a header of a higher one.

| module | kind | role |
|---|---|---|
| `arenai_utils` | library | resource file reader interface, cache, lock-free double buffer, logging, singleton |
| `arenai_controller` | library | device-independent input: window event callbacks, the `user_input` command, the `Controller` interface |
| `arenai_view` | library | Vulkan renderers (window and offscreen), window and gamepad access, cameras |
| `arenai_model` | library | the simulated world: physics engine, items, tanks, shells, rewards |
| `arenai_core` | library | the environment: steps the world, renders every agent's vision in parallel, returns observations |
| `arenai_agent` | library + executables | the agents (`ppo`, `ppo_liquid`, `ppg`, `sac`), their networks, the training loop and the evaluation tools |
| `arenai_desktop` | executable | the game: menu, HUD, player input, one match against the trained agents |

Executables:

| executable | source | purpose |
|---|---|---|
| `arenai_desktop` | `arenai_desktop/src/main.cpp` | the playable game |
| `arenai_agent_train` | `arenai_agent/src/main.cpp` | trains an agent, writes checkpoints and `metrics.csv` |
| `arenai_agent_probe` | `arenai_agent/probe/probe.cpp` | measures a checkpoint's behaviour in the training environment |
| `arenai_agent_match` | `arenai_agent/probe/match.cpp` | plays a checkpoint under the game's rules, without a window |
| `arenai_agent_idle_duel` | `arenai_agent/probe/idle_duel.cpp` | trains or plays the agent against a motionless target, one arena per shooter |
| `arenai_agent_sigma_gradients` | `arenai_agent/probe/sigma_gradients.cpp` | gradient diagnostic on a checkpoint |
| `arenai_agent_trigger_gradients` | `arenai_agent/probe/trigger_gradients.cpp` | per-term actor gradient effect on the fire logit and on the canon σ and μ |
| `arenai_agent_panorama_gradients` | `arenai_agent/probe/panorama_gradients.cpp` | per-head policy gradient into chosen actor parameter groups (panorama encoder by default), projected on turning the gun toward the nearest enemy |
| `arenai_agent_drive_cut_replay` | `arenai_agent/probe/drive_cut_replay.cpp` | actor update replay with and without the drive gradient in the trunk |
| `arenai_agent_chunk_reset_check` | `arenai_agent/probe/chunk_reset_check.cpp` | act-time policy and value against the trainer's chunk re-run, per row, around episode starts |
| `arenai_agent_render_bench` | `arenai_agent/probe/render_bench.cpp` | times the training environment's step and startup, dumps the reset frames |

Other folders: `resources/` (meshes, height maps, cube maps, fonts, menu documents, shipped
trained models), `cmake/` (helper modules, shader compilation), `scripts/` (CI packaging, golden
image tooling), `arenai_agent/python/` (metrics visualisation, checkpoint conversion). Each
module has its own GoogleTest suite in `<module>/tests/`.

## Public interfaces

The three diagrams below show the public headers only. Each abstract type has one implementation
in `src/`, obtained through a factory function, so callers never name a concrete class.

### Controller — `arenai_controller`

The module separates two things: *what the device did* (callbacks fed by the window) and *what
the tank is asked to do* (`user_input`). An `EventHandler` translates the first into the second
and forwards it to `Controller`s.

`user_input` is the single command format of the project: the player's devices produce it, and so
does a neural agent (`core::Action` is an alias of `user_input`). A tank cannot tell who drives it.

```mermaid
classDiagram
    direction LR

    class AbstractKeyboardCallback {
        <<interface>>
        +on_key(key, action)
        +on_mouse_move(x, y)
        +on_mouse_button(button, action)
        +on_scroll(x_offset, y_offset)
    }
    class AbstractGamepadCallback {
        <<interface>>
        +on_gamepad_button(button, action)
        +on_joystick(x, y, stick)
        +on_trigger(z, trigger)
    }
    class EventHandler~Input~ {
        <<abstract>>
        +add_controller(controller)
        +on_event(event) bool
        #to_output(event) user_input
    }
    class Controller {
        <<interface>>
        +apply_input(user_input)
    }
    class user_input {
        <<struct>>
        joystick left_joystick
        joystick right_joystick
        button fire_button
        button zoom_button
    }

    EventHandler --> "0..*" Controller : forwards to
    EventHandler ..> user_input : produces
    Controller ..> user_input : consumes
```

`callback.h` also defines the device vocabulary (`Key`, `MouseButton`, `GamepadButton`,
`GamepadJoystick`, `GamepadTrigger`, `InputAction`, `CursorMode`), and `input_names.h` converts
keys and buttons to and from strings for the saved bindings.

### View — `arenai_view`

Everything starts from a **graphic backend**. `make_vulkan_backend()` returns a headless one
(training, agents' vision); `make_glfw_vulkan_backend()` returns a windowed one (the game). A
backend builds **renderers** bound to a camera and **drawables** (meshes ready to be drawn). A
renderer is then fed, each frame, the list of `(name, model matrix)` of the objects to draw.

```mermaid
classDiagram
    direction TB

    class AbstractGraphicBackend {
        <<interface>>
        +render_context() AbstractRenderContext
        +make_offscreen_renderer(width, height, light_pos, camera) AbstractOffscreenRenderer
        +drawable_factory() AbstractDrawableFactory
        +renderer_info() string
        +release_thread()
    }
    class AbstractWindowedGraphicBackend {
        <<interface>>
        +get_window() AbstractWindow
        +make_player_renderer(light_pos, camera, settings) AbstractPlayerRenderer
        +ui_render_interface() RenderInterface
        +begin_ui_pass(pass, width, height)
        +end_ui_pass()
        +present()
        +set_vsync(vsync)
    }
    class AbstractRenderer {
        <<interface>>
        +add_drawable(name, drawable)
        +remove_drawable(name)
        +draw(model_matrices)
        +make_current()
        +release_current()
        +last_view_projection() mat4
    }
    class AbstractOffscreenRenderer {
        <<interface>>
        +draw_and_get_frame(model_matrices) image
    }
    class AbstractPlayerRenderer {
        <<interface>>
        +set_window_size(width, height)
    }
    class AbstractDrawableFactory {
        <<interface>>
        +make_mesh(vertices) AbstractMesh
        +make_cube_texture(file_reader, pngs_root_path) AbstractCubeTexture
        +make_cube_map(texture) AbstractDrawable
        +make_diffuse(mesh, color) AbstractDrawable
        +make_hatched(mesh, color) AbstractDrawable
        +make_pbr(mesh, material) AbstractDrawable
    }
    class AbstractMesh {
        <<interface>>
    }
    class AbstractCubeTexture {
        <<interface>>
    }
    class AbstractDrawable {
        <<interface>>
        +draw(mvp_matrix, mv_matrix, light_pos, camera_pos)
    }
    class AbstractCamera {
        <<interface>>
        +pos() vec3
        +look() vec3
        +up() vec3
        +fov() float
        +pivot() vec3
    }
    class StaticCamera
    class CollisionCamera
    class AbstractWindow {
        <<interface>>
        +should_close() bool
        +poll_events()
        +set_keyboard_callback(callback)
        +set_gamepad_callback(callback)
        +set_resize_callback(callback)
        +set_cursor_mode(mode)
        +set_fullscreen(fullscreen)
        +list_gamepads() GamepadInfo[]
    }
    class AbstractRenderContext {
        <<interface>>
        +make_current()
        +release_current()
    }

    AbstractGraphicBackend <|-- AbstractWindowedGraphicBackend
    AbstractRenderer <|-- AbstractOffscreenRenderer
    AbstractRenderer <|-- AbstractPlayerRenderer
    AbstractCamera <|.. StaticCamera
    AbstractCamera <|.. CollisionCamera
    CollisionCamera o-- AbstractCamera : wraps

    AbstractGraphicBackend ..> AbstractOffscreenRenderer : creates
    AbstractGraphicBackend ..> AbstractDrawableFactory : provides
    AbstractGraphicBackend ..> AbstractRenderContext : provides
    AbstractWindowedGraphicBackend ..> AbstractPlayerRenderer : creates
    AbstractWindowedGraphicBackend ..> AbstractWindow : provides
    AbstractDrawableFactory ..> AbstractDrawable : creates
    AbstractDrawableFactory ..> AbstractMesh : uploads
    AbstractDrawableFactory ..> AbstractCubeTexture : uploads
    AbstractDrawable o-- AbstractMesh : shares
    AbstractRenderer o-- "0..*" AbstractDrawable : named
    AbstractRenderer ..> AbstractCamera : looks through
```

- `AbstractOffscreenRenderer::draw_and_get_frame` returns the pixels: this is an agent's eye.
- `AbstractMesh` and `AbstractCubeTexture` are GPU resources uploaded once and shared by every
  drawable made from them, in any renderer of the same backend; a drawable only adds its own
  colour. Meshes are indexed at upload (identical positions share one vertex).
- Internally, the pipelines of a scene format (`ScenePipelines`) are built once and injected into
  the renderers: one set for all offscreen renderers, one per player renderer.
- `AbstractPlayerRenderer` draws the player's view in the window, with shadows, MSAA and
  post-processing driven by `PlayerRendererSettings`. Its scene holds linear HDR light and is made
  of `make_pbr` drawables (metalness and roughness per object); the agents' renderers draw
  `make_diffuse` and `make_hatched` drawables in display colours.
- `VulkanPostProcess` runs the player's effects in order: ambient occlusion, bloom over six scales,
  sunlight marched through the fog and the shadow map, then the composite that tonemaps and grades.
  `VulkanRenderer` hands them the light of the frame as one `SceneLighting` value.
- The agents' diffuse shaders read the sun's world position as a view-space one: their light follows
  the camera, unlike the player's.
- `AbstractWindow` receives the callbacks of `arenai_controller`: the view owns the devices, the
  controller module owns their meaning.
- `CollisionCamera` decorates another camera and pulls it forward when an obstacle hides the
  pivot (the player's third-person camera).
- The UI passes (`begin_ui_pass` / `end_ui_pass`) let the menu and the HUD draw on top of the
  scene. Only a forward-declared `Rml::RenderInterface` crosses the API.

### Model — `arenai_model`

`make_physic_engine()` returns the world. Its two factories populate it: **items** (terrain,
props, tank parts, shells) and **tanks**. A tank is an assembly of items that also provides the
camera to look through and the controllers to drive it.

```mermaid
classDiagram
    direction TB

    class AbstractPhysicEngine {
        <<interface>>
        +step(delta)
        +ray_cast(from, to, ignored) vec3
        +get_items() Item[]
        +remove_bodies_and_constraints()
        +get_item_factory() ItemFactory
        +get_tank_factory() TankFactory
    }
    class ItemFactory {
        <<interface>>
        +make_sphere_item(name, file_reader, position, scale, mass) Item
        +make_cube_item(name, file_reader, position, scale, mass) Item
        +make_tetra_item(name, file_reader, position, scale, mass) Item
        +make_cylinder_item(name, file_reader, position, scale, mass) Item
        +make_height_map_item(name, file_reader, height_map_file, pos, scale) Item
    }
    class TankFactory {
        <<interface>>
        +make_enemy_tank(file_reader, prefix_name, chassis_pos, shell_economy, terrain_floor_y) EnemyTank
        +make_player_tank(file_reader, prefix_name, chassis_pos) PlayerTank
    }
    class Item {
        <<abstract>>
        +get_name() string
        +get_shape() Shape
        +get_model_matrix() mat4
        +get_linear_velocity() vec3
        +get_angular_velocity() vec3
        +tick()
        +on_contact(other)
        +need_destroy() bool
    }
    class Shape {
        <<interface>>
        +get_vertices()
        +get_normals()
        +get_id() string
    }
    class LifeItem {
        +is_dead() bool
        +health_ratio() float
        +receive_damages(impact) float
        +consume_hits_received() ImpactInfo[]
    }
    class ItemProducer {
        <<interface>>
        +get_produced_items() Item[]
    }
    class Tank {
        <<interface>>
        +get_camera() AbstractCamera
        +get_items() Item[]
        +get_controllers() Controller[]
        +load_shell_shapes()
        +is_dead() bool
        +get_score() int
        +get_chassis() Item
        +get_canon() Item
    }
    class EnemyTank {
        <<interface>>
        +get_panorama_cameras() AbstractCamera[]
        +get_proprioception() float[]
        +get_remaining_shells_ratio() float
        +get_cooldown_ratio() float
        +get_can_fire() bool
        +tick(tanks)
        +get_reward() float
        +get_last_reward_detail() RewardDetail
    }
    class PlayerTank {
        <<interface>>
        +consume_hits() PlayerHits
        +consume_received_impacts() ImpactInfo[]
        +destroy()
    }
    class ShellEconomy {
        <<struct>>
        int initial_shells
        int shells_per_hit
        int max_shells
    }

    AbstractPhysicEngine ..> ItemFactory : provides
    AbstractPhysicEngine ..> TankFactory : provides
    AbstractPhysicEngine o-- "0..*" Item
    ItemFactory ..> Item : creates
    TankFactory ..> EnemyTank : creates
    TankFactory ..> PlayerTank : creates
    TankFactory ..> ShellEconomy
    Item --> Shape
    Tank <|-- EnemyTank
    Tank <|-- PlayerTank
    Tank o-- "1..*" Item : parts
    Tank ..> AbstractCamera : arenai_view
    Tank ..> Controller : arenai_controller
```

- `Item` is what the physics moves and what the renderers draw: a name, a `Shape` (mesh) and a
  model matrix. The name is the key that links a physics body to its drawable. The parts of a dead
  enemy tank are published under `wreck_drawable_name(name)` (`arenai_core`). The agents' renderers
  draw that name with a `make_hatched` drawable of the same mesh and colour, so a wreck is visible as
  such to an agent; the player renderer draws it with the same `make_pbr` drawable as
  the living tank.
- `EnemyTank` is the agent's body. It exposes what an agent observes (proprioception, shells,
  cooldown, cameras) and what training needs (reward and its detail). `tick()` resolves its
  shells against the other tanks.
- `PlayerTank` reports what the HUD displays (hits scored, impacts received).
- `ShellEconomy` sets the ammunition rules; `GAME_SHELL_ECONOMY` is the game's.
- `constants.h` holds the sizes shared with the networks (state vector size, number of
  continuous and discrete actions) and the physical constants (shell speed, turret speeds).

## Core: one simulation frame — `arenai_core`

`BaseTanksEnvironment` assembles the three modules above into something an agent can play: it
owns the physics engine and the enemy tanks, and returns one `State` per tank.

```mermaid
classDiagram
    direction LR

    class BaseTanksEnvironment {
        <<abstract>>
        +reset(spawn_area, shell_economies) State[]
        +step(time_delta, actions) Step[]
        +seed(seed)
        +stop_drawing()
        #advance_frame(time_delta, actions)
        #render_frame(with_visions)
        #tick_frame()
        #read_states() State[]
        #clears_scenery(from, to) bool
        #on_draw(model_matrices)*
        #on_reset_physics(engine)*
        #on_reset_drawables(engine)*
    }
    class EnemyVisionThreadPool {
        +start_thread(tanks, backend, file_reader, matrices, items)
        +set_model_matrices(model_matrices)
        +begin_frame()
        +loop_wait()
        +read_vision(index) image
        +read_panorama(index) image
        +kill_threads()
    }
    class State {
        <<struct>>
        image vision
        image panorama
        float[] proprioception
        float remaining_shells_ratio
        float cooldown_ratio
        bool can_fire
    }
    class TrainTankEnvironment
    class DesktopGameEnvironment

    BaseTanksEnvironment *-- EnemyVisionThreadPool
    BaseTanksEnvironment ..> State : returns
    BaseTanksEnvironment <|-- TrainTankEnvironment : arenai_agent
    BaseTanksEnvironment <|-- DesktopGameEnvironment : arenai_desktop
```

A `Step` is the tuple `(State, Reward, IsDone, IsTruncated)`, one per tank. The compile-time
sizes of the two images are in `types.h`: the **vision** (256 × 128, camera on the canon) and
the **panorama** (1024 × 64, four 90° views around the turret).

### The frame

A frame is four stages, each a protected method, so that a subclass can recompose them (the
training environment repeats physics frames between two renders, the game renders the player's
view on every frame).

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Caller (train loop or game)
    participant Env as BaseTanksEnvironment
    participant Tank as EnemyTank (x N)
    participant Engine as AbstractPhysicEngine
    participant Pool as EnemyVisionThreadPool
    participant Worker as Vision worker (x N threads)

    Caller->>Env: step(time_delta, actions)

    rect rgba(128, 128, 128, 0.12)
    Note over Env,Engine: advance_frame
    Env->>Tank: leave_arena() when outside the terrain
    Env->>Tank: controllers apply_input(action), or on_death()
    Env->>Engine: step(time_delta)
    end

    rect rgba(128, 128, 128, 0.12)
    Note over Env,Worker: render_frame
    Env->>Engine: get_items(), read as a (name, model matrix) list, wreck names for dead tanks' parts
    Env->>Pool: set_model_matrices(list)
    Env->>Pool: begin_frame()
    Pool-->>Worker: release the start barrier
    par one thread per tank
        Worker->>Worker: render the vision and the 4 panorama views
        Worker->>Pool: write both images to the tank's double buffers
    and the caller's thread
        Env->>Env: on_draw(list), the subclass hook
    end
    Env->>Pool: loop_wait()
    Worker-->>Pool: every worker reached the loop barrier
    end

    rect rgba(128, 128, 128, 0.12)
    Note over Env,Tank: tick_frame
    Env->>Tank: tick(tanks)
    Tank-->>Env: get_reward(), is_dead()
    end

    rect rgba(128, 128, 128, 0.12)
    Note over Env,Pool: read_states
    Env->>Pool: read_vision(i), read_panorama(i)
    Env->>Tank: get_proprioception(), shells, cooldown, can_fire
    end

    Env-->>Caller: (State, Reward, IsDone, IsTruncated) per tank
```

### Vision rendering

Rendering N cameras is the expensive part of a frame, so it runs on N worker threads, one per
enemy tank:

- Each worker owns its renderers: one offscreen renderer on the tank's canon camera and one per
  panorama camera. Its own tank's parts are left out of the panorama.
- `start_thread` uploads the scene's meshes and sky texture once; every worker's renderers draw
  them, so GPU memory does not grow with the number of tanks.
- Each worker draws the scene with its own random colours: an agent cannot rely on the colour of
  an object. A wreck keeps its part's colour, crossed by dark diagonal screen-space hatching of
  period 4 px on every render (the vision and the panorama views alike).
- The main thread publishes the frame's model matrices in a double buffer and opens a start
  barrier; workers render, write their images into per-tank double buffers, then meet the main
  thread on a loop barrier. `step()` therefore returns images of the frame it just simulated.
- A `ThreadLimiter` caps how many workers render at the same time (`vision_num_threads`).

### Reset

`reset()` stops the workers, empties the physics world, then rebuilds it: the height-map
terrain, N enemy tanks, each built with its own `ShellEconomy`, at random positions in the
spawn rectangle (`SpawnArea`: centre, $w \times h$), at least $0.6\sqrt{wh/N}$ apart (dart throwing,
`spawn_placement`), random props, and whatever the subclass adds in `on_reset_physics` (the game
adds the player's tank). It lets the world settle for a few physics frames, restarts the workers
and renders twice so that the first `State`s are valid.

## Desktop: the playable game — `arenai_desktop`

The game is one more subclass of the environment, wrapped in a session and a UI.

| folder | content |
|---|---|
| `src/main.cpp`, `src/game.cpp` | entry point and application loop (`run_gui`) |
| `src/core/` | `GameSession` (one match), `DesktopGameEnvironment`, settings and saved preferences, agent loading, minimap |
| `src/controller/` | keyboard/mouse and gamepad handlers, key bindings, `GameInputRouter` |
| `src/gui/` | `gui.h`, the UI contract; `rml/`, its RmlUi implementation (menu pages, HUD, popups, decorators) |

RmlUi is confined to `src/gui/rml/`: the rest of the game only includes `gui/gui.h`, which
exposes no RmlUi type. The UI documents and style sheets live in `resources/menu/`.

RmlUi pitfalls:

- The Vulkan render interface (`arenai_view/src/vulkan/ui/rml_render_interface.cpp`) has no layer
  or clip-mask hook: an RCSS `box-shadow`, `filter` or `backdrop-filter` renders as a white quad.
  Style with `background-color`, `border`, `border-radius` only; a browser mockup does not show it.
- Spatial navigation never crosses a scroll container (`overflow: auto` / `scroll`): a focusable
  scrollable region needs an explicit bridge, as `AiPage::ExplorerNavListener` does.
- A `data-event-change` handler runs before `data-value` writes the bound variable: pass
  `ev.value` to the handler.

### Application loop

```mermaid
flowchart TD
    start(["main: parse the window size"]) --> setup["run_gui<br/>load preferences and agent presets<br/>create the windowed Vulkan backend<br/>create the GUI"]
    setup --> menu{{"Main menu<br/>gui.main_menu().run()"}}
    menu -- Quit --> stop(["exit"])
    menu -- Play --> save["save preferences"]
    save --> load["Loading screen<br/>build a GameSession on a background thread:<br/>load the agent, create the environment, reset()"]
    load --> match{{"GameSession::run()<br/>one match"}}
    match -- Retry --> load
    match -- MainMenu --> menu
    match -- ExitGame --> stop
```

### One match

`GameSession::run()` loops until the match has an outcome. While playing, each iteration is one
physics frame at the frequency the agent was trained with; while paused or after the end, the
last frame is redrawn under a popup.

The agents do not decide on every frame: they decide every `action_repeat` frames (read from the
checkpoint's `config.json`), and the environment renders their visions only on the frame that
precedes a decision. The player's view is drawn on every frame.

```mermaid
sequenceDiagram
    autonumber
    participant Window as AbstractWindow
    participant Router as GameInputRouter
    participant Session as GameSession
    participant Agent as AbstractAgent
    participant Env as DesktopGameEnvironment
    participant Hud as HUD (gui.h)
    participant Backend as Windowed backend

    loop every frame, until the match has an outcome
        Session->>Window: poll_events()
        Window-->>Router: key, mouse and gamepad events
        Router-->>Env: player handlers turn them into user_input for the player tank
        Note over Router: while paused, events go to the popup instead

        opt decision frame (every action_repeat frames)
            Session->>Agent: act(states)
            Agent-->>Session: one action per enemy tank
        end

        Session->>Env: play_frame(dt, held actions, observe)
        Note over Env: advance_frame, then render_frame:<br/>on_draw draws the player's view,<br/>visions only when observe is true,<br/>then tick_frame
        Env-->>Session: new states when observe is true

        Session->>Hud: status, hit markers, damage arcs, aim point, minimap
        Session->>Hud: render()
        Session->>Backend: present()

        alt the player is dead
            Session->>Session: phase = GameOver, open the popup
        else no enemy left
            Session->>Session: phase = Victory, open the popup
        end
        Session->>Session: sleep until the frame period has elapsed
    end
```

- **Player input.** `PlayerMouseKeyboardHandler` and `PlayerGamepadHandler` are the
  `EventHandler`s of the game: they turn device events into `user_input` according to the saved
  bindings and apply it to the player tank's controllers. `GameInputRouter` sits between the
  window and them, and redirects the events to the popup while the game is paused.
- **Enemies.** `load_agent` builds an `agent::AbstractAgent` from the selected checkpoint folder
  through `agent::AgentFactory`. In the game an agent is deterministic: it plays the mode of its
  action distribution instead of sampling it.
- **Two GPUs.** The window and the agents' visions use two distinct backends (the windowed one
  and a headless one), which can be assigned to different GPUs in the graphics settings.
- **HUD.** `GameSession` asks the environment for display-ready facts (score, health ratio, aim
  point on screen, tank poses) and pushes them to the `AbstractHudOverlay`.

## Training — `arenai_agent`

`arenai_agent_train` runs the same environment without a window and learns from it.

| folder | content |
|---|---|
| `include/arenai_agent/` | what the game needs: `AbstractAgent`, `AgentFactory`, `DesktopAssetFileReader` |
| `src/main.cpp`, `src/train.cpp` | command line and training loop (`train_main`) |
| `src/core/` | `TrainTankEnvironment`, its aim error and low-arc launch direction (`aim_error`), the yaw offsets of its born-laid spawn (`lay_offset`), the drawn starting reserves (`drawn_shell_economy`) |
| `src/agents/` | one folder per agent (`ppo`, `ppo_liquid`, `ppg`, `sac`) and what they share (PPO objective, entropy temperatures, return scaling) |
| `src/networks/`, `src/distributions/` | actor, critics, encoders; action distributions |
| `src/metrics/`, `src/networks_utils/` | metrics and their CSV writer; initialisation, checkpoint save and load |
| `probe/` | the evaluation executables |

Every agent is delivered by an `AbstractTorchAgentFactory` as three collaborators that share the
same networks and the same buffer, and the training loop only knows these three interfaces:

```mermaid
classDiagram
    direction LR

    class AbstractTorchAgentFactory {
        <<interface>>
        +get_agent() AbstractTorchAgent
        +get_collector() AbstractStepCollector
        +get_trainer() AbstractTrainer
        +get_config() json
        +discount_factor() float
    }
    class AbstractTorchAgent {
        <<interface>>
        +act(state, sample) TorchAction
    }
    class AbstractStepCollector {
        <<interface>>
        +on_transition(rewards, done, truncated)
        +on_episode_end(final_state)
    }
    class AbstractTrainer {
        <<interface>>
        +step()
        +get_metrics()
        +get_csv_only_metrics()
        +save(output_folder)
        +count_parameters() int
    }
    class AbstractAgent {
        <<interface>>
        +act(states) Action[]
        +load(agent_folder)
    }

    AbstractTorchAgentFactory ..> AbstractTorchAgent : acts
    AbstractTorchAgentFactory ..> AbstractStepCollector : stores
    AbstractTorchAgentFactory ..> AbstractTrainer : learns
    AbstractAgent <.. AbstractTorchAgent : same class implements both
```

- the **agent** chooses actions (and, while training, records what it did);
- the **collector** completes each transition with its reward and termination flags;
- the **trainer** decides by itself when enough data is stored, then updates the networks:
  `ppo`, `ppo_liquid`, `ppg` take $\hat A_t = \mathrm{norm}(\mathrm{GAE}_\lambda(r/\sigma_R)_t)$
  ($\sigma_R$ the return scaler's sd, `value_targets`) and the critic learns the full return.

In training (`TrainTankEnvironment::step`), the reward of a decision for a tank is
$r_t = 3\,H_t + K_t - E_t - M_t + (\gamma\Phi_{t+1}(1 - \text{end}_t) - \Phi_t)$: $H_t$ the
damage pay of its hits (the health fraction removed from the part touched), $K_t$ kill, $E_t$
damage received, $M_t$ death, all four the model's; $\gamma$ the agent's discount
(`discount_factor()`), $\text{end}_t$ death or truncation. The aim potential
$\Phi_t = -\varepsilon_t / \pi$, $\varepsilon_t$ the angle between the gun axis and the launch
direction from the canon pivot to the nearest living enemy's chassis continued at its velocity
over the flight: low arc if it clears the relief, the decor shapes and the wrecks
(`BaseTanksEnvironment::clears_scenery`), else high arc, else $\pi$; $\Phi = 0$ with no living
enemy. CSV-only: `phi` (mean $\Phi_t$), `phi_share` (variance of the potential term over the
variance of the reward).

Each concrete agent class (for example `TorchPpoAgent`) implements both `AbstractTorchAgent`
(tensors, used by training) and the public `AbstractAgent` (plain `State`s and `Action`s, used
by the game and the probes): the game runs exactly the code that was trained.

### Training loop

```mermaid
sequenceDiagram
    autonumber
    participant Main as train_main
    participant Env as TrainTankEnvironment
    participant Agent as AbstractTorchAgent
    participant Collector as AbstractStepCollector
    participant Trainer as AbstractTrainer
    participant Out as Output folder

    Main->>Out: config.json (options and hyper-parameters)

    loop every episode
        Note over Main: spawn side ~ U[min_spawn_side, max_spawn_side],<br/>one yaw offset per tank (sample_lay_offset),<br/>one economy per tank (sample_shell_economies)
        Main->>Env: reset_laid(spawn_area, shell_economies, yaw_offsets)
        Note over Env: reset, then 3 s of aim commands<br/>(advance_frame) turning each gun
        Env-->>Main: first states

        loop every decision, until the episode ends
            Main->>Agent: act(state, sample = true)
            Agent-->>Main: one action per tank
            Main->>Env: step(dt, actions)
            Note over Env: action_repeat physics frames<br/>(advance_frame + tick_frame, rewards summed),<br/>then one render_frame and read_states
            Env-->>Main: states, rewards, done, truncated
            Main->>Collector: on_transition(rewards, done, truncated)
            Main->>Trainer: step()
            Note over Trainer: updates the networks<br/>when its buffer is ready
            Main->>Out: save_K/ every save_every steps, metrics.csv rows
        end

        Main->>Collector: on_episode_end(final state)
        Main->>Env: stop_drawing()
    end
```

- **One network, N tanks.** All the tanks of the arena are driven by the same agent and fight
  each other (self-play); a step is a batch of N observations.
- **Episode.** The game's shell rule: a tank that has emptied its reserve stays alive and
  targetable, unable to fire. An episode ends when every tank is dead, when no living tank is
  armed and no shell in flight can still reach a living tank (the living tanks are returned
  truncated), or after `max_episode_steps` frames. A shell can still reach a tank when its
  drag-free ballistic path, until its life ends or it falls below the terrain floor, enters the
  disc the tank covers driving at top speed: radius of its farthest part plus top speed × time,
  top speed = wheel motor target × wheel radius (`EnemyTank::can_still_hit`, `may_be_hit_by`).
- **Spawn.** Each episode draws the spawn square side uniformly in [`min_spawn_side`,
  `max_spawn_side`]; the side sets the minimal distance between tanks, $0.6\sqrt{wh/N}$.
- **Starting reserves.** Each episode draws every tank's starting reserve uniformly on the
  integers of [`min_initial_shells`, `max_initial_shells`] (`DrawnShellEconomy`,
  `sample_shell_economies`); the gain per hit and the cap are the same for all. The game and the
  match give every tank `GAME_SHELL_ECONOMY`.
- **Born-laid guns.** `reset_laid` resets, then feeds every tank 3 s of the policy's own aim
  commands, wheels idle, before the first observation: each gun turns to its yaw offset from the
  low-arc launch direction (`low_arc_direction`) on the nearest living enemy whose low arc clears
  the scenery, read again every frame as the canon pivot moves with the turret. The offset is
  $\pm\,0.1° \cdot 1800^{u}$, $u \sim U[0, 1]$, side drawn (`sample_lay_offset`). A tank with no
  such enemy keeps the gun as built, north. Tanks still rolling after the drop keep a residual:
  at 32 tanks, 0.86 to 0.88 of the guns end within 0.05° and 0.97 within 0.5°. `reset` leaves
  every gun as built: the game, the match and the probes use it.
- **Outputs.** A run folder contains `config.json`, `metrics.csv` and the checkpoints `save_K/`.
  A checkpoint folder is what the game loads.

## Where to change what

| to change… | look at |
|---|---|
| how a tank moves, aims, fires, takes damage | `arenai_model/src/tank/` |
| the reward | `arenai_model/src/tank/jolt_enemy_tank.cpp`, `arenai_agent/src/core/train_environment.cpp` |
| what an agent observes | `arenai_core/include/arenai_core/types.h` (`State`), `EnemyTank::get_proprioception` |
| how the scene is drawn | `arenai_view/src/vulkan/` and `arenai_view/shaders/` (GLSL, compiled at build time) |
| the network of an agent | `arenai_agent/src/networks/`, [neural_architecture.md](neural_architecture.md) |
| the learning rule of an agent | `arenai_agent/src/agents/<agent>/<agent>_trainer.cpp` |
| a new agent | a folder in `arenai_agent/src/agents/` with its factory, registered in `agents/agent_cli.cpp` (training) and `agents/factory.cpp` (game) |
| the menu or the HUD | `arenai_desktop/src/gui/rml/`, `resources/menu/` |
| key and gamepad bindings | `arenai_desktop/src/controller/` |
