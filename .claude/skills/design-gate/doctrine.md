# Design doctrine

Reference of skill `design-gate` and of the `cleaner` agents. Normative. The developer judges code
on its beauty: object design, functional purity, modular architecture. A change that works but
degrades the design is a rejected change.

## Vocabulary

- **Shared surface**: every non-private element of a type or free function referenced by two or
  more other classes or files, wherever it lives (`*/include/` or `src/`). Elements: public and
  protected members, constructors, free functions, struct fields, type aliases, template
  parameters, virtual interface, default arguments.
- **Owner**: the class that holds a piece of state. Behaviour over that state belongs to it.
- **Collaborator**: an object a class needs for its whole life. **Operand**: a value a single call
  works on.
- **Usage leak**: anything in a class that exists only because one particular caller needs it
  (probe, test, training loop, GUI, one agent).
- **Patch**: an ad hoc element (flag, default, special case, extra accessor) whose only
  justification is avoiding a redesign.

## Invariants

Non-negotiable. A design that violates one is not an option to present: redesign until none is
violated, or state that no compliant design was found and ask.

### Tell, don't ask

The computation lives in the owner, which exposes the *result* or the *behaviour*. Violation:
the **accessor exporting state** for a caller to compute on.

- Smell: `get_x()` followed, at the call site, by arithmetic or branching on `x`.
- Smell: two callers repeating the same derivation from the same getter.
- Legitimate: returning a value that *is* the class's product (a network's output, a metric's
  value, an immutable value object handed over whole).
- Test: "would the caller break if the owner changed its internal representation?" Yes ⟹
  violation.

### Constructor injection

A collaborator, or a configuration value stable for the object's life, enters through the
constructor and is stored as a member. Method parameters are operands only. Violations: the
**setter called after construction**, the **threaded parameter**, the global.

- Smell: a method parameter that every call site passes with the same value.
- Smell: a parameter threaded through N intermediate signatures to reach its real consumer.
- A constructor grown unreadable calls for a cohesive value type grouping what belongs together.

### No usage leak

A class carries nothing that exists for one particular caller. A probe-only, test-only,
training-only or GUI-only need is solved outside the class: a dedicated collaborator, an
abstraction both sides depend on, a decorator, a subclass in the caller's module, or a free
function over the existing surface.

- In this codebase: no training-only signal inside `arenai_model`; RmlUi types never leave
  `arenai_desktop/src/gui/`.
- Test: "delete that caller — is this member dead?" Yes ⟹ violation.

### Minimal signatures

A new need is a new type or a new responsibility. Violations: the **mode flag** (boolean or enum
parameter selecting a behaviour), the optional parameter, the default argument added to spare the
existing call sites.

- Smell: `f(..., bool with_x = false)`; `if (mode)` at the top of a method.
- Smell: a default argument whose value is the "old behaviour".
- Two behaviours ⟹ two named functions, or polymorphism, or a strategy injected by the
  constructor.

## Frozen contracts, no backward compatibility

- `TorchAction`, `TorchState`, `TorchStep` (`arenai_agent/src/agents/torch_types.h`) are shared
  with code outside this repo (the developer's SAC on another machine): never add a field; only
  the developer re-opens them. Agent-specific data (pre-tanh sample, log-probs, hidden states)
  goes in the buffers' `*InputStep` / `*Rollout` and the collector's `on_act`.
- A validated feature is permanent: no disable option, no « 0 = off » value, no fallback for old
  `config.json` or checkpoints. New logic gets its own class instead of being duplicated across
  the trainers. Old runs are probed with a binary built in a worktree at their commit.

## Judgement criteria

Weigh them; justify in one line each when relevant.

- **Single responsibility**: one reason to change per class. A stateful thing named "And",
  "Manager", "Helper", "Utils" is a warning.
- **Cohesion**: every member is used by most methods. A member used by one method is an operand
  or belongs to another class.
- **Dependency direction**: `utils, controller → view → model → core → agent → desktop`, never
  upward. Inside a module, depend on abstractions at boundaries.
- **Composition over inheritance**: inherit only for a genuine substitutable interface
  (`Abstract*` bases), never to share code.
- **Immutability**: `const` by default; value types over mutable shared state; a value or a
  struct returned, never an output parameter.
- **Functional core**: computations (losses, geometry, returns, statistics) are pure functions of
  their arguments; side effects (I/O, optimizer steps, metrics recording) sit at the edge.
- **Explicit ownership**: `unique_ptr` for the sole owner, `shared_ptr` only for real sharing,
  reference or pointer for non-owning use. Ownership is never widened to make something compile.
- **Semantic naming**: a name states what the thing *is* in the domain, not how it is used here.
  "agent", never "algorithm".
- **Leanest variant**: every abstraction is justified by a present need. No speculative
  generality, no layer that only forwards.
- **Symmetry**: sibling classes (the agents, the distributions, the metrics) keep parallel
  shapes. A change to one sibling's surface is a question about all of them.

## Decision procedure

1. **Locate the need's owner**: the class that holds the state or the knowledge; the change goes
   there. No class owns it ⟹ the missing thing is a type, not a method on a neighbour.
2. **Classify what crosses**: collaborator (constructor) or operand (parameter).
3. **Enumerate designs**, at least two real ones for a shared surface: behaviour moved into the
   owner, new value type, new injected collaborator, new abstraction, free pure function. A
   getter or one more parameter is a candidate only if it passes the four invariants.
4. **Check the four invariants** on each; discard violators.
5. **Rank the survivors** on the judgement criteria. State the cost: files touched, call sites
   rewritten, siblings to realign. The cheapest diff is never an argument by itself.
6. **Gate**: `SKILL.md` § Gate.

Rationale: φsystems-of-compensations, φattractors
