---
paths:
  - "arenai_*/**"
  - "cmake/**"
  - "CMakeLists.txt"
  - "scripts/**"
  - "*.sh"
  - "*.ps1"
  - ".github/**"
  - "resources/**"
---

# Product code

Find the best design, not the smallest diff. The four invariants of skill `design-gate` hold in
every line: tell, don't ask; constructor injection; no usage leak; minimal signatures.

- A getter, a setter, a flag or one more parameter coming to mind is the moment for skill
  `design-gate`.
- Module boundaries: `arenai_model` carries no training-only signal; RmlUi stays private to
  `arenai_view` and `arenai_desktop/src/gui` (others include only `gui/gui.h`). Read
  `docs/ARCHITECTURE.md` before a cross-module change.
- A change to a module, a public header, an executable, a flow, a build script, a dependency, a
  CMake option, a CLI option or one of its defaults updates `docs/ARCHITECTURE.md`, `BUILD.md` or
  `USAGE.md` in the same commit, diagrams included.
- A visible menu or HUD styling change starts as an HTML mockup with the exact tokens, shown to
  the developer before the RCSS; the charter is the header of `resources/menu/menu.rcss`.
- Comments: one line, for what the code cannot say (tensor shape, unit, index) or to title a
  step. A comment a change makes false is deleted.
- C++20. Classes `PascalCase`, functions and variables `snake_case`, constants `SCREAMING_CASE`,
  namespaces `arenai::<module>`, header guards `ARENAI_<NAME>_H`. The word is "agent".
- Formatting goes through `cmake -P cmake/ArenaiFormat.cmake` (a hook runs it after each edit).
- A training metric is added through the behaviour gate, and is CSV-only
  (`get_csv_only_metrics`) unless the developer asks for it in the progress bar.
- Golden images are rendered by lavapipe in the CI container: `./scripts/goldens_docker.sh`
  compares as CI does, `--regenerate` rewrites after an intended render change.
- C++ edits end with skill `final-check`; compiling is skill `build`.

Rationale: φtransmission-belt, φsystems-of-compensations
