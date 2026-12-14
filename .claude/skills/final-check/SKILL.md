---
name: final-check
description: Final verification of code modifications via the CMake `check` target — formats (whitespace, clang-format), builds the project and runs every module's tests. ALWAYS the last step after modifying C++ code, before declaring the work done or committing (« vérifie », « final check », « lance le check », « assure-toi que tout passe »).
---

# Final check

Target `check` (root `CMakeLists.txt`), in order, stops at the first failure:
`cmake -P cmake/ArenaiFormat.cmake` (whitespace + end of file of every text file, then
clang-format 23 on C/C++ sources), build of the tree, `ctest --output-on-failure`.

## 0. Self-review first

The pipeline checks that the code compiles and passes; it does not check that it is right.
Before running it, re-read the diff against `CLAUDE.md` and `.claude/rules/cpp.md`:

- no shared surface changed without a validated question (`design-gate` § Self-review: getters,
  threaded parameters, usage leaks, flags/defaults);
- no comment longer than one line, none that paraphrases or justifies;
- nothing unrequested: no extra option, default, feature, refactor.

## 1. Run

From the repo root, on the `build/` tree (absent or never configured ⟹ skill `build` first):

```shell
cmake --build build --target check
```

Untracked files are formatted too (ignored ones are not): no staging needed. Bash timeout
≥ 10 min (cold build) or `run_in_background`; announce the duration first (`.claude/rules/answers.md`).

## 2. Read failures

- **Format step**: fixes files in place and returns 0; its fixes are part of the change. It
  fails only on a real error — `clang-format 23 is required` ⟹ the machine lacks the pinned
  major: report it, never format with another version.
- **Build / tests**: a real failure. Read the error, fix the cause, re-run from step 1.
  Configure failure after a system update: see skill `build`, do not repair.
- **Golden-image tests** (`arenai_view`, `arenai_core`) compare against lavapipe/Ubuntu
  references and may fail on the local GPU for that reason alone. Distinguish: a failure that
  exists without your change is environmental — say so; a render change you made requires
  `./scripts/goldens_docker.sh` (and `--regenerate` only if the change is intended, which is
  the developer's call). Never use `-DARENAI_REGENERATE_GOLDEN_IMAGES=ON` to get green.

## 3. Done criterion

The target ends with exit code 0 in one full run: `100% tests passed`. Otherwise the work is
not done: quote the failing step's output and say what remains.
