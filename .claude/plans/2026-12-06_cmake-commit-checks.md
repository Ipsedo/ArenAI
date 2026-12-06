# Commit checks through CMake — drop pre-commit and Python

## Status

`validated` — 2026-12-06.

Developer's request (verbatim): « je voudrais ne plus avoir besoin de pre-commit et python pour
commiter, ni que ça soit dépendant de linux/unix. Que me proposes-tu ? On ne peut pas déclarer des
commandes dans CMakeLists.txt ? »

Decided (see **Validated pieces**): system clang-format with a pinned-major check, no git hook,
whitespace fixer as a portable CMake script.
Not decided: see **Open pieces**.

## Why

Facts read in the tree at `07ed1c3a`:

- `.pre-commit-config.yaml` (root), `fail_fast: true`, hooks in order: `end-of-file-fixer`,
  `trailing-whitespace` (pre-commit-hooks v2.3.0, all text files), `clang-format`
  (mirrors-clang-format v16.0.0, `types_or: [c++, c]`), local `build` (`sh ./build_linux.sh`),
  local `tests` (`ctest --build-dir ./build --output-on-failure`).
- Python dependency: pre-commit itself (`.venv`, root `requirements.txt` = one line `pre-commit`),
  and the clang-format 16 binary comes from a pip wheel fetched by pre-commit.
- Unix dependency: `build` hook = `sh ./build_linux.sh` (bash, `nproc`, `make`).
- `.git/hooks/pre-commit` is the pre-commit-generated bash hook (local, untracked).
- System clang-format on the dev machine: 23.1.5 (`/usr/bin/clang-format`); it formats
  differently from 16 with the same `.clang-format`.
- CI (`.github/workflows/*.yml`, `scripts/ci/*`) does not call pre-commit nor clang-format.
- Harness callers of pre-commit: `.claude/scripts/run_format.sh` (PostToolUse hook, three
  formatting hooks `--all-files`, up to 5 passes), skills `final-check`, `setup-venv`, `build`
  (one mention), agent `cleaner-fix`, `CLAUDE.md` (Code rules: clang-format line, `--no-verify`
  line; Build: BUILD.md summary; Skill routing: `setup-venv` row), `.claude/settings.json`
  (`statusMessage`, allow rule `Bash(./.venv/bin/pre-commit run *)`).
- Public docs: `docs/BUILD.md` §« Formatting and pre-commit », `README.md:136`.
- `.venv` stays needed by the harness for Python analysis scripts
  (`.claude/skills/analyze-run/scripts/*.py`, `arenai_agent/python`); it is no longer needed to
  commit.
- No `CMakePresets.json`; root `CMakeLists.txt` has `cmake_minimum_required(VERSION 3.29)` and
  `enable_testing()`.

## Design

```mermaid
flowchart LR
    subgraph scripts["cmake/ — script mode, no build tree needed"]
        WS["ArenaiFixWhitespace.cmake<br/>trailing whitespace + end of file<br/>over tracked text files"]
        CF["ArenaiClangFormat.cmake<br/>find clang-format, check major == pinned,<br/>format tracked *.h *.cpp *.c"]
        FMT["ArenaiFormat.cmake<br/>= whitespace then clang-format"]
    end
    subgraph targets["root CMakeLists.txt — custom targets"]
        TF["target format"]
        TC["target check<br/>format, build all, ctest"]
    end
    HOOK["Claude PostToolUse hook<br/>cmake -P cmake/ArenaiFormat.cmake"]
    DEV["developer / final-check<br/>cmake --build &lt;tree&gt; --target check"]
    FMT --> WS
    FMT --> CF
    TF --> FMT
    TC --> TF
    HOOK --> FMT
    DEV --> TC
```

Legend: boxes in `scripts` = CMake files run with `cmake -P` (portable, no generator, no build
tree); boxes in `targets` = `add_custom_target` entries; arrows = « runs ». `git commit` appears
nowhere: nothing runs at commit.

Mechanics:

- **Text-file population** (whitespace fixer): `git grep -I -l -e ""` from the repo root =
  tracked files git considers text, non-empty. Git-native binary detection replaces
  pre-commit's `identify`.
- **Trailing whitespace**: candidates = `git grep -I -l -E -e "[ \t]+$"`; each candidate is
  rewritten with `[ \t]+` removed before every line end, the line ending itself (`\n` or
  `\r\n`) preserved. Same behaviour as `trailing-whitespace` v2.3.0 default (Markdown hard
  breaks are trimmed too).
- **End of file**: file ends with exactly one newline; missing ⟹ appended, several ⟹ reduced
  to one. Same behaviour as `end-of-file-fixer`.
- **CMake string safety**: file content is handled as one string (`file(READ)`, 
  `string(REGEX REPLACE)`, `file(WRITE)`), never as a list; a file is written only when its
  content changed. `;`, `[`, `]`, `\` in content are the known hazards ⟹ covered by the
  evaluator.
- **clang-format**: `find_program(clang-format)`; parse `--version`; major ≠ pinned ⟹
  `message(FATAL_ERROR)` naming found and required versions. File list = `git ls-files` of
  `*.h *.cpp *.c`, passed through a response file (`--files=<file>`, avoids the Windows
  command-line length limit), `-i`.
- **Pinned major**: one variable in `cmake/ArenaiClangFormat.cmake`.
- **`check` target**: `format`, then `${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}`, then
  `${CMAKE_CTEST_COMMAND} --test-dir ${CMAKE_BINARY_DIR} --output-on-failure`; stops at the
  first failure. Works with any generator (make, ninja, MSBuild), so `build_linux.sh` is no
  longer part of the check.
- Unlike pre-commit, formatters report nothing as « Failed » when they fix: they fix and return
  0. Non-zero only on a real error (no clang-format, wrong major, unreadable file).

No C++ shared surface is touched (no G1).

## Validated pieces

- **clang-format source** — 2026-12-06, answer « Système, version vérifiée »: system binary
  found by `find_program`, refusal when the major is not the pinned one; the pinned version is
  the one installed on the developer's machines; a one-time reformat is accepted if it moves
  from 16.
- **Git hook** — 2026-12-06, answer « Aucun hook »: nothing runs at `git commit`; the check is
  launched by hand through the CMake target; the existing `.git/hooks/pre-commit` is removed.
- **Whitespace / end-of-file outside C++** — 2026-12-06, answer « Script CMake portable »:
  a `cmake -P` script over git-tracked files, same behaviour as today.

- **Pinned clang-format major** — 2026-12-06, answer « 23 »: major 23 (Arch dev machine has
  23.1.5); one reformat commit 16 → 23, separate from everything else; Windows and macOS
  install LLVM 23.
- **Names** — 2026-12-06, answer « format et check »: targets `format` and `check`; the format
  script stays runnable without a build tree as `cmake -P cmake/ArenaiFormat.cmake`.

## Open pieces

None.

## Steps

1. `cmake/ArenaiFixWhitespace.cmake`, `cmake/ArenaiClangFormat.cmake`,
   `cmake/ArenaiFormat.cmake` (script mode). Verify: evaluators E1, E2.
2. Root `CMakeLists.txt`: targets `format`, `check`. Verify: E3.
3. One-time reformat with the pinned clang-format, **commit of its own**
   (`style: reformat with clang-format <major>`), nothing else in it. Verify: build + ctest
   green, diff is formatting only.
4. Remove `.pre-commit-config.yaml`, root `requirements.txt`; delete the local
   `.git/hooks/pre-commit` (untracked — ask before deleting, it is outside the repo content).
5. Public docs: `docs/BUILD.md` §« Formatting and pre-commit » ⟹ « Formatting and checks »
   (clang-format <major> as a dependency per platform, `cmake -P cmake/ArenaiFormat.cmake`,
   `cmake --build <tree> --target check`); `README.md:136`.
6. Harness (skill `harness-improvement` conventions): `.claude/scripts/run_format.sh` ⟹ one
   `cmake -P cmake/ArenaiFormat.cmake` call (drop the retry loop); `.claude/settings.json`
   (`statusMessage`, allow rule); skill `final-check` (run = `check` target, no « Failed then
   re-run » section, no staging requirement — untracked new files are **not** seen by
   `git ls-files`: state that new files must be `git add`ed before formatting); skill
   `setup-venv` (venv for the Python analysis tooling only, no pre-commit); skill `build`
   mention; agent `cleaner-fix` verification line; `CLAUDE.md` (clang-format rule ⟹ pinned
   system major via the CMake script; `--no-verify` sentence deleted — no hook exists; BUILD.md
   summary; `setup-venv` routing row); memory `dev-environment.md` (« git add before
   pre-commit » ⟹ before format).
7. `final-check` (new form), then close.

## Evaluators

- **E1 whitespace fixer, idempotence**: on the clean tree, `cmake -P
  cmake/ArenaiFixWhitespace.cmake` ⟹ `git status --porcelain` empty. Non-empty ⟹ the script
  differs from the pre-commit fixers that kept the tree clean so far: fix the script, not the
  files (except files pre-commit never saw).
- **E2 whitespace fixer, repair**: in a scratch worktree, inject into one `.md`, one `.cpp`,
  one `.glsl`, one `.cmake` and one file containing `;`, `[`, `]`, `\`: trailing spaces/tabs,
  a removed final newline, three extra final newlines, and one CRLF file. Run the script ⟹
  `git diff --quiet` (tree byte-identical to HEAD; CRLF file keeps CRLF). Binary files
  (`.png`, `.pt`, `.ttf`) untouched: `git status` shows none.
- **E3 targets**: `cmake --build cmake-build-release --target format` returns 0 and leaves the
  tree clean after step 3; `--target check` runs format, build, ctest and returns non-zero when
  a test is made to fail (temporary failing assertion in the scratch worktree). With
  `clang-format` masked from `PATH`, `format` fails with the version message.
- Not verifiable locally: Windows and macOS execution (no machine); stated as such at close.

## Out of scope

- A format check in CI (none exists today).
- `CMakePresets.json` / workflow presets.
- `build_linux.sh`, `build_windows.ps1` (kept as they are).
- Formatting of Python, CMake, shell files beyond whitespace/end-of-file.
