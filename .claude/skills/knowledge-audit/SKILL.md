---
name: knowledge-audit
description: Navigate the knowledge base (`.claude/knowledge/`, `docs/decisions.md`) and detect stale evidence — decisions, refuted or established facts and ruled-out causes whose premises (reward, episode rule, observation, network, loss, instrument…) changed in the code since the evidence was produced. Use at `rl-hypothesis` step 2 (prior knowledge), to find what is known about a run, lever, cause or topic (« qu'est-ce qu'on sait sur X », « a-t-on déjà essayé », « cherche dans la base », « où a-t-on mesuré ça »), whenever a decision or fact may need re-questioning after code changes (« est-ce encore vrai », « à remettre en question », « la preuve tient-elle encore », « vérifie les preuves »), and when writing a `decisions.md` row or a `run.md` fact that refutes, establishes or rules out something (evidence tag).
---

# Knowledge audit — navigate, and catch evidence the code has since changed

**Premise** = a code part a piece of evidence was produced under (`premises.md`: name → git
pathspecs). **Stale** = a substantive commit (comments and whitespace ignored) touched a premise
of an entry after its check point. Stale is a reason to triage, never a verdict.

## Evidence tag

`` `ev=<commit|YYYY-MM-DD|YYYY-MM> on=<premise>[,<premise>…] chk=<commit>` ``

- `ev` — the code state the evidence was measured under: the run's commit at launch (`run.md`),
  the probe / match / bench binary's commit; several runs ⟹ the oldest; no commit known ⟹ the
  date (resolved to the last commit of that day or month).
- `on` — every premise whose change could change the measurement, the instrument included
  (`probe`, `match`) when the evidence is its reading. `ev=none on=owner` = the developer's
  preference or principle: never stale.
- `chk` — the last commit the entry was triaged against; absent = `ev`. Set by `--mark` only.
- Place: `docs/decisions.md` last column `evidence`; `run.md` at the end of the fact's bullet.
- Required on every new `decisions.md` row and on every `run.md` fact that refutes, establishes
  or rules out a cause, hypothesis or lever. A premise missing from `premises.md` ⟹ add its row.

## Navigate

`S=.claude/skills/knowledge-audit/scripts` — all under 2 s, free.

| need | command |
|---|---|
| lines with all terms (case-insensitive) | `.venv/bin/python $S/kb_query.py aim potential` |
| one run: its folder + lines naming it elsewhere | `… kb_query.py --run 571 [terms]` |
| which files talk about it | `… kb_query.py presence head --files` |
| tagged entries on a premise | `… kb_query.py --on reward` |
| decisions by status | `… kb_query.py --status refused [terms]` |

## Stale check

1. `.venv/bin/python $S/stale_evidence.py [--entry TEXT] [--all]` (< 15 s, free: reads git).
   Per stale entry: id (`path:line`), premises, commits with files and the premise each hits.
   `!` lines: unknown premise (fix the tag or `premises.md`), path absent at the check point
   (renamed: check the old name by hand).
2. **Triage** every stale entry against its evidence's mechanism: read the entry, its source
   (run note, probe or match report) and `git show <commit> -- <file>` of the listed commits.
   - **intact** — the change does not reach what was measured (other agent, other term,
     refactor, instrument output added) ⟹ `$S/stale_evidence.py --mark <path:line>`.
   - **weakened** — a premise the evidence relies on changed; the conclusion may survive.
   - **void** — the measured mechanism no longer exists or changed where the conclusion rests
     (encoder replaced, reward term redefined, rule removed).
3. **Report** weakened / void to the developer: one diagram (entries → the commit that moved
   the premise → verdict), then per entry one line: what changed, which fast evaluator would
   re-measure it (M1) and its cost. Then `AskUserQuestion` multiSelect « marquer vérifiées » over
   them (each option = the entry and what changed). Only the developer re-opens a decision or a
   discarded lever, typed in the chat (CLAUDE.md « Prior knowledge binds », M6): never offer
   « rouvrir » as an option, never mark weakened / void without their answer; unanswered entries
   stay stale and are reported again next time.
4. Ask for the commit of the `chk` updates (CLAUDE.md « Commits »).

## In `rl-hypothesis` step 2

Run step 1 with `--entry` on the lever, cause or design names at hand (or without filter when
the three lists are long). A stale entry among the three lists is triaged (step 2) before it is
used to bind or block a proposal; weakened / void ones are reported (step 3) before any proposal.
