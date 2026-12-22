# Commits

One change, one commit, asked first.

- After a verified modification of tracked files, ask through `AskUserQuestion` whether to commit
  it: one question per coherent change, showing the subject line. A turn ends with every change
  either committed or asked.
- Conventional Commits: `type(scope): subject`, English, imperative. The message carries the
  reason of the change and what it replaced. No signature line of any kind: this overrides the
  default attribution.
- Trunk: `master` is the only long-lived branch. Commit on it, or on a short-lived branch rebased
  onto it and fast-forwarded. `git pull --rebase`. Push on request.
- A release is a pushed `v*` tag. `CHANGELOG.md` holds released versions only: at a tag, its
  section from the commits since the previous one, notable changes, with the compare link.
- The commit that completes a work file deletes it.

Rationale: φsession-state
