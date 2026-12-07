# Agent guidelines

How to work in this repository, for coding agents and AI reviewers (Claude Code, CodeRabbit,
Copilot) as much as for people. CI enforces most of it.

## Setup and checks

- `uv sync --extra cpu` installs the locked dependencies (`--extra gpu` on a CUDA server, never
  both).
- `sh scripts/install-hooks.sh`, once per clone, points git at `.githooks/`.
- `sh scripts/check.sh` runs every gate CI runs, in the same order: `ruff check`,
  `ruff format --check`, `mypy` (strict) and `pytest --cov`, which fails under 100% line and
  branch coverage. A green run here means a green CI.

## Layout

- `trustmodel/` is the package, at the root of the repository; `uv run trustmodel --help` lists
  the commands.
- [scalable-trust-pipeline](https://github.com/dango0812/scalable-trust-pipeline) owns the lake
  formats (gold snapshots, token files, retrieval indexes). Read them with its own readers,
  never a copy. It is pinned to a commit in `pyproject.toml` (`[tool.uv.sources]`); move the pin
  to pick up a format change.
- A run is reproducible: `run.json` holds every setting, the base model's revision and the data
  the weights depend on, and resuming, evaluating and serving load that same revision.
- `samples/` holds worked examples; `tests/` holds the tests, with shared fixtures in
  `tests/conftest.py`.

## Code

- Python 3.12+, line length 100. mypy requires an error code on every `type: ignore`.
- Every change keeps line and branch coverage at 100%.
- The same input gives the same bytes on Linux and Windows and in every run: write text as
  UTF-8 with `newline="\n"`, use `pathlib`, use time-zone-aware datetimes, and never depend
  on iteration order, the clock or the machine. CI tests on both systems.

## Git and pull requests

- Never commit or push to `main`; it changes only through pull requests, which are
  squash-merged, so the pull request title becomes the commit on `main`.
- Branch names: `<type>/<kebab-case-description>`, e.g. `feat/core-schema`, `ci/github-actions`.
- Commit messages and pull request titles follow Conventional Commits: `type(scope): subject`,
  a lower-case subject without a final period, and lines of at most 100 characters. Types:
  build, chore, ci, docs, feat, fix, perf, refactor, revert, style, test.
  `scripts/commit_lint.py` checks them in the commit-msg hook and in CI.
- Pull request descriptions follow `.github/pull_request_template.md`: an Overview of what was
  wrong or missing and why it matters, then one concrete change per bullet, starting with a
  verb.
- Third-party GitHub Actions are pinned to a full commit SHA with the tag in a trailing
  comment, and event fields reach shell steps through `env`. Dependabot updates the pins.
