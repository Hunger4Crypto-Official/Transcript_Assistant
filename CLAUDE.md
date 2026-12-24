# Plaud Bridge — working notes for a new session

Read this before touching anything. It is the context a fresh chat does not
otherwise have: what this is, what has been settled, and what is actually true
about its state.

## What this is

A local, privacy-critical pipeline that turns recordings into digests, briefs,
and answers. Owner: Sasson (hunger4crypto@gmail.com). **Proprietary — see
LICENSE. All rights reserved, owner-only.** Nothing here is open source and
nothing should be published, hosted, or shared to a third party.

The whole design premise: **audio and transcripts never leave the machine
unless a work profile explicitly allows it.** Family and spousal recordings are
hard-locked to local processing and encrypted at rest, regardless of any
setting a person clicks.

## Non-negotiable invariants

Do not "simplify" any of these. Each is load-bearing, each has tests, and each
was argued for in an ADR or a red-team pass:

- **Strictest profile governs.** When a recording matches several profiles, the
  most restrictive locality and encryption setting wins (ADR-002).
- **A refusal is never released by a click.** If a party objected to being
  recorded, the app has no release button — only a deliberate CLI path.
- **Plaintext never touches disk.** The media player streams originals out of
  the vault decrypted chunk by chunk. No temp files, no decrypt-then-serve
  staging, ever. See `media.py`'s module docstring.
- **Nothing is invented.** Quotes shown anywhere are verified verbatim against
  the source with the shared `quote_is_present` helper. A model's fabrication is
  dropped, counted, and reported — never rendered.
- **A label is attribution, not identity.** Speaker names carry
  `voice_verified`; placeholders are bucketed as "(unidentified speakers)"
  rather than presented as people.
- **A recording is as private as its strictest profile, everywhere.** Not only while
  it is processed: anything that reads stored recordings decides locality and the
  personal filter with `policy.py`, from the whole record (ADR-034).
- **`forget` reaches everything.** Drafts, answers, memory, follow-ups,
  quarantine. A derived cache that survives `forget` is a leak — which is why
  `insights.py` deliberately stores nothing.
- **Honesty over completeness.** A search that could not open three recordings
  says so. Exit 2 means "answered but incomplete" and is not a crash.

## The gates — run all three before claiming anything works

```bash
.venv/bin/python -m pytest tests/ -q        # append: ; echo "EXIT=$?"  (unpiped!)
.venv/bin/python -m ruff check .
.venv/bin/python scripts/smoke.py --quick   # drives the real CLI in subprocesses
make coverage PYTHON=.venv/bin/python       # the CI floor, line+branch (~15 min)
```

`make` targets run bare `python`; without `PYTHON=.venv/bin/python` on a box
where that is the system interpreter, `make coverage` dies on an unknown
`--cov` flag before running a single test. Ruff lints Python only -- passing
it the Makefile or a YAML file produces a wall of "syntax errors" that mean
nothing.

Piping pytest through `tail` reports the pipe's exit code, not pytest's. Always
echo `$?` from the unpiped command.

**Local green is not CI green.** CI runs with no ffmpeg and blank API keys; this
container usually has ffmpeg. A test that reads the real machine passes here and
fails there -- CI sat red for weeks (Sept 7-26) on exactly that while every local
gate passed. Two habits close it:

1. Reproduce CI before trusting a coverage number or a readiness test:
   ```bash
   mv /usr/bin/ffmpeg{,.hidden} && mv /usr/bin/ffprobe{,.hidden}
   GROQ_API_KEY= ANTHROPIC_API_KEY= HUGGINGFACE_TOKEN= make coverage PYTHON=.venv/bin/python
   mv /usr/bin/ffmpeg{.hidden,} && mv /usr/bin/ffprobe{.hidden,}
   ```
2. After every push, read the actual GitHub Actions run for the branch (GitHub
   MCP: `actions_list` → `list_workflow_runs`, then `get_job_logs` on a
   failure). A push is not done until that run is green.

Any test touching preflight/readiness must decide ffmpeg's presence itself
(see `_ffmpeg` in `tests/test_desktop_edges.py`), never inherit it.

The app's page is a string in `desktop/server.py`, and most tests only see what the
server answers. After changing it, run `tests/test_page_in_browser.py` with node and
Playwright on PATH (they are here, at /opt/node22), and look at the page:
`PAGE_SHOTS=<folder>` saves every tab in both themes. It is skipped where Playwright
is missing, CI included, so nothing else will tell you.

Adding a CLI route means updating four places or the parity tests fail, by
design: `cli.py`'s parser + docstring, `run.py`'s docstring, `scripts/smoke.py`
(ROUTES + ROUTE_ORDER), and `tests/test_cli_routes.py` (COVERED + READ_ONLY).

Tests are named as sentences describing the behavior they pin. Fixtures live in
`tests/_fixtures.py` (`build_sandbox`, `drop`, `StubLLM`, `CLIENT_CALL`,
`FAMILY_DINNER`). When fixing a bug, verify the fix by mutation: break the fix
deliberately, confirm the test fails, restore. Restore with a `cp` backup —
`git checkout <file>` has silently destroyed uncommitted work here twice.

## Measured state (not aspirational)

- **Ruff clean. Every smoke route passes.** Test count and coverage move; the
  numbers below are the last measurement, and `make coverage` re-measures.
- **Coverage is 99.26% line+branch under CI's conditions** (no ffmpeg, blank
  keys), measured 2026-12-24: 29 of 11,831 statements and 87 of 3,886 branches
  never run. With ffmpeg present it reads a little higher, because ~16 real-audio
  tests skip without it. The CI floor applies to the lower number. CI enforces a
  floor of 99 (`COVERAGE_FLOOR` in the Makefile) that only moves up. Raise it when
  the measurement rises; never lower it.
  - **`compliance/gate.py` is at 100% line and branch**, mutation-verified
    (`tests/test_compliance_gate_edges.py`).
  - The 11 statements missed even with ffmpeg, so nobody re-derives them: `archive.py`
    360-368 (OSError branches inside `verify` — a file that vanishes or
    becomes unreadable mid-check; root cannot be denied a read, so they need
    a monkeypatched `read_bytes`); `ask.py` 440 (a defensive `continue` no
    public path reaches — the matched segment always has text); `cli.py`
    1420 (`speakers enroll` printing store problems on a failed save), 1783
    (an unfiled record carrying a second, non-fallback analysis);
    `desktop/launch.py`'s `__main__` guard is marked `pragma: no cover`.
  - Nothing that matters is blocked by the sandbox. `http_util`, the ASR/LLM
    providers, and the diarization engine are driven by loopback stub
    servers and injected fake modules; the suite never touches a real
    network. Only real model weights through Whisper and the Windows
    updater's apply step are unreachable here.
  - **Charts live in `viz.py`**, shared by the digest, brief, people, follow-
    ups, and insights. Every chart must redraw numbers its page prints, stay
    inert SVG (no script, nothing fetched, a `<title>`), label every value
    with `viz.fmt_minutes`/`fmt_share` (a visible mark is never labelled
    "0"), and keep one color per role or profile across a page. Pinned in
    `tests/test_visuals.py`. When changing a chart, render the page and look
    at it (Playwright is at /opt/node22/lib/node_modules/playwright) —
    two real bugs were found that way that every test had passed.
  - Writing the tests found three real bugs (see CHANGELOG): `review`
    misreporting encrypted unfiled recordings, a mid-reply connection drop
    escaping retry and failover, and a bare speaker label becoming speech.
- Coverage measures code executed, not behavior asserted. A test that touches
  a line without asserting its effect does not count here — pin the behavior.

## Settled decisions — do not relitigate

- **No internet hosting.** Not Vercel, not anything. The architecture is
  local-first and the data is the reason.
- **Rejected by design, with reasons on record:** plaintext follow-up state
  (M3), imported-VTT consent spoofability (inherent to accepting exports),
  ReDoS via self-authored config (M9, input now bounded).
- The `MembersOnlyOfficial` / `$MemO` repository is a **different project** and
  is off-limits unless explicitly asked for.
- Type checking as a CI gate was deferred — owner's call, not yet made.

## Environment

- Remote container, recycled without warning. Rebuild: `python3 -m venv .venv &&
  .venv/bin/pip install --require-hashes -r requirements/dev.txt &&
  .venv/bin/pip install --no-deps --no-build-isolation -e .`
- Changing a dependency: edit `pyproject.toml` and `requirements.txt` (or the `.in`
  file), then `make lock`. `tests/test_packaging.py` fails when they disagree.
- Network policy blocks huggingface.co, groq, azure. pypi and github work.
- ffmpeg installs via apt. faster-whisper installs via pip.
- Branch: `claude/build-out-feature-udg7jl`. Push with
  `git push -u origin claude/build-out-feature-udg7jl`, retrying 2/4/8/16s on
  network failure. Never push elsewhere.

## Known open items that need the owner, not code

1. **First real Windows build.** Trigger *Build Windows app* in the repo's
   Actions tab, then debug the log. Never been run.
2. **First real audio run.** Nothing has ever been processed from actual mp3 —
   only text fixtures. Needs either a local machine or this environment's
   network policy opened to `huggingface.co` + `cdn-lfs.huggingface.co` for the
   Whisper weights.
3. Optional: a Tailscale/VPN guide for using Phone mode away from home.

## Tone for reports

Say what is measured, not what is hoped. "All tests pass" and "everything is
tested" are different claims. If something is blocked, say which part and why,
finish everything else, and name what was left out.
