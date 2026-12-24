"""
What GitHub runs, and what it is allowed to do.

A workflow is only ever executed on GitHub, so a mistake in one shows after it has
been pushed, or for the release after a tag that cannot be taken back quietly. What
can be checked here is: the permissions, where every outside program comes from,
and the two pieces of shell that decide whether a merge may happen.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib

import pytest
import yaml

from _fixtures import ROOT

FOLDER = ROOT / ".github" / "workflows"
TEXT = {path.name: path.read_text(encoding="utf-8") for path in FOLDER.glob("*.yml")}
WORKFLOWS = {name: yaml.safe_load(text) for name, text in TEXT.items()}
CI, WINDOWS = WORKFLOWS["ci.yml"], WORKFLOWS["build-windows.yml"]
JOBS = [(name, key, job) for name, flow in WORKFLOWS.items() for key, job in flow["jobs"].items()]


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


# =========================================================================
# What a job may do, and what it runs on
# =========================================================================
def test_only_the_job_that_publishes_a_release_may_write():
    for name, flow in WORKFLOWS.items():
        assert flow["permissions"] == {"contents": "read"}, name
    writing = {(name, key): job["permissions"] for name, key, job in JOBS if "permissions" in job}
    assert writing == {("build-windows.yml", "release"): {"contents": "write"}}


def test_the_job_that_may_write_only_publishes_what_the_build_made():
    job = WINDOWS["jobs"]["release"]
    assert job["needs"] == "build" and job["if"] == "startsWith(github.ref, 'refs/tags/')"
    assert [step.get("uses", step.get("run", "")).split("@")[0] for step in job["steps"]] == [
        "actions/download-artifact",
        "sha256sum --check PlaudBridge-windows.zip.sha256",
        "softprops/action-gh-release",
    ]
    made = _step(WINDOWS["jobs"]["build"], "Upload the download")["with"]
    assert job["steps"][0]["with"]["name"] == made["name"]
    published = job["steps"][-1]["with"]
    assert published["files"] == made["path"] and published["fail_on_unmatched_files"] is True


def test_every_action_is_pinned_to_a_commit_and_says_which_version_that_is():
    used = [(name, line.strip()) for name, text in TEXT.items()
            for line in text.splitlines() if re.search(r"\buses:", line)]
    assert used
    for name, line in used:
        assert re.search(r"uses: [\w./-]+@[0-9a-f]{40}  # v\d+\.\d+\.\d+$", line), f"{name}: {line}"


def test_one_action_is_pinned_to_one_commit_everywhere():
    pins: dict[str, set[str]] = {}
    for text in TEXT.values():
        for action, commit in re.findall(r"uses: ([\w./-]+)@(.+)", text):
            pins.setdefault(action, set()).add(commit)
    assert {action for action, commits in pins.items() if len(commits) > 1} == set()


@pytest.mark.parametrize("name, key, job", JOBS, ids=[f"{n}:{k}" for n, k, _ in JOBS])
def test_a_job_names_the_system_it_runs_on(name, key, job):
    assert re.fullmatch(r"(ubuntu|windows)-\d[\d.]*", job["runs-on"]), job["runs-on"]


def test_ffmpeg_is_checked_before_it_goes_into_the_app():
    run = _step(WINDOWS["jobs"]["build"], "Fetch ffmpeg and ffprobe")["run"]
    assert re.search(r'\$expected = "[0-9a-f]{64}"', run)
    order = [run.index(part) for part in (
        "Invoke-WebRequest", "Get-FileHash -Algorithm SHA256 ffmpeg.zip",
        "if ($actual -ne $expected) { throw", "Expand-Archive")]
    assert order == sorted(order)


def test_nothing_else_is_downloaded_into_the_build():
    runs = [step["run"] for step in WINDOWS["jobs"]["build"]["steps"] if "run" in step]
    fetched = [run for run in runs
               if re.search(r"Invoke-WebRequest|Invoke-RestMethod|\bcurl\b|\bchoco\b|\bwinget\b", run)]
    assert len(fetched) == 1


# =========================================================================
# When CI runs, and what it may leave out
# =========================================================================
def _triggers(flow: dict) -> dict:
    return flow[True]  # YAML reads the bare word `on` as true


def test_a_commit_is_tested_once():
    assert _triggers(CI) == {"push": {"branches": ["**"]}, "workflow_dispatch": None}
    suites = [key for key, job in CI["jobs"].items() for step in job["steps"]
              if step.get("run", "").strip() in ("python -m pytest tests/ -q", "make coverage")]
    assert suites == ["test", "real-audio", "coverage"]


def test_no_trigger_has_a_path_filter():
    """A run that a filter stops leaves a required check waiting for ever."""
    for flow in WORKFLOWS.values():
        for trigger in _triggers(flow).values():
            assert not {"paths", "paths-ignore"} & set(trigger or {})


def test_no_job_is_given_a_key():
    assert set(CI["env"]) == {"GROQ_API_KEY", "ANTHROPIC_API_KEY", "HUGGINGFACE_TOKEN",
                              "PLAUD_BRIDGE_PASSPHRASE"}
    assert set(CI["env"].values()) == {""}
    assert "secrets." not in TEXT["ci.yml"]


def test_one_job_runs_the_suite_with_ffmpeg():
    steps = CI["jobs"]["real-audio"]["steps"]
    install = _step(CI["jobs"]["real-audio"], "Install ffmpeg")
    assert "ffmpeg -version" in install["run"] and "ffprobe -version" in install["run"]
    assert steps.index(install) < steps.index(_step(CI["jobs"]["real-audio"], "Test"))


def test_a_run_says_how_many_tests_there_were(tmp_path):
    """Two `-q` together hide the count, and one used to be in pyproject.toml."""
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text())
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_two.py").write_text(
        "import pytest\n\ndef test_runs(): pass\n\ndef test_does_not(): pytest.skip('no ffmpeg')\n")
    out = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"],
                         cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert "1 passed, 1 skipped" in out and "no ffmpeg" in out


def test_the_coverage_floor_is_compared_as_written_and_never_lowered():
    """Compared without decimals, 98.5 counts as 99."""
    floor = re.search(r"^COVERAGE_FLOOR \?= ([\d.]+)$", (ROOT / "Makefile").read_text(), re.M)
    assert float(floor.group(1)) >= 99.3
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["tool"]["coverage"]["report"]["precision"] == 2


# =========================================================================
# Documents only
# =========================================================================
def _git(folder, *args) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   cwd=folder, check=True, capture_output=True)


def _commit(folder, *files) -> None:
    for name in files:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        with (folder / name).open("a") as handle:
            handle.write("more\n")
    _git(folder, "add", "-A")
    _git(folder, "commit", "-m", "x")


@pytest.fixture
def branch(tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    _git(folder, "init", "-b", "main")
    _commit(folder, "README.md", "src/app.py")
    _git(folder, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(folder, "checkout", "-b", "work")
    return folder


def _code(folder, event="push", ref="refs/heads/work") -> str:
    output = folder.parent / "output"
    output.write_text("")
    env = {**os.environ, "GITHUB_OUTPUT": str(output), "GITHUB_EVENT_NAME": event,
           "GITHUB_REF": ref}
    run = _step(CI["jobs"]["changes"], "Compare the branch with main")["run"]
    subprocess.run(["bash", "-e", "-c", run], cwd=folder, env=env, check=True, capture_output=True)
    return output.read_text().strip()


def test_a_branch_of_documents_leaves_the_long_jobs_out(branch):
    _commit(branch, "README.md", "packaging/README.md")
    assert _code(branch) == "code=false"
    assert _code(branch, event="workflow_dispatch") == "code=true"
    assert _code(branch, ref="refs/heads/main") == "code=true"


def test_a_document_pushed_on_top_of_code_does_not_hide_it(branch):
    _commit(branch, "src/app.py")
    _commit(branch, "README.md")
    assert _code(branch) == "code=true"


def test_code_renamed_to_a_document_is_code(branch):
    _git(branch, "mv", "src/app.py", "app.md")
    _git(branch, "commit", "-m", "x")
    assert _code(branch) == "code=true"


def test_a_branch_that_cannot_be_compared_is_code(branch):
    assert _code(branch) == "code=true"
    _commit(branch, "README.md")
    _git(branch, "update-ref", "-d", "refs/remotes/origin/main")
    assert _code(branch) == "code=true"


# =========================================================================
# The one check a merge waits for
# =========================================================================
def _verdict(**results) -> int:
    code = results.pop("code", "true")
    needs = {key: {"result": "success", "outputs": {}} for key in CI["jobs"]["all-checks"]["needs"]}
    needs["changes"]["outputs"] = {"code": code} if code else {}
    for key, result in results.items():
        needs[key.replace("_", "-")]["result"] = result
    step = CI["jobs"]["all-checks"]["steps"][0]
    return subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True,
                          env={**os.environ, "NEEDS": json.dumps(needs)}).returncode


def test_the_last_check_waits_for_every_other_job():
    job = CI["jobs"]["all-checks"]
    assert set(job["needs"]) == set(CI["jobs"]) - {"all-checks"}
    assert job["if"] == "always()", "skipped, it would count as passed"


def test_it_passes_only_when_every_job_did():
    assert _verdict() == 0
    for result in ("failure", "cancelled", "skipped"):
        assert _verdict(smoke=result) != 0, result


def test_a_skipped_job_is_fine_only_for_a_branch_of_documents():
    assert _verdict(test="skipped", coverage="skipped", code="false") == 0
    assert _verdict(test="skipped", smoke="failure", code="false") != 0
    assert _verdict(changes="failure", test="skipped", code="") != 0


def test_only_the_long_jobs_can_be_left_out():
    skippable = {key for key, job in CI["jobs"].items() if job.get("if", "").startswith("needs.")}
    assert skippable == {"test", "real-audio", "coverage", "local-decode"}
