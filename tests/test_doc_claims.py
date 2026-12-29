"""
What the documents say, held against the code.

A person decides from these files what is safe to record and who can reach it, and a
later session decides from them what to change. A sentence that stopped being true
does harm there without failing anything, so the ones that can be checked are.
Each test reads the claim out of the document and the fact out of the source.
"""

from __future__ import annotations

import re

import pytest
import yaml

import plaud_bridge.desktop.launch as launch
import plaud_bridge.desktop.server as server
from _fixtures import ROOT
from plaud_bridge.compliance import phrases
from plaud_bridge.config import CODE_ENFORCED_LOCAL_ONLY, Config

DOCS = {name: (ROOT / name).read_text(encoding="utf-8")
        for name in ("README.md", "COMPLIANCE.md", "GOVERNANCE.md", "packaging/README.md")}
PROFILES = Config.load(ROOT / "config", root=ROOT).profiles


def _section(text: str, heading: str) -> str:
    level = heading.split(" ")[0]
    body = text.split(f"\n{heading}\n", 1)[1]
    return re.split(rf"\n#{{1,{len(level)}}} ", body, maxsplit=1)[0]


def _table(section: str) -> dict[str, list[str]]:
    """The rows of the first table in a section, by what their first cell says."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in section.splitlines() if line.startswith("|")]
    return {row[0]: row[1:] for row in rows[2:]}


def _spoken(name: str) -> str:
    """A document wrapped at a different word says the same thing."""
    return " ".join(DOCS[name].split())


# =========================================================================
# Counts
# =========================================================================
@pytest.mark.parametrize("name", DOCS)
def test_no_document_counts_the_tests(name):
    """The number was wrong within weeks, twice, and the run prints the real one."""
    assert re.findall(r"\b\d[\d,]* tests\b", DOCS[name]) == []


def test_the_python_versions_in_the_readme_are_the_supported_ones():
    project = (ROOT / "pyproject.toml").read_text()
    supported = re.findall(r"Python :: (3\.\d+)", project)
    assert f"on Python {supported[0]} to {supported[-1]}" in _spoken("README.md")
    assert f"# Python {supported[0]} or newer" in DOCS["README.md"]


# =========================================================================
# Which recordings may leave the computer
# =========================================================================
def _may_use_the_cloud() -> set[str]:
    return {p.name for p in PROFILES.values() if p.allow_cloud_llm or p.allow_cloud_asr}


def test_the_readme_says_which_profiles_may_use_the_cloud():
    table = _table(_section(DOCS["README.md"], "## The profiles"))
    assert set(table) == {p.name for p in PROFILES.values()}
    assert {name for name, row in table.items() if row[1].startswith("yes")} == _may_use_the_cloud()
    assert {name for name, row in table.items() if row[1] == "**never**"} == {
        PROFILES[pid].name for pid in CODE_ENFORCED_LOCAL_ONLY}
    assert {name for name, row in table.items() if row[2] == "**yes**"} == {
        p.name for p in PROFILES.values() if p.require_consent}


def test_the_compliance_guide_says_the_same_and_who_enforces_it():
    table = _table(_section(DOCS["COMPLIANCE.md"], "## 3. Processing locality"))
    by_name = {p.name: p for p in PROFILES.values()}
    assert set(table) == set(by_name)
    says = {True: "cloud ok", False: "local only"}
    for name, (asr, llm, enforced) in table.items():
        profile = by_name[name]
        assert (asr, llm) == (says[profile.allow_cloud_asr], says[profile.allow_cloud_llm]), name
        assert enforced.startswith("**code**") == (profile.id in CODE_ENFORCED_LOCAL_ONLY), name


@pytest.mark.parametrize("name, sentence", [
    ("README.md", "Only {} permits a cloud provider"),
    ("README.md", "Every profile but {} is analysed on your own machine"),
    ("packaging/README.md", "which as shipped is **{}** and nothing else"),
])
def test_every_sentence_that_names_the_one_cloud_profile_is_right(name, sentence):
    (only,) = _may_use_the_cloud()
    assert sentence.format(only) in _spoken(name)


# =========================================================================
# What the app listens on
# =========================================================================
@pytest.mark.parametrize("phone, address", [(False, "127.0.0.1"), (True, "0.0.0.0")])
def test_the_app_listens_where_its_own_description_says(tmp_path, phone, address):
    _app, httpd, _url = launch.build(base_dir=tmp_path / "home", phone=phone)
    try:
        assert httpd.server_address[0] == address
    finally:
        httpd.server_close()
    said = " ".join(server.__doc__.split())
    assert "binds to 127.0.0.1, where no other machine can reach it, unless this launch " \
           "asked for phone mode. Then it binds 0.0.0.0" in said
    assert "127.0.0.1 only" not in said
    assert "binds every address the machine has" in " ".join(launch.__doc__.split())


# =========================================================================
# Consent: which direction is safe
# =========================================================================
def test_the_limits_of_consent_reading_are_stated_both_ways():
    """Missing a yes is safe. Missing an objection is not, and this once said it was."""
    known = " ".join(_section(DOCS["GOVERNANCE.md"], "## Known limitations").split())
    assert "Novel phrasing on a client call produces a false quarantine, which is the safe" in known
    assert "missed when it does not, which is not safe" in known
    for name in re.findall(r"`(_[A-Z_]+)`", known):
        assert hasattr(phrases, name), f"GOVERNANCE.md names {name}, which phrases.py has not got"


# =========================================================================
# Things a document points at
# =========================================================================
@pytest.mark.parametrize("name", DOCS)
def test_every_test_and_source_file_a_document_names_exists(name):
    files = {path.relative_to(ROOT).as_posix()
             for folder in ("src", "tests", "scripts", "config", "packaging", "requirements")
             for path in (ROOT / folder).rglob("*") if path.is_file()}
    named = set(re.findall(r"`(?:[\w./-]*/)?[\w-]+\.py`|`(?:config|packaging|requirements|tests|scripts)"
                           r"/[\w./-]+\.\w+`", DOCS[name]))
    top = {path.name for path in ROOT.iterdir()}
    missing = [n for n in (x.strip("`") for x in named)
               if n not in top and not any(f == n or f.endswith("/" + n) for f in files)]
    assert missing == []


def test_every_decision_that_is_cited_was_written_down():
    written = set(re.findall(r"^## (ADR-\d{3})", DOCS["GOVERNANCE.md"], re.M))
    cited = {adr: path.name
             for folder in ("src", "config", "scripts", "tests", "packaging")
             for path in (ROOT / folder).rglob("*")
             if path.suffix in (".py", ".yaml", ".md", ".spec")
             for adr in re.findall(r"ADR-\d{3}", path.read_text(encoding="utf-8"))}
    for name, text in DOCS.items():
        cited.update(dict.fromkeys(re.findall(r"ADR-\d{3}", text), name))
    assert {adr: where for adr, where in cited.items() if adr not in written} == {}


def test_make_targets_in_the_readme_exist():
    targets = set(re.findall(r"^([\w-]+):", (ROOT / "Makefile").read_text(), re.M))
    named = set(re.findall(r"`make ([\w-]+)", "".join(DOCS.values())))
    assert named and named <= targets


def test_the_check_the_owner_is_told_to_require_exists():
    """Required under a name nothing reports, it would block every merge."""
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    asked = _section(DOCS["README.md"], "### Before anything reaches main")
    assert "type `all checks`" in " ".join(asked.split())
    assert ci["jobs"]["all-checks"]["name"] == "all checks"
