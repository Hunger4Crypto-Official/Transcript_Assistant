"""
The digest page: what it may do, what it leaves behind, and what it leaves out.

A digest quotes other people. A meeting export can be written by anybody, so a
link in it must not become markup that acts, on a page whose address holds the
app's session key. The page is not saved anywhere when the app shows it. And
when a section is longer than the page has room for, the page says so and still
counts everything.
"""

from __future__ import annotations

import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

import pytest

from _fixtures import CLIENT_CALL, FAMILY_DINNER, StubLLM, build_sandbox, drop
from plaud_bridge.archive import APP_DIGEST_TITLE, Archive, remove_app_digest
from plaud_bridge.brief import build_brief, render
from plaud_bridge.cli import main
from plaud_bridge.db import Database
from plaud_bridge.desktop import AppController, Brain
from plaud_bridge.desktop.server import AppServer
from plaud_bridge.digest import DigestBuilder, DigestOptions, to_html
from plaud_bridge.digest.html import REPORT_CSP
from plaud_bridge.models import ProfileAnalysis, Recording, RouteMatch, Stage

ROOT = Path(__file__).resolve().parents[1]


class _Tags(HTMLParser):
    """Every tag a browser would build, with its attributes."""

    def __init__(self, page: str):
        super().__init__()
        self.found: list[tuple[str, dict]] = []
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        self.found.append((tag, dict(attrs)))


def _attributes(page: str) -> set[str]:
    return {name for tag, attrs in _Tags(page).found if tag == "a" for name in attrs}


# =========================================================================
# Text that tries to be markup
# =========================================================================
@pytest.mark.parametrize("target", [
    'x" onfocus="alert(1)" autofocus="',
    "x' onfocus='alert(1)' autofocus='",
    "javascript:alert(1)",
    "JavaScript:alert(1)",
    " javascript:alert(1)",
    "java\tscript:alert(1)",
    "data:text/html,<b>x</b>",
    "vbscript:x",
    "https://example.com/",
    "//example.com/",
    "/\\example.com/",
    "\\\\server\\share",
    "&#106;avascript:alert(1)",
    "somewhere/else",
])
def test_a_link_in_quoted_text_cannot_act(target):
    page = to_html(f"# D\n\n- He sent [this]({target}) over\n")
    assert _attributes(page) <= {"href"}, page
    for _tag, attrs in _Tags(page).found:
        href = attrs.get("href", "")
        assert not re.match(r"\s*([a-z]+:|[\\/]{2})", href, re.IGNORECASE), href
    if not target.startswith("x"):
        assert "<a " not in page, "the words are shown, and nothing is clickable"


def test_quotes_and_tags_in_text_are_still_shown_as_typed():
    page = to_html('# D\n\n- She said "fine" & left <b>\n')
    assert "&quot;fine&quot; &amp; left &lt;b&gt;" in page


@pytest.mark.parametrize("target", [
    "/home/me/data/outbox/2026/01/02/rec_1.transcript.md",
    "C:\\Users\\me\\outbox\\rec_1.transcript.md",
    "C:/Users/me/outbox/rec_1.transcript.md",
    "/home/me/at 10:30/rec_1.md",
])
def test_links_to_our_own_files_still_work(target):
    links = [a["href"] for t, a in _Tags(to_html(f"# D\n\n[transcript]({target})\n")).found
             if t == "a"]
    assert links == [target]


def test_a_saved_page_carries_the_rule_against_scripts():
    page = to_html("# D\n")
    policy = next(a["content"] for t, a in _Tags(page).found
                  if a.get("http-equiv") == "Content-Security-Policy")
    assert policy == REPORT_CSP
    assert "default-src 'none'" in policy and "script" not in policy


# =========================================================================
# The app
# =========================================================================
@pytest.fixture
def live(tmp_path, monkeypatch):
    stub = StubLLM()
    for module in ("plaud_bridge.profiles.router", "plaud_bridge.profiles.extractor"):
        monkeypatch.setattr(f"{module}.complete_json", stub)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-desktop-passphrase")
    app = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    inbox = app.load_config(Brain.CLOUD).path("inbox")
    (inbox / "dinner.txt").write_text(FAMILY_DINNER)
    (inbox / "client-marcus.txt").write_text(CLIENT_CALL)
    assert app.process(Brain.CLOUD)["processed"] == 2

    server = AppServer(app)
    httpd = server.make_server()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def get(path):
        request = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}{path}", headers={"X-Token": server.token})
        with urllib.request.urlopen(request) as response:
            return response.read().decode(), response.headers

    try:
        yield app, get
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_every_report_page_is_sent_with_a_policy_that_blocks_scripts(live):
    _app, get = live
    for path in ("/api/digest?personal=1", "/api/brief", "/api/insights/page",
                 "/api/people/page", "/api/followups/page"):
        body, headers = get(path)
        assert headers["Content-Security-Policy"] == REPORT_CSP, path
        assert headers["Referrer-Policy"] == "no-referrer", path
        assert headers["X-Content-Type-Options"] == "nosniff", path
        assert "<script" not in body, path
    # The app's own page has to run its own script.
    assert "Content-Security-Policy" not in get("/")[1]


def test_looking_at_a_digest_writes_nothing_to_disk(live):
    app, get = live
    before = {p for p in app.base_dir.rglob("*") if p.is_file()}
    page, _ = get("/api/digest?personal=1")
    assert "permission slip" in page and f"<title>{APP_DIGEST_TITLE}</title>" in page
    after = {p for p in app.base_dir.rglob("*") if p.is_file()}
    assert {p.name for p in after - before} <= {"bridge.db-wal", "bridge.db-shm"}


def _old_digest(cfg) -> Path:
    path = cfg.path("outbox") / "digest.html"
    path.write_text(to_html("# D\n\nCoach said I'm starting\n", title=APP_DIGEST_TITLE))
    return path


def test_the_page_an_earlier_version_saved_is_removed_when_the_app_opens(live):
    app, _get = live
    left = _old_digest(app.load_config(Brain.CLOUD))
    app.load_config(Brain.CLOUD)
    assert not left.exists()


def test_a_page_somebody_saved_there_themselves_is_not_removed_at_launch(live):
    app, _get = live
    cfg = app.load_config(Brain.CLOUD)
    mine = cfg.path("outbox") / "digest.html"
    mine.write_text(to_html("# Mine\n", title="Digest"))
    app.load_config(Brain.CLOUD)
    assert mine.exists()


def test_forget_removes_a_digest_page_from_the_outbox_whoever_made_it(live):
    app, _get = live
    cfg = app.load_config(Brain.CLOUD)
    page = cfg.path("outbox") / "digest.html"
    page.write_text(to_html("# Mine\n", title="Digest"))
    db = Database(cfg.path("database"))
    try:
        archive = Archive(cfg, db)
        rid = db.query()[0]["id"]
        assert page in archive.plan_forget(rid), "it has to be listed before it is confirmed"
        assert archive.forget(rid)[1] == []
    finally:
        db.close()
    assert not page.exists()


def test_a_page_that_cannot_be_removed_is_not_reported_as_removed(live, monkeypatch, caplog):
    app, _get = live
    cfg = app.load_config(Brain.CLOUD)
    _old_digest(cfg)

    def refuse(self, *_a, **_k):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", refuse)
    with caplog.at_level("WARNING"):
        assert remove_app_digest(cfg) is False


# =========================================================================
# A section with more in it than the page shows
# =========================================================================
@pytest.fixture
def busy(tmp_path, monkeypatch):
    """Forty-five client calls of ten minutes, newest first by number."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch, overrides={"digest": {"max_items_per_section": 40},
                                                             "brief": {"max_items_per_section": 40}})
    db = Database(cfg.path("database"))
    now = datetime.now(timezone.utc)
    for n in range(45):
        rec = Recording(id=f"rec_{n:02}", source_name=f"call-{n:02}.txt", content_hash=f"h{n}",
                        kind="text", recorded_at=now - timedelta(hours=n + 1), duration_seconds=600,
                        stage=Stage.COMPLETE, total_cost_usd=0.01)
        rec.routes = [RouteMatch("insurance_agent", 0.9)]
        rec.compliance.governing_profile = "insurance_agent"
        rec.compliance.encrypt_at_rest = False
        rec.analyses = [ProfileAnalysis(
            "insurance_agent", fields={"next_action": f"do thing {n:02}",
                                       "open_questions": [f"q{i}" for i in range(11)]},
            requires_human_attention=(n == 44),
            error="the model was unreachable" if n == 43 else "")]
        db.upsert(rec)
    yield cfg, db
    db.close()


def test_a_section_past_the_limit_says_so_and_still_counts_everything(busy):
    cfg, db = busy
    text = DigestBuilder(cfg, db).render_markdown(DigestOptions(max_items=40))
    assert "| Production | 45 (40 shown) | 450 |" in text
    assert "Showing the newest 40 of 45 recordings" in text
    assert "450 minutes processed" in text and "$0.4500" in text
    assert "### call-39.txt" in text and "### call-40.txt" not in text


def test_a_recording_that_needs_somebody_is_named_even_past_the_limit(busy):
    cfg, db = busy
    top = DigestBuilder(cfg, db).render_markdown(DigestOptions(max_items=40)).split("At a Glance")[0]
    assert "`call-44.txt` flagged for human review" in top
    assert "`call-43.txt` error: the model was unreachable" in top
    assert "do thing 19" in top and "do thing 20" not in top
    assert "and 20 more next actions" in top


def test_the_charts_count_the_same_recordings_as_the_table(busy):
    cfg, db = busy
    page = DigestBuilder(cfg, db).render_html(DigestOptions(max_items=40))
    assert "450 min · 45 rec" in page and "450 minutes in total" in page


def test_a_section_that_fits_says_nothing_about_limits(busy):
    cfg, db = busy
    text = DigestBuilder(cfg, db).render_markdown(DigestOptions(max_items=45))
    assert "shown)" not in text and "Showing the newest" not in text


def test_a_long_list_in_one_recording_says_how_much_it_left_out(busy):
    cfg, db = busy
    cfg.profile("insurance_agent").highlight_fields[:] = ["open_questions"]
    text = DigestBuilder(cfg, db).render_markdown(DigestOptions(max_items=1))
    assert "- q7\n- _and 3 more, in the stored analysis_" in text


def test_the_brief_counts_everything_and_says_what_it_read(busy, monkeypatch):
    cfg, db = busy
    from plaud_bridge import brief as brief_module
    from plaud_bridge.llm.base import LLMError

    def unreachable(*_a, **_k):
        raise LLMError("no model")

    monkeypatch.setattr(brief_module, "complete_json", unreachable)
    brief = build_brief(cfg, db, Archive(cfg, db))
    assert brief.recordings == 45 and brief.minutes == 450
    assert [a["source_name"] for a in brief.attention] == ["call-43.txt", "call-44.txt"]
    assert "reads the newest 40 of 45 recordings" in render(brief)


def test_the_app_reads_the_limit_from_the_config(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-desktop-passphrase")
    app = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    app.ensure_installed()
    path = app.config_dir / "pipeline.yaml"
    path.write_text(path.read_text().replace("max_items_per_section: 40", "max_items_per_section: 7"))
    monkeypatch.setattr(DigestBuilder, "render_html",
                        lambda self, opts, title: seen.append(opts.max_items) or "")
    app.digest_html()
    assert seen == [7]


def _cli(cfg, *argv) -> int:
    return main(["--config", str(cfg.root / "config"), *argv])


def test_an_export_that_stops_at_its_limit_says_so_in_the_document(busy, capsys):
    cfg, _db = busy
    assert _cli(cfg, "export", "--limit", "5") == 0
    out = capsys.readouterr()
    assert "40 older one(s) are not in this document" in out.out
    assert "left out by --limit 5" in out.err
    assert "and 3 more, in the stored analysis" in out.out
    assert _cli(cfg, "export", "--limit", "45") == 0
    assert "older one(s)" not in capsys.readouterr().out


def test_a_filename_search_that_stops_at_its_limit_says_so(busy, capsys):
    cfg, _db = busy
    assert _cli(cfg, "search", "call-", "--limit", "5") == 0
    assert "Stopped at 5" in capsys.readouterr().out
    assert _cli(cfg, "search", "call-") == 0
    assert "Stopped at" not in capsys.readouterr().out


def test_a_review_reads_every_recording_in_its_window(tmp_path, monkeypatch, capsys):
    """It stopped at two hundred, and the statement that needed review was the 201st."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    db = Database(cfg.path("database"))
    now = datetime.now(timezone.utc)
    for n in range(203):
        rec = Recording(id=f"rec_{n:03}", source_name=f"call-{n:03}.txt", content_hash=f"h{n}",
                        recorded_at=now - timedelta(minutes=n + 1), stage=Stage.COMPLETE)
        rec.routes = [RouteMatch("insurance_agent", 0.9)]
        rec.compliance.encrypt_at_rest = False
        said = ["it is guaranteed to grow"] if n == 202 else []
        rec.analyses = [ProfileAnalysis("insurance_agent",
                                        fields={"statements_needing_review": said})]
        db.upsert(rec)
    db.close()
    assert _cli(cfg, "review") == 0
    assert "call-202.txt: it is guaranteed to grow" in capsys.readouterr().out


def test_a_saved_digest_page_does_not_go_into_a_backup(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch)
    drop(cfg, "client-marcus.txt", CLIENT_CALL)
    assert _cli(cfg, "run") == 0
    left = _old_digest(cfg)
    assert _cli(cfg, "backup", "--out", str(tmp_path / "b.pbb")) == 0
    assert not left.exists(), "readable content went into the backup"
