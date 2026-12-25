"""
Ids that are not ids, errors that quote people, local calls that are not local,
and two runs at once.
"""

from __future__ import annotations

import http.client
import io
import json
import socket
import threading
from datetime import UTC
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from _fixtures import CLIENT_CALL, COACHING_SESSION, FAMILY_DINNER, CoachingLLM, build_sandbox, drop
from plaud_bridge import http_util, locking
from plaud_bridge.archive import Archive
from plaud_bridge.cli import main
from plaud_bridge.compliance.consent import ConsentResult
from plaud_bridge.desktop.controller import AppController, LocalLLMStatus, probe_local_llm
from plaud_bridge.desktop.server import AppServer
from plaud_bridge.followups import collect, draft, set_status
from plaud_bridge.http_util import HttpError
from plaud_bridge.llm.base import LLMError, extract_json
from plaud_bridge.llm.openai_compat_provider import OpenAICompatLLM
from plaud_bridge.media import locate_original
from plaud_bridge.memory import MemoryStore
from plaud_bridge.models import is_recording_id, names_recording
from plaud_bridge.pipeline import Pipeline

BAD_IDS = ["", ".", "..", "*", "rec_*", "../../../secret/id", "rec_a/../../x", "rec_", "rec_a b",
           "rec_a\n", "REC_a"]


def _run(cfg, **kw):
    pipe = Pipeline(cfg)
    try:
        return pipe.run(**kw), pipe
    finally:
        pipe.close()


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and "bridge.db" not in p.name and "bridge.log" not in p.name}


# =========================================================================
# An id finds one recording or nothing
# =========================================================================
@pytest.mark.parametrize("value", BAD_IDS)
def test_what_is_not_an_id(value):
    assert is_recording_id(value) is False


def test_an_id_is_matched_whole():
    assert is_recording_id("rec_0123456789abcdef")
    assert names_recording("DRAFT-rec_abc.md", "rec_abc")
    assert not names_recording("DRAFT-rec_abcd.md", "rec_abc")
    assert not names_recording("traced to rec_1", "rec_")


@pytest.mark.parametrize("value", BAD_IDS)
def test_a_bad_id_deletes_nothing(sandbox, value, capsys):
    cfg, _ = sandbox
    drop(cfg, "client.txt", CLIENT_CALL)
    drop(cfg, "held.txt", CLIENT_CALL.split("\n", 2)[2])
    stats, pipe = _run(cfg)
    assert stats.processed == 1 and stats.quarantined == 1
    pipe = Pipeline(cfg)
    try:
        archive = Archive(cfg, pipe.db)
        draft(collect(cfg, pipe.db, archive), cfg, db=pipe.db, archive=archive, use_llm=False)
        before = _files(cfg.root)
        assert archive.plan_forget(value) == []
        removed, failures = archive.forget(value)
        assert removed == 0 and "not a recording id" in failures[0]
    finally:
        pipe.close()
    assert main(["--config", str(cfg.root / "config"), "forget", "--yes", value]) == 1
    assert "Nothing was deleted" in capsys.readouterr().out
    assert _files(cfg.root) == before


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The app over a home with one finished and one held recording in it."""
    from _fixtures import ROOT

    stub = CoachingLLM()
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", stub)
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    controller = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    cfg = controller.load_config(_cloud())
    drop(cfg, "client.txt", CLIENT_CALL)
    drop(cfg, "session.txt", COACHING_SESSION)
    drop(cfg, "held.txt", CLIENT_CALL.split("\n", 2)[2])
    assert _run(cfg)[0].quarantined == 1
    return controller, cfg


def _cloud():
    from plaud_bridge.desktop.controller import Brain

    return Brain.CLOUD


def test_the_held_list_forgets_only_what_is_held(app, monkeypatch):
    controller, _cfg = app
    finished = next(r["id"] for r in controller.recent_recordings() if r["stage"] == "complete")
    for rid in (finished, "", "..", "rec_nope"):
        assert controller.quarantine_forget(rid) == {"ok": False, "error": "no such held recording"}
    held = controller.quarantine()[0]["id"]
    with monkeypatch.context() as stuck:
        stuck.setattr(Archive, "forget", lambda self, rid: (0, ["a file is in use"]))
        assert controller.quarantine_forget(held) == {"ok": False, "error": "a file is in use"}
    assert controller.quarantine_forget(held)["ok"]


@pytest.mark.parametrize("value", ["../../../secret/id", "*", "rec_*", "rec_nobody", ""])
def test_the_player_opens_nothing_outside_the_archive(app, tmp_path, value):
    controller, cfg = app
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "id_ed25519").write_bytes(b"PRIVATE")
    assert (cfg.path("inbox") / "_processed").is_dir(), "the case needs the folder it walks from"
    db = Pipeline(cfg)
    try:
        assert locate_original(cfg, db.db, value) is None
    finally:
        db.close()
    assert controller.media_stream(value) is None


def test_the_player_does_not_serve_a_path_the_index_should_not_hold(app, tmp_path):
    controller, cfg = app
    outside = tmp_path / "taxes.pdf"
    outside.write_bytes(b"PRIVATE")
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.query(search="session.txt")[0]["id"]
        kept = locate_original(cfg, pipe.db, rid)
        assert kept is not None and kept.path.read_text(encoding="utf-8") == COACHING_SESSION
        kept.path.unlink()
        pipe.db.set_artifact_paths(rid, {"source": str(outside)})
        assert locate_original(cfg, pipe.db, rid) is None
    finally:
        pipe.close()


# =========================================================================
# Held on a second look
# =========================================================================
def _objects(monkeypatch):
    """The detector as a later version of it: this conversation holds an objection."""
    refused = ConsentResult()
    refused.refused, refused.refusal_quote = True, "please stop recording"
    monkeypatch.setattr("plaud_bridge.compliance.gate.detect_consent", lambda *a, **k: refused)


def _with_traces(cfg):
    """A finished recording with a draft, a saved answer, a follow-up status, and a memory."""
    from plaud_bridge.ask import Answer, Citation, save_answer

    drop(cfg, "client.txt", CLIENT_CALL)
    pipe = Pipeline(cfg)
    assert pipe.run().processed == 1
    rid = pipe.db.query()[0]["id"]
    archive = Archive(cfg, pipe.db)
    items = collect(cfg, pipe.db, archive)
    set_status(cfg, archive.vault, items[0].id, "done", items=items)
    draft(items[1:], cfg, db=pipe.db, archive=archive, use_llm=False)
    save_answer(Answer(
        question="q", text="a",
        citations=[Citation(recording_id=rid, stamp="00:01", quote="x")]), cfg, archive.vault)
    assert len(archive.derived_files(rid)) == 2
    assert rid in MemoryStore(cfg).ledger("insurance_agent").recordings
    return pipe, rid, items[0].id


def _assert_no_traces(cfg, pipe, rid, marked):
    from plaud_bridge.followups import _load_state

    archive = Archive(cfg, pipe.db)
    assert archive.derived_files(rid) == []
    assert marked not in _load_state(cfg, archive.vault)
    assert rid not in MemoryStore(cfg).ledger("insurance_agent").recordings


def test_a_rerun_that_ends_in_a_hold_removes_everything_made_from_it(sandbox, monkeypatch):
    cfg, _ = sandbox
    pipe, rid, marked = _with_traces(cfg)
    _objects(monkeypatch)
    drop(cfg, "client.txt", CLIENT_CALL)
    try:
        assert pipe.run(force=True).quarantined == 1
        assert pipe.problems == []
        _assert_no_traces(cfg, pipe, rid, marked)
    finally:
        pipe.close()


def test_a_trace_that_will_not_delete_is_reported(sandbox, monkeypatch):
    cfg, _ = sandbox
    pipe, _rid, _marked = _with_traces(cfg)
    _objects(monkeypatch)
    drop(cfg, "client.txt", CLIENT_CALL)
    from pathlib import Path

    real = Path.unlink

    def stuck(self, *a, **k):
        if "drafts" in self.parts:
            raise OSError("in use")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", stuck)
    try:
        assert pipe.run(force=True).quarantined == 1
        assert any("in use" in p and "held now" in p for p in pipe.problems)
    finally:
        pipe.close()


def test_reanalysing_a_recording_with_an_objection_holds_it(sandbox, monkeypatch, capsys):
    """It used to say "the gate would hold it today" and leave it searchable."""
    cfg, _ = sandbox
    pipe, rid, marked = _with_traces(cfg)
    vaulted = {k: pipe.db.load(rid)["artifact_paths"][k] for k in ("source", "transcript")}
    pipe.close()
    _objects(monkeypatch)
    args = ["--config", str(cfg.root / "config")]
    assert main([*args, "reanalyse", rid]) == 0
    out = capsys.readouterr().out
    assert "1 recording(s) are now held instead" in out
    assert "a party objected to being recorded" in out and f"forget {rid}" in out

    pipe = Pipeline(cfg)
    try:
        payload = pipe.db.load(rid)
        assert payload["stage"] == "quarantined"
        assert payload["artifact_paths"].pop("exchange").endswith(".enc")
        assert payload["artifact_paths"] == {"source": vaulted["source"]}, "the original stays"
        assert Archive(cfg, pipe.db).search_content("mortgage").matches == []
        from pathlib import Path
        assert not Path(vaulted["transcript"]).exists()
        row = pipe.db.artifacts_for(rid)
        assert {a["kind"] for a in row} == {"source", "exchange"} and row[0]["expires_at"]
        _assert_no_traces(cfg, pipe, rid, marked)
        assert Archive(cfg, pipe.db).verify().healthy
    finally:
        pipe.close()

    # Misread: released, it is the recording it was before.
    monkeypatch.undo()
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", CoachingLLM())
    assert main([*args, "release", "--yes", rid]) == 0
    assert main([*args, "run"]) == 0
    pipe = Pipeline(cfg)
    try:
        assert pipe.db.load(rid)["stage"] == "complete"
    finally:
        pipe.close()


def test_an_unencrypted_original_goes_into_the_vault_when_it_is_held(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, CoachingLLM())
    drop(cfg, "session.txt", COACHING_SESSION)
    _run(cfg)
    _objects(monkeypatch)
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.query()[0]["id"]
        assert pipe.reanalyse([rid]).quarantined == 1
        path = pipe.db.load(rid)["artifact_paths"]["source"]
        assert path.endswith(".source.txt.enc")
        assert not list((cfg.path("inbox") / "_processed").iterdir())
        assert b"budget question" not in (tmp_path / "data" / "bridge.db").read_bytes()
    finally:
        pipe.close()


def _finished_without_encryption(tmp_path, monkeypatch):
    from pathlib import Path

    cfg, _ = build_sandbox(tmp_path, monkeypatch, CoachingLLM())
    drop(cfg, "session.txt", COACHING_SESSION)
    _run(cfg)
    _objects(monkeypatch)
    pipe = Pipeline(cfg)
    rid = pipe.db.query()[0]["id"]
    return cfg, pipe, rid, Path(pipe.db.load(rid)["artifact_paths"]["source"])


def test_an_objection_found_with_the_vault_locked_changes_nothing(tmp_path, monkeypatch):
    """It deleted the only original, and said a copy was still there."""
    _cfg, pipe, rid, original = _finished_without_encryption(tmp_path, monkeypatch)
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    before = pipe.db.load(rid)
    try:
        stats = pipe.reanalyse([rid])
        assert (stats.failed, stats.quarantined) == (1, 0)
        assert original.read_text(encoding="utf-8") == COACHING_SESSION
        assert pipe.db.load(rid) == before
        [said] = pipe.problems
        assert "a party objected" in said and "still stored, searchable" in said
        assert "PLAUD_BRIDGE_PASSPHRASE" in said and f"run.py forget {rid}" in said
    finally:
        pipe.close()


def test_an_original_that_cannot_be_moved_into_the_vault_is_kept_and_indexed(
        tmp_path, monkeypatch):
    from plaud_bridge.storage import VaultError

    cfg, pipe, rid, original = _finished_without_encryption(tmp_path, monkeypatch)

    def full(*_a, **_k):
        raise VaultError("no space left on device")

    monkeypatch.setattr(pipe.vault, "write_stream", full)
    try:
        assert pipe.reanalyse([rid]).quarantined == 1
        assert original.read_text(encoding="utf-8") == COACHING_SESSION
        assert pipe.db.load(rid)["artifact_paths"] == {"source": str(original)}
        [row] = pipe.db.artifacts_for(rid)
        assert row["path"] == str(original) and row["expires_at"] and not row["encrypted"]
        assert locate_original(cfg, pipe.db, rid).path == original, "there to listen to"
        assert f"still at {original}" in " ".join(pipe.problems)
        removed, failures = Archive(cfg, pipe.db).forget(rid)
        assert removed and not failures and not original.exists()
    finally:
        pipe.close()


def test_with_no_original_left_it_is_not_destroyed_unasked(sandbox, monkeypatch):
    """There would be nothing to listen to, so nothing to decide with."""
    cfg, _ = sandbox
    pipe, rid, _ = _with_traces(cfg)
    from pathlib import Path
    Path(pipe.db.load(rid)["artifact_paths"]["source"]).unlink()
    _objects(monkeypatch)
    try:
        assert pipe.reanalyse([rid]).failed == 1
        assert pipe.db.load(rid)["stage"] == "complete"
        assert "still stored, searchable, and in memory" in pipe.problems[0]
        assert f"run.py forget {rid}" in pipe.problems[0]
    finally:
        pipe.close()


# =========================================================================
# When a held original goes
# =========================================================================
def test_the_date_a_held_recording_goes_is_shown_everywhere(app, capsys):
    controller, cfg = app
    entry = controller.quarantine()[0]
    assert entry["due"]
    assert entry["due"] in (cfg.path("quarantine") / entry["id"] / "WHY.md").read_text()
    main(["--config", str(controller.config_dir), "quarantine"])
    # The command line reads the same config from its own working folder.
    pipe = Pipeline(cfg)
    try:
        from plaud_bridge.cli import _print_entry, _quarantine_entries
        _print_entry(_quarantine_entries(cfg, pipe.db)[0])
    finally:
        pipe.close()
    assert f"Due for deletion on {entry['due']}" in capsys.readouterr().out


def test_a_recording_held_by_an_earlier_version_gets_its_date_written_down(sandbox):
    cfg, _ = sandbox
    drop(cfg, "held.txt", CLIENT_CALL.split("\n", 2)[2])
    _, pipe = _run(cfg)
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.query()[0]["id"]
        qdir = cfg.path("quarantine") / rid
        # The state an earlier version left: readable, in the folder, not indexed, no date.
        pipe.vault.read_stream(__import__("pathlib").Path(
            pipe.db.load(rid)["artifact_paths"]["source"]), qdir / "held.txt", rid)
        pipe.db.drop_artifact(rid, "source")
        pipe.db.set_artifact_paths(rid, {})
        (qdir / "WHY.md").write_text("# Quarantined\n", encoding="utf-8")
        pipe.run()
        due = pipe.db.artifacts_for(rid)[0]["expires_at"][:10]
        assert f"due for deletion on {due}" in (qdir / "WHY.md").read_text(encoding="utf-8")
        pipe.run()
        assert (qdir / "WHY.md").read_text(encoding="utf-8").count("due for deletion") == 1
    finally:
        pipe.close()


def test_a_held_recording_dropped_in_again_keeps_the_date_it_had(sandbox):
    from datetime import datetime, timedelta

    cfg, _ = sandbox
    text = CLIENT_CALL.split("\n", 2)[2]
    drop(cfg, "held.txt", text)
    _run(cfg)
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.query()[0]["id"]
        [row] = [a for a in pipe.db.artifacts_for(rid) if a["kind"] == "source"]
        page = cfg.path("quarantine") / rid / "WHY.md"
        # Held a while ago, and nobody has decided.
        soon = datetime.now(UTC) + timedelta(days=5)
        pipe.db.record_artifact(rid, row["kind"], row["path"], True, soon)
        written = page.read_text(encoding="utf-8")
        drop(cfg, "held.txt", text)
        pipe.run()
        [row] = [a for a in pipe.db.artifacts_for(rid) if a["kind"] == "source"]
        assert row["expires_at"] == soon.isoformat(), "a second copy is not a second hold"
        assert page.read_text(encoding="utf-8") == written

        # Its original expired and went. A new copy starts a new clock, and the
        # page says that date and not the old one.
        __import__("pathlib").Path(row["path"]).unlink()
        pipe.db.drop_artifact(rid, row["kind"])
        page.write_text(written.replace(
            "due for deletion on ", "due for deletion on 2020-01-01, once "), encoding="utf-8")
        drop(cfg, "held.txt", text)
        pipe.run()
        [row] = [a for a in pipe.db.artifacts_for(rid) if a["kind"] == "source"]
        said = page.read_text(encoding="utf-8")
        assert said.count("due for deletion") == 1 and "2020-01-01" not in said
        assert f"due for deletion on {row['expires_at'][:10]}" in said
        assert "## What to do" in said, "the rest of the page is as it was"
    finally:
        pipe.close()


# =========================================================================
# An error message is not a place for what somebody said
# =========================================================================
PROSE = "The husband says marmalade. He told her about marmalade."


def test_a_model_that_answers_in_prose_leaves_no_words_behind(tmp_path, monkeypatch):
    def prose(cfg, system, user, local_only=False, max_tokens=None):
        if '"scores"' in user:
            return stub(cfg, system, user, local_only, max_tokens)
        try:
            extract_json(PROSE)
        except LLMError as exc:
            raise LLMError(f"all LLM providers failed:\n  - local: {exc}") from exc

    stub = CoachingLLM()
    cfg, _ = build_sandbox(tmp_path, monkeypatch, prose)
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    assert main(["--config", str(cfg.root / "config"), "run"]) == 2
    pipe = Pipeline(cfg)
    try:
        rid = pipe.db.query()[0]["id"]
        assert "56 characters came back" in str(pipe.db.load(rid)["analyses"][0]["error"])
        everything = _everything(tmp_path)
        assert "marmalade" not in everything
        Archive(cfg, pipe.db).forget(rid)
    finally:
        pipe.close()
    assert "marmalade" not in _everything(tmp_path)


def _everything(root) -> str:
    return "".join(p.read_bytes().decode("latin-1") for p in (root / "data").rglob("*")
                   if p.is_file())


def test_a_dropped_quote_is_counted_and_not_logged(tmp_path, monkeypatch):
    class Inventing(CoachingLLM):
        def __call__(self, cfg, system, user, local_only=False, max_tokens=None):
            payload, response = super().__call__(cfg, system, user, local_only, max_tokens)
            if "worth_remembering" in payload:
                payload["worth_remembering"] = [{"timestamp": "00:01", "speaker": "Kid",
                                                 "text": "marmalade was never said"}]
            return payload, response

    cfg, _ = build_sandbox(tmp_path, monkeypatch, Inventing())
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    main(["--config", str(cfg.root / "config"), "run"])
    log = "".join(p.read_text(encoding="utf-8") for p in cfg.path("logs").iterdir())
    assert "dropped 1 quote(s)" in log and "marmalade" not in log


def test_a_key_the_model_made_up_is_counted_and_not_logged(tmp_path, monkeypatch, caplog):
    class Rambling(CoachingLLM):
        def __call__(self, cfg, system, user, local_only=False, max_tokens=None):
            payload, response = super().__call__(cfg, system, user, local_only, max_tokens)
            return {**payload, "he said marmalade": 1}, response

    cfg, _ = build_sandbox(tmp_path, monkeypatch, Rambling())
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    with caplog.at_level("DEBUG", logger="plaud_bridge"):
        _run(cfg)
    assert "ignoring 1 unexpected key(s)" in caplog.text and "marmalade" not in caplog.text


def test_words_an_earlier_version_put_in_error_messages_are_removed(sandbox):
    cfg, _ = sandbox
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    _run(cfg)
    old = "all LLM providers failed:\n  - local: model did not return parseable JSON. " \
          "First 400 chars: The husband says marmalade."
    pipe = Pipeline(cfg)
    rid = pipe.db.query()[0]["id"]
    payload = pipe.db.load(rid)
    payload["analyses"][0]["error"] = old
    payload["errors"] = [old, "ffmpeg is missing"]
    with pipe.db.tx() as cur:
        cur.execute("UPDATE recordings SET payload_json=? WHERE id=?", (json.dumps(payload), rid))
        cur.execute("UPDATE analyses SET error=?", (old,))
        cur.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
        # And a row nothing can read, which must not stop the others.
        cur.execute("INSERT INTO recordings (id, content_hash, source_name, source_path, kind, "
                    "ingested_at, stage, payload_json) VALUES ('rec_broken', 'x', 'x', '', 'text', "
                    "'2020', 'failed', '{First 400 chars: ')")
    pipe.db.audit("analysis_failed", f"Father: {old}", rid)
    pipe.close()

    pipe = Pipeline(cfg)            # opening it is the upgrade
    try:
        payload = pipe.db.load(rid)
        assert payload["analyses"][0]["error"].endswith("model did not return parseable JSON.")
        assert payload["errors"][1] == "ffmpeg is missing"
        assert pipe.db.failed_analyses() == [rid], "it still says the analysis failed"
        assert pipe.db.audit_log(action="analysis_failed")[0]["detail"].startswith("Father: all LLM")
    finally:
        pipe.close()
    assert "marmalade" not in (cfg.root / "data" / "bridge.db").read_bytes().decode("latin-1")


@pytest.mark.parametrize("body,expected", [
    ('{"error": {"message": "Failed to generate JSON", "type": "invalid_request_error", '
     '"code": "json_validate_failed", "failed_generation": "marmalade"}}',
     "HTTP 400 :: invalid_request_error json_validate_failed Failed to generate JSON"),
    ('{"error": "model not found"}', "HTTP 400 :: model not found"),
    ('{"detail": "marmalade"}', "HTTP 400"), ("[1]", "HTTP 400"), ("marmalade", "HTTP 400"),
])
def test_a_provider_error_is_quoted_without_what_it_was_sent(body, expected):
    assert HttpError("HTTP 400", 400, body).explained == expected


# =========================================================================
# Local means not through somebody's proxy
# =========================================================================
class _Echo(BaseHTTPRequestHandler):
    def _answer(self):
        self.server.seen.append(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        body = json.dumps({"choices": [{"message": {"content": "{}"}}],
                           "data": [{"id": "m"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, *a):
        pass


@pytest.fixture
def model_and_proxy(monkeypatch):
    servers = []
    for _ in range(2):
        httpd = HTTPServer(("127.0.0.1", 0), _Echo)
        httpd.seen = []
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
    model, proxy = servers
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy.server_address[1]}")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    yield model, proxy
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def test_a_local_model_is_never_reached_through_a_proxy(sandbox, model_and_proxy):
    model, proxy = model_and_proxy
    url = f"http://localhost:{model.server_address[1]}/v1"
    cfg, _ = sandbox
    cfg._d["llm"]["local"].update(enabled=True, base_url=url, model="m")
    OpenAICompatLLM(cfg, "local", is_cloud=False).complete("s", "family words")
    assert probe_local_llm(url, "m")[0] is LocalLLMStatus.READY
    assert b"family words" in model.seen[0] and len(model.seen) == 2
    assert proxy.seen == []


def test_the_apps_self_check_does_not_hand_its_link_to_a_proxy(
        tmp_path, model_and_proxy, monkeypatch, capsys):
    _model, proxy = model_and_proxy
    monkeypatch.setattr("urllib.request._opener", None)     # it remembers the first proxy it saw
    assert main(["app", "--probe", "--port", "0", "--home", str(tmp_path / "home")]) == 0
    assert "app probe: ok" in capsys.readouterr().out
    assert proxy.seen == []


def test_a_cloud_provider_still_uses_the_system_proxy(model_and_proxy, monkeypatch):
    model, proxy = model_and_proxy
    monkeypatch.setattr("urllib.request._opener", None)     # it remembers the first proxy it saw
    http_util.post_json(f"http://localhost:{model.server_address[1]}/v1", {"m": 1}, {},
                        max_retries=0)
    assert len(proxy.seen) == 1 and model.seen == []


# =========================================================================
# Two runs at once
# =========================================================================
def test_a_second_run_leaves_the_first_one_to_it(sandbox, capsys):
    cfg, _ = sandbox
    drop(cfg, "dinner.txt", FAMILY_DINNER)
    args = ["--config", str(cfg.root / "config")]
    with locking.run_lock(cfg.path("work")) as alone:
        assert alone
        assert main([*args, "run"]) == 0
        assert "Another run is already in progress" in capsys.readouterr().out
        assert main([*args, "watch", "--once"]) == 0
        assert "Another run is already in progress" in capsys.readouterr().out
        assert main([*args, "reanalyse", "rec_x"]) == 1     # no such recording comes first
        pipe = Pipeline(cfg)
        assert pipe.reanalyse(["rec_x"]).busy and pipe.problems
        pipe.close()
    stats, _ = _run(cfg)
    assert stats.processed == 1, "the lock did not go away with the run that held it"


@pytest.mark.parametrize("command", [
    ["forget", "{id}", "--yes"], ["quarantine", "--forget-all", "--yes"],
    ["retention", "--execute", "--yes"],
])
def test_nothing_is_deleted_under_a_run_that_would_write_it_back(sandbox, capsys, command):
    """`forget` said it had deleted a recording, and the run finishing it put it all back."""
    cfg, _ = sandbox
    held = command[0] == "quarantine"
    drop(cfg, "call.txt", CLIENT_CALL.split("\n", 2)[2] if held else FAMILY_DINNER)
    _run(cfg)
    pipe = Pipeline(cfg)
    try:
        row = pipe.db.query()[0]
        assert (row["stage"] == "quarantined") is held, "the case has changed"
        with pipe.db.tx() as cur:
            cur.execute("UPDATE artifacts SET expires_at='2020-01-01T00:00:00+00:00'")
    finally:
        pipe.close()
    args = ["--config", str(cfg.root / "config"), *(a.format(id=row["id"]) for a in command)]
    before = _files(cfg.root / "data")
    with locking.run_lock(cfg.path("work")) as alone:
        assert alone
        assert main(args) == 1
    assert "nothing was deleted" in capsys.readouterr().out
    after = _files(cfg.root / "data")
    assert {k for k in before if not k.startswith("work")} <= set(after)

    assert main(args) == 0
    assert len(_files(cfg.root / "data")) < len(after)


def test_the_lock_on_windows(tmp_path, monkeypatch):
    taken = []

    class Msvcrt:
        LK_NBLCK = 2

        @staticmethod
        def locking(fd, mode, size):
            if taken:
                raise OSError("locked")
            taken.append((mode, size))

    import sys

    monkeypatch.setattr(locking, "fcntl", None)
    monkeypatch.setitem(sys.modules, "msvcrt", Msvcrt)
    with locking.run_lock(tmp_path) as first, locking.run_lock(tmp_path) as second:
        assert (first, second) == (True, False)
    assert taken == [(2, 1)]


def test_an_attempt_that_fails_never_replaces_one_that_finished_meanwhile(sandbox, monkeypatch):
    """No lock is perfect: a network drive may not have one. The index row is checked again."""
    cfg, _ = sandbox
    path = drop(cfg, "dinner.txt", FAMILY_DINNER)
    monkeypatch.setattr(Pipeline, "_route", lambda self, rec: (_ for _ in ()).throw(
        RuntimeError("first attempt")))
    stats, _ = _run(cfg)
    assert stats.failed == 1
    monkeypatch.undo()
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", CoachingLLM())

    slow, quick = Pipeline(cfg), Pipeline(cfg)
    real = Pipeline._route

    def overtaken(self, rec):
        if self is slow:
            from plaud_bridge.models import RunStats
            quick.process_file(path, RunStats())
            raise RuntimeError("the file had gone")
        return real(self, rec)

    monkeypatch.setattr(Pipeline, "_route", overtaken)
    from plaud_bridge.models import RunStats
    try:
        slow.process_file(path, RunStats())
        rows = slow.db.query()
        assert [r["stage"] for r in rows] == ["complete"]
        assert "The previous version was kept" in slow.problems[0]
        assert Archive(cfg, slow.db).verify().healthy
        assert not [p for p in cfg.path("work").iterdir() if p.is_dir()]
    finally:
        slow.close()
        quick.close()


def test_two_attempts_do_not_share_a_scratch_folder():
    assert locking.scratch_name("rec_a") != locking.scratch_name("rec_a")
    assert locking.scratch_name("rec_a").startswith("rec_a-")


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def test_a_schedule_does_not_retry_a_hopeless_file_every_time(sandbox, monkeypatch, capsys):
    cfg, _ = sandbox
    drop(cfg, "silence.txt", "   \n")
    args = ["--config", str(cfg.root / "config"), "run"]
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert main(args) == 2
    assert main(args) == 0
    assert "failed within the last hour and were not tried again" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", _Terminal())
    assert main(args) == 2, "a person asking for it now gets it now"


# =========================================================================
# A damaged recording does not play as a short one
# =========================================================================
def test_damage_to_an_encrypted_original_is_a_failed_download(sandbox, tmp_path, monkeypatch):
    from _fixtures import ROOT

    monkeypatch.setattr("plaud_bridge.storage.vault.STREAM_CHUNK", 1024)
    controller = AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config")
    cfg = controller.load_config(_cloud())
    source = tmp_path / "a.mp3"
    source.write_bytes(b"m" * 5000)
    pipe = Pipeline(cfg)
    from plaud_bridge.models import Recording
    pipe.db.upsert(Recording(id="rec_a", content_hash="h", source_name="a.mp3"))
    stored = pipe.vault.write_stream("rec_a.source.mp3", source, "rec_a", chunk_size=1024)
    pipe.db.set_artifact_paths("rec_a", {"audio": str(stored)})
    pipe.close()

    httpd = AppServer(controller)
    server = httpd.make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]

    def play():
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", f"/api/media?id=rec_a&token={httpd.token}")
        return conn.getresponse()

    try:
        whole = play()
        assert whole.getheader("Transfer-Encoding") == "chunked"
        assert whole.read() == b"m" * 5000

        blob = stored.read_bytes()
        stored.write_bytes(blob[: len(blob) - 900])      # cut inside a later chunk
        with pytest.raises(http.client.IncompleteRead):
            play().read()

        # A caller too old for chunks still gets the bytes that are good.
        stored.write_bytes(blob)
        with socket.create_connection((host, port), timeout=10) as sock:
            sock.sendall(f"GET /api/media?id=rec_a&token={httpd.token} HTTP/1.0\r\n"
                         f"Host: 127.0.0.1\r\n\r\n".encode())
            reply = b""
            while part := sock.recv(65536):
                reply += part
        assert reply.startswith(b"HTTP/1.0 200") and reply.endswith(b"m" * 5000)
    finally:
        server.shutdown()
        server.server_close()


