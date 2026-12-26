"""
One private profile on a recording is enough, wherever its words end up later.

The gate settles this for the recording itself. These follow the words after
that: into the memory briefing of the next recording, a brief, a draft, a digest,
an answer. A recording that is Husband and Sales Trainer at once has an analysis
filed under each, and the second one is still the marital conversation.
"""

from __future__ import annotations

import pytest

from _fixtures import COACHING_SESSION, CoachingLLM, build_sandbox, drop
from plaud_bridge.archive import Archive
from plaud_bridge.ask import ask
from plaud_bridge.brief import build_brief
from plaud_bridge.compliance import ComplianceGate
from plaud_bridge.digest import DigestBuilder, DigestOptions
from plaud_bridge.followups import FollowUpError, collect, draft
from plaud_bridge.insights import trend
from plaud_bridge.llm.base import LLMError, LLMResponse
from plaud_bridge.memory import MemoryStore
from plaud_bridge.models import Recording, RouteMatch
from plaud_bridge.people import collect_people
from plaud_bridge.pipeline import Pipeline
from plaud_bridge.policy import named_for_cloud

SECRET = "the hidden Zanzibar account"
KITCHEN = f"""\
Sasson: Honey, I want to roleplay telling your mother about {SECRET}.
Dana: Fine. The lesson is to say it before dinner, not after.
Sasson: Good. Next time I open with that.
"""

# What the app's default setup saw: no local model, four everyday words that
# belong to Sales Trainer, and only two of the three Husband needs.
ARGUMENT = """\
Sasson: Honey, we were so close to being fine, and then every activity gets cancelled.
Dana: Next time tell me. I am not training for a marathon here, I just want dinner together.
"""


class Everywhere(CoachingLLM):
    """Answers both profiles for the kitchen talk, and keeps every prompt it is sent."""

    def __init__(self):
        super().__init__()
        self.seen: list[tuple[bool, str]] = []

    def __call__(self, cfg, system, user, local_only=False, max_tokens=None):
        self.seen.append((local_only, system + user))
        if '"scores"' in user and SECRET in user:
            return {"scores": [
                {"profile_id": "husband", "score": 0.95, "evidence": []},
                {"profile_id": "sales_trainer", "score": 0.9, "evidence": []},
                {"profile_id": "father", "score": 0.0, "evidence": []},
                {"profile_id": "insurance_agent", "score": 0.0, "evidence": []},
            ]}, LLMResponse(provider="stub", model="stub")
        if SECRET in user:
            return {
                "principles": [{"timestamp": "00:00", "speaker": "Sasson",
                                "text": f"telling your mother about {SECRET}"}],
                "content_hooks": [f"How to raise {SECRET}"],
                "language_to_fix": [f"{SECRET} came out too late"],
                "next_action": f"Tell her mother about {SECRET}",
                "commitments_i_made": [{"timestamp": "00:00", "speaker": "Sasson",
                                        "text": f"telling your mother about {SECRET}"}],
            }, LLMResponse(provider="stub", model="stub")
        return super().__call__(cfg, system, user, local_only, max_tokens)

    def cloud_words(self) -> list[str]:
        return [text for local, text in self.seen if not local and SECRET in text]


@pytest.fixture
def home(tmp_path, monkeypatch):
    stub = Everywhere()
    cfg, _ = build_sandbox(tmp_path, monkeypatch, stub)
    for module in ("brief", "followups", "ask"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", stub)
    drop(cfg, "kitchen.txt", KITCHEN)
    pipe = Pipeline(cfg)
    stats = pipe.run()
    assert stats.processed == 1
    yield cfg, pipe, stub
    pipe.close()


def test_the_recording_itself_is_husband_and_sales_trainer_and_stays_local(home):
    _cfg, pipe, stub = home
    row = pipe.db.query()[0]
    assert row["governing_profile"] == "husband"
    assert {a["profile_id"] for a in Archive(pipe.cfg, pipe.db).full_record(row)["analyses"]} == {
        "husband", "sales_trainer"}
    assert stub.cloud_words() == []


def test_the_next_coaching_recording_does_not_carry_it_to_the_cloud(home):
    cfg, _pipe, stub = home
    drop(cfg, "session.txt", COACHING_SESSION)
    later = Pipeline(cfg)
    try:
        assert later.run().processed == 1
    finally:
        later.close()
    assert any(not local for local, _ in stub.seen), "nothing went to the cloud, so nothing is proven"
    assert stub.cloud_words() == []


def test_a_ledger_filed_by_an_earlier_version_is_cleaned_before_it_is_used(home, monkeypatch):
    """The old rule filed by the analysis alone. Those entries are already on disk."""
    cfg, pipe, stub = home
    monkeypatch.setattr("plaud_bridge.memory.stays_local", lambda *_a: False)
    store = MemoryStore(cfg)
    store.rebuild(pipe.db, Archive(cfg, pipe.db))
    assert SECRET in str(MemoryStore(cfg).ledger("sales_trainer").to_dict()).replace("\\", "")
    monkeypatch.undo()
    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-test-passphrase")
    for module in ("profiles.router", "profiles.extractor"):
        monkeypatch.setattr(f"plaud_bridge.{module}.complete_json", stub)

    drop(cfg, "session.txt", COACHING_SESSION)
    later = Pipeline(cfg)
    try:
        later.run()
    finally:
        later.close()
    assert stub.cloud_words() == []
    assert SECRET not in str(MemoryStore(cfg).ledger("sales_trainer").to_dict())


def test_filing_it_again_takes_it_out_of_the_shared_ledger(home, monkeypatch):
    cfg, pipe, _stub = home
    archive = Archive(cfg, pipe.db)
    with monkeypatch.context() as before:
        before.setattr("plaud_bridge.memory.stays_local", lambda *_a: False)
        MemoryStore(cfg).rebuild(pipe.db, archive)
    row = pipe.db.query()[0]
    assert row["id"] in MemoryStore(cfg).ledger("sales_trainer").recordings
    assert "sales_trainer" in MemoryStore(cfg).update_from_record(archive.full_record(row))
    assert row["id"] not in MemoryStore(cfg).ledger("sales_trainer").recordings


def test_its_private_profile_still_remembers_it(home):
    cfg, pipe, _stub = home
    rid = pipe.db.query()[0]["id"]
    assert rid in MemoryStore(cfg).ledger("husband").recordings
    assert rid not in MemoryStore(cfg).ledger("sales_trainer").recordings


def test_a_brief_leaves_it_out_and_says_so(home):
    cfg, pipe, stub = home
    brief = build_brief(cfg, pipe.db, Archive(cfg, pipe.db), days=3650)
    assert SECRET not in str(brief.to_dict())
    assert "1 recording(s) that belong to a personal profile as well were left out" in brief.note
    assert stub.cloud_words() == []


def test_a_brief_that_includes_it_is_written_locally(home):
    cfg, pipe, stub = home
    brief = build_brief(cfg, pipe.db, Archive(cfg, pipe.db), days=3650, include_personal=True)
    assert SECRET in str(brief.to_dict())
    assert brief.local_only
    assert stub.cloud_words() == []


def test_the_shared_views_leave_it_out_unless_asked(home):
    cfg, pipe, _stub = home
    archive = Archive(cfg, pipe.db)
    page = DigestBuilder(cfg, pipe.db).render_markdown(DigestOptions(days=3650))
    assert SECRET not in page
    assert "1 recording(s) in this window belong to a personal profile as well" in page
    assert SECRET in DigestBuilder(cfg, pipe.db).render_markdown(
        DigestOptions(days=3650, include_personal=True))

    assert collect(cfg, pipe.db, archive) == []
    assert collect_people(cfg, pipe.db, archive) == []
    assert trend(cfg, pipe.db, archive, days=3650).excluded_personal == 1
    assert archive.search_content("Zanzibar").matches[0].personal is True


def test_a_draft_of_it_is_refused_by_default_and_local_when_insisted_on(home, tmp_path):
    cfg, pipe, stub = home
    archive = Archive(cfg, pipe.db)
    items = collect(cfg, pipe.db, archive, profile="sales_trainer")
    assert items and items[0].profile_id == "sales_trainer" and items[0].local_only
    with pytest.raises(FollowUpError, match="personal profile \\(husband\\)"):
        draft(items, cfg, db=pipe.db, archive=archive)
    path = draft(items, cfg, db=pipe.db, archive=archive, include_personal=True, use_llm=True)
    assert path.exists()
    assert stub.cloud_words() == []


def test_one_private_mention_keeps_a_merged_follow_up_local(home):
    """The same promise in an ordinary session and in the kitchen is one item."""
    cfg, pipe, _stub = home
    archive = Archive(cfg, pipe.db)
    private = collect(cfg, pipe.db, archive, profile="sales_trainer")[0]

    from plaud_bridge.followups import FollowUp, _merge, draft_local_only

    plain = FollowUp(id=private.id, text=private.text, profile_id="sales_trainer",
                     recording_id="rec_other", profile_ids=["sales_trainer"])
    assert draft_local_only(cfg, [plain]) is False
    merged: dict = {}
    _merge(merged, plain)
    _merge(merged, private)
    assert merged[private.id].local_only and "husband" in merged[private.id].profile_ids
    assert draft_local_only(cfg, list(merged.values())) is True


# =========================================================================
# No model could classify it
# =========================================================================
def _no_model(cfg, system, user, local_only=False, max_tokens=None):
    if local_only:
        raise LLMError("no local model is running")
    raise AssertionError("a recording no model classified was sent to the cloud")


def _filed(cfg, name: str, body: str) -> dict:
    drop(cfg, name, body)
    pipe = Pipeline(cfg)
    try:
        assert pipe.run().processed == 1
        return pipe.db.load(pipe.db.query(search=name)[0]["id"])
    finally:
        pipe.close()


def test_a_marital_argument_in_sales_words_is_neither_sent_out_nor_left_readable(
    tmp_path, monkeypatch
):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, _no_model)
    filed = _filed(cfg, "REC0042.txt", ARGUMENT)
    assert [r["profile_id"] for r in filed["routes"]] == ["sales_trainer"], "the case has changed"
    assert "husband" in filed["routing_doubts"]
    assert filed["compliance"]["force_local_processing"] is True
    assert filed["compliance"]["encrypt_at_rest"] is True
    assert filed["compliance"]["governing_profile"] == "sales_trainer", "a doubt must not govern"
    assert any("no model ruled that out" in r for r in filed["compliance"]["reasons"])
    assert "marathon" not in (tmp_path / "data" / "bridge.db").read_bytes().decode("latin-1")


def test_without_any_private_word_a_guess_still_does_not_reach_the_cloud(tmp_path, monkeypatch):
    """Nobody can list every word a private conversation might use."""
    cfg, _ = build_sandbox(tmp_path, monkeypatch, _no_model)
    filed = _filed(cfg, "REC0043.txt", (
        "Sasson: We were close to splitting up, and every activity turns into a script.\n"
        "Dana: Next time just say it. This mindset of yours is the problem.\n"))
    assert [r["profile_id"] for r in filed["routes"]] == ["sales_trainer"]
    assert filed["compliance"]["force_local_processing"] is True
    assert any("matched on keywords alone" in r for r in filed["compliance"]["reasons"])
    # Nor is it left where anybody can read it, which is the same guess.
    assert filed["compliance"]["encrypt_at_rest"] is True
    data = tmp_path / "data"
    for path in data.rglob("*"):
        assert not path.is_file() or b"splitting up" not in path.read_bytes(), path


COACHING_MORNING = "\n".join(
    f"[00:{m:02d}:00] Sasson: Let us roleplay the close, then debrief the script." for m in range(8))
PRIVATE_EVENING = "\n".join(
    f"[03:{m:02d}:00] Dana: We were close to splitting up, and every activity is a script. "
    "Next time just say it." for m in range(8))


@pytest.mark.parametrize("evening,kept_local", [("silent", True), ("broken", True), ("scored", False)])
def test_a_model_that_read_the_morning_has_not_read_the_evening(
    tmp_path, monkeypatch, evening, kept_local
):
    """
    Routing asks once per episode. One answer used to stand for the whole day, so
    an evening the model never classified went to the cloud on the morning's score.
    """
    analysed = []

    def flaky(cfg, system, user, local_only=False, max_tokens=None):
        if '"scores"' not in user:
            analysed.append(local_only)
            return {"session_type": "roleplay"}, LLMResponse(provider="stub", model="stub")
        scores = [{"profile_id": "sales_trainer", "score": 0.95}] + [
            {"profile_id": p, "score": 0.0} for p in ("husband", "father", "insurance_agent")]
        if "splitting up" in user and evening == "silent":
            raise LLMError("the model is busy")
        if "splitting up" in user and evening == "broken":
            scores[1]["score"] = "high"
        return {"scores": scores}, LLMResponse(provider="stub", model="stub")

    cfg, _ = build_sandbox(tmp_path, monkeypatch, flaky)
    filed = _filed(cfg, "REC0099.txt", f"{COACHING_MORNING}\n{PRIVATE_EVENING}\n")
    assert len(filed["episodes"]) > 1 and filed["routes"][0]["llm_score"] == 0.95
    assert not set(filed["routing_doubts"]) & {"husband", "father"}, "the case has changed"
    assert filed["compliance"]["force_local_processing"] is kept_local
    assert analysed and set(analysed) == {kept_local}
    assert any("classify part of it" in r for r in filed["compliance"]["reasons"]) is kept_local
    # Asked again from the stored record, the gate has to be able to say the same.
    assert Recording.from_dict(filed).partly_unclassified is kept_local


def test_naming_the_file_is_how_a_person_permits_the_cloud(tmp_path, monkeypatch):
    sent = []

    def only_cloud(cfg, system, user, local_only=False, max_tokens=None):
        if local_only:
            raise LLMError("no local model is running")
        sent.append(user)
        return {"session_type": "roleplay"}, LLMResponse(provider="groq", model="m")

    cfg, _ = build_sandbox(tmp_path, monkeypatch, only_cloud)
    filed = _filed(cfg, "sales_trainer-objections.txt", (
        "Sasson: Let us roleplay the close, then debrief the script.\n"
        "Priya: The framework is the coaching point.\n"))
    assert filed["compliance"]["force_local_processing"] is False
    assert len(sent) == 1


def test_a_private_word_outweighs_the_file_name(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, _no_model)
    filed = _filed(cfg, "sales_trainer-objections.txt", ARGUMENT)
    assert filed["compliance"]["force_local_processing"] is True


def test_an_answer_built_on_an_unclassified_recording_stays_local(tmp_path, monkeypatch):
    cfg, _ = build_sandbox(tmp_path, monkeypatch, _no_model)
    monkeypatch.setattr("plaud_bridge.ask.complete_json", _no_model)
    _filed(cfg, "REC0042.txt", ARGUMENT)
    pipe = Pipeline(cfg)
    try:
        answer = ask("what about the marathon", cfg, pipe.db, Archive(cfg, pipe.db))
    finally:
        pipe.close()
    assert answer.local_only
    assert "no model could classify one of these recordings" in answer.note


def test_a_brief_and_a_draft_of_an_unclassified_recording_stay_local(tmp_path, monkeypatch):
    """Sales Trainer is its only profile, so the gate's verdict is all there is to go on."""
    from plaud_bridge.followups import draft_local_only
    from plaud_bridge.llm.base import LLMResponse

    asked = []

    def local_analysis(cfg, system, user, local_only=False, max_tokens=None):
        asked.append(local_only)
        if '"scores"' in user:
            raise LLMError("no routing model")
        return {"next_action": "Book the marathon"}, LLMResponse(provider="stub", model="stub")

    cfg, _ = build_sandbox(tmp_path, monkeypatch, local_analysis)
    monkeypatch.setattr("plaud_bridge.brief.complete_json", local_analysis)
    filed = _filed(cfg, "REC0042.txt", ARGUMENT)
    assert [r["profile_id"] for r in filed["routes"]] == ["sales_trainer"]
    pipe = Pipeline(cfg)
    try:
        archive = Archive(cfg, pipe.db)
        items = collect(cfg, pipe.db, archive)
        assert [i.text for i in items] == ["Book the marathon"]
        assert draft_local_only(cfg, items) is True
        assert build_brief(cfg, pipe.db, archive, days=3650).local_only is True
    finally:
        pipe.close()
    assert asked and all(asked)


@pytest.mark.parametrize("body,ruled_out,claims", [
    (ARGUMENT, False, {"sales_trainer"}),
    (KITCHEN, True, {"sales_trainer", "husband"}),
], ids=["no model classified it", "husband and sales trainer"])
def test_a_brief_with_nothing_but_notes_to_go_on_stays_local(
    tmp_path, monkeypatch, body, ruled_out, claims
):
    """
    Follow-ups carry the same two facts, and used to be the only thing tested.
    With none, the digest entry alone has to say who the words belong to.
    """
    asked = []

    def notes_only(cfg, system, user, local_only=False, max_tokens=None):
        if '"scores"' in user:
            if not ruled_out:
                raise LLMError("no routing model")
            return {"scores": [{"profile_id": p, "score": 0.9 if p in claims else 0.0}
                               for p in ("husband", "sales_trainer", "father", "insurance_agent")]
                    }, LLMResponse(provider="stub", model="stub")
        asked.append((local_only, user))
        return {"principles": [{"timestamp": "00:00", "speaker": "Sasson",
                                "text": body.splitlines()[0].partition(": ")[2]}],
                }, LLMResponse(provider="stub", model="stub")

    cfg, _ = build_sandbox(tmp_path, monkeypatch, notes_only)
    monkeypatch.setattr("plaud_bridge.brief.complete_json", notes_only)
    _filed(cfg, "REC0050.txt", body)
    pipe = Pipeline(cfg)
    try:
        archive = Archive(cfg, pipe.db)
        assert collect(cfg, pipe.db, archive, include_personal=True) == [], "the case has changed"
        sections = DigestBuilder(cfg, pipe.db)._collect(
            DigestOptions(days=3650, include_personal=True))
        entry = next(s for s in sections if s.profile_id == "sales_trainer").entries[0]
        assert set(entry["profile_ids"]) == claims and entry["local_only"] is True
        asked.clear()
        assert build_brief(cfg, pipe.db, archive, days=3650, include_personal=True).local_only
    finally:
        pipe.close()
    assert len(asked) == 1 and asked[0][0] is True
    assert body.split()[4] in asked[0][1], "the brief was asked without the notes"


def test_a_model_that_skipped_a_private_profile_has_not_ruled_it_out(sandbox):
    cfg, _ = sandbox
    rec = Recording(source_name="a.mp3", routing_doubts=["husband"],
                    routes=[RouteMatch("sales_trainer", 0.9, llm_score=0.9)])
    assert ComplianceGate(cfg).evaluate(rec).force_local_processing
    rec.routing_doubts = []
    assert not ComplianceGate(cfg).evaluate(rec).force_local_processing
    # Doubt about a profile that may use the cloud keeps nothing local.
    rec.routing_doubts = ["sales_trainer", "gone_from_the_config"]
    assert not ComplianceGate(cfg).evaluate(rec).force_local_processing


@pytest.mark.parametrize("name", [
    "REC0042.mp3", "close call.mp3", "next time.mp3", "activity 2026-03-01.wav",
    "trainer visit.mp3", "sales_trainer with honey.mp3", "sales_trainer-husband.mp3", ".mp3",
])
def test_ordinary_words_in_a_file_name_do_not_permit_the_cloud(sandbox, name):
    cfg, _ = sandbox
    assert named_for_cloud(cfg, name)[0] is False
    assert named_for_cloud(cfg, name, asr=True)[0] is False


@pytest.mark.parametrize("name", ["sales_trainer-july.mp3", "Sales Trainer 04.wav",
                                  "2026-07 SALES-TRAINER.txt"])
def test_a_profiles_own_name_does(sandbox, name):
    cfg, _ = sandbox
    assert named_for_cloud(cfg, name)[0] and named_for_cloud(cfg, name, asr=True)[0]
