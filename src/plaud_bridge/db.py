"""
SQLite index.

The filesystem holds the artifacts; this holds the index that makes them
searchable and filterable. Plain sqlite3, no ORM. Schema migrations are
explicit and versioned so a five-year-old database still opens.

File paths are kept relative to the folder this database is in, so the whole
data directory can be moved, or restored on another machine, and still open.
Everything read back through this class has absolute paths in it.

Deleted content is overwritten rather than only unlinked (`secure_delete`):
this file is what a retention sweep and `forget` are judged by.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .logging_setup import get
from .models import Recording, Stage

log = get("db")

SCHEMA_VERSION = 2      # 2: artifact paths are relative

# The artifacts that hold what was said, as opposed to the original file.
WORDS = frozenset({"transcript", "analysis", "markdown"})


def holds_words(kind: str, stage: str) -> bool:
    """
    Whether deleting this artifact is deleting what was said.

    The original of a held recording counts. It was never analysed, so the
    original is all there is, along with whatever the gate read out of it.
    """
    return kind in WORDS or stage == "quarantined"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recordings (
    id                TEXT PRIMARY KEY,
    content_hash      TEXT NOT NULL UNIQUE,
    source_name       TEXT NOT NULL,
    source_path       TEXT NOT NULL,
    kind              TEXT NOT NULL,
    size_bytes        INTEGER NOT NULL DEFAULT 0,
    duration_seconds  REAL NOT NULL DEFAULT 0,
    recorded_at       TEXT,
    ingested_at       TEXT NOT NULL,
    stage             TEXT NOT NULL,
    governing_profile TEXT,
    sensitivity       TEXT,
    consent_status    TEXT,
    encrypted         INTEGER NOT NULL DEFAULT 0,
    total_cost_usd    REAL NOT NULL DEFAULT 0,
    payload_json      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rec_ingested  ON recordings(ingested_at);
CREATE INDEX IF NOT EXISTS idx_rec_stage     ON recordings(stage);
CREATE INDEX IF NOT EXISTS idx_rec_recorded  ON recordings(recorded_at);

CREATE TABLE IF NOT EXISTS routes (
    recording_id  TEXT NOT NULL,
    profile_id    TEXT NOT NULL,
    confidence    REAL NOT NULL,
    PRIMARY KEY (recording_id, profile_id),
    FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_routes_profile ON routes(profile_id);

CREATE TABLE IF NOT EXISTS analyses (
    recording_id            TEXT NOT NULL,
    profile_id              TEXT NOT NULL,
    requires_human_attention INTEGER NOT NULL DEFAULT 0,
    llm_model               TEXT,
    cost_usd                REAL NOT NULL DEFAULT 0,
    fields_json             TEXT NOT NULL,
    error                   TEXT,
    PRIMARY KEY (recording_id, profile_id),
    FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
);

-- Spend that belongs to no recording. `ask` and an LLM-phrased draft both cost
-- money and neither has a recording to attach it to, so without this they were
-- invisible to `status` -- which contradicts ADR-014, and quietly, which is the
-- part that matters: a spend guardrail nobody can see is not a guardrail.
CREATE TABLE IF NOT EXISTS spend (
    at        TEXT NOT NULL,
    source    TEXT NOT NULL,
    provider  TEXT NOT NULL DEFAULT '',
    model     TEXT NOT NULL DEFAULT '',
    cost_usd  REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_spend_at ON spend(at);

CREATE TABLE IF NOT EXISTS artifacts (
    recording_id TEXT NOT NULL,
    kind         TEXT NOT NULL,
    path         TEXT NOT NULL,
    encrypted    INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    expires_at   TEXT,
    PRIMARY KEY (recording_id, kind),
    FOREIGN KEY (recording_id) REFERENCES recordings(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_artifacts_expiry ON artifacts(expires_at);

-- A person's word that a held recording may be processed, kept against the
-- content rather than the row so the gate can find it however the file comes
-- back. No foreign key: a held folder can outlive its index row, and releasing
-- it still has to mean something. `scope` is 'consent' or 'refusal'; only the
-- second lets a recorded objection through, and only the command line writes it.
CREATE TABLE IF NOT EXISTS releases (
    content_hash TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL,
    scope        TEXT NOT NULL,
    at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    at           TEXT NOT NULL,
    recording_id TEXT,
    action       TEXT NOT NULL,
    detail       TEXT,
    actor        TEXT NOT NULL DEFAULT 'pipeline'
);

CREATE INDEX IF NOT EXISTS idx_audit_at ON audit(at);
CREATE INDEX IF NOT EXISTS idx_audit_rec ON audit(recording_id);
"""


def _drop_transcript(payload: dict[str, Any]) -> None:
    """Every field `Recording.to_dict` withholds for an encrypted recording, and the names."""
    transcript = payload.get("transcript")
    if transcript:
        transcript.pop("segments_withheld", None)
        transcript.update(segments=[], speakers=[], expired=True)
        (transcript.get("confidence_report") or {}).pop("worst", None)
    for quoted in ("consent_quote", "exchange"):
        (payload.get("compliance") or {}).pop(quoted, None)
    routes = list(payload.get("routes") or [])
    for episode in payload.get("episodes") or []:
        episode["speakers"] = []
        routes += episode.get("routes") or []
    for route in routes:
        route.pop("evidence", None)


def _drop_analyses(payload: dict[str, Any]) -> None:
    for analysis in payload.get("analyses") or []:
        analysis.pop("fields_withheld", None)
        analysis.update(fields={}, error="", expired=True)


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA secure_delete = ON")
        self._migrate()

    def _migrate(self) -> None:
        with self.tx() as cur:
            cur.executescript(_SCHEMA)
            cur.execute("SELECT value FROM meta WHERE key='schema_version'")
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO meta(key,value) VALUES('schema_version',?)",
                    (str(SCHEMA_VERSION),),
                )
            elif int(row["value"]) > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema v{row['value']} is newer than this code "
                    f"(v{SCHEMA_VERSION}). Upgrade plaud-bridge."
                )
            elif int(row["value"]) < SCHEMA_VERSION:
                self._repoint(cur, [self.path.parent])
                self._unquote_errors(cur)
                cur.execute("UPDATE meta SET value=? WHERE key='schema_version'",
                            (str(SCHEMA_VERSION),))
                # Anything deleted before secure_delete was on is still in the
                # file's free pages.
                cur.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('compact_due','1')")
            cur.execute("SELECT 1 FROM meta WHERE key='compact_due'")
            due = cur.fetchone() is not None
        if due:
            self._compact()

    @staticmethod
    def _unquote_errors(cur: sqlite3.Cursor) -> None:
        """
        Take what a model said out of the error messages earlier versions kept.

        A model that answered in prose had the start of its answer quoted in the
        error, which was then stored here in the clear for recordings whose own
        words are in the vault.
        """
        def clean(text: str) -> str:
            return re.sub(r" ?First 400 chars: [^\n]*", "", text)

        like = "%First 400 chars: %"
        cur.execute("SELECT id, payload_json FROM recordings WHERE payload_json LIKE ?", (like,))
        for row in cur.fetchall():
            try:
                payload = json.loads(row["payload_json"])
            except ValueError:
                continue
            payload["errors"] = [clean(str(e)) for e in payload.get("errors") or []]
            for analysis in payload.get("analyses") or []:
                analysis["error"] = clean(str(analysis.get("error") or ""))
            cur.execute("UPDATE recordings SET payload_json=? WHERE id=?",
                        (json.dumps(payload, ensure_ascii=False), row["id"]))
        for table, column in (("analyses", "error"), ("audit", "detail")):
            cur.execute(f"SELECT rowid AS at, {column} FROM {table} WHERE {column} LIKE ?", (like,))
            for row in cur.fetchall():
                cur.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?",
                            (clean(row[column]), row["at"]))

    def _compact(self) -> None:
        """Rewrite the file without its free pages. Tried again next time if it cannot."""
        try:
            self._conn.execute("PRAGMA temp_store = MEMORY")    # not a readable copy on disk
            self._conn.execute("VACUUM")
            with self.tx() as cur:
                cur.execute("DELETE FROM meta WHERE key='compact_due'")
            self.flush()
        except sqlite3.OperationalError as exc:
            log.warning("could not compact the index yet, will try again: %s", exc)

    def flush(self) -> None:
        """Move what is in the write-ahead log into the database, and empty the log."""
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # ---- where the files are ----------------------------------------------
    def _stored(self, value: str) -> str:
        """A path as this file keeps it: relative to our own folder when it is inside."""
        for base in (self.path.parent, self.path.parent.resolve()):
            try:
                return Path(value).relative_to(base).as_posix()
            except ValueError:
                continue
        return value

    def _located(self, value: str) -> str:
        """A stored path as an absolute one. An absolute path comes back unchanged."""
        if not value or Path(value).is_absolute():
            return value
        return str(self.path.parent / value)

    def _with_paths(self, payload: dict[str, Any], change) -> dict[str, Any]:
        paths = payload.get("artifact_paths")
        if paths:
            payload["artifact_paths"] = {k: change(str(v)) for k, v in paths.items()}
        return payload

    def relocate(self, roots: list[Path]) -> int:
        """
        Point the index at its files under `roots`, and return how many moved.

        For a restore. What the backup recorded is where things were on the
        machine it was made on, which says nothing about where they are now.
        """
        with self.tx() as cur:
            return self._repoint(cur, roots)

    def _repoint(self, cur: sqlite3.Cursor, roots: list[Path]) -> int:
        moved = 0

        def now_at(value: str, recording_id: str) -> str:
            # Split on both separators: the other machine may have been Windows.
            parts = [p for p in re.split(r"[\\/]+", value) if p and not p.endswith(":")]
            for start in range(len(parts) if ".." not in parts else 0):
                tail = parts[start:]
                # Every file this tool stores carries its recording's id, in its
                # name or its folder. Without it a match would be a guess.
                if not any(recording_id in part for part in tail):
                    break
                for root in roots:
                    if root.joinpath(*tail).is_file():
                        return self._stored(str(root.joinpath(*tail)))
            return self._stored(value)

        cur.execute("SELECT recording_id, kind, path FROM artifacts")
        for row in cur.fetchall():
            path = now_at(row["path"], row["recording_id"])
            if path != row["path"]:
                moved += 1
                cur.execute("UPDATE artifacts SET path=? WHERE recording_id=? AND kind=?",
                            (path, row["recording_id"], row["kind"]))
        cur.execute("SELECT id FROM recordings")
        for recording_id in [r["id"] for r in cur.fetchall()]:
            cur.execute("SELECT payload_json FROM recordings WHERE id=?", (recording_id,))
            before = cur.fetchone()["payload_json"]
            try:
                payload = json.loads(before)
            except ValueError:
                continue        # `verify` and `search` already say what they cannot read
            def change(value: str, rid: str = recording_id) -> str:
                return now_at(value, rid)

            after = json.dumps(self._with_paths(payload, change), ensure_ascii=False)
            if after != before:
                cur.execute("UPDATE recordings SET payload_json=? WHERE id=?",
                            (after, recording_id))
        return moved

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        try:
            yield cur
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            cur.close()

    def close(self) -> None:
        self._conn.close()

    # ---- writes -----------------------------------------------------------
    def by_hash(self, content_hash: str) -> dict[str, Any] | None:
        """The id and stage of the recording holding this content, if any."""
        with self.tx() as cur:
            cur.execute("SELECT id, stage FROM recordings WHERE content_hash=?",
                        (content_hash,))
            row = cur.fetchone()
            return dict(row) if row else None

    def record_release(self, content_hash: str, recording_id: str, scope: str) -> None:
        with self.tx() as cur:
            cur.execute(
                """INSERT INTO releases(content_hash,recording_id,scope,at) VALUES (?,?,?,?)
                   ON CONFLICT(content_hash) DO UPDATE SET
                     recording_id=excluded.recording_id, scope=excluded.scope,
                     at=excluded.at""",
                (content_hash, recording_id, scope, datetime.now(UTC).isoformat()),
            )

    def release_scope(self, content_hash: str) -> str | None:
        with self.tx() as cur:
            cur.execute("SELECT scope FROM releases WHERE content_hash=?", (content_hash,))
            row = cur.fetchone()
            return row["scope"] if row else None

    def is_released(self, recording_id: str) -> bool:
        with self.tx() as cur:
            cur.execute("SELECT 1 FROM releases WHERE recording_id=?", (recording_id,))
            return cur.fetchone() is not None

    def clear_release(self, content_hash: str) -> None:
        with self.tx() as cur:
            cur.execute("DELETE FROM releases WHERE content_hash=?", (content_hash,))

    def upsert(self, rec: Recording) -> None:
        # The index is a plain file. A recording whose artifacts are encrypted
        # must not leave its transcript or its extracted quotes sitting here in
        # the clear; the vault copy is the one that keeps the words. Nor may one that
        # is held: nobody has agreed to it, and what it keeps goes with its original.
        encrypted = rec.is_encrypted
        withheld = encrypted or rec.stage is Stage.QUARANTINED
        payload = json.dumps(self._with_paths(rec.to_dict(
            include_transcript=not withheld,
            include_analysis_fields=not withheld,
        ), self._stored), ensure_ascii=False)
        try:
            self._upsert(rec, payload, encrypted)
        except sqlite3.IntegrityError as exc:
            # content_hash is UNIQUE. Two processes -- a `watch` loop and a
            # manual `run`, say -- can both pass the dedupe check for the same
            # file before either writes. The other one won the race and the
            # recording is already indexed; that is a duplicate, not a failure,
            # and it should not be reported to the user as a broken recording.
            log.warning(
                "not indexing %s: another process already recorded this content (%s)",
                rec.source_name, exc,
            )

    def _upsert(self, rec: Recording, payload: str, encrypted: bool) -> None:
        with self.tx() as cur:
            cur.execute(
                """
                INSERT INTO recordings (
                    id, content_hash, source_name, source_path, kind, size_bytes,
                    duration_seconds, recorded_at, ingested_at, stage,
                    governing_profile, sensitivity, consent_status, encrypted,
                    total_cost_usd, payload_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    stage=excluded.stage,
                    duration_seconds=excluded.duration_seconds,
                    recorded_at=excluded.recorded_at,
                    governing_profile=excluded.governing_profile,
                    sensitivity=excluded.sensitivity,
                    consent_status=excluded.consent_status,
                    encrypted=excluded.encrypted,
                    total_cost_usd=excluded.total_cost_usd,
                    payload_json=excluded.payload_json
                """,
                (
                    rec.id,
                    rec.content_hash,
                    rec.source_name,
                    rec.source_path,
                    rec.kind,
                    rec.size_bytes,
                    rec.duration_seconds,
                    rec.recorded_at.isoformat() if rec.recorded_at else None,
                    rec.ingested_at.isoformat(),
                    rec.stage.value,
                    rec.compliance.governing_profile,
                    rec.compliance.governing_sensitivity.value,
                    rec.compliance.consent.value,
                    1 if rec.is_encrypted else 0,
                    rec.total_cost_usd,
                    payload,
                ),
            )
            cur.execute("DELETE FROM routes WHERE recording_id=?", (rec.id,))
            for r in rec.routes:
                cur.execute(
                    "INSERT INTO routes(recording_id,profile_id,confidence) VALUES (?,?,?)",
                    (rec.id, r.profile_id, r.confidence),
                )
            cur.execute("DELETE FROM analyses WHERE recording_id=?", (rec.id,))
            for a in rec.analyses:
                cur.execute(
                    """INSERT INTO analyses(recording_id,profile_id,
                       requires_human_attention,llm_model,cost_usd,fields_json,error)
                       VALUES (?,?,?,?,?,?,?)""",
                    (
                        rec.id,
                        a.profile_id,
                        1 if a.requires_human_attention else 0,
                        a.llm_model,
                        a.cost_usd,
                        json.dumps({} if encrypted else a.fields, ensure_ascii=False),
                        a.error or None,
                    ),
                )

    def set_artifact_paths(self, recording_id: str, paths: dict[str, str]) -> None:
        """Change where a recording's files are, and nothing else about it."""
        payload = self.load(recording_id)
        if payload is None:
            return
        payload["artifact_paths"] = paths
        self._store_payload(recording_id, payload)

    def set_recorded_at(self, recording_id: str, when: datetime, source: str) -> None:
        """Change when a recording was made, and say where that came from."""
        payload = self.load(recording_id) or {}
        payload.update(recorded_at=when.isoformat(), date_source=source)
        self._store_payload(recording_id, payload)
        with self.tx() as cur:
            cur.execute("UPDATE recordings SET recorded_at=? WHERE id=?",
                        (when.isoformat(), recording_id))

    def _store_payload(self, recording_id: str, payload: dict[str, Any]) -> None:
        body = json.dumps(self._with_paths(payload, self._stored), ensure_ascii=False)
        with self.tx() as cur:
            cur.execute("UPDATE recordings SET payload_json=? WHERE id=?", (body, recording_id))

    def expire(self, recording_id: str, kind: str) -> None:
        """
        Forget one kind of artifact, and whatever the index copied out of it.

        An unencrypted recording keeps its words in this file too, so deleting
        only the transcript left the whole conversation here and searchable.
        For a held recording the original is all there ever was, and the words
        read from it go with it.
        """
        payload = self.load(recording_id)
        if payload is not None:
            (payload.get("artifact_paths") or {}).pop(kind, None)
            held = payload.get("stage") == "quarantined"
            if held or kind == "transcript":
                _drop_transcript(payload)
            if held or kind == "analysis":
                _drop_analyses(payload)
                with self.tx() as cur:
                    cur.execute("UPDATE analyses SET fields_json='{}', error=NULL "
                                "WHERE recording_id=?", (recording_id,))
            self._store_payload(recording_id, payload)
        self.drop_artifact(recording_id, kind)
        self.flush()

    def swept_but_kept(self) -> list[dict[str, Any]]:
        """
        Files that were swept while the index kept the rest: id, stage, kind, path.

        The path is still listed, there is no artifact row, and nothing is on
        disk. Only a sweep by an earlier version leaves that.
        """
        with self.tx() as cur:
            cur.execute(
                "SELECT r.id, r.stage, j.key kind, j.value path FROM recordings r, "
                "json_each(CASE WHEN json_valid(r.payload_json) THEN r.payload_json "
                "ELSE '{}' END, '$.artifact_paths') j "
                "WHERE NOT EXISTS (SELECT 1 FROM artifacts a "
                "WHERE a.recording_id = r.id AND a.kind = j.key) ORDER BY r.id, j.key"
            )
            return [r for r in self._artifacts(cur) if not Path(r["path"]).exists()]

    def record_artifact(self, recording_id: str, kind: str, path: str,
                        encrypted: bool, expires_at: datetime | None) -> None:
        with self.tx() as cur:
            cur.execute(
                """INSERT INTO artifacts(recording_id,kind,path,encrypted,created_at,expires_at)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(recording_id,kind) DO UPDATE SET
                     path=excluded.path, encrypted=excluded.encrypted,
                     expires_at=excluded.expires_at""",
                (
                    recording_id,
                    kind,
                    self._stored(path),
                    1 if encrypted else 0,
                    datetime.now(UTC).isoformat(),
                    expires_at.isoformat() if expires_at else None,
                ),
            )

    def record_spend(self, source: str, cost_usd: float, provider: str = "",
                     model: str = "") -> None:
        """
        Note money spent outside the pipeline.

        A zero is still recorded. A local model costs nothing and a row saying so
        is how you tell "this ran locally" apart from "this never ran", which is
        the same reasoning as the unpriced-provider warning in ADR-014.
        """
        with self.tx() as cur:
            cur.execute(
                "INSERT INTO spend(at,source,provider,model,cost_usd) VALUES (?,?,?,?,?)",
                (datetime.now(UTC).isoformat(), source, provider, model,
                 float(cost_usd or 0.0)),
            )

    def audit(self, action: str, detail: str = "", recording_id: str | None = None,
              actor: str = "pipeline") -> None:
        with self.tx() as cur:
            cur.execute(
                "INSERT INTO audit(at,recording_id,action,detail,actor) VALUES (?,?,?,?,?)",
                (datetime.now(UTC).isoformat(), recording_id, action, detail, actor),
            )

    # ---- reads ------------------------------------------------------------
    def load(self, recording_id: str) -> dict[str, Any] | None:
        with self.tx() as cur:
            cur.execute("SELECT payload_json FROM recordings WHERE id=?", (recording_id,))
            row = cur.fetchone()
            return self._with_paths(json.loads(row["payload_json"]), self._located) if row else None

    @staticmethod
    def _matching(profile_id: str | None, since_days: int | None, until: datetime | None,
                  stage: str | None, search: str | None) -> tuple[list[str], list[Any]]:
        """The FROM and WHERE that `query` and `count_recordings` share."""
        sql = ["FROM recordings r"]
        params: list[Any] = []
        if profile_id:
            sql.append("JOIN routes rt ON rt.recording_id = r.id")
        sql.append("WHERE 1=1")
        if profile_id:
            sql.append("AND rt.profile_id = ?")
            params.append(profile_id)
        if since_days is not None:
            cutoff = (datetime.now(UTC) - timedelta(days=since_days)).isoformat()
            sql.append("AND COALESCE(r.recorded_at, r.ingested_at) >= ?")
            params.append(cutoff)
        if until is not None:
            sql.append("AND COALESCE(r.recorded_at, r.ingested_at) <= ?")
            params.append(until.isoformat())
        if stage:
            sql.append("AND r.stage = ?")
            params.append(stage)
        if search:
            # Escape LIKE's own wildcards. Without this, searching for a
            # filename containing "_" matches any character and "%" matches
            # everything, so the results quietly include things you did not ask
            # for -- and "100%.mp3" matches every file you own.
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql.append("AND r.source_name LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")
        return sql, params

    def query(self, profile_id: str | None = None, since_days: int | None = None,
              until: datetime | None = None, stage: str | None = None,
              search: str | None = None, limit: int = 200,
              offset: int = 0) -> list[dict[str, Any]]:
        matching, params = self._matching(profile_id, since_days, until, stage, search)
        sql = [
            "SELECT DISTINCT r.id, r.source_name, r.recorded_at, r.ingested_at,",
            "       r.duration_seconds, r.stage, r.governing_profile, r.sensitivity,",
            "       r.consent_status, r.encrypted, r.total_cost_usd, r.payload_json",
            *matching,
            # The id settles ties, or a page boundary could show one twice.
            "ORDER BY COALESCE(r.recorded_at, r.ingested_at) DESC, r.id LIMIT ? OFFSET ?",
        ]
        params += [limit, offset]

        with self.tx() as cur:
            cur.execute(" ".join(sql), params)
            rows = [dict(r) for r in cur.fetchall()]
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except ValueError:
                continue        # the caller says so; it has to parse this too
            row["payload_json"] = json.dumps(self._with_paths(payload, self._located),
                                             ensure_ascii=False)
        return rows

    def row(self, recording_id: str) -> dict[str, Any] | None:
        """One recording, in the shape `query` returns."""
        payload = self.load(recording_id)
        if payload is None:
            return None
        with self.tx() as cur:
            cur.execute("SELECT * FROM recordings WHERE id=?", (recording_id,))
            return {**dict(cur.fetchone()), "payload_json": json.dumps(payload,
                                                                       ensure_ascii=False)}

    def audit_log(self, recording_id: str | None = None, action: str | None = None,
                  actor: str | None = None, since_days: int | None = None,
                  limit: int = 100) -> list[dict[str, Any]]:
        """Newest first. Filters compose; all of them are optional."""
        sql = ["SELECT at, recording_id, action, detail, actor FROM audit WHERE 1=1"]
        params: list[Any] = []
        if recording_id:
            sql.append("AND recording_id = ?")
            params.append(recording_id)
        if action:
            sql.append("AND action = ?")
            params.append(action)
        if actor:
            sql.append("AND actor = ?")
            params.append(actor)
        if since_days is not None:
            cutoff = (datetime.now(UTC) - timedelta(days=since_days)).isoformat()
            sql.append("AND at >= ?")
            params.append(cutoff)
        sql.append("ORDER BY at DESC, id DESC LIMIT ?")
        params.append(limit)

        with self.tx() as cur:
            cur.execute(" ".join(sql), params)
            return [dict(r) for r in cur.fetchall()]

    def expired_artifacts(self, now: datetime | None = None) -> list[dict[str, Any]]:
        now = now or datetime.now(UTC)
        with self.tx() as cur:
            cur.execute(
                "SELECT a.*, r.stage FROM artifacts a JOIN recordings r ON r.id = a.recording_id "
                "WHERE a.expires_at IS NOT NULL AND a.expires_at <= ? "
                "ORDER BY a.recording_id, a.kind",
                (now.isoformat(),),
            )
            return self._artifacts(cur)

    def _artifacts(self, cur: sqlite3.Cursor) -> list[dict[str, Any]]:
        return [{**dict(r), "path": self._located(r["path"])} for r in cur.fetchall()]

    def count_recordings(self, profile_id: str | None = None, since_days: int | None = None,
                         stage: str | None = None, search: str | None = None) -> int:
        """How many rows a query would match, before any limit is applied."""
        matching, params = self._matching(profile_id, since_days, None, stage, search)
        with self.tx() as cur:
            cur.execute(" ".join(["SELECT COUNT(DISTINCT r.id) c", *matching]), params)
            return int(cur.fetchone()["c"])

    def count_audit_before(self, cutoff: datetime) -> int:
        with self.tx() as cur:
            cur.execute("SELECT COUNT(*) c FROM audit WHERE at < ?", (cutoff.isoformat(),))
            return int(cur.fetchone()["c"])

    def delete_audit_before(self, cutoff: datetime | None) -> int:
        """Trim the audit trail. Refuses an open-ended cutoff."""
        if cutoff is None:
            return 0
        with self.tx() as cur:
            cur.execute("DELETE FROM audit WHERE at < ?", (cutoff.isoformat(),))
            return cur.rowcount

    def all_artifacts(self) -> list[dict[str, Any]]:
        with self.tx() as cur:
            cur.execute("SELECT * FROM artifacts ORDER BY recording_id, kind")
            return self._artifacts(cur)

    def artifacts_for(self, recording_id: str) -> list[dict[str, Any]]:
        with self.tx() as cur:
            cur.execute("SELECT * FROM artifacts WHERE recording_id=? ORDER BY kind",
                        (recording_id,))
            return self._artifacts(cur)

    def delete_recording(self, recording_id: str) -> None:
        """
        Remove a recording and everything the index knows about it.

        The audit rows are left alone on purpose. They carry no foreign key, so
        they survive, and they should: "this recording was deleted, by a human,
        at this time" is exactly the kind of thing an audit trail exists to
        record. A trail that forgets deletions is not a trail.
        """
        with self.tx() as cur:
            # A release is somebody's word about THIS recording. It goes too, so
            # the same file arriving again later is judged afresh.
            cur.execute(
                "DELETE FROM releases WHERE recording_id=? OR content_hash IN "
                "(SELECT content_hash FROM recordings WHERE id=?)",
                (recording_id, recording_id),
            )
            cur.execute("DELETE FROM recordings WHERE id=?", (recording_id,))
        self.flush()

    def failed_analyses(self) -> list[str]:
        """Finished recordings with at least one profile's analysis in error."""
        with self.tx() as cur:
            cur.execute(
                "SELECT DISTINCT r.id, r.ingested_at FROM recordings r "
                "JOIN analyses a ON a.recording_id = r.id "
                "WHERE r.stage = 'complete' AND a.error IS NOT NULL "
                "ORDER BY r.ingested_at"
            )
            return [r["id"] for r in cur.fetchall()]

    def drop_artifact(self, recording_id: str, kind: str) -> None:
        with self.tx() as cur:
            cur.execute(
                "DELETE FROM artifacts WHERE recording_id=? AND kind=?", (recording_id, kind)
            )

    def stats(self) -> dict[str, Any]:
        with self.tx() as cur:
            cur.execute("SELECT COUNT(*) c, COALESCE(SUM(duration_seconds),0) d, "
                        "COALESCE(SUM(total_cost_usd),0) k FROM recordings")
            row = cur.fetchone()
            cur.execute("SELECT profile_id, COUNT(*) c FROM routes GROUP BY profile_id")
            by_profile = {r["profile_id"]: r["c"] for r in cur.fetchall()}
            cur.execute("SELECT stage, COUNT(*) c FROM recordings GROUP BY stage")
            by_stage = {r["stage"]: r["c"] for r in cur.fetchall()}
            cur.execute("SELECT source, COALESCE(SUM(cost_usd),0) k, COUNT(*) c "
                        "FROM spend GROUP BY source")
            other = {r["source"]: {"cost_usd": round(r["k"], 4), "calls": r["c"]}
                     for r in cur.fetchall()}
        other_cost = sum(v["cost_usd"] for v in other.values())
        return {
            "recordings": row["c"],
            "audio_hours": round(row["d"] / 3600.0, 2),
            "pipeline_cost_usd": round(row["k"], 4),
            "other_cost_usd": round(other_cost, 4),
            "total_cost_usd": round(row["k"] + other_cost, 4),
            "by_source": other,
            "by_profile": by_profile,
            "by_stage": by_stage,
        }
