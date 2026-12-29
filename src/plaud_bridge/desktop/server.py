"""
The window, served to a browser.

The packaged app has no native GUI toolkit in it. Instead it starts this tiny
server on this computer and opens the person's own browser at it, which
reuses the one thing the tool already renders beautifully -- the HTML digest --
and keeps the whole front end inspectable text rather than a compiled widget.

Three deliberate safety choices, because "a local web server" is a phrase that
should make anyone handling private recordings nervous:

  - It binds to 127.0.0.1, where no other machine can reach it, unless this launch
    asked for phone mode. Then it binds 0.0.0.0, which is every network the
    computer is on, and nothing but the token keeps the others out: the page needs
    it as well, and whether a caller is this machine is read from the connection,
    never from anything they send.
  - Every action carries a random token minted at launch and embedded in the
    page. A request without it is refused, so a malicious website you happen to
    have open cannot quietly POST audio to your loopback port and drive the app.
  - The Host header must be present, and loopback or, in phone mode, the address
    the phone was given. That closes the DNS-rebinding trick where a hostile page
    resolves its own domain to 127.0.0.1 to bypass the origin rules.

The server owns no pipeline logic. It is a thin skin over `AppController`, which
is the same engine the CLI and the tests use.
"""

from __future__ import annotations

import ipaddress
import json
import re
import secrets
import socket
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ..digest.html import REPORT_CSP
from ..logging_setup import get
from ..storage import VaultError
from .controller import AppController, Brain, scratch_file

log = get("desktop.server")

# Extensions the picker will accept an upload for. Mirrors the pipeline's own
# ingest lists; anything else is refused before it is written to the inbox.
_ACCEPTED = {
    ".mp3", ".wav", ".m4a", ".m4b", ".flac", ".ogg", ".oga", ".opus", ".aac",
    ".wma", ".amr", ".aiff", ".webm", ".mp4", ".mov", ".txt", ".srt", ".vtt", ".md",
}
_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024   # 2 GiB per file, a generous ceiling
_MAX_BACKUP_BYTES = 1024 * 1024 * 1024 * 1024
_MAX_JSON_BYTES = 1024 * 1024
_LINGER_SECONDS = 5.0     # how long a refused sender may go quiet before we hang up
_PAGE_SIZE = 50


# What Windows answers to in every folder, whatever extension follows.
_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\s*(?:\.|$)", re.I)


def _safe_name(raw: str) -> str:
    """
    A filename that cannot escape the inbox, and that every system can hold.

    Basename only, without what Windows forbids, and without a leading dot,
    which would make it a file the pipeline never looks at. Accents, emoji, and
    curly quotes stay: they are part of the name.
    """
    name = Path(raw.replace("\\", "/")).name
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip().lstrip(".").rstrip(". ")
    if _DEVICE_NAME.match(name):
        name = "_" + name       # AUX.wav is a sound card to Windows, not a file
    stem, dot, extension = name.rpartition(".")
    if not dot:
        return name or "recording"
    # File systems count bytes, usually 255. Leave room for " (2)" and an id.
    stem = (stem.strip() or "recording").encode("utf-8")[:180].decode("utf-8", "ignore")
    return f"{stem}.{extension}"


# Fields that carry a sentence for a person, some of which name a command to run.
_SENTENCES = frozenset({"error", "note", "detail", "lines", "blocked", "reason", "message",
                        "locked"})


def _for_this_install(obj, inside: bool = False):
    """
    The same answer, naming the command this install has.

    The engine's advice says `run.py`. Somebody who unzipped the packaged app has
    no such file; they have plaud-bridge.exe beside the app. Only our own
    sentences are touched, never anything somebody said.
    """
    if isinstance(obj, dict):
        return {k: _for_this_install(v, k in _SENTENCES) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_for_this_install(v, inside) for v in obj]
    if inside and isinstance(obj, str):
        return re.sub(r"(?:python )?\brun\.py\b", "plaud-bridge.exe", obj)
    return obj


def _is_loopback(address: str) -> bool:
    """Whether a peer address, as the socket reports it, is this machine."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


class _Job:
    """The state of one processing run, polled by the page."""

    def __init__(self) -> None:
        self.running = False
        self.lines: list[str] = []
        self.summary: dict | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.lines = []
            self.summary = None
            self.error = None
            return True

    def log(self, message: str) -> None:
        with self._lock:
            self.lines.append(message)

    def finish(self, summary: dict | None, error: str | None) -> None:
        with self._lock:
            self.summary = summary
            self.error = error
            self.running = False

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "lines": list(self.lines),
                "summary": self.summary,
                "error": self.error,
            }


class AppServer:
    """Owns the controller, the launch token, and the current job."""

    def __init__(self, controller: AppController | None = None) -> None:
        self.controller = controller or AppController()
        self.token = secrets.token_urlsafe(24)
        self.job = _Job()
        self._pending_update = None
        self._httpd = None
        # Phone mode: names beyond loopback the Host check may accept, and the
        # URL a phone on the same network opens. Both empty until a launcher
        # explicitly turns phone mode on -- reachable-from-the-network is never
        # a default for a tool holding recordings.
        self._extra_hosts: set[str] = set()
        self.lan_url = ""
        # The page that brought the browser here. See launch._open_browser.
        self.forwarder: Path | None = None
        self.controller.ensure_installed()

    def enable_phone(self, lan_ip: str, port: int) -> str:
        """
        Let this machine's Wi-Fi address reach the app, and say where.

        The token stays mandatory on every request -- phone mode widens WHERE
        the app answers, never WHO it answers. The returned URL carries the
        token, so opening it on the phone is the authentication.
        """
        self._extra_hosts.add(lan_ip)
        self.lan_url = f"http://{lan_ip}:{port}/?token={self.token}"
        return self.lan_url

    # ---- actions the handler calls -------------------------------------
    def preflight(self, brain: Brain) -> list[dict]:
        return [
            {"ok": i.ok, "fatal": i.fatal, "name": i.name, "detail": i.detail}
            for i in self.controller.preflight(brain)
        ]

    def apply_settings(self, passphrase: str | None, groq_key: str | None) -> None:
        """
        Take what was typed. An empty box means "leave it", not "forget it".

        The page cannot show a secret back, so after a reload both boxes are
        empty, and a Save for any other reason used to lock the vault. `lock` is
        how somebody says it on purpose.
        """
        if (passphrase or "").strip():
            self.controller.set_passphrase(passphrase or "")
        if (groq_key or "").strip():
            self.controller.set_groq_key(groq_key or "")

    def lock(self) -> dict:
        if self.job.snapshot()["running"]:
            return {"ok": False, "error": "recordings are being processed, and need the "
                                          "passphrase to be saved. Lock when that has finished."}
        self.controller.lock()
        return {"ok": True, "error": ""}

    def upload_name(self, header: str) -> str:
        """The name a picked file goes in under, or ValueError when it is not wanted."""
        name = _safe_name(unquote(header))
        if Path(name).suffix.lower() not in _ACCEPTED:
            raise ValueError(f"{name}: not a recording or transcript the app accepts")
        return name

    def new_scratch(self) -> Path:
        return scratch_file(self.controller.load_config(Brain.CLOUD))

    def start_processing(self, brain: Brain) -> bool:
        return self._start_job(
            lambda: self.controller.process(brain, progress=self.job.log))

    def start_retry(self, recording_id: str, brain: Brain) -> bool:
        return self._start_job(
            lambda: self.controller.retry(recording_id, brain, progress=self.job.log))

    def start_reanalysis(self, recording_id: str, brain: Brain) -> bool:
        return self._start_job(
            lambda: self.controller.reanalyse(brain, recording_id, progress=self.job.log))

    def _start_job(self, work: Callable[[], dict]) -> bool:
        """One at a time, whichever kind: they all write to the same archive."""
        if not self.job.start():
            return False

        def worker() -> None:
            try:
                self.job.finish(work(), None)
            except Exception as exc:  # noqa: BLE001 - surface it to the page, never crash the server
                self.job.finish(None, str(exc))

        threading.Thread(target=worker, daemon=True).start()
        return True

    def digest_html(self, include_personal: bool, days: int = 3650) -> str:
        return self.controller.digest_html(days=days, include_personal=include_personal)

    def update_check(self) -> dict:
        """
        Whether a newer release exists. Soft in every failure direction: the
        page renders "no banner" for offline, private-repo-without-token, and
        no-releases alike. `checks_disabled` is reported so the page can say
        nothing at all rather than "up to date" it cannot know.
        """
        from . import update

        if update.checks_disabled():
            return {"available": False, "disabled": True}
        info = update.check_for_update()
        if info is None:
            return {"available": False}
        self._pending_update = info
        return {"available": True, "version": info.version,
                "current": info.current, "notes": info.notes}

    def update_apply(self) -> dict:
        """
        Install the update the person clicked on, then schedule our own exit.

        The verified download and the handoff script are update.apply_update's
        job; this only refuses when there is nothing pending (the page must
        check first -- applying an update the server never offered would let a
        stale click install who-knows-what) and, on success, stops the server a
        beat after the response flushes so the updater script can take over.
        """
        from . import update

        info = getattr(self, "_pending_update", None)
        if info is None:
            return {"applied": False, "error": "no update has been offered; check first"}
        try:
            message = update.apply_update(info, data_dir=self.controller.base_dir)
        except update.UpdateError as exc:
            return {"applied": False, "error": str(exc)}
        threading.Timer(1.5, self._shutdown_for_update).start()
        return {"applied": True, "message": message}

    def _shutdown_for_update(self) -> None:  # pragma: no cover - exercised on Windows
        httpd = getattr(self, "_httpd", None)
        if httpd is not None:
            threading.Thread(target=httpd.shutdown, daemon=True).start()

    # ---- the http layer -------------------------------------------------
    def make_server(self, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # noqa: N802 - silence the default stderr spam
                pass

            # -- guards --
            def _host(self) -> str:
                return (self.headers.get("Host") or "").strip().split(":")[0].lower()

            def _from_this_machine(self) -> bool:
                """
                A loopback connection that also says it is one.

                The peer address is the half that cannot be forged: the Host
                header is whatever the caller typed, so on its own it let any
                device on the Wi-Fi claim to be local. The header still has to
                agree, because a page that rebinds its own domain to 127.0.0.1
                connects from here with somebody else's name.
                """
                return (_is_loopback(self.client_address[0])
                        and self._host() in ("127.0.0.1", "localhost"))

            def _host_allowed(self) -> bool:
                """Loopback always; the LAN address only when phone mode is on."""
                return self._from_this_machine() or self._host() in app._extra_hosts

            def _authed(self) -> bool:
                token = self.headers.get("X-Token") or parse_qs(
                    urlparse(self.path).query
                ).get("token", [""])[0]
                return secrets.compare_digest(token or "", app.token)

            def _send(self, code: int, body: bytes, ctype: str, csp: str = "") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                # This page never wants to be embedded or cached anywhere.
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                # The address holds the session key.
                self.send_header("Referrer-Policy", "no-referrer")
                if csp:
                    self.send_header("Content-Security-Policy", csp)
                self.end_headers()
                self.wfile.write(body)

            def _report(self, html: str) -> None:
                """A page built from what people said. It never runs a script."""
                if getattr(sys, "frozen", False):
                    html = html.replace("run.py open", "plaud-bridge.exe open")
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                           csp=REPORT_CSP)

            def _json(self, code: int, obj) -> None:
                if getattr(sys, "frozen", False):
                    obj = _for_this_install(obj)
                self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

            def _guard(self) -> bool:
                if not self._host_allowed():
                    self._send(403, b"forbidden", "text/plain")
                    return False
                if not self._authed():
                    self._json(403, {"error": "bad or missing token"})
                    return False
                return True

            def _brain(self, raw: str | None) -> Brain:
                return Brain.OFFLINE if (raw or "").lower() == "offline" else Brain.CLOUD

            # -- routes --
            def do_GET(self):  # noqa: N802
                route = urlparse(self.path).path
                if route in ("/", "/index.html"):
                    if not self._host_allowed():
                        self._send(403, b"forbidden", "text/plain")
                        return
                    # The page embeds the token, so WHO gets the page is the
                    # whole game, and the address does not say who: every
                    # account signed in to this computer shares the loopback
                    # one. The link the launcher opens and prints carries the
                    # token, and so does the phone's.
                    if not self._authed():
                        self._send(403, b"Open Plaud Bridge with the link shown in its own window. "
                                        b"This address alone is not enough, because other people "
                                        b"may share this computer.", "text/plain")
                        return
                    if app.forwarder:
                        app.forwarder.unlink(missing_ok=True)
                    self._send(200, _PAGE.replace("__TOKEN__", app.token)
                               .replace("__MAX_UPLOAD__", str(_MAX_UPLOAD_BYTES)).encode("utf-8"),
                               "text/html; charset=utf-8")
                    return
                if route == "/manifest.webmanifest":
                    # What lets a phone's "Add to Home Screen" install this as
                    # an app. Token-guarded like everything else; the page
                    # declares the link with its token attached.
                    if not self._guard():
                        return
                    icon = (
                        "data:image/svg+xml,"
                        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E"
                        "%3Crect width='100' height='100' rx='20' fill='%232b6cb0'/%3E"
                        "%3Cg fill='%23fff'%3E%3Crect x='24' y='38' width='9' height='24' rx='4'/%3E"
                        "%3Crect x='38' y='28' width='9' height='44' rx='4'/%3E"
                        "%3Crect x='52' y='42' width='9' height='16' rx='4'/%3E"
                        "%3Crect x='66' y='32' width='9' height='36' rx='4'/%3E%3C/g%3E%3C/svg%3E"
                    )
                    manifest = {
                        "name": "Plaud Bridge",
                        "short_name": "Plaud",
                        "start_url": f"/?token={app.token}",
                        "display": "standalone",
                        "background_color": "#161618",
                        "theme_color": "#2b6cb0",
                        "icons": [{"src": icon, "sizes": "any", "type": "image/svg+xml"}],
                    }
                    self._send(200, json.dumps(manifest).encode("utf-8"),
                               "application/manifest+json")
                    return
                if not self._guard():
                    return
                if route == "/api/state":
                    brain = self._brain(parse_qs(urlparse(self.path).query).get("brain", [""])[0])
                    from .. import __version__

                    self._json(200, {"preflight": app.preflight(brain),
                                     "vault_new": app.controller.vault_is_new(),
                                     "secrets": app.controller.secrets_set(),
                                     "job": app.job.snapshot(), "version": __version__,
                                     "lan_url": app.lan_url})
                elif route == "/api/status":
                    self._json(200, app.job.snapshot())
                elif route == "/api/digest":
                    q = parse_qs(urlparse(self.path).query)
                    personal = q.get("personal", ["0"])[0] == "1"
                    try:
                        days = max(1, min(int(q.get("days", ["3650"])[0]), 3650))
                    except ValueError:
                        days = 3650
                    try:
                        self._report(app.digest_html(personal, days))
                    except Exception as exc:  # noqa: BLE001
                        self._send(500, f"could not build the digest: {exc}".encode(), "text/plain")
                elif route == "/api/update/check":
                    try:
                        self._json(200, app.update_check())
                    except Exception:  # noqa: BLE001 - a failed check is "no banner"
                        self._json(200, {"available": False})
                elif route == "/api/recordings":
                    q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                    offset = int(q["offset"]) if q.get("offset", "").isdecimal() else 0
                    self._json(200, app.controller.recordings(
                        limit=_PAGE_SIZE, offset=offset, name=q.get("name", "").strip(),
                        profile=q.get("profile", ""), stage=q.get("stage", "")))
                elif route in ("/api/recording", "/api/forget/plan"):
                    rid = parse_qs(urlparse(self.path).query).get("id", [""])[0]
                    if route == "/api/recording":
                        found = app.controller.recording(rid)
                        result = {"ok": found is not None, "recording": found,
                                  "error": "" if found else "that recording is no longer here"}
                    else:
                        result = app.controller.forget_plan(rid)
                    self._json(200 if result["ok"] else 404, result)
                elif route == "/api/retention":
                    self._json(200, app.controller.retention())
                elif route == "/api/backups":
                    self._json(200, {"backups": app.controller.backups()})
                elif route == "/api/models":
                    self._json(200, app.controller.models())
                elif route == "/api/search":
                    q = parse_qs(urlparse(self.path).query).get("q", [""])[0]
                    self._json(200, app.controller.search(q))
                elif route == "/api/followups":
                    q = parse_qs(urlparse(self.path).query)
                    status = q.get("status", ["open"])[0]
                    self._json(200, app.controller.followups(
                        None if status == "all" else status,
                        include_personal=q.get("personal", ["0"])[0] == "1"))
                elif route == "/api/quarantine":
                    self._json(200, {"entries": app.controller.quarantine()})
                elif route == "/api/people":
                    q = parse_qs(urlparse(self.path).query)
                    personal = q.get("personal", ["0"])[0] == "1"
                    self._json(200, app.controller.people(include_personal=personal))
                elif route == "/api/insights":
                    q = parse_qs(urlparse(self.path).query)
                    personal = q.get("personal", ["0"])[0] == "1"
                    try:
                        days = max(1, min(int(q.get("days", ["90"])[0]), 3650))
                    except ValueError:
                        days = 90
                    self._json(200, app.controller.insights(
                        days=days, include_personal=personal))
                elif route == "/api/brief":
                    q = parse_qs(urlparse(self.path).query)
                    personal = q.get("personal", ["0"])[0] == "1"
                    try:
                        days = max(1, min(int(q.get("days", ["7"])[0]), 3650))
                    except ValueError:
                        days = 7
                    brain = self._brain(q.get("brain", [""])[0])
                    try:
                        html = app.controller.brief_html(
                            days=days, include_personal=personal, brain=brain)
                        self._report(html)
                    except Exception as exc:  # noqa: BLE001
                        self._send(500, f"could not build the brief: {exc}".encode(),
                                   "text/plain")
                elif route in ("/api/insights/page", "/api/people/page", "/api/followups/page"):
                    self._chart_page(route, parse_qs(urlparse(self.path).query))
                elif route == "/api/transcript":
                    rid = parse_qs(urlparse(self.path).query).get("id", [""])[0]
                    result = app.controller.transcript(rid)
                    self._json(200 if result["ok"] else 404, result)
                elif route == "/api/media":
                    self._serve_media(
                        parse_qs(urlparse(self.path).query).get("id", [""])[0])
                else:
                    self._json(404, {"error": "no such route"})

            def _chart_page(self, route: str, q: dict) -> None:
                """
                One of the self-contained pages with charts, the same page the
                CLI writes with --format html. A person the roster has never
                heard is a 404 (the engine's own refusal text), anything else
                that fails is a 500 with the reason -- never a blank page.
                """
                from ..people import PeopleError

                personal = q.get("personal", ["0"])[0] == "1"
                try:
                    if route == "/api/insights/page":
                        try:
                            days = max(1, min(int(q.get("days", ["90"])[0]), 3650))
                        except ValueError:
                            days = 90
                        html = app.controller.insights_html(days=days, include_personal=personal)
                    elif route == "/api/people/page":
                        html = app.controller.people_html(
                            include_personal=personal, name=q.get("name", [""])[0].strip())
                    else:
                        status = q.get("status", ["open"])[0]
                        html = app.controller.followups_html(
                            None if status == "all" else status, include_personal=personal)
                except PeopleError as exc:
                    self._send(404, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send(500, f"could not build the page: {exc}".encode(),
                               "text/plain; charset=utf-8")
                    return
                self._report(html)

            def _serve_media(self, recording_id: str) -> None:
                """
                Stream the original audio, honouring Range where honesty allows.

                Plaintext originals get exact byte ranges (scrubbing works);
                encrypted ones always stream whole from the vault, decrypted
                chunk by chunk, never staged on disk. The first chunk is pulled
                BEFORE headers go out, so a locked vault or wrong passphrase
                answers as a clean error instead of a dead connection.
                """
                rng = (self.headers.get("Range") or "").strip()
                start = end = None
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else None
                try:
                    media = app.controller.media_stream(recording_id, start, end)
                except ValueError as exc:
                    self._send(416, str(exc).encode(), "text/plain")
                    return
                if media is None:
                    self._json(404, {"error": (
                        "no original audio is kept for that recording -- "
                        "archiving may be off, or retention removed it")})
                    return

                body = media["iter"]
                try:
                    first = next(body, b"")
                except VaultError as exc:
                    self._json(500, {"error": str(exc)})
                    return

                # An encrypted original has no length that can be trusted until
                # its last chunk has been authenticated, and a response with no
                # length ends when the connection does: a recording cut short by
                # damage looked like one that had finished. Chunked, the end is
                # said out loud, and a body that stops without it is a failure
                # every player reports.
                chunked = media["total"] is None and self.request_version == "HTTP/1.1"
                if chunked:
                    self.protocol_version = "HTTP/1.1"
                self.send_response(206 if media["partial"] else 200)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                self.send_header("Content-Type", media["content_type"])
                self.send_header("Cache-Control", "no-store")
                if media["partial"]:
                    self.send_header(
                        "Content-Range",
                        f"bytes {media['start']}-{media['stop']}/{media['total']}")
                    self.send_header(
                        "Content-Length", str(media["stop"] - media["start"] + 1))
                    self.send_header("Accept-Ranges", "bytes")
                else:
                    if media["total"] is not None:
                        self.send_header("Content-Length", str(media["total"]))
                    # "none" tells the player not to try scrubbing an encrypted
                    # stream it can only ever read forward.
                    self.send_header(
                        "Accept-Ranges", "none" if media["encrypted"] else "bytes")
                self.end_headers()
                def put(data: bytes) -> None:
                    if chunked:
                        data = f"{len(data):X}\r\n".encode() + data + b"\r\n"
                    self.wfile.write(data)

                try:
                    if first:
                        put(first)
                    for chunk in body:
                        if chunk:
                            put(chunk)
                    if chunked:
                        self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    # The player stopped or sought; nothing is on disk and
                    # nothing needs cleaning up.
                    pass
                except VaultError as exc:
                    # Damage found mid-stream. Leaving out the closing chunk is
                    # what makes it visible; a quietly shorter recording is the
                    # one outcome never allowed.
                    log.error("stopped playing %s partway: %s", recording_id, exc)

            def _take(self, out, length: int) -> None:
                """
                Read the request's body, into `out` or nowhere, a piece at a time.

                Read even when the answer is no: a connection closed with part of
                the request still unread reaches the browser as a network error,
                and the reason never does.
                """
                while length > 0:
                    piece = self.rfile.read(min(length, 1 << 20))
                    if not piece:
                        raise ConnectionError("the upload stopped before the end")
                    length -= len(piece)
                    if out is not None:
                        out.write(piece)

            def _too_large(self, length: int) -> None:
                """
                Say no before the body has arrived, and let it finish arriving.

                Answered first, because the length is only a claim and nothing
                may follow it. Read after, for the reason `_take` gives: closing
                on somebody still sending costs them the answer.
                """
                self._json(413, {"error": "file is too large"})
                try:
                    self.connection.shutdown(socket.SHUT_WR)
                    self.connection.settimeout(_LINGER_SECONDS)
                    self._take(None, length)
                except OSError:
                    pass        # they stopped sending, which is all this waits for

            def _received(self, length: int) -> Path:
                """The body, as a file in the work folder. The caller moves or deletes it."""
                tmp = app.new_scratch()
                try:
                    with open(tmp, "wb") as out:
                        self._take(out, length)
                except OSError:
                    tmp.unlink(missing_ok=True)
                    raise
                return tmp

            def _change(self, route: str, data: dict[str, str]) -> dict:
                """
                The ones that change or delete what is stored.

                A delete carries the word somebody typed to confirm it, checked
                here as well as in the page.
                """
                rid = data.get("id", "")
                if route == "/api/recordings/date":
                    return app.controller.set_date(rid, data.get("day", ""))
                if route == "/api/models":
                    return app.controller.choose_models(
                        data.get("model", ""), data.get("whisper", ""))
                if route == "/api/restore":
                    return app.controller.restore_named(
                        data.get("name", ""), replace=data.get("confirm") == "REPLACE")
                word = "FORGET" if route == "/api/forget" else "DELETE"
                if data.get("confirm") != word:
                    return {"ok": False, "error": f"not confirmed. Type {word} to go ahead."}
                if route == "/api/forget":
                    return app.controller.forget(rid)
                return app.controller.sweep(data.get("seen", ""))

            def _upload(self, length: int) -> None:
                try:
                    name = app.upload_name(self.headers.get("X-Filename", ""))
                except ValueError as exc:
                    self._take(None, length)
                    self._json(400, {"error": str(exc)})
                    return
                try:
                    modified = float(self.headers.get("X-Modified") or "") / 1000
                except ValueError:
                    modified = None
                self._json(200, app.controller.take_in(name, self._received(length), modified))

            def _restore_upload(self, length: int) -> None:
                tmp = self._received(length)
                try:
                    result = app.controller.restore(
                        tmp, replace=self.headers.get("X-Replace") == "REPLACE")
                finally:
                    tmp.unlink(missing_ok=True)
                self._json(200 if result["ok"] else 400, result)

            def do_POST(self):  # noqa: N802
                if not self._guard():
                    return
                route = urlparse(self.path).path
                length = int(self.headers.get("Content-Length") or 0)
                most = {"/api/upload": _MAX_UPLOAD_BYTES,
                        "/api/restore/file": _MAX_BACKUP_BYTES}.get(route, _MAX_JSON_BYTES)
                if length > most:
                    self._too_large(length)
                    return
                if route in ("/api/upload", "/api/restore/file"):
                    try:
                        (self._upload if route == "/api/upload" else self._restore_upload)(length)
                    except OSError as exc:
                        self._json(500, {"error": f"it could not be saved: {exc}"})
                    return
                body = self.rfile.read(length) if length else b""

                if route == "/api/settings":
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        self._json(400, {"error": "bad json"})
                        return
                    again = data.get("passphrase_again")
                    if again is not None and again != data.get("passphrase"):
                        self._json(400, {"error": "the two passphrases are not the same. "
                                                  "Nothing was saved."})
                        return
                    app.apply_settings(data.get("passphrase"), data.get("groq_key"))
                    self._json(200, {"preflight": app.preflight(self._brain(data.get("brain")))})
                elif route == "/api/lock":
                    result = app.lock()
                    self._json(200 if result["ok"] else 409, result)
                elif route in ("/api/recordings/date", "/api/forget", "/api/retention/run",
                               "/api/restore", "/api/models"):
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        self._json(400, {"error": "bad json"})
                        return
                    result = self._change(route, {k: str(v) for k, v in data.items()})
                    self._json(200 if result["ok"] else 400, result)
                elif route in ("/api/process", "/api/retry", "/api/reanalyse"):
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        data = {}
                    brain, rid = self._brain(data.get("brain")), str(data.get("id") or "")
                    if route == "/api/process":
                        started = app.start_processing(brain)
                    elif route == "/api/retry":
                        started = app.start_retry(rid, brain)
                    else:
                        started = app.start_reanalysis(rid, brain)
                    self._json(200 if started else 409,
                               {"started": started, "error": None if started else "already running"})
                elif route == "/api/update/apply":
                    result = app.update_apply()
                    self._json(200 if result.get("applied") else 400, result)
                elif route == "/api/ask":
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        self._json(400, {"error": "bad json"})
                        return
                    question = str(data.get("question") or "").strip()
                    if not question:
                        self._json(400, {"error": "ask something first"})
                        return
                    # Answering can take a while (retrieval + a model call), but
                    # it is a read: safe to run on the request thread, and the
                    # page shows its own "thinking" state meanwhile.
                    self._json(200, app.controller.ask(
                        question, self._brain(data.get("brain")),
                        include_personal=bool(data.get("personal")),
                    ))
                elif route == "/api/followups/mark":
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        self._json(400, {"error": "bad json"})
                        return
                    result = app.controller.followup_mark(
                        str(data.get("id") or ""), str(data.get("status") or ""))
                    self._json(200 if result["ok"] else 400, result)
                elif route == "/api/quarantine/act":
                    try:
                        data = json.loads(body or b"{}")
                    except ValueError:
                        self._json(400, {"error": "bad json"})
                        return
                    rid = str(data.get("id") or "")
                    action = str(data.get("action") or "")
                    if action == "release":
                        result = app.controller.quarantine_release(
                            rid, str(data.get("confirm") or ""))
                    elif action == "words":
                        result = app.controller.quarantine_words(rid)
                    elif action == "forget":
                        result = app.controller.quarantine_forget(rid)
                    else:
                        result = {"ok": False, "error": "unknown action"}
                    self._json(200 if result["ok"] else 400, result)
                elif route == "/api/backup":
                    result = app.controller.backup()
                    self._json(200 if result["ok"] else 400, result)
                elif route == "/api/demo":
                    # Write the samples, then start the ordinary run over them
                    # -- no special processing path, so what a person explores
                    # is the real pipeline's own output.
                    try:
                        result = app.controller.install_samples()
                    except Exception as exc:  # noqa: BLE001
                        self._json(400, {"ok": False, "error": str(exc)})
                        return
                    result["started"] = app.start_processing(Brain.CLOUD)
                    self._json(200, result)
                else:
                    self._json(404, {"error": "no such route"})

        httpd = ThreadingHTTPServer((host, port), Handler)
        # The apply step needs a handle to stop the server once the updater
        # script is spawned; stashing it here keeps make_server's contract
        # (build and return, never serve) unchanged.
        self._httpd = httpd
        return httpd


# A RAW string, and load-bearing: the JS below contains "\n" inside string
# literals, and a cooked Python string would bake real newlines into them --
# an unterminated-literal SyntaxError that kills the whole script in the
# browser while every server-side test still passes. test_desktop_phase2's
# node --check guard exists so that can never come back quietly.
_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plaud Bridge</title>
<meta name="theme-color" content="#2b6cb0">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<style>
  :root { color-scheme: light dark; --bg:#fff; --fg:#1c1c1e; --muted:#6b6b70;
    --line:#e3e3e8; --accent:#2b6cb0; --ok:#1a7f37; --bad:#c0392b; --warn:#8a5a12; --card:#f7f7f9;
    --on:#fff; }
  @media (prefers-color-scheme: dark) { :root { --bg:#161618; --fg:#ececef;
    --muted:#9a9aa2; --line:#2c2c30; --accent:#6aa9e9; --ok:#4ac26b; --bad:#e57373; --warn:#d9a441; --card:#1e1e21;
    --on:#121214; } }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;
    background:var(--bg); color:var(--fg); }
  .wrap { max-width:860px; margin:0 auto; padding:20px 18px 60px; }
  h1 { font-size:1.4rem; margin:.2rem 0 .1rem; }
  p.sub { color:var(--muted); margin:.1rem 0 1rem; }
  .tabs { display:flex; gap:4px; flex-wrap:wrap; border-bottom:1px solid var(--line);
    margin:0 0 14px; position:sticky; top:0; background:var(--bg); padding-top:6px; z-index:5; }
  .tabs button { border:none; background:none; font-weight:600; color:var(--muted);
    padding:9px 13px; border-radius:9px 9px 0 0; border-bottom:2px solid transparent; }
  .tabs button.sel { color:var(--fg); border-bottom-color:var(--accent); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px;
    padding:16px 18px; margin:14px 0; overflow-x:auto; }
  label, h2 { display:block; font-weight:600; margin:.6rem 0 .3rem; }
  h2 { font-size:1rem; line-height:1.5; }
  label.plain { margin:0; font-weight:400; }
  :focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
  input[type=text], input[type=password], input[type=date], textarea, select {
    width:100%; padding:9px 11px; font-size:15px; font-family:inherit;
    border:1px solid var(--line); border-radius:8px; background:var(--bg); color:var(--fg); }
  textarea { resize:vertical; min-height:64px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  .brain { display:flex; gap:8px; } .brain button { flex:1; }
  button { font:inherit; font-weight:600; padding:9px 15px; border-radius:9px;
    border:1px solid var(--line); background:var(--bg); color:var(--fg); cursor:pointer; }
  button.primary { background:var(--accent); color:var(--on); border-color:transparent; }
  button.link { border:none; background:none; padding:0; text-align:left; font-weight:600;
    color:var(--accent); text-decoration:underline; text-underline-offset:2px; }
  button.line { display:block; width:100%; text-align:left; font-weight:400; border:none;
    border-left:3px solid var(--accent); border-radius:0; background:none; }
  button.small { padding:4px 10px; font-size:.85rem; }
  button.danger { color:var(--bad); }
  button.sel { outline:2px solid var(--accent); }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .check { display:flex; gap:8px; padding:4px 0; }
  .dot { width:10px; height:10px; border-radius:50%; margin-top:6px; flex:none; }
  .dot.ok{background:var(--ok)} .dot.bad{background:var(--bad)} .dot.warn{background:var(--warn)}
  .name{font-weight:600} .detail{color:var(--muted); font-size:.9rem}
  #log { white-space:pre-wrap; font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;
    background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:10px;
    max-height:220px; overflow:auto; margin-top:10px; }
  .files { color:var(--muted); font-size:.9rem; margin-top:8px; }
  small { color:var(--muted); }
  table.list { width:100%; border-collapse:collapse; font-size:.92rem; }
  table.list th { text-align:left; color:var(--muted); font-weight:600;
    border-bottom:1px solid var(--line); padding:6px 8px; }
  table.list td { padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  .badge { display:inline-block; font-size:.75rem; font-weight:700; padding:1px 8px;
    border-radius:99px; border:1px solid var(--line); color:var(--muted); }
  .badge.refusal, .badge.failed { color:var(--on); background:var(--bad); border-color:transparent; }
  .badge.possible-objection { color:var(--on); background:var(--bad); border-color:transparent; }
  .said { white-space:pre-wrap; overflow-wrap:anywhere; font:inherit; margin:.5rem 0; scroll-margin-top:5rem; }
  /* On a phone the held list stacks, so that no word of what was said is off the edge. */
  @media (max-width:640px) {
    #heldlist table, #heldlist tbody, #heldlist tr:not([hidden]), #heldlist td { display:block; }
    #heldlist tr:first-child { display:none; }
    #heldlist td { border:0; padding:3px 0; }
    #heldlist td:last-child { border-bottom:1px solid var(--line); padding-bottom:9px; }
    .said { scroll-margin-top:11rem; }
  }
  .badge.no-announcement, .badge.read-first { color:var(--on); background:var(--warn); border-color:transparent; }
  .badge.static-gate { color:var(--on); background:var(--warn); border-color:transparent; }
  .badge.personal { color:#fff; background:#9f3a6d; border-color:transparent; }
  .badge.verified { color:var(--on); background:var(--ok); border-color:transparent; }
  tr.click { cursor:pointer; } tr.click:hover td { background:var(--card); }
  .statgrid { display:flex; gap:10px; flex-wrap:wrap; align-items:stretch; }
  .statgrid .card { flex:1; min-width:230px; margin:0; }
  #momentlines .hit.now { background:var(--card); }
  .hit { border-left:3px solid var(--accent); padding:6px 10px; margin:8px 0; }
  .hit .meta { color:var(--muted); font-size:.85rem; }
  .cite { border-left:3px solid var(--ok); padding:4px 10px; margin:6px 0; font-size:.92rem; }
  ul.results { list-style:none; padding:0; margin:10px 0 0; }
  ul.results li { padding:3px 0; }
  fieldset { border:1px solid var(--line); border-radius:9px; padding:8px 12px; margin:.6rem 0; }
  legend { font-weight:600; padding:0 4px; }
  .empty { color:var(--muted); padding:14px 4px; }
  .notice { border-left:3px solid var(--warn); padding:6px 10px; margin:8px 0; color:var(--muted); }
  #askanswer { white-space:pre-wrap; }
  .footer { color:var(--muted); font-size:.85rem; margin-top:20px; }
</style></head>
<body><div class="wrap">
  <h1>Plaud Bridge</h1>
  <p class="sub">Your recordings, digested. Nothing private leaves this computer.</p>

  <div class="card" id="updatebar" style="display:none">
    <div class="row">
      <div style="flex:1">
        <span class="name" id="updatetitle">Update available</span>
        <div class="detail" id="updatenotes"></div>
      </div>
      <button class="primary" id="updatebtn" onclick="applyUpdate()">Update now</button>
    </div>
    <div class="detail" id="updatemsg" role="status"></div>
  </div>

  <div class="tabs" id="tabs" role="tablist" aria-label="Sections">
    <button id="tabbtn-home" data-tab="home" class="sel" role="tab" aria-selected="true" aria-controls="tab-home" onclick="showTab('home')">Process</button>
    <button id="tabbtn-library" data-tab="library" role="tab" aria-selected="false" aria-controls="tab-library" tabindex="-1" onclick="showTab('library')">Library</button>
    <button id="tabbtn-brief" data-tab="brief" role="tab" aria-selected="false" aria-controls="tab-brief" tabindex="-1" onclick="showTab('brief')">Brief</button>
    <button id="tabbtn-people" data-tab="people" role="tab" aria-selected="false" aria-controls="tab-people" tabindex="-1" onclick="showTab('people')">People</button>
    <button id="tabbtn-insights" data-tab="insights" role="tab" aria-selected="false" aria-controls="tab-insights" tabindex="-1" onclick="showTab('insights')">Insights</button>
    <button id="tabbtn-search" data-tab="search" role="tab" aria-selected="false" aria-controls="tab-search" tabindex="-1" onclick="showTab('search')">Search</button>
    <button id="tabbtn-ask" data-tab="ask" role="tab" aria-selected="false" aria-controls="tab-ask" tabindex="-1" onclick="showTab('ask')">Ask</button>
    <button id="tabbtn-followups" data-tab="followups" role="tab" aria-selected="false" aria-controls="tab-followups" tabindex="-1" onclick="showTab('followups')">Follow-ups</button>
    <button id="tabbtn-held" data-tab="held" role="tab" aria-selected="false" aria-controls="tab-held" tabindex="-1" onclick="showTab('held')">Held</button>
    <button id="tabbtn-tools" data-tab="tools" role="tab" aria-selected="false" aria-controls="tab-tools" tabindex="-1" onclick="showTab('tools')">Tools</button>
  </div>

  <!-- ============ Process ============ -->
  <div id="tab-home" role="tabpanel" aria-labelledby="tabbtn-home">
    <div class="card">
      <h2>1 &middot; Set up</h2>
      <label for="pass">Your passphrase <small>(encrypts private recordings &mdash; there is no recovery)</small></label>
      <input id="pass" type="password" placeholder="at least 16 characters" autocomplete="off">
      <div id="passagainwrap" hidden>
        <label for="passagain">Type it again <small>(first time only: a typo here cannot be undone later)</small></label>
        <input id="passagain" type="password" autocomplete="off">
      </div>
      <label class="plain"><input type="checkbox" id="passshow" onchange="showPass()"> show what I typed</label>
      <h2 id="brainlabel">Analysis brain</h2>
      <div class="brain" role="group" aria-labelledby="brainlabel">
        <button id="b-offline" aria-pressed="false" onclick="setBrain('offline')">Offline &middot; fully private</button>
        <button id="b-cloud" class="sel" aria-pressed="true" onclick="setBrain('cloud')">Free cloud key</button>
      </div>
      <div id="groqwrap">
        <label for="groq">Free Groq key <small>(get one free at groq.com)</small></label>
        <input id="groq" type="password" placeholder="gsk_..." autocomplete="off">
      </div>
      <div class="row" style="margin-top:12px">
        <button onclick="saveSettings()">Save</button>
        <button id="lockbtn" onclick="lockNow()" hidden>Lock</button>
        <span id="saved" class="detail" role="status"></span>
      </div>
      <div class="detail">Both are kept for this session only, and never written down. Lock forgets
        them now. A box left empty changes nothing.</div>
    </div>

    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Local models</h2>
        <button class="small" id="modelsbtn" aria-expanded="false" aria-controls="modelsout" onclick="toggleModels()">Choose for this computer</button>
      </div>
      <div class="detail">Client, family, and spousal recordings are only ever analysed on this
        computer. Which model can do that depends on how much memory it has.</div>
      <div id="modelsout" hidden></div>
      <div id="modelsmsg" class="detail" role="status"></div>
    </div>

    <div class="card">
      <h2>2 &middot; Readiness</h2>
      <div id="checks" aria-live="polite"><span class="detail">checking...</span></div>
    </div>

    <div class="card">
      <h2><label for="files" style="margin:0">3 &middot; Pick your recordings</label></h2>
      <input id="files" type="file" multiple>
      <div class="files" id="filelist"></div>
      <ul class="results" id="uploads" aria-live="polite" aria-label="What happened to each file"></ul>
      <div class="row" style="margin-top:12px">
        <button id="go" class="primary" onclick="run()">Process</button>
        <button id="view" onclick="openDigest()" disabled>Open digest</button>
      </div>
      <div id="log" role="log" aria-live="polite" aria-label="Progress" tabindex="0" style="display:none"></div>
    </div>
    <p><small>Family and spousal recordings are always processed offline and encrypted, whatever is chosen above.</small></p>
  </div>

  <!-- ============ Library ============ -->
  <div id="tab-library" role="tabpanel" aria-labelledby="tabbtn-library" hidden>
    <div class="card">
      <div class="row">
        <label for="digestdays" style="margin:0">Digest window</label>
        <select id="digestdays" style="width:auto">
          <option value="7">Last 7 days</option>
          <option value="30">Last 30 days</option>
          <option value="90">Last 90 days</option>
          <option value="365">Last year</option>
          <option value="3650" selected>Everything</option>
        </select>
        <label class="plain"><input type="checkbox" id="digestpersonal"> include personal</label>
        <button class="primary" onclick="openDigest()">Open digest</button>
      </div>
      <div class="detail" id="personalwarn" style="display:none">
        A digest with personal sections in it is a document worth not leaving on a shared screen.
      </div>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Recordings</h2>
        <button class="small" onclick="loadLibrary()">Refresh</button>
      </div>
      <div class="detail">Open a recording to hear it: the audio (when the original is
      kept) plays right here, with the transcript following along.</div>
      <div class="row" style="margin-top:8px">
        <input id="libname" type="text" aria-label="Filter by file name" placeholder="filter by file name"
               style="flex:1; min-width:160px" oninput="filterLibrary()">
        <select id="libprofile" aria-label="Filter by profile" style="width:auto" onchange="loadLibrary()">
          <option value="">Every profile</option></select>
        <select id="libstage" aria-label="Filter by state" style="width:auto" onchange="loadLibrary()">
          <option value="">Everything</option>
          <option value="complete">Finished</option>
          <option value="quarantined">Held</option>
          <option value="failed">Failed</option>
        </select>
      </div>
      <div id="librarycount" class="detail" role="status" style="margin-top:8px"></div>
      <div id="librarylist" class="empty">loading...</div>
      <button id="librarymore" onclick="moreLibrary()" hidden style="margin-top:10px">Show more</button>
    </div>
    <div class="card" id="moment" role="region" aria-labelledby="momenttitle" style="display:none">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0" id="momenttitle" tabindex="-1">Player</h2>
        <div class="row">
          <button class="small danger" id="momentforget" onclick="forgetMoment()">Delete</button>
          <button class="small" onclick="closeMoment()">Close</button>
        </div>
      </div>
      <div class="row" style="margin-top:6px">
        <span class="detail" id="momentdate"></span>
        <button class="small" id="datebtn" aria-expanded="false" aria-controls="dateedit" onclick="toggleDate()">Correct the date</button>
      </div>
      <div class="row" id="dateedit" hidden style="margin-top:6px">
        <label for="dateday" class="plain">Recorded on</label>
        <input id="dateday" type="date" style="width:auto">
        <button class="small" onclick="saveDate()">Save date</button>
        <span class="detail">How long it is kept, and the age of every promise in it, count from this day.</span>
      </div>
      <audio id="momentaudio" controls aria-label="The original recording" style="width:100%; margin-top:8px"></audio>
      <div class="detail" id="momentnote" role="status"></div>
      <div id="momentlines" style="max-height:340px; overflow:auto; margin-top:8px"></div>
    </div>
  </div>

  <!-- ============ Brief ============ -->
  <div id="tab-brief" role="tabpanel" aria-labelledby="tabbtn-brief" hidden>
    <div class="card">
      <h2>The week in one memo</h2>
      <p class="detail">A synthesis across every recording in the window: what actually
      moved, which promises are aging, who is waiting on you, and what to do next. Every
      quoted receipt is verified verbatim against what the archive holds &mdash; anything a
      model invents is dropped and the drop is counted. With no analysis brain reachable
      the memo still renders from the archive's own numbers, labelled as assembled.</p>
      <div class="row">
        <select id="briefdays" aria-label="Brief window" style="width:auto">
          <option value="7" selected>Last 7 days</option>
          <option value="14">Last 14 days</option>
          <option value="30">Last 30 days</option>
          <option value="90">Last 90 days</option>
        </select>
        <label class="plain"><input type="checkbox" id="briefpersonal"> include personal</label>
        <button class="primary" onclick="openBrief()">Open brief</button>
      </div>
      <div class="detail" id="briefpersonalwarn" style="display:none">
        Personal material forces the memo to build fully offline, and makes it a document
        worth not leaving on a shared screen.
      </div>
    </div>
  </div>

  <!-- ============ People ============ -->
  <div id="tab-people" role="tabpanel" aria-labelledby="tabbtn-people" hidden>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Everyone the archive has heard</h2>
        <div class="row">
          <label class="plain"><input type="checkbox" id="peoplepersonal" onchange="loadPeople()"> include personal</label>
          <button class="small" onclick="openPage('people')">Open with charts</button>
          <button class="small" onclick="loadPeople()">Refresh</button>
        </div>
      </div>
      <p class="detail">A name here is the speaker label as heard &mdash; attribution, not
      verified identity, unless it matches a voice somebody deliberately enrolled.
      Open a person for everything about them.</p>
      <div id="peoplelist" class="empty" aria-live="polite">loading...</div>
    </div>
    <div id="persondetail" tabindex="-1"></div>
  </div>

  <!-- ============ Insights ============ -->
  <div id="tab-insights" role="tabpanel" aria-labelledby="tabbtn-insights" hidden>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">How you actually talk</h2>
        <div class="row">
          <select id="insightsdays" aria-label="Insights window" style="width:auto" onchange="loadInsights()">
            <option value="30">Last 30 days</option>
            <option value="90" selected>Last 90 days</option>
            <option value="365">Last year</option>
            <option value="3650">Everything</option>
          </select>
          <label class="plain"><input type="checkbox" id="insightspersonal" onchange="loadInsights()"> include personal</label>
          <button class="small primary" onclick="openPage('insights')">Open with charts</button>
          <button class="small" onclick="loadInsights()">Refresh</button>
        </div>
      </div>
      <p class="detail">Talk share, pace, question rate, monologues &mdash; plain arithmetic
      over the stored segments, checkable by hand against any transcript. Interruptions are
      approximate by nature: they are timeline overlap, and diarization smears boundaries.</p>
    </div>
    <div id="insightsout" class="empty" aria-live="polite">loading...</div>
  </div>

  <!-- ============ Search ============ -->
  <div id="tab-search" role="tabpanel" aria-labelledby="tabbtn-search" hidden>
    <div class="card">
      <h2><label for="searchq" style="margin:0">Find what was actually said</label></h2>
      <div class="row">
        <input id="searchq" type="text" placeholder="e.g. elimination period" style="flex:1"
               onkeydown="if(event.key==='Enter')doSearch()">
        <button class="primary" onclick="doSearch()">Search</button>
      </div>
      <div id="searchhonesty" class="detail" role="status" style="margin-top:8px"></div>
      <div id="searchout"></div>
    </div>
  </div>

  <!-- ============ Ask ============ -->
  <div id="tab-ask" role="tabpanel" aria-labelledby="tabbtn-ask" hidden>
    <div class="card">
      <h2><label for="askq" style="margin:0">Ask your archive a question</label></h2>
      <textarea id="askq" placeholder="what did I promise the Hendersons about the conversion rider?"></textarea>
      <div class="row" style="margin-top:8px">
        <button class="primary" id="askbtn" onclick="doAsk()">Ask</button>
        <label class="plain"><input type="checkbox" id="askpersonal"> include personal</label>
        <span class="detail" id="askstatus" role="status"></span>
      </div>
      <div id="asknote" class="notice" style="display:none"></div>
      <div id="askanswer" aria-live="polite" style="margin-top:10px"></div>
      <div id="askcites"></div>
    </div>
  </div>

  <!-- ============ Follow-ups ============ -->
  <div id="tab-followups" role="tabpanel" aria-labelledby="tabbtn-followups" hidden>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Commitments, oldest first</h2>
        <div class="row">
          <label class="plain"><input type="checkbox" id="fupersonal" onchange="loadFollowups()"> include personal</label>
          <select id="fustatus" aria-label="Which commitments" style="width:auto" onchange="loadFollowups()">
            <option value="open" selected>Open</option>
            <option value="all">All</option>
          </select>
          <button class="small" onclick="openPage('followups')">Open with charts</button>
          <button class="small" onclick="loadFollowups()">Refresh</button>
        </div>
      </div>
      <div class="detail">Recordings that belong to Father or Husband, even in part, are left out
        unless you include personal.</div>
      <div id="fulist" class="empty" aria-live="polite">loading...</div>
    </div>
  </div>

  <!-- ============ Held (quarantine) ============ -->
  <div id="tab-held" role="tabpanel" aria-labelledby="tabbtn-held" hidden>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Held for review</h2>
        <button class="small" onclick="loadHeld()">Refresh</button>
      </div>
      <p class="detail">The consent gate held these. Releasing one is you affirming, as a person,
      that consent was actually obtained, so you are shown what was said at the start first. The app
      does not know every way to object: read it even where it found nothing. Recordings where
      someone <b>objected</b> cannot be released here at all.</p>
      <div id="heldlist" class="empty" aria-live="polite">loading...</div>
    </div>
  </div>

  <!-- ============ Tools ============ -->
  <div id="tab-tools" role="tabpanel" aria-labelledby="tabbtn-tools" hidden>
    <div class="card">
      <h2>Back up everything</h2>
      <p class="detail">One encrypted file: vault, index, memory, outbox, quarantine, and your tuned
      config. Safe on an external drive or a cloud folder. Restoring needs your passphrase
      &mdash; there is no recovery without it.</p>
      <div class="row">
        <button class="primary" id="backupbtn" onclick="doBackup()">Back up now</button>
        <span class="detail" id="backupout" role="status"></span>
      </div>
    </div>
    <div class="card">
      <h2>Restore a backup</h2>
      <p class="detail">Type the passphrase the backup was made with in the Process tab first. A wrong
      one changes nothing. On an empty archive this simply fills it.</p>
      <label for="restorename">A backup made on this computer</label>
      <select id="restorename"><option value="">None found</option></select>
      <label for="restorefile">Or a backup file from somewhere else</label>
      <input id="restorefile" type="file" accept=".pbb">
      <label class="plain" style="margin-top:8px"><input type="checkbox" id="restorereplace"> replace what is
        here now, settings included</label>
      <div class="row" style="margin-top:8px">
        <button id="restorebtn" onclick="doRestore()">Restore</button>
        <span class="detail" id="restoreout" role="status" style="white-space:pre-wrap"></span>
      </div>
    </div>
    <div class="card">
      <h2>Clear out what has expired</h2>
      <p class="detail">Each profile says how long its originals and transcripts are kept. Nothing is
      deleted until you have seen the list and confirmed it.</p>
      <div class="row">
        <button id="retbtn" onclick="loadRetention()">See what is due</button>
        <span class="detail" id="retmsg" role="status"></span>
      </div>
      <div id="retout"></div>
    </div>
    <div class="card">
      <h2>Use it on your phone</h2>
      <div id="phoneoff" class="detail">Phone mode is off. Start the app with
        <b>--phone</b> (or set PLAUD_BRIDGE_PHONE=1) and this card shows the address to open
        on a phone connected to the same Wi-Fi. Once open, use your browser's
        &ldquo;Add to Home Screen&rdquo; and it installs like an app.</div>
      <div id="phoneon" style="display:none">
        <div class="detail">Open this on your phone (same Wi-Fi), then &ldquo;Add to Home Screen&rdquo;:</div>
        <div class="row" style="margin-top:6px">
          <input id="phoneurl" type="text" aria-label="Address for your phone" readonly style="flex:1">
          <button class="small" onclick="navigator.clipboard&&navigator.clipboard.writeText($('phoneurl').value)">Copy</button>
        </div>
        <div class="detail" style="margin-top:6px">Home network only: the link carries this
        session's key, and traffic on your Wi-Fi is not encrypted. Never use phone mode on
        public Wi-Fi. The address changes each time the app starts.</div>
      </div>
    </div>
    <div class="card">
      <h2>About</h2>
      <div class="detail" id="aboutver">version: ...</div>
      <div class="detail">Updates are offered on this page when a new release exists; nothing
      installs without your click. Set PLAUD_BRIDGE_NO_UPDATE_CHECK=1 to disable checking.</div>
    </div>
  </div>

  <div class="footer">Loopback-only &middot; token-guarded &middot; nothing here can send anything on your behalf.
  <br>Press <b>Ctrl-K</b> for the command palette.</div>
</div>

<div id="palette" role="dialog" aria-modal="true" aria-label="Go to" style="display:none; position:fixed; inset:0; background:rgba(0,0,0,.45); z-index:50"
     onclick="if(event.target===this)closePalette()">
  <div style="max-width:520px; margin:12vh auto 0; background:var(--bg); border:1px solid var(--line);
              border-radius:12px; overflow:hidden">
    <input id="palettein" type="text" placeholder="Go to... (type to filter, Enter to run)"
           role="combobox" aria-label="Go to" aria-expanded="true" aria-controls="paletteout" aria-autocomplete="list"
           style="border:none; border-bottom:1px solid var(--line); border-radius:0; padding:14px 16px"
           oninput="renderPalette()" onkeydown="paletteKey(event)">
    <div id="paletteout" role="listbox" aria-label="Commands" style="max-height:50vh; overflow:auto"></div>
  </div>
</div>
<script>
const TOKEN="__TOKEN__"; let BRAIN="cloud"; let POLL=null; let BLOCKED=false;
const H={"X-Token":TOKEN,"Content-Type":"application/json"};
const $=id=>document.getElementById(id);
/* Quotes too: this text also goes inside attributes. */
function esc(s){const d=document.createElement("div");d.textContent=String(s==null?"":s);
  return d.innerHTML.replace(/"/g,"&quot;").replace(/'/g,"&#39;");}
async function GET(p){return (await fetch(p+(p.includes("?")?"&":"?")+"token="+TOKEN)).json();}
async function POST(p,b){return (await fetch(p,{method:"POST",headers:H,body:JSON.stringify(b||{})})).json();}

/* ---- tabs ---- */
const LOADERS={library:loadLibrary,people:loadPeople,insights:loadInsights,
               followups:loadFollowups,held:loadHeld,tools:loadBackups};
const LOADED={};
const TABS=["home","library","brief","people","insights","search","ask","followups","held","tools"];
function showTab(name){
  for(const b of document.querySelectorAll("#tabs button")){const on=b.dataset.tab===name;
    b.classList.toggle("sel",on); b.setAttribute("aria-selected",on); b.tabIndex=on?0:-1;}
  for(const t of TABS) $("tab-"+t).hidden=(t!==name);
  if(LOADERS[name]&&!LOADED[name]){LOADED[name]=true;LOADERS[name]();}}

$("tabs").addEventListener("keydown",e=>{
  const at=TABS.indexOf(e.target.dataset.tab), last=TABS.length-1;
  const to={ArrowRight:at===last?0:at+1,ArrowLeft:at===0?last:at-1,Home:0,End:last}[e.key];
  if(at<0||to===undefined) return;
  e.preventDefault(); showTab(TABS[to]); $("tabbtn-"+TABS[to]).focus();});

/* ---- opening a recording from anywhere ----
   A button or row with data-open names a recording, and data-at the moment in
   it. One listener, because the id and the timestamp are text from the archive
   and have no business being pasted into an onclick. */
document.addEventListener("click",e=>{
  const own=e.target.closest("button,a,input,select"), row=e.target.closest("[data-open]");
  if(!row||(own&&own!==row&&!own.dataset.open)) return;
  openRecording(row.dataset.open,row.dataset.at);});
function secondsOf(stamp){
  const parts=String(stamp||"").split(":").map(Number);
  return parts.length>1&&parts.every(n=>n>=0)?parts.reduce((a,b)=>a*60+b,0):null;}
function openLink(id,stamp,text){
  return `<button class="link" data-open="${esc(id)}" data-at="${esc(stamp)}">${esc(text)}</button>`;}

/* ---- settings + readiness ---- */
function setBrain(b){BRAIN=b;
  for(const k of ["offline","cloud"]){
    $("b-"+k).classList.toggle("sel",b===k); $("b-"+k).setAttribute("aria-pressed",b===k);}
  $("groqwrap").style.display=b==="cloud"?"block":"none";
  refresh();}
function showPass(){
  for(const id of ["pass","passagain"]) $(id).type=$("passshow").checked?"text":"password";}
/* Only what was typed is sent. The boxes cannot show what is already set, so an
   empty one says nothing about it. */
async function saveSettings(){
  const body={brain:BRAIN}, pass=$("pass").value, key=$("groq").value.trim();
  if(pass.trim()){body.passphrase=pass;
    if(!$("passagainwrap").hidden) body.passphrase_again=$("passagain").value;}
  if(key) body.groq_key=key;
  if(!pass.trim()&&!key){$("saved").textContent="nothing was typed, so nothing changed"; refresh(); return;}
  try{
    const j=await POST("/api/settings",body);
    $("saved").textContent=j.error||"saved";
    if(!j.error){for(const id of ["pass","passagain","groq"]) $(id).value=""; refresh();}
  }catch(e){$("saved").textContent="not saved: the app did not answer";}}
async function lockNow(){
  const j=await POST("/api/lock",{});
  $("saved").textContent=j.ok?"locked: the passphrase and key are forgotten":j.error;
  refresh();}
function renderChecks(items){
  const el=$("checks"); el.innerHTML=""; BLOCKED=false;
  for(const it of items){
    const cls=it.ok?"ok":(it.fatal?"bad":"warn"); if(it.fatal&&!it.ok) BLOCKED=true;
    const d=document.createElement("div"); d.className="check";
    d.innerHTML=`<span class="dot ${cls}" role="img" aria-label="${it.ok?"ready":(it.fatal?"needed":"optional, not ready")}"></span><div><div class="name">${esc(it.name)}</div><div class="detail">${esc(it.detail)}</div></div>`;
    el.appendChild(d);}
  if(!POLL) $("go").disabled=BLOCKED;}
async function refresh(){
  const j=await GET("/api/state?brain="+BRAIN);
  renderChecks(j.preflight);
  $("passagainwrap").hidden=!j.vault_new;
  $("pass").placeholder=j.secrets.passphrase?"already set for this session; type to change it":"at least 16 characters";
  $("groq").placeholder=j.secrets.groq_key?"already set for this session; type to change it":"gsk_...";
  $("lockbtn").hidden=!(j.secrets.passphrase||j.secrets.groq_key);
  if(j.version) $("aboutver").textContent="version: "+j.version;
  if(j.lan_url){$("phoneoff").style.display="none";$("phoneon").style.display="block";
    $("phoneurl").value=j.lan_url;}}

/* ---- local models ---- */
async function toggleModels(){
  const out=$("modelsout"), open=out.hidden;
  out.hidden=!open; $("modelsbtn").setAttribute("aria-expanded",open);
  if(open) await loadModels();}
async function loadModels(){
  const out=$("modelsout"); out.textContent="looking at this computer...";
  const j=await GET("/api/models");
  const other=j.installed.filter(m=>!j.tiers.some(t=>t.model===m));
  const picked=j.tiers.some(t=>t.model===j.model)?j.model:(other.includes(j.model)?j.model:"");
  const line=(value,text,notes)=>`<label class="plain" style="margin:.4rem 0"><input type="radio" name="model" value="${esc(value)}"${
    value===picked?" checked":""}> <b>${esc(text)}</b> <span class="detail">${esc(notes)}</span></label>`;
  let html=`<p class="detail">This computer has ${esc(j.machine)}.${j.small?" That is less than the smallest of these needs, so expect it to be very slow. Recordings are still transcribed, stored, and searchable without it.":""}
    ${j.ollama?"":" Ollama is not running, so what is already downloaded is not known. Get it from ollama.com."}</p>
    <fieldset><legend>Analysis model</legend>`;
  for(const t of j.tiers)
    html+=line(t.model,t.label+": "+t.model,[t.recommended?"recommended here":"",t.fits?"":"too big for this computer",
      t.installed?"already downloaded":t.download_gb+" GB download",
      "needs "+t.ram_gb+" GB of memory, or a graphics card with "+t.vram_gb+" GB"].filter(Boolean).join(", "));
  for(const m of other) html+=line(m,m,"already in Ollama");
  html+=`</fieldset><label for="whisper">Transcription model (Whisper)</label><select id="whisper" style="width:auto">`;
  const sizes=[...new Set(["small","medium","large-v3-turbo","large-v3",j.whisper])];
  for(const w of sizes) html+=`<option value="${esc(w)}"${w===j.whisper?" selected":""}>${esc(w)}</option>`;
  html+=`</select><div class="detail">Larger hears better and runs slower.</div>
    <div class="row" style="margin-top:8px"><button onclick="saveModels()">Use these</button></div>`;
  out.innerHTML=html;
  for(const r of out.querySelectorAll("input[name=model]")) r.addEventListener("change",()=>{
    const t=j.tiers.find(x=>x.model===r.value); if(t) $("whisper").value=t.whisper;});}
async function saveModels(){
  const chosen=document.querySelector("input[name=model]:checked");
  if(!chosen){$("modelsmsg").textContent="pick an analysis model first"; return;}
  const j=await POST("/api/models",{model:chosen.value,whisper:$("whisper").value});
  $("modelsmsg").textContent=j.ok?"Saved. If it is not downloaded yet, run this once in a terminal: ollama pull "+chosen.value:j.error;
  if(j.ok){loadModels(); refresh();}}

/* ---- process ---- */
$("files").addEventListener("change",e=>{
  const names=[...e.target.files].map(f=>f.name).join(", ");
  $("filelist").textContent=names?("selected: "+names):"";});
function showUploads(results){
  $("uploads").innerHTML=results.map(r=>`<li><span class="badge${r.error?" failed":""}">${
    r.error?"not taken":(r.saved?"taken":"skipped")}</span> ${esc(r.name)} <span class="detail">${esc(r.error||r.note||"")}</span></li>`).join("");}
async function uploadOne(f){
  if(f.size>__MAX_UPLOAD__) return {name:f.name,error:"larger than 2 GB, the most the app takes at once"};
  try{
    /* Encoded, because a header can only carry plain letters and a phone's
       file names have curly quotes and emoji in them. */
    const resp=await fetch("/api/upload",{method:"POST",body:f,headers:{"X-Token":TOKEN,
      "X-Filename":encodeURIComponent(f.name),"X-Modified":String(f.lastModified||"")}});
    const j=await resp.json();
    return {...j,name:f.name,error:j.error||(resp.ok?"":"the app refused it")};
  }catch(e){return {name:f.name,error:"could not be uploaded: "+e.message};}}
async function run(){
  /* Nothing picked is fine: a released or failed recording may be waiting. */
  const files=[...$("files").files], results=[];
  const log=$("log"); log.style.display="block"; log.textContent="Starting...";
  $("go").disabled=true; $("view").disabled=true; showUploads(results);
  try{
    for(const [n,f] of files.entries()){
      log.textContent=`Uploading ${n+1} of ${files.length}: ${f.name}`;
      results.push(await uploadOne(f)); showUploads(results);}
    $("files").value=""; $("filelist").textContent="";
    if(files.length&&!results.some(r=>r.saved)){
      log.textContent="Nothing new to process. The list above says why, file by file."; return;}
    await startJob("/api/process",{brain:BRAIN});
  }finally{if(!POLL) $("go").disabled=BLOCKED;}}
async function startJob(path,body){
  showTab("home");
  const log=$("log"); log.style.display="block"; log.textContent="Starting...";
  $("go").disabled=true;
  try{
    const j=await POST(path,body);
    if(!j.started) alert(j.error||"could not start");
  }catch(e){log.textContent="The app did not answer. Is its window still open?"; $("go").disabled=BLOCKED; return;}
  watchJob();}
function watchJob(){clearInterval(POLL); MISSED=0; POLL=setInterval(poll,1000); poll();}
let MISSED=0;
function retryRec(e,id){e.stopPropagation(); startJob("/api/retry",{id:id,brain:BRAIN});}
function reanalyse(e,id){e.stopPropagation(); startJob("/api/reanalyse",{id:id||"",brain:BRAIN});}
async function poll(){
  let j;
  try{j=await GET("/api/status"); MISSED=0;}
  catch(e){if(++MISSED>5&&POLL){clearInterval(POLL); POLL=null; $("go").disabled=BLOCKED;
      $("log").textContent+="\n\nThe app stopped answering. Is its window still open?";} return;}
  const log=$("log"), text=j.lines.join("\n");
  if(log.textContent!==text){log.textContent=text; log.scrollTop=log.scrollHeight;}
  if(!j.running&&POLL){clearInterval(POLL); POLL=null; $("go").disabled=BLOCKED;
    if(j.error){log.textContent+="\n\nSomething went wrong: "+j.error;}
    else{$("view").disabled=false; forgetLoaded();
      if(j.summary&&j.summary.quarantined>0){
        log.textContent+="\n"+j.summary.quarantined+" recording(s) were held for consent review — see the Held tab.";}}}}
/* The archive changed, so every list is asked for again when it is next opened. */
function forgetLoaded(){for(const k of Object.keys(LOADERS)) LOADED[k]=false;}
function openDigest(){
  const days=$("digestdays")?$("digestdays").value:"3650";
  const personal=$("digestpersonal")&&$("digestpersonal").checked?"1":"0";
  window.open("/api/digest?token="+TOKEN+"&days="+days+"&personal="+personal,"_blank");}
document.addEventListener("change",e=>{
  if(e.target&&e.target.id==="digestpersonal")
    $("personalwarn").style.display=e.target.checked?"block":"none";});

/* ---- library + the moment player ---- */
/* Declared at top level, not inside loadLibrary: the empty state's button is an
   inline onclick, which only ever resolves against global scope. */
async function loadSamples(){
  const el=$("librarylist"); el.className="";
  el.textContent="writing the samples and processing them...";
  const j=await POST("/api/demo",{});
  if(!j.ok){el.className="empty";
    el.textContent="could not load the samples: "+(j.error||"unknown");return;}
  $("log").style.display="block"; watchJob();
  el.textContent="processing "+j.written+" sample recording(s); this tab fills in when it finishes.";}
let LIB=[]; let LIBTIMER=null; let LIBASK=0;
function filterLibrary(){clearTimeout(LIBTIMER); LIBTIMER=setTimeout(loadLibrary,250);}
function moreLibrary(){return loadLibrary(true);}
async function loadLibrary(more){
  const el=$("librarylist"), q=new URLSearchParams({offset:more===true?LIB.length:0,
    name:$("libname").value.trim(),profile:$("libprofile").value,stage:$("libstage").value});
  const filtered=q.get("name")||q.get("profile")||q.get("stage");
  if(more!==true){el.className=""; el.textContent="loading...";}
  const ask=++LIBASK, j=await GET("/api/recordings?"+q);
  if(ask!==LIBASK) return;      /* a newer filter was typed while this one was looked up */
  if($("libprofile").options.length===1) for(const p of j.profiles) $("libprofile").add(new Option(p.name,p.id));
  LIB=more===true?LIB.concat(j.recordings):j.recordings;
  $("librarymore").hidden=LIB.length>=j.total;
  $("librarycount").textContent=j.total?`Showing ${LIB.length} of ${j.total} recording(s)`:"";
  if(!LIB.length){el.className="empty";
    if(filtered) el.textContent="Nothing matches that filter.";
    else el.innerHTML='Nothing processed yet. Drop a recording in the Process tab &mdash; or '+
      '<button class="small" onclick="loadSamples()">load sample recordings</button> '+
      'to see what every tab looks like with something in it. '+
      '<span class="detail">The samples are clearly labelled fiction; open one and delete it any time.</span>';
    return;}
  let html="";
  if(LIB.some(r=>r.analysis_failed))
    html+=`<div class="notice">Some recordings have a transcript but no analysis, because no model
      they are allowed to use was reachable. Once one is, choose that brain in the Process tab.
      <button class="small" onclick="reanalyse(event,'')">Re-analyse all of them</button></div>`;
  html+='<table class="list"><tr><th scope="col">When</th><th scope="col">Recording</th><th scope="col">Profile</th><th scope="col">Min</th><th scope="col">State</th></tr>';
  for(const r of LIB){
    let extra="";
    if(r.stage==="failed") extra=` <span class="badge failed">failed</span>
      <button class="small" onclick="retryRec(event,'${esc(r.id)}')">Retry</button>`;
    else if(r.analysis_failed) extra=` <span class="badge failed">no analysis</span>
      <button class="small" onclick="reanalyse(event,'${esc(r.id)}')">Re-analyse</button>`;
    html+=`<tr class="click" data-open="${esc(r.id)}"><td>${esc(r.when)}</td><td>${openLink(r.id,"",r.name)}${
        r.error?'<div class="detail">'+esc(r.error)+"</div>":""}</td>
      <td>${esc(r.profile)}${r.personal?' <span class="badge personal">personal</span>':""}</td>
      <td>${esc(r.minutes)}</td>
      <td>${r.stage==="quarantined"?'<span class="badge">held</span>':(r.encrypted?'<span class="badge">encrypted</span>':"")}${extra}</td></tr>`;}
  el.innerHTML=html+"</table>";}
function fmtStamp(s){s=Math.max(0,Math.floor(s||0));const m=Math.floor(s/60);
  return m+":"+String(s%60).padStart(2,"0");}
function closeMoment(){const a=$("momentaudio"); a.pause(); a.removeAttribute("src"); a.load();
  $("moment").style.display="none"; MOMENT=null;
  if(OPENER&&document.contains(OPENER)) OPENER.focus();}
let MOMENT=null; let OPENER=null;
async function openRecording(id,stamp){
  OPENER=document.activeElement;
  const j=await GET("/api/recording?id="+encodeURIComponent(id));
  if(!j.ok){alert(j.error); return;}
  showTab("library");
  await openMoment(j.recording,secondsOf(stamp));}
async function openMoment(r,at){
  MOMENT=r;
  $("moment").style.display="block";
  $("momenttitle").textContent=r.name;
  $("momentdate").textContent="Recorded "+r.when+(r.date_source?" (from the "+({you:"date you gave",
    recorder:"recorder"}[r.date_source]||r.date_source)+")":"");
  $("dateday").value=r.day; $("dateedit").hidden=true; $("datebtn").setAttribute("aria-expanded",false);
  $("momentnote").textContent="";
  $("momentlines").innerHTML='<div class="empty">loading transcript...</div>';
  $("momenttitle").focus({preventScroll:true}); $("moment").scrollIntoView({behavior:"smooth"});
  const audio=$("momentaudio"); audio.pause();
  audio.onerror=()=>{$("momentnote").textContent=
    "No original audio is kept for this recording (or it cannot be opened). "+
    "The transcript below still works.";};
  audio.src="/api/media?id="+encodeURIComponent(r.id)+"&token="+TOKEN;
  audio.load();
  if(r.encrypted) $("momentnote").textContent=
    "Encrypted original: it streams and decrypts as it plays, so it buffers forward "+
    "rather than jumping. Nothing is ever written to disk in the clear.";
  const j=await GET("/api/transcript?id="+encodeURIComponent(r.id));
  if(MOMENT!==r) return;
  if(!j.ok){$("momentlines").innerHTML='<div class="empty">'+esc(j.error)+"</div>";return;}
  window._LINES=j.lines;
  let html="";
  j.lines.forEach((l,k)=>{
    html+=`<button class="hit line" onclick="seekLine(${k})">
      <span class="meta">${fmtStamp(l.start)}${l.speaker?" · "+esc(l.speaker):""}</span><br>${esc(l.text)}</button>`;});
  $("momentlines").innerHTML=html||'<div class="empty">No stored segments.</div>';
  const mark=t=>{
    const lines=window._LINES||[];
    let active=-1;
    for(let k=0;k<lines.length;k++)
      if(t>=lines[k].start&&(t<lines[k].end||k===lines.length-1)){active=k;break;}
    document.querySelectorAll("#momentlines .hit").forEach((el,k)=>
      el.classList.toggle("now",k===active));
    return active;};
  audio.ontimeupdate=()=>mark(audio.currentTime);
  if(at!=null){
    /* A stamp is the whole second a line began in. */
    const k=mark(at+0.999), el=document.querySelectorAll("#momentlines .hit")[k];
    if(el){el.scrollIntoView({block:"center"}); el.focus({preventScroll:true});}
    const jump=()=>{audio.currentTime=at;};
    if(audio.readyState>0) jump(); else audio.addEventListener("loadedmetadata",jump,{once:true});}}
function toggleDate(){
  const box=$("dateedit"); box.hidden=!box.hidden;
  $("datebtn").setAttribute("aria-expanded",!box.hidden); if(!box.hidden) $("dateday").focus();}
async function saveDate(){
  if(!MOMENT||!$("dateday").value) return;
  const j=await POST("/api/recordings/date",{id:MOMENT.id,day:$("dateday").value});
  if(!j.ok){$("momentnote").textContent="The date was not changed: "+j.error; return;}
  const id=MOMENT.id; forgetLoaded(); LOADED.library=true; await loadLibrary();
  const again=await GET("/api/recording?id="+encodeURIComponent(id));
  if(again.ok) await openMoment(again.recording);
  $("momentnote").textContent="Date corrected. "+j.note;}
async function forgetMoment(){
  const r=MOMENT; if(!r) return;
  const plan=await GET("/api/forget/plan?id="+encodeURIComponent(r.id));
  if(!plan.ok){alert(plan.error); return;}
  const quoted=plan.quoted_in.length?"\nIt is quoted in "+plan.quoted_in.length+" draft(s) or saved answer(s), which go too: "+plan.quoted_in.join(", "):"";
  const typed=prompt(`This permanently deletes "${plan.name}": ${plan.files} file(s), its entry, and what was learned from it.${quoted}\nThere is no undo. Type FORGET to confirm:`);
  if(typed!=="FORGET") return;
  const j=await POST("/api/forget",{id:r.id,confirm:typed});
  if(!j.ok){alert(j.error); return;}
  closeMoment(); forgetLoaded(); LOADED.library=true; loadLibrary();
  $("librarycount").textContent="Deleted.";}
function seekLine(k){
  const audio=$("momentaudio"), l=(window._LINES||[])[k]; if(!l) return;
  try{audio.currentTime=l.start; audio.play();}catch(e){/* no audio: transcript-only */}}

/* ---- brief ---- */
/* The pages with charts: the same self-contained page the CLI writes with
   --format html, opened in its own tab so it prints and saves cleanly. */
function openPage(kind,name){
  let q="?token="+TOKEN;
  if(kind==="insights") q+="&days="+$("insightsdays").value+($("insightspersonal").checked?"&personal=1":"");
  if(kind==="people") q+=($("peoplepersonal").checked?"&personal=1":"")+(name?"&name="+encodeURIComponent(name):"");
  if(kind==="followups") q+="&status="+$("fustatus").value+($("fupersonal").checked?"&personal=1":"");
  window.open("/api/"+kind+"/page"+q,"_blank");}
function openPersonPage(i){
  const p=(window._PEOPLE||[])[i]; if(p) openPage("people",p.label);}
function openBrief(){
  const p=$("briefpersonal").checked?"1":"0";
  window.open("/api/brief?token="+TOKEN+"&days="+$("briefdays").value+
              "&personal="+p+"&brain="+BRAIN,"_blank");}
document.addEventListener("change",e=>{
  if(e.target&&e.target.id==="briefpersonal")
    $("briefpersonalwarn").style.display=e.target.checked?"block":"none";});

/* ---- people ---- */
async function loadPeople(){
  const el=$("peoplelist"); el.className=""; el.textContent="loading...";
  const j=await GET("/api/people"+($("peoplepersonal").checked?"?personal=1":""));
  if(j.error){el.className="empty";el.textContent=j.error;return;}
  if(!j.people.length){el.className="empty";el.textContent="Nobody yet. Process a recording first.";return;}
  window._PEOPLE=j.people;
  let html='<table class="list"><tr><th scope="col">Name</th><th scope="col">Identity</th><th scope="col">Talks</th><th scope="col">Min</th><th scope="col">Last heard</th><th scope="col">Open</th></tr>';
  j.people.forEach((p,i)=>{
    html+=`<tr>
      <td><button class="link" onclick="showPerson(${i})">${esc(p.display_name)}</button>${p.is_owner?' <span class="badge">you</span>':""}</td>
      <td><span class="badge${p.voice_verified?" verified":""}">${esc(p.identity)}</span></td>
      <td>${esc(p.conversations)}</td><td>${esc(p.minutes_heard)}</td>
      <td>${esc(p.last_heard)}</td><td>${esc(p.open_items)}</td></tr>`;});
  el.innerHTML=html+"</table>";
  $("persondetail").innerHTML="";}
function showPerson(i){
  const p=(window._PEOPLE||[])[i]; if(!p) return;
  let html=`<div class="card"><h2 style="margin:.2rem 0">${esc(p.display_name)}</h2>
    <div class="detail">${esc(p.identity)} · ${esc(p.conversations)} conversation(s) ·
    ${esc(p.minutes_heard)} min heard · first ${esc(p.first_heard)} · last ${esc(p.last_heard)}</div>`;
  if(!p.is_bucket) html+=`<div style="margin-top:8px"><button class="small" onclick="openPersonPage(${i})">Open their page with charts</button></div>`;
  if(p.topics&&p.topics.length)
    html+=`<div style="margin-top:8px"><b>Topics</b>: ${p.topics.map(esc).join(", ")}</div>`;
  if(p.things_they_said&&p.things_they_said.length){
    html+='<div style="margin-top:8px"><b>Things they said</b> <small>(verified verbatim)</small>';
    for(const s of p.things_they_said) html+=`<div class="cite">&ldquo;${esc(s)}&rdquo;</div>`;
    html+="</div>";}
  const fu=(title,items)=>{
    if(!items||!items.length) return "";
    let h=`<div style="margin-top:8px"><b>${title}</b>`;
    for(const c of items)
      h+=`<div class="hit">${esc(c.text)}<div class="meta">${esc(c.status)}${c.due?" · due "+esc(c.due):""}${c.age_days!=null?" · "+esc(c.age_days)+"d old":""}</div></div>`;
    return h+"</div>";};
  html+=fu("They owe you",p.commitments_from_them);
  html+=fu("You owe them",p.commitments_to_them);
  if(p.appearances&&p.appearances.length){
    html+='<div style="margin-top:8px"><b>Heard in</b>';
    for(const a of p.appearances)
      html+=`<div class="hit"><div class="meta">${esc(a.when)} · ${openLink(a.recording_id,"",a.source_name)} · ${esc(a.minutes)} min of them · ${esc(a.profile_id)}</div></div>`;
    html+="</div>";}
  $("persondetail").innerHTML=html+"</div>";
  $("persondetail").focus({preventScroll:true}); $("persondetail").scrollIntoView({behavior:"smooth"});}

/* ---- insights ---- */
async function loadInsights(){
  const el=$("insightsout"); el.className=""; el.textContent="measuring...";
  const days=$("insightsdays").value;
  const personal=$("insightspersonal").checked?"&personal=1":"";
  const j=await GET("/api/insights?days="+days+personal);
  if(j.error||!j.report){el.className="empty";el.textContent=j.error||"nothing to measure yet";return;}
  const r=j.report;
  const pct=x=>Math.round((x||0)*100)+"%";
  const num=x=>(x==null?"–":Math.round(x*10)/10);
  const agg=(title,a)=>`<div class="card"><b>${title}</b>
    <div class="detail">${a.recordings||0} recording(s) · about ${a.focus==="owner"?"you":"everyone"}</div>
    <table class="list">
    <tr><td>Talk share</td><td>${pct(a.share)}</td></tr>
    <tr><td>Pace</td><td>${num(a.words_per_minute)} wpm</td></tr>
    <tr><td>Question rate</td><td>${pct(a.question_rate)}</td></tr>
    <tr><td>Longest monologue</td><td>${num(a.longest_monologue_seconds)}s</td></tr>
    <tr><td>Interruptions (approx)</td><td>${a.interruptions_approx||0}</td></tr>
    </table></div>`;
  let html=`<div class="card"><div class="detail">last ${esc(r.days)} day(s)
    · owner: ${esc(r.owner_label||"(not identified)")}
    ${r.excluded_personal?" · "+esc(r.excluded_personal)+" personal recording(s) left out":""}
    ${(r.unopened&&r.unopened.length)?" · <b>"+esc(r.unopened.length)+" could not be opened — these numbers are incomplete</b>":""}
    </div></div>`;
  html+=`<div class="statgrid">${agg("Whole window",r.overall)}${agg("Last 30 days",r.current)}${agg("The 30 before",r.prior)}</div>`;
  const dk=Object.keys(r.deltas||{});
  if(dk.length){
    const label={talk_share:"Talk share",words_per_minute:"Pace (wpm)",
                 question_rate:"Question rate",longest_monologue_seconds:"Longest monologue (s)"};
    html+='<div class="card"><b>Last 30 days against the 30 before</b><table class="list">';
    for(const k of dk){const v=r.deltas[k];
      html+=`<tr><td>${esc(label[k]||k)}</td><td>${v>0?"+":""}${Math.round(v*1000)/1000}</td></tr>`;}
    html+="</table></div>";}
  if(r.recordings&&r.recordings.length){
    html+='<div class="card"><b>Per recording</b><table class="list"><tr><th scope="col">When</th><th scope="col">Recording</th><th scope="col">Min</th><th scope="col">Your share</th><th scope="col">Questions</th></tr>';
    for(const m of r.recordings){
      const own=(m.speakers||[]).find(s=>s.is_owner);
      html+=`<tr><td>${esc(String(m.when||"").slice(0,10))}</td><td>${esc(m.source_name)}</td>
        <td>${num((m.duration_seconds||0)/60)}</td>
        <td>${own?pct(own.share):"–"}</td><td>${m.questions||0}</td></tr>`;}
    html+="</table></div>";}
  el.innerHTML=html;}

/* ---- search ---- */
async function doSearch(){
  const q=$("searchq").value.trim(); if(!q) return;
  $("searchout").innerHTML='<div class="empty">searching...</div>'; $("searchhonesty").textContent="";
  const j=await GET("/api/search?q="+encodeURIComponent(q));
  const honesty=[];
  honesty.push(`searched ${j.scanned} of ${j.total} recording(s)`);
  if(j.unopened) honesty.push(`${j.unopened} could not be opened — this search is not complete`);
  $("searchhonesty").textContent=honesty.join(" · ");
  if(!j.matches.length){$("searchout").innerHTML='<div class="empty">Nothing said that. '+(j.unopened?"(But some recordings could not be searched.)":"")+"</div>";return;}
  let html="";
  for(const m of j.matches){
    html+=`<div class="hit"><div class="meta">${esc(m.when)} · ${openLink(m.recording_id,m.stamp,m.source+" at "+m.stamp)}${m.personal?' · <span class="badge personal">personal</span>':""}</div>
      <div>${m.speaker?"<b>"+esc(m.speaker)+":</b> ":""}${esc(m.text)}</div></div>`;}
  $("searchout").innerHTML=html;}

/* ---- ask ---- */
async function doAsk(){
  const q=$("askq").value.trim(); if(!q) return;
  $("askbtn").disabled=true; $("askstatus").textContent="thinking...";
  $("askanswer").textContent=""; $("askcites").innerHTML=""; $("asknote").style.display="none";
  try{
    const j=await POST("/api/ask",{question:q,brain:BRAIN,personal:$("askpersonal").checked});
    $("askanswer").textContent=j.text||"(no answer)";
    const bits=[];
    if(j.confidence) bits.push("confidence: "+j.confidence);
    if(j.cost_usd) bits.push("$"+j.cost_usd);
    $("askstatus").textContent=bits.join(" · ");
    if(j.degraded||j.note||j.unanswered){
      const n=$("asknote"); n.style.display="block";
      n.textContent=[j.degraded?"No model was reachable, so these are ranked excerpts rather than an answer.":"",
                     j.unanswered||"", j.note||""].filter(Boolean).join(" ");}
    let html="";
    for(const c of j.citations)
      html+=`<div class="cite">&ldquo;${esc(c.quote)}&rdquo;<div class="detail">${openLink(c.recording_id,c.stamp,c.source+" at "+c.stamp)}</div></div>`;
    $("askcites").innerHTML=html;
  }catch(e){$("askstatus").textContent="could not ask: "+e;}
  $("askbtn").disabled=false;}

/* ---- follow-ups ---- */
async function loadFollowups(){
  const el=$("fulist"); el.className=""; el.textContent="loading...";
  const j=await GET("/api/followups?status="+$("fustatus").value+($("fupersonal").checked?"&personal=1":""));
  if(j.error){el.className="empty";el.textContent=j.error;return;}
  if(!j.items.length){el.className="empty";el.textContent="Nothing outstanding.";return;}
  let html='<table class="list"><tr><th scope="col">Commitment</th><th scope="col">Age</th><th scope="col">Profile</th><th scope="col">Mark</th></tr>';
  for(const f of j.items){
    const act=f.status==="open"
      ?`<button class="small" onclick="markFu('${esc(f.id)}','done')">Done</button>
        <button class="small" onclick="markFu('${esc(f.id)}','dropped')">Drop</button>`
      :`<span class="badge">${esc(f.status)}</span> <button class="small" onclick="markFu('${esc(f.id)}','open')">Reopen</button>`;
    html+=`<tr><td>${esc(f.text)}<div class="detail">${openLink(f.recording_id,f.stamp,f.source+(f.stamp?" at "+f.stamp:""))}</div>${f.due?'<div class="detail">due: '+esc(f.due)+"</div>":""}</td>
      <td>${esc(f.age_days)}d</td><td>${esc(f.profile)}</td><td>${act}</td></tr>`;}
  el.innerHTML=html+"</table>";}
async function markFu(id,status){
  const j=await POST("/api/followups/mark",{id:id,status:status});
  if(!j.ok) alert(j.error);
  loadFollowups();}

/* ---- held / quarantine ---- */
async function loadHeld(){
  const el=$("heldlist"); el.className=""; el.textContent="loading...";
  const j=await GET("/api/quarantine");
  if(!j.entries.length){el.className="empty";el.textContent="Nothing is held. The gate is quiet.";return;}
  let html='<table class="list"><tr><th scope="col">Recording</th><th scope="col">Why held</th><th scope="col">Decide</th></tr>';
  for(const e of j.entries){
    const badge=`<span class="badge ${esc(e.klass)}">${esc(e.klass)}</span>`;
    let act="";
    if(e.released) act='<span class="detail">released; press Process</span>';
    else if(e.klass==="refusal") act='<span class="detail">not releasable here</span>';
    else if(e.blocked) act=`<div class="detail">Not releasable yet: ${esc(e.blocked)}</div>`;
    else if(e.has_media) act=`<button class="small" onclick="heldWords('${esc(e.id)}',this)">Read what was said</button>`;
    else act='<span class="detail">the original is no longer stored</span>';
    act+=` <button class="small danger" onclick="heldForget('${esc(e.id)}')">Forget</button>`;
    html+=`<tr><td>${openLink(e.id,"",e.source)}<div class="detail">${esc(e.when)} · ${esc(e.id)}</div>${
        e.due?'<div class="detail">original deleted on '+esc(e.due)+" if nobody decides</div>":""}</td>
      <td>${badge}<div class="detail">${esc(e.reason)}</div></td><td>${act}</td></tr>
      <tr id="said-${esc(e.id)}" hidden><td colspan="3" aria-live="polite"></td></tr>`;}
  el.innerHTML=html+"</table>";}
async function heldWords(id,btn){
  const row=$("said-"+id), el=row.firstElementChild;
  /* An earlier version did not keep the words. Reading the start of the audio again takes a while. */
  row.hidden=false; btn.disabled=true; el.innerHTML='<div class="detail">reading...</div>';
  const j=await POST("/api/quarantine/act",{id:id,action:"words"}); btn.disabled=false;
  if(!j.ok){el.innerHTML=`<div class="detail">${esc(j.error)}</div>`; return;}
  el.innerHTML=`<pre class="said" tabindex="-1">${esc(j.words)}</pre>
    <label class="detail" for="agreed-${esc(id)}">Read all of it. If this person agreed to be recorded, type AGREED:</label>
    <div class="row"><input id="agreed-${esc(id)}" type="text" autocomplete="off">
    <button class="small">Release</button></div>`;
  /* To where it starts, and not to the box under it, which would scroll past the words. */
  const box=$("agreed-"+id), said=el.firstElementChild; said.focus({preventScroll:true}); said.scrollIntoView();
  el.querySelector("button").onclick=()=>heldRelease(id,box.value);}
async function heldRelease(id,confirm){
  const j=await POST("/api/quarantine/act",{id:id,action:"release",confirm:confirm});
  if(!j.ok){alert(j.error); return;}  /* the words stay on the page */
  if(j.note) alert(j.note);
  loadHeld();}
async function heldForget(id){
  const typed=prompt("This permanently deletes the recording and every trace of it.\nType FORGET to confirm:");
  if(typed!=="FORGET") return;
  const j=await POST("/api/quarantine/act",{id:id,action:"forget"});
  if(!j.ok) alert(j.error);
  loadHeld();}

/* ---- tools ---- */
async function doBackup(){
  $("backupbtn").disabled=true; $("backupout").textContent="backing up...";
  try{
    const j=await POST("/api/backup",{});
    $("backupout").textContent=j.ok?("saved "+j.path+" ("+j.size_mb+" MB)"):("could not back up: "+j.error);
  }catch(e){$("backupout").textContent="could not back up: "+e;}
  $("backupbtn").disabled=false;}

async function loadBackups(){
  const j=await GET("/api/backups"), pick=$("restorename"); pick.innerHTML="";
  pick.add(new Option(j.backups.length?"Choose one":"None found",""));
  for(const b of j.backups) pick.add(new Option(`${b.name} (${b.size_mb} MB)`,b.name));}
async function doRestore(){
  const file=$("restorefile").files[0], name=$("restorename").value, out=$("restoreout");
  if(!file&&!name){out.textContent="choose a backup first"; return;}
  let word="";
  if($("restorereplace").checked){
    word=prompt("Everything here now, recordings and settings, is replaced by what is in the backup. Anything not in it is gone.\nType REPLACE to confirm:")||"";
    if(word!=="REPLACE") return;}
  $("restorebtn").disabled=true; out.textContent="checking the backup...";
  try{
    const j=file?await (await fetch("/api/restore/file",{method:"POST",body:file,
        headers:{"X-Token":TOKEN,"X-Replace":word}})).json()
      :await POST("/api/restore",{name:name,confirm:word});
    out.textContent=j.ok?"Restored. "+j.note:"Not restored: "+j.error;
    if(j.ok){forgetLoaded(); refresh();}
  }catch(e){out.textContent="Not restored: the app did not answer";}
  $("restorebtn").disabled=false;}
let DUE=null;
async function loadRetention(){
  const out=$("retout"); $("retmsg").textContent="looking..."; out.innerHTML="";
  const j=DUE=await GET("/api/retention"); $("retmsg").textContent="";
  if(j.empty){$("retmsg").textContent="Nothing has expired."; return;}
  let html="";
  if(j.locked) html+=`<div class="notice">${esc(j.words)} recording(s) will be left as they are until the passphrase is set, because what they said is also in memory or in saved answers. (${esc(j.locked)})</div>`;
  if(j.items.length){
    html+='<table class="list"><tr><th scope="col">Recording</th><th scope="col">What goes</th><th scope="col">Expired</th></tr>';
    for(const i of j.items) html+=`<tr><td>${esc(i.name)}</td><td>${esc(i.kind)}</td><td>${esc(i.expired)}${i.named_date?`<br><span class="detail">dated ${esc(i.named_date)} by its file name alone. If that is wrong, correct it in the Library first.</span>`:""}</td></tr>`;
    html+="</table>";}
  const also=[];
  if(j.words) also.push(`for ${j.words} recording(s) the words go everywhere: the index, memory, and follow-up statuses`);
  if(j.quoted_in.length) also.push("these quote them and go too: "+j.quoted_in.join(", "));
  if(j.unfinished) also.push(`${j.unfinished} recording(s) from an earlier clear-out are finished off`);
  if(j.audit_rows) also.push(j.audit_rows+" old audit entries");
  if(also.length) html+=`<p class="detail">${also.map(esc).join("<br>")}</p>`;
  html+=`<button class="danger" onclick="doSweep()">Delete these (${esc(j.size_mb)} MB)</button>`;
  out.innerHTML=html;}
async function doSweep(){
  const typed=prompt("This permanently deletes everything on the list above. There is no undo.\nType DELETE to confirm:");
  if(typed!=="DELETE"||!DUE) return;
  const j=await POST("/api/retention/run",{seen:DUE.seen,confirm:typed});
  forgetLoaded(); await loadRetention();
  $("retmsg").textContent=(j.ok?"Deleted "+j.removed+" file(s). ":j.error+" ")+$("retmsg").textContent;}

/* ---- updates ---- */
async function checkUpdate(){
  try{
    const j=await GET("/api/update/check");
    if(!j.available) return;
    $("updatetitle").textContent="Update available: "+j.version+" (you have "+j.current+")";
    $("updatenotes").textContent=j.notes||"";
    $("updatebar").style.display="block";
  }catch(e){/* no banner is the correct rendering of "could not check" */}}
async function applyUpdate(){
  const btn=$("updatebtn"); btn.disabled=true;
  const msg=$("updatemsg"); msg.textContent="Downloading and verifying...";
  try{
    const j=await POST("/api/update/apply",{});
    if(j.applied){msg.textContent=j.message+" You can close this tab; the app reopens itself.";}
    else{msg.textContent="Could not update: "+(j.error||"unknown"); btn.disabled=false;}
  }catch(e){msg.textContent="Could not update: "+e; btn.disabled=false;}}
/* ---- command palette ----
   Every action here is one the tabs already offer; the palette is a faster
   door to them, never a second implementation of anything. */
const COMMANDS=[
  {name:"Process recordings",run:()=>showTab("home")},
  {name:"Library and player",run:()=>showTab("library")},
  {name:"Open the digest",run:()=>{showTab("library");openDigest();}},
  {name:"Brief: the week in one memo",run:()=>showTab("brief")},
  {name:"Open the brief now",run:()=>{showTab("brief");openBrief();}},
  {name:"People: everyone heard",run:()=>showTab("people")},
  {name:"Insights: how you talk",run:()=>showTab("insights")},
  {name:"Search what was said",run:()=>{showTab("search");$("searchq").focus();}},
  {name:"Ask the archive a question",run:()=>{showTab("ask");$("askq").focus();}},
  {name:"Follow-ups worklist",run:()=>showTab("followups")},
  {name:"Held for consent review",run:()=>showTab("held")},
  {name:"Back up everything",run:()=>{showTab("tools");doBackup();}},
  {name:"Load sample recordings",run:()=>{showTab("library");loadSamples();}},
  {name:"Restore a backup",run:()=>{showTab("tools");$("restorename").focus();}},
  {name:"Clear out what has expired",run:()=>{showTab("tools");loadRetention();}},
  {name:"Tools and phone mode",run:()=>showTab("tools")},
];
let PSEL=0;
let BEFORE=null;
function openPalette(){BEFORE=document.activeElement; $("palette").style.display="block";
  const i=$("palettein"); i.value=""; PSEL=0; renderPalette(); i.focus();}
function closePalette(){$("palette").style.display="none"; if(BEFORE) BEFORE.focus();}
function paletteMatches(){
  const q=$("palettein").value.trim().toLowerCase();
  return COMMANDS.filter(c=>!q||c.name.toLowerCase().includes(q));}
function renderPalette(){
  const items=paletteMatches();
  if(PSEL>=items.length) PSEL=Math.max(0,items.length-1);
  $("paletteout").innerHTML=items.length
    ?items.map((c,i)=>`<div class="hit" role="option" id="opt-${i}" aria-selected="${i===PSEL}" style="cursor:pointer;margin:0;border-left-color:${i===PSEL?"var(--accent)":"transparent"}"
        onclick="runPalette(${i})">${esc(c.name)}</div>`).join("")
    :'<div class="empty" style="padding:14px 16px">nothing matches</div>';
  if(items.length) $("palettein").setAttribute("aria-activedescendant","opt-"+PSEL);
  else $("palettein").removeAttribute("aria-activedescendant");}
function runPalette(i){const items=paletteMatches(); const c=items[i];
  if(c){closePalette(); c.run();}}
function paletteKey(e){
  const items=paletteMatches();
  if(e.key==="Escape"){closePalette();}
  else if(e.key==="Tab"){e.preventDefault();}      /* nothing behind the dialog takes focus */
  else if(e.key==="ArrowDown"){PSEL=Math.min(PSEL+1,items.length-1);renderPalette();e.preventDefault();}
  else if(e.key==="ArrowUp"){PSEL=Math.max(PSEL-1,0);renderPalette();e.preventDefault();}
  else if(e.key==="Enter"){runPalette(PSEL);e.preventDefault();}}
document.addEventListener("keydown",e=>{
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){openPalette();e.preventDefault();}
  else if(e.key==="Escape"&&$("palette").style.display==="block"){closePalette();}});

const MF=document.createElement("link"); MF.rel="manifest";
MF.href="/manifest.webmanifest?token="+TOKEN; document.head.appendChild(MF);
setBrain(BRAIN); checkUpdate();
</script>
</body></html>"""
