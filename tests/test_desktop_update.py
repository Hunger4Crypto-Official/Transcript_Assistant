"""
The updater: check, verify, hand off -- and refuse everywhere it cannot finish.

A loopback stub plays GitHub so no test touches the network. The folder swap runs
for real wherever PowerShell is installed, which includes GitHub's Linux runners,
on a folder that stands in for the app. What only Windows has, a locked file and a
new console window, is left to the first real update.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from plaud_bridge.desktop import update
from plaud_bridge.desktop.update import (
    UpdateError,
    UpdateInfo,
    check_for_update,
    download_and_verify,
    is_newer,
    updater_command,
)


# =========================================================================
# Version arithmetic
# =========================================================================
@pytest.mark.parametrize("candidate,current,newer", [
    ("v1.0.1", "1.0.0", True),
    ("v2.0.0", "1.9.9", True),
    ("1.0.0", "1.0.0", False),
    ("v0.9.0", "1.0.0", False),
    ("v1.0", "1.0.0", False),          # shorter is not newer
    ("garbage", "1.0.0", False),       # malformed can never masquerade as newer
])
def test_version_comparison(candidate, current, newer):
    assert is_newer(candidate, current) is newer


# =========================================================================
# The check, against a loopback GitHub
# =========================================================================
@contextmanager
def _github(release: dict | None, status: int = 200, files: dict[str, bytes] | None = None):
    """A stub serving /repos/.../releases/latest and any asset files."""
    files = files or {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.endswith("/releases/latest"):
                body = json.dumps(release or {}).encode()
                self.send_response(status)
            else:
                name = self.path.rsplit("/", 1)[-1]
                if name in files:
                    body = files[name]
                    self.send_response(200)
                else:
                    body = b"missing"
                    self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _release(tag: str, base: str = "", with_checksum: bool = True) -> dict:
    assets = [{"name": update.ASSET_NAME,
               "browser_download_url": f"{base}/dl/{update.ASSET_NAME}"}]
    if with_checksum:
        assets.append({"name": update.CHECKSUM_ASSET,
                       "browser_download_url": f"{base}/dl/{update.CHECKSUM_ASSET}"})
    return {"tag_name": tag, "body": "notes line", "assets": assets}


def test_a_newer_release_is_offered(monkeypatch):
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    with _github(_release("v99.0.0")) as base:
        info = check_for_update(repo="x/y", current="1.0.0", api_base=base)
    assert info is not None and info.version == "v99.0.0"
    assert info.notes.startswith("notes line")


def test_an_older_or_equal_release_is_not(monkeypatch):
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    with _github(_release("v1.0.0")) as base:
        assert check_for_update(repo="x/y", current="1.0.0", api_base=base) is None


def test_a_release_without_the_windows_bundle_is_not_offered(monkeypatch):
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    bare = {"tag_name": "v99.0.0", "assets": []}
    with _github(bare) as base:
        assert check_for_update(repo="x/y", current="1.0.0", api_base=base) is None


def test_check_failures_are_soft(monkeypatch):
    """Offline / private-without-token / no releases: no banner, never a crash."""
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    with _github(None, status=404) as base:
        assert check_for_update(repo="x/y", current="1.0.0", api_base=base) is None
    # A dead port entirely.
    assert check_for_update(repo="x/y", current="1.0.0",
                            api_base="http://127.0.0.1:9", timeout=0.3) is None


def test_the_kill_switch_disables_checking(monkeypatch):
    monkeypatch.setenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", "1")
    assert check_for_update(repo="x/y", current="1.0.0") is None
    assert update.checks_disabled()


# =========================================================================
# Download verification
# =========================================================================
def _info(base: str, with_checksum: bool = True) -> UpdateInfo:
    return UpdateInfo(
        version="v99.0.0", current="1.0.0",
        zip_url=f"{base}/dl/{update.ASSET_NAME}",
        checksum_url=f"{base}/dl/{update.CHECKSUM_ASSET}" if with_checksum else "",
    )


def test_a_verified_download_lands(tmp_path, monkeypatch):
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    bundle = b"pretend this is the app zip"
    good = hashlib.sha256(bundle).hexdigest()
    files = {update.ASSET_NAME: bundle,
             update.CHECKSUM_ASSET: f"{good}  {update.ASSET_NAME}".encode()}
    with _github(_release("v99.0.0"), files=files) as base:
        path = download_and_verify(_info(base), tmp_path)
    assert path.read_bytes() == bundle


def test_a_checksum_mismatch_installs_nothing(tmp_path, monkeypatch):
    bundle = b"pretend this is the app zip"
    wrong = hashlib.sha256(b"something else").hexdigest()
    files = {update.ASSET_NAME: bundle,
             update.CHECKSUM_ASSET: f"{wrong}  {update.ASSET_NAME}".encode()}
    with _github(_release("v99.0.0"), files=files) as base:
        with pytest.raises(UpdateError, match="checksum"):
            download_and_verify(_info(base), tmp_path)
    assert not (tmp_path / update.ASSET_NAME).exists(), "a failed download was left on disk"


def test_a_release_without_a_checksum_is_refused(tmp_path):
    with pytest.raises(UpdateError, match="unverifiable"):
        download_and_verify(_info("http://127.0.0.1:9", with_checksum=False), tmp_path)


def test_an_unfinished_download_is_an_answer_for_the_page_not_an_exception(tmp_path):
    good = hashlib.sha256(b"x").hexdigest().encode()
    with _github(None, files={update.CHECKSUM_ASSET: good}) as base:
        with pytest.raises(UpdateError, match="did not finish.*Nothing was installed"):
            download_and_verify(_info(base), tmp_path)


@pytest.mark.parametrize("published", [b"", b"  ", b"abc123  PlaudBridge-windows.zip"])
def test_a_malformed_checksum_is_refused(tmp_path, published):
    files = {update.CHECKSUM_ASSET: published, update.ASSET_NAME: b"x"}
    with _github(None, files=files) as base:
        with pytest.raises(UpdateError, match="malformed"):
            download_and_verify(_info(base), tmp_path)


def test_an_endless_download_is_stopped_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(update, "_MAX_DOWNLOAD_BYTES", 10)
    files = {update.CHECKSUM_ASSET: b"0" * 64, update.ASSET_NAME: b"x" * 11}
    with _github(None, files=files) as base:
        with pytest.raises(UpdateError, match="size ceiling"):
            download_and_verify(_info(base), tmp_path)
    assert not (tmp_path / update.ASSET_NAME).exists()


# =========================================================================
# A private repository
# =========================================================================
@contextmanager
def _private_github(files: dict[str, bytes]):
    """
    GitHub as a private repository looks: no token, no answer. A file is asked for
    by number, as binary, and is answered with a redirect to a storage host that
    refuses a request carrying a token as well as its signed link.
    """
    names = list(files)
    seen: list[tuple[str, str | None]] = []

    def serve(handler_for):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                status, headers, body = handler_for(self.path, self.headers)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    def storage(path, headers):
        seen.append(("storage", headers.get("Authorization")))
        if headers.get("Authorization"):
            return 400, {}, b"only one auth mechanism allowed"
        return 200, {}, files[names[int(path.rsplit("/", 1)[-1])]]

    store, store_url = serve(storage)

    def api(path, headers):
        seen.append(("api", headers.get("Authorization")))
        if headers.get("Authorization") != "Bearer secret-token":
            return 404, {}, b"{}"
        if path.endswith("/releases/latest"):
            assets = [{"name": name, "url": f"{api_url}/assets/{i}",
                       "browser_download_url": f"{api_url}/browser/{name}"}
                      for i, name in enumerate(names)]
            return 200, {}, json.dumps({"tag_name": "v99.0.0", "assets": assets}).encode()
        if path.startswith("/assets/"):
            if headers.get("Accept") != "application/octet-stream":
                return 200, {}, b'{"a description": "and not the file"}'
            return 302, {"Location": f"{store_url}/{path.rsplit('/', 1)[-1]}"}, b""
        return 404, {}, b"the browser link takes no token"

    server, api_url = serve(api)
    try:
        yield api_url, seen
    finally:
        for running in (server, store):
            running.shutdown()
            running.server_close()


def test_a_private_release_downloads_with_the_token_and_only_github_sees_it(
        tmp_path, monkeypatch):
    monkeypatch.delenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("PLAUD_BRIDGE_UPDATE_TOKEN", "secret-token")
    bundle = b"the private app"
    with _private_github({
        update.ASSET_NAME: bundle,
        update.CHECKSUM_ASSET: hashlib.sha256(bundle).hexdigest().encode(),
    }) as (base, seen):
        info = check_for_update(repo="x/y", current="1.0.0", api_base=base)
        path = download_and_verify(info, tmp_path)
    assert path.read_bytes() == bundle
    assert {auth for who, auth in seen if who == "storage"} == {None}


def test_a_private_release_without_a_token_offers_nothing(monkeypatch):
    for name in ("PLAUD_BRIDGE_NO_UPDATE_CHECK", "PLAUD_BRIDGE_UPDATE_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with _private_github({update.ASSET_NAME: b""}) as (base, _seen):
        assert check_for_update(repo="x/y", current="1.0.0", api_base=base) is None


# =========================================================================
# Applying
# =========================================================================
def test_a_source_checkout_refuses_to_self_update():
    """Dev runs update with git pull; the zip-swap is for the frozen app only."""
    with pytest.raises(UpdateError, match="git pull"):
        update.apply_update(_info("http://127.0.0.1:9"))


def _frozen_on_windows(monkeypatch, install: Path):
    """What the module sees inside the packaged Windows app."""
    monkeypatch.setattr(update, "is_frozen", lambda: True)
    monkeypatch.setattr(update.sys, "platform", "win32")
    monkeypatch.setattr(update.sys, "executable", str(install / "PlaudBridge.exe"))
    staging = install.parent / "staging"

    def mkdtemp(prefix):
        staging.mkdir()
        return str(staging)

    monkeypatch.setattr(update.tempfile, "mkdtemp", mkdtemp)
    return staging


def test_the_handoff_names_this_process_and_this_folder(tmp_path, monkeypatch):
    """The process id is what the script waits on, so it has to be this one."""
    install = tmp_path / "José's Apps" / "PlaudBridge"
    install.mkdir(parents=True)
    staging = _frozen_on_windows(monkeypatch, install)
    bundle = b"the app"
    files = {update.ASSET_NAME: bundle,
             update.CHECKSUM_ASSET: hashlib.sha256(bundle).hexdigest().encode()}
    handed = []
    with _github(None, files=files) as base:
        message = update.apply_update(_info(base), data_dir=tmp_path / "data", spawn=handed.append)
    assert "v99.0.0" in message
    script = staging / "apply-update.ps1"
    assert handed == [updater_command(script, staging / update.ASSET_NAME, install.resolve(),
                                      "PlaudBridge.exe", os.getpid())]
    assert handed[0][handed[0].index("-AppPid") + 1] == str(os.getpid())
    script.read_bytes().decode("ascii")      # Windows PowerShell garbles anything else


@pytest.mark.parametrize("inside", [".", "data/mine"])
def test_an_archive_inside_the_app_folder_is_never_swapped_away(tmp_path, monkeypatch, inside):
    install = tmp_path / "PlaudBridge"
    install.mkdir()
    staging = _frozen_on_windows(monkeypatch, install)
    with pytest.raises(UpdateError, match="inside the app's own folder"):
        update.apply_update(_info("http://127.0.0.1:9"), data_dir=install / inside)
    assert not staging.exists()


def test_an_update_that_cannot_start_leaves_nothing_behind(tmp_path, monkeypatch):
    install = tmp_path / "PlaudBridge"
    install.mkdir()
    staging = _frozen_on_windows(monkeypatch, install)
    with pytest.raises(UpdateError, match="did not finish"):
        update.apply_update(_info("http://127.0.0.1:9"))
    assert not staging.exists(), "a failed download was left on disk"

    def blocked(_command):
        raise PermissionError("blocked by policy")

    monkeypatch.setattr(update, "download_and_verify", lambda _info, into: into / "x.zip")
    with pytest.raises(UpdateError, match="blocked by policy"):
        update.apply_update(_info("http://127.0.0.1:9"), spawn=blocked)
    assert not staging.exists()


def test_only_the_windows_build_updates_itself(monkeypatch):
    monkeypatch.setattr(update, "is_frozen", lambda: True)
    monkeypatch.setattr(update.sys, "platform", "linux")
    with pytest.raises(UpdateError, match="only wired for the Windows build"):
        update.apply_update(_info("http://127.0.0.1:9"))


# =========================================================================
# The swap itself, run by PowerShell on a stand-in for the app's folder
# =========================================================================
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
needs_powershell = pytest.mark.skipif(POWERSHELL is None, reason="needs PowerShell")

RUNS = "#!/bin/sh\necho {v} >> \"{log}\"\nexec sleep 6 >/dev/null 2>&1\n"
STOPS = "#!/bin/sh\necho {v} >> \"{log}\"\nexit 3\n"


class Swap:
    """One app folder, one download, and the script run over them."""

    def __init__(self, tmp_path: Path, new_program: str | None = RUNS):
        self.home = tmp_path / "José's apps"
        self.install = self.home / "PlaudBridge"
        self.log = tmp_path / "started.log"
        self.log.touch()
        internal = self.install / "_internal"
        internal.mkdir(parents=True)
        (internal / "version").write_text("old")
        (internal / "gone-in-the-new-one").write_text("old")
        self.program = self.install / "PlaudBridge.exe"
        self.program.write_text(RUNS.format(v="old", log=self.log))
        self.program.chmod(0o755)
        staging = tmp_path / "staging"
        staging.mkdir()
        self.zip = staging / update.ASSET_NAME
        with zipfile.ZipFile(self.zip, "w") as out:
            out.writestr("_internal/version", "new")
            if new_program:
                out.writestr("PlaudBridge.exe", new_program.format(v="new", log=self.log))
        self.script = staging / "apply-update.ps1"
        # A zip made on Windows carries no permission to run, and Linux wants one.
        self.text = update.UPDATER_SCRIPT.replace(
            "function Start-App {", "function Start-App {\n    chmod +x (Join-Path $Install $Exe)")

    def run(self, pid: int, *more: str) -> subprocess.CompletedProcess:
        self.script.write_text(self.text, encoding="ascii")
        command = updater_command(self.script, self.zip, self.install, "PlaudBridge.exe", pid)
        command = [POWERSHELL, *command[1:], "-SettleSeconds", "2", "-Quiet", *more]
        return subprocess.run(command, capture_output=True, text=True, timeout=120)

    def version(self) -> str:
        return (self.install / "_internal" / "version").read_text()

    def started(self) -> list[str]:
        return self.log.read_text().split()

    def folders(self) -> list[str]:
        return sorted(p.name for p in self.home.iterdir())


@pytest.fixture
def ended() -> int:
    """The id of a process that has already finished."""
    done = subprocess.Popen([sys.executable, "-c", ""])
    done.wait()
    return done.pid


@needs_powershell
def test_the_swap_installs_the_new_version_and_starts_it(tmp_path, ended):
    swap = Swap(tmp_path)
    (swap.install / "my notes.txt").write_text("mine")
    done = swap.run(ended)
    assert done.returncode == 0, done.stdout + done.stderr
    assert swap.version() == "new" and swap.started() == ["new"]
    assert not (swap.install / "_internal" / "gone-in-the-new-one").exists(), "two versions mixed"
    assert (swap.install / "my notes.txt").read_text() == "mine", "a person's own file was deleted"
    assert swap.folders() == ["PlaudBridge"]
    assert not swap.zip.parent.exists(), "the download was left on disk"


@needs_powershell
def test_the_swap_waits_for_the_app_to_end(tmp_path):
    swap = Swap(tmp_path)
    app = subprocess.Popen(["sleep", "4"])
    threading.Thread(target=app.wait, daemon=True).start()       # or it stays as a zombie
    began = time.monotonic()
    done = swap.run(app.pid)
    assert done.returncode == 0, done.stdout + done.stderr
    assert time.monotonic() - began > 3
    assert swap.version() == "new"


@needs_powershell
def test_an_app_that_never_ends_is_left_alone(tmp_path):
    swap = Swap(tmp_path)
    app = subprocess.Popen(["sleep", "60"])
    try:
        done = swap.run(app.pid, "-WaitSeconds", "1")
    finally:
        app.kill()
        app.wait()
    assert done.returncode == 1 and "still running" in done.stdout
    assert swap.version() == "old" and swap.folders() == ["PlaudBridge"]
    assert swap.started() == [], "a second copy was started beside the running one"


@needs_powershell
@pytest.mark.parametrize("new_program,says", [
    (None, "has no PlaudBridge.exe"), (STOPS, "closed again as soon as it started")])
def test_a_new_version_that_cannot_run_is_taken_back_out(tmp_path, ended, new_program, says):
    swap = Swap(tmp_path, new_program)
    done = swap.run(ended)
    assert done.returncode == 1 and says in done.stdout, done.stdout + done.stderr
    assert swap.version() == "old" and swap.started()[-1] == "old"
    assert swap.folders() == ["PlaudBridge"]


@needs_powershell
def test_a_swap_that_fails_halfway_puts_the_old_version_back(tmp_path, ended):
    """The worst moment: the old folder has moved away and the new one will not move in."""
    swap = Swap(tmp_path)
    swap.text = swap.text.replace("function Start-App {", """function Move-Item([string]$LiteralPath, [string]$Destination) {
    if ($LiteralPath -like '*.plaud-update') { throw 'held by another program' }
    Microsoft.PowerShell.Management\\Move-Item -LiteralPath $LiteralPath -Destination $Destination
}

function Start-App {""", 1)
    done = swap.run(ended)
    assert done.returncode == 1 and "held by another program" in done.stdout
    assert "back in place" in done.stdout
    assert swap.version() == "old" and swap.started() == ["old"]
    assert swap.folders() == ["PlaudBridge"]


@needs_powershell
def test_a_damaged_download_changes_nothing(tmp_path, ended):
    swap = Swap(tmp_path)
    swap.zip.write_bytes(b"not a zip")
    assert swap.run(ended).returncode == 1
    assert swap.version() == "old" and swap.started() == ["old"]


@needs_powershell
def test_a_folder_that_was_already_called_old_is_not_touched(tmp_path, ended):
    swap = Swap(tmp_path)
    kept = swap.home / "PlaudBridge.old"
    kept.mkdir()
    (kept / "keep").write_text("mine")
    assert swap.run(ended).returncode == 0
    assert (kept / "keep").read_text() == "mine"
    assert swap.folders() == ["PlaudBridge", "PlaudBridge.old"]


# =========================================================================
# The server routes
# =========================================================================
def test_server_check_and_apply_routes(tmp_path, monkeypatch):
    """The page's contract: check offers, apply refuses without an offer."""
    from plaud_bridge.desktop.controller import AppController
    from plaud_bridge.desktop.server import AppServer

    monkeypatch.setenv("PLAUD_BRIDGE_PASSPHRASE", "a-long-enough-desktop-passphrase")
    ROOT = Path(__file__).resolve().parents[1]
    app = AppServer(AppController(base_dir=tmp_path / "home", template_dir=ROOT / "config"))

    # Nothing offered yet: apply must refuse rather than install a stale click.
    refused = app.update_apply()
    assert refused["applied"] is False and "check first" in refused["error"]

    # A canned newer release: the check offers it, and apply then runs into the
    # honest source-checkout refusal (this is not the frozen exe), surfaced as
    # an error string for the page rather than an exception.
    monkeypatch.setattr(
        update, "check_for_update",
        lambda **_kw: _info("http://127.0.0.1:9"),
    )
    offered = app.update_check()
    assert offered["available"] is True and offered["version"] == "v99.0.0"
    result = app.update_apply()
    assert result["applied"] is False and "git pull" in result["error"]

    # The kill switch renders as disabled, not as "up to date".
    monkeypatch.setenv("PLAUD_BRIDGE_NO_UPDATE_CHECK", "1")
    assert app.update_check() == {"available": False, "disabled": True}
