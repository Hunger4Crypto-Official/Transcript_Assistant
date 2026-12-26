"""
Updating the installed app, without ever surprising the person running it.

The shape is check -> tell -> one click, deliberately not silent replacement.
An app that swaps its own executable in the background is a supply-chain attack
with a release schedule, and this tool's whole posture is that nothing happens
to the archive that a person did not visibly choose. So: the page checks GitHub
Releases for a newer version, shows a banner, and only replaces anything when
the person clicks Update -- after the download's SHA-256 has been verified
against the checksum the build published next to it.

Two environmental facts shape the code:

  - The GitHub API needs a token when the repository is private. The check
    reads GITHUB_TOKEN (or PLAUD_BRIDGE_UPDATE_TOKEN) and sends it if present;
    without one, a private repo's check simply reports "cannot check", never a
    crash and never a scary error in the window.
  - A running Windows .exe cannot overwrite itself. The apply step therefore
    stages the verified zip and hands over to a small script that waits for this
    process to end, unpacks beside the app, swaps the two folders, and starts the
    new one -- then the app shuts itself down and lets the script do that. The
    old folder is kept until the new app is running, and put back if it is not.

Checking at all is a network call, which a privacy tool should be loud about:
it sends nothing but the request itself, and PLAUD_BRIDGE_NO_UPDATE_CHECK=1
turns it off entirely.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .. import __version__
from ..logging_setup import get

log = get("update")

DEFAULT_REPO = "Hunger4Crypto-Official/Transcript_Assistant"
ASSET_NAME = "PlaudBridge-windows.zip"
CHECKSUM_ASSET = "PlaudBridge-windows.zip.sha256"
_TIMEOUT = 6.0
_MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024   # the app bundle is large; 4 GiB ceiling


class UpdateError(RuntimeError):
    """Raised when an update cannot be performed honestly."""


@dataclass
class UpdateInfo:
    """One available release, as much as the banner and the apply step need."""

    version: str          # the tag, e.g. "v1.2.0"
    current: str          # what this build reports
    zip_url: str          # where to download the app bundle
    checksum_url: str     # where to download its .sha256, "" if absent
    notes: str = ""       # release body, first lines only


def _parse_version(raw: str) -> tuple[int, ...]:
    """
    "v1.2.3" -> (1, 2, 3). Anything unparseable compares as (0,), so a
    malformed tag can never masquerade as newer than a real version.
    """
    cleaned = raw.strip().lstrip("vV")
    parts: list[int] = []
    for piece in cleaned.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def is_newer(candidate: str, current: str) -> bool:
    return _parse_version(candidate) > _parse_version(current)


def _token() -> str:
    return (
        os.environ.get("PLAUD_BRIDGE_UPDATE_TOKEN", "").strip()
        or os.environ.get("GITHUB_TOKEN", "").strip()
    )


def checks_disabled() -> bool:
    return os.environ.get("PLAUD_BRIDGE_NO_UPDATE_CHECK", "").strip() not in ("", "0")


def _request(url: str, accept: str) -> urllib.request.Request:
    """
    A request to GitHub, with the token when there is one.

    The token is attached so that it is not repeated on a redirect. A private
    download is answered with one, to a storage host that has its own signed link:
    it must not be sent the token, and it refuses a request that carries both.
    """
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "plaud-bridge"})
    if token := _token():
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _api_request(url: str, timeout: float, accept: str = "application/vnd.github+json") -> bytes:
    with urllib.request.urlopen(_request(url, accept), timeout=timeout) as resp:
        return resp.read()


def _asset_url(asset: dict) -> str:
    """
    Where to download a release file from.

    The browser link ignores a token, so on a private repository it is a 404 for
    everybody. With a token the API's own link is used, which honours it.
    """
    return str((asset.get("url") if _token() else "") or asset.get("browser_download_url") or "")


def check_for_update(repo: str | None = None, current: str | None = None,
                     api_base: str | None = None,
                     timeout: float = _TIMEOUT) -> UpdateInfo | None:
    """
    The newest release, when it is newer than this build. None otherwise.

    Soft-fails by design: no network, a private repo without a token, a repo
    with no releases yet -- all of those return None and log at debug. The
    banner's absence is the correct rendering of "could not check", and a
    launch must never be delayed or scared by an update endpoint.
    """
    if checks_disabled():
        return None
    repo = repo or os.environ.get("PLAUD_BRIDGE_UPDATE_REPO", "").strip() or DEFAULT_REPO
    current = current or __version__
    base = (api_base or "https://api.github.com").rstrip("/")

    try:
        raw = _api_request(f"{base}/repos/{repo}/releases/latest", timeout)
        release = json.loads(raw)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            OSError, ValueError) as exc:
        log.debug("update check could not complete: %s", exc)
        return None

    tag = str(release.get("tag_name") or "")
    if not tag or not is_newer(tag, current):
        return None

    zip_url = checksum_url = ""
    for asset in release.get("assets") or []:
        name = str(asset.get("name") or "")
        if name == ASSET_NAME:
            zip_url = _asset_url(asset)
        elif name == CHECKSUM_ASSET:
            checksum_url = _asset_url(asset)
    if not zip_url:
        # A newer tag with no Windows bundle attached is a release for someone
        # else (or still building). Nothing to offer.
        return None

    notes = "\n".join(str(release.get("body") or "").strip().splitlines()[:6])
    return UpdateInfo(version=tag, current=current, zip_url=zip_url,
                      checksum_url=checksum_url, notes=notes)


def download_and_verify(info: UpdateInfo, dest_dir: Path,
                        timeout: float = 60.0) -> Path:
    """
    Fetch the bundle and prove it is the one the build published.

    The checksum comes from a separate asset the CI wrote at build time. A
    mismatch -- truncated download, tampered asset, wrong file -- deletes the
    download and raises; nothing unverified is ever handed to the apply step.
    A release without a checksum asset is refused outright rather than trusted.
    """
    if not info.checksum_url:
        raise UpdateError(
            f"release {info.version} has no {CHECKSUM_ASSET} beside the bundle; "
            "refusing to install an unverifiable download."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / ASSET_NAME

    # What the API needs to be asked for to send the file and not its description.
    raw = "application/octet-stream"
    digest = hashlib.sha256()
    written = 0
    try:
        published = _api_request(info.checksum_url, timeout, raw).decode("utf-8", "replace").split()
        expected = published[0].lower() if published else ""
        if len(expected) != 64:
            raise UpdateError("the published checksum file is malformed; refusing to install.")

        with urllib.request.urlopen(_request(info.zip_url, raw), timeout=timeout) as resp, \
                open(zip_path, "wb") as out:
            while chunk := resp.read(1024 * 1024):
                written += len(chunk)
                if written > _MAX_DOWNLOAD_BYTES:
                    raise UpdateError("the download exceeded the size ceiling; refusing it.")
                digest.update(chunk)
                out.write(chunk)
    except (OSError, http.client.HTTPException) as exc:     # URLError is an OSError
        zip_path.unlink(missing_ok=True)
        raise UpdateError(f"the download did not finish ({exc}). Nothing was installed.") from exc
    except UpdateError:
        zip_path.unlink(missing_ok=True)
        raise

    if digest.hexdigest().lower() != expected:
        zip_path.unlink(missing_ok=True)
        raise UpdateError(
            "the downloaded bundle does not match its published checksum. "
            "Nothing was installed."
        )
    return zip_path


def _install_dir() -> Path:
    """Where the running app lives: the folder holding the frozen executable."""
    return Path(sys.executable).resolve().parent


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


# Runs after this process has ended, so there is no Python left to report an
# error: it says what happened in its own window and leaves a working app behind
# either way. Plain ASCII, and every path arrives as an argument, because Windows
# PowerShell reads a script without a byte order mark in the local code page and
# would garble a folder named after somebody.
UPDATER_SCRIPT = r"""param(
    [Parameter(Mandatory)][int]$AppPid,
    [Parameter(Mandatory)][string]$Zip,
    [Parameter(Mandatory)][string]$Install,
    [Parameter(Mandatory)][string]$Exe,
    [int]$WaitSeconds = 120,
    [int]$SettleSeconds = 8,
    [switch]$Quiet
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# The new app is a program of its own, not a helper of the one that started this.
$env:PYINSTALLER_RESET_ENVIRONMENT = '1'
$new = "$Install.plaud-update"
$old = "$Install.old"
for ($n = 2; Test-Path -LiteralPath $old; $n++) { $old = "$Install.old-$n" }
$swapped = $false

function Start-App {
    Start-Process -FilePath (Join-Path $Install $Exe) -WorkingDirectory $Install -PassThru
}

# Antivirus and search indexers hold a file for a moment after it is written.
function Move-Folder([string]$From, [string]$To) {
    for ($try = 1; ; $try++) {
        try { Move-Item -LiteralPath $From -Destination $To; return }
        catch { if ($try -ge 5) { throw }; Start-Sleep -Seconds 1 }
    }
}

Write-Host 'Updating Plaud Bridge. Do not close this window.'
try {
    # The process id is the only proof that the app has ended. Windows lets a
    # running program be renamed, so a rename that works proves nothing.
    $app = Get-Process -Id $AppPid -ErrorAction SilentlyContinue
    if ($app -and -not $app.WaitForExit($WaitSeconds * 1000)) {
        throw 'the app is still running. Close it and try the update again.'
    }

    if (Test-Path -LiteralPath $new) { Remove-Item -LiteralPath $new -Recurse -Force }
    Expand-Archive -LiteralPath $Zip -DestinationPath $new
    if (-not (Test-Path -LiteralPath (Join-Path $new $Exe) -PathType Leaf)) {
        throw "the download has no $Exe in it."
    }

    Move-Folder $Install $old
    $swapped = $true
    Move-Folder $new $Install

    $started = Start-App
    if ($started.WaitForExit($SettleSeconds * 1000)) {
        throw 'the new version closed again as soon as it started.'
    }
}
catch {
    Write-Host "The update was not installed: $($_.Exception.Message)"
    try {
        if ($swapped) {
            if (Test-Path -LiteralPath $Install) { Move-Folder $Install $new }
            Move-Folder $old $Install
        }
        if (Test-Path -LiteralPath $new) {
            Remove-Item -LiteralPath $new -Recurse -Force -ErrorAction SilentlyContinue
        }
        if (-not (Get-Process -Id $AppPid -ErrorAction SilentlyContinue)) { Start-App | Out-Null }
        Write-Host 'The version you had is back in place.'
    }
    catch {
        Write-Host "It could not be put back by itself: $($_.Exception.Message)"
        Write-Host "The version you had is in $old. Rename that folder to $Install."
    }
    if (-not $Quiet) { Read-Host 'Press Enter to close this window' | Out-Null }
    exit 1
}

# Anything a person kept in the app's folder moves across. Whatever cannot be
# moved stays where it is, and then so does the folder.
try {
    Get-ChildItem -LiteralPath $old -Force | ForEach-Object {
        if (-not (Test-Path -LiteralPath (Join-Path $Install $_.Name))) {
            Move-Item -LiteralPath $_.FullName -Destination $Install
        }
    }
    Remove-Item -LiteralPath $old -Recurse -Force
}
catch { Write-Host "The previous version is still in $old. You can delete it." }
Remove-Item -LiteralPath (Split-Path -Parent $Zip) -Recurse -Force -ErrorAction SilentlyContinue
exit 0
"""


def updater_command(script: Path, zip_path: Path, install_dir: Path, exe_name: str,
                    pid: int) -> list[str]:
    """The command that runs the updater script for this process and this folder."""
    return [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
        "-AppPid", str(pid), "-Zip", str(zip_path),
        "-Install", str(install_dir), "-Exe", exe_name,
    ]


def _refuse_if_recordings_live_in(install_dir: Path, data_dir: Path) -> None:
    """The folder is about to be replaced, so an archive inside it has to be moved first."""
    data_dir = data_dir.resolve()
    if data_dir == install_dir or install_dir in data_dir.parents:
        raise UpdateError(
            f"your recordings are kept inside the app's own folder ({data_dir}), which an "
            "update replaces. Nothing was changed. Unzip the new version into a different "
            "folder and start it from there; it opens the same recordings."
        )


def apply_update(info: UpdateInfo, *, data_dir: Path | None = None, spawn=None) -> str:
    """
    Download, verify, and hand off to the updater script. Returns a short
    human-readable line for the page. Refuses anywhere it cannot finish the
    job honestly: a source checkout updates with `git pull`, not a zip, and a
    non-Windows build has no updater script to run.

    `spawn` exists for tests: it receives the command instead of subprocess
    starting a real PowerShell window.
    """
    if not is_frozen():
        raise UpdateError(
            "this is a source checkout, not the packaged app. Update with: git pull"
        )
    if not sys.platform.startswith("win"):
        raise UpdateError("self-update is only wired for the Windows build.")
    install_dir = _install_dir()
    if data_dir is not None:
        _refuse_if_recordings_live_in(install_dir, data_dir)

    staging = Path(tempfile.mkdtemp(prefix="plaud-update-"))
    try:
        zip_path = download_and_verify(info, staging)
        script = staging / "apply-update.ps1"
        script.write_text(UPDATER_SCRIPT, encoding="ascii")
        command = updater_command(script, zip_path, install_dir, Path(sys.executable).name,
                                  os.getpid())
        if spawn is not None:
            spawn(command)
        else:  # pragma: no cover - a real new window, which only Windows has
            subprocess.Popen(
                command,
                # Not inside the folder that is about to be moved.
                cwd=str(staging.parent),
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                close_fds=True,
            )
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise UpdateError(f"the update could not be started ({exc}).") from exc
    except UpdateError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log.info("update to %s staged; handing off to the updater script", info.version)
    return f"updating to {info.version}; the app will restart itself"
