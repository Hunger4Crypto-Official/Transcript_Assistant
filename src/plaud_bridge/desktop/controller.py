"""
The engine behind the clickable app.

`AppController` is everything the desktop front end needs, with no window and no
web server in it, so it can be driven by a real UI and by a test the same way.
It owns four jobs and nothing else:

  1. Decide where the config and data live for an installed app, and lay down a
     working config from the shipped template on first run.
  2. Switch the analysis "brain" between fully-offline (a local model) and a free
     cloud key -- by choosing which LLM providers the chain may use, which is the
     same lever `pipeline.yaml` already exposes.
  3. Run a preflight (the same questions `run.py doctor` asks) so a person sees
     "you still need X" in the window rather than a stack trace.
  4. Take the audio a person picked, run it through the real `Pipeline`, and
     render the digest they came for.

It deliberately reuses `Config`, `Pipeline`, and `DigestBuilder` unchanged. A
front end that reimplemented any of that would be a second, weaker copy of the
rules this whole tool exists to enforce -- the locality locks, the consent gate,
the encrypted vault -- and those must have exactly one implementation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum, StrEnum
from pathlib import Path

import yaml

from .. import hardware
from ..archive import APP_DIGEST_TITLE, remove_app_digest
from ..config import Config
from ..dates import FROM_PERSON, parse_given
from ..digest import DigestBuilder, DigestOptions
from ..http_util import open_url
from ..locking import run_lock
from ..logging_setup import get
from ..memory import MemoryStore
from ..policy import is_personal, profile_ids
from ..storage import Vault, VaultError

log: logging.Logger = get("desktop")


class Brain(StrEnum):
    """Which providers the analysis is allowed to use."""

    OFFLINE = "offline"   # a local model only; nothing leaves the machine
    CLOUD = "cloud"       # a free cloud key; only for profiles that permit cloud

    @property
    def label(self) -> str:
        return "Offline (fully private)" if self is Brain.OFFLINE else "Free cloud key"


# Which LLM providers each brain permits. The pipeline's own compliance gate is
# still the final word: a locked profile (father/husband) forces local even when
# CLOUD is chosen, because build_llm_chain removes cloud providers under a local
# veto. So CLOUD is "cloud allowed where policy permits", never "cloud always".
_BRAIN_PROVIDERS: dict[Brain, list[str]] = {
    Brain.OFFLINE: ["local"],
    Brain.CLOUD: ["groq", "local"],
}

PASSPHRASE_ENV = "PLAUD_BRIDGE_PASSPHRASE"
GROQ_KEY_ENV = "GROQ_API_KEY"


class LocalLLMStatus(Enum):
    """What a probe of the local model server actually found."""

    NOT_RUNNING = "not_running"     # nothing answering at the configured port
    MODEL_MISSING = "model_missing"  # server up, configured model not pulled
    READY = "ready"                  # server up and the model is there


def _same_model(configured: str, listed: str) -> bool:
    """
    Ollama's `:latest` is implicit: `ollama pull llama3` lists as
    `llama3:latest`, so a person who configured the bare name has the model and
    must not be told to pull it again. Any other tag difference is a real
    difference -- `llama3.3` is not `llama3.3:70b`.
    """
    def canon(name: str) -> str:
        return name[:-len(":latest")] if name.endswith(":latest") else name

    return canon(configured) == canon(listed)


def probe_local_llm(base_url: str, model: str,
                    timeout: float = 2.0) -> tuple[LocalLLMStatus, str]:
    """
    Ask the local model server what is actually true, not what config hopes.

    The provider's own `available()` only reads config -- it cannot tell "Ollama
    was never installed" from "Ollama is up but the model was never pulled",
    and those need different fixes typed by a person who may have never used a
    terminal for anything else. So this makes one real request to the OpenAI-
    compatible model list (`GET <base_url>/models`, which ollama, vLLM and
    llama.cpp all serve) and turns the answer into the exact command to run.

    The timeout is short on purpose: this runs inside the preflight a window is
    waiting on, and a dead route must come back as a red line in a couple of
    seconds, never as a hung UI.
    """
    # An HTTP error is a server talking, so it counts as "up, model unconfirmed":
    # the pull command is still the likely fix, and "install Ollama" would be
    # flatly wrong advice.
    listed = _listed_models(base_url, timeout)
    if listed is None:
        # Connection refused, no route, or nothing answered in time: for the
        # person's purposes the server does not exist.
        return (
            LocalLLMStatus.NOT_RUNNING,
            "Ollama is not installed or not running -- install from ollama.com, "
            f"then run: ollama pull {model}",
        )

    if any(_same_model(model, name) for name in listed):
        return LocalLLMStatus.READY, f"ready: local model '{model}' is loaded"
    return (
        LocalLLMStatus.MODEL_MISSING,
        f"Ollama is running but the model '{model}' is not pulled -- "
        f"run: ollama pull {model}",
    )


@dataclass
class PreflightItem:
    """One line of the readiness check, shaped for a UI to colour."""

    ok: bool
    fatal: bool
    name: str
    detail: str


def default_base_dir() -> Path:
    """
    Where an installed app keeps its config and data.

    A per-user, writable location, because the folder the .exe sits in may be
    read-only (Program Files) and two people on one machine should not share a
    vault. `PLAUD_BRIDGE_HOME` overrides it for anyone who wants the data on an
    external drive.
    """
    override = os.environ.get("PLAUD_BRIDGE_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform.startswith("win"):
        root = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
        return Path(root) / "PlaudBridge"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PlaudBridge"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "PlaudBridge"


# The one Groq model earlier versions shipped, shut down by Groq on 2026-08-16,
# and what replaces it. Every installed copy of the config still names it.
_CONFIG_REVISION = 2
_RETIRED_GROQ = {
    "model": "llama-3.3-70b-versatile",
    "usd_per_million_input_tokens": 0.59,
    "usd_per_million_output_tokens": 0.79,
}
_CURRENT_GROQ = {
    "model": '"openai/gpt-oss-120b"',
    "usd_per_million_input_tokens": "0.33",
    "usd_per_million_output_tokens": "0.71",
}


def _replace_text(path: Path, text: str) -> None:
    """Write a file so that it is always whole, old or new."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sized(model: str, advice: str) -> str:
    """The advice to fetch a model, or to pick another when this computer cannot run it."""
    machine = hardware.detect()
    tier = hardware.too_big(model, machine)
    if tier is None:
        return advice
    for fetch in (f", then run: ollama pull {model}", f" -- run: ollama pull {model}"):
        advice = advice.replace(fetch, ".")
    return (f"{advice} The configured model, {model}, needs about {tier.ram_gb} GB of memory, and "
            f"this computer has {machine.describe()}. Choose a smaller one under Local models.")


def _seen(plan) -> str:
    """A name for exactly this retention plan. Another plan has another one."""
    body = [[i.recording_id, i.kind, i.expires_at] for i in plan.leftovers + plan.items]
    return hashlib.sha256(json.dumps([body, sorted(plan.derived), plan.audit_rows]).encode()
                          ).hexdigest()


def _listed_models(base_url: str, timeout: float = 2.0) -> list[str] | None:
    """The models a local server says it has, or None when nothing is answering."""
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/models", method="GET")
        with open_url(req, timeout, direct=True) as resp:
            body = resp.read()
    except urllib.error.HTTPError:
        return []           # something is listening, and does not keep a list
    except (OSError, ValueError):
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
        entries = payload.get("data") if isinstance(payload, dict) else None
        return sorted(str(e["id"]) for e in entries or [] if isinstance(e, dict) and e.get("id"))
    except ValueError:
        return []


def scratch_file(cfg: Config) -> Path:
    """A new empty file in the work folder, which is on the same disk as the inbox."""
    cfg.path("work").mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix="upload-", dir=cfg.path("work"))
    os.close(handle)
    return Path(name)


def _parsed(text: str):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None


def _updated_config(text: str) -> str | None:
    """
    An installed pipeline.yaml with the retired Groq model replaced, or None.

    None means leave the file alone: it has had this update, it never named the
    retired model, or it is laid out in a way this cannot edit safely. Edited a
    line at a time rather than parsed and rewritten, because the comments and
    the ordering are the person's. A rate moves only if it is still the one that
    shipped; a rate somebody corrected is theirs.
    """
    if _RETIRED_GROQ["model"] not in text:
        return None     # the ordinary case, on every launch after the first
    before = _parsed(text)
    try:
        groq = before["llm"]["groq"]
        if int(before.get("revision", 1)) >= _CONFIG_REVISION or groq["model"] != _RETIRED_GROQ["model"]:
            return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None

    section = block = ""
    out: list[str] = []
    for line in text.splitlines():
        if top := re.match(r"([A-Za-z_]+):", line):
            section, block = top.group(1), ""
        elif nested := re.match(r" +([A-Za-z_]+):\s*(?:#.*)?$", line):
            block = nested.group(1)
        setting = re.match(r"( +)([A-Za-z_]+):\s*([^#]*?)(\s*#.*)?$", line)
        if section == "llm" and block == "groq" and setting:
            indent, key, _value, comment = setting.groups()
            if key in _RETIRED_GROQ and groq.get(key) == _RETIRED_GROQ[key]:
                out.append(f"{indent}{key}: {_CURRENT_GROQ[key]}{comment or ''}")
                if key == "model" and "reasoning_effort" not in groq:
                    out.append(f'{indent}reasoning_effort: "low"')
                continue
        out.append(line)
        if section == "version" and top:
            out.append(f"revision: {_CONFIG_REVISION}")
    updated = "\n".join(out) + "\n"

    # Trust the parser, not the regexes: the only differences allowed are the
    # ones intended.
    expected = {**before, "revision": _CONFIG_REVISION}
    expected["llm"] = {**before["llm"], "groq": {"reasoning_effort": "low", **groq, **{
        key: yaml.safe_load(_CURRENT_GROQ[key])
        for key, old in _RETIRED_GROQ.items() if groq.get(key) == old
    }}}
    return updated if _parsed(updated) == expected else None


def _bundled_config_template() -> Path:
    """
    The read-only config that ships inside the app.

    PyInstaller unpacks bundled data under `sys._MEIPASS`; a normal checkout has
    it at the repository root. Either way it is the pristine copy that seeds a
    new install, never the one a person edits.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "config"
        if candidate.is_dir():
            return candidate
    # src/plaud_bridge/desktop/controller.py -> repo root is three parents up.
    return Path(__file__).resolve().parents[3] / "config"


class AppController:
    def __init__(self, base_dir: Path | str | None = None,
                 template_dir: Path | str | None = None):
        self.base_dir = Path(base_dir).expanduser() if base_dir else default_base_dir()
        self.config_dir = self.base_dir / "config"
        self._template_dir = Path(template_dir) if template_dir else _bundled_config_template()
        self._inbox_lock = threading.Lock()

    # ---- first run ------------------------------------------------------
    def ensure_installed(self) -> None:
        """
        Lay down a working config from the template if this is a fresh install.

        Copies rather than symlinks, so the person owns their profiles and an app
        update never silently rewrites the keywords they tuned. If a config is
        already here, it is left as it is, with one exception: a setting that
        shipped with the app and has since stopped working at the provider is
        updated once, with the previous file kept beside it.
        """
        if (self.config_dir / "pipeline.yaml").exists():
            self._update_installed_config()
            return
        if not (self._template_dir / "pipeline.yaml").exists():
            raise FileNotFoundError(
                f"cannot find the bundled config template at {self._template_dir}. "
                "The app was packaged without its config."
            )
        self.base_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self._template_dir, self.config_dir, dirs_exist_ok=True)

    def _update_installed_config(self) -> None:
        path = self.config_dir / "pipeline.yaml"
        try:
            text = path.read_text(encoding="utf-8")
            updated = _updated_config(text)
            if updated is None:
                return
            shutil.copy2(path, path.with_name("pipeline.yaml.before-update"))
            _replace_text(path, updated)
        except (OSError, UnicodeDecodeError) as exc:
            # The old file still loads, and the readiness check says what is
            # wrong with it. Failing to improve it is not a reason to not start.
            log.warning("could not update the installed config: %s", exc)
            return
        log.info("updated the installed config: llm.groq.model was retired by the provider")

    # ---- secrets --------------------------------------------------------
    def set_passphrase(self, passphrase: str) -> None:
        """Hand the vault its key for this session. Never written to disk here."""
        os.environ[PASSPHRASE_ENV] = passphrase or ""

    def set_groq_key(self, key: str) -> None:
        os.environ[GROQ_KEY_ENV] = (key or "").strip()

    def secrets_set(self) -> dict[str, bool]:
        """Which of the two this session holds. Never what they are."""
        return {"passphrase": bool(os.environ.get(PASSPHRASE_ENV, "").strip()),
                "groq_key": bool(os.environ.get(GROQ_KEY_ENV, "").strip())}

    def lock(self) -> None:
        """Forget both, until somebody types them again."""
        self.set_passphrase("")
        self.set_groq_key("")

    # ---- config with a chosen brain ------------------------------------
    def load_config(self, brain: Brain) -> Config:
        """
        The working config, with the LLM chain narrowed to the chosen brain.

        The providers list is the only thing overridden, in memory, so nothing
        else the person configured is touched and the on-disk file is not
        rewritten on every run. ASR already carries its own local fallback, so it
        is left alone.
        """
        self.ensure_installed()
        cfg = Config.load(self.config_dir, root=self.base_dir)
        llm = cfg._d.setdefault("llm", {})
        llm["providers"] = list(_BRAIN_PROVIDERS[brain])
        if brain is Brain.OFFLINE:
            # The template ships llm.local disabled so the CLI never assumes a
            # server nobody started. In the app, flipping the switch to Offline
            # IS that decision -- leaving the flag off would mean the offline
            # brain only works for someone who hand-edits pipeline.yaml, which
            # is exactly the person this window exists to spare. In-memory
            # only, like the providers list above.
            llm.setdefault("local", {})["enabled"] = True
        # The settle window exists so `watch` does not grab a file another program
        # is still copying. The app copies each picked file to completion before
        # it processes, so here it would only add a few seconds of "nothing is
        # happening" after the button is pressed. Zero it for the app's one-shot run.
        cfg._d.setdefault("ingest", {})["settle_seconds"] = 0
        cfg.ensure_dirs()
        remove_app_digest(cfg)
        return cfg

    # ---- readiness ------------------------------------------------------
    def preflight(self, brain: Brain) -> list[PreflightItem]:
        """
        The same questions `doctor` asks, shaped for a window.

        Returns one item per check. `fatal` marks the ones that stop a run;
        the UI shows those red and keeps the Process button disabled until they
        clear.
        """
        items: list[PreflightItem] = []
        cfg = self.load_config(brain)

        # ffmpeg -- required for any audio at all.
        try:
            from ..audio import AudioPreparer

            AudioPreparer(cfg).check_tools()
            items.append(PreflightItem(True, False, "ffmpeg", "found"))
        except Exception as exc:  # noqa: BLE001
            items.append(PreflightItem(
                False, True, "ffmpeg",
                "not found. Audio needs it. " + str(exc).splitlines()[0][:120],
            ))

        # A local ASR is required or father/husband recordings cannot run.
        from ..asr.registry import build_asr_chain

        local_asr, why_not = False, ""
        for provider in build_asr_chain(cfg, cfg.glossary):
            ok, why = provider.available()
            if not provider.is_cloud:
                local_asr, why_not = local_asr or ok, why
        items.append(PreflightItem(
            local_asr, False, "local transcription",
            "ready" if local_asr
            else f"not ready (needed for private recordings). {why_not}".strip(),
        ))

        from ..diarize.engine import _available as speaker_labels

        separates, why_one_voice = speaker_labels(cfg)
        items.append(PreflightItem(
            separates, False, "speaker labels",
            "ready" if separates else
            "not available, so everybody in an audio recording is one voice. A client call is "
            "then held for you to listen to and release, because the app cannot tell who agreed. "
            + ("This app does not include them; its guide says how to add them."
               if getattr(sys, "frozen", False) else f"({why_one_voice})"),
        ))

        if cfg.get("compliance.read_every_opening", False):
            items.append(PreflightItem(
                True, False, "client calls",
                "every one is held until you have read how it starts (compliance.read_every_opening)",
            ))

        # An analysis brain the chosen mode can actually reach.
        if brain is Brain.OFFLINE:
            # For offline, config alone cannot answer "will this run": the
            # provider's available() reads config and would call a dead Ollama
            # "ready". Probe the real server so the red line names the one
            # command that fixes it, not a generic shrug.
            base_url = str(cfg.get("llm.local.base_url", "") or "")
            model = str(cfg.get("llm.local.model", "") or "")
            if base_url and model:
                status, detail = probe_local_llm(base_url, model)
                if status is not LocalLLMStatus.READY:
                    detail = _sized(model, detail) + " Or switch to the free cloud key."
                items.append(PreflightItem(
                    status is LocalLLMStatus.READY, True,
                    "analysis brain (offline)", detail,
                ))
            else:
                items.append(PreflightItem(
                    False, True, "analysis brain (offline)",
                    "llm.local in pipeline.yaml is missing base_url or model, "
                    "so there is nothing to probe. Restore those keys, or "
                    "switch to the free cloud key.",
                ))
        else:
            from ..llm.registry import build_llm_chain

            # A key being set says nothing about whether the model behind it is
            # still served, so the provider is asked, the same way offline asks
            # Ollama. "Could not ask" is shown as exactly that and does not stop
            # a run: being offline for a moment is not a configuration problem.
            reachable, unasked, problems = [], [], []
            for provider in build_llm_chain(cfg):
                if not provider.available()[0]:
                    continue
                confirmed, detail = (
                    provider.confirm_model() if provider.is_cloud else (True, ""))
                if confirmed:
                    reachable.append(provider.name)
                else:
                    (unasked if confirmed is None else problems).append(detail)
            if reachable:
                items.append(PreflightItem(
                    True, False, f"analysis brain ({brain.value})",
                    "ready: " + ", ".join(reachable),
                ))
            elif unasked:
                items.append(PreflightItem(
                    False, False, "analysis brain (cloud)",
                    "; ".join(unasked) + ". Check the internet connection.",
                ))
            elif problems:
                items.append(PreflightItem(
                    False, True, "analysis brain (cloud)",
                    "; ".join(problems) + " Or switch to offline.",
                ))
            else:
                items.append(PreflightItem(
                    False, True, "analysis brain (cloud)",
                    "no free cloud key set. Paste a Groq key, or switch to offline.",
                ))

            whole, detail = self._cloud_reach(cfg)
            items.append(PreflightItem(whole, False, "private recordings", detail))

        # A passphrase, or the vault refuses to write anything sensitive.
        vault = Vault.for_config(cfg)
        usable = vault.ready()[0]
        long_enough, why = vault.configured()
        if not os.environ.get(PASSPHRASE_ENV, "").strip():
            detail = "not set. It encrypts private recordings; there is no recovery."
        elif not long_enough:
            detail = why.replace(PASSPHRASE_ENV, "the passphrase")
        elif not usable:
            detail = ("this is not the passphrase your vault was made with, so nothing can be "
                      "saved. Check it for a typo; Show what I typed helps.")
        elif vault.is_new():
            detail = ("set. This is a new vault, so it is locked to this passphrase from the "
                      "first recording on. Keep it somewhere safe.")
        else:
            detail = "set, and it opens your vault"
        items.append(PreflightItem(usable, True, "passphrase", detail))
        return items

    def vault_is_new(self) -> bool:
        """Whether the passphrase typed next becomes the vault's, so is worth typing twice."""
        return Vault.for_config(self.load_config(Brain.CLOUD)).is_new()

    def is_ready(self, brain: Brain) -> bool:
        return not any(i.fatal and not i.ok for i in self.preflight(brain))

    def _cloud_reach(self, cfg: Config) -> tuple[bool, str]:
        """
        Whether everything can be analysed with the cloud brain, and if not, what cannot.

        Said before a run, because afterwards it looks like the app did nothing:
        the recording is there, and its analysis is empty.
        """
        private = [p.name for p in cfg.profiles.values()
                   if p.hard_local_only or not p.allow_cloud_llm]
        if not private:
            return True, "every profile may use the cloud key"
        detail = ""
        if cfg.get("llm.local.enabled"):
            status, detail = probe_local_llm(
                str(cfg.get("llm.local.base_url", "") or ""),
                str(cfg.get("llm.local.model", "") or ""),
            )
            if status is LocalLLMStatus.READY:
                return True, f"analysed on this machine. {detail}"
            detail = _sized(str(cfg.get("llm.local.model", "") or ""), detail)
        permitted = [p.name for p in cfg.profiles.values() if p.name not in private]
        return False, (
            f"the cloud key is only ever used for: {', '.join(permitted) or 'nothing'}, and "
            "only when the file is named after that profile, because without a local model "
            "nothing can confirm what a recording is. "
            f"{', '.join(private)} recordings will be transcribed and stored, but not "
            "analysed, until a local model is running. Then use Re-analyse in the Library, "
            f"with Offline chosen here. {detail}"
        ).strip()

    # ---- doing the work -------------------------------------------------
    def add_files(self, paths: list[Path | str]) -> list[Path]:
        """Copy the audio a person picked into the inbox. Returns what landed."""
        cfg = self.load_config(Brain.CLOUD)  # brain is irrelevant to where files go
        inbox = cfg.path("inbox")
        landed: list[Path] = []
        for raw in paths:
            src = Path(raw)
            if not src.is_file():
                continue
            if src.resolve().parent == inbox.resolve():
                landed.append(src)      # already where it is going
                continue
            tmp = scratch_file(cfg)
            shutil.copy2(src, tmp)
            taken = self.take_in(src.name, tmp)
            if taken["saved"]:
                landed.append(inbox / taken["saved"])
        return landed

    def take_in(self, name: str, tmp: Path, modified: float | None = None) -> dict:
        """
        Move one uploaded file into the inbox, and say what became of it.

        Never over another file: phone recorders reuse names, and the second
        "Recording.m4a" used to replace the first. `modified` is the file's own
        date, in seconds, which an upload would otherwise lose. `tmp` is gone
        afterwards, whichever way this went.
        """
        from ..db import Database

        cfg = self.load_config(Brain.CLOUD)
        inbox = cfg.path("inbox")
        try:
            if modified is not None and 0 < modified <= time.time() + 86_400:
                os.utime(tmp, (modified, modified))
            content = Vault.fingerprint(tmp)
            db = Database(cfg.path("database"))
            try:
                known = db.by_hash(content)
            finally:
                db.close()
            # A failed one is wanted: its original may be what went missing.
            if known and known["stage"] in ("complete", "quarantined"):
                return {"saved": "", "known": known["id"], "name": name, "note": (
                    "already in the Library" if known["stage"] == "complete"
                    else "already here, held for review")}
            with self._inbox_lock:
                dest, copy = inbox / name, 1
                while dest.exists():
                    if Vault.fingerprint(dest) == content:
                        return {"saved": dest.name, "known": "", "name": name,
                                "note": "already waiting"}
                    copy += 1
                    dest = inbox / f"{Path(name).stem} ({copy}){Path(name).suffix}"
                os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        return {"saved": dest.name, "known": "", "name": name, "note": (
            f"saved as {dest.name}, because another file has that name"
            if dest.name != name else "added")}

    def process(self, brain: Brain,
                progress: Callable[[str], None] | None = None,
                only: Path | None = None) -> dict:
        """
        Run everything waiting in the inbox through the real pipeline.

        `progress` is called with human-readable lines a window can show. The
        return is a small summary dict: processed, quarantined, failed, and what
        the run cost. The Pipeline does the actual work; this only narrates it.
        """
        from ..pipeline import Pipeline

        say = progress or (lambda _msg: None)
        cfg = self.load_config(brain)
        pipe = Pipeline(cfg)
        try:
            say(f"Starting ({brain.label})...")
            if brain is Brain.CLOUD:
                whole, detail = self._cloud_reach(cfg)
                if not whole:
                    say(f"Note: {detail}")
            stats = pipe.run(only=only)
            for problem in pipe.problems:
                say(problem)
            if not (stats.busy or stats.processed or stats.quarantined or stats.failed or stats.skipped):
                say("Nothing is waiting in the inbox. Pick a recording first.")
            say(
                f"Done: {stats.processed} processed, "
                f"{stats.quarantined} held for review, {stats.failed} failed"
                + (f", {stats.analysis_failed} stored without an analysis."
                   if stats.analysis_failed else ".")
            )
            return self._summary(stats)
        finally:
            pipe.close()

    @staticmethod
    def _summary(stats) -> dict:
        return {
            "processed": stats.processed,
            "quarantined": stats.quarantined,
            "failed": stats.failed,
            "analysis_failed": stats.analysis_failed,
            "skipped": stats.skipped,
            "cost_usd": round(stats.cost_usd, 4),
        }

    def retry(self, recording_id: str, brain: Brain,
              progress: Callable[[str], None] | None = None) -> dict:
        """
        Process one failed recording again.

        A recording that fails is left in the inbox, so this finds it there by
        its content rather than trusting a name that may since have been reused.
        """
        _cfg, db, archive, _vault = self._stores()
        try:
            waiting = archive.inbox_copies(recording_id)
        finally:
            db.close()
        if not waiting:
            raise FileNotFoundError(
                "that recording's file is no longer in the inbox. Pick it again above.")
        return self.process(brain, progress, only=waiting[0])

    def reanalyse(self, brain: Brain, recording_id: str = "",
                  progress: Callable[[str], None] | None = None) -> dict:
        """Redo one recording's analysis from its transcript, or every failed one."""
        from ..pipeline import Pipeline

        say = progress or (lambda _msg: None)
        pipe = Pipeline(self.load_config(brain))
        try:
            say(f"Re-analysing from the stored transcript ({brain.label})...")
            stats = pipe.reanalyse([recording_id] if recording_id else None)
            for problem in pipe.problems:
                say(problem)
            say(f"Done: {stats.processed} re-analysed, "
                f"{stats.failed + stats.analysis_failed} still without a full analysis"
                + (f", {stats.quarantined} now held for review." if stats.quarantined else "."))
            return self._summary(stats)
        finally:
            pipe.close()

    def digest_html(self, *, days: int = 3650, include_personal: bool = False) -> str:
        """
        The digest a person came for, as a page, held in memory and nowhere else.

        Defaults to a long window and work profiles only -- the same default the
        CLI keeps, so a personal recording is not folded into a document meant to
        be glanced at over someone's shoulder unless it is asked for. Rendered
        through the builder's own HTML path so the charts come with it.

        It used to be written to the outbox first. That left decrypted client and
        family content in an ordinary file after every look at it.
        """
        cfg, db, _archive, vault = self._stores()
        try:
            return DigestBuilder(cfg, db, vault=vault).render_html(
                DigestOptions(
                    days=days, include_personal=include_personal,
                    max_items=int(cfg.get("digest.max_items_per_section", 40)),
                ),
                title=APP_DIGEST_TITLE,
            )
        finally:
            db.close()

    # ---- everything the tabs drive --------------------------------------
    #
    # Each of these opens the index, does one read or one narrow write through
    # the same engine code the CLI uses, and returns plain dicts a page can
    # render. None of them cache: the app is a viewer over live state, and a
    # stale list of quarantined recordings is how someone releases the wrong
    # one. The db handle is opened and closed per call -- SQLite is fine with
    # that, and it keeps the server free of connection lifetime bugs.

    def _stores(self):
        """(cfg, db, archive, vault) for one read; caller closes db."""
        from ..archive import Archive
        from ..db import Database

        cfg = self.load_config(Brain.CLOUD)
        db = Database(cfg.path("database"))
        vault = Vault.for_config(cfg)
        return cfg, db, Archive(cfg, db, vault), vault

    def recordings(self, *, limit: int = 50, offset: int = 0, name: str = "",
                   profile: str = "", stage: str = "") -> dict:
        """
        One page of the library, newest first, and how many there are in all.

        The count is the point. The page used to stop at fifty without a word,
        which made everything older unreachable and looked like all there was.
        """
        cfg, db, _archive, _vault = self._stores()
        try:
            chosen = {"profile_id": profile or None, "stage": stage or None,
                      "search": name or None}
            rows = db.query(limit=limit, offset=offset, **chosen)
            total = db.count_recordings(**chosen)
            unanalysed = set(db.failed_analyses())
        finally:
            db.close()
        return {
            "recordings": [self._library_row(cfg, row, unanalysed) for row in rows],
            "total": total, "offset": offset,
            "profiles": [{"id": p.id, "name": p.name} for p in cfg.profiles.values()],
        }

    def recent_recordings(self, limit: int = 50) -> list[dict]:
        """The first page of the library, without the count."""
        return self.recordings(limit=limit)["recordings"]

    def recording(self, recording_id: str) -> dict | None:
        """One library row, for opening the player from somewhere else."""
        cfg, db, _archive, _vault = self._stores()
        try:
            row = db.row(recording_id)
            unanalysed = set(db.failed_analyses())
        finally:
            db.close()
        return self._library_row(cfg, row, unanalysed) if row else None

    @staticmethod
    def _library_row(cfg: Config, row: dict, unanalysed: set[str]) -> dict:
        payload = json.loads(row["payload_json"])
        when = row["recorded_at"] or row["ingested_at"] or ""
        return {
            "id": row["id"],
            "name": row["source_name"],
            "when": when[:16].replace("T", " "),
            # The day where this computer is, which is the one a person corrects.
            "day": datetime.fromisoformat(when).astimezone().date().isoformat() if when else "",
            "date_source": payload.get("date_source") or "",
            "minutes": round(float(row["duration_seconds"] or 0) / 60.0, 1),
            "profile": row["governing_profile"] or "unfiled",
            "personal": is_personal(cfg, profile_ids(payload, row)),
            "stage": row["stage"],
            "encrypted": bool(row["encrypted"]),
            "analysis_failed": row["id"] in unanalysed,
            "error": (payload.get("errors") or [""])[-1] if row["stage"] == "failed" else "",
        }

    def _alone(self, cfg: Config, work: Callable[[], dict]) -> dict:
        """Do something that changes the archive, unless a run is using it."""
        with run_lock(cfg.path("work")) as alone:
            if not alone:
                return {"ok": False, "error": (
                    "recordings are being processed right now. Try again when that has finished.")}
            return work()

    def set_date(self, recording_id: str, day: str) -> dict:
        """
        Correct when a recording was made, and everything counted from it.

        How long it is kept runs from this date, so the answer says what a
        correction has just made due. Nothing is deleted here.
        """
        try:
            when = parse_given(day)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if "T" not in day and " " not in day.strip():
            when += timedelta(hours=12)     # noon, so no time zone makes it another day
        cfg, db, archive, vault = self._stores()

        def work() -> dict:
            payload = db.load(recording_id)
            if payload is None:
                return {"ok": False, "error": "no such recording"}
            db.set_recorded_at(recording_id, when, FROM_PERSON)
            db.audit("date_corrected", f"{payload.get('recorded_at')} -> {when.isoformat()}",
                     recording_id, actor="human")
            overdue = []
            if payload.get("stage") == "complete":
                overdue = self._recount(cfg, db, recording_id, when)
                record = archive.full_record(db.row(recording_id))
                store = MemoryStore(cfg, vault)
                if record and store.forget_recording(recording_id):
                    store.update_from_record(record)
            return {"ok": True, "error": "", "note": (
                f"Its {' and '.join(overdue)} is now past how long this profile keeps it, and "
                "will be on the list the next time you clear out what has expired."
            ) if overdue else ""}

        try:
            return self._alone(cfg, work)
        finally:
            db.close()

    @staticmethod
    def _recount(cfg: Config, db, recording_id: str, when: datetime) -> list[str]:
        """Start each artifact's retention from `when`. Returns the kinds now overdue."""
        from ..compliance import RetentionSweeper

        sweeper = RetentionSweeper(cfg, db)
        governing = (db.row(recording_id) or {}).get("governing_profile") or "unfiled"
        overdue = []
        for art in db.artifacts_for(recording_id):
            until = sweeper.expires_at(art["kind"], cfg.profile(governing), when)
            db.record_artifact(recording_id, art["kind"], art["path"],
                               bool(art["encrypted"]), until)
            if until and until <= datetime.now(UTC):
                overdue.append({"audio": "original", "source": "original"}.get(
                    art["kind"], art["kind"]))
        return overdue

    def forget_plan(self, recording_id: str) -> dict:
        """What deleting one recording would remove. Changes nothing."""
        _cfg, db, archive, _vault = self._stores()
        try:
            payload = db.load(recording_id)
            if payload is None:
                return {"ok": False, "error": "no such recording"}
            return {"ok": True, "error": "", "name": payload.get("source_name", ""),
                    "files": len(archive.plan_forget(recording_id)),
                    "quoted_in": [p.name for p in archive.derived_files(recording_id)]}
        finally:
            db.close()

    def forget(self, recording_id: str) -> dict:
        """Delete one recording permanently, the way `forget` does."""
        cfg, db, archive, _vault = self._stores()

        def work() -> dict:
            if db.load(recording_id) is None:
                return {"ok": False, "error": "no such recording"}
            removed, failures = archive.forget(recording_id)
            return {"ok": not failures, "removed": removed, "error": "; ".join(failures[:3])}

        try:
            return self._alone(cfg, work)
        finally:
            db.close()

    # ---- what has expired -----------------------------------------------
    def retention(self) -> dict:
        """
        What the stated windows say is due, for somebody to look at first.

        `seen` stands for this exact list. The sweep is only run against it, so
        nothing is deleted that was not on the screen when somebody agreed.
        """
        from ..compliance import RetentionSweeper

        cfg, db, _archive, _vault = self._stores()
        try:
            plan = RetentionSweeper(cfg, db).plan()
            names = {i.recording_id: (db.load(i.recording_id) or {}).get("source_name", "")
                     for i in plan.items + plan.leftovers}
        finally:
            db.close()
        return {
            "items": [{"id": i.recording_id, "name": names[i.recording_id],
                       "kind": {"audio": "original", "source": "original"}.get(i.kind, i.kind),
                       "expired": i.expires_at[:10], "named_date": i.named_date}
                      for i in plan.items],
            "unfinished": len({i.recording_id for i in plan.leftovers}),
            "words": len(plan.losing_words),
            "quoted_in": [Path(p).name for p in plan.derived],
            "audit_rows": plan.audit_rows,
            "size_mb": round(plan.total_bytes / 1_048_576, 1),
            "locked": plan.locked, "empty": plan.empty, "seen": _seen(plan),
        }

    def sweep(self, seen: str) -> dict:
        """Delete what `retention` listed, and only if that is still the list."""
        from ..compliance import RetentionSweeper

        cfg, db, _archive, _vault = self._stores()

        def work() -> dict:
            sweeper = RetentionSweeper(cfg, db)
            plan = sweeper.plan(dry_run=False)
            if _seen(plan) != seen:
                return {"ok": False, "error": (
                    "the list has changed since you looked at it. Nothing was deleted. "
                    "Look again, then confirm.")}
            removed = sweeper.execute(plan)
            return {"ok": not sweeper.problems, "removed": removed,
                    "error": " ".join(sweeper.problems)}

        try:
            return self._alone(cfg, work)
        finally:
            db.close()

    # ---- the local models -----------------------------------------------
    def models(self) -> dict:
        """What this computer can run, what it already has, and what is configured."""
        cfg = self.load_config(Brain.OFFLINE)
        machine = hardware.detect()
        base_url = str(cfg.get("llm.local.base_url", "") or "")
        have = _listed_models(base_url)
        best = machine.recommended()
        return {
            "machine": machine.describe(),
            "ollama": have is not None,
            "installed": have or [],
            "model": str(cfg.get("llm.local.model", "") or ""),
            "whisper": str(cfg.get("asr.local.model", "") or ""),
            "small": bool(machine.ram_gb) and not machine.runs(best),
            "tiers": [{
                "id": t.id, "label": t.label, "model": t.model, "whisper": t.whisper,
                "download_gb": t.download_gb, "ram_gb": t.ram_gb, "vram_gb": t.vram_gb,
                "fits": machine.runs(t), "recommended": t is best,
                "installed": any(_same_model(t.model, name) for name in have or []),
            } for t in hardware.TIERS],
        }

    def choose_models(self, model: str, whisper: str) -> dict:
        """Write the local models into this install's config, keeping the old file."""
        self.ensure_installed()
        path = self.config_dir / "pipeline.yaml"
        try:
            updated = hardware.with_models(path.read_text(encoding="utf-8"), model, whisper)
            shutil.copy2(path, path.with_name("pipeline.yaml.before-models"))
            _replace_text(path, updated)
        except (OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "error": ""}

    def search(self, query: str) -> dict:
        """
        Search what was actually said, with the honesty fields intact.

        `unopened` and `truncated` ride along so the page can say "3 recordings
        could not be opened" instead of quietly presenting a partial search as a
        complete one -- the same contract the CLI keeps.
        """
        _cfg, db, archive, _vault = self._stores()
        try:
            result = archive.search_content(query)
        finally:
            db.close()
        return {
            "matches": [
                {
                    "recording_id": m.recording_id, "source": m.source_name,
                    "when": m.when, "profile": m.profile_id, "personal": m.personal,
                    "stamp": m.stamp, "speaker": m.speaker, "text": m.text,
                }
                for m in result.matches
            ],
            "scanned": result.scanned,
            "total": result.total,
            "unopened": len(result.unopened),
            "quarantined": len(result.quarantined),
            "complete": result.complete,
        }

    def ask(self, question: str, brain: Brain,
            include_personal: bool = False) -> dict:
        """
        Answer a question from the archive, with citations.

        `ask` never raises for a missing model -- it degrades to ranked excerpts
        and says so -- which is exactly the behaviour a window wants. The chosen
        brain narrows the provider chain the same way processing does.
        """
        from ..archive import Archive
        from ..ask import ask as ask_engine
        from ..db import Database

        cfg = self.load_config(brain)
        db = Database(cfg.path("database"))
        try:
            answer = ask_engine(question, cfg, db, Archive(cfg, db),
                                include_personal=include_personal)
        finally:
            db.close()
        return {
            "text": answer.text,
            "confidence": answer.confidence,
            "unanswered": answer.unanswered,
            "degraded": answer.degraded,
            "note": answer.note,
            "cost_usd": round(answer.cost_usd, 4),
            "citations": [
                {"recording_id": c.recording_id, "stamp": c.stamp,
                 "quote": c.quote, "source": c.source_name}
                for c in answer.citations
            ],
            "unopened": len(answer.unopened),
        }

    def followups(self, status: str | None = "open", include_personal: bool = False) -> dict:
        """The worklist: commitments still owed, oldest first."""
        from ..followups import FollowUpError, collect

        cfg, db, archive, vault = self._stores()
        try:
            items = collect(cfg, db, archive, status=status, vault=vault,
                            include_personal=include_personal)
        except FollowUpError as exc:
            return {"items": [], "error": str(exc)}
        finally:
            db.close()
        return {"items": [
            {
                "id": item.id, "short_id": item.short_id, "text": item.text,
                "profile": item.profile_id, "age_days": item.age_days,
                "due": item.due, "status": item.status,
                "counterparty": item.counterparty, "source": item.source_name,
                "recording_id": item.recording_id, "stamp": item.stamp,
            }
            for item in items
        ], "error": ""}

    def followup_mark(self, followup_id: str, status: str) -> dict:
        """Mark one follow-up done/dropped/open, through the engine's rules."""
        from ..followups import FollowUpError, collect, set_status

        cfg, db, archive, vault = self._stores()
        try:
            items = collect(cfg, db, archive, vault=vault, include_personal=True)
            match = set_status(cfg, vault, followup_id, status, items=items)
        except FollowUpError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            db.close()
        return {"ok": True, "id": match.id, "status": match.status, "error": ""}

    def quarantine(self) -> list[dict]:
        """Everything held for review, with the reason distilled and classed."""
        from ..cli import _quarantine_entries

        cfg, db, _archive, _vault = self._stores()
        try:
            entries = _quarantine_entries(cfg, db)
        finally:
            db.close()
        return [
            {
                "id": e["id"], "source": e["source"], "when": e["when"],
                "klass": e["klass"], "reason": e["reason"],
                "released": e["released"], "has_media": bool(e["media"]),
                "blocked": e["blocked"], "due": e["due"],
            }
            for e in entries
        ]

    def quarantine_words(self, recording_id: str) -> dict:
        """What was said at the start of a held recording, for the person deciding about it."""
        from ..cli import _held_words

        cfg, db, _archive, _vault = self._stores()
        try:
            words, why = _held_words(cfg, db, recording_id)
        finally:
            db.close()
        return {"ok": bool(words), "words": words, "error": "" if words else (
            f"What was said cannot be shown: {why} Without it this is not released here. "
            f"Listen to the recording, then use the command line: run.py release {recording_id}")}

    def quarantine_release(self, recording_id: str, confirm: str = "") -> dict:
        """
        Release one held recording back to the inbox -- unless it is a refusal.

        The CLI lets a refusal be released one at a time behind its own typed
        confirmation; a button is not that. Someone who said "don't record
        this" does not get released by a click, so the app refuses outright and
        points at the deliberate path. A click is not enough for anything else
        either, whatever it was held for: what was said has to be there to read, and
        `confirm` has to be the word typed under it. From there it is the same
        release helper the CLI uses, same audit, same actor.
        """
        from ..cli import (
            _CLASS_REFUSAL,
            AGREED,
            NotReleased,
            _held_words,
            _quarantine_entries,
            _release,
        )

        cfg, db, _archive, _vault = self._stores()
        try:
            entry = next((e for e in _quarantine_entries(cfg, db)
                          if e["id"] == recording_id), None)
            if entry is None:
                return {"ok": False, "error": "no such quarantined recording"}
            if entry["klass"] == _CLASS_REFUSAL:
                return {"ok": False, "error": (
                    "a party objected to being recorded. Policy: refusals are "
                    "not released by a click. If consent truly was obtained, "
                    f"use the command line: run.py release {recording_id}"
                )}
            if entry["blocked"]:
                return {"ok": False, "error": entry["blocked"]}
            if entry["released"]:
                return {"ok": False, "error": "already released; press Process to run it"}
            if not entry["media"]:
                return {"ok": False, "error": (
                    "there is no media to release: the original is no longer stored")}
            if not _held_words(cfg, db, recording_id)[0]:
                return self.quarantine_words(recording_id)
            if confirm != AGREED:
                return {"ok": False, "error": (
                    f"Read what was said, and if this person agreed to be recorded, type {AGREED}")}
            released = _release(cfg, db, entry, "released after human review; what was said was "
                                                "shown and confirmed (app)", "words")
        except (VaultError, OSError, NotReleased) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            db.close()
        return {"ok": True, "released": [p.name for p in released],
                "note": "back in the inbox; press Process to run it", "error": ""}

    def quarantine_forget(self, recording_id: str) -> dict:
        """Delete one held recording permanently, through the real forget."""
        from ..cli import _quarantine_entries

        cfg, db, archive, _vault = self._stores()

        def work() -> dict:
            if recording_id not in {e["id"] for e in _quarantine_entries(cfg, db)}:
                return {"ok": False, "error": "no such held recording"}
            removed, failures = archive.forget(recording_id)
            if failures:
                return {"ok": False, "error": "; ".join(failures[:3])}
            return {"ok": True, "removed": removed, "error": ""}

        try:
            return self._alone(cfg, work)
        finally:
            db.close()

    def people(self, include_personal: bool = False) -> dict:
        """The roster: everyone the archive has heard, most present first."""
        from ..people import PeopleError, collect_people

        cfg, db, archive, vault = self._stores()
        try:
            roster = collect_people(cfg, db, archive,
                                    include_personal=include_personal, vault=vault)
        except PeopleError as exc:
            return {"people": [], "error": str(exc)}
        finally:
            db.close()
        return {"people": [p.to_dict() for p in roster], "error": ""}

    def insights(self, days: int = 90, include_personal: bool = False) -> dict:
        """Talk-time arithmetic over the window, shaped for charts."""
        from ..insights import InsightsError, metrics_dict, trend

        cfg, db, archive, _vault = self._stores()
        try:
            report = trend(cfg, db, archive, days=days,
                           include_personal=include_personal)
        except InsightsError as exc:
            return {"report": None, "error": str(exc)}
        finally:
            db.close()
        return {"report": metrics_dict(report), "error": ""}

    def brief_html(self, days: int = 7, include_personal: bool = False,
                   brain: Brain = Brain.CLOUD) -> str:
        """
        The week's memo as a self-contained page.

        `build_brief` never raises for a missing model -- with no brain
        reachable the deterministic skeleton renders, labelled as assembled --
        so this is safe to call before anything is configured. The chosen
        brain narrows the provider chain the same way processing does; the
        brief's own locality rules still force local when personal material
        is included.
        """
        from ..archive import Archive
        from ..brief import build_brief
        from ..brief import render as render_brief
        from ..db import Database

        cfg = self.load_config(brain)
        db = Database(cfg.path("database"))
        try:
            archive = Archive(cfg, db)
            brief = build_brief(cfg, db, archive, days=days,
                                include_personal=include_personal,
                                vault=archive.vault)
        finally:
            db.close()
        return render_brief(brief, fmt="html")

    # ---- the pages with charts ------------------------------------------
    #
    # Each renders the same page the CLI writes with --format html, so the app
    # and the command line cannot show different numbers. They raise the
    # engine's own error for the server to turn into a status code.

    def insights_html(self, days: int = 90, include_personal: bool = False) -> str:
        """The coaching page: talk share, pace, questions, with charts."""
        from ..insights import render_trend, trend

        cfg, db, archive, _vault = self._stores()
        try:
            report = trend(cfg, db, archive, days=days, include_personal=include_personal)
        finally:
            db.close()
        return render_trend(report, fmt="html")

    def people_html(self, include_personal: bool = False, name: str = "") -> str:
        """The roster with its charts, or one person's page when `name` is given."""
        from ..people import collect_people, person_detail, render_person, render_roster

        cfg, db, archive, vault = self._stores()
        try:
            roster = collect_people(cfg, db, archive,
                                    include_personal=include_personal, vault=vault)
        finally:
            db.close()
        if name:
            return render_person(person_detail(roster, name), fmt="html")
        return render_roster(roster, fmt="html")

    def followups_html(self, status: str | None = "open",
                       include_personal: bool = False) -> str:
        """The worklist with its aging charts."""
        from ..followups import collect, render

        cfg, db, archive, vault = self._stores()
        try:
            items = collect(cfg, db, archive, status=status, vault=vault,
                            include_personal=include_personal)
        finally:
            db.close()
        return render(items, fmt="html")

    def transcript(self, recording_id: str) -> dict:
        """The stored segments, shaped for the player's synced transcript."""
        from ..media import transcript_lines

        cfg, db, archive, _vault = self._stores()
        try:
            lines = transcript_lines(cfg, db, archive, recording_id)
        finally:
            db.close()
        if lines is None:
            return {"ok": False, "lines": [], "error": (
                "unknown recording, or its words cannot be opened -- "
                "is the passphrase set?")}
        return {"ok": True, "lines": lines, "error": ""}

    def media_stream(self, recording_id: str,
                     start: int | None = None, end: int | None = None) -> dict | None:
        """
        The original audio as (headers-worth-of-facts + a byte iterator).

        None means no original is kept for that id -- an answer, not an error.
        A Range request on a plaintext original is honoured exactly; on an
        encrypted one the full decrypted stream comes back instead, because
        byte-accurate seeking into the vault's sequential cipher stream would
        require exactly the decrypt-to-temp-file staging `media.py` exists to
        never do. Raises ValueError for an unsatisfiable range (the 416 case).
        """
        from ..media import locate_original, read_range, stream_plaintext

        cfg, db, _archive, vault = self._stores()
        try:
            info = locate_original(cfg, db, recording_id)
        finally:
            db.close()
        if info is None:
            return None
        if start is None or info.encrypted:
            return {
                "encrypted": info.encrypted,
                "content_type": info.content_type,
                "iter": stream_plaintext(cfg, info, vault),
                "total": info.size_bytes,
                "partial": False, "start": 0, "stop": None,
            }
        it, total = read_range(info, start, end, cfg, vault)
        stop = (total - 1) if end is None else min(end, total - 1)
        return {
            "encrypted": False,
            "content_type": info.content_type,
            "iter": it, "total": total,
            "partial": True, "start": start, "stop": stop,
        }

    def install_samples(self) -> dict:
        """
        Drop the fictional sample recordings into the inbox.

        Only writes them; the caller starts the ordinary processing run, so
        the samples take exactly the path a real recording takes. Never
        overwrites a file already in the inbox -- somebody's real recording
        does not get replaced because they clicked "load samples".
        """
        from .. import demo

        cfg = self.load_config(Brain.CLOUD)
        written, skipped = demo.install(cfg)
        return {"ok": True, "written": len(written), "skipped": len(skipped),
                "names": [p.name for p in written], "error": ""}

    def backup(self) -> dict:
        """One encrypted file with everything worth keeping. Fail-closed."""
        from ..backup import BackupError, create_backup, default_backup_path

        cfg = self.load_config(Brain.CLOUD)
        out = self.base_dir / "backups" / default_backup_path().name
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            report = create_backup(cfg, self.config_dir, out)
        except (BackupError, VaultError) as exc:
            return {"ok": False, "error": str(exc), "path": ""}
        return {
            "ok": True, "path": str(out), "error": "",
            "counts": dict(report.counts),
            "size_mb": round(out.stat().st_size / 1_048_576, 1) if out.exists() else 0.0,
        }

    def backups(self) -> list[dict]:
        """The backup files in the app's own folder, newest first."""
        folder = self.base_dir / "backups"
        found = sorted(folder.glob("*.pbb"), reverse=True) if folder.is_dir() else []
        return [{"name": p.name, "size_mb": round(p.stat().st_size / 1_048_576, 1)}
                for p in found]

    def restore(self, source: Path, replace: bool = False) -> dict:
        """
        Bring everything back from a backup file.

        Without `replace` it only fills an empty archive, and says what it would
        have overwritten otherwise. The passphrase in use has to be the one the
        backup was made with, and a wrong one changes nothing.
        """
        from ..backup import BackupError, restore_backup

        cfg = self.load_config(Brain.CLOUD)

        def work() -> dict:
            try:
                report = restore_backup(cfg, self.config_dir, source, force=replace)
            except (BackupError, VaultError) as exc:
                said = str(exc).replace("Pass --force to replace", "Tick the box to replace")
                return {"ok": False, "error": said, "occupied": "would overwrite" in said}
            notes = []
            if report.config_skipped:
                notes.append("Your settings on this computer were kept.")
            if "memory" not in report.restored:
                notes.append("This backup is from a version that left out what was learned "
                             "across recordings.")
            return {"ok": True, "error": "", "restored": report.restored,
                    "note": " ".join(notes)}

        return self._alone(cfg, work)

    def restore_named(self, name: str, replace: bool = False) -> dict:
        """Restore one of the files `backups` lists."""
        if name not in {b["name"] for b in self.backups()}:
            return {"ok": False, "error": "no such backup"}
        return self.restore(self.base_dir / "backups" / name, replace)
