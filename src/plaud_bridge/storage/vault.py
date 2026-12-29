"""
Encrypted at-rest storage for high and maximum sensitivity artifacts.

Design decision worth understanding: if encryption is unavailable, this module
REFUSES to write rather than falling back to plaintext. A tool that silently
degrades its own security guarantee is worse than one that stops and tells you.
You will notice a crash. You will not notice a quiet plaintext write.

Key derivation is scrypt over a passphrase from the environment. The key is
never written to disk. Lose the passphrase and the vault is gone, which is the
correct behaviour for a vault.

One vault, one passphrase. The first thing written also writes a small check
file under the same passphrase, and nothing more is written unless that file
opens. A typo used to be accepted without a word: the recording was locked under
it and the readable original removed, which is a loss with no way back. Reading
is not held to it, so a file that was locked under a typo before this existed
can still be opened by setting that typo again.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:  # pragma: no cover - availability varies by machine
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    _AESGCM_AVAILABLE = True
except Exception:  # pragma: no cover
    AESGCM = None  # type: ignore[assignment]
    _AESGCM_AVAILABLE = False

MAGIC = b"PBV1"
# Streaming format, for artifacts too large to hold in memory twice. A full day
# of audio is several hundred megabytes, and encrypting it the one-shot way
# needs the plaintext and the ciphertext resident at the same time.
MAGIC_STREAM = b"PBS1"
STREAM_CHUNK = 4 * 1024 * 1024
# A hard ceiling on the chunk size a streamed file may DECLARE in its header, and
# therefore on how large a single body-length field may ask the reader to
# allocate. The declared size and the per-chunk length are both attacker-
# controlled in a tampered file, and `read` preallocates the full requested
# buffer before the GCM tag is ever checked -- so without this a ~40-byte crafted
# header forces a multi-gigabyte allocation. 64 MiB is well above the 4 MiB the
# writer uses while still bounding the damage.
STREAM_CHUNK_MAX = 64 * 1024 * 1024
GCM_TAG_LEN = 16
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LEN = 32
NONCE_LEN = 12
SALT_LEN = 16
MIN_PASSPHRASE_LEN = 16

# The check file, relative to the vault root and without its .enc.
CHECK_RELATIVE = "passphrase-check"
_CHECK_AAD = b"plaud-bridge passphrase check"
_CHECK_TEXT = b"This file opens with the passphrase of this vault."
# A vault from before the check file proves its passphrase on what it already
# holds. This many files, spread across it, are tried.
_SAMPLE = 9

# (vault, passphrase digest, check file stamp) already proven in this process.
# Every proof costs a key derivation, and the readiness check runs often.
_PROVEN: set[tuple] = set()

Witness = tuple[Path, bytes]


class VaultError(RuntimeError):
    """Raised when the vault cannot honour its security guarantee."""


class Vault:
    def __init__(self, root: Path, passphrase_env: str = "PLAUD_BRIDGE_PASSPHRASE",
                 witnesses: Callable[[], list[Witness]] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._passphrase_env = passphrase_env
        self._witnesses = witnesses or (lambda: [])

    @classmethod
    def for_config(cls, cfg) -> Vault:
        """
        The configured vault, aware of what is encrypted outside its folder.

        The memory ledgers and the follow-up statuses live elsewhere under the
        same passphrase. On an archive of nothing but unencrypted recordings
        they are the only files that can say what that passphrase is.
        """
        def outside() -> list[Witness]:
            from ..followups import state_witness
            from ..memory import ledger_witnesses

            return [*ledger_witnesses(cfg), *state_witness(cfg)]

        return cls(cfg.path("vault"), witnesses=outside)

    @staticmethod
    def available() -> bool:
        return _AESGCM_AVAILABLE

    def configured(self) -> tuple[bool, str]:
        """Whether there is a usable passphrase at all. Says nothing about which."""
        if not _AESGCM_AVAILABLE:
            return False, "the 'cryptography' package is not installed. Run: pip install cryptography"
        raw = os.environ.get(self._passphrase_env, "").strip()
        if not raw:
            return False, (
                f"environment variable {self._passphrase_env} is not set. "
                "Encrypted profiles cannot be processed without it."
            )
        if len(raw) < MIN_PASSPHRASE_LEN:
            return False, f"{self._passphrase_env} must be at least {MIN_PASSPHRASE_LEN} characters."
        return True, "ready"

    def ready(self) -> tuple[bool, str]:
        """Whether this vault may be written to: a passphrase is set, and it is the one."""
        ok, why = self.configured()
        if not ok or self._opens_here():
            return ok, why
        return False, (
            f"the passphrase in {self._passphrase_env} is not the one this vault was made with, "
            "so nothing will be saved under it. Check it for a typo. If the old "
            f"passphrase is lost, nothing can open what is in {self.root}; move that "
            "folder, and the memory folder beside it, somewhere else to start again."
        )

    # ---- is this the right passphrase? -----------------------------------
    @property
    def _check_path(self) -> Path:
        return self.root / f"{CHECK_RELATIVE}.enc"

    def is_new(self) -> bool:
        """True while nothing has been encrypted here, so any passphrase would do."""
        return not self._check_path.exists() and not self._evidence()

    def _proof_key(self) -> tuple:
        try:
            stat = self._check_path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = None
        return str(self.root), hashlib.sha256(self._passphrase()).hexdigest(), stamp

    def _opens_here(self) -> bool:
        key = self._proof_key()
        if key in _PROVEN:
            return True
        try:
            blob = self._check_path.read_bytes()
        except OSError:
            blob = b""
        if _is_sealed(blob):
            proven = self._opens(self._check_path, _CHECK_AAD)
        else:
            # No check file, or a torn one. Ask what is already here.
            evidence = self._evidence()
            if not evidence:
                return True
            step = max(1, len(evidence) // _SAMPLE)
            sample = evidence[::step][:_SAMPLE]
            opened = sum(any(self._opens(path, aad) for aad in aads) for path, aads in sample)
            # Half, not one. A vault that already holds a few files locked under
            # a typo must not have that typo adopted as its passphrase.
            proven = opened * 2 >= len(sample)
        if proven:
            _PROVEN.add(key)
        return proven

    def _evidence(self) -> list[tuple[Path, list[bytes | str]]]:
        """Encrypted files already here, each with the labels it may be bound to."""
        found: list[tuple[Path, list[bytes | str]]] = []
        for path in sorted(self.root.rglob("*.enc")):
            if path == self._check_path or not path.is_file():
                continue
            # A recording's file is named for it up to the first dot, and the
            # voiceprints are bound to their own name the same way. A saved
            # answer is bound to no recording.
            ids = [path.name.split(".", 1)[0], ""]
            if self.is_streamed(path):
                found.append((path, [ids[0]]))
            elif _is_sealed(_head(path)):
                found.append((path, [self._artifact_aad(i, path.name) for i in ids]))
        found += [(path, [aad]) for path, aad in self._witnesses() if _is_sealed(_head(path))]
        return found

    def _opens(self, path: Path, label: bytes | str) -> bool:
        """Whether the current passphrase opens one file. A streamed one, its first chunk."""
        try:
            if isinstance(label, str):
                next(self._stream_plaintext(path, label))
            else:
                self.decrypt_bytes(path.read_bytes(), label)
        except (VaultError, OSError):
            return False
        return True

    def _claim(self) -> None:
        """Refuse to write under the wrong passphrase, and record the right one."""
        self._passphrase()
        ok, why = self.ready()
        if not ok:
            raise VaultError(why)
        if self._check_path.exists() and _is_sealed(_head(self._check_path)):
            return
        tmp = self._check_path.with_name(f"{self._check_path.name}.{secrets.token_hex(4)}.tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(self._seal(_CHECK_TEXT, _CHECK_AAD))
            os.replace(tmp, self._check_path)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise VaultError(f"could not write to the vault at {self.root}: {exc}") from exc
        try:
            os.chmod(self._check_path, 0o600)
        except OSError:
            pass

    def _passphrase(self) -> bytes:
        ok, why = self.configured()
        if not ok:
            raise VaultError(f"{why} Refusing to write sensitive artifacts in plaintext.")
        return os.environ[self._passphrase_env].strip().encode("utf-8")

    def _derive(self, salt: bytes) -> bytes:
        # OpenSSL enforces a default scrypt memory ceiling of 32MB, and these
        # parameters need exactly 128 * N * r bytes, which lands right on it and
        # raises "memory limit exceeded". Pass maxmem explicitly with headroom.
        maxmem = 128 * SCRYPT_N * SCRYPT_R * 2
        return hashlib.scrypt(
            self._passphrase(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
            dklen=KEY_LEN, maxmem=maxmem,
        )

    def encrypt_bytes(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        if not _AESGCM_AVAILABLE:
            raise VaultError(
                "cryptography is not installed; refusing to write sensitive data "
                "unencrypted. Install it with: pip install cryptography"
            )
        self._claim()
        return self._seal(plaintext, aad)

    def _seal(self, plaintext: bytes, aad: bytes) -> bytes:
        salt = secrets.token_bytes(SALT_LEN)
        nonce = secrets.token_bytes(NONCE_LEN)
        key = self._derive(salt)
        blob = AESGCM(key).encrypt(nonce, plaintext, aad)
        return MAGIC + salt + nonce + blob

    def decrypt_bytes(self, payload: bytes, aad: bytes = b"") -> bytes:
        if not _AESGCM_AVAILABLE:
            raise VaultError("cryptography is not installed; cannot decrypt.")
        if not payload.startswith(MAGIC):
            raise VaultError("not a plaud-bridge vault file (bad magic header)")
        off = len(MAGIC)
        salt = payload[off : off + SALT_LEN]
        nonce = payload[off + SALT_LEN : off + SALT_LEN + NONCE_LEN]
        blob = payload[off + SALT_LEN + NONCE_LEN :]
        key = self._derive(salt)
        try:
            return AESGCM(key).decrypt(nonce, blob, aad)
        except Exception as exc:
            raise VaultError(
                "decryption failed. Either the passphrase is wrong or the file has been modified."
            ) from exc

    @staticmethod
    def _artifact_aad(recording_id: str, name: str) -> bytes:
        """
        Bind a ciphertext to both its recording and its filename.

        The recording id alone stops a file being swapped between recordings --
        a Husband transcript planted as an Insurance one -- but it does not stop
        two artifacts of the SAME recording being swapped, because they share it.
        A transcript moved on top of the analysis both carry the same id and both
        decrypt. Folding the basename in closes that: the transcript is bound to
        `...transcript.md.enc` and the analysis to `...analysis.json.enc`, so
        neither opens in the other's place. It also binds a saved answer, which
        carries no recording id at all, to its own filename rather than to the
        empty string. The name is the last path component only, so it does not
        depend on where the vault root happens to sit.
        """
        return f"{recording_id}\x00{name}".encode()

    def write(self, relative: str, data: str | bytes, recording_id: str = "") -> Path:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        dest = self.root / f"{relative}.enc"
        # Bind ciphertext to its recording id AND its filename, so files cannot
        # be swapped between recordings or between artifacts of one recording.
        aad = self._artifact_aad(recording_id, dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(self.encrypt_bytes(payload, aad))
        os.replace(tmp, dest)
        try:
            os.chmod(dest, 0o600)
        except OSError:
            pass
        return dest

    # ---- streaming -------------------------------------------------------
    #
    # A day of audio does not fit comfortably in memory twice, so large
    # artifacts are encrypted a chunk at a time into a second format.
    #
    # Each chunk carries its own nonce and is bound by AAD to the recording id,
    # its own index, and whether it is the last one. That is what stops the
    # three attacks a naive chunked format invites: reordering chunks, dropping
    # chunks from the middle, and truncating the file. A reader that does not
    # see index 0, then 1, then 2, ending on a chunk marked final, refuses.
    def _stream_aad(self, recording_id: str, index: int, final: bool) -> bytes:
        return f"{recording_id}|{index}|{'end' if final else 'mid'}".encode()

    def write_stream(self, relative: str, source: Path, recording_id: str = "",
                     chunk_size: int = STREAM_CHUNK) -> Path:
        """Encrypt a file into the vault without loading it whole."""
        if not _AESGCM_AVAILABLE:
            raise VaultError(
                "cryptography is not installed; refusing to write sensitive data "
                "unencrypted. Install it with: pip install cryptography"
            )
        self._claim()
        source = Path(source)
        salt = secrets.token_bytes(SALT_LEN)
        key = self._derive(salt)
        aes = AESGCM(key)

        dest = self.root / f"{relative}.enc"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")

        try:
            with open(source, "rb") as fin, open(tmp, "wb") as fout:
                fout.write(MAGIC_STREAM)
                fout.write(salt)
                fout.write(chunk_size.to_bytes(4, "big"))

                index = 0
                block = fin.read(chunk_size)
                while True:
                    nxt = fin.read(chunk_size)
                    final = not nxt
                    nonce = secrets.token_bytes(NONCE_LEN)
                    body = aes.encrypt(nonce, block, self._stream_aad(recording_id, index, final))
                    fout.write(nonce)
                    fout.write(len(body).to_bytes(4, "big"))
                    fout.write(body)
                    if final:
                        break
                    block, index = nxt, index + 1
            os.replace(tmp, dest)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise

        try:
            os.chmod(dest, 0o600)
        except OSError:
            pass
        return dest

    def _stream_plaintext(self, path: Path, recording_id: str):
        """
        Yield the plaintext of a streamed artifact one chunk at a time.

        Nothing here touches a destination. Decrypting and decrypting-to-a-file
        are the same walk over the same chunks, and keeping the walk separate
        from the writing is what lets `verify_stream` prove an artifact opens
        without needing somewhere to put it.
        """
        if not _AESGCM_AVAILABLE:
            raise VaultError("cryptography is not installed; cannot decrypt.")

        with open(path, "rb") as fin:
            if fin.read(len(MAGIC_STREAM)) != MAGIC_STREAM:
                # Not streamed. Small enough for the one-shot path by definition.
                yield self.read(path, recording_id)
                return

            salt = fin.read(SALT_LEN)
            raw_chunk_size = fin.read(4)
            if len(salt) != SALT_LEN or len(raw_chunk_size) != 4:
                raise VaultError("vault stream header is truncated")
            # The header's declared chunk size is what bounds every body read
            # below. It is attacker-controlled in a tampered file, so it is
            # itself bounded before it is trusted -- otherwise it just moves the
            # unbounded allocation up one line.
            chunk_size = int.from_bytes(raw_chunk_size, "big")
            if not 0 < chunk_size <= STREAM_CHUNK_MAX:
                raise VaultError(
                    "vault stream declares an implausible chunk size; the file is "
                    "corrupt or not a vault stream."
                )
            max_body = chunk_size + GCM_TAG_LEN
            key = self._derive(salt)
            aes = AESGCM(key)

            index = 0
            saw_final = False
            while True:
                nonce = fin.read(NONCE_LEN)
                if not nonce:
                    break
                raw = fin.read(4)
                if len(nonce) != NONCE_LEN or len(raw) != 4:
                    raise VaultError("vault file is truncated mid-chunk")
                body_len = int.from_bytes(raw, "big")
                # A body is one plaintext chunk plus the 16-byte GCM tag, so it
                # cannot exceed max_body and cannot be smaller than a tag. Reject
                # an out-of-range length BEFORE read() preallocates it, which is
                # the whole point: no ~4 GiB buffer from a crafted length field.
                if not GCM_TAG_LEN <= body_len <= max_body:
                    raise VaultError(
                        "vault chunk length is out of range; the file is corrupt "
                        "or has been tampered with."
                    )
                body = fin.read(body_len)
                if len(body) != body_len:
                    raise VaultError("vault file is truncated mid-chunk")

                # Try "not final" first, then "final". The AAD is what makes a
                # dropped or reordered chunk fail rather than silently
                # producing a shorter file.
                for final in (False, True):
                    try:
                        block = aes.decrypt(
                            nonce, body, self._stream_aad(recording_id, index, final)
                        )
                    except Exception:  # noqa: BLE001 - try the other marker
                        continue
                    saw_final = final
                    yield block
                    break
                else:
                    raise VaultError(
                        f"decryption failed at chunk {index}. Either the "
                        "passphrase is wrong or the file has been modified."
                    )
                if saw_final:
                    # The final chunk is authenticated as final, but nothing yet
                    # says it is the LAST byte in the file. Bytes appended after
                    # it -- a spliced-on extra chunk, padding -- would otherwise
                    # be silently ignored, so a modified file reads as intact.
                    if fin.read(1):
                        raise VaultError(
                            "vault file has data after its final chunk; it has "
                            "been modified."
                        )
                    break
                index += 1

            if not saw_final:
                raise VaultError(
                    "vault file ended without its final chunk; it has been "
                    "truncated. Refusing to hand back a partial recording."
                )

    def iter_plaintext(self, path: Path, recording_id: str = ""):
        """
        Yield an artifact's plaintext chunk by chunk, writing nothing anywhere.

        This is the public face of `_stream_plaintext`, and it exists for the
        media server: playing a recording in the app means piping decrypted
        bytes straight into an HTTP response, and every prior reader either
        wrote a file (`read_stream`) or discarded the bytes (`verify_stream`).
        It handles both on-disk formats -- the chunked PBS1 stream and the
        one-shot PBV1 blob -- because the caller found a path in the index and
        should not have to care which writer produced it. All of the stream
        format's honesty guarantees apply: a reordered, truncated, or tampered
        file raises VaultError rather than yielding a quietly shorter file.
        """
        yield from self._stream_plaintext(Path(path), recording_id)

    def read_stream(self, path: Path, dest: Path, recording_id: str = "") -> Path:
        """Decrypt a streamed artifact to a file, a chunk at a time."""
        path, dest = Path(path), Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)

        tmp = dest.with_name(dest.name + ".part")
        try:
            with open(tmp, "wb") as fout:
                for block in self._stream_plaintext(path, recording_id):
                    fout.write(block)
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return dest

    def verify_stream(self, path: Path, recording_id: str = "") -> None:
        """
        Prove an artifact decrypts, writing nothing anywhere.

        A day of audio is too big to hold in memory and a decrypted copy on
        disk is exactly what the vault exists to prevent, so verification
        walks the chunks and discards each one.
        """
        for _ in self._stream_plaintext(Path(path), recording_id):
            pass

    @staticmethod
    def is_streamed(path: Path) -> bool:
        try:
            with open(path, "rb") as fh:
                return fh.read(len(MAGIC_STREAM)) == MAGIC_STREAM
        except OSError:
            return False

    def read(self, path: Path, recording_id: str = "") -> bytes:
        path = Path(path)
        return self.decrypt_bytes(
            path.read_bytes(), self._artifact_aad(recording_id, path.name)
        )

    def read_text(self, path: Path, recording_id: str = "") -> str:
        return self.read(path, recording_id).decode("utf-8")

    def read_json(self, path: Path, recording_id: str = "") -> Any:
        return json.loads(self.read_text(path, recording_id))

    @staticmethod
    def fingerprint(path: Path, chunk: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while block := fh.read(chunk):
                h.update(block)
        return h.hexdigest()

    @staticmethod
    def constant_time_equal(a: str, b: str) -> bool:
        return hmac.compare_digest(a, b)


def _head(path: Path) -> bytes:
    """Enough of a file to say whether it is one of ours, or nothing."""
    try:
        with open(path, "rb") as fh:
            return fh.read(_SEALED_MIN)
    except OSError:
        return b""


# Magic, salt, nonce, and the tag of an empty message: nothing shorter is whole.
_SEALED_MIN = len(MAGIC) + SALT_LEN + NONCE_LEN + GCM_TAG_LEN


def _is_sealed(blob: bytes) -> bool:
    return blob.startswith(MAGIC) and len(blob) >= _SEALED_MIN


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
