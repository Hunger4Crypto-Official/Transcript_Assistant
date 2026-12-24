"""
Minimal HTTP client built on urllib.

Deliberately no requests/httpx dependency. This tool should still install on a
machine you have not touched in years. What we need is small: JSON POST,
multipart POST, exponential backoff with jitter, and honest error messages.
"""

from __future__ import annotations

import http.client
import json
import mimetypes
import random
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .logging_setup import get

log = get("http")

# Said plainly, because several API gateways turn away urllib's default
# "Python-urllib/3.x" as a scraper before the key is even looked at.
USER_AGENT = "plaud-bridge"

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _stated_reason(body: str) -> str:
    """The provider's own words for what went wrong, out of a JSON error body."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return ""
    if isinstance(error, dict):
        error = " ".join(str(error[k]) for k in ("type", "code", "message") if error.get(k))
    return str(error or "")[:300]


class HttpError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body[:2000]
        self.reason = _stated_reason(body)

    @property
    def explained(self) -> str:
        """
        This error with the provider's own reason, and nothing else it sent back.

        The body cannot be quoted whole. A provider that rejects a reply as bad
        JSON sends the reply along with the error, and these messages end up in
        the log, the index, and the audit trail.
        """
        return f"{self} :: {self.reason}" if self.reason else str(self)

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status in RETRYABLE_STATUS


def _sleep_backoff(attempt: int, base: float = 1.5, cap: float = 45.0) -> None:
    delay = min(cap, base ** attempt) * (0.6 + 0.8 * random.random())
    log.debug("backing off %.1fs (attempt %d)", delay, attempt)
    time.sleep(delay)


# For a model on this machine or this network. The default opener obeys the
# system's proxy settings, and on Windows and macOS those often apply to localhost
# too: a work or VPN proxy was handed the whole transcript of a recording that
# must not leave the machine, in readable HTTP.
_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_url(req: urllib.request.Request, timeout: float, direct: bool = False):
    """`urlopen`, or the same thing with no proxy in between."""
    return (_direct.open if direct else urllib.request.urlopen)(req, timeout=timeout)


def _request(req: urllib.request.Request, timeout: int, direct: bool = False) -> tuple[int, bytes]:
    try:
        with open_url(req, timeout, direct) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        body = b""
        try:
            body = exc.read()
        except Exception:
            pass
        raise HttpError(
            f"HTTP {exc.code} from {req.full_url}", exc.code, body.decode("utf-8", "replace")
        ) from exc
    except urllib.error.URLError as exc:
        raise HttpError(f"network error contacting {req.full_url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise HttpError(f"timeout contacting {req.full_url}") from exc
    except (OSError, http.client.HTTPException) as exc:
        # urllib wraps a failure during the send in URLError but lets a failure
        # while reading the reply -- a server that accepted the upload and hung
        # up, a reset mid-response -- propagate raw. Those are exactly the
        # transient failures the retry loop exists for, and a raw exception here
        # skipped both the retry and the caller's provider failover.
        raise HttpError(f"network error contacting {req.full_url}: {exc}") from exc


def get_json(url: str, headers: dict[str, str], timeout: int = 10) -> Any:
    """
    One GET, no retries. For questions asked while somebody is waiting on the
    answer, where a slow yes is worse than an honest "could not ask".
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers}, method="GET")
    _, body = _request(req, timeout)
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise HttpError(f"non-JSON response from {url}: {exc}") from exc


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str],
              timeout: int = 180, max_retries: int = 4, direct: bool = False) -> dict[str, Any]:
    """`direct` goes around any proxy, for a provider that is not a cloud one."""
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers}
    last: HttpError | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
        try:
            _, body = _request(req, timeout, direct)
            return json.loads(body.decode("utf-8"))
        except HttpError as exc:
            last = exc
            if not exc.retryable or attempt == max_retries:
                break
            _sleep_backoff(attempt)
        except json.JSONDecodeError as exc:
            raise HttpError(f"non-JSON response from {url}: {exc}") from exc
    if last is None:
        # Only reachable if max_retries made the loop body never run.
        raise HttpError(f"no request attempted for {url}; check max_retries in config")
    raise last


def post_multipart(url: str, fields: dict[str, str], file_path: Path,
                   file_field: str, headers: dict[str, str],
                   timeout: int = 300, max_retries: int = 4) -> dict[str, Any]:
    """Multipart upload. Used for audio transcription endpoints."""
    boundary = f"----plaudbridge{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

    parts: list[bytes] = []
    for key, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n"
            f"{value}\r\n".encode()
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{file_path.name}\"\r\nContent-Type: {ctype}\r\n\r\n".encode()
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)

    hdrs = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(body)),
        "User-Agent": USER_AGENT,
        **headers,
    }

    last: HttpError | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            _, raw = _request(req, timeout)
            return json.loads(raw.decode("utf-8"))
        except HttpError as exc:
            last = exc
            if not exc.retryable or attempt == max_retries:
                break
            _sleep_backoff(attempt)
        except json.JSONDecodeError as exc:
            raise HttpError(f"non-JSON response from {url}: {exc}") from exc
    if last is None:
        # Only reachable if max_retries made the loop body never run.
        raise HttpError(f"no request attempted for {url}; check max_retries in config")
    raise last
