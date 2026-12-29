"""
What the icon runs.

Double-clicking the app lands here: start the loopback server, open the person's
browser at it, and stay alive until they close the window that this prints how to
close. There is deliberately almost nothing here -- the server and the controller
hold the behaviour, so this stays a launcher and not a second place where things
can go subtly wrong.

Phone mode (`--phone`, or PLAUD_BRIDGE_PHONE=1 for a shortcut that cannot pass
flags) binds every address the machine has instead of only its own, so a phone on
the same network can open the app and "Add to Home Screen" it. It is opt-in every single
launch: a tool holding recordings does not answer the network because it
answered it yesterday.
"""

from __future__ import annotations

import html
import os
import socket
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

from .. import __version__
from ..http_util import open_url
from . import bundle
from .controller import AppController
from .server import AppServer


def _lan_ip() -> str:
    """
    The address a phone on this network would reach this machine at.

    The connect() never sends a packet -- UDP connect only picks the local
    interface a route would use, which is exactly the answer needed. Falls back
    to hostname resolution, and to loopback when the machine has no network at
    all (phone mode then degrades to a printed explanation, not a crash).
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 1))     # TEST-NET; never actually sent
            return probe.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


def build(base_dir=None, host: str = "127.0.0.1", port: int = 0, phone: bool = False):
    """
    Stand up the server without opening a browser or blocking.

    Split out from `main` so a test can get the URL and the server object without
    launching a browser or serving forever. With `phone=True` the server binds
    every interface and `app.lan_url` carries the address a phone opens; without
    it the bind stays loopback-only, exactly as before.
    """
    app = AppServer(AppController(base_dir=base_dir))
    bind_host = "0.0.0.0" if phone else host
    httpd = app.make_server(bind_host, port)
    bound_port = httpd.server_address[1]
    url = f"http://127.0.0.1:{bound_port}/?token={app.token}"
    if phone:
        lan = _lan_ip()
        if lan != "127.0.0.1":
            app.enable_phone(lan, bound_port)
    return app, httpd, url


def probe(app, httpd, url) -> int:
    """
    Stand the app up, check that it answers, and say so. 0 when it works.

    A self-test for the whole app stack that needs no browser and no human. In
    the packaged app it also uses every part that has to travel with it.
    """
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    # Not through a proxy: the link holds this session's key.
    page = open_url(urllib.request.Request(url), 10, direct=True)
    body = page.read()
    missing = bundle.missing_parts() if bundle.folder() else []
    ok = page.status == 200 and app.token.encode() in body and not missing
    print(f"\napp probe: {'ok' if ok else 'FAILED'} -- "
          f"served {len(body)} bytes on {url.split('/?')[0]}, version {__version__}")
    print(f"  token guard: {'on' if app.token else 'MISSING'}")
    print(f"  phone mode:  {app.lan_url or 'off (loopback only)'}")
    for line in missing:
        print(f"  does not work in this build: {line}")
    print()
    return 0 if ok else 1


def _open_browser(app, url: str) -> None:
    """
    Open the app's page, without the link in a command line.

    The link is the key to this session. A browser is started with the address as an
    argument, and on Linux and macOS every account on the computer can read those. So
    it is given a page only this account can read, which goes on to the link, and which
    the server removes once it has been used. Windows does not show one account the
    command lines of another, and starts the browser as it always did.

    The page is in the home folder, under a name that does not start with a dot: the
    browsers Linux ships as snaps can open files there and nowhere more discreet.
    """
    if sys.platform.startswith("win"):
        webbrowser.open(url)
        return
    page = Path.home() / "plaud-bridge-opening.html"
    page.unlink(missing_ok=True)
    link = html.escape(url)
    with open(os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
        fh.write('<!doctype html><meta charset="utf-8"><title>Opening Plaud Bridge</title>'
                 f'<meta http-equiv="refresh" content="0; url={link}">'
                 f'<p>Opening Plaud Bridge. <a href="{link}">Open it</a> if nothing happens.</p>')
    app.forwarder = page
    webbrowser.open(page.as_uri())


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    bundle.use_bundled_tools()
    if "--probe" in argv:
        app, httpd, url = build()
        try:
            return probe(app, httpd, url)
        finally:
            httpd.server_close()
    no_browser = "--no-browser" in argv
    phone = "--phone" in argv or os.environ.get("PLAUD_BRIDGE_PHONE", "").strip() not in ("", "0")

    app, httpd, url = build(phone=phone)
    print("Plaud Bridge is running.")
    print(f"  Open this in your browser if it did not open by itself:\n    {url}")
    if app.lan_url:
        print(f"  On your phone (same Wi-Fi):\n    {app.lan_url}")
        print("  Home network only -- the link carries this session's key.")
    elif phone:
        print("  Phone mode was requested but no network address was found; "
              "the app is loopback-only this launch.")
    print("  Keep this window open while you use it. Close it to stop.")

    if not no_browser:
        try:
            _open_browser(app, url)
        except Exception:  # noqa: BLE001 - a headless box just prints the URL instead
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.shutdown()
        httpd.server_close()
        if app.forwarder:
            app.forwarder.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":  # pragma: no cover - only a real double-click reaches this
    raise SystemExit(main())
