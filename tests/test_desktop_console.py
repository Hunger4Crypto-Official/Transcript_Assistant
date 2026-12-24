"""The second program in the packaged app: the command line, over the app's own folder."""

from __future__ import annotations

import importlib.util
import io

import pytest

from _fixtures import ROOT
from plaud_bridge.desktop import console


class _Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAUD_BRIDGE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO())
    return tmp_path / "home"


def test_a_command_works_on_a_computer_with_only_the_app(home, capsys):
    assert console.main(["profiles"]) == 0
    assert "Insurance Agent" in capsys.readouterr().out
    assert (home / "config" / "pipeline.yaml").is_file()
    assert console.main(["status"]) == 0
    assert (home / "data" / "bridge.db").is_file(), "it is not looking at the app's own archive"


def test_another_config_can_still_be_named(home, tmp_path, capsys):
    for args in (["--config", str(tmp_path / "gone")], [f"--config={tmp_path / 'gone'}"]):
        assert console.main([*args, "status"]) == 1
        assert "config directory not found" in capsys.readouterr().err


def test_it_asks_for_the_passphrase_when_somebody_is_there(home, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr("sys.stdin", _Terminal())
    monkeypatch.setattr(console.getpass, "getpass",
                        lambda prompt: asked.append(prompt) or "typed-by-a-person-here")
    assert console.main(["profiles"]) == 0
    assert len(asked) == 1 and console.os.environ["PLAUD_BRIDGE_PASSPHRASE"] == "typed-by-a-person-here"
    assert console.main(["profiles"]) == 0
    assert len(asked) == 1, "asked again for one it already has"
    monkeypatch.delenv("PLAUD_BRIDGE_PASSPHRASE")
    with pytest.raises(SystemExit):
        console.main(["search", "--help"])
    assert len(asked) == 1, "asked for a passphrase to print some help"


def test_double_clicking_it_explains_itself_and_waits(home, monkeypatch, capsys):
    held = []
    monkeypatch.setattr("sys.stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: held.append(prompt) or "")
    assert console.main([]) == 0
    assert "forget" in capsys.readouterr().out and "Press Enter to close" in held[0]
    monkeypatch.setattr("sys.stdin", io.StringIO())
    monkeypatch.setattr("sys.argv", ["plaud-bridge"])
    assert console.main() == 0 and len(held) == 1


def test_a_console_that_cannot_print_a_dash_does_not_stop_it(home, monkeypatch):
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("sys.stdout", narrow)
    print_ok = console.main(["profiles"])
    print("\u2192")
    narrow.flush()
    assert print_ok == 0 and narrow.encoding == "utf-8"


def test_the_entry_point_and_the_recipe_ship_it():
    spec = importlib.util.spec_from_file_location("desktop_cli", ROOT / "desktop_cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main is console.main
    recipe = (ROOT / "packaging" / "PlaudBridge.spec").read_text(encoding="utf-8")
    assert 'program("desktop_cli.py", "plaud-bridge")' in recipe
    build = (ROOT / ".github" / "workflows" / "build-windows.yml").read_text(encoding="utf-8")
    assert "plaud-bridge.exe profiles" in build
