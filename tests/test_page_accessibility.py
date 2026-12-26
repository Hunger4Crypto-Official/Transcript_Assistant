"""
What a screen reader and a pair of eyes need from the page, read off its source.

These run everywhere. test_page_in_browser.py checks the same things on the
painted page, lists filled in, where a browser is installed.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

import pytest

from plaud_bridge.desktop.server import _PAGE

MARKUP = _PAGE.split("<script>")[0]


class _Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.all: list[tuple[str, dict]] = []
        self.inside_label = 0
        self.wrapped: set[str] = set()
        self.feed(MARKUP)

    def handle_starttag(self, tag, attrs):
        found = dict(attrs)
        self.all.append((tag, found))
        if tag == "label":
            self.inside_label += 1
        elif self.inside_label:
            self.wrapped.add(found.get("id", ""))

    def handle_endtag(self, tag):
        if tag == "label":
            self.inside_label -= 1


PAGE = _Elements()
BY_ID = {a["id"]: (tag, a) for tag, a in PAGE.all if "id" in a}


def test_no_id_is_used_twice():
    ids = [a["id"] for _tag, a in PAGE.all if "id" in a]
    assert len(ids) == len(set(ids))


def test_every_field_has_a_name():
    labelled = {a["for"] for tag, a in PAGE.all if tag == "label" and "for" in a} | PAGE.wrapped
    fields = [a for tag, a in PAGE.all if tag in ("input", "select", "textarea", "audio")]
    assert len(fields) > 15
    assert [a.get("id") for a in fields if a.get("id") not in labelled and "aria-label" not in a] == []
    for tag, a in PAGE.all:
        if tag == "label" and "for" in a:
            assert a["for"] in BY_ID, f"a label points at #{a['for']}, which is not there"


def test_the_tabs_are_tabs():
    tabs = [a for _tag, a in PAGE.all if a.get("role") == "tab"]
    assert len(tabs) == 10 and BY_ID["tabs"][1]["role"] == "tablist"
    assert [a["aria-selected"] for a in tabs].count("true") == 1
    for a in tabs:
        panel = BY_ID[a["aria-controls"]][1]
        assert panel["role"] == "tabpanel" and panel["aria-labelledby"] == a["id"]
        assert (a["aria-selected"] == "true") == ("tabindex" not in a)


@pytest.mark.parametrize("name", ["log", "checks", "uploads", "saved", "askstatus", "askanswer",
                                  "backupout", "restoreout", "retmsg", "momentnote", "librarycount",
                                  "searchhonesty", "updatemsg", "modelsmsg", "heldlist"])
def test_what_changes_by_itself_is_announced(name):
    attrs = BY_ID[name][1]
    assert attrs.get("role") in ("status", "log") or attrs.get("aria-live") == "polite"


def test_nothing_is_operated_by_a_div():
    script = _PAGE.split("<script>")[1]
    clickable = re.findall(r"<(\w+)[^>]*onclick=", script + MARKUP)
    # The two divs are the palette: its backdrop, and options run from the input.
    assert set(clickable) <= {"button", "div"} and clickable.count("div") == 2


# =========================================================================
# Contrast, from the colours the page declares
# =========================================================================
def _colours(block: str) -> dict[str, str]:
    return dict(re.findall(r"--(\w+):(#[0-9a-f]{3,6})", block))


_ROOTS = re.findall(r":root \{(.*?)\}", _PAGE, re.S)
LIGHT = _colours(_ROOTS[0])
DARK = {**LIGHT, **_colours(_ROOTS[1])}


def _luminance(colour: str) -> float:
    digits = colour[1:] if len(colour) == 7 else "".join(c * 2 for c in colour[1:])
    channels = [int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", [LIGHT, DARK], ids=["light", "dark"])
@pytest.mark.parametrize("text,behind", [
    ("on", "accent"), ("on", "ok"), ("on", "bad"), ("on", "warn"),
    ("fg", "bg"), ("fg", "card"), ("muted", "bg"), ("muted", "card"),
    ("accent", "bg"), ("accent", "card"), ("bad", "bg"), ("bad", "card"),
])
def test_text_can_be_read_against_what_is_behind_it(theme, text, behind):
    assert _contrast(theme[text], theme[behind]) >= 4.5, "WCAG AA asks for 4.5:1"


def test_filled_buttons_and_badges_use_the_colour_made_for_them():
    rules = re.findall(r"\{([^{}]*background:var\(--(?:accent|ok|bad|warn)\)[^{}]*)\}", MARKUP)
    assert len(rules) >= 6
    for rule in rules:
        assert "color:var(--on)" in rule or "color:" not in rule, rule
    assert _contrast("#fff", "#9f3a6d") >= 4.5
