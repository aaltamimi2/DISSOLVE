"""The model's answer made ready to show: tables completed, TeX written as plain text."""

from __future__ import annotations

import re
import unicodedata
from html.entities import html5 as _HTML5_ENTITIES

_PIPE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_PIPE_SEPARATOR = re.compile(r"^\s*\|(\s*:?-{3,}:?\s*\|)+\s*$")

_DASH_CELL = re.compile(r"^\s*:?-{3,}:?\s*$")


def _separator_like(line: str) -> bool:
    """A repeated separator, even with stray text in it: every cell holds ---, or most cells are nothing but dashes."""
    cells = line.strip().strip("|").split("|")
    return all("---" in cell for cell in cells) or sum(bool(_DASH_CELL.match(cell)) for cell in cells) * 2 > len(cells)


def _complete_tables(text: str) -> str:
    """Give a pipe table its missing header separator, drop a repeated one, and end it with a blank line. Without the
    |---| row, the CLI's Markdown and the web renderer both show the rows as one paragraph; a second separator (the
    model once wrote one with stray text in a cell) renders as a junk data row; and a line of text right under a
    table is drawn as one more row. Code blocks are left alone."""
    lines, out, fenced, separated = text.split("\n"), [], False, False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        row = not fenced and _PIPE_ROW.match(line)
        if not row:
            if separated and line.strip():  # text right under a table would render as one more table row
                out.append("")
            separated = False
        elif separated and _separator_like(line):
            continue
        elif _PIPE_SEPARATOR.match(line):
            separated = True
        out.append(line)
        header = row and not (i and _PIPE_ROW.match(lines[i - 1]))
        if header and i + 1 < len(lines) and _PIPE_ROW.match(lines[i + 1]) and not _PIPE_SEPARATOR.match(lines[i + 1]):
            out.append("|" + "---|" * (line.strip().strip("|").count("|") + 1))
            separated = True
    return "\n".join(out)


# Neither the CLI's Markdown nor the web renderer typesets math, so TeX in an answer shows as raw markup (a literature
# answer wrote "$P_{\text{vap}}$" and "$R^2$", 2026-10-08). _plain_math writes it as Unicode text. Symbol names resolve
# through the HTML5 entity table, which shares TeX's names for Greek letters, operators, relations, arrows and sets;
# _TEX_NAME_FIXES holds only the names it lacks or means differently (its cdot is ċ, its circ is ˆ).
_TEX_NAME_FIXES = {"cdot": "·", "circ": "∘", "infty": "∞", "partial": "∂", "neq": "≠", "to": "→", "dots": "…",
                   "ldots": "…", "cdots": "⋯", "degree": "°", "exists": "∃", "hat": "ˆ", "bar": "¯"}
_TEX_SPACING = {",": " ", ":": " ", ";": " ", ">": " ", " ": " ", "!": "", "quad": " ", "qquad": " "}
_TEX_SIZING = re.compile(r"left|right|middle|[Bb]igg?[lr]?|displaystyle|textstyle")
_TEX_TOKEN = re.compile(r"\\([A-Za-z]+)|\\(.)|([{}^_])|(.)", re.S)
_TEX_MARKUP = re.compile(r"[\\^_{}]")
_CODE_SPANS = re.compile(r"(```[\s\S]*?(?:```|\Z)|`[^`\n]+`)")
# $…$ follows Pandoc's rule (no space just inside either dollar, no digit or letter right after the closing one), so
# amounts such as "$25.65M" or "$5 to $10" are never read as math.
_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\\\((.+?)\\\)|\\\[(.+?)\\\]|(?<![\\$\w])\$(?=[^\s$])([^$\n]+?)(?<=\S)\$(?![\w$])",
                        re.S)


def _tex_nodes(tokens: list, start: int = 0, nested: bool = False) -> tuple[list, int]:
    """TeX tokens as nodes: ("group", nodes), ("script", "^" or "_"), ("command", name), ("escaped", char), ("char", c)."""
    nodes, i = [], start
    while i < len(tokens):
        word, escaped, mark, char = tokens[i]
        i += 1
        if mark == "}":
            if not nested:
                raise ValueError("unbalanced braces")
            return nodes, i
        if mark == "{":
            inner, i = _tex_nodes(tokens, i, nested=True)
            nodes.append(("group", inner))
        else:
            nodes.append(("script", mark) if mark else ("command", word) if word else
                         ("escaped", escaped) if escaped else ("char", char))
    if nested:
        raise ValueError("unbalanced braces")
    return nodes, i


def _script_char(char: str, kind: str) -> str | None:
    """A character's SUPERSCRIPT or SUBSCRIPT form, found by its Unicode name ("DIGIT TWO" -> SUPERSCRIPT TWO). Letters
    get none: their script forms are incomplete and many fonts lack them."""
    if unicodedata.category(char).startswith("L"):
        return None
    name = unicodedata.name("−" if char == "-" else char, "")
    for candidate in (name, name.split(" ")[-1], name.split(" ")[0]):
        try:
            return unicodedata.lookup(f"{kind} {candidate}")
        except KeyError:
            continue
    return None


def _tex_script(body: str, mark: str) -> str:
    """^ or _ applied to text: Unicode script characters when every character has one (R², CO₂, 10⁻³), else the plain
    notation (P_vap, MPa^(1/2)). A superscript circle is the degree sign and a superscript prime stays a prime."""
    if mark == "^" and body in ("∘", "°"):
        return "°"
    if not body or (mark == "^" and set(body) <= {"′", "″", "‴"}):
        return body
    forms = [_script_char(char, "SUPERSCRIPT" if mark == "^" else "SUBSCRIPT") for char in body]
    if all(forms):
        return "".join(forms)
    return mark + (body if all(char.isalnum() or char == "." for char in body) else f"({body})")


def _tex_render(nodes: list) -> str:
    out, i = [], 0

    def argument() -> str:  # the next group, command or character, as text
        nonlocal i
        if i >= len(nodes):
            raise ValueError("missing argument")
        i += 1
        return _tex_render(nodes[i - 1:i])

    def operand(text: str) -> str:
        return text if all(char.isalnum() or char == "." for char in text) else f"({text})"

    while i < len(nodes):
        kind, value = nodes[i]
        i += 1
        if kind == "char":
            out.append(value)
        elif kind == "escaped":
            out.append(_TEX_SPACING.get(value, value))
        elif kind == "group":
            out.append(_tex_render(value))
        elif kind == "script":
            out.append(_tex_script(argument(), value))
        elif value in ("frac", "dfrac", "tfrac"):
            top, bottom = argument(), argument()
            out.append(f"{operand(top)}/{operand(bottom)}")
        elif value == "sqrt":
            out.append("√" + operand(argument()))
        elif value in _TEX_SPACING:
            out.append(_TEX_SPACING[value])
        elif _TEX_SIZING.fullmatch(value):
            continue
        elif (symbol := _TEX_NAME_FIXES.get(value) or _HTML5_ENTITIES.get(value + ";")) is not None:
            category = unicodedata.category(symbol[0])
            if category in ("Sk", "Lm") and i < len(nodes):  # an accent over its argument: \dot{m} is ṁ
                base, name = argument(), unicodedata.name(symbol[0])
                try:
                    out.append(base + unicodedata.lookup("COMBINING " + name.removeprefix("MODIFIER LETTER ")
                                                         .removeprefix("SMALL ")))
                except KeyError:
                    out.append(symbol + base)
                continue
            out.append(symbol)
            # a space after a command only ends its name: \Delta G is ΔG, while "\leq 5" keeps its gap
            if (category.startswith("L") and nodes[i:i + 1] == [("char", " ")] and i + 1 < len(nodes)
                    and nodes[i + 1][0] == "char" and nodes[i + 1][1].isalnum()):
                i += 1
        elif i < len(nodes) and nodes[i][0] == "group":  # \text{…}, \mathrm{…}, \operatorname{…}: the content
            out.append(argument())
        else:  # \ln, \log, \exp, \max: the function's name
            out.append(value)
    return "".join(out)


def _tex_text(source: str) -> str | None:
    """TeX math as Unicode text, or None for what is not inline math (alignment, environments, line breaks) or does
    not parse."""
    if "&" in source or "\\\\" in source or "\\begin" in source:
        return None
    try:
        nodes, _ = _tex_nodes(_TEX_TOKEN.findall(source))
        return unicodedata.normalize("NFC", _tex_render(nodes).strip()) or None
    except ValueError:
        return None


def _math_span_text(match: re.Match) -> str:
    source = next(group for group in match.groups() if group is not None)
    if not (_TEX_MARKUP.search(source) or re.fullmatch(r"[A-Za-z]{1,2}", source)):
        return match.group(0)
    return _tex_text(source) or match.group(0)


def _plain_math(text: str) -> str:
    """Write TeX math ($…$, $$…$$, \\(…\\), \\[…\\]) as Unicode text: $P_{\\text{vap}}$ is P_vap, $R^2$ is R², $\\Delta H$
    is ΔH. A span counts as math only when it holds TeX markup (a command, ^, _ or braces) or is a lone symbol of one
    or two letters. Code, and anything that does not convert cleanly, stays as written."""
    parts = _CODE_SPANS.split(text)
    for k in range(0, len(parts), 2):  # the odd parts are code
        parts[k] = _MATH_SPAN.sub(_math_span_text, parts[k])
    return "".join(parts)
