"""The arrow-key list of the slash commands, and when a terminal can draw one."""

from __future__ import annotations

import sys
from typing import Any, Callable, Sequence

_PickerFn = Callable[..., Any]
_InputFn = Callable[[str], str]


def _interactive_stdin(*, quiet: bool) -> bool:
    """`/process` confirmation and slash pickers share this. Never prompt a pipe or campaign."""
    return bool(sys.stdin.isatty()) and not quiet


def _slash_picker_live(*, quiet: bool) -> bool:
    """TTY both sides, not quiet, not a dumb TERM. Extra stdout/TERM checks because a TUI raises."""
    if not _interactive_stdin(quiet=quiet):
        return False
    if not sys.stdout.isatty():
        return False
    from prompt_toolkit.utils import is_dumb_terminal
    return not is_dumb_terminal()


def _run_arrow_picker(
    title: str,
    options: Sequence[tuple[Any, str]],
    *,
    selected: int = 0,
) -> Any | None:
    """Inline highlighted list. Returns the chosen value, or None on cancel / TUI failure."""
    if not options:
        return None
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.layout.margins import ScrollbarMargin
    from prompt_toolkit.styles import Style

    last = len(options) - 1
    index = max(0, min(int(selected), last))

    def _fragments() -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = [("class:title", title + "\n")]
        for i, (_value, label) in enumerate(options):
            if i == index:
                rows.append(("[SetCursorPosition]", ""))
                rows.append(("class:selected", f"> {label}\n"))
            else:
                rows.append(("class:item", f"  {label}\n"))
        rows.append((
            "class:hint",
            "Arrow keys move, Enter selects, Esc cancels",
        ))
        return rows

    kb = KeyBindings()

    def _on_key(key: str, step: int) -> None:
        @kb.add(key)
        def _move(event: Any) -> None:
            nonlocal index
            index = max(0, min(index + step, last))

    for key, step in {"up": -1, "down": 1, "pageup": -5, "pagedown": 5, "home": -last, "end": last}.items():
        _on_key(key, step)

    @kb.add("enter")
    def _enter(event: Any) -> None:
        event.app.exit(result=options[index][0])

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit()

    control = FormattedTextControl(
        _fragments, key_bindings=kb, focusable=True, show_cursor=False,
    )
    visible = min(len(options) + 2, 16)
    window = Window(
        content=control,
        dont_extend_height=True,
        height=Dimension(min=3, max=visible),
        right_margins=[ScrollbarMargin(display_arrows=True)],
        wrap_lines=False,
    )
    app = Application(
        layout=Layout(window),
        key_bindings=kb,
        full_screen=False,
        mouse_support=False,
        style=Style.from_dict({
            "title": "bold",
            "selected": "reverse",
            "hint": "italic",
        }),
    )
    try:
        return app.run()
    except (OSError, EOFError, KeyboardInterrupt, RuntimeError):
        return None


def _ask_picker_line(message: str, *, input_fn: _InputFn | None = None) -> str | None:
    if input_fn is not None:
        try:
            return str(input_fn(message) or "").strip()
        except (EOFError, KeyboardInterrupt, StopIteration):
            return None
    try:
        from prompt_toolkit.shortcuts import prompt as pt_prompt
        return str(pt_prompt(f"{message}: ") or "").strip()
    except (EOFError, KeyboardInterrupt, OSError, RuntimeError):
        return None
