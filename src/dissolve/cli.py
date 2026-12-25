"""Interactive DISSOLVE terminal. The loop is run_turn; this file only draws."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import readline  # noqa: F401  line editing and history in the prompt, where Python was built with it
except ImportError:
    pass

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from dissolve import RELEASE, agent
from dissolve.agent import SYSTEM_PROMPT, ToolEvent, TurnResult, run_turn
from dissolve.contracts import normalize_json
from dissolve.doctor import doctor_report, format_published_hazard_methods_copy, print_doctor
from dissolve.logp_command import _CONTAMINANT_NOTE, _parse_contaminant_slash, _run_contaminant_logp
from dissolve.models import DEFAULT_MODEL, MODEL_ALIASES, MODELS, resolve_model  # noqa: F401  the web app reads all
from dissolve.process_sheet import ProcessSheet
from dissolve.session import handle_total
from dissolve.session_settings import (  # noqa: F401  the web app reads the option lists here
    _PICKER_BREADTH_BOUND, _PICKER_BREADTH_PRESETS, LITERATURE, SOLVENTS, _breadth_line, _breadth_picker_options,
    _literature_picker_options, _parse_breadth_slash, _parse_picker_custom_breadth, _solvents_picker_options,
)
from dissolve.session_store import (  # noqa: F401  the web app reads the session checks here
    _SESSION_RE, _drop_incomplete_tool_round, _is_v12_session, _scrub_session, _Store,
)
from dissolve.terminal_picker import _ask_picker_line, _InputFn, _PickerFn, _run_arrow_picker, _slash_picker_live

_MODE_LINE = {
    "review": ("A tool's own defaults are not your assumptions: answer with them and name them. Ask before "
               "making consequential process assumptions the user did not specify."),
    "auto": "Make reasonable process assumptions when needed and label them explicitly.",
}
_SAFETY_USAGE = "usage: /safety"


def _system_prompt(mode: str) -> str:
    tea_line = (
        "\n\nTEA is switched off on this deployment: say that a cost, selling price or GWP cannot be computed here, "
        "and give the solubility, safety and separation answers the tools can."
        if agent.tea_switched_off() else ""
    )
    return f"{SYSTEM_PROMPT}\n\nCLI interaction mode: {mode}. {_MODE_LINE[mode]}{tea_line}"


_ARG_ITEM_MAX = 48
_CONTAINER_SAMPLE = 2
_ARGS_MAX = 160
_FP_HEX = 12


def _canonical_json(value: Any) -> str:
    try:
        payload = normalize_json(value)
    except TypeError:
        payload = str(value)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _args_fingerprint(args: Any) -> str:
    blob = _canonical_json(args if args is not None else {})
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:_FP_HEX]


def _render_scalar(value: Any, limit: int = _ARG_ITEM_MAX) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        text = str(value)
        return text if len(text) <= limit else text[: limit - 1] + "…"
    text = value if isinstance(value, str) else str(value)
    escaped = (
        text.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    escaped = "".join(
        ch if ch.isprintable() else f"\\x{ord(ch):02x}" for ch in escaped
    )
    if len(escaped) > limit:
        escaped = escaped[: limit - 1] + "…"
    return escaped


def _render_value(value: Any, *, depth: int = 0) -> str:
    if isinstance(value, (list, tuple)):
        if depth >= 2:
            return f"<{len(value)}>"
        bits = [_render_value(item, depth=depth + 1) for item in value[:_CONTAINER_SAMPLE]]
        extra = len(value) - _CONTAINER_SAMPLE
        if extra > 0:
            bits.append(f"…+{extra}")
        return "[" + ", ".join(bits) + "]"
    if isinstance(value, dict):
        if depth >= 2:
            return f"<{len(value)}>"
        items = list(value.items())[:_CONTAINER_SAMPLE]
        bits = [
            f"{_render_scalar(key, 24)}:{_render_value(item, depth=depth + 1)}"
            for key, item in items
        ]
        extra = len(value) - _CONTAINER_SAMPLE
        if extra > 0:
            bits.append(f"…+{extra}")
        return "{" + ", ".join(bits) + "}"
    return _render_scalar(value)


def _tool_arg_fragment(key: str, value: Any) -> str:
    return f"{_render_scalar(key)}={_render_value(value)}"


def _tool_event_summary(event: ToolEvent) -> str:
    name = _render_scalar(event.name)
    args = ", ".join(_tool_arg_fragment(k, v) for k, v in (event.args or {}).items())
    if len(args) > _ARGS_MAX:
        args = args[: _ARGS_MAX - 1] + "…"
    fingerprint = _args_fingerprint(event.args or {})
    inner = f"{args} #{fingerprint}" if args else f"#{fingerprint}"
    blob = json.dumps(event.result, ensure_ascii=False, default=str)
    return f"{name}({inner}) -> {len(blob.encode('utf-8'))} B"


class CliApp:
    def __init__(
        self,
        *,
        session_id: str | None = None,
        model_alias: str | None = None,
        mode: str | None = None,
        store_root: str | Path | None = None,
        persist: bool = True,
        console: Console | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        quiet: bool = False,
        require_key: bool = True,
        store: Any = None,
    ):
        self.console = console or Console()
        # Any object with _Store's session_id, load, save and append; the web app passes one kept in its database.
        self.store = store if store is not None else _Store(session_id, store_root)
        self.persist = persist
        self.event_sink = event_sink
        self.quiet = quiet
        stored = self.store.load() if persist else None
        meta = dict((stored or {}).get("metadata") or {})
        self.model_alias, self.model_spec = resolve_model(
            model_alias or meta.get("model") or DEFAULT_MODEL
        )
        self.mode = mode or str(meta.get("mode") or "review")
        if self.mode not in _MODE_LINE:
            raise ValueError("Mode must be review or auto")
        if require_key and not (os.getenv(self.model_spec.env_var) or "").strip():
            raise RuntimeError(f"{self.model_spec.env_var} is required for {self.model_spec.label}")
        loaded_session = (stored or {}).get("session") if stored else None
        self.session: dict[str, Any] = _scrub_session(loaded_session)
        loaded_msgs = list((stored or {}).get("messages") or [])
        self.messages: list[dict[str, Any]] = _drop_incomplete_tool_round(loaded_msgs) or [
            {"role": "system", "content": _system_prompt(self.mode)},
        ]
        self._apply_mode_prompt()
        self.last_status = meta.get("last_status")
        self.last_tool_rounds = meta.get("last_tool_rounds")
        self.last_tool_calls = meta.get("last_tool_calls")
        self.last_usage = meta.get("last_usage")
        self.process = ProcessSheet(self.console, quiet=quiet)
        self._save()

    def _apply_mode_prompt(self) -> None:
        text = _system_prompt(self.mode)
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = text
        else:
            self.messages.insert(0, {"role": "system", "content": text})

    def _save(self) -> None:
        record = dict(self.session)
        record.pop("_turn", None)
        meta = {
            "model": self.model_alias,
            "model_id": self.model_spec.model,
            "mode": self.mode,
            "release": RELEASE,
        }
        if self.last_status is not None:
            meta["last_status"] = self.last_status
            if self.last_tool_calls is not None:
                meta["last_tool_calls"] = self.last_tool_calls
            meta["last_tool_rounds"] = self.last_tool_rounds
            meta["last_usage"] = self.last_usage
        if self.persist:
            self.store.save({"messages": self.messages, "session": record, "metadata": meta})

    def _append(self, role: str, content: str, **metadata: Any) -> None:
        if self.persist:
            self.store.append(role, content, **metadata)

    def _emit(self, event: dict[str, Any]) -> None:
        if self.event_sink is not None:
            self.event_sink(event)

    def banner(self) -> None:
        details = (
            f"[bold cyan]D I S S O L V E[/]\n"
            f"[dim]Advanced polymer separation engineering[/]\n\n"
            f"Model    [bold]{self.model_spec.label}[/]  ·  {self.model_spec.usage}\n"
            f"Session  [bold]{self.store.session_id}[/]  ·  mode {self.mode}\n"
            f"[dim]Type /context, /process, /solvents, /safety, /contaminant, /literature, /breadth, /model, or quit to exit.[/]"
        )
        self.console.print(Panel(details, title="Advanced Recycling Agent", subtitle=RELEASE))

    def _show_models(self) -> None:
        table = Table(title="Models", box=None)
        table.add_column("")
        table.add_column("Alias")
        table.add_column("Model")
        table.add_column("Use")
        table.add_column("Key")
        for alias, spec in MODELS.items():
            table.add_row(
                "●" if alias == self.model_alias else "",
                alias, spec.label, spec.usage,
                "ready" if os.getenv(spec.env_var) else f"missing {spec.env_var}",
            )
        self.console.print(table)

    def _show_context(self) -> None:
        handles = self.session.get("handles") or {}
        live = []
        for name, stored in handles.items():
            if not isinstance(stored, dict):
                continue
            try:
                total = handle_total(stored)
            except (TypeError, ValueError, KeyError):
                total = None
            live.append({"handle": name, "tool": stored.get("tool"), "total": total,
                         "source_basis": stored.get("source_basis")})
        payload = {
            "polymers_in_play": list(self.session.get("polymers_in_play") or []),
            "temperatures_in_play": list(self.session.get("temperatures_in_play") or []),
            "handles": live,
        }
        self.console.print_json(data=payload)

    def _show_cost(self) -> None:
        if self.last_status is None and self.last_tool_calls is None:
            self.console.print("[dim]No model usage in this process yet.[/]")
            return
        self.console.print(
            f"Last turn: [bold]{self.last_tool_rounds} tool round(s)[/] · "
            f"{self.last_tool_calls or 0} tool call(s) · "
            f"usage {json.dumps(self.last_usage, sort_keys=True)} · status {self.last_status}."
        )

    def _print_tool_event(self, event: ToolEvent) -> None:
        self._append("tool", json.dumps(event.result), name=event.name, args=event.args)
        self._emit({"event": "tool", "name": event.name, "args": event.args, "result": event.result})
        if not self.quiet:
            line = Text(no_wrap=True)
            line.append("tool", style="cyan")
            line.append(f"  {_tool_event_summary(event)}")
            self.console.print(line, soft_wrap=True)

    def handle_command(self, line: str) -> bool:
        parts = line.strip().split()
        command = parts[0].casefold()
        argument = parts[1].casefold() if len(parts) > 1 else ""
        if command in {"quit", "exit", "q", "/quit", "/exit", "/q"}:
            return True
        if command == "/model":
            if not argument or argument == "list":
                self._show_models()
            elif argument == "current":
                self.console.print(f"{self.model_alias}: {self.model_spec.label}")
            else:
                alias, spec = resolve_model(argument)
                if not (os.getenv(spec.env_var) or "").strip():
                    raise RuntimeError(f"{spec.env_var} is required for {spec.label}")
                self.model_alias, self.model_spec = alias, spec
                self._save()
                self.console.print(f"Model switched to [bold]{spec.label}[/].")
        elif command == "/mode":
            if not argument or argument in {"list", "current"}:
                self.console.print(f"Mode: [bold]{self.mode}[/] (review | auto)")
            elif argument in _MODE_LINE:
                self.mode = argument
                self._apply_mode_prompt()
                self._save()
                self.console.print(f"Mode switched to [bold]{self.mode}[/].")
            else:
                raise ValueError("Mode must be review or auto")
        elif command == "/clear":
            self.session = _scrub_session(None)
            self.messages = [{"role": "system", "content": _system_prompt(self.mode)}]
            self.last_status = self.last_tool_rounds = self.last_tool_calls = self.last_usage = None
            self.process.clear()
            self._save()
            self.console.print("Messages and handles cleared.")
        elif command == "/context":
            if argument == "path":
                self.console.print(f"session: {self.store.state_path}")
                self.console.print(f"transcript: {self.store.transcript_path}")
            else:
                self._show_context()
        elif command == "/cost":
            self._show_cost()
        elif command == "/process":
            self.process.open()
        elif command == "/solvents":
            self._handle_solvents_command(parts[1:])
        elif command == "/safety":
            self._handle_safety_command(parts[1:])
        elif command == "/contaminant":
            self._handle_contaminant_command(parts[1:])
        elif command == "/literature":
            self._handle_literature_command(parts[1:])
        elif command == "/breadth":
            self._handle_breadth_command(parts[1:])
        elif command == "/harness":
            self.console.print("flat loop, no specialists")
        else:
            self.console.print(f"[yellow]Unknown command:[/] {escape(command)}")
        return False

    def _handle_safety_command(self, tokens: Sequence[str]) -> None:
        if tokens:
            self.console.print(_SAFETY_USAGE)
            return
        self.console.file.write(format_published_hazard_methods_copy())
        self.console.file.flush()

    def _change_setting(
        self,
        key: str,
        tokens: Sequence[str],
        parse: Callable[[Sequence[str]], dict[str, Any] | None],
        line: Callable[[Any], str],
        pick: Callable[[Any, _PickerFn], dict[str, Any] | None],
        picker_fn: _PickerFn | None,
    ) -> None:
        """Store the setting the words name, or else the one picked from the list. Without either (no terminal to
        draw the list on, or the person cancelled) print the one in force."""
        try:
            chosen = parse(tokens)
        except ValueError as error:
            self.console.print(f"[red]{escape(str(error))}[/]")
            return
        if chosen is None:
            current = self.session.get(key)
            picker = picker_fn or (_run_arrow_picker if _slash_picker_live(quiet=self.quiet) else None)
            chosen = pick(current, picker) if picker else None
            if chosen is None:
                self.console.print(line(current))
                return
        self.session[key] = chosen
        self._save()
        self.console.print(line(chosen))

    def _handle_solvents_command(self, tokens: Sequence[str], *, picker_fn: _PickerFn | None = None) -> None:
        self._change_setting(SOLVENTS.key, tokens, SOLVENTS.parse, SOLVENTS.line, SOLVENTS.pick, picker_fn)

    def _handle_literature_command(self, tokens: Sequence[str], *, picker_fn: _PickerFn | None = None) -> None:
        self._change_setting(LITERATURE.key, tokens, LITERATURE.parse, LITERATURE.line, LITERATURE.pick, picker_fn)

    def _handle_breadth_command(
        self, tokens: Sequence[str], *, picker_fn: _PickerFn | None = None, input_fn: _InputFn | None = None,
    ) -> None:
        self._change_setting(
            "planner_breadth", tokens, _parse_breadth_slash, _breadth_line,
            lambda stored, picker: self._pick_breadth(stored, picker, input_fn), picker_fn,
        )

    def _pick_breadth(self, stored: Any, picker: _PickerFn, input_fn: _InputFn | None) -> dict[str, Any] | None:
        options, selected = _breadth_picker_options(stored)
        chosen = picker(title="Select planner breadth", options=options, selected=selected)
        if chosen in _PICKER_BREADTH_PRESETS:
            return {"branch_rule": "count", "breadth": int(chosen)}
        if chosen == "all":
            return _parse_breadth_slash(["all"])
        if chosen == "window":
            question, parse = "selectivity_window_pct", lambda text: _parse_breadth_slash(["window", text])
        elif chosen == "custom":
            question, parse = f"custom breadth 1–{_PICKER_BREADTH_BOUND}", _parse_picker_custom_breadth
        else:
            return None
        typed = _ask_picker_line(question, input_fn=input_fn)
        if not typed:
            return None
        try:
            return parse(typed)
        except ValueError as error:
            self.console.print(f"[red]{escape(str(error))}[/]")
            return None

    def _handle_contaminant_command(self, tokens: Sequence[str]) -> None:
        try:
            asked = _parse_contaminant_slash(tokens)
        except ValueError as error:
            self.console.print(f"[red]{escape(str(error))}[/]")
            return
        if asked is None:
            self.console.print(_CONTAMINANT_NOTE)  # nothing is stored: there is no setting to change
        else:
            _run_contaminant_logp(self.console, **asked)

    def _run_tool(self, name: str, /, **kwargs: Any) -> Any:
        """agent.dispatch with the confirmation sheet in front of it."""
        return self.process.dispatch(agent.dispatch, name, kwargs)

    def ask(self, query: str, *, interactive: bool = False) -> TurnResult:
        """One turn. Only an interactive session has a person at hand to confirm a plant on the process sheet."""
        self._append("user", query, mode=self.mode, model=self.model_alias)
        started = time.monotonic()
        with nullcontext() if self.quiet else self.console.status("[cyan]Reasoning with scientific tools…[/]"):
            result = run_turn(
                query,
                session=self.session,
                model=self.model_spec.model,
                messages=self.messages,
                on_event=self._print_tool_event,
                api_base=self.model_spec.base_url,
                api_key_env=self.model_spec.env_var,
                run_tool=self._run_tool if interactive else None,
            )
        self.last_status = result.status
        self.last_tool_calls = len(result.tool_trace)
        self.last_tool_rounds = result.tool_rounds
        self.last_usage = result.usage
        self._append("assistant", result.answer, status=result.status)
        self._save()
        self._emit({
            "event": "turn.completed", "session_id": self.store.session_id,
            "status": result.status, "answer": result.answer,
            "model": self.model_alias, "model_id": self.model_spec.model,
            "tool_calls": len(result.tool_trace),
        })
        if self.quiet:
            return result
        self.console.print()
        stopped = result.status in {"provider_error", "compaction_error"} or (
            result.status == "round_cap" and not result.answer.startswith("_Tool limit reached"))
        if stopped:  # an answer written at the tool-round limit reads as an answer, its first line saying so
            title = "Model provider error" if result.status == "provider_error" else "Session budget stopped"
            self.console.print(Panel(escape(result.answer), title=title, style="yellow"))
        else:
            self.console.print(Markdown(result.answer))
        self.console.print(
            f"\n[dim]({time.monotonic() - started:.1f}s · "
            f"{len(result.tool_trace)} tool calls · {result.status})[/]\n"
        )
        return result

    def run(self) -> None:
        self.banner()
        while True:
            try:
                line = Prompt.ask("\n[bold cyan]>[/]").strip()
                if not line:
                    continue
                if line.startswith("/") or line.casefold() in {"quit", "exit", "q"}:
                    if self.handle_command(line):
                        break
                else:
                    self.ask(line, interactive=True)
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Session closed.[/]")
                break
            except (RuntimeError, ValueError) as error:
                self.console.print(f"[red]Error:[/] {escape(str(error))}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DISSOLVE advanced recycling agent")
    parser.add_argument("command", nargs="?", choices=("doctor",))
    parser.add_argument("--session")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=("review", "auto"))
    parser.add_argument("--home")
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument("--once", metavar="QUERY")
    parser.add_argument("--stream-json", action="store_true")
    args = parser.parse_args(argv)
    if args.stream_json and not args.once:
        parser.error("--stream-json requires --once")
    console = Console()
    if args.command == "doctor":
        try:
            alias = args.model
            if args.session and alias is None:
                payload = _Store(args.session, args.home).load()
                alias = (payload or {}).get("metadata", {}).get("model")
            report = doctor_report(args.home, model_alias=alias)
        except ValueError as error:
            console.print(f"[red]DISSOLVE doctor could not resolve the model:[/] {escape(str(error))}")
            return 2
        print_doctor(report, console)
        return 0 if report["ready"] else 1
    try:
        event_sink = (
            (lambda event: print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True))
            if args.stream_json else None
        )
        app = CliApp(
            session_id=args.session,
            model_alias=args.model,
            mode=args.mode,
            store_root=args.home,
            persist=not args.no_persist,
            console=console,
            event_sink=event_sink,
            quiet=bool(args.stream_json),
        )
    except (RuntimeError, ValueError) as error:
        if args.stream_json:
            print(json.dumps({"event": "startup.failed", "error": str(error)}, separators=(",", ":")))
        else:
            console.print(f"[red]DISSOLVE could not start:[/] {escape(str(error))}")
        return 2
    if args.once:
        if not args.stream_json:
            app.banner()
        result = app.ask(args.once)
        return 0 if result.status == "ok" else 1
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
