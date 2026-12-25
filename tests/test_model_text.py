"""Everything the model reads, word for word: the system prompt, the tools offered in each mode, and the messages of a
turn. The other prompt tests say which sentences matter and why; this file notices any other change.

A difference here is a difference in what the model sees. When it is wanted, `python tests/test_model_text.py` (with src
on PYTHONPATH) writes the fixtures again, and their diff shows what the model will read differently."""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures") / "model_text"


class _Model:
    """Stands in for agent.complete: gives the scripted replies in turn and keeps what it was sent."""

    def play(self, *replies):
        self.replies, self.calls = iter(replies), []

    def __call__(self, messages, tools, **kwargs):
        self.calls.append(([dict(message) for message in messages], tools))
        reply = next(self.replies)
        return reply(messages) if callable(reply) else reply


ANSWER = {"text": "ok", "tool_calls": []}


def _use(*calls) -> dict:
    return {"text": "", "tool_calls": [{"id": f"call-{n}", "name": name, "args": args}
                                       for n, (name, args) in enumerate(calls, 1)]}


def _collect() -> dict:
    """Run in a process of its own, which imports the CLI first as the installed command does: on main the order of the
    types in one schema followed the import order."""
    from dissolve.cli import CliApp
    from dissolve import agent

    model = agent.complete = _Model()
    sent = {"prompt": agent.SYSTEM_PROMPT, "prompts": {}, "offered": {}, "schemas": {}}
    for disabled in ("", "tea"):
        os.environ["DISSOLVE_WEB_DISABLE"] = disabled
        suffix = ", TEA switched off" if disabled else ""
        for mode in ("review", "auto"):
            for literature in ("off", "corpus", "strict", "scholarly"):
                app = CliApp(mode=mode, persist=False, quiet=True, require_key=False)
                app.session["literature_mode"] = {"mode": literature}
                model.play(ANSWER)
                app.ask("q")
                messages, tools = model.calls[0]
                names = [tool["name"] for tool in tools]
                assert sent["prompts"].setdefault(mode + suffix, messages[0]["content"]) == messages[0]["content"]
                assert sent["offered"].setdefault(literature + suffix, names) == names
                for tool in tools:
                    assert json.dumps(sent["schemas"].setdefault(tool["name"], tool)) == json.dumps(tool)
    sent["exchanges"] = _tea_switched_off(model) | _refusals_and_results(model) | _literature(model) | _compacted()
    return sent


def _turn(literature: str = "off") -> None:
    from dissolve import agent
    from dissolve.session import new_session

    session = {**new_session(), "literature_mode": {"mode": literature}}
    agent.run_turn("How large is it?", session=session, model="openai:x")


def _tea_switched_off(model) -> dict:
    os.environ["DISSOLVE_WEB_DISABLE"] = "tea"
    model.play(_use(("evaluate_process", {"mode": "evaluate"})), ANSWER)
    _turn()
    os.environ["DISSOLVE_WEB_DISABLE"] = ""
    return {"TEA switched off": model.calls[-1][0]}


def _refusals_and_results(model) -> dict:
    """A turn that meets the refusals a model can act on, a result with a handle, a page of it, and the round limit."""
    numbers = {"operation": "difference", "a": [189.0], "b": [25.0]}
    column = {"operation": "difference", "a": [10.0, 12.5], "b": [5.0], "labels": ["25", "30"]}
    point = {"polymers": ["LDPE"], "solvents": ["dodecane"], "temperatures": [140.0]}
    handles = []

    def read_the_handle(messages):
        handles.append(json.loads(messages[-1]["content"])["handle"])
        return _use(("result_read", {"handle": handles[0], "offset": 1, "limit": 1}))

    os.environ["DISSOLVE_MAX_TOOL_ROUNDS"] = "2"
    model.play(
        _use(("calculate", numbers), ("calculate", numbers), ("calculate", {**numbers, "colour": "red"}),
             ("no_such_tool", {}), ("screen_contaminant_leaching", {"contaminants": ["PFOA"]}),
             ("search_literature_corpus", {"query": "LDPE"}), ("compare_solvent_safety_at_conditions", {}),
             ("result_read", {"handle": "no-such-handle"}), ("solubility_query", {**point, "solvents": ["dodecanel"]}),
             ("solubility_query", {**point, "temperatures": [137.3]}), ("solubility_query", point),
             ("calculate", column)),
        read_the_handle, ANSWER)
    _turn()
    text = json.dumps(model.calls[-1][0])
    return {"refusals, results and the round limit": json.loads(text.replace(handles[0], "HANDLE"))}


def _literature(model) -> dict:
    paper = "ab" * 32
    chunks = [{"chunk_id": f"c-{n}", "document_id": "d1", "paper_sha256": paper, "title": "Fixture", "body": text,
               "text": text, "section": "methods", "section_origin": "parser_supplied", "char_start": 0,
               "char_end": len(text), "page": n}
              for n, text in enumerate(("LDPE dissolves in dodecane at 145 C.", "The LDPE yield was 98 wt%."), 1)]
    library = {"schema": "dissolve.literature-index.v1", "knowledgebase": "mine", "chunks": chunks, "dense": None,
               "documents": [{"document_id": "d1", "sha256": paper, "title": "Fixture"}]}
    with gzip.open(Path(os.environ["DISSOLVE_RESEARCH_HOME"]) / "mine.json.gz", "wt", encoding="utf-8") as file:
        json.dump(library, file)
    search = _use(("search_literature_corpus",
                   {"query": "LDPE yield", "knowledgebase": "mine", "retrieval_mode": "sparse"}))
    model.play(search, ANSWER)
    _turn("corpus")
    found = model.calls[-1][0]
    model.play(search, {"text": '{"elements": [{"element": "yield", "passage_ids": []}]}'}, ANSWER)
    _turn("strict")
    (_, (check, tools), (refused, _)) = model.calls
    assert tools == []
    return {"a literature search": found, "the strict check of its passages": check,
            "a literature search the strict check refused": refused}


def _compacted() -> dict:
    from dissolve.session import compact_messages, new_session

    record = {**new_session(), "polymers_in_play": ["LDPE", "PP"], "temperatures_in_play": [140.0],
              "handles": {"calm-blue-cat": {"tool": "solubility_query", "source_basis": "cosmo_rs_grid",
                                            "exact": {"results": [{"solvent": "dodecane"}]}}},
              "reported": [{"number": 92.5, "source_basis": "cosmo_rs_grid", "handle": "calm-blue-cat"},
                           {"number": 164.0, "source_basis": "calculated_from_supplied_values"}]}
    messages = [{"role": "user", "content": "x" * 4000}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "q"}]
    compact_messages(messages, record, window=400, reserve=0)
    return {"a compacted chat": messages}


def _sent() -> dict:
    with tempfile.TemporaryDirectory() as home:
        # without a key, a stand-in that is not reached ends in an error here, not at a provider
        environment = {name: value for name, value in os.environ.items()
                       if not name.startswith("DISSOLVE_") and not name.endswith("_KEY")}
        environment.update(DISSOLVE_HOME=home, DISSOLVE_RESEARCH_HOME=home, PYTHONPATH=os.pathsep.join(sys.path))
        done = subprocess.run([sys.executable, __file__, "--collect"], capture_output=True, text=True, env=environment)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _tool_results(messages: list, change) -> list:
    return [{**message, "content": change(message["content"])} if message["role"] == "tool" else message
            for message in messages]


def test_the_model_is_sent_the_stored_prompt_tools_and_messages():
    sent = _sent()
    prompt = (FIXTURES / "system_prompt.txt").read_text(encoding="utf-8")
    tools = json.loads((FIXTURES / "tools.json").read_text(encoding="utf-8"))
    messages = json.loads((FIXTURES / "messages.json").read_text(encoding="utf-8"))
    assert sent["prompt"] == prompt
    assert sent["prompts"] == {mode: prompt + ending for mode, ending in messages["prompt_endings"].items()}
    assert sent["offered"] == tools["offered"]
    assert set(sent["schemas"]) == set(tools["schemas"]) and set(sent["exchanges"]) == set(messages["exchanges"])
    for name, schema in tools["schemas"].items():
        assert json.dumps(sent["schemas"][name]) == json.dumps(schema)  # as text: the order of keys is sent too
    for name, exchange in messages["exchanges"].items():
        assert _without_the_prompt(sent["exchanges"][name], prompt) == _tool_results(exchange, json.dumps), name


def _without_the_prompt(messages: list, prompt: str) -> list:
    return messages[1:] if messages[0] == {"role": "system", "content": prompt} else messages


def _write_fixtures() -> None:
    sent = _sent()
    contents = {
        "tools.json": {"offered": sent["offered"], "schemas": sent["schemas"]},
        "messages.json": {
            "prompt_endings": {mode: text.removeprefix(sent["prompt"]) for mode, text in sent["prompts"].items()},
            # a tool result is stored as the JSON it holds, which is easier to read than JSON in a string
            "exchanges": {name: _tool_results(_without_the_prompt(messages, sent["prompt"]), json.loads)
                          for name, messages in sent["exchanges"].items()},
        },
    }
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "system_prompt.txt").write_text(sent["prompt"], encoding="utf-8")
    for name, content in contents.items():
        (FIXTURES / name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        print(json.dumps(_collect()))
    else:
        _write_fixtures()
