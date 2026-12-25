"""One model call, whichever company serves the model."""

from __future__ import annotations

import base64
import json
import os
import random
import time
from urllib.parse import urlsplit


def _oai_msgs(messages):
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            tcs = [{"id": c["id"], "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c.get("args") or {})}}
                   for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": tcs})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": m.get("content") or ""})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def _ant_msgs(messages):
    sys, rest = "", []
    for m in messages:
        if m["role"] == "system":
            sys = m.get("content") or ""
        elif m["role"] == "assistant":
            blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c.get("args") or {}}
                for c in m.get("tool_calls") or []
            ]
            rest.append({"role": "assistant", "content": blocks or ""})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id"), "content": m.get("content") or ""}
            if rest and rest[-1]["role"] == "user" and isinstance(rest[-1]["content"], list):
                rest[-1]["content"].append(block)
            else:
                rest.append({"role": "user", "content": [block]})
        else:
            rest.append({"role": "user", "content": m.get("content") or ""})
    return sys, rest


class MissingProviderKey(Exception): pass


# A reply the provider ended for any other reason than a finished turn (a token limit, a safety or recitation filter,
# an error) is a fragment, sometimes only two or three words, and must not pass for the answer.
_FINISHED = {"stop", "end_turn", "stop_sequence", "tool_calls", "tool_use", "function_call", "finish_reason_unspecified"}
_LENGTH_REASONS = {"length", "max_tokens"}


def _cut_short(reason) -> str | None:
    """The provider's reason when it cut a reply short, lower-cased; None for a finished reply or no reason given."""
    if reason is None:
        return None
    name = str(getattr(reason, "name", None) or reason).lower()
    return None if not name or name in _FINISHED else name


# Where each SDK's reply keeps its token counts: the object, then input, output and total.
_USAGE_FIELDS = {
    "anthropic": ("usage", "input_tokens", "output_tokens", None),
    "google_genai": ("usage_metadata", "prompt_token_count", "candidates_token_count", "total_token_count"),
    "openai": ("usage", "prompt_tokens", "completion_tokens", "total_tokens"),
}


def _usage(kind, resp):
    source, *names = _USAGE_FIELDS[kind]
    raw = getattr(resp, source, None)
    if raw is None:
        return None
    usage = {}
    for key, name in zip(("input_tokens", "output_tokens", "total_tokens"), names):
        count = getattr(raw, name, None) if name else None
        if count is not None:
            usage[key] = int(count)
    if kind == "anthropic" and len(usage) == 2:  # its replies carry no total
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return usage or None


# A provider that is briefly overloaded (503) or rate-limiting (429) is retried with the SDK's backoff
# before the turn gives up; the SDK default of two retries ended users' turns during short overloads.
_PROVIDER_RETRIES = 5

# OpenRouter hands each request to one of several hosts for the model. Only hosts that keep no prompts for
# training may take ours: the test questions include held-out rows that must not reach a training set.
_EXTRA_BODY_BY_HOST = {"openrouter.ai": {"provider": {"data_collection": "deny"}}}

# A rate-limited request (429) waits until the provider says it may go again, for up to this long per model call.
# OpenRouter resets its limit on the minute, and the SDK's own backoff (about 15 s over its five tries) ends inside the
# used-up minute.
_RATE_LIMIT_WAIT_S = 150.0


def _rate_limit_wait_s(error: Exception) -> float:
    """Seconds until a rate-limited provider takes requests again. OpenRouter names the reset in the error body
    (metadata.headers.X-RateLimit-Reset, epoch milliseconds) and may send it as a header; Retry-After is the standard
    form. A little jitter keeps turns that waited for the same reset from all sending at once."""
    named = getattr(error, "body", None)
    named = named.get("error", named) if isinstance(named, dict) else None
    for key in ("metadata", "headers"):
        named = named.get(key) if isinstance(named, dict) else None
    named = {**(named if isinstance(named, dict) else {}),
             **dict(getattr(getattr(error, "response", None), "headers", None) or {})}
    named = {str(key).casefold(): value for key, value in named.items()}
    jitter = random.uniform(0.2, 1.5)
    try:
        if named.get("x-ratelimit-reset"):
            value = float(named["x-ratelimit-reset"])
            reset = value / 1000 if value > 1e11 else value if value > 1e9 else time.time() + value
            return max(0.5, reset - time.time()) + jitter
        if named.get("retry-after"):
            return max(0.5, float(named["retry-after"])) + jitter
    except (TypeError, ValueError):
        pass
    return 5.0 + jitter


def _gen_contents(messages):
    from google.genai import types
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            parts = []
            if m.get("content"):
                parts.append(types.Part.from_text(text=m["content"]))
            for c in m.get("tool_calls") or []:
                part = types.Part.from_function_call(name=c["name"], args=c.get("args") or {})
                part.thought_signature = base64.b64decode(c.get("thought_signature") or "") or None
                parts.append(part)
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif m["role"] == "tool":
            try:
                resp = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                resp = {"result": m.get("content") or ""}
            if not isinstance(resp, dict):
                resp = {"result": resp}
            part = types.Part.from_function_response(name=m.get("name") or "", response=resp)
            if contents and contents[-1].parts[-1].function_response:  # the results of one reply go back in one message
                contents[-1].parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
        else:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=m.get("content") or "")]))
    return contents


def _reply(kind, resp, text, calls, stop_reason):
    """What complete() returns, whichever provider answered."""
    return {"text": text, "tool_calls": calls, "usage": _usage(kind, resp), "cut_short": _cut_short(stop_reason)}


def _ask_anthropic(messages, tools, *, model, key, tool_choice, api_base):
    import anthropic
    sys, rest = _ant_msgs(messages)
    ant = [{"name": t["name"], "description": t.get("description") or "", "input_schema": t["parameters"]} for t in tools]
    choice = {"tool_choice": {"type": "none"}} if tool_choice == "none" else {}
    resp = anthropic.Anthropic(api_key=key, max_retries=_PROVIDER_RETRIES).messages.create(
        model=model, system=sys, messages=rest, **({"tools": ant, **choice} if ant else {}), max_tokens=8192)
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
    calls = [{"id": b.id, "name": b.name, "args": dict(b.input or {})}
             for b in resp.content if getattr(b, "type", "") == "tool_use"]
    return _reply("anthropic", resp, text, calls, getattr(resp, "stop_reason", None))


def _ask_google(messages, tools, *, model, key, tool_choice, api_base):
    from google import genai
    from google.genai import types
    # parameters= takes a dialect that has no ["string", "null"], the type of an optional argument
    decls = [types.FunctionDeclaration(name=t["name"], description=t.get("description") or "",
                                       parameters_json_schema=t["parameters"]) for t in tools]
    sys = next((m.get("content") or "" for m in messages if m["role"] == "system"), "")
    client = genai.Client(api_key=key)  # held until the reply is read: the SDK closes a client nothing refers to
    resp = client.models.generate_content(
        model=model, contents=_gen_contents(messages),
        config=types.GenerateContentConfig(
            system_instruction=sys, **({"tools": [types.Tool(function_declarations=decls)]} if decls else {}),
            **({"tool_config": types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE"))}
               if tool_choice == "none" and decls else {})))
    first = resp.candidates[0] if resp.candidates else None
    calls = []
    for part in (first.content.parts if first and first.content else None) or []:
        if part.function_call:
            asked = part.function_call
            calls.append({"id": asked.id or "", "name": asked.name, "args": dict(asked.args or {})})
            if part.thought_signature:  # goes back with the call, as text because a session is saved as JSON
                calls[-1]["thought_signature"] = base64.b64encode(part.thought_signature).decode()
    return _reply("google_genai", resp, getattr(resp, "text", None) or "", calls, first.finish_reason if first else None)


def _ask_openai(messages, tools, *, model, key, tool_choice, api_base):
    """Any host that speaks OpenAI's chat format. A rate-limited request waits for the reset the provider names."""
    from openai import OpenAI, RateLimitError
    oai = [{"type": "function", "function": {"name": t["name"], "description": t.get("description") or "", "parameters": t["parameters"]}} for t in tools]
    extra = _EXTRA_BODY_BY_HOST.get(urlsplit(api_base or "").hostname or "")
    client = OpenAI(api_key=key or None, base_url=api_base or None, max_retries=_PROVIDER_RETRIES)
    deadline = time.monotonic() + _RATE_LIMIT_WAIT_S
    while True:
        try:
            resp = client.chat.completions.create(
                model=model, messages=_oai_msgs(messages), **({"tools": oai} if oai else {}),
                **({"extra_body": extra} if extra else {}),
                **({"tool_choice": "none"} if tool_choice == "none" and oai else {}))
            break
        except RateLimitError as error:
            wait = _rate_limit_wait_s(error)
            if time.monotonic() + wait > deadline:
                raise
            time.sleep(wait)
    msg = resp.choices[0].message
    calls = []
    for c in msg.tool_calls or []:
        args = (c.function.arguments or "").strip() or "{}"
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass  # stays text, and the turn loop refuses the call
        calls.append({"id": c.id, "name": c.function.name, "args": args})
    return _reply("openai", resp, msg.content or "", calls, getattr(resp.choices[0], "finish_reason", None))


_PROVIDERS = {"anthropic": _ask_anthropic, "google_genai": _ask_google, "openai": _ask_openai}


def complete(messages, tools, *, model, api_base=None, api_key_env=None, tool_choice=None):
    """One model call. tool_choice="none" keeps the tool definitions, which a history with tool calls needs, but
    lets the model only write: the closing answer at the tool-round limit uses it."""
    kind, _, ident = model.partition(":")
    if kind not in _PROVIDERS:
        raise ValueError(f"unknown model prefix: {kind!r}")
    key = (os.environ.get(api_key_env) or "").strip() if api_key_env else None
    if api_key_env and not key:
        raise MissingProviderKey(f"missing environment variable {api_key_env}")
    return _PROVIDERS[kind](messages, tools, model=ident or model, key=key, tool_choice=tool_choice, api_base=api_base)
