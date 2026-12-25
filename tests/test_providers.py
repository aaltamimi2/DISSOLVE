"""One model call per provider, with the provider's own SDK talking to a stand-in server on this machine: what is sent,
and what a reply with a tool call becomes. Other tests replace the SDK or `agent.complete` and never run this code."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dissolve import agent
from dissolve.session import new_session

TOOL = {"name": "calculate", "description": "Arithmetic.",
        "parameters": {"type": "object", "properties": {"operation": {"type": "string"}}, "required": ["operation"]}}
HISTORY = [
    {"role": "system", "content": "SYSTEM"},
    {"role": "user", "content": "first question"},
    {"role": "assistant", "content": "I will add.", "tool_calls": [
        {"id": "a1", "name": "calculate", "args": {"operation": "sum"}},
        {"id": "a2", "name": "calculate", "args": {}}]},
    {"role": "tool", "tool_call_id": "a1", "name": "calculate", "content": '{"available": true}'},
    {"role": "tool", "tool_call_id": "a2", "name": "calculate", "content": '{"available": false}'},
    {"role": "assistant", "content": "It is 3."},
    {"role": "user", "content": "and now?"},
]


def _openai_reply(text=None, calls=(), finish="tool_calls"):
    return {"id": "r", "object": "chat.completion", "created": 1, "model": "m", "choices": [{
        "index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text, "tool_calls": [
            {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}
            for ident, name, arguments in calls] or None}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}


def _anthropic_reply(*content, stop="tool_use"):
    return {"id": "r", "type": "message", "role": "assistant", "model": "m", "stop_sequence": None,
            "content": list(content), "stop_reason": stop, "usage": {"input_tokens": 11, "output_tokens": 7}}


def _google_reply(*parts):
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7, "totalTokenCount": 18}}


@pytest.fixture
def provider(monkeypatch):
    """A provider on this machine for all three SDKs: `replies` are sent in turn, `requests` keeps (path, key, body)."""
    class Provider(BaseHTTPRequestHandler):
        replies, requests = [], []

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            key = [self.headers[name] for name in ("Authorization", "x-api-key", "x-goog-api-key")
                   if self.headers[name]]
            self.requests.append((self.path, key, body))
            reply = json.dumps(self.replies.pop(0)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    Provider.url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", Provider.url)
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", Provider.url)
    monkeypatch.setenv("THE_KEY", "secret")
    yield Provider
    server.shutdown()
    thread.join()
    server.server_close()


def _complete(provider, model, **options):
    base = f"{provider.url}/v1" if model.startswith("openai:") else None
    return agent.complete(HISTORY, [TOOL], model=model, api_base=base, api_key_env="THE_KEY", **options)


def test_openai_request_and_reply(provider):
    calls = [("b1", "calculate", '{"operation": "ratio", "a": [1.5]}'), ("b2", "calculate", ""),
             ("b3", "calculate", '{"operation": "rat')]
    provider.replies += [_openai_reply("Wait.", calls), _openai_reply("Done.", finish="stop")]
    # missing arguments become no arguments; ones that are not JSON stay text, which the turn loop refuses
    assert _complete(provider, "openai:some/model") == {
        "text": "Wait.", "cut_short": None, "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        "tool_calls": [{"id": "b1", "name": "calculate", "args": {"operation": "ratio", "a": [1.5]}},
                       {"id": "b2", "name": "calculate", "args": {}},
                       {"id": "b3", "name": "calculate", "args": '{"operation": "rat'}]}
    request = {
        "model": "some/model",
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "I will add.", "tool_calls": [
                {"id": "a1", "type": "function",
                 "function": {"name": "calculate", "arguments": '{"operation": "sum"}'}},
                {"id": "a2", "type": "function", "function": {"name": "calculate", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a1", "content": '{"available": true}'},
            {"role": "tool", "tool_call_id": "a2", "content": '{"available": false}'},
            {"role": "assistant", "content": "It is 3."},
            {"role": "user", "content": "and now?"}],
        "tools": [{"type": "function", "function": TOOL}]}
    assert provider.requests == [("/v1/chat/completions", ["Bearer secret"], request)]
    assert _complete(provider, "openai:some/model", tool_choice="none")["text"] == "Done."
    assert provider.requests[1][2] == {**request, "tool_choice": "none"}


def test_anthropic_request_and_reply(provider):
    provider.replies += [
        _anthropic_reply({"type": "text", "text": "Wait."},
                         {"type": "tool_use", "id": "b1", "name": "calculate", "input": {"operation": "ratio"}},
                         {"type": "tool_use", "id": "b2", "name": "calculate", "input": {}}),
        _anthropic_reply({"type": "text", "text": "Done."}, stop="end_turn")]
    assert _complete(provider, "anthropic:claude-x") == {
        "text": "Wait.", "cut_short": None, "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        "tool_calls": [{"id": "b1", "name": "calculate", "args": {"operation": "ratio"}},
                       {"id": "b2", "name": "calculate", "args": {}}]}
    request = {
        "model": "claude-x", "max_tokens": 8192, "system": "SYSTEM",
        "messages": [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "I will add."},
                {"type": "tool_use", "id": "a1", "name": "calculate", "input": {"operation": "sum"}},
                {"type": "tool_use", "id": "a2", "name": "calculate", "input": {}}]},
            {"role": "user", "content": [  # both results in one message, as the API asks
                {"type": "tool_result", "tool_use_id": "a1", "content": '{"available": true}'},
                {"type": "tool_result", "tool_use_id": "a2", "content": '{"available": false}'}]},
            {"role": "assistant", "content": [{"type": "text", "text": "It is 3."}]},
            {"role": "user", "content": "and now?"}],
        "tools": [{"name": "calculate", "description": "Arithmetic.", "input_schema": TOOL["parameters"]}]}
    assert provider.requests == [("/v1/messages", ["secret"], request)]
    assert _complete(provider, "anthropic:claude-x", tool_choice="none")["text"] == "Done."
    assert provider.requests[1][2] == {**request, "tool_choice": {"type": "none"}}


def test_google_request_and_reply(provider):
    provider.replies += [_google_reply({"text": "Wait."},
                                       {"functionCall": {"name": "calculate", "args": {"operation": "ratio"}}},
                                       {"functionCall": {"id": "b2", "name": "calculate"}}),
                         _google_reply({"text": "Done."})]
    assert _complete(provider, "google_genai:gemini-x") == {
        "text": "Wait.", "cut_short": None, "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        "tool_calls": [{"id": "", "name": "calculate", "args": {"operation": "ratio"}},
                       {"id": "b2", "name": "calculate", "args": {}}]}
    [(path, key, body)] = provider.requests
    assert (path, key) == ("/v1beta/models/gemini-x:generateContent", ["secret"])
    assert body["systemInstruction"]["parts"] == [{"text": "SYSTEM"}]
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "first question"}]},
        {"role": "model", "parts": [{"text": "I will add."},
                                    {"functionCall": {"name": "calculate", "args": {"operation": "sum"}}},
                                    {"functionCall": {"name": "calculate", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "calculate", "response": {"available": True}}},
                                   {"functionResponse": {"name": "calculate", "response": {"available": False}}}]},
        {"role": "model", "parts": [{"text": "It is 3."}]},
        {"role": "user", "parts": [{"text": "and now?"}]}]
    assert body["tools"] == [{"functionDeclarations": [{
        "name": "calculate", "description": "Arithmetic.", "parameters_json_schema": TOOL["parameters"]}]}]
    assert "toolConfig" not in body
    assert _complete(provider, "google_genai:gemini-x", tool_choice="none")["text"] == "Done."
    assert provider.requests[1][2] == {**body, "toolConfig": {"functionCallingConfig": {"mode": "NONE"}}}


def _tool_results(request: dict) -> list:
    """The results in the last request of a turn, in OpenAI's or Anthropic's form."""
    last = request["messages"][-1]["content"]
    if isinstance(last, list):
        return [json.loads(block["content"]) for block in last]
    return [json.loads(message["content"]) for message in request["messages"] if message["role"] == "tool"]


SUM = {"operation": "difference", "a": [189.0], "b": [25.0]}


def test_a_turn_with_openai(provider):
    """The offered tools are accepted, a call runs and its result goes back. An argument object written as JSON inside a
    JSON string is read all the same. A malformed call is refused in words the model can act on, and the turn goes on."""
    encoded_twice = json.dumps(json.dumps(SUM | {"a": [190.0]}))
    broken_text = ['{"operation": "diff', '"not an object"', '["PVC"]', "5"]
    calls = [("b1", "calculate", json.dumps(SUM)), ("b2", "calculate", encoded_twice),
             ("b3", "calculate", json.dumps(SUM | {"name": "gap"})), ("b4", "calculate", " "),
             *((f"c{n}", "calculate", text) for n, text in enumerate(broken_text))]
    provider.replies += [_openai_reply(calls=calls), _openai_reply("It is 164.", finish="stop")]
    result = agent.run_turn("How far apart?", session=new_session(), model="openai:m", api_base=f"{provider.url}/v1",
                            api_key_env="THE_KEY")
    assert (result.status, result.answer) == ("ok", "It is 164.")
    assert result.usage == {"input_tokens": 22, "output_tokens": 14, "total_tokens": 36}
    first, second = (body for _, _, body in provider.requests)
    assert [tool["function"]["name"] for tool in first["tools"]] == [tool["name"] for tool in agent.tool_schemas()]
    one, two, invented, empty, *broken = _tool_results(second)
    assert [one["data"]["result"], two["data"]["result"]] == [164.0, 165.0]
    assert (invented["refusal"], invented["unexpected"]) == ("unexpected_argument", "name")
    assert empty["refusal"] == "missing_argument"
    assert broken == [
        {"available": False, "refusal": "malformed_arguments", "tool": "calculate", "received": received,
         "detail": "the arguments of calculate are not one complete JSON object; send the call again"}
        for received in ['{"operation": "diff', "not an object", '["PVC"]', "5"]]
    [reply] = [message for message in second["messages"] if message["role"] == "assistant"]  # objects only: what a host takes
    assert [json.loads(call["function"]["arguments"]) for call in reply["tool_calls"][-4:]] == [{}] * 4


def test_a_turn_with_anthropic(provider):
    provider.replies += [_anthropic_reply({"type": "tool_use", "id": "b1", "name": "calculate", "input": SUM}),
                         _anthropic_reply({"type": "text", "text": "It is 164."}, stop="end_turn")]
    result = agent.run_turn("How far apart?", session=new_session(), model="anthropic:claude-x", api_key_env="THE_KEY")
    assert (result.status, result.answer) == ("ok", "It is 164.")
    first, second = (body for _, _, body in provider.requests)
    assert [tool["name"] for tool in first["tools"]] == [tool["name"] for tool in agent.tool_schemas()]
    assert [row["data"]["result"] for row in _tool_results(second)] == [164.0]


def test_a_turn_with_google(provider):
    """Every offered tool goes out with the schema the other providers get. The model's reply goes back with the signature
    that came with it, also from a saved session, and the results of its calls in one message, as the SDK's own loop
    sends them."""
    signature = base64.urlsafe_b64encode(bytes(range(240, 256))).decode()
    asked = [{"functionCall": {"name": "calculate", "args": SUM}, "thoughtSignature": signature},
             {"functionCall": {"name": "calculate", "args": SUM | {"a": [190.0]}}}]
    provider.replies += [_google_reply(*asked), _google_reply({"text": "It is 164."}), _google_reply({"text": "Yes."})]
    messages = []
    result = agent.run_turn("How far apart?", session=new_session(), model="google_genai:gemini-x", api_key_env="THE_KEY",
                            messages=messages)
    assert (result.status, result.answer) == ("ok", "It is 164.")
    first, second = (body for _, _, body in provider.requests)
    assert first["tools"] == [{"functionDeclarations": [
        {"name": tool["name"], "description": tool["description"], "parameters_json_schema": tool["parameters"]}
        for tool in agent.tool_schemas()]}]
    question, reply, results = second["contents"]
    assert reply == {"role": "model", "parts": asked}
    assert [part["functionResponse"]["response"]["data"]["result"] for part in results["parts"]] == [164.0, 165.0]
    agent.complete(json.loads(json.dumps(messages)), [], model="google_genai:gemini-x", api_key_env="THE_KEY")
    assert provider.requests[2][2]["contents"][:3] == [question, reply, results]
