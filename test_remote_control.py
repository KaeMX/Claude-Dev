"""Tests for the server and client. The Agent SDK is mocked: no model is called."""

import sys

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, TextBlock
from fastapi.testclient import TestClient

import client
import remote_control

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def result_message(**overrides):
    fields = dict(
        subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
        num_turns=1, session_id="s1", stop_reason="end_turn", result="4",
    )
    return ResultMessage(**{**fields, **overrides})


@pytest.fixture
def sdk(monkeypatch):
    """Replace query(); records the options of each call."""

    class FakeSDK:
        calls = []
        final = result_message()

        async def query(self, *, prompt, options):
            self.calls.append(options)
            yield SystemMessage(subtype="init", data={"session_id": "s1"})
            yield AssistantMessage(content=[TextBlock(text="four")], model="m")
            yield self.final

    fake = FakeSDK()
    fake.calls = []
    monkeypatch.setattr(remote_control, "query", fake.query)
    monkeypatch.setattr(remote_control, "list_sessions", lambda: [])
    return fake


@pytest.fixture
def http(monkeypatch, sdk):
    monkeypatch.setenv("CLAUDE_REMOTE_TOKEN", TOKEN)
    monkeypatch.delenv("CLAUDE_REMOTE_ALLOWED_TOOLS", raising=False)
    return TestClient(remote_control.app)


ENDPOINTS = [("POST", "/run"), ("POST", "/run/sync"), ("GET", "/sessions")]


@pytest.mark.parametrize("method,path", ENDPOINTS)
@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {TOKEN}"}]
)
def test_401_without_valid_token(http, sdk, method, path, headers):
    body = {"prompt": "hi"} if method == "POST" else None
    assert http.request(method, path, json=body, headers=headers).status_code == 401
    assert sdk.calls == []


@pytest.mark.parametrize("header", ["Bearer ", "Bearer x"])
def test_401_when_server_has_no_token(http, monkeypatch, header):
    monkeypatch.delenv("CLAUDE_REMOTE_TOKEN")
    assert http.get("/sessions", headers={"Authorization": header}).status_code == 401


def test_health_is_public(http):
    assert http.get("/health").json() == {"status": "ok"}


def test_sessions(http):
    assert http.get("/sessions", headers=AUTH).json() == {"sessions": []}


def test_run_sync(http, sdk):
    response = http.post("/run/sync", json={"prompt": "2+2?"}, headers=AUTH)
    assert response.json() == {"result": "4", "session_id": "s1", "stop_reason": "end_turn"}
    assert sdk.calls[0].permission_mode == "default"
    assert sdk.calls[0].allowed_tools == ["Read", "Write", "Edit", "Glob", "Grep"]


def test_run_stream(http):
    body = http.post("/run", json={"prompt": "2+2?"}, headers=AUTH).text
    events = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
    assert events == ["init", "text", "result", "done"]


def test_failed_run_is_reported(http, sdk):
    sdk.final = result_message(is_error=True, subtype="error_max_turns", result=None)
    response = http.post("/run/sync", json={"prompt": "hi"}, headers=AUTH)
    assert (response.status_code, response.json()["detail"]) == (500, "error_max_turns")


@pytest.mark.parametrize("mode", ["bypassPermissions", "auto", "nonsense", None])
def test_permission_mode_refused(http, sdk, mode):
    body = {"prompt": "hi", "permission_mode": mode}
    assert http.post("/run/sync", json=body, headers=AUTH).status_code == 422
    assert sdk.calls == []


@pytest.mark.parametrize("tools", [["Bash"], ["Bash(ls:*)"], ["Read,Bash"], ["Read", "Bash"]])
def test_tools_refused(http, sdk, tools):
    body = {"prompt": "hi", "allowed_tools": tools}
    assert http.post("/run/sync", json=body, headers=AUTH).status_code == 422
    assert sdk.calls == []


def test_operator_can_permit_bash(http, sdk, monkeypatch):
    monkeypatch.setenv("CLAUDE_REMOTE_ALLOWED_TOOLS", "Read, Bash(git *)")
    body = {"prompt": "hi", "allowed_tools": ["Bash(git *)"]}
    assert http.post("/run/sync", json=body, headers=AUTH).status_code == 200
    assert sdk.calls[0].allowed_tools == ["Bash(git *)"]
    assert sdk.calls[0].tools == ["Bash", "Read"]


@pytest.mark.parametrize("mode", ["default", "acceptEdits", "plan", "dontAsk"])
def test_bash_is_unavailable_by_default(http, sdk, mode):
    http.post("/run/sync", json={"prompt": "hi", "permission_mode": mode}, headers=AUTH)
    assert sdk.calls[0].permission_mode == mode
    assert sdk.calls[0].tools == ["Edit", "Glob", "Grep", "Read", "Write"]


def test_empty_tool_list_stays_empty(http, sdk):
    http.post("/run/sync", json={"prompt": "hi", "allowed_tools": []}, headers=AUTH)
    assert sdk.calls[0].allowed_tools == []


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
@pytest.mark.parametrize("token", [None, "  ", TOKEN])
def test_server_starts_only_with_token(monkeypatch, host, token):
    started = []
    monkeypatch.setattr(remote_control.uvicorn, "run", lambda *a, **kw: started.append(kw["host"]))
    monkeypatch.setattr(sys, "argv", ["remote_control.py", "--host", host])
    monkeypatch.delenv("CLAUDE_REMOTE_TOKEN", raising=False)
    if token is not None:
        monkeypatch.setenv("CLAUDE_REMOTE_TOKEN", token)
    if token == TOKEN:
        remote_control.main()
        assert started == [host]
    else:
        with pytest.raises(SystemExit):
            remote_control.main()
        assert started == []


@pytest.mark.parametrize("run", [client.run_sync, client.run_stream])
def test_client_sends_token(monkeypatch, run):
    class Sent(Exception):
        pass

    def post(url, **kwargs):
        assert kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}"
        raise Sent

    monkeypatch.setenv("CLAUDE_REMOTE_TOKEN", TOKEN)
    monkeypatch.setattr(client.requests, "post", post)
    with pytest.raises(Sent):
        run("http://server", {"prompt": "hi"})
