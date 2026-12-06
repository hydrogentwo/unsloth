# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for the OpenIDEA integration: the agent file and the ACP bridge."""

import io
import json
import os
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from unsloth_cli import openidea, openidea_agent


# --- agent file ----------------------------------------------------------------------


def test_config_dir_follows_the_platform_rules(tmp_path):
    default = openidea.config_dir({}, home = tmp_path)
    if sys.platform == "darwin":
        assert default == tmp_path / "Library" / "Application Support" / "ai.l0ng.openidea"
    elif os.name == "nt":
        assert default.name == "ai.l0ng.openidea"
    else:
        assert default == tmp_path / ".config" / "ai.l0ng.openidea"
    assert openidea.config_dir({"XDG_CONFIG_HOME": str(tmp_path / "xdg")}, home = tmp_path) in (
        tmp_path / "xdg" / "ai.l0ng.openidea",
        tmp_path / ".config" / "ai.l0ng.openidea",
    )
    assert (
        openidea.config_dir({"APPDATA": str(tmp_path / "Roaming")}, home = tmp_path).name
        == "ai.l0ng.openidea"
    )


def test_config_dir_override_and_agent_path(tmp_path):
    config = openidea.config_dir({"OPENIDEA_CONFIG_DIR": str(tmp_path / "mine")})
    assert config == tmp_path / "mine"
    assert openidea.agent_file(config) == tmp_path / "mine" / "agents" / "unsloth.toml"


def _parse_toml(text: str) -> dict:
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads(text)


def test_agent_file_is_an_acp_stdio_command_with_its_environment(tmp_path):
    text = openidea.agent_file_text(
        "http://127.0.0.1:8888",
        "sk-unsloth-test",
        "unsloth/Qwen3.8-27B-GGUF",
        context_length = 32768,
        script = tmp_path / "openidea_agent.py",
    )
    config = _parse_toml(text)
    assert config["name"] == openidea.AGENT_NAME
    assert config["command"] == sys.executable
    assert config["args"] == [str(tmp_path / "openidea_agent.py")]
    assert config["env"] == {
        "UNSLOTH_STUDIO_URL": "http://127.0.0.1:8888",
        "UNSLOTH_API_KEY": "sk-unsloth-test",
        "UNSLOTH_OPENIDEA_MODEL": "unsloth/Qwen3.8-27B-GGUF",
        "UNSLOTH_OPENIDEA_CONTEXT": "32768",
    }


def test_yolo_is_written_for_both_the_arguments_and_the_environment(tmp_path):
    config = _parse_toml(
        openidea.agent_file_text(
            "http://127.0.0.1:8888", "k", "m", approve_tools = True, script = tmp_path / "a.py"
        )
    )
    assert config["args"] == [str(tmp_path / "a.py"), "--yolo"]
    assert config["env"]["UNSLOTH_OPENIDEA_YOLO"] == "1"
    # Rewriting for a plain launch turns it back off.
    plain = _parse_toml(
        openidea.agent_file_text("http://127.0.0.1:8888", "k", "m", script = tmp_path / "a.py")
    )
    assert plain["args"] == [str(tmp_path / "a.py")]
    assert "UNSLOTH_OPENIDEA_YOLO" not in plain["env"]


def test_no_launch_agent_file_carries_no_key(tmp_path):
    text = openidea.agent_file_text("http://127.0.0.1:8888", None, "m", script = tmp_path / "a.py")
    assert "UNSLOTH_API_KEY" not in _parse_toml(text)["env"]


def test_write_agent_file_is_private_and_idempotent(tmp_path):
    path = tmp_path / "agents" / "unsloth.toml"
    assert openidea.write_agent_file(path, "a = 1\n") is True
    assert path.read_text() == "a = 1\n"
    if os.name != "nt":
        assert (path.stat().st_mode & 0o777) == 0o600
    assert openidea.write_agent_file(path, "a = 1\n") is False
    assert openidea.write_agent_file(path, "a = 2\n") is True
    assert path.read_text() == "a = 2\n"


def test_remove_agent_file_reports_whether_it_removed_anything(tmp_path):
    path = tmp_path / "agents" / "unsloth.toml"
    path.parent.mkdir()
    path.write_text("a = 1\n")
    assert openidea.remove_agent_file(path) is True
    assert openidea.remove_agent_file(path) is False


def test_the_shipped_script_is_next_to_the_module():
    script = openidea.bridge_script_path()
    assert script.name == "openidea_agent.py"
    assert script.is_file()


def test_registered_agents_lists_agent_files(tmp_path):
    assert openidea.registered_agents(tmp_path) == []
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "unsloth.toml").write_text("")
    (tmp_path / "agents" / "other.toml").write_text("")
    (tmp_path / "agents" / "notes.md").write_text("")
    assert openidea.registered_agents(tmp_path) == ["other", "unsloth"]


# --- bridge --------------------------------------------------------------------------


def _bridge(
    monkeypatch, tmp_path, *, base = "http://127.0.0.1:9", model = "test-model", yolo = True
) -> tuple:
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", base)
    monkeypatch.setenv("UNSLOTH_API_KEY", "bridge-key")
    monkeypatch.setenv("UNSLOTH_OPENIDEA_MODEL", model)
    monkeypatch.setenv("UNSLOTH_OPENIDEA_CONTEXT", "32768")
    if yolo:
        monkeypatch.setenv("UNSLOTH_OPENIDEA_YOLO", "1")
    else:
        monkeypatch.delenv("UNSLOTH_OPENIDEA_YOLO", raising = False)
    out = io.StringIO()
    bridge = openidea_agent.Bridge(io.StringIO(""), out)
    return bridge, out


def _answer_permission(bridge, out, option_id):
    """Answer the bridge's permission request the way an IDE's dialog would."""

    def answer():
        for _ in range(500):
            for message in _messages(out):
                if message.get("method") == "session/request_permission":
                    bridge._dispatch(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "result": {
                                "outcome": {"outcome": "selected", "optionId": option_id}
                            },
                        }
                    )
                    return
            threading.Event().wait(0.01)

    threading.Thread(target = answer, daemon = True).start()


def _messages(out: io.StringIO) -> list:
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


def test_initialize_negotiates_v1_and_reports_capabilities(monkeypatch, tmp_path):
    bridge, out = _bridge(monkeypatch, tmp_path)
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 2}}
    )
    reply = _messages(out)[0]
    assert reply["id"] == 1
    assert reply["result"]["protocolVersion"] == 1
    assert reply["result"]["agentCapabilities"]["loadSession"] is True


def test_new_session_reports_the_model_in_the_result_the_ide_reads(monkeypatch, tmp_path):
    # OpenIDEA fills its model picker from the session/new result, not from a notification.
    bridge, out = _bridge(monkeypatch, tmp_path)
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}}
    )
    result = _messages(out)[0]["result"]
    assert result["sessionId"]
    option = result["configOptions"][0]
    assert option["id"] == "model" and option["category"] == "model"
    assert option["currentValue"] == "test-model"
    assert option["options"] == [
        {"value": "test-model", "name": "test-model", "description": "Served by Unsloth"}
    ]
    models = result["models"]
    assert models["currentModelId"] == "test-model"
    assert models["availableModels"][0]["modelId"] == "test-model"
    assert models["availableModels"][0]["contextWindow"] == 32768
    assert len(_messages(out)) == 1


def test_load_session_also_reports_the_model(monkeypatch, tmp_path):
    bridge, out = _bridge(monkeypatch, tmp_path)
    bridge._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/load",
            "params": {"sessionId": "existing", "cwd": str(tmp_path)},
        }
    )
    assert _messages(out)[0]["result"]["models"]["currentModelId"] == "test-model"
    assert "existing" in bridge.sessions


def test_unknown_methods_answer_with_an_acp_error(monkeypatch, tmp_path):
    bridge, out = _bridge(monkeypatch, tmp_path)
    bridge._dispatch({"jsonrpc": "2.0", "id": 3, "method": "session/fork", "params": {}})
    assert _messages(out)[0]["error"]["code"] == -32601


def test_prompt_to_an_unreachable_server_is_an_error_not_a_crash(monkeypatch, tmp_path):
    bridge, out = _bridge(monkeypatch, tmp_path, base = "http://127.0.0.1:9")
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 4, "method": "session/new", "params": {"cwd": str(tmp_path)}}
    )
    session_id = _messages(out)[0]["result"]["sessionId"]
    bridge._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "hi"}]},
        }
    )
    reply = _messages(out)[-1]
    assert reply["id"] == 5
    assert "Cannot reach Unsloth" in reply["error"]["message"]


class _ChatBackend(BaseHTTPRequestHandler):
    replies: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        self.__class__.requests.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in self.__class__.replies.pop(0):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def chat_backend():
    _ChatBackend.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatBackend)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()


def _chunk(text = None, reasoning = None, tool_call = None):
    delta = {}
    if text is not None:
        delta["content"] = text
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_call is not None:
        delta["tool_calls"] = [tool_call]
    return {"choices": [{"delta": delta, "finish_reason": None}]}


def test_a_prompt_streams_text_chunks_to_the_ide(monkeypatch, tmp_path, chat_backend):
    _ChatBackend.replies = [[_chunk(text = "Hel"), _chunk(text = "lo"), {"choices": [{"delta": {}, "finish_reason": "stop"}]}]]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    out.seek(0)
    out.truncate(0)
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "Say hello"}]}}
    )
    messages = _messages(out)
    chunks = [
        m["params"]["update"]["content"]["text"]
        for m in messages
        if m.get("method") == "session/update"
        and m["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    ]
    assert "".join(chunks) == "Hello"
    assert messages[-1]["result"]["stopReason"] == "end_turn"
    request = _ChatBackend.requests[0]
    assert request["model"] == "test-model"
    assert request["stream"] is True
    assert request["messages"][-1] == {"role": "user", "content": "Say hello"}


def test_reasoning_streams_as_thought_chunks(monkeypatch, tmp_path, chat_backend):
    _ChatBackend.replies = [[_chunk(reasoning = "Thinking…"), _chunk(text = "Answer")]]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    out.seek(0)
    out.truncate(0)
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "q"}]}}
    )
    thoughts = [
        m["params"]["update"]["content"]["text"]
        for m in _messages(out)
        if m.get("method") == "session/update"
        and m["params"]["update"]["sessionUpdate"] == "agent_thought_chunk"
    ]
    assert thoughts == ["Thinking…"]


def test_a_tool_call_runs_against_the_project_and_feeds_back(monkeypatch, tmp_path, chat_backend):
    (tmp_path / "hello.txt").write_text("old\n")
    _ChatBackend.replies = [
        [
            _chunk(
                tool_call = {
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "write_file", "arguments": json.dumps({"path": "hello.txt", "content": "new\n"})},
                }
            )
        ],
        [_chunk(text = "Done")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "write it"}]}}
    )
    assert (tmp_path / "hello.txt").read_text() == "new\n"
    tool_updates = [
        m["params"]["update"]
        for m in _messages(out)
        if m.get("method") == "session/update" and m["params"]["update"]["sessionUpdate"] == "tool_call"
    ]
    assert [update["status"] for update in tool_updates] == ["in_progress", "completed"]
    assert tool_updates[0]["title"] == "write_file"
    # The second model call carries the assistant's tool call and the tool's result.
    second = _ChatBackend.requests[1]["messages"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["tool_calls"][0]["function"]["name"] == "write_file"
    assert second[-1]["role"] == "tool"
    assert second[-1]["tool_call_id"] == "call_1"


def test_a_tool_call_is_refused_when_the_user_rejects_it(monkeypatch, tmp_path, chat_backend):
    (tmp_path / "keep.txt").write_text("original\n")
    _ChatBackend.replies = [
        [_chunk(tool_call = {"index": 0, "id": "c", "function": {"name": "write_file", "arguments": json.dumps({"path": "keep.txt", "content": "changed"})}})],
        [_chunk(text = "Understood")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend, yolo = False)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    _answer_permission(bridge, out, "reject_once")
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "edit"}]}}
    )
    assert (tmp_path / "keep.txt").read_text() == "original\n"
    tool_messages = [m for m in _ChatBackend.requests[1]["messages"] if m.get("role") == "tool"]
    assert "rejected" in tool_messages[-1]["content"].lower()
    updates = [
        m["params"]["update"]
        for m in _messages(out)
        if m.get("method") == "session/update" and m["params"]["update"]["sessionUpdate"] == "tool_call"
    ]
    assert [u["status"] for u in updates] == ["failed"]


def test_allow_always_skips_later_prompts_for_the_session(monkeypatch, tmp_path, chat_backend):
    _ChatBackend.replies = [
        [_chunk(tool_call = {"index": 0, "id": "c1", "function": {"name": "write_file", "arguments": json.dumps({"path": "a.txt", "content": "1"})}})],
        [_chunk(text = "one")],
        [_chunk(tool_call = {"index": 0, "id": "c2", "function": {"name": "write_file", "arguments": json.dumps({"path": "b.txt", "content": "2"})}})],
        [_chunk(text = "two")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend, yolo = False)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    _answer_permission(bridge, out, "allow_always")
    for prompt in ("one", "two"):
        bridge._dispatch(
            {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]}}
        )
    assert (tmp_path / "a.txt").read_text() == "1"
    assert (tmp_path / "b.txt").read_text() == "2"
    permission_requests = [
        m for m in _messages(out) if m.get("method") == "session/request_permission"
    ]
    # The second write never asks: the first answer covered the session.
    assert [m["params"]["toolCall"]["title"] for m in permission_requests] == ["write_file"]


def test_a_path_outside_the_project_is_refused(monkeypatch, tmp_path, chat_backend):
    _ChatBackend.replies = [
        [_chunk(tool_call = {"index": 0, "id": "c", "function": {"name": "read_file", "arguments": json.dumps({"path": "../escape.txt"})}})],
        [_chunk(text = "ok")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "x"}]}}
    )
    tool_messages = [
        m for m in _ChatBackend.requests[1]["messages"] if m.get("role") == "tool"
    ]
    assert "outside the project" in tool_messages[-1]["content"]


def test_file_reads_go_through_the_ide_when_it_offers_the_filesystem_capability(
    monkeypatch, tmp_path, chat_backend
):
    (tmp_path / "a.txt").write_text("disk\n")
    _ChatBackend.replies = [
        [_chunk(tool_call = {"index": 0, "id": "c", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})}}),],
        [_chunk(text = "ok")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": False}}},
        }
    )
    bridge._dispatch({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = [
        m for m in _messages(out) if m.get("id") == 2
    ][0]["result"]["sessionId"]

    # Answer the bridge's fs/read_text_file request from a reader thread, as an IDE would.
    def answer():
        for _ in range(200):
            for message in _messages(out):
                if message.get("method") == "fs/read_text_file":
                    bridge._dispatch(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "result": {"content": "from the IDE\n"},
                        }
                    )
                    return
            threading.Event().wait(0.01)

    threading.Thread(target = answer, daemon = True).start()
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "read"}]}}
    )
    tool_messages = [m for m in _ChatBackend.requests[1]["messages"] if m.get("role") == "tool"]
    assert tool_messages[-1]["content"] == "from the IDE\n"


def test_the_bridge_speaks_acp_over_a_real_stdio_pipe(tmp_path, chat_backend):
    """Spawn the script as OpenIDEA does and answer its permission request."""
    import subprocess
    import time

    _ChatBackend.replies = [
        [_chunk(tool_call = {"index": 0, "id": "c", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo hi"})}})],
        [_chunk(text = "Ran it.")],
        [_chunk(text = "unused")],
    ]
    env = {
        **os.environ,
        "UNSLOTH_STUDIO_URL": chat_backend,
        "UNSLOTH_API_KEY": "k",
        "UNSLOTH_OPENIDEA_MODEL": "m",
    }
    proc = subprocess.Popen(
        [sys.executable, str(openidea.bridge_script_path())],
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        text = True,
        env = env,
        cwd = str(tmp_path),
    )
    seen = []
    reader = threading.Thread(
        target = lambda: [seen.append(json.loads(line)) for line in proc.stdout], daemon = True
    )
    reader.start()

    def send(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
    send({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not any(m.get("id") == 2 for m in seen):
        time.sleep(0.02)
    session_id = next(m for m in seen if m.get("id") == 2)["result"]["sessionId"]
    send(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "run echo"}]},
        }
    )
    answered = False
    while time.monotonic() < deadline and not any(m.get("id") == 3 for m in seen):
        for message in list(seen):
            if message.get("method") == "session/request_permission" and not answered:
                answered = True
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
                    }
                )
        time.sleep(0.02)
    proc.stdin.close()
    assert proc.wait(timeout = 10) == 0
    reply = next(m for m in seen if m.get("id") == 3)
    assert reply["result"]["stopReason"] == "end_turn"
    text = "".join(
        m["params"]["update"]["content"]["text"]
        for m in seen
        if m.get("method") == "session/update"
        and m["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    )
    assert text == "Ran it."
    completed = [
        m["params"]["update"]
        for m in seen
        if m.get("method") == "session/update"
        and m["params"]["update"]["sessionUpdate"] == "tool_call"
        and m["params"]["update"]["status"] == "completed"
    ]
    assert completed and "hi" in completed[0]["content"][0]["content"]["text"]


def test_check_reports_an_unreachable_server(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("UNSLOTH_OPENIDEA_MODEL", "m")
    monkeypatch.delenv("UNSLOTH_OPENIDEA_TIMEOUT", raising = False)
    assert openidea_agent.check() == 1
    output = capsys.readouterr().out
    assert "not reachable" in output


def test_check_names_a_missing_model(monkeypatch, capsys):
    monkeypatch.delenv("UNSLOTH_OPENIDEA_MODEL", raising = False)
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:9")
    assert openidea_agent.check() == 2
    assert "UNSLOTH_OPENIDEA_MODEL" in capsys.readouterr().err


def test_prompt_text_flattens_acp_blocks():
    text = openidea_agent._prompt_text(
        [
            {"type": "text", "text": "fix this"},
            {"type": "resource", "resource": {"uri": "file:///a.py", "text": "print(1)"}},
            {"type": "image", "data": "…"},
        ]
    )
    assert "fix this" in text
    assert '<file path="file:///a.py">' in text
    assert "print(1)" in text


def test_a_failed_turn_still_leaves_the_session_idle(monkeypatch, tmp_path):
    # An error reply must not leave the IDE's spinner running.
    bridge, out = _bridge(monkeypatch, tmp_path, base = "http://127.0.0.1:9")
    bridge._dispatch(
        {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}}
    )
    session_id = _messages(out)[0]["result"]["sessionId"]
    bridge._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "hi"}]},
        }
    )
    states = [
        m["params"]["update"]["state"]
        for m in _messages(out)
        if m.get("method") == "session/update"
        and m["params"]["update"].get("sessionUpdate") == "state_update"
    ]
    assert states == ["thinking", "idle"]


def test_ide_command_prefers_the_openidea_command_on_path():
    assert openidea.ide_command(lambda name: "/usr/local/bin/openidea") == (
        "/usr/local/bin/openidea"
    )


def test_ide_command_returns_none_without_a_command_or_a_known_install():
    assert openidea.ide_command(lambda name: None) is None


def test_a_write_goes_through_the_ide_when_it_can_apply_edits(monkeypatch, tmp_path, chat_backend):
    # ACP's fs/write_text_file creates or overwrites, so new files land on the undo stack too.
    _ChatBackend.replies = [
        [
            _chunk(
                tool_call = {
                    "index": 0,
                    "id": "c1",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({"path": "fresh/new.txt", "content": "hi\n"}),
                    },
                }
            )
        ],
        [_chunk(text = "Done")],
    ]
    bridge, out = _bridge(monkeypatch, tmp_path, base = chat_backend)
    bridge.client_caps = {"fs": {"readTextFile": True, "writeTextFile": True}}
    bridge._dispatch({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(tmp_path)}})
    session_id = _messages(out)[0]["result"]["sessionId"]

    def ide() -> None:
        # Stand in for OpenIDEA: apply the edit it is asked to make.
        for _ in range(500):
            for message in _messages(out):
                if message.get("method") == "fs/write_text_file":
                    target = Path(message["params"]["path"])
                    target.parent.mkdir(parents = True, exist_ok = True)
                    target.write_text(message["params"]["content"])
                    bridge._dispatch({"jsonrpc": "2.0", "id": message["id"], "result": None})
                    return
            threading.Event().wait(0.01)

    threading.Thread(target = ide, daemon = True).start()
    bridge._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": [{"type": "text", "text": "write"}]},
        }
    )
    assert (tmp_path / "fresh" / "new.txt").read_text() == "hi\n"
    asked = [m for m in _messages(out) if m.get("method") == "fs/write_text_file"]
    assert [m["params"]["path"] for m in asked] == [str(tmp_path / "fresh" / "new.txt")]
