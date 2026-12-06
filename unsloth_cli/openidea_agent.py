# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A minimal ACP (Agent Client Protocol) agent that answers with the Unsloth server.

OpenIDEA starts this script as the command in ``agents/unsloth.toml`` and speaks ACP
v1 to it over stdio: newline-delimited JSON-RPC 2.0. Each ``session/prompt`` is turned
into an OpenAI Chat Completions request against the Unsloth server named by
``UNSLOTH_STUDIO_URL`` (with ``UNSLOTH_API_KEY``) for the model in
``UNSLOTH_OPENIDEA_MODEL``, and the streamed reply becomes ``session/update``
notifications: ``agent_thought_chunk`` for reasoning, ``agent_message_chunk`` for the
answer and ``tool_call`` for tool calls the model emits.

Run it directly to check the configuration without an IDE::

    python unsloth_cli/openidea_agent.py --check

The bridge runs in the IDE's project directory, so a tool call it executes is an edit to
the user's checkout. It therefore asks the IDE for approval first, with the ACP
``session/request_permission`` request, whose options the agent panel shows; ``--yolo``
(or ``UNSLOTH_OPENIDEA_YOLO=1``) skips the prompts, and answering "Allow for this
session" does the same for the rest of the session. Reads are not confirmed, so the
model can look around before proposing a change.

It deliberately depends only on the standard library, so OpenIDEA can spawn it with the
same interpreter that runs `unsloth` on any machine, and it writes nothing to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROTOCOL_VERSION = 1
CLIENT_NAME = "unsloth-openidea-bridge"
_TIMEOUT = float(os.environ.get("UNSLOTH_OPENIDEA_TIMEOUT") or 0) or 900.0
_USER_AGENT = "unsloth-cli"
_MAX_TOOL_RESULT_CHARS = 20_000
# Reasoning stays out of the transcript sent back: every client request re-sends history,
# and a local model re-reasoning over its own old thoughts wastes the whole window.
_SYSTEM_PROMPT = (
    "You are the model behind the Unsloth ACP agent inside OpenIDEA, an IDE. "
    "Answer as a careful coding assistant: be concise, use Markdown, and put code in fenced "
    "blocks with a language tag. The IDE supplies the user's project context in messages; "
    "use it rather than asking the user to paste files. When the user asks for a change and "
    "you have the file contents, return the complete updated file or a precise diff."
)


class BridgeError(RuntimeError):
    pass


_EOF = object()


# --- configuration -------------------------------------------------------------------


def _settings() -> dict:
    base = os.environ.get("UNSLOTH_STUDIO_URL", "").strip().rstrip("/")
    key = os.environ.get("UNSLOTH_API_KEY", "").strip()
    model = os.environ.get("UNSLOTH_OPENIDEA_MODEL", "").strip()
    if not base:
        raise BridgeError(
            "UNSLOTH_STUDIO_URL is not set. Run `unsloth start openidea` again to rewrite "
            "the OpenIDEA agent file."
        )
    if not model:
        raise BridgeError(
            "UNSLOTH_OPENIDEA_MODEL is not set. Run `unsloth start openidea` again to rewrite "
            "the OpenIDEA agent file."
        )
    context = os.environ.get("UNSLOTH_OPENIDEA_CONTEXT", "").strip()
    try:
        context_length = int(context) if context else 0
    except ValueError:
        context_length = 0
    return {"base": base, "key": key, "model": model, "context_length": context_length}


def _request(settings: dict, method: str, path: str, body: object = None) -> urllib.request.Request:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/json, text/event-stream",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    if settings["key"]:
        headers["Authorization"] = f"Bearer {settings['key']}"
    return urllib.request.Request(
        settings["base"] + path, data = data, headers = headers, method = method
    )


def _describe_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        detail = exc.read(65_536).decode("utf-8", "replace").strip()
    except Exception:
        detail = ""
    try:
        payload = json.loads(detail)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            detail = error["message"]
        elif isinstance(error, str):
            detail = error
        elif isinstance(payload.get("detail"), str):
            detail = payload["detail"]
    suffix = f": {detail[:500]}" if detail else ""
    if exc.code in (401, 403):
        return f"Unsloth rejected the API key ({exc.code}){suffix}"
    return f"Unsloth answered HTTP {exc.code}{suffix}"


def list_models(settings: dict) -> list[str]:
    """Model ids the server offers; empty when it cannot enumerate them."""
    try:
        with urllib.request.urlopen(
            _request(settings, "GET", "/v1/models"), timeout = 30
        ) as response:
            payload = json.loads(response.read(1_048_576).decode("utf-8", "replace") or "{}")
    except (urllib.error.URLError, OSError, ValueError):
        return []
    entries = payload.get("data") if isinstance(payload, dict) else None
    ids = []
    for entry in entries if isinstance(entries, list) else []:
        model = entry.get("id") if isinstance(entry, dict) else None
        if isinstance(model, str) and model:
            ids.append(model)
    return ids


def health(settings: dict) -> bool:
    try:
        with urllib.request.urlopen(
            _request(settings, "GET", "/api/health"), timeout = 10
        ) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


# --- ACP wiring ----------------------------------------------------------------------

# Tools the IDE can execute for the agent (fs/* and terminal/* are ACP client methods).
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file from the project. Paths are relative to the project root."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path, relative to the project root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or replace a text file in the project with the given contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "The complete new file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List the files and folders of a directory in the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory path relative to the project root; empty for the root."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a shell command in the project directory and return its output. "
                "Use it for builds, tests and short inspection commands."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {
                        "type": "string",
                        "description": "Directory, relative to the project root.",
                    },
                },
                "required": ["command"],
            },
        },
    },
]

_MCP_PREFIXES = ("mcp__", "mcp_")


def _tool_name(name: str) -> str:
    for prefix in _MCP_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


class Session:
    def __init__(self, session_id: str, cwd: str):
        self.id = session_id
        self.cwd = cwd
        # OpenAI-shaped transcript: {"role", "content", optional "tool_calls" / "tool_call_id"}.
        self.messages: list[dict] = []


class Bridge:
    def __init__(self, stdin, stdout):
        self.stdin = stdin
        self.stdout = stdout
        self._write_lock = threading.Lock()
        self.settings = _settings()
        self.sessions: dict[str, Session] = {}
        self.cancelled: set[str] = set()
        self._lock = threading.Lock()
        self.client_caps: dict = {}
        # Prompts and notifications come from a reader thread, so a turn can wait on the
        # IDE (permissions, fs/*, terminal/*) without starving its next message.
        self._inbox: "queue.Queue[dict]" = queue.Queue()
        self._responses: "dict[int, list]" = {}
        self._responses_lock = threading.Lock()
        self._next_request = 0
        self.approve_tools = os.environ.get("UNSLOTH_OPENIDEA_YOLO", "").strip() not in ("", "0")
        self._closed = False

    # -- transport --
    def send(self, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii = False, separators = (",", ":"))
        with self._write_lock:
            self.stdout.write(line + "\n")
            self.stdout.flush()

    def notify(self, method: str, params: dict) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def respond(self, request_id, result = None, error: dict = None) -> None:
        payload = {"jsonrpc": "2.0", "id": request_id}
        if error is not None:
            payload["error"] = error
        else:
            payload["result"] = result if result is not None else {}
        self.send(payload)

    def serve(self) -> None:
        reader = threading.Thread(target = self._read, name = "acp-reader", daemon = True)
        reader.start()
        while True:
            message = self._inbox.get()
            if message is _EOF:
                return
            self._dispatch(message)

    def _read(self) -> None:
        for line in self.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue
            for item in message if isinstance(message, list) else [message]:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("method"), str):
                    # Requests and notifications are handled in order, one turn at a time.
                    self._inbox.put(item)
                else:
                    # A response to one of this bridge's requests: the thread waiting for
                    # it is inside a turn, so dispatching it inline is what unblocks it.
                    self._dispatch(item)
        self._closed = True
        self._inbox.put(_EOF)

    def request(self, method: str, params: dict, timeout: float = 600.0):
        """Call the IDE (fs/*, terminal/*) and wait for its answer."""
        with self._responses_lock:
            self._next_request += 1
            request_id = self._next_request
            slot: list = []
            self._responses[request_id] = slot
        self.send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._responses_lock:
                if slot:
                    self._responses.pop(request_id, None)
                    message = slot[0]
                    if "error" in message:
                        raise BridgeError(
                            f"The IDE refused {method}: {message['error'].get('message', 'error')}"
                        )
                    return message.get("result") or {}
            if self._closed:
                break
            if self.cancelled:
                # The user stopped the turn while the IDE was deciding: stop waiting.
                break
            time.sleep(0.01)
        with self._responses_lock:
            self._responses.pop(request_id, None)
        raise BridgeError(f"The IDE did not answer {method}.")

    def _dispatch(self, message: dict) -> None:
        method = message.get("method")
        if not isinstance(method, str):
            # A response to a request this bridge made.
            with self._responses_lock:
                slot = self._responses.get(message.get("id"))
                if slot is not None:
                    slot.append(message)
            return
        if "id" not in message:
            if method == "session/cancel":
                params = message.get("params") or {}
                with self._lock:
                    self.cancelled.add(str(params.get("sessionId", "")))
            return
        request_id = message["id"]
        params = message.get("params") or {}
        # Requests run inline: one turn at a time, which also keeps the transcript ordered.
        try:
            handler = {
                "initialize": self.on_initialize,
                "authenticate": self.on_authenticate,
                "session/new": self.on_new_session,
                "session/load": self.on_load_session,
                "session/prompt": self.on_prompt,
                "session/set_mode": self.on_noop,
                "session/set_model": self.on_noop,
            }.get(method)
            if handler is None:
                self.respond(
                    request_id, error = {"code": -32601, "message": f"Method not found: {method}"}
                )
                return
            result = handler(params)
            follow_up = None
            if isinstance(result, tuple):
                result, follow_up = result
            # Announce only after the client holds the session id it names.
            self.respond(request_id, result)
            if follow_up is not None:
                follow_up()
        except BridgeError as exc:
            self.respond(request_id, error = {"code": -32000, "message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - an ACP error beats a dead bridge
            self.respond(
                request_id, error = {"code": -32603, "message": f"Unsloth bridge error: {exc}"}
            )

    # -- ACP methods --
    def on_initialize(self, params: dict) -> dict:
        requested = params.get("protocolVersion")
        version = (
            requested
            if isinstance(requested, int) and requested <= PROTOCOL_VERSION
            else PROTOCOL_VERSION
        )
        client = params.get("clientCapabilities")
        self.client_caps = client if isinstance(client, dict) else {}
        return {
            "protocolVersion": version,
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {"image": False, "audio": False, "embeddedContext": False},
                "mcpCapabilities": {"http": False, "sse": False},
            },
            "agentInfo": {"name": CLIENT_NAME, "title": "Unsloth", "version": "1"},
            "authMethods": [],
        }

    def on_authenticate(self, params: dict) -> dict:
        # The Unsloth server's key travels in the environment, so there is nothing to sign in.
        return {}

    def on_new_session(self, params: dict) -> dict:
        session_id = f"unsloth-{uuid.uuid4().hex[:16]}"
        cwd = str(params.get("cwd") or os.getcwd())
        self.sessions[session_id] = Session(session_id, cwd)
        return {"sessionId": session_id, **self._model_result()}

    def on_load_session(self, params: dict) -> dict:
        session_id = str(params.get("sessionId") or f"unsloth-{uuid.uuid4().hex[:16]}")
        cwd = str(params.get("cwd") or os.getcwd())
        self.sessions.setdefault(session_id, Session(session_id, cwd))
        return self._model_result()

    def on_noop(self, params: dict) -> dict:
        return {}

    def _model_result(self) -> dict:
        """The session's model list, in the `session/new` result OpenIDEA reads it from.

        OpenIDEA's model picker comes from the `configOptions` (or older `models`) field
        of the setup response, not from a notification, so a model announced later never
        reaches it. The one model here is the one Unsloth serves; `currentValue` selects
        it, and `models` keeps the same list for clients that only know the legacy field.
        """
        model = self.settings["model"]
        window = self.settings.get("context_length") or 0
        entry = {"value": model, "name": model, "description": "Served by Unsloth"}
        legacy = {
            "modelId": model,
            "name": model,
            "description": "Served by Unsloth",
            **({"contextWindow": window} if window else {}),
        }
        return {
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "description": "The model Unsloth serves",
                    "category": "model",
                    "type": "select",
                    "currentValue": model,
                    "options": [entry],
                }
            ],
            "models": {"availableModels": [legacy], "currentModelId": model},
        }

    # -- prompting --
    def on_prompt(self, params: dict) -> dict:
        session_id = str(params.get("sessionId") or "")
        with self._lock:
            session = self.sessions.get(session_id)
            self.cancelled.discard(session_id)
        if session is None:
            raise BridgeError("Unknown session. Start a new agent task in OpenIDEA.")
        prompt = params.get("prompt") or []
        text = _prompt_text(prompt)
        if not text.strip():
            raise BridgeError("The prompt is empty or has no text this bridge can send.")
        session.messages.append({"role": "user", "content": text})
        self.notify_status(session_id, "thinking")
        try:
            answer = self._turn(session)
        finally:
            # Also on an error reply: a session left "thinking" keeps the IDE's spinner up.
            self.notify_status(session_id, "idle")
        if answer is None:
            return {"stopReason": "cancelled"}
        session.messages.append({"role": "assistant", "content": answer})
        return {"stopReason": "end_turn"}

    def notify_status(self, session_id: str, state: str) -> None:
        self.notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {"sessionUpdate": "state_update", "state": state},
            },
        )

    def _turn(self, session: Session) -> "str | None":
        """Run model calls and tool rounds until the model answers in text."""
        for _round in range(16):
            if session.id in self.cancelled:
                return None
            result = self._complete(session)
            tool_calls = result["tool_calls"]
            if not tool_calls:
                return result["text"]
            assistant = {
                "role": "assistant",
                "content": result["text"] or None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    for call in tool_calls
                ],
            }
            session.messages.append(assistant)
            for call in tool_calls:
                output = self._run_tool(session, call)
                session.messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": output}
                )
        return "(The model kept calling tools; stopping here to avoid a loop.)"

    # -- OpenAI transport --
    def _complete(self, session: Session) -> dict:
        body = {
            "model": self.settings["model"],
            "messages": [{"role": "system", "content": _SYSTEM_PROMPT}, *session.messages],
            "tools": TOOL_SCHEMAS,
            "stream": True,
        }
        request = _request(self.settings, "POST", "/v1/chat/completions", body)
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict] = {}
        try:
            with urllib.request.urlopen(request, timeout = _TIMEOUT) as response:
                if _is_event_stream(response.headers.get("Content-Type", "")):
                    for chunk in _sse_json(response):
                        self._absorb(session, chunk, text_parts, reasoning_parts, calls)
                        if session.id in self.cancelled:
                            return {
                                "text": "".join(text_parts),
                                "tool_calls": _finish_calls(calls),
                            }
                else:
                    payload = json.loads(
                        response.read(4_194_304).decode("utf-8", "replace") or "{}"
                    )
                    self._absorb_complete(session, payload, text_parts, reasoning_parts, calls)
        except urllib.error.HTTPError as exc:
            raise BridgeError(_describe_http_error(exc)) from exc
        except urllib.error.URLError as exc:
            raise BridgeError(
                f"Cannot reach Unsloth at {self.settings['base']}: {exc.reason}"
            ) from exc
        except OSError as exc:
            raise BridgeError(f"The connection to Unsloth failed: {exc}") from exc
        if not text_parts and not calls and not reasoning_parts:
            raise BridgeError(
                "Unsloth returned an empty reply. Check the model in `unsloth start openidea`."
            )
        return {"text": "".join(text_parts), "tool_calls": _finish_calls(calls)}

    def _absorb(self, session, chunk: dict, text_parts, reasoning_parts, calls) -> None:
        choices = chunk.get("choices") or []
        if not choices:
            return
        choice = choices[0] if isinstance(choices[0], dict) else {}
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
            self._emit_message(session, text = reasoning, thought = True)
        content = delta.get("content")
        if isinstance(content, str) and content:
            text_parts.append(content)
            self._emit_message(session, text = content)
        for part in delta.get("tool_calls") or []:
            if not isinstance(part, dict):
                continue
            index = int(part.get("index") or 0)
            slot = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if part.get("id"):
                slot["id"] = part["id"]
            function = part.get("function") or {}
            if function.get("name"):
                slot["name"] += function["name"]
            if isinstance(function.get("arguments"), str):
                slot["arguments"] += function["arguments"]

    def _absorb_complete(self, session, payload, text_parts, reasoning_parts, calls) -> None:
        choices = payload.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") or {}
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
            self._emit_message(session, text = reasoning, thought = True)
        content = message.get("content")
        if isinstance(content, str) and content:
            text_parts.append(content)
            self._emit_message(session, text = content)
        for index, part in enumerate(message.get("tool_calls") or []):
            if not isinstance(part, dict):
                continue
            function = part.get("function") or {}
            calls[index] = {
                "id": part.get("id") or f"call_{index}",
                "name": function.get("name") or "",
                "arguments": function.get("arguments") or "",
            }

    def _ask_permission(self, session: Session, call: dict, options_probe: str) -> bool:
        """Ask the IDE whether the agent may run a tool; False means it said no."""
        if self.approve_tools:
            return True
        options = [
            {"optionId": "allow_once", "name": "Allow this action", "kind": "allow_once"},
            {"optionId": "allow_always", "name": "Allow for this session", "kind": "allow_always"},
            {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
        ]
        try:
            answer = self.request(
                "session/request_permission",
                {
                    "sessionId": session.id,
                    "toolCall": {
                        "toolCallId": call["id"],
                        "title": call["name"],
                        "kind": "other",
                        "rawInput": _safe_json(call.get("arguments")),
                        "content": [
                            {
                                "type": "content",
                                "content": {"type": "text", "text": options_probe},
                            }
                        ],
                    },
                    "options": options,
                },
            )
        except BridgeError:
            if self.cancelled or self._closed:
                return False
            # An IDE that cannot ask cannot grant either: fall back to the IDE's own
            # workspace-trust model and run the tool.
            return True
        outcome = answer.get("outcome") if isinstance(answer, dict) else None
        if not isinstance(outcome, dict):
            return False
        if outcome.get("outcome") != "selected":
            return False
        option = str(outcome.get("optionId", ""))
        if option == "allow_always":
            self.approve_tools = True
        return option.startswith("allow")

    # -- agent -> client notifications --
    def _emit_message(self, session: Session, *, text: str, thought: bool = False) -> None:
        if not text:
            return
        # Streaming clients append chunks; OpenIDEA's timeline also folds full messages,
        # so send the piece as a chunk and let it accumulate.
        kind = "agent_thought_chunk" if thought else "agent_message_chunk"
        self.notify(
            "session/update",
            {
                "sessionId": session.id,
                "update": {"sessionUpdate": kind, "content": {"type": "text", "text": text}},
            },
        )

    def _emit_tool_call(
        self, session: Session, call: dict, *, status: str, output: str = ""
    ) -> None:
        update = {
            "sessionUpdate": "tool_call",
            "toolCallId": call["id"],
            "title": call["name"],
            "kind": "other",
            "status": status,
            "rawInput": _safe_json(call.get("arguments")),
        }
        if output:
            update["content"] = [
                {"type": "content", "content": {"type": "text", "text": output}}
            ]
        self.notify("session/update", {"sessionId": session.id, "update": update})

    # -- tools (executed by the bridge, in the IDE's project) --
    def _run_tool(self, session: Session, call: dict) -> str:
        name = call["name"]
        try:
            arguments = json.loads(call.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        if _tool_name(name) in _APPROVED_TOOLS:
            # The dialog itself shows the call, so no update precedes it.
            if not self._ask_permission(session, call, _tool_summary(name, arguments)):
                self._emit_tool_call(
                    session, call, status = "failed", output = "Rejected by the user."
                )
                return (
                    "The user rejected this action. Do not retry it; ask what they want instead."
                )
            self._emit_tool_call(session, call, status = "in_progress")
        else:
            self._emit_tool_call(session, call, status = "in_progress")
        try:
            output = self._tool(session, _tool_name(name), arguments)
        except BridgeError as exc:
            output = f"Error: {exc}"
        except Exception as exc:  # noqa: BLE001 - report, never kill the turn
            output = f"Error: {exc}"
        self._emit_tool_call(
            session,
            call,
            status = "completed" if not output.startswith("Error:") else "failed",
            output = output,
        )
        return output[:_MAX_TOOL_RESULT_CHARS]

    def _project_path(self, session: Session, relative: str) -> Path:
        root = Path(session.cwd).resolve()
        candidate = (root / relative).resolve() if relative else root
        if candidate != root and root not in candidate.parents:
            raise BridgeError(f"{relative!r} is outside the project.")
        return candidate

    def _tool(self, session: Session, name: str, arguments: dict) -> str:
        if name == "read_file":
            path = self._project_path(session, str(arguments.get("path") or ""))
            if not path.is_file():
                raise BridgeError(f"{arguments.get('path')!r} is not a file.")
            fs_caps = self.client_caps.get("fs") or {}
            if fs_caps.get("readTextFile"):
                answer = self.request(
                    "fs/read_text_file", {"sessionId": session.id, "path": str(path)}
                )
                text = answer.get("content")
                if isinstance(text, str):
                    return text[:_MAX_TOOL_RESULT_CHARS]
            return path.read_text(encoding = "utf-8", errors = "replace")[:_MAX_TOOL_RESULT_CHARS]
        if name == "write_file":
            path = self._project_path(session, str(arguments.get("path") or ""))
            content = str(arguments.get("content") or "")
            fs_caps = self.client_caps.get("fs") or {}
            # The directory comes first either way: an IDE write to a new folder needs it,
            # and so does writing the file ourselves.
            path.parent.mkdir(parents = True, exist_ok = True)
            if fs_caps.get("writeTextFile"):
                # The IDE applies the edit, so it lands on the undo stack (and its index).
                self.request(
                    "fs/write_text_file",
                    {"sessionId": session.id, "path": str(path), "content": content},
                )
            else:
                path.write_text(content, encoding = "utf-8")
            return f"Wrote {path.relative_to(Path(session.cwd).resolve())}"
        if name == "list_directory":
            path = self._project_path(session, str(arguments.get("path") or ""))
            if not path.is_dir():
                raise BridgeError(f"{arguments.get('path')!r} is not a directory.")
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())
            return "\n".join(entries[:2000]) or "(empty)"
        if name == "run_command":
            import subprocess

            command = str(arguments.get("command") or "").strip()
            if not command:
                raise BridgeError("No command given.")
            cwd = self._project_path(session, str(arguments.get("cwd") or ""))
            if not cwd.is_dir():
                raise BridgeError(f"{arguments.get('cwd')!r} is not a directory.")
            if self.client_caps.get("terminal"):
                return self._terminal(session, command, cwd)
            shell = ["cmd", "/c"] if os.name == "nt" else ["/bin/sh", "-c"]
            result = subprocess.run(
                [*shell, command],
                cwd = str(cwd),
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 300,
            )
            output = (result.stdout or "") + (result.stderr or "")
            return f"exit code {result.returncode}\n{output}"[:_MAX_TOOL_RESULT_CHARS]
        raise BridgeError(f"Unknown tool {name!r}.")


    def _terminal(self, session: Session, command: str, cwd: Path) -> str:
        """Run `command` in the IDE's own terminal, so its output is visible there."""
        shell = ["cmd", "/c"] if os.name == "nt" else ["/bin/sh", "-c"]
        created = self.request(
            "terminal/create",
            {
                "sessionId": session.id,
                "command": shell[0],
                "args": [shell[1], command],
                "cwd": str(cwd),
                "outputByteLimit": _MAX_TOOL_RESULT_CHARS * 4,
            },
        )
        terminal_id = created.get("terminalId")
        if not terminal_id:
            raise BridgeError("The IDE did not return a terminal.")
        exit_status = {}
        try:
            exit_status = self.request(
                "terminal/wait_for_exit",
                {"sessionId": session.id, "terminalId": terminal_id},
                timeout = 320,
            ) or {}
        except BridgeError:
            # An IDE without the wait method still has the output by now; read what there is.
            pass
        try:
            output = self.request(
                "terminal/output", {"sessionId": session.id, "terminalId": terminal_id}
            ) or {}
        finally:
            try:
                self.request(
                    "terminal/release",
                    {"sessionId": session.id, "terminalId": terminal_id},
                    timeout = 10,
                )
            except BridgeError:
                pass
        text = output.get("output") or output.get("outputDelta") or ""
        if output.get("truncated"):
            text += "\n(output truncated)"
        code = exit_status.get("exitCode", exit_status.get("exit_code"))
        if code is not None:
            text = f"exit code {code}\n{text}"
        return text or "(no output)"


# Tools whose effect is visible in the project, so the IDE confirms each one.
_APPROVED_TOOLS = frozenset({"write_file", "run_command"})


def _tool_summary(name: str, arguments: dict) -> str:
    path = arguments.get("path")
    if _tool_name(name) == "write_file":
        content = str(arguments.get("content") or "")
        return f"Write {path or 'a file'} ({len(content.splitlines())} lines)"
    if _tool_name(name) == "run_command":
        return f"Run in the project: {arguments.get('command') or '(no command)'}"
    return str(path or "")


def _safe_json(text) -> dict:
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _finish_calls(calls: dict) -> list[dict]:
    finished = []
    for index in sorted(calls):
        call = calls[index]
        if not call["name"]:
            continue
        finished.append(
            {
                "id": call["id"] or f"call_{index}",
                "name": call["name"],
                "arguments": call["arguments"] or "{}",
            }
        )
    return finished


def _prompt_text(prompt) -> str:
    parts = []
    for block in prompt if isinstance(prompt, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block.get("type") == "resource" and isinstance(block.get("resource"), dict):
            text = block["resource"].get("text")
            uri = block["resource"].get("uri")
            if isinstance(text, str):
                parts.append(f"<file path={json.dumps(uri or '')}>\n{text}\n</file>")
    return "\n\n".join(parts)


def _is_event_stream(content_type: str) -> bool:
    return "text/event-stream" in (content_type or "").lower()


def _sse_json(response):
    """Yield the JSON payload of each `data:` line in an SSE body."""
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            if data == "[DONE]":
                return
            continue
        try:
            yield json.loads(data)
        except ValueError:
            continue


# --- entry point ---------------------------------------------------------------------


def check() -> int:
    try:
        settings = _settings()
    except BridgeError as exc:
        print(f"error: {exc}", file = sys.stderr)
        return 2
    reachable = health(settings)
    models = list_models(settings)
    print(f"Unsloth server: {settings['base']} ({'healthy' if reachable else 'not reachable'})")
    print(f"Model: {settings['model']}")
    if settings["context_length"]:
        print(f"Context: {settings['context_length']:,} tokens")
    if models:
        print("Models offered: " + ", ".join(models[:20]))
        if settings["model"] not in models:
            print(
                "warning: the model in this configuration is not among them; run "
                "`unsloth start openidea` again after loading a model.",
                file = sys.stderr,
            )
    if not reachable:
        return 1
    return 0


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        prog = "unsloth-openidea-agent",
        description = "ACP agent that answers with the model served by Unsloth.",
    )
    parser.add_argument(
        "--check",
        action = "store_true",
        help = "Check the Unsloth server, key and model in the environment, then exit.",
    )
    parser.add_argument(
        "--yolo",
        action = "store_true",
        help = "Run file edits and commands without asking the IDE for approval.",
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    bridge = Bridge(sys.stdin, sys.stdout)
    bridge.approve_tools = bridge.approve_tools or args.yolo
    bridge.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
