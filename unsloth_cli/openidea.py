# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OpenIDEA (https://github.com/l0ng-ai/openidea) support for `unsloth start openidea`.

OpenIDEA is a Rust IDE that runs coding agents over the Agent Client Protocol (ACP) and
has no OpenAI-compatible provider picker of its own. Its documented extension point is
an agent file, ``agents/<id>.toml`` in OpenIDEA's configuration directory, which names
a command that speaks ACP over stdio.

So the integration is:

* ``unsloth_cli/openidea_agent.py`` -- a small ACP stdio agent that forwards each prompt
  to the Unsloth server as OpenAI Chat Completions and streams the reply (and any tool
  calls the model emits) back as ACP session updates.
* ``unsloth start openidea`` -- writes ``agents/unsloth.toml`` pointing at that bridge,
  with the server URL, key and model in its ``[env]`` table, then launches OpenIDEA on
  the current project. The agent shows up as "Unsloth (local model)" in New Agent Task
  and the Agents tool window, where Unsloth asks the IDE for approval before a file
  write or a command (``--yolo`` approves them in the bridge instead).

Nothing outside that one agent file is touched: OpenIDEA's own settings, and the
configuration of its built-in agents (Claude Code, Codex, Copilot), are left alone.
Those built-ins reach a local model through their own ``unsloth start claude`` /
``unsloth start codex`` setups, which OpenIDEA reads from the same config files.

"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

# The bridge keeps to the ACP v1 baseline (JSON-RPC over stdio, newline-delimited).
ACP_PROTOCOL_VERSION = 1
AGENT_ID = "unsloth"
AGENT_NAME = "Unsloth (local model)"

# Names shared between the generated agent file and the bridge process.
ENV_BASE = "UNSLOTH_STUDIO_URL"
ENV_KEY = "UNSLOTH_API_KEY"
ENV_MODEL = "UNSLOTH_OPENIDEA_MODEL"
ENV_CONTEXT = "UNSLOTH_OPENIDEA_CONTEXT"
# Set by `--yolo`: the bridge then skips the IDE's permission prompts for its own tools.
ENV_YOLO = "UNSLOTH_OPENIDEA_YOLO"

# The `openidea` shell command the IDE installs (Tools/OpenIDEA menu) and its bundle
# locations, so a desktop launch works before/without that command.
# What "Install 'openidea' Command" should leave behind: a link to the macOS launcher
# script, or a wrapper next to the executable on Windows and Linux. These are the
# fallbacks for a copy whose command was never installed, so `unsloth start openidea`
# can still open the IDE. On macOS the GUI binary is wrong: it opens a window instead of
# forwarding the request to the running app, so only the launcher script is used.
_MAC_LAUNCHER = "/Applications/OpenIDEA.app/Contents/Resources/bin/openidea"
_WINDOWS_LAUNCHERS = (
    "%LOCALAPPDATA%\\OpenIDEA\\bin\\openidea.cmd",
    "%LOCALAPPDATA%\\Programs\\OpenIDEA\\OpenIDEA.exe",
)
_LINUX_LAUNCHERS = (
    "~/.local/bin/openidea",
    "/usr/bin/openidea",
    "/opt/OpenIDEA/openidea",
    "/opt/openidea/openidea",
)


def config_dir(env: Optional[dict] = None, *, home: Optional[Path] = None) -> Path:
    """OpenIDEA's configuration directory (the parent of ``agents/``), per OS.

    ``OPENIDEA_CONFIG_DIR`` overrides it, which keeps tests and portable installs
    deterministic; without it the path mirrors the agents guide:
    ``~/Library/Application Support/ai.l0ng.openidea`` on macOS,
    ``%APPDATA%\\ai.l0ng.openidea`` on Windows and
    ``~/.config/ai.l0ng.openidea`` (or ``$XDG_CONFIG_HOME``) elsewhere.
    """
    env = os.environ if env is None else env
    override = env.get("OPENIDEA_CONFIG_DIR", "").strip()
    if override:
        return Path(os.path.expandvars(os.path.expanduser(override)))
    home = Path.home() if home is None else home
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "ai.l0ng.openidea"
    if os.name == "nt":
        appdata = env.get("APPDATA", "").strip()
        root = Path(os.path.expandvars(appdata)) if appdata else home / "AppData" / "Roaming"
        return root / "ai.l0ng.openidea"
    xdg = env.get("XDG_CONFIG_HOME", "").strip()
    root = Path(os.path.expandvars(os.path.expanduser(xdg))) if xdg else home / ".config"
    return root / "ai.l0ng.openidea"


def agent_file(config: Path, agent_id: str = AGENT_ID) -> Path:
    return config / "agents" / f"{agent_id}.toml"


def bridge_script_path() -> Path:
    return Path(__file__).with_name("openidea_agent.py")


def _toml_string(value: str) -> str:
    # JSON string escaping is valid TOML basic-string escaping for these values.
    return json.dumps(value)


def agent_file_text(
    base: str,
    key: Optional[str],
    model: str,
    *,
    context_length: Optional[int] = None,
    approve_tools: bool = False,
    script: Optional[Path] = None,
) -> str:
    """The ``agents/unsloth.toml`` that registers the bridge as an ACP agent.

    ``key=None`` writes no key, so a ``--no-launch`` recipe can hand the file to a
    machine that gets the secret from the exported environment instead.
    ``approve_tools`` writes ``--yolo`` into the bridge's own arguments, which is
    re-evaluated on every rewrite, so a later run without ``--yolo`` turns it off.
    """
    script = bridge_script_path() if script is None else script
    args = [_toml_string(str(script))] + (['"--yolo"'] if approve_tools else [])
    lines = [
        "# Written by `unsloth start openidea`. Delete this file to unregister the agent.",
        f"name = {_toml_string(AGENT_NAME)}",
        f"command = {_toml_string(sys.executable)}",
        f"args = [{', '.join(args)}]",
        "",
        "[env]",
        f"{ENV_BASE} = {_toml_string(base)}",
        f"{ENV_MODEL} = {_toml_string(model)}",
    ]
    if key:
        lines.append(f"{ENV_KEY} = {_toml_string(key)}")
    if context_length:
        lines.append(f'{ENV_CONTEXT} = "{int(context_length)}"')
    if approve_tools:
        # Kept in the environment too, so a hand-edited args list does not silently
        # re-enable prompts that --yolo was meant to skip.
        lines.append(f'{ENV_YOLO} = "1"')
    return "\n".join(lines) + "\n"


def write_agent_file(path: Path, text: str) -> bool:
    """Write the agent file 0600; True only when its content changed."""
    try:
        existing = path.read_text(encoding = "utf-8")
    except OSError:
        existing = None
    if existing == text:
        return False
    path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
    tmp = path.with_name(path.name + ".tmp")
    # Replace rather than truncate: a running bridge may still be reading the old file.
    tmp.write_text(text, encoding = "utf-8")
    if os.name != "nt":
        os.chmod(tmp, 0o600)
    tmp.replace(path)
    return True


def remove_agent_file(path: Path) -> bool:
    """Delete a bridge agent file; False when there was nothing to delete."""
    try:
        path.unlink()
    except (FileNotFoundError, OSError):
        return False
    return True


def agent_env(base: str, key: str, model: str, context_length: Optional[int] = None) -> dict:
    """Environment the bridge is launched with (also what a recipe exports)."""
    env = {ENV_BASE: base.rstrip("/"), ENV_KEY: key, ENV_MODEL: model}
    if context_length:
        env[ENV_CONTEXT] = str(int(context_length))
    return env


def registered_agents(config: Path) -> list[str]:
    """Agent ids OpenIDEA will list from ``<config>/agents/*.toml``."""
    try:
        return sorted(p.stem for p in (config / "agents").glob("*.toml"))
    except OSError:
        return []


def ide_command(which) -> Optional[str]:
    """The command that opens OpenIDEA, resolved the way the IDE documents it.

    ``which`` is passed in so the caller's PATH handling (install dirs, Windows
    registry) applies. macOS falls back to the app bundle and Windows to its launcher,
    so a desktop install without the IDE's Install 'openidea' Command still launches.
    """
    found = which("openidea")
    if found:
        return found
    if sys.platform == "darwin":
        launcher = Path(os.path.expanduser(_MAC_LAUNCHER))
        return str(launcher) if launcher.is_file() else None
    candidates = _WINDOWS_LAUNCHERS if os.name == "nt" else _LINUX_LAUNCHERS
    for candidate in candidates:
        expanded = Path(os.path.expanduser(os.path.expandvars(candidate)))
        if expanded.is_file():
            return str(expanded)
    return None


__all__ = [
    "ACP_PROTOCOL_VERSION",
    "AGENT_ID",
    "AGENT_NAME",
    "ENV_BASE",
    "ENV_CONTEXT",
    "ENV_KEY",
    "ENV_MODEL",
    "ENV_YOLO",
    "agent_env",
    "agent_file",
    "agent_file_text",
    "bridge_script_path",
    "config_dir",
    "ide_command",
    "registered_agents",
    "remove_agent_file",
    "write_agent_file",
]
