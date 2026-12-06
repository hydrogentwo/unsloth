# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Unsloth panel -- an OpenIDEA plugin that `unsloth start openidea` installs.

`unsloth start openidea` registers the ACP agent, so the model Unsloth serves shows up
in New Agent Task. This module adds the other half: a tool window OpenIDEA shows on the
right of the editor with the server's state, the model it serves, its speed and memory,
the loaded models, and one click to open Studio -- so the model is visible where the
user works, not only in a settings tab.

OpenIDEA extends its UI through plugins: a directory with a ``plugin.toml`` manifest,
installed by copying it into the IDE's plugins folder (or linked to that folder during
development). The panel is a *web view*: ``[[contributes.views]]`` with ``web``, a page
from the package rendered in a sandboxed frame. That frame has an opaque origin, no
cookies, no storage and -- by the IDE's own Content-Security-Policy
(``src-tauri/src/plugin_web.rs``) -- no network, so the page cannot call the Unsloth
server itself. It draws what the plugin's code fetches: the page sends a small JSON
request with ``openidea.postMessage``, the plugin answers with ``host::fetch`` and
``host::post_view_message``. Keeping the UI in the page (rather than a rendered ``tree``
or ``form``) is what lets it show a live sparkline and theme itself with the IDE's CSS
variables.

The server URL reaches the plugin as a *setting* and the API key as a *secret*
(``[[contributes.secrets]]``), which the IDE keeps in the system keychain and fills into
a request header from ``{{secret:apiKey}}``: the page, and anything the page loads, never
sees a credential, and the plugin's code cannot read it either. The key is therefore
never written into a setting the page can read.

``unsloth start openidea`` writes the setting into OpenIDEA's ``settings.toml`` (under
``[plugins."unsloth.studio"]``) and installs the package; both are idempotent, and a
rewrite drops what an earlier run left behind (a stale URL from a server that has since
moved port). The package is shipped with Unsloth, next to this module, so a wheel ships
it too (see ``[tool.setuptools.package-data]`` in ``pyproject.toml``).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Optional

# The plugin's identity inside OpenIDEA: `<publisher>.<name>`, each segment matching
# `[a-z0-9][a-z0-9_-]*` and the whole at most 64 bytes. The publisher is the namespace
# the package would be signed with if it were published, so it is Unsloth's.
PLUGIN_ID = "unsloth.studio"
PLUGIN_NAME = "Unsloth"
PLUGIN_VERSION = "0.1.0"
# The oldest plugin API the package may declare. Everything the manifest uses exists at
# 1.0; `engines.openidea = "^1.3"` is the first release with the tool-window header and
# settings surface this package was written against, so a newer IDE is required.
PLUGIN_ENGINE = "^1.3"

# Setting keys, as `settings.schema.json` declares them. The API key is not one: it is a
# secret, held by the IDE's keychain.
SETTING_URL = "studioUrl"
SETTING_POLL_SECONDS = "pollSeconds"
SECRET_KEY = "apiKey"
DEFAULT_POLL_SECONDS = 5

# Where OpenIDEA installs a package: `<plugins>/<id>/<version>/` with a flat `active`
# pointer next to it (`crates/ide-host/src/plugins/install.rs`).
POINTER_FILE = "active"
_PACKAGE_DIR = Path(__file__).with_name("openidea_plugin")


def package_dir() -> Path:
    """The shipped plugin package (the directory holding ``plugin.toml``)."""
    return _PACKAGE_DIR


def plugin_manifest(source: Optional[Path] = None) -> dict:
    """The package's ``plugin.toml``, parsed."""
    root = package_dir() if source is None else source
    return tomllib.loads((root / "plugin.toml").read_text(encoding = "utf-8"))


def settings_schema(source: Optional[Path] = None) -> dict:
    """``settings.schema.json`` of the package, parsed."""
    root = package_dir() if source is None else source
    return json.loads((root / "settings.schema.json").read_text(encoding = "utf-8"))


def plugins_dir(env: Optional[dict] = None, *, data_dir: Optional[Path] = None) -> Path:
    """OpenIDEA's plugins directory: ``$OPENIDEA_PLUGINS_DIR``, else the app data dir.

    The IDE resolves this itself (``$OPENIDEA_PLUGINS_DIR`` first, then
    ``ai.l0ng.openidea/plugins`` in the platform's data directory); a desktop build keeps
    its data next to its config on macOS and Windows and under ``$XDG_DATA_HOME`` (or
    ``~/.local/share``) on Linux. The override wins everywhere, which is also what a
    development build of the IDE needs, and what keeps tests deterministic.
    """
    env = os.environ if env is None else env
    override = env.get("OPENIDEA_PLUGINS_DIR", "").strip()
    if override:
        return Path(os.path.expandvars(os.path.expanduser(override)))
    if data_dir is not None:
        return Path(data_dir) / "plugins"
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "ai.l0ng.openidea" / "plugins"
    if os.name == "nt":
        appdata = env.get("APPDATA", "").strip()
        root = Path(os.path.expandvars(appdata)) if appdata else home / "AppData" / "Roaming"
        return root / "ai.l0ng.openidea" / "plugins"
    xdg = env.get("XDG_DATA_HOME", "").strip()
    root = Path(os.path.expandvars(os.path.expanduser(xdg))) if xdg else home / ".local" / "share"
    return root / "ai.l0ng.openidea" / "plugins"


def installed_dir(plugins: Optional[Path] = None) -> Path:
    """Where the installed copy lives: ``<plugins>/unsloth.studio``."""
    return (plugins if plugins is not None else plugins_dir()) / PLUGIN_ID


def _package_files(root: Path) -> list[Path]:
    """Every file of the package, relative to ``root``, sorted.

    A plain recursive walk for the copy: the IDE's own checker enforces the package's
    limits (at most 4096 files, 256 MiB, no links) before it installs it. Editor and OS
    leftovers are skipped, and a link is refused rather than followed out of the package.
    """
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"{rel} is a link; the plugin package holds real files only")
        if path.is_dir() or rel.name == ".DS_Store":
            continue
        files.append(rel)
    return files


def _missing_or_different(source: Path, target: Path, files: list[Path]) -> bool:
    """True when ``target`` is not a byte-identical copy of ``source``'s ``files``."""
    if not target.is_dir():
        return True
    for rel in files:
        installed = target / rel
        if not installed.is_file():
            return True
        try:
            if installed.stat().st_size != (source / rel).stat().st_size:
                return True
            if installed.read_bytes() != (source / rel).read_bytes():
                return True
        except OSError:
            return True
    # A file the package no longer ships (an old page asset) would keep being served.
    shipped = set(files)
    for path in target.rglob("*"):
        if path.is_file() and path.relative_to(target) not in shipped:
            return True
    return False


def _write_pointer(root: Path, name: str, version: str) -> None:
    path = root / name
    try:
        if path.read_text(encoding = "utf-8").strip() == version:
            return
    except OSError:
        pass
    tmp = path.with_name(f".{name}.tmp")
    tmp.write_text(version, encoding = "utf-8")
    tmp.replace(path)


def install_package(
    plugins: Optional[Path] = None, *, source: Optional[Path] = None
) -> tuple[bool, Path]:
    """Install (or refresh) the panel; ``(changed, version directory)``.

    Mirrors what the IDE's own installer writes: the package's files in
    ``<plugins>/unsloth.studio/<version>/`` and an ``active`` pointer naming that version.
    A refresh writes the files into a staging directory and swaps it in, and a
    content-identical refresh is skipped, so restarting `unsloth start openidea` neither
    churns the plugin nor reloads it under the user.
    """
    root = installed_dir(plugins)
    source = package_dir() if source is None else source
    version = str(plugin_manifest(source).get("version") or PLUGIN_VERSION)
    target = root / version
    files = _package_files(source)
    if not _missing_or_different(source, target, files):
        # A copy made by hand may lack the pointer; restore it without touching files.
        if root.is_dir():
            _write_pointer(root, POINTER_FILE, version)
        return False, target
    root.mkdir(parents = True, exist_ok = True)
    staging = Path(tempfile.mkdtemp(prefix = ".staging-", dir = root))
    try:
        for rel in files:
            to = staging / rel
            to.parent.mkdir(parents = True, exist_ok = True)
            shutil.copy2(source / rel, to)
        previous = root / ".previous"
        if target.exists():
            shutil.rmtree(previous, ignore_errors = True)
            target.rename(previous)
        staging.rename(target)
        shutil.rmtree(previous, ignore_errors = True)
    finally:
        shutil.rmtree(staging, ignore_errors = True)
    _write_pointer(root, POINTER_FILE, version)
    return True, target


def remove_package(plugins: Optional[Path] = None) -> bool:
    """Delete the installed panel; False when there was nothing to delete."""
    root = installed_dir(plugins)
    if not root.exists():
        return False
    shutil.rmtree(root, ignore_errors = True)
    return not root.exists()


# --- settings.toml -------------------------------------------------------------------
#
# OpenIDEA stores a plugin's settings under `[plugins.<id>]`, with the *JSON value* of
# each setting (`crates/ide-host/src/plugins/api.rs`, `fn setting`: the user's value is
# used as-is and `serde_json::to_string`d for the plugin; the Settings page writes
# `plugins[id][key] = value`), so a string setting is a TOML string holding a JSON string
# -- `studioUrl = "\"http://127.0.0.1:8888\""` -- and an integer is a TOML integer, which
# `host::setting_number` parses directly. The table name quotes the id because its dots
# would otherwise mean nested tables.

SETTINGS_SECTION = f'plugins."{PLUGIN_ID}"'


def settings_values(base: str, *, poll_seconds: int = DEFAULT_POLL_SECONDS) -> dict:
    """The settings `unsloth start openidea` writes, as Python values."""
    return {
        SETTING_URL: base.rstrip("/"),
        SETTING_POLL_SECONDS: int(poll_seconds),
    }


def settings_section(base: str, *, poll_seconds: int = DEFAULT_POLL_SECONDS) -> str:
    """The ``[plugins."unsloth.studio"]`` block for OpenIDEA's ``settings.toml``."""
    values = settings_values(base, poll_seconds = poll_seconds)
    lines = [f"[{SETTINGS_SECTION}]"]
    # JSON string escaping is valid TOML basic-string escaping for these values.
    lines.append(f"{SETTING_URL} = {json.dumps(values[SETTING_URL])}")
    lines.append(f"{SETTING_POLL_SECONDS} = {values[SETTING_POLL_SECONDS]}")
    return "\n".join(lines) + "\n"


def _strip_section(text: str, header: str) -> str:
    """Remove one table (header and body) from ``text``.

    A minimal TOML table walk: a table ends where the next header starts, and a
    ``[[array]]`` header ends it too. That is enough for ``settings.toml``'s shape
    (tables of scalars and arrays), and it leaves every table this command does not own
    -- the user's theme, their other plugins -- byte for byte.
    """
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            skipping = stripped == header
            if skipping:
                continue
        if skipping:
            continue
        out.append(line)
    while out and out[-1].strip() == "":
        out.pop()
    return "\n".join(out)


def merge_settings_toml(text: str, base: str, *, poll_seconds: int = DEFAULT_POLL_SECONDS) -> str:
    """``settings.toml`` with this plugin's settings block replaced.

    Only ``[plugins."unsloth.studio"]`` is touched, so a URL from a server on another
    port, or a key an older Unsloth wrote, cannot survive a re-run.
    """
    kept = _strip_section(text, f"[{SETTINGS_SECTION}]")
    block = settings_section(base, poll_seconds = poll_seconds)
    body = kept.rstrip("\n")
    return f"{body}\n\n{block}" if body else block


def read_settings_toml(path: Path) -> str:
    try:
        return path.read_text(encoding = "utf-8")
    except OSError:
        # OpenIDEA writes this file on its first start; a missing one is just empty.
        return ""


def write_settings_toml(path: Path, text: str) -> bool:
    """Write ``settings.toml`` atomically; True only when its content changed."""
    try:
        if path.read_text(encoding = "utf-8") == text:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding = "utf-8")
    tmp.replace(path)
    return True


__all__ = [
    "DEFAULT_POLL_SECONDS",
    "PLUGIN_ENGINE",
    "PLUGIN_ID",
    "PLUGIN_NAME",
    "PLUGIN_VERSION",
    "SECRET_KEY",
    "SETTINGS_SECTION",
    "SETTING_POLL_SECONDS",
    "SETTING_URL",
    "install_package",
    "installed_dir",
    "merge_settings_toml",
    "package_dir",
    "plugin_manifest",
    "plugins_dir",
    "read_settings_toml",
    "remove_package",
    "settings_schema",
    "settings_section",
    "settings_values",
    "write_settings_toml",
]
