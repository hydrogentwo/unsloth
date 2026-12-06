# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for the Unsloth panel (an OpenIDEA web view) and its installation.

The package is data (a manifest, a settings schema, a page) plus a small WASM component;
these tests hold it to OpenIDEA's package contract, to the panel's no-network design, and
to the CLI's promises: install is idempotent, a rewrite drops a stale URL, and neither the
page nor the settings file ever holds the API key.

The Rust component cannot be compiled here (no toolchain, no network to fetch one), so
`test_openidea_view_shim.py` type-checks it against a stand-in for the SDK release the
package pins. The golden check is `cargo test` in `openidea_plugin/`.
"""

import json
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from unsloth_cli import openidea_view

PACKAGE = openidea_view.package_dir()
SRC = PACKAGE / "src" / "lib.rs"
PAGE = PACKAGE / "web" / "index.html"


# --- the package ---------------------------------------------------------------------


def test_the_manifest_is_a_web_view_package_with_the_contribution_it_needs():
    manifest = openidea_view.plugin_manifest()
    assert manifest["id"] == openidea_view.PLUGIN_ID == "unsloth.studio"
    assert manifest["name"] == "Unsloth"
    assert manifest["version"] == "0.1.0"
    assert manifest["engines"]["openidea"] == openidea_view.PLUGIN_ENGINE
    # A publisher-prefixed id whose segments obey the IDE's `[a-z0-9][a-z0-9_-]*` rule.
    assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*(\.[a-z0-9][a-z0-9_-]*)+", manifest["id"])
    assert len(manifest["id"]) <= 64
    assert manifest["wasm"] == "dist/plugin.wasm"
    assert manifest["activation"] == ["on-view:panel"]

    (view,) = manifest["contributes"]["views"]
    assert view["id"] == "panel"
    assert view["web"] == "web/index.html"
    assert view["location"] == "right"
    # `header = "none"` is legal only for an ungrouped tool-window web view.
    assert view["header"] == "none"
    assert "group" not in view
    assert 1 <= len(view["title"].encode()) <= 256


def test_the_manifest_asks_for_loopback_http_and_the_keychain_and_nothing_else():
    manifest = openidea_view.plugin_manifest()
    capabilities = manifest["capabilities"]
    # Plain HTTP to a non-loopback host would need `net.http:`; 127.0.0.1 keeps `net:`.
    assert capabilities["required"] == ["net:127.0.0.1", "secrets"]
    assert set(capabilities["reasons"]) == set(capabilities["required"])
    # A page in the frame can reach nothing, so the package must not ask for more.
    assert "optional" not in capabilities


def test_the_api_key_is_a_declared_secret_and_never_a_setting():
    manifest = openidea_view.plugin_manifest()
    (secret,) = manifest["contributes"]["secrets"]
    assert secret["name"] == openidea_view.SECRET_KEY
    assert secret["label"] and secret["description"]
    schema = openidea_view.settings_schema()
    assert set(schema["properties"]) == {
        openidea_view.SETTING_URL,
        openidea_view.SETTING_POLL_SECONDS,
    }
    # No setting can hold the key, so nothing the page can read ever carries it.
    assert "apikey" not in json.dumps(schema).lower()


def test_the_settings_the_plugin_reads_are_the_settings_schema_declares():
    manifest = openidea_view.plugin_manifest()
    schema = openidea_view.settings_schema()
    assert manifest["contributes"]["settings"]["schema"] == "settings.schema.json"
    # Every `setting` the code reads exists with the type the code parses.
    code = SRC.read_text(encoding = "utf-8")
    for key in re.findall(r'host::setting(?:_number|_bool|_string)?\("([^"]+)"\)', code):
        assert key in schema["properties"], key
    assert schema["properties"][openidea_view.SETTING_POLL_SECONDS]["type"] == "integer"


def test_the_page_is_offline_and_uses_only_relative_urls():
    page = PAGE.read_text(encoding = "utf-8")
    # No network API in a sandboxed frame: the IDE's CSP allows none, and needs none here.
    for forbidden in ("fetch(", "XMLHttpRequest", "WebSocket(", "navigator.sendBeacon"):
        assert forbidden not in page, forbidden
    # No absolute resources: they cannot load in the frame and fail silently.
    assert not re.search(r'(?:src|href)\s*=\s*"[^"#]*?//', page)
    assert not re.search(r'(?:src|href)\s*=\s*"/', page)
    # The bridge is the only channel, and it is used in both directions.
    assert "openidea.postMessage" in page
    assert "openidea.onMessage" in page


def test_the_page_speaks_exactly_the_protocol_the_component_implements():
    page = PAGE.read_text(encoding = "utf-8")
    code = SRC.read_text(encoding = "utf-8")
    ops = set(re.findall(r'op:\s*"([a-z-]+)"', page))
    assert ops == {"state", "open-studio"}
    for op in ops:
        assert f'Some("{op}")' in code, op
    # The schema keys the component reads are the ones the schema declares.
    for key in re.findall(r'(?:SETTING_URL|SETTING_POLL_SECONDS): &str = "([^"]+)"', code):
        assert key in openidea_view.settings_schema()["properties"]
    # The page never sees a credential: only the server does, via the IDE.
    assert "apiKey" not in page
    assert "Authorization" not in page
    assert "{{secret:apiKey}}" not in page


def test_the_view_icon_is_a_sanitised_svg_of_a_sane_size():
    icon = PACKAGE / "icons" / "unsloth.svg"
    ElementTree.parse(icon)  # well-formed XML, which the IDE's sanitiser requires
    text = icon.read_text(encoding = "utf-8")
    assert icon.stat().st_size <= 16 * 1024
    # No scripts or event handlers: those are what a sanitiser strips (and the icon is
    # decoration, not code).
    assert "<script" not in text and "onload" not in text


def test_the_component_pins_a_release_and_not_a_moving_branch():
    cargo = (PACKAGE / "Cargo.toml").read_text(encoding = "utf-8")
    dependency = re.search(r'openidea-plugin = \{ git = "([^"]+)", tag = "([^"]+)" \}', cargo)
    assert dependency, cargo
    url, tag = dependency.groups()
    assert url == "https://github.com/l0ng-ai/openidea"
    assert re.fullmatch(r"v\d+\.\d+\.\d+", tag), tag


def test_the_unit_tests_in_the_component_cover_the_panels_states():
    code = SRC.read_text(encoding = "utf-8")
    for behaviour in (
        "a_serving_server_reports_its_active_model_and_context",
        "nothing_loaded_is_idle_and_a_load_in_flight_is_loading",
        "a_quote_wrapped_setting_and_a_bare_one_reach_the_same_url",
        "a_refused_request_asks_for_the_key_and_an_outage_is_an_error",
        "the_page_asks_and_the_plugin_answers_with_a_snapshot",
    ):
        assert f"fn {behaviour}()" in code, behaviour
    # The mock grants exactly the manifest's capabilities, so a missing grant fails tests.
    assert 'const GRANTS: &[&str] = &["net:127.0.0.1", "secrets"];' in code


# --- installation --------------------------------------------------------------------


def _package_copy(tmp_path: Path) -> Path:
    """A copy of the shipped package, so installing can be observed without editing it."""
    root = tmp_path / "package"
    shutil.copytree(
        PACKAGE, root, ignore = shutil.ignore_patterns("__pycache__", "target", "dist")
    )
    return root


def test_install_copies_the_package_and_points_at_its_version(tmp_path):
    plugins = tmp_path / "plugins"
    changed, target = openidea_view.install_package(plugins, source = PACKAGE)
    assert changed
    assert target == plugins / "unsloth.studio" / "0.1.0"
    assert (target / "plugin.toml").is_file()
    assert (target / "web" / "index.html").is_file()
    assert (plugins / "unsloth.studio" / "active").read_text() == "0.1.0"
    # Every shipped file, and nothing the copy invented.
    shipped = {p.relative_to(PACKAGE) for p in PACKAGE.rglob("*") if p.is_file()}
    installed = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
    assert {p for p in shipped if p.name != ".DS_Store"} == installed


def test_install_is_idempotent_and_refreshes_a_changed_file(tmp_path):
    plugins = tmp_path / "plugins"
    source = _package_copy(tmp_path)
    assert openidea_view.install_package(plugins, source = source)[0]
    # Same bytes: nothing is rewritten, so the IDE does not reload under the user.
    assert not openidea_view.install_package(plugins, source = source)[0]
    (source / "web" / "index.html").write_text("<html>changed</html>", encoding = "utf-8")
    changed, target = openidea_view.install_package(plugins, source = source)
    assert changed
    assert (target / "web" / "index.html").read_text() == "<html>changed</html>"


def test_a_file_the_package_no_longer_ships_does_not_stay_installed(tmp_path):
    plugins = tmp_path / "plugins"
    source = _package_copy(tmp_path)
    (source / "web" / "extra.css").write_text("/* soon stale */", encoding = "utf-8")
    assert openidea_view.install_package(plugins, source = source)[0]
    _, target = openidea_view.install_package(plugins, source = source)
    assert (target / "web" / "extra.css").is_file()
    (source / "web" / "extra.css").unlink()
    changed, target = openidea_view.install_package(plugins, source = source)
    assert changed
    assert not (target / "web" / "extra.css").exists()


def test_install_refuses_a_link_in_the_package(tmp_path):
    source = _package_copy(tmp_path)
    try:
        (source / "web" / "link.css").symlink_to(source / "web" / "index.html")
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem cannot create links")
    with pytest.raises(ValueError, match = "link"):
        openidea_view.install_package(tmp_path / "plugins", source = source)


def test_removing_the_package_reports_whether_it_removed_anything(tmp_path):
    plugins = tmp_path / "plugins"
    assert not openidea_view.remove_package(plugins)
    openidea_view.install_package(plugins, source = PACKAGE)
    assert openidea_view.remove_package(plugins)
    assert not (plugins / "unsloth.studio").exists()


def test_the_plugins_directory_follows_the_platform_and_the_override(tmp_path):
    assert openidea_view.plugins_dir({"OPENIDEA_PLUGINS_DIR": str(tmp_path / "p")}) == tmp_path / "p"
    if sys.platform == "darwin":
        expected = Path.home() / "Library" / "Application Support" / "ai.l0ng.openidea" / "plugins"
    elif sys.platform.startswith("win"):
        # %APPDATA% belongs to the CI user; only the tail is the same on every machine.
        expected = openidea_view.plugins_dir({})
        assert expected.parts[-3:] == ("ai.l0ng.openidea", "plugins")
    else:
        expected = Path.home() / ".local" / "share" / "ai.l0ng.openidea" / "plugins"
    assert openidea_view.plugins_dir({}) == expected
    assert openidea_view.plugins_dir({}, data_dir = tmp_path) == tmp_path / "plugins"


# --- settings.toml -------------------------------------------------------------------


def test_the_settings_block_is_what_openideas_own_writer_produces():
    text = openidea_view.merge_settings_toml("", "http://127.0.0.1:8888/")
    parsed = tomllib.loads(text)
    # Dotted plugin ids live in the *quoted* table name, and each value is its JSON form,
    # which is what the IDE's Settings page writes (`form.setMapEntry("plugins", ...)`).
    assert parsed == {
        "plugins": {"unsloth.studio": {"studioUrl": "http://127.0.0.1:8888", "pollSeconds": 5}}
    }


def test_a_rewrite_replaces_the_block_and_keeps_every_other_table():
    original = (
        'keymap = "intellij"\n'
        "\n"
        "[appearance]\n"
        'theme = "dark"\n'
        "\n"
        '[plugins."unsloth.studio"]\n'
        'studioUrl = "http://127.0.0.1:9999"\n'
        "pollSeconds = 5\n"
        "\n"
        '[plugins."acme.other"]\n'
        'thing = "kept"\n'
    )
    merged = openidea_view.merge_settings_toml(original, "http://127.0.0.1:8888")
    parsed = tomllib.loads(merged)
    assert parsed["keymap"] == "intellij"
    assert parsed["appearance"] == {"theme": "dark"}
    assert parsed["plugins"]["unsloth.studio"]["studioUrl"] == "http://127.0.0.1:8888"
    assert parsed["plugins"]["acme.other"] == {"thing": "kept"}
    # One block for this plugin, never two.
    assert merged.count('[plugins."unsloth.studio"]') == 1


def test_a_keys_block_from_an_older_unsloth_cannot_survive_a_rewrite():
    stale = '[plugins."unsloth.studio"]\nstudioUrl = "http://127.0.0.1:8888"\napiKey = "sk-old"\n'
    merged = openidea_view.merge_settings_toml(stale, "http://127.0.0.1:8888")
    assert "sk-old" not in merged
    assert "apiKey" not in merged


def test_settings_are_only_written_when_they_change(tmp_path):
    path = tmp_path / "settings.toml"
    assert openidea_view.write_settings_toml(path, "a = 1\n")
    assert not openidea_view.write_settings_toml(path, "a = 1\n")
    assert openidea_view.read_settings_toml(path) == "a = 1\n"
    assert openidea_view.read_settings_toml(tmp_path / "missing.toml") == ""


# --- the component against the SDK it targets ----------------------------------------


def test_the_component_uses_only_the_pinned_sdk_surface():
    """`cargo test` is the golden check; this does the same static check here.

    `openidea_plugin/sdk_surface.json` is that SDK tag's public surface, transcribed from
    its source, and `tests/openidea_plugin_shim.py` holds `src/lib.rs` to it: a renamed
    `host::*`, a changed `Plugin`/`Views` method, a missing constructor or a bad argument
    count fails this test instead of failing inside the IDE.
    """
    harness = _REPO_ROOT / "unsloth_cli" / "tests" / "openidea_plugin_shim.py"
    assert harness.is_file()
    result = subprocess.run(
        [sys.executable, str(harness)], capture_output = True, text = True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_sdk_surface_is_the_one_the_pinned_tag_declares():
    surface = json.loads((_REPO_ROOT / "unsloth_cli/tests/openidea_plugin/sdk_surface.json").read_text())
    cargo = (PACKAGE / "Cargo.toml").read_text(encoding = "utf-8")
    pinned = re.search(r'tag = "([^"]+)"', cargo).group(1)
    # The transcription must be of the release the package pins, or it proves nothing.
    assert surface["tag"] == pinned
    # The traits' methods are those of the SDK's `Plugin` and `Views`, with only the
    # `Views` one whose only job is the page's messages implemented.
    assert set(surface["traits"]) == {"Plugin", "Views"}
    assert "handle" in surface["traits"]["Views"] and "render" in surface["traits"]["Views"]
    # An empty surface would pass every check vacuously.
    assert len(surface["crate_root"]) > 50
    assert len(surface["host_functions"]) > 50


def test_the_page_reads_the_snapshot_the_component_writes():
    """The two halves of the protocol must name the same fields.

    A page reading `payload.status.state` against a component posting `state` at the
    top level paints nothing and reports no error: it was a real bug, found only by
    running the page. Without a JavaScript runtime in CI, the contract is checked here
    from both sources: every field the page reads must be a key the component emits.
    """
    page = PAGE.read_text(encoding = "utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    rust = SRC.read_text(encoding = "utf-8")
    # The keys `status_state` puts on the payload, plus the two `snapshot_from` adds.
    emitted = set(re.findall(r'^\s{8}"([a-zA-Z]+)":', rust, re.M))
    emitted |= set(re.findall(r'payload\["([a-zA-Z]+)"\]', rust))
    assert len(emitted) >= 15, sorted(emitted)
    # `status` is the page's fallback for a nested payload, not a component field.
    read = set(re.findall(r'\bstatus\.([a-zA-Z]+)\b', script)) - {"status"}
    assert read <= emitted, sorted(read - emitted)
    # And the reverse: a field the component sends that the page never reads is either
    # painted elsewhere or dead weight, so the union must be nearly all read.
    assert len(read & emitted) >= 12, sorted(emitted - read)
    # Every `$("id")` the script touches must exist in the markup, or the page throws
    # while painting (a real crash, not a missing style).
    ids = set(re.findall(r'\$\("([a-z-]+)"\)', script))
    assert ids <= set(re.findall(r'id="([a-z-]+)"', page)), sorted(ids - set(re.findall(r'id="([a-z-]+)"', page)))
    # Every function the script calls is one it defines or a browser/JS builtin.
    defined = set(re.findall(r"function ([A-Za-z_][A-Za-z0-9_]*)\(", script))
    defined |= set(re.findall(r"(?:const|let|var) ([A-Za-z_][A-Za-z0-9_]*) = ", script))
    called = set(re.findall(r"(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)\(", script))
    builtins = {
        "if", "for", "while", "switch", "catch", "return", "typeof", "function", "JSON",
        "Number", "String", "Math", "Array", "Object", "Date", "parseInt", "parseFloat",
        "isNaN", "isFinite", "setTimeout", "clearTimeout", "setInterval", "clearInterval",
        "requestAnimationFrame", "encodeURIComponent", "decodeURIComponent", "RegExp",
    }
    assert called - defined - builtins == set(), sorted(called - defined - builtins)


def test_the_pages_script_holds_nothing_that_breaks_the_frames_parsers():
    page = PAGE.read_text(encoding = "utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    # Control characters (a stray one in a regex literal has broken this before) and no
    # `</script>` inside the block, which would end it early.
    controls = sorted({ord(c) for c in script if ord(c) < 32 and c not in "\n\t"})
    assert not controls, controls
    assert "</script" not in script
    # Braces and brackets balance, which a template-literal mistake would not.
    for opener, closer in (("{", "}"), ("(", ")"), ("[", "]")):
        assert script.count(opener) == script.count(closer), (opener, closer)


def _backend_status_fields():
    """Every field `GET /api/inference/status` can return, from the route's own model."""
    import ast

    source = (_REPO_ROOT / "studio/backend/models/inference.py").read_text(encoding = "utf-8")
    fields = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef) and node.name in {
            "InferenceStatusResponse",
            "_InferenceRuntimeFields",
        }:
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields.add(item.target.id)
    return fields


def _backend_monitor_fields():
    """The keys of `GET /api/inference/monitor`'s answer and of each `entries` row."""
    import ast

    routes = (_REPO_ROOT / "studio/backend/routes/inference.py").read_text(encoding = "utf-8")
    tree = ast.parse(routes)
    top = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "get_api_monitor":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Dict):
                    for key in inner.value.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            top.add(key.value)
    # Each row is one request's snapshot, built by `ApiMonitorEntry.snapshot`.
    monitor = (_REPO_ROOT / "studio/backend/core/inference/api_monitor.py").read_text(encoding = "utf-8")
    monitor_tree = ast.parse(monitor)
    rows = set()
    for node in ast.walk(monitor_tree):
        if isinstance(node, ast.ClassDef) and node.name == "ApiMonitorEntry":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "snapshot":
                    for inner in ast.walk(item):
                        if isinstance(inner, ast.Dict):
                            for key in inner.keys:
                                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                                    rows.add(key.value)
    return top, rows


def test_the_component_only_reads_fields_the_server_actually_sends():
    """The panel must not ask for a field the server never sends.

    Every field the panel shows was checked against the routes once, by hand, and two
    were wrong: the component read `tokens_per_second` and an uptime the status route
    does not have. A dash in the UI is not an error, so nothing failed -- the panel just
    quietly showed less. This test reads the server's own definitions, so a field it
    invents fails here instead.
    """
    rust = SRC.read_text(encoding = "utf-8")
    status_fields = _backend_status_fields()
    assert len(status_fields) > 40, len(status_fields)
    monitor_fields, row_fields = _backend_monitor_fields()
    assert {"status", "active_model", "context_length", "entries"} <= monitor_fields
    assert {"status", "tok_per_sec"} <= row_fields

    # `status.get("x")` / `status["x"]` are reads of `/status`; `value.get("x")` inside
    # the monitor closures reads `/monitor`. Both are checked, against their own route.
    read_status = set(re.findall(r'status\s*(?:\.get\(|\[)"([a-z_]+)"', rust))
    read_monitor = set(re.findall(r'monitor\s*(?:\.get\(|\[)"([a-z_]+)"', rust))
    assert read_status - status_fields == set(), sorted(read_status - status_fields)
    assert read_monitor - monitor_fields == set(), sorted(read_monitor - monitor_fields)
    # The row reader is the only place a per-request key may appear.
    read_rows = set(re.findall(r'row\s*\.get\("([a-z_]+)"\)', rust))
    assert read_rows <= row_fields, sorted(read_rows - row_fields)
    assert "tok_per_sec" in read_rows
