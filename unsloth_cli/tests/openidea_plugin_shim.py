# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Check the panel's Rust and page against the OpenIDEA plugin SDK they target.

This is the fast, offline half of a compile: it reads
`openidea_plugin/sdk_surface.json` -- the SDK's public surface transcribed from the exact
tag `Cargo.toml` pins (v0.1.57, plugin API 1.20) -- and fails when `src/lib.rs` names
anything that release does not have: a renamed `host::*` function, a `Plugin` method that
changed, a `View` constructor that moved. It also holds the manifest and the page to what
the component implements.

**It is not a type check, and its passing must not be read as one.** It caught a renamed
`host::refresh_view`; it did not catch a `Vec<String>` passed where `serde_json` wanted
`Vec<Value>`, nor `contains(&seconds)` on a `&u32`, both of which broke the build. Only a
compiler finds those, so `.github/workflows/openidea-plugin-ci.yml` runs `cargo test`
against the same tag on every change to the package and is the check that gates a merge.
This stays because it also covers the manifest and the page, needs no toolchain, and runs
in the `pytest` suites a contributor already has open.

Usage: `python unsloth_cli/tests/openidea_plugin_shim.py [--verbose]`
Exit 0 when everything agrees, 1 with a report when it does not.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "openidea_plugin"
LIB = PACKAGE / "src" / "lib.rs"
PAGE = PACKAGE / "web" / "index.html"
SURFACE = HERE / "openidea_plugin" / "sdk_surface.json"


def blank(source: str) -> str:
    """Blank comments and string/char literals, keeping offsets and newlines.

    Rust-shaped lexical scoping: enough for these files (no raw strings, no lifetimes).
    """
    out = list(source)
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 0
            while i < n:
                if source.startswith("/*", i):
                    depth += 1
                    out[i] = out[i + 1] = " "
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    out[i] = out[i + 1] = " "
                    i += 2
                    if depth == 0:
                        break
                else:
                    if source[i] != "\n":
                        out[i] = " "
                    i += 1
        elif ch == '"':
            i += 1
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    if source[i] != "\n":
                        out[i] = " "
                    i += 1
                if source[i] != "\n":
                    out[i] = " "
                i += 1
            i += 1
        elif ch == "'" and i + 2 < n and source[i + 2] == "'" and source[i + 1] != "\\":
            out[i] = out[i + 1] = out[i + 2] = " "
            i += 3
        else:
            i += 1
    return "".join(out)


def lib_source() -> str:
    return blank(LIB.read_text(encoding = "utf-8"))


def _split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside `{...}`."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def imported_names(source: str) -> set[str]:
    """Names `source` imports from openidea_plugin, module-qualified where it says so."""
    names: set[str] = set()
    for line in re.findall(r"^\s*use\s+openidea_plugin::([^;]+);", source, re.M):
        line = line.strip()
        # `{a, b}` at the top level (its members may be plain names or `mod::{…}`).
        whole = re.fullmatch(r"\{(.+)\}", line)
        entries = _split_top_level(whole.group(1) if whole else line)
        for entry in entries:
            group = re.fullmatch(r"([a-z_]+)::\{(.+)\}", entry)
            if group:
                for name in group.group(2).split(","):
                    if name.strip():
                        names.add(f"{group.group(1)}::{name.strip()}")
            else:
                names.add(entry)
    return names


def qualified_references(source: str) -> set[tuple[str, str]]:
    """`(module, name)` for every `module::name` the source names, call or not.

    A function passed as a value (`snapshot_from(&base, 5, fetch_status)`) is a reference
    with no parenthesis, and a renamed host function would slip past a call-only scan.
    """
    return set(re.findall(r"\b(host|mock|views|openidea_plugin)::([A-Za-z_]\w*)", source))


def method_calls(source: str, type_name: str) -> set[str]:
    """Methods called on a value of `type_name` (its variable's name is the snake case)."""
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", type_name).lower()
    return set(re.findall(rf"\b{snake}\.(\w+)\s*\(", source))


def check(verbose: bool) -> list[str]:
    problems: list[str] = []
    if not SURFACE.is_file():
        return [f"{SURFACE} is missing: the transcribed SDK surface"]
    surface = json.loads(SURFACE.read_text(encoding = "utf-8"))
    lib = lib_source()
    raw_lib = LIB.read_text(encoding = "utf-8")

    crate_root = set(surface["crate_root"])
    host = set(surface["host_functions"])
    constructors = set(surface["view_constructors"])
    view_types = set(surface["view_types"])
    mock = set(surface["mock_methods"])
    traits = surface["traits"]

    # 1. Imports name real items of that SDK release.
    for imported in sorted(imported_names(lib)):
        if imported.startswith(("views::", "host::", "mock::")):
            continue  # modules, checked below through their members
        if imported in {"host", "views", "mock"}:
            continue  # a module, whose members are checked below
        if imported not in crate_root:
            problems.append(f"imports `{imported}`, which openidea_plugin {surface['tag']} does not export")

    # 2. Every qualified *reference* (a call, or a function passed by name) is real.
    for module, function in sorted(qualified_references(lib)):
        if module == "host":
            if function not in host:
                problems.append(f"calls host::{function}, which openidea-plugin {surface['tag']} lacks")
        elif module == "views":
            if function not in constructors and function not in view_types:
                problems.append(f"uses views::{function}, which the SDK lacks")
        elif module == "mock":
            if function not in mock:
                problems.append(f"calls mock::{function}, which the SDK lacks")
        elif module == "openidea_plugin":
            if function in {"host", "views", "mock"}:
                continue  # `openidea_plugin::views::{…}` is a module path
            if function not in crate_root | {"register_plugin"}:
                problems.append(f"uses openidea_plugin::{function}, which the SDK lacks")

    # 3. Builders used in the code exist, with the argument count the SDK documents.
    for call, arity in (
        ("HttpRequest::get", 1),
        ("HttpRequest::header", 2),
        ("View::message", 1),
        ("View::new", 1),
    ):
        if call.split("::")[0] not in crate_root and call.split("::")[0] not in view_types:
            problems.append(f"`{call}` names a type the SDK lacks")
        for args in _call_arguments(lib, call):
            if len(args) != arity:
                problems.append(f"`{call}` takes {arity} arguments in the SDK; the code passes {len(args)}")

    # 4. The traits are implemented with exactly their required methods.
    for trait, surface_methods in traits.items():
        # A trait method with a default body need not be implemented; one without does.
        required = sorted(surface.get("traits_required", {}).get(trait, surface_methods))
        implemented = _impl_block(lib, trait, "UnslothPanel")
        if implemented is None:
            problems.append(f"UnslothPanel does not implement `{trait}`")
            continue
        for method in required:
            if not re.search(rf"\bfn\s+{method}\s*\(", implemented):
                problems.append(f"`impl {trait}` does not define `{method}`, which the trait requires")
        # No method the trait does not have (a typo'd `fn handle_event` would silently
        # never run).
        for method in re.findall(r"\bfn\s+(\w+)\s*\(", implemented):
            if method not in surface_methods:
                problems.append(f"`impl {trait}` defines `{method}`, which the trait does not have")

    # 5. The component is registered, with the views export the page needs.
    if "register_plugin!(UnslothPanel, views)" not in lib:
        problems.append("the component is not registered as `register_plugin!(UnslothPanel, views)`")

    # 6. The manifest, the code and the page agree on ids and paths.
    manifest = tomllib.loads((PACKAGE / "plugin.toml").read_text(encoding = "utf-8"))
    view = manifest["contributes"]["views"][0]
    if f'const VIEW: &str = "{view["id"]}"' not in raw_lib:
        problems.append(f"the code's VIEW is not the manifest's view id {view['id']!r}")
    if not (PACKAGE / view["web"]).is_file():
        problems.append("the manifest's page does not exist")
    if manifest["wasm"] != "dist/plugin.wasm":
        problems.append("the manifest's wasm path is not where `openidea-plugin build` writes it")
    for entry in manifest["contributes"].get("secrets", []):
        if f'host::secret_is_set("{entry["name"]}")' not in raw_lib:
            problems.append(f"the plugin never asks whether secret {entry['name']!r} is set")
        if f"{{{{secret:{entry['name']}}}}}" not in raw_lib:
            problems.append(f"the plugin never sends secret {entry['name']!r} by placeholder")

    # 7. The page: no control characters (Chromium's regex parser trips on one), only the
    #    protocol the code implements, and no way to see a credential.
    page = PAGE.read_text(encoding = "utf-8")
    bad = [f"U+{ord(c):04X}" for c in page if ord(c) < 32 and c not in "\n\t"]
    if bad:
        problems.append(f"the page holds control characters: {sorted(set(bad))}")
    ops = set(re.findall(r'op:\s*"([a-z-]+)"', page))
    for op in sorted(ops):
        if f'Some("{op}")' not in raw_lib:
            problems.append(f"the page asks for op {op!r}, which the component does not handle")
    for forbidden in ("apiKey", "Authorization", "{{secret:"):
        if forbidden in page:
            problems.append(f"the page mentions {forbidden!r}: it must never see a credential")
    for forbidden in ("fetch(", "XMLHttpRequest", "WebSocket(", "sendBeacon"):
        if forbidden in page:
            problems.append(f"the page calls {forbidden!r}, which the frame cannot reach")

    # 8. Delimiters balance, and no placeholder was left in.
    for path in (LIB, PAGE):
        text = blank(path.read_text(encoding = "utf-8")) if path.suffix == ".rs" else path.read_text(encoding = "utf-8")
        for opener, closer in (("{", "}"), ("(", ")"), ("[", "]")):
            if text.count(opener) != text.count(closer):
                problems.append(f"{path.name}: unbalanced {opener}{closer}")
    if re.search(r"\bTODO\b|\bFIXME\b|REPLACE_WITH", raw_lib):
        problems.append("src/lib.rs holds a TODO/FIXME/placeholder")

    if verbose and not problems:
        print(
            f"ok: {len(crate_root)} crate items, {len(host)} host functions, "
            f"{len(constructors)} constructors, traits and the page agree"
        )
    return problems


def _call_arguments(source: str, call: str) -> list[list[str]]:
    """The argument lists of every `call(...)` in `source`."""
    found = []
    for match in re.finditer(re.escape(call) + r"\s*\(", source):
        args = _arguments(source, match.end() - 1)
        if args is not None:
            found.append(args)
    return found


def _arguments(source: str, open_paren: int) -> list[str] | None:
    depth = 0
    args: list[str] = []
    current: list[str] = []
    for i in range(open_paren, len(source)):
        ch = source[i]
        if ch in "([{":
            depth += 1
            if depth > 1:
                current.append(ch)
            continue
        if ch in ")]}":
            depth -= 1
            if depth == 0:
                if "".join(current).strip():
                    args.append("".join(current))
                return args
            current.append(ch)
            continue
        if ch == "," and depth == 1:
            if "".join(current).strip():
                args.append("".join(current))
            current = []
            continue
        if depth >= 1:
            current.append(ch)
    return None


def _trait_body(surface: dict, trait: str) -> list[str]:
    return sorted(set(surface["traits"].get(trait, [])))


def _impl_block(source: str, trait: str, type_name: str) -> str | None:
    match = re.search(rf"impl(?:<[^>]*>)?\s+{trait}\s+for\s+{type_name}\b[^\n{{]*\{{", source)
    if not match:
        return None
    start = match.end() - 1
    depth = 0
    for i in range(start, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
    return None


def main(argv: list[str]) -> int:
    problems = check(verbose = "--verbose" in argv or "-v" in argv)
    if problems:
        print("the OpenIDEA panel disagrees with the SDK it targets:", file = sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file = sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
