# Unsloth panel for OpenIDEA

The Unsloth tool window: the model OpenIDEA's Unsloth agent is served by, its speed and
memory, the loaded models, and a button that opens Studio. Installed by
`unsloth start openidea`; not meant to be built by hand unless you are changing it.

## What it is

An OpenIDEA plugin (`id = "unsloth.studio"`), declared in [`plugin.toml`](plugin.toml):

| Part | File | Role |
| --- | --- | --- |
| Tool window | `[[contributes.views]] id = "panel"`, `web = "web/index.html"` | A *web view* in the right dock, titled "Unsloth", with `header = "none"` so the page draws its own bar. |
| Page | [`web/index.html`](web/index.html) | The UI. No network, no storage, no fonts: the IDE's frame is an opaque origin under a CSP that allows only the page's own files. |
| Component | [`src/lib.rs`](src/lib.rs) → `dist/plugin.wasm` | Answers the page: reads `/api/inference/status` with `host::fetch` and posts one JSON snapshot back with `host::post_view_message`. |
| Settings | [`settings.schema.json`](settings.schema.json) | `studioUrl` (written by `unsloth start openidea`) and `pollSeconds`. |
| Icon | [`icons/unsloth.svg`](icons/unsloth.svg) | The tool-window icon, `currentColor` so it follows the theme. |

### Why there is code

A web view's page cannot call the server: OpenIDEA loads it into
`<iframe sandbox="allow-scripts">` under `connect-src openidea-plugin:` (see
`src-tauri/src/plugin_web.rs` upstream), so `fetch()` to `127.0.0.1:8888` is blocked by
the browser before it leaves. The page therefore asks the component over
`openidea.postMessage` / `openidea.onMessage`, and the component -- the only part that
runs with the plugin's capabilities -- does the HTTP.

### The key never reaches the page

`apiKey` is a **secret** (`[[contributes.secrets]]`), not a setting: the IDE keeps it in
the system keychain and fills `{{secret:apiKey}}` into the `Authorization` header of a
`host::fetch` request. The component cannot read it either. That is why the CLI writes
only the URL into OpenIDEA's `settings.toml` (under `[plugins."unsloth.studio"]`), and why
the page has no field that could leak one.

## Building and testing

Needs Rust (`rustup`) and the plugin CLI:

```sh
cargo install --locked --git https://github.com/l0ng-ai/openidea ide-host --bin openidea-plugin

cargo test                  # unit tests against the SDK's mock host (no IDE needed)
openidea-plugin build       # cargo build --release --target wasm32-wasip2 → dist/plugin.wasm, then `check`
openidea-plugin check       # validate the package as the IDE installs it, and list the grants
openidea-plugin link        # load this folder in the IDE (development loop)
```

`Cargo.toml` pins `openidea-plugin` to the OpenIDEA release that defines the plugin API
the manifest declares (`tag = "v0.1.57"`, API 1.20); a rebuild after an IDE update should
bump both together.

`dist/plugin.wasm` is **not** checked in: it is a build artifact. `openidea-plugin check`
fails on a source tree without it, which is expected until `build` has run. Only a
release that ships the panel has to build it; `.github/workflows/openidea-plugin-ci.yml`
runs `cargo test` and a `wasm32-wasip2` build on every change here.

The Python side runs without any Rust: `unsloth_cli/tests/test_openidea_view.py` holds
the manifest rules and the offline page, and
`unsloth_cli/tests/openidea_plugin_shim.py` checks `src/lib.rs` against
[`sdk_surface.json`](../tests/openidea_plugin/sdk_surface.json) -- the SDK's public
surface at the pinned tag. The shim is a name check, not a type check: it passes code
that does not compile, so `cargo test` above is the gate.

## Manifest, in brief

```toml
id = "unsloth.studio"          # <publisher>.<name>
engines.openidea = "^1.3"
wasm = "dist/plugin.wasm"
activation = ["on-view:panel"] # showing the view starts the plugin

[capabilities]
required = ["net:127.0.0.1", "secrets"]   # loopback HTTP keeps `net:` (no `net.http:`)

[[contributes.views]]
id = "panel"
title = "Unsloth"
location = "right"
web = "web/index.html"
header = "none"
```

The page speaks one protocol, and both sides are tested against it:
`{"op":"state"}` → a snapshot (`url`, `pollSeconds`, and either `status` fields or
`error`), and `{"op":"open-studio"}` → open the server's UI in the browser.
