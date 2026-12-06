# OpenIDEA plugin test fixtures

Supporting data for `unsloth_cli/tests/test_openidea_view.py`.

| File | What it is |
| --- | --- |
| `sdk_surface.json` | The public surface of the plugin SDK at the tag `openidea_plugin/Cargo.toml` pins (`v0.1.57`): crate items, `host::*` functions, `views::*` constructors, `mock::*` methods, and the required `Plugin`/`Views` methods. Transcribed from that release's `src`, so `openidea_plugin_shim.py` can hold `src/lib.rs` to it without a Rust toolchain. |
| `page_smoke.mjs` | Runs `web/index.html`'s own script in jsdom and drives it with the payloads the component posts. Needs Node and `npm install jsdom`; not part of `pytest`. |

`unsloth_cli/tests/openidea_plugin_shim.py` is the checker. It prints nothing and exits 0
when the package agrees with the SDK, and lists the disagreements and exits 1 otherwise:

```sh
python unsloth_cli/tests/openidea_plugin_shim.py --verbose
```

Run the page in a browser-less DOM after changing `web/index.html`:

```sh
cd unsloth_cli/tests/openidea_plugin && npm install jsdom && node page_smoke.mjs
```
