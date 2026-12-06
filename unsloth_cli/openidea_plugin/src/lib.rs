// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! The Unsloth panel for OpenIDEA: what the server serves, how fast, and how much memory
//! it holds, in a tool window beside the editor.
//!
//! A web view's page has no network (an opaque origin under the IDE's CSP), so the page
//! cannot call the Unsloth server. It sends `{"op":"state"}` with `openidea.postMessage`
//! instead and this component answers: `host::fetch` reads the server's own routes --
//! with the API key from the keychain, which the IDE fills into the `Authorization`
//! header from `{{secret:apiKey}}` -- and `host::post_view_message` hands the page one
//! JSON snapshot. `{"op":"open-studio"}` opens the Studio UI in the browser.
//!
//! Two routes, both mounted under `/api/inference` (`studio/backend/main.py`):
//!
//! * `/status` -- which model is resident, the engine, the memory it holds.
//! * `/monitor` -- the server's own activity summary: `"generating" | "ready" | "idle"`,
//!   and each recent request's `tok_per_sec`, which is the speed the Studio UI shows.
//!
//! The monitor route is the one that knows speed: `/status` deliberately carries no
//! rate (the backend only measures it per request). Neither route needs more than the
//! grants this manifest declares, and every field is optional so a newer or older server
//! only costs the panel a dash, never the request.

use openidea_plugin::views::{View, ViewEvent, Viewport, Views};
use openidea_plugin::{host, register_plugin, Error, HttpRequest, HttpResponse, Invocation, Plugin};

/// The view id from `plugin.toml` (`[[contributes.views]] id = "panel"`).
const VIEW: &str = "panel";
/// The setting `unsloth start openidea` writes into OpenIDEA's `settings.toml`.
const SETTING_URL: &str = "studioUrl";
const SETTING_POLL_SECONDS: &str = "pollSeconds";
/// The declared secret (`[[contributes.secrets]] name = "apiKey"`). Never read here: it
/// is only *named* in a header, and the IDE fills in the value on the way out.
const SECRET_PLACEHOLDER: &str = "{{secret:apiKey}}";
/// The page's cue to ask for the key, rather than report an outage.
const NO_KEY: &str = "no-key";
const FALLBACK_URL: &str = "http://127.0.0.1:8888";
/// The resident model and what it holds (`InferenceStatusResponse`).
const STATUS_PATH: &str = "/api/inference/status";
/// The server's activity summary and its request rows, which carry the token rate.
const MONITOR_PATH: &str = "/api/inference/monitor";
/// A status request is cheap, but a server under load must still answer the panel.
const TIMEOUT_MS: u32 = 8000;
/// Mirrors `settings.schema.json` (`pollSeconds` default); the IDE answers with the
/// schema's default when the user has not overridden it, so this is only a fallback.
const DEFAULT_POLL_SECONDS: u32 = 5;

#[derive(Default)]
pub struct UnslothPanel;

impl UnslothPanel {
    /// The server's base URL: the setting, trimmed, without a trailing slash.
    fn base_url(&self) -> String {
        let fallback = serde_json::Value::String(FALLBACK_URL.into()).to_string();
        let configured = host::setting(SETTING_URL)
            .filter(|value| !value.trim_matches('"').trim().is_empty())
            .unwrap_or(fallback);
        normalise_base(&configured)
    }

    fn poll_seconds(&self) -> u32 {
        host::setting_number(SETTING_POLL_SECONDS)
            .map(|seconds| seconds.round() as u32)
            .filter(|seconds| (2..=120).contains(seconds))
            .unwrap_or(DEFAULT_POLL_SECONDS)
    }

    /// One JSON snapshot for the page.
    fn snapshot(&self) -> String {
        snapshot_from(&self.base_url(), self.poll_seconds(), |base| {
            Ok((fetch_json(base, STATUS_PATH)?, fetch_json(base, MONITOR_PATH).ok()))
        })
    }

    fn open_studio(&self) -> Result<(), Error> {
        host::open_url(&self.base_url())
    }
}

impl Plugin for UnslothPanel {
    fn run_command(
        &mut self,
        id: &str,
        _ctx: &Invocation,
        _arg: Option<&str>,
    ) -> Result<Option<String>, Error> {
        match id {
            "refresh" => {
                host::refresh_view(VIEW);
                Ok(None)
            }
            "open-studio" => self.open_studio().map(|_| None),
            other => Err(Error::NotFound(other.into())),
        }
    }
}

impl Views for UnslothPanel {
    /// The page draws the panel. This rendered body is only what a host that ignores
    /// `web` (or shows the view before the page loads) would display.
    fn render(
        &mut self,
        _view: &str,
        _viewport: Option<Viewport>,
        _ctx: &Invocation,
    ) -> Result<View, Error> {
        Ok(View::message(
            "The Unsloth panel is a page of this package (web/index.html).",
        ))
    }

    fn handle(&mut self, view: &str, event: ViewEvent, _ctx: &Invocation) -> Result<(), Error> {
        if view != VIEW {
            return Ok(());
        }
        let text = match event {
            ViewEvent::Message(text) => text,
            _ => return Ok(()),
        };
        let Ok(request) = serde_json::from_str::<serde_json::Value>(&text) else {
            // A page of this package only ever sends JSON; anything else is not worth an
            // error the IDE would show to the user.
            return Ok(());
        };
        match request.get("op").and_then(|value| value.as_str()) {
            Some("state") => host::post_view_message(VIEW, &self.snapshot())?,
            Some("open-studio") => self.open_studio()?,
            _ => {}
        }
        Ok(())
    }
}

register_plugin!(UnslothPanel, views);

/// The setting holds a JSON string (`[plugins."unsloth.studio"] studioUrl = "\"http://…\""`),
/// so it arrives quoted; a hand-edited plain URL arrives bare. Both end up bare here.
///
/// Only the origin is kept. The routes are absolute (`/api/inference/…`), so a setting
/// carrying a path or a query -- `http://127.0.0.1:8888/studio?tab=chat`, a URL copied
/// from the browser -- would otherwise make `{base}{path}` address something that does
/// not exist, and the panel would report the server as broken while it is fine.
fn normalise_base(configured: &str) -> String {
    let trimmed = configured.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .or_else(|| trimmed.strip_prefix('\'').and_then(|rest| rest.strip_suffix('\'')))
        .unwrap_or(trimmed)
        .trim();
    let after_scheme = match unquoted.split_once("://") {
        Some((scheme, rest)) if !scheme.is_empty() => rest,
        _ => return unquoted.trim_end_matches('/').to_string(),
    };
    // Everything up to the first `/`, `?` or `#` is the authority.
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    if authority.is_empty() {
        return unquoted.trim_end_matches('/').to_string();
    }
    let scheme = &unquoted[..unquoted.len() - after_scheme.len() - 3];
    format!("{scheme}://{authority}")
}

/// A refused request is the "enter the key" state, not an outage: the panel can read the
/// server, the server just will not answer this caller. Both end at the same fix.
fn read_json(response: HttpResponse) -> Result<serde_json::Value, String> {
    if response.status == 401 || response.status == 403 {
        return Err(NO_KEY.into());
    }
    if !(200..300).contains(&response.status) {
        return Err(format!("The Unsloth server answered HTTP {}", response.status));
    }
    serde_json::from_slice::<serde_json::Value>(&response.body)
        .map_err(|_| "The Unsloth server sent an answer the panel cannot read.".to_string())
}

/// GETs one JSON route, with the key when the user has entered one.
fn fetch_json(base: &str, path: &str) -> Result<serde_json::Value, String> {
    let mut request = HttpRequest::get(&format!("{base}{path}")).header("Accept", "application/json");
    if host::secret_is_set("apiKey") {
        request = request.header("Authorization", &format!("Bearer {SECRET_PLACEHOLDER}"));
    }
    request.timeout_ms = Some(TIMEOUT_MS);
    read_json(host::fetch(&request).map_err(|err| err.to_string())?)
}

/// The payload the page receives, from the URL, the interval and the two routes.
///
/// `/status` failing is the panel failing (no server, no key); `/monitor` failing only
/// costs the speed and the activity line, which is why it is optional.
fn snapshot_from(
    base: &str,
    poll_seconds: u32,
    read: impl FnOnce(&str) -> Result<(serde_json::Value, Option<serde_json::Value>), String>,
) -> String {
    let url = serde_json::Value::String(base.to_string());
    match read(base) {
        Ok((status, monitor)) => {
            let mut payload = status_state(&status, monitor.as_ref());
            payload["url"] = url;
            payload["pollSeconds"] = serde_json::json!(poll_seconds);
            payload.to_string()
        }
        Err(message) => serde_json::json!({
            "url": url,
            "pollSeconds": poll_seconds,
            "error": message,
        })
        .to_string(),
    }
}

/// The newest request row that reports a rate, from `/monitor`'s `entries`.
///
/// The server measures speed per request (there is no live counter), so the panel shows
/// the last measured one, exactly as the Studio UI does. A row that is still `running`
/// has a rate too, growing as it decodes -- the frontend reads it the same way -- so only
/// a row with no rate at all is skipped. Rows come newest-first in no guaranteed order,
/// so the highest `updated_at` wins rather than the array's last element.
fn last_token_rate(entries: &serde_json::Value) -> Option<f64> {
    entries
        .as_array()?
        .iter()
        .filter_map(|row| {
            let rate = row.get("tok_per_sec").and_then(|value| value.as_f64())?;
            if rate <= 0.0 {
                return None;
            }
            let at = row.get("updated_at").and_then(|value| value.as_f64()).unwrap_or(0.0);
            Some((at, rate))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, rate)| rate)
}

/// Requests running right now, so the page can say so (`/monitor`'s row status is
/// `running`; `completed`, `error` and `cancelled` are done).
fn running_requests(entries: &serde_json::Value) -> u64 {
    entries
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter(|row| row.get("status").and_then(|status| status.as_str()) == Some("running"))
                .count() as u64
        })
        .unwrap_or(0)
}

/// The fields the panel shows, from `/status` and `/monitor`.
///
/// Every field is optional: an older server lacks a newer key, a caller without a loaded
/// model has no `active_model`, and the page shows a dash rather than the panel failing.
fn status_state(
    status: &serde_json::Value,
    monitor: Option<&serde_json::Value>,
) -> serde_json::Value {
    let string_list = |value: &serde_json::Value, key: &str| -> Vec<String> {
        value
            .get(key)
            .and_then(|item| item.as_array())
            .map(|items| items.iter().filter_map(|i| i.as_str()).map(str::to_owned).collect())
            .unwrap_or_default()
    };
    // `loaded` lists every model held in memory; `serving` the ones answering requests
    // (the active one and any kept alongside). The panel lists what a user can talk to,
    // so it shows `serving`, the same list the Studio chat reads. `loading` is separate:
    // a load can be queued while nothing is resident at all.
    let loaded = string_list(status, "loaded");
    let serving_list = string_list(status, "serving");
    let loading = string_list(status, "loading");
    let in_flight = status
        .get("load_in_flight")
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
        || !loading.is_empty();
    // `/monitor` answers with the *effective* resident model (and hides it from an
    // account that may not see it); `/status` names the account's own view of it.
    let active = monitor
        .and_then(|value| value.get("active_model"))
        .and_then(|value| value.as_str())
        .map(str::to_owned)
        .or_else(|| {
            status
                .get("active_model")
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        })
        .or_else(|| serving_list.first().cloned())
        .or_else(|| loaded.first().cloned());
    let monitor_status = monitor
        .and_then(|value| value.get("status"))
        .and_then(|value| value.as_str());
    let entries = monitor
        .and_then(|value| value.get("entries"))
        .cloned()
        .unwrap_or_else(|| serde_json::json!([]));
    let running = running_requests(&entries);
    // The monitor's own verdict is authoritative; without it, anything resident serves.
    let serving =
        monitor_status == Some("generating") || monitor_status == Some("ready") || !serving_list.is_empty() || !loaded.is_empty();
    let state = if monitor_status == Some("generating") {
        "generating"
    } else if serving {
        "serving"
    } else if in_flight || monitor_status == Some("loading") {
        "loading"
    } else {
        "idle"
    };
    let context_length = status
        .get("context_length")
        .or_else(|| status.get("max_context_length"))
        .or_else(|| monitor.and_then(|value| value.get("context_length")))
        .and_then(|value| value.as_u64());
    serde_json::json!({
        "state": state,
        "loaded": serving,
        "model": active,
        // Everything answering requests, or -- on a server too old for `serving` -- what
        // it says is resident, so the list never goes empty while a model is loaded.
        "models": serde_json::Value::Array(
            if serving_list.is_empty() { loaded } else { serving_list }
                .into_iter()
                .map(serde_json::Value::String)
                .collect(),
        ),
        "loadInFlight": in_flight,
        "engine": status.get("engine").and_then(|value| value.as_str()),
        "contextLength": context_length,
        "tokensPerSecond": last_token_rate(&entries),
        "runningRequests": running,
        "residentMib": status.get("resident_mib").and_then(|value| value.as_f64()),
        "residentOnGpu": status.get("resident_on_gpu"),
        "lora": status.get("gguf_lora").and_then(|value| value.as_str()),
        "vision": status.get("is_vision").and_then(|value| value.as_bool()).unwrap_or(false),
        "diffusion": status.get("is_diffusion").and_then(|value| value.as_bool()).unwrap_or(false),
        "audio": status.get("is_audio").and_then(|value| value.as_bool()).unwrap_or(false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use openidea_plugin::mock::MockHost;

    /// The capabilities `plugin.toml` asks for; the mock starts with none.
    const GRANTS: &[&str] = &["net:127.0.0.1", "secrets"];

    fn mock() -> MockHost {
        MockHost::install().with_capabilities(GRANTS)
    }

    /// The keys of `InferenceStatusResponse` (`studio/backend/models/inference.py`) the
    /// panel reads, with the shapes that class declares: `loaded` and `serving` are
    /// lists of ids, `loading` is too, `resident_on_gpu` is nullable.
    fn status_body() -> serde_json::Value {
        serde_json::json!({
            "active_model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
            "model_identifier": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
            "loaded": ["unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL", "unsloth/Mistral-Small-GGUF"],
            "serving": ["unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"],
            "loading": [],
            "engine": "llama.cpp",
            "context_length": 32768,
            "max_context_length": 131072,
            "load_in_flight": false,
            "resident_mib": 18432,
            "resident_on_gpu": true,
            "gguf_lora": null,
            "is_vision": false,
            "is_diffusion": false,
            "is_audio": false,
        })
    }

    fn monitor_body(status: &str, rows: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "status": status,
            "active_model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
            "context_length": 32768,
            "entries": rows,
        })
    }

    /// The same route while nothing is resident: `_monitor_active_model` answers null.
    fn idle_monitor_body(rows: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "status": "idle",
            "active_model": null,
            "context_length": null,
            "entries": rows,
        })
    }

    /// One `/monitor` entry. The rate is a `Value` so a test can pass `null` for a
    /// request that has not reported one yet, as the server does.
    fn row(state: &str, rate: serde_json::Value, updated_at: f64) -> serde_json::Value {
        serde_json::json!({ "status": state, "tok_per_sec": rate, "updated_at": updated_at })
    }

    fn answer(status: u16, body: serde_json::Value) -> HttpResponse {
        HttpResponse { status, headers: Vec::new(), body: serde_json::to_vec(&body).unwrap() }
    }

    #[test]
    fn a_serving_server_reports_its_active_model_and_context() {
        let state = status_state(&status_body(), Some(&monitor_body("ready", serde_json::json!([]))));
        assert_eq!(state["state"], "serving");
        assert_eq!(state["model"], "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL");
        assert_eq!(state["contextLength"], 32768);
        assert_eq!(state["engine"], "llama.cpp");
        assert_eq!(state["residentMib"], 18432.0);
        assert_eq!(state["residentOnGpu"], true);
        // What answers requests, not everything merely resident (Mistral is behind it).
        assert_eq!(state["models"], serde_json::json!(["unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"]));
        assert!(state["tokensPerSecond"].is_null());
    }

    #[test]
    fn a_request_generating_right_now_is_the_generating_state() {
        let rows = serde_json::json!([row("running", serde_json::json!(null), 5.0)]);
        let state = status_state(&status_body(), Some(&monitor_body("generating", rows)));
        assert_eq!(state["state"], "generating");
        assert_eq!(state["runningRequests"], 1);
    }

    #[test]
    fn the_speed_is_the_most_recently_updated_requests_rate() {
        // The server measures per request. Rows are not promised in any order, so the
        // newest `updated_at` wins -- here the third row, not the array's last no-rate row.
        let rows = serde_json::json!([
            row("completed", serde_json::json!(41.5), 100.0),
            row("completed", serde_json::json!(52.25), 300.0),
            row("completed", serde_json::json!(30.0), 200.0),
            row("running", serde_json::json!(null), 400.0),
        ]);
        let state = status_state(&status_body(), Some(&monitor_body("generating", rows)));
        assert_eq!(state["tokensPerSecond"], 52.25);
    }

    #[test]
    fn a_request_in_flight_reports_the_rate_it_has_so_far() {
        // The Studio frontend reads a running row's `tok_per_sec` the same way: it grows
        // while decoding, and showing nothing until the request ends would be a dead row.
        let rows = serde_json::json!([
            row("completed", serde_json::json!(20.0), 100.0),
            row("running", serde_json::json!(34.75), 200.0),
        ]);
        let state = status_state(&status_body(), Some(&monitor_body("generating", rows)));
        assert_eq!(state["tokensPerSecond"], 34.75);
        assert_eq!(state["runningRequests"], 1);
    }

    #[test]
    fn nothing_loaded_is_idle_and_a_load_in_flight_is_loading() {
        let empty = serde_json::json!({ "loaded": [] });
        assert_eq!(status_state(&empty, None)["state"], "idle");
        let loading = status_state(
            &serde_json::json!({ "loaded": [], "serving": [], "loading": ["unsloth/Qwen3.8-27B-GGUF"] }),
            Some(&idle_monitor_body(serde_json::json!([]))),
        );
        assert_eq!(loading["state"], "loading");
        // Nothing is resident yet, so the panel shows its loading text rather than
        // naming a model that is only being loaded.
        assert!(loading["model"].is_null());
    }

    #[test]
    fn a_missing_monitor_route_only_costs_the_speed() {
        // An older server, or a refused monitor read: the model still shows.
        let state = status_state(&status_body(), None);
        assert_eq!(state["state"], "serving");
        assert!(state["tokensPerSecond"].is_null());
        assert_eq!(state["runningRequests"], 0);
    }

    #[test]
    fn a_quote_wrapped_setting_and_a_bare_one_reach_the_same_url() {
        assert_eq!(normalise_base("\"http://127.0.0.1:8888\""), "http://127.0.0.1:8888");
        assert_eq!(normalise_base(" http://127.0.0.1:8888// "), "http://127.0.0.1:8888");
        assert_eq!(normalise_base("\"http://host:9000/\""), "http://host:9000");
        // A URL copied from the Studio UI carries a path; the routes are absolute.
        assert_eq!(
            normalise_base("http://127.0.0.1:8888/studio?tab=chat"),
            "http://127.0.0.1:8888"
        );
        assert_eq!(normalise_base("https://box.lan:9443/a/b"), "https://box.lan:9443");
        // Not a URL at all: left as written, so the server's own error explains it.
        assert_eq!(normalise_base("127.0.0.1:8888"), "127.0.0.1:8888");
    }

    #[test]
    fn a_refused_request_asks_for_the_key_and_an_outage_is_an_error() {
        assert_eq!(read_json(answer(401, serde_json::json!({}))), Err(NO_KEY.into()));
        assert_eq!(read_json(answer(403, serde_json::json!({}))), Err(NO_KEY.into()));
        assert!(read_json(answer(503, serde_json::json!({}))).unwrap_err().contains("503"));
        let garbled = read_json(HttpResponse {
            status: 200,
            headers: Vec::new(),
            body: b"<html>not json</html>".to_vec(),
        });
        assert!(garbled.is_err());
    }

    #[test]
    fn the_snapshot_carries_the_url_the_interval_and_the_state() {
        let payload: serde_json::Value = serde_json::from_str(&snapshot_from(
            "http://127.0.0.1:8888",
            5,
            |_| Ok((status_body(), Some(monitor_body("ready", serde_json::json!([]))))),
        ))
        .unwrap();
        assert_eq!(payload["url"], "http://127.0.0.1:8888");
        assert_eq!(payload["pollSeconds"], 5);
        assert_eq!(payload["state"], "serving");
        let failed: serde_json::Value = serde_json::from_str(&snapshot_from(
            "http://127.0.0.1:8888",
            5,
            |_| Err("connection refused".into()),
        ))
        .unwrap();
        assert_eq!(failed["error"], "connection refused");
    }

    #[test]
    fn the_page_asks_and_the_plugin_answers_with_a_snapshot() {
        let mock = mock();
        mock.on_fetch(|request| {
            assert_eq!(request.method, "GET");
            if request.url.ends_with("/api/inference/status") {
                return Ok(answer(200, status_body()));
            }
            assert_eq!(request.url, "http://127.0.0.1:8888/api/inference/monitor");
            Ok(answer(200, monitor_body("ready", serde_json::json!([row("completed", serde_json::json!(41.5), 1.0)]))))
        });
        UnslothPanel
            .handle(VIEW, ViewEvent::Message("{\"op\":\"state\"}".into()), &mock.invocation())
            .unwrap();
        let posted = mock.view_messages();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0].0, VIEW);
        let payload: serde_json::Value = serde_json::from_str(&posted[0].1).unwrap();
        assert_eq!(payload["state"], "serving");
        assert_eq!(payload["url"], "http://127.0.0.1:8888");
        assert_eq!(payload["tokensPerSecond"], 41.5);
        // Two reads per refresh, and no credential in either URL.
        assert_eq!(mock.requests().len(), 2);
        assert!(mock.requests().iter().all(|r| !r.url.contains("apiKey") && !r.url.contains("sk-")));
    }

    #[test]
    fn events_of_other_views_and_other_events_are_left_alone() {
        let mock = mock();
        mock.on_fetch(|_| panic!("no request for an event that is not the panel's"));
        UnslothPanel
            .handle("other", ViewEvent::Message("{\"op\":\"state\"}".into()), &mock.invocation())
            .unwrap();
        UnslothPanel
            .handle(VIEW, ViewEvent::Activate("x".into()), &mock.invocation())
            .unwrap();
        // A page cannot be trusted to send only JSON; a stray line is ignored, not an error.
        UnslothPanel.handle(VIEW, ViewEvent::Message("not json".into()), &mock.invocation()).unwrap();
        assert!(mock.view_messages().is_empty());
    }

    #[test]
    fn the_code_speaks_without_a_network_answer_too() {
        let mock = mock();
        mock.on_fetch(|_| Err(Error::Failed("connection refused".into())));
        UnslothPanel
            .handle(VIEW, ViewEvent::Message("{\"op\":\"state\"}".into()), &mock.invocation())
            .unwrap();
        let payload: serde_json::Value = serde_json::from_str(&mock.view_messages()[0].1).unwrap();
        assert!(payload["error"].as_str().unwrap().contains("connection refused"));
    }
}
