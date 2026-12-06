// A browser-level smoke test of the panel's page: the one thing the Python tests cannot
// do is run its JavaScript. Not part of `pytest` (it needs Node and jsdom), and not run
// in CI: run it by hand against a change to web/index.html.
//
//   cd unsloth_cli/tests/openidea_plugin && npm install jsdom && node page_smoke.mjs
//
// jsdom is not the IDE's webview, but it is a real DOM with a real JS engine: it found
// two bugs that read as correct -- a button wired to a deleted helper (the page threw
// before painting anything), and a page reading `payload.status.state` while the
// component posts `state` flat (it painted defaults and reported no error).
//
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";

const here = path.dirname(fileURLToPath(import.meta.url));
const page = fs.readFileSync(path.join(here, "..", "..", "openidea_plugin", "web", "index.html"), "utf8");

function load({ withApi = true } = {}) {
  let html = page;
  if (withApi) {
    html = page.replace("<script>", `<script>window.openidea = Object.freeze({postMessage:(t)=>{(window.__posted ||= []).push(String(t));},onMessage:(f)=>{(window.__listeners ||= []).push(f);},theme:{dark:true,vars:{}}});</script><script>`);
  }
  const dom = new JSDOM(html, { runScripts: "dangerously", pretendToBeVisual: true });
  const win = dom.window;
  return {
    win,
    posted: win.__posted || [],
    listeners: win.__listeners || [],
    $: (id) => win.document.getElementById(id),
  };
}

const t = (label, ok, extra = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}${ok ? "" : "  " + extra}`);
  if (!ok) process.exitCode = 1;
};

// 1. It asks for state on load, and the request is exactly what the component parses.
{
  const { posted } = load();
  t("asks the plugin for state on load", posted.length >= 1 && posted[0] === '{"op":"state"}', JSON.stringify(posted));
}
// 2. A ready snapshot paints the model, engine, context, memory and badge.
{
  const { listeners, $, posted } = load();
  const payload = {
    url: "http://127.0.0.1:8888", pollSeconds: 5, state: "serving",
    model: "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL", models: ["unsloth/Qwen3.8-27B-GGUF"],
    loaded: true, engine: "llama.cpp", contextLength: 32768, tokensPerSecond: 52.25,
    runningRequests: 0, residentMib: 18432, residentOnGpu: true, vision: true, diffusion: false, audio: false,
  };
  listeners.forEach((fn) => fn(JSON.stringify(payload)));
  t("model name is shortened", $("model-name").textContent === "Qwen3.8-27B-GGUF · UD-Q4_K_XL", $("model-name").textContent);
  t("badge says ready", $("engine-badge").textContent === "ready", $("engine-badge").textContent);
  t("context is human", $("context").textContent === "33K tokens", $("context").textContent);
  t("speed is the measured rate", $("speed").textContent === "52.3 tok/s", $("speed").textContent);
  t("memory names the model and the GPU", $("memory").textContent.includes("18.0 GiB") && $("memory").textContent.includes("GPU"), $("memory").textContent);
  t("requests line", $("running").textContent === "none running", $("running").textContent);
  t("summary is shown, skeleton hidden", !$("summary").classList.contains("hidden") && $("skeleton").classList.contains("hidden"));
  t("a vision tag appears", $("chips").textContent.includes("vision"), $("chips").textContent);
  t("the server URL shows", $("server-url").textContent === "http://127.0.0.1:8888", $("server-url").textContent);
  t("the dot is live", $("state-dot").className.includes("ok"), $("state-dot").className);
  t("the payload did not mint a new request cycle", posted.length === 1);
}
// 3. Generating paints the generating state and the running count.
{
  const { listeners, $ } = load();
  listeners.forEach((fn) => fn(JSON.stringify({
    url: "http://127.0.0.1:8888", pollSeconds: 5, state: "generating", model: "m",
    models: ["m"], loaded: true, engine: "vllm", contextLength: 8192, tokensPerSecond: 12,
    runningRequests: 2, residentMib: null,
  })));
  t("badge says generating", $("engine-badge").textContent === "generating", $("engine-badge").textContent);
  t("two requests running", $("running").textContent === "2 running", $("running").textContent);
  t("memory falls back to a dash when unknown", $("memory").textContent === "—", $("memory").textContent);
  t("no sparkline with one sample", $("spark").classList.contains("hidden"));
}
// 4. no-key is the setup card, not an error.
{
  const { listeners, $ } = load();
  listeners.forEach((fn) => fn(JSON.stringify({ url: "http://127.0.0.1:8888", pollSeconds: 5, error: "no-key" })));
  t("setup card shown", !$("setup").classList.contains("hidden"));
  t("error card hidden", $("error").classList.contains("hidden"));
  t("dot warns", $("state-dot").className.includes("warn"), $("state-dot").className);
}
// 5. An outage is the error card, with the server's message.
{
  const { listeners, $ } = load();
  listeners.forEach((fn) => fn(JSON.stringify({ url: "http://127.0.0.1:8888", pollSeconds: 5, error: "connection refused" })));
  t("error card shown", !$("error").classList.contains("hidden"));
  t("error text is the message", $("error-text").textContent === "connection refused", $("error-text").textContent);
  t("dot is bad", $("state-dot").className.includes("bad"), $("state-dot").className);
}
// 6. A payload the page cannot parse is reported, not thrown.
{
  const { listeners, $ } = load();
  let threw = false;
  try { listeners.forEach((fn) => fn("not json")); } catch { threw = true; }
  t("garbage does not throw", !threw);
  t("garbage shows the error card", !$("error").classList.contains("hidden"));
}
// 7. Two samples draw a sparkline; the newest request's rate wins in the subtitle.
{
  const { listeners, $ } = load();
  const send = (rate) => listeners.forEach((fn) => fn(JSON.stringify({
    url: "u", pollSeconds: 5, state: "generating", model: "m", models: ["m"], loaded: true,
    engine: "llama.cpp", contextLength: 4096, tokensPerSecond: rate, runningRequests: 1, residentMib: 1024,
  })));
  send(10); send(30);
  t("sparkline appears with two samples", !$("spark").classList.contains("hidden"));
  t("sparkline path has segments", ($("spark-fill").getAttribute("d") || "").includes("L"), $("spark-fill").getAttribute("d"));
  t("speed follows the newest sample", $("speed").textContent === "30.0 tok/s", $("speed").textContent);
}
// 8. The Refresh button asks again, and open-studio asks the component to open Studio.
{
  const { $, posted } = load();
  $("refresh").click();
  $("open-studio").click();
  t("refresh re-asks for state", posted.includes('{"op":"state"}'), JSON.stringify(posted));
  t("open-studio op sent", posted.includes('{"op":"open-studio"}'), JSON.stringify(posted));
}
// 9. Outside the IDE (no `openidea`), the page says so instead of waiting forever.
{
  const { $ } = load({ withApi: false });
  t("no bridge is explained", !$("error").classList.contains("hidden") && $("error-text").textContent.includes("OpenIDEA"));
}
