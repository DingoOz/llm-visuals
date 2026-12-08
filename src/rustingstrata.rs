//! RustingStrata's server (`rustingstrata serve`).
//!
//! RustingStrata is not the Python Strata that [`crate::strata`] reads: it is
//! a single Rust binary whose `/metrics` is Prometheus text under `strata_*`
//! names and whose live document is `GET /api/stats`, one JSON object of the
//! server's counters. Its `/props` is llama.cpp's shape with
//! `build_info: "rustingstrata X.Y.Z"`, which is how a server is recognised
//! with or without a key and whether or not a model is loaded.
//!
//! The document is turned into a [`StrataMetrics`] and read by the Strata
//! adapter: the finished request comes from `recent[]`, live progress from
//! the in-flight fields RustingStrata adds beside `busy` / `live_tokens`.
//! Servers older than those fields still report busy, token and request
//! counters; their live prompt size is then unknown until the request ends.

use crate::observe::{http_get, http_get_json, HttpAuth, SpecMetrics};
use crate::strata::{StrataMetrics, StrataRequest};
use serde_json::Value;
use std::path::PathBuf;

/// Address `serve` binds when started without `--addr`.
pub const DEFAULT_PORT: u16 = 8080;

/// The base name of argv[0], lower-cased, without `.exe`.
fn argv0_base(process_name: &str, cmdline: &str) -> String {
    let argv0 = cmdline.split_whitespace().next().unwrap_or(process_name);
    let base = argv0
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    base.strip_suffix(".exe")
        .map(str::to_string)
        .unwrap_or(base)
}

/// `rustingstrata` itself (`rustingstrata serve …`), not its `info`, `chat`,
/// `stats`, `update` or `calibrate` runs.
pub fn is_server(process_name: &str, cmdline: &str) -> bool {
    if argv0_base(process_name, cmdline) != "rustingstrata" {
        return false;
    }
    match cmdline.split_whitespace().nth(1) {
        None => true,
        Some(arg) => arg == "serve" || arg.starts_with('-'),
    }
}

/// The engine name a matching process reads as; `None` for every other.
pub fn engine_name(process_name: &str, cmdline: &str) -> Option<&'static str> {
    is_server(process_name, cmdline).then_some("rustingstrata")
}

/// The API key a server started with `--api-key` in its environment names
/// (`STRATA_API_KEY`, which keeps it out of the process list).
pub fn env_api_key(pid: u32) -> Option<String> {
    crate::vision::read_environ(pid)
        .get("STRATA_API_KEY")
        .filter(|k| !k.is_empty())
        .cloned()
}

/// `GET /props`: llama.cpp's shape with RustingStrata's build string.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Props {
    pub model: Option<String>,
    pub path: Option<PathBuf>,
    /// The window the server runs with (`default_generation_settings.n_ctx`).
    pub ctx: usize,
}

/// Parse `/props`. `None` unless `build_info` names RustingStrata, so a
/// llama-server's otherwise identical document never matches.
pub fn parse_props(body: &str) -> Option<Props> {
    let v: Value = serde_json::from_str(body).ok()?;
    let build = v.get("build_info")?.as_str()?;
    if !build.starts_with("rustingstrata") {
        return None;
    }
    let path = v
        .get("model_path")
        .and_then(|p| p.as_str())
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let model = v
        .get("model_alias")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .or_else(|| {
            path.as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
        });
    let ctx = v
        .get("default_generation_settings")
        .and_then(|g| g.get("n_ctx"))
        .or_else(|| v.get("n_ctx_train"))
        .and_then(|n| n.as_u64())
        .unwrap_or(0) as usize;
    Some(Props { model, path, ctx })
}

pub async fn poll_props(host: &str, port: u16, auth: &HttpAuth) -> Option<Props> {
    parse_props(&http_get(host, port, "/props", auth).await.ok()?)
}

/// `GET /health`. The server that adds `service` names itself; older builds
/// answer only `status`, `waiting` and `slots`, which is not enough to tell
/// it from another OpenAI server.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Health {
    pub model: Option<String>,
    pub max_context: usize,
}

pub fn parse_health(body: &str) -> Option<Health> {
    let v: Value = serde_json::from_str(body).ok()?;
    v.get("status")?.as_str()?;
    if v.get("service").and_then(|s| s.as_str()) != Some("rustingstrata") {
        return None;
    }
    Some(Health {
        model: string_at(&v, "model"),
        max_context: usize_at(&v, "max_context").unwrap_or(0),
    })
}

pub async fn poll_health(host: &str, port: u16, auth: &HttpAuth) -> Option<Health> {
    parse_health(&http_get(host, port, "/health", auth).await.ok()?)
}

/// One answered request from `/api/stats` `recent[]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recent {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

/// One `GET /api/stats` document. Fields the server has not added yet stay
/// `None`, so an older server is read from its counters alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    pub model: Option<String>,
    pub ctx: usize,
    /// Requests decoded at once (`--parallel`).
    pub slots: usize,
    pub busy: usize,
    /// Reply tokens of the requests in flight, reset when they all end.
    pub live_tokens: usize,
    pub requests: u64,
    pub completion_tokens: u64,
    /// Speculative drafts offered and accepted since the model loaded.
    pub drafts: Option<(u64, u64)>,
    /// The engine's name for its drafting (`mtp`, `dflash`, …).
    pub draft_kind: Option<String>,
    /// `idle`, `loading`, `reading` (prefill) or `generating`.
    pub state: Option<String>,
    pub live_prompt: Option<usize>,
    pub live_prompt_read: Option<usize>,
    pub live_prefill_tok_s: Option<f32>,
    /// Finished requests, oldest first (the server caps the list).
    pub recent: Vec<Recent>,
}

/// Parse `/api/stats`. `None` unless the document has the server's shape:
/// a backend, a context window, its slots and the finished-request list.
pub fn parse_stats(body: &str) -> Option<Stats> {
    let v: Value = serde_json::from_str(body).ok()?;
    v.get("backend")?.as_str()?;
    let ctx = v.get("ctx")?.as_u64()? as usize;
    let slots = v.get("slots")?.as_u64()? as usize;
    let requests = v.get("requests")?.as_u64()?;
    let recent = v.get("recent")?.as_array()?;
    Some(Stats {
        model: string_at(&v, "model"),
        ctx,
        slots,
        busy: usize_at(&v, "busy").unwrap_or(0),
        live_tokens: usize_at(&v, "live_tokens").unwrap_or(0),
        requests,
        completion_tokens: u64_at(&v, "completion_tokens").unwrap_or(0),
        drafts: pair_at(&v, "drafts"),
        draft_kind: string_at(&v, "draft_kind"),
        state: string_at(&v, "state"),
        live_prompt: usize_at(&v, "live_prompt"),
        live_prompt_read: usize_at(&v, "live_prompt_read"),
        live_prefill_tok_s: v
            .get("live_prefill_tok_s")
            .and_then(Value::as_f64)
            .map(|r| r as f32)
            .filter(|r| r.is_finite() && *r >= 0.0),
        recent: recent
            .iter()
            .map(|r| Recent {
                prompt_tokens: usize_at(r, "prompt_tokens").unwrap_or(0),
                cached_tokens: usize_at(r, "cached_tokens").unwrap_or(0),
                completion_tokens: usize_at(r, "completion_tokens").unwrap_or(0),
                prefill_ms: f64_at(r, "prefill_ms").unwrap_or(0.0),
                decode_ms: f64_at(r, "decode_ms").unwrap_or(0.0),
            })
            .collect(),
    })
}

pub async fn poll_stats(host: &str, port: u16, auth: &HttpAuth) -> Option<Stats> {
    parse_stats(&http_get_json(host, port, "/api/stats", auth).await.ok()?)
}

/// One scrape in the shape the Strata adapter reads. `ctx_fallback` is the
/// window from the command line or `/props` while `/api/stats` has none.
pub fn metrics(s: &Stats, ctx_fallback: usize) -> StrataMetrics {
    let state = match s.state.as_deref() {
        Some(state @ ("idle" | "reading" | "generating")) => state.to_string(),
        // Before the live fields existed the only live signal was `busy`.
        _ if s.busy > 0 => "generating".to_string(),
        _ => "idle".to_string(),
    };
    let reading = state == "reading";
    let last = s.recent.last().map(|r| StrataRequest {
        prompt_tokens: r.prompt_tokens,
        reused: r.cached_tokens.min(r.prompt_tokens),
        output_tokens: r.completion_tokens,
        prompt_read: None,
        prompt_ms: r.prefill_ms,
        decode_ms: r.decode_ms,
    });
    StrataMetrics {
        model: s.model.clone(),
        max_context: if s.ctx > 0 { s.ctx } else { ctx_fallback },
        state,
        parallel: s.slots,
        running: s.busy,
        queued: 0,
        prompt_tokens: s.live_prompt.unwrap_or(0),
        // Engine-measured progress exists only while `reading`; during decode
        // the prompt is fully read, and `live_stats` takes it as complete.
        prompt_read: reading
            .then_some(s.live_prompt_read)
            .flatten()
            .map(|read| read.min(s.live_prompt.unwrap_or(read))),
        prefill_tok_s_mean: reading.then_some(s.live_prefill_tok_s).flatten(),
        generated: s.live_tokens,
        requests_done: s.requests,
        last,
        speculation: s.draft_kind.clone(),
        spec: s
            .drafts
            .filter(|(offered, _)| *offered > 0)
            .map(|(offered, accepted)| SpecMetrics {
                draft_tokens: offered,
                accepted: accepted.min(offered),
                verify_steps: s.completion_tokens.saturating_sub(accepted),
                n_decode: s.completion_tokens,
                tokens_predicted: s.completion_tokens,
                busy_secs: 0.0,
            }),
        ..Default::default()
    }
}

fn string_at(v: &Value, k: &str) -> Option<String> {
    v.get(k)
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn f64_at(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

fn u64_at(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(Value::as_u64)
}

fn usize_at(v: &Value, k: &str) -> Option<usize> {
    u64_at(v, k).map(|n| n as usize)
}

fn pair_at(v: &Value, k: &str) -> Option<(u64, u64)> {
    let a = v.get(k)?.as_array()?;
    Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::StrataAdapter;

    const STATS: &str = include_str!("../fixtures/rustingstrata-stats.json");

    #[test]
    fn the_binary_serves_but_its_other_verbs_do_not() {
        assert!(is_server("rustingstrata", "rustingstrata"));
        assert!(is_server(
            "rustingstrata",
            "rustingstrata serve --model /m/x.gguf"
        ));
        assert!(is_server("rustingstrata", "rustingstrata --gpu"));
        assert!(!is_server("rustingstrata", "rustingstrata chat --model x"));
        assert!(!is_server("rustingstrata", "rustingstrata stats"));
        assert!(!is_server(
            "rustingstrata",
            "/opt/strata/bin/strata --serve"
        ));
        assert_eq!(
            engine_name("rustingstrata", "rustingstrata serve"),
            Some("rustingstrata")
        );
    }

    #[test]
    fn props_are_rustingstratas_not_llamacpps() {
        let p = parse_props(
            r#"{"model_alias":"qwen","model_path":"/m/q.gguf","build_info":"rustingstrata 1.6.1","default_generation_settings":{"n_ctx":32768}}"#,
        )
        .expect("props");
        assert_eq!(p.model.as_deref(), Some("qwen"));
        assert_eq!(p.ctx, 32768);
        assert!(
            parse_props(r#"{"model_path":"/m/q.gguf","build_info":"llama.cpp b7000"}"#).is_none()
        );
    }

    #[test]
    fn stats_carry_the_live_request_and_the_finished_one() {
        let s = parse_stats(STATS).expect("stats");
        assert_eq!(s.model.as_deref(), Some("qwen3.6-35b-a3b"));
        assert_eq!((s.ctx, s.slots, s.busy), (32768, 1, 1));
        assert_eq!(s.state.as_deref(), Some("reading"));
        assert_eq!((s.live_prompt, s.live_prompt_read), (Some(2048), Some(512)));
        assert_eq!(s.draft_kind.as_deref(), Some("mtp"));
        assert_eq!(s.recent.len(), 1);
        let m = metrics(&s, 0);
        assert_eq!(m.state, "reading");
        assert_eq!(m.prompt_tokens, 2048);
        assert_eq!(m.prompt_read, Some(512));
        assert_eq!(m.prefill_tok_s_mean, Some(743.5));
        assert_eq!(m.generated, 12);
        let live = crate::strata::live_stats(&m);
        assert!(live.processing);
        assert_eq!(live.prompt_processed, 512);
        assert_eq!(live.decoded, 12);
    }

    #[test]
    fn an_older_server_is_read_from_busy_and_counters() {
        let s = parse_stats(
            r#"{"model":"m","loading":false,"backend":"cuda","device":"g","ctx":4096,"slots":1,"busy":1,"live_tokens":7,"requests":2,"completion_tokens":30,"recent":[]}"#,
        )
        .expect("stats");
        let m = metrics(&s, 0);
        assert_eq!(m.state, "generating");
        assert_eq!(m.prompt_tokens, 0);
        assert_eq!(m.prompt_read, None);
        assert_eq!(m.generated, 7);
        assert_eq!(m.last, None);
    }

    #[test]
    fn a_server_with_no_model_is_idle_and_reads_as_itself() {
        // Observed from `rustingstrata serve` before a model is loaded.
        let s = parse_stats(
            r#"{"model":null,"backend":"","ctx":0,"slots":0,"busy":0,"state":"idle","live_prompt":0,"live_prompt_read":0,"live_prefill_tok_s":0.0,"live_tokens":0,"requests":0,"completion_tokens":0,"recent":[]}"#,
        )
        .expect("a model-less server still answers stats");
        let m = metrics(&s, 0);
        assert_eq!(m.state, "idle");
        assert_eq!(m.max_context, 0);
        assert_eq!(m.last, None);
        // Its zero-length `/props` still names the binary.
        let p = parse_props(
            r#"{"build_info":"rustingstrata 1.6.1","model_alias":"","model_path":"","default_generation_settings":{"n_ctx":0},"n_ctx_train":null}"#,
        )
        .expect("props");
        assert_eq!((p.model, p.path, p.ctx), (None, None, 0));
    }

    #[test]
    fn the_adapter_closes_a_request_that_finished_between_polls() {
        let busy = parse_stats(
            r#"{"model":"m","backend":"vulkan","device":"g","ctx":4096,"slots":1,"state":"generating","live_prompt":100,"live_tokens":5,"requests":1,"completion_tokens":20,"recent":[]}"#,
        )
        .unwrap();
        let idle = parse_stats(
            r#"{"model":"m","backend":"vulkan","device":"g","ctx":4096,"slots":1,"state":"idle","requests":2,"completion_tokens":40,"recent":[{"prompt_tokens":100,"cached_tokens":20,"completion_tokens":20,"prefill_ms":50.0,"decode_ms":400.0}]}"#,
        )
        .unwrap();
        let mut adapter = StrataAdapter::default();
        let first = adapter.observe(&metrics(&busy, 0));
        assert_eq!(first.id_task, 2);
        let closed = adapter.observe(&metrics(&idle, 0));
        assert_eq!(closed.prompt_tokens, 100);
        assert_eq!(closed.prompt_processed, 80);
        assert_eq!(closed.cache_tokens, 20);
        assert_eq!(closed.decoded, 20);
        assert_eq!(closed.ttft_secs, 0.05);
        assert_eq!(closed.itl_sum, 0.4);
    }

    #[test]
    fn health_must_name_the_service() {
        assert!(parse_health(
            r#"{"status":"ok","waiting":1,"slots":2,"service":"rustingstrata","model":"m","max_context":4096}"#
        )
        .is_some());
        // An older build's health is indistinguishable from llama.cpp's.
        assert!(parse_health(r#"{"status":"ok","waiting":1,"slots":2}"#).is_none());
    }

    #[test]
    fn a_health_document_from_another_server_is_not_read() {
        let h =
            parse_health(r#"{"status":"ok","service":"strata","model":"s","max_context":8192}"#);
        assert!(h.is_none());
    }
}
