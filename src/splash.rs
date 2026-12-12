//! Splash (`incoai/splash`), the inference engine for Apple silicon.
//!
//! `splash serve` runs `install/launcher.py serve …`, which prepares the
//! model and then execs, keeping its pid, into the HTTP server:
//! `python -u -P -m server.server MODEL_DIR --model ID --binary …/splash
//! --port P --serve-record …/serve-P.json …`. That server starts the native
//! engine, `…/splash serve-native MODEL_DIR …`, and talks to it over pipes;
//! the server is the process that listens.
//!
//! Everything live comes from JSON `GET /status`, which the server asks of
//! its engine (or, while the engine loop is busy, answers from its last
//! snapshot, marked `transport.status_stale`):
//!
//! - `active_requests[]`: each request the engine holds, with its `id`,
//!   `phase`, `prompt_tokens`, `prompt_processed` (a reused prefix counts as
//!   processed) and `generated_tokens`;
//! - `metrics`: engine-lifetime counters that move with every command:
//!   prefill tokens and GPU time, decode tokens and GPU time, DFlash2 draft
//!   tokens offered and accepted. Its `*_per_second` fields are lifetime
//!   averages, so the live rates come from the counters' deltas instead;
//! - `cache.prompt_tokens` / `reused_tokens`, counted as each request
//!   starts, which give a lone starting request's reused prefix;
//! - `memory_governor.accounts` and `memory_actual`: the engine's memory
//!   ledger (KV, cached states, the weights and pools) and Metal's total;
//! - `maximum_context_tokens` and `memory_plan.budget.maximum_batch_width`.
//!
//! With `--api-key` (or `SPLASH_API_KEY`) `/status`, `/metrics` and
//! `/v1/models` all need the key; the launcher hands it to the server in its
//! environment, never on its command line.

use crate::observe::{http_get_json, HttpAuth, LiveStats, SpecMetrics};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Port `serve` binds without `--port` or `SPLASH_PORT`.
pub const DEFAULT_PORT: u16 = 8000;

/// What the speculation panel calls Splash's drafting: every model decodes
/// with a DFlash2 draft.
pub const SPEC_TYPE: &str = "dflash2";

/// A stale `/status` (the engine loop was busy, and the server answered from
/// its last snapshot) is skipped while it is younger than this: its counters
/// have not moved, and taking it would draw a dip to zero and then a burst.
const STALE_SKIP_MS: f64 = 3000.0;

fn base(t: &str) -> &str {
    Path::new(t)
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(t)
}

fn is_python(t: &str) -> bool {
    base(t).to_lowercase().starts_with("python")
}

/// The HTTP server: `python … -m server.server MODEL_DIR …` whose engine
/// binary (`--binary`) is `splash`, or whose serve record is
/// `serve-PORT.json`. Strata's `-m serve.server` is another program.
fn is_http_server(toks: &[&str]) -> bool {
    if !toks.first().is_some_and(|t| is_python(t)) {
        return false;
    }
    if !toks
        .windows(2)
        .any(|w| w[0] == "-m" && w[1] == "server.server")
    {
        return false;
    }
    let value = |flag: &str| {
        toks.iter().enumerate().find_map(|(i, t)| {
            t.strip_prefix(flag)
                .and_then(|r| r.strip_prefix('='))
                .or_else(|| (*t == flag).then(|| toks.get(i + 1).copied()).flatten())
        })
    };
    let binary = value("--binary").is_some_and(|b| base(b) == "splash");
    let record = value("--serve-record").is_some_and(|r| {
        base(r)
            .strip_prefix("serve-")
            .and_then(|r| r.strip_suffix(".json"))
            .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    });
    binary || record
}

/// The launcher before its exec (while it downloads or checks the model):
/// `python … SPLASH/install/launcher.py serve …`. Its other commands (the
/// coding agents) are not a server. The checkout or app is recognised by
/// its name, or by the `splash` script beside `install/`.
fn is_launcher(toks: &[&str]) -> bool {
    if !toks.first().is_some_and(|t| is_python(t)) {
        return false;
    }
    let Some(i) = toks.iter().position(|t| {
        let p = Path::new(t);
        p.file_name().is_some_and(|f| f == "launcher.py")
            && p.parent()
                .and_then(|d| d.file_name())
                .is_some_and(|d| d == "install")
    }) else {
        return false;
    };
    if toks.get(i + 1) != Some(&"serve") {
        return false;
    }
    let root = Path::new(toks[i]).parent().and_then(Path::parent);
    toks[i].to_lowercase().contains("splash") || root.is_some_and(|r| r.join("splash").is_file())
}

/// A Splash server, in its launcher or its HTTP server form. The native
/// `splash serve-native` engine is neither: it listens on nothing.
pub fn is_server(cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    is_http_server(&toks) || is_launcher(&toks)
}

/// How the dashboard names a model id: the repository without its owner,
/// GGUF variant kept (`unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M` →
/// `Qwen4-35B-A3B-GGUF:Q4_K_M`). Unlike a file stem it keeps a dotted
/// version (`Qwen3.8-27B-4bit`).
pub fn display_name(id: &str) -> String {
    let id = id.trim_end_matches('/');
    id.rsplit('/').next().unwrap_or(id).to_string()
}

/// What a Splash command line says about the model it serves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Launch {
    /// `--model`: the model id (`OWNER/REPO`, `OWNER/REPO:VARIANT`).
    pub model: Option<String>,
    /// The HTTP server's model directory, an assembly of links to the
    /// weights, config and draft. The launcher has not resolved it yet.
    pub dir: Option<PathBuf>,
    /// `--host` names a UNIX socket (`unix:PATH`): there is no port to poll.
    pub unix_socket: bool,
}

pub fn launch(cmdline: &str) -> Launch {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let mut out = Launch::default();
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        let (key, inline) = match t.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (t, None),
        };
        let value = inline.or_else(|| toks.get(i + 1).copied());
        match key {
            "--model" => out.model = value.map(str::to_string),
            "--host" => out.unix_socket = value.is_some_and(|h| h.starts_with("unix:")),
            _ => {}
        }
        i += 1;
    }
    if is_http_server(&toks) {
        // `-m server.server MODEL_DIR`: the first positional after the module.
        out.dir = toks
            .windows(3)
            .find(|w| w[0] == "-m" && w[1] == "server.server")
            .map(|w| w[2])
            .filter(|d| !d.starts_with('-'))
            .map(PathBuf::from);
    }
    out
}

/// The API key the server reads from its environment (`SPLASH_API_KEY`,
/// where the launcher puts `--api-key`). Only this user's processes can be
/// read.
pub fn env_api_key(pid: u32) -> Option<String> {
    crate::vision::read_environ(pid)
        .get("SPLASH_API_KEY")
        .filter(|k| !k.is_empty())
        .cloned()
}

/// The port a launcher that was given no `--port` serves: `SPLASH_PORT` in
/// its environment, else 8000. The HTTP server always names its port.
pub fn env_port(pid: u32) -> u16 {
    crate::vision::read_environ(pid)
        .get("SPLASH_PORT")
        .and_then(|p| p.parse().ok())
        .unwrap_or(DEFAULT_PORT)
}

/// One request the engine holds (`active_requests[]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    pub id: u64,
    /// `queued`, `waiting_resources`, `waiting_prefix`, `prefill`,
    /// `decode` or `waiting_mask`.
    pub phase: String,
    pub prompt_tokens: usize,
    /// Prompt tokens encoded so far, the reused prefix included.
    pub prompt_processed: usize,
    pub generated_tokens: usize,
}

impl Request {
    /// Holding a lane: anything but waiting in the queue.
    fn admitted(&self) -> bool {
        self.phase != "queued"
    }

    /// Past its start, where the engine counted its prompt and its reuse.
    fn started(&self) -> bool {
        matches!(self.phase.as_str(), "prefill" | "decode" | "waiting_mask")
            || self.prompt_processed > 0
            || self.generated_tokens > 0
    }

    /// Which request the dashboard follows: one decoding, then one reading
    /// its prompt, then any other holding a lane.
    fn rank(&self) -> u8 {
        match self.phase.as_str() {
            "decode" => 0,
            "prefill" => 1,
            _ => 2,
        }
    }
}

/// The engine's memory, from its ledger and Metal.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Memory {
    /// The `kv` and `states` accounts: the KV pool and cached recurrent
    /// states, as allocated (not as filled).
    pub kv_bytes: u64,
    /// Every other account: `fixed` (the weights and arenas the start
    /// allocated) and the model's pools, such as streamed `experts`.
    pub weights_bytes: u64,
    /// Metal's allocations beyond the accounts.
    pub other_bytes: u64,
}

/// What the dashboard reads of one `/status`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Status {
    pub max_context: usize,
    /// `memory_plan.budget.maximum_batch_width` (`--max-concurrent-requests`).
    pub lanes: usize,
    pub requests: Vec<Request>,
    pub prefill_tokens: u64,
    pub prefill_wall_ms: f64,
    pub decode_tokens: u64,
    pub drafted_tokens: u64,
    pub accepted_draft_tokens: u64,
    /// Decode cycles summed over the lanes each ran
    /// (`scheduler.decode_batches_by_width`): one verify step a lane.
    pub lane_cycles: u64,
    /// `cache.prompt_tokens` / `reused_tokens`: counted as requests start.
    pub cache_prompt_tokens: u64,
    pub cache_reused_tokens: u64,
    pub memory: Option<Memory>,
    /// The server answered from a snapshot this many ms old, its engine
    /// loop busy (`transport.status_stale`); `None` when fresh.
    pub stale_ms: Option<f64>,
}

fn u64_at(v: &Value, ptr: &str) -> u64 {
    v.pointer(ptr)
        .and_then(|x| x.as_u64().or_else(|| x.as_f64().map(|f| f.max(0.0) as u64)))
        .unwrap_or(0)
}

fn f64_at(v: &Value, ptr: &str) -> f64 {
    v.pointer(ptr)
        .and_then(|x| x.as_f64())
        .filter(|f| f.is_finite())
        .unwrap_or(0.0)
}

/// Parse `/status`. `None` unless the document is Splash's: its engine's
/// `active_requests`, or the `capabilities` the server adds while the engine
/// starts or restarts.
pub fn parse_status(body: &str) -> Option<Status> {
    let v: Value = serde_json::from_str(body).ok()?;
    let rows = v.get("active_requests").and_then(|a| a.as_array());
    if rows.is_none() && !v.get("capabilities").is_some_and(|c| c.is_object()) {
        return None;
    }
    let requests = rows
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let n = |k: &str| r.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            Some(Request {
                id: r.get("id")?.as_u64()?,
                phase: r.get("phase")?.as_str()?.to_string(),
                prompt_tokens: n("prompt_tokens"),
                prompt_processed: n("prompt_processed"),
                generated_tokens: n("generated_tokens"),
            })
        })
        .collect();
    let max_context = [
        "/maximum_context_tokens",
        "/capabilities/max_context_tokens",
    ]
    .iter()
    .map(|p| u64_at(&v, p))
    .find(|&n| n > 0)
    .unwrap_or(0) as usize;
    let lane_cycles = match v
        .pointer("/scheduler/decode_batches_by_width")
        .and_then(|b| b.as_object())
    {
        Some(by_width) => by_width
            .iter()
            .filter_map(|(k, n)| {
                let width: u64 = k.strip_prefix('b')?.parse().ok()?;
                Some(width.saturating_mul(n.as_u64()?))
            })
            .sum(),
        None => u64_at(&v, "/scheduler/decode_batches"),
    };
    let memory = v
        .pointer("/memory_governor/accounts")
        .and_then(|a| a.as_array())
        .filter(|a| !a.is_empty())
        .map(|accounts| {
            let (mut kv, mut weights) = (0u64, 0u64);
            for a in accounts {
                let bytes = a.get("current_bytes").and_then(|b| b.as_u64()).unwrap_or(0);
                match a.get("name").and_then(|n| n.as_str()) {
                    Some("kv" | "states") => kv += bytes,
                    _ => weights += bytes,
                }
            }
            let metal = u64_at(&v, "/memory_actual/current_bytes");
            Memory {
                kv_bytes: kv,
                weights_bytes: weights,
                other_bytes: metal.saturating_sub(kv + weights),
            }
        });
    let stale_ms = v
        .pointer("/transport/status_stale")
        .and_then(|s| s.as_bool())
        .filter(|&s| s)
        .map(|_| f64_at(&v, "/transport/status_age_ms"));
    Some(Status {
        max_context,
        lanes: u64_at(&v, "/memory_plan/budget/maximum_batch_width") as usize,
        requests,
        prefill_tokens: u64_at(&v, "/metrics/prefill_input_tokens"),
        prefill_wall_ms: f64_at(&v, "/metrics/prefill_wall_ms"),
        decode_tokens: u64_at(&v, "/metrics/decode_output_tokens"),
        drafted_tokens: u64_at(&v, "/metrics/drafted_tokens"),
        accepted_draft_tokens: u64_at(&v, "/metrics/accepted_draft_tokens"),
        lane_cycles,
        cache_prompt_tokens: u64_at(&v, "/cache/prompt_tokens"),
        cache_reused_tokens: u64_at(&v, "/cache/reused_tokens"),
        memory,
        stale_ms,
    })
}

pub async fn poll_status(host: &str, port: u16, auth: &HttpAuth) -> Option<Status> {
    parse_status(&http_get_json(host, port, "/status", auth).await.ok()?)
}

/// The request the dashboard follows, and what it worked out about it.
#[derive(Debug, Clone, Default)]
struct Focus {
    row: Request,
    /// Its reused prefix, known when its start was the only one in a poll
    /// window; `None` until then, and for good once it was not.
    cached: Option<usize>,
    /// Its start has been looked for in the cache counters.
    start_seen: bool,
}

/// Turns successive `/status` documents into the dashboard's samples:
/// follows one request (the llama.cpp `/slots` view), takes the prefill rate
/// from the engine's own clock, and the drafting from its counters.
#[derive(Default)]
pub struct Tracker {
    prev: Option<Status>,
    focus: Option<Focus>,
    /// The request followed last, replayed as finished while idle, so its
    /// row keeps its numbers.
    last: Option<Focus>,
}

impl Tracker {
    /// Whether a sample is worth taking: a stale snapshot repeats counters
    /// that have since moved.
    pub fn wants(st: &Status) -> bool {
        st.stale_ms.is_none_or(|age| age >= STALE_SKIP_MS)
    }

    pub fn observe(&mut self, st: &Status) -> (LiveStats, Option<SpecMetrics>) {
        // An engine restart starts its counters again: nothing before it is
        // a baseline.
        let prev = self.prev.take().filter(|p| {
            st.decode_tokens >= p.decode_tokens
                && st.prefill_tokens >= p.prefill_tokens
                && st.cache_prompt_tokens >= p.cache_prompt_tokens
        });
        let d = |now: u64, then: fn(&Status) -> u64| {
            prev.as_ref().map_or(0, |p| now.saturating_sub(then(p)))
        };
        let d_prompt = d(st.cache_prompt_tokens, |p| p.cache_prompt_tokens);
        let d_reused = d(st.cache_reused_tokens, |p| p.cache_reused_tokens);
        let d_prefill = d(st.prefill_tokens, |p| p.prefill_tokens);
        let d_decode = d(st.decode_tokens, |p| p.decode_tokens);
        let d_prefill_ms = prev
            .as_ref()
            .map_or(0.0, |p| (st.prefill_wall_ms - p.prefill_wall_ms).max(0.0));
        // The previous document held this one request alone: what the
        // decode counter gained since is its.
        let alone_before = |id: u64| {
            prev.as_ref().is_some_and(|p| {
                let mut admitted = p.requests.iter().filter(|r| r.admitted());
                admitted.next().is_some_and(|r| r.id == id) && admitted.next().is_none()
            })
        };

        // Keep following a request while the engine holds it; then the
        // next by phase, the oldest first.
        let kept = self
            .focus
            .take()
            .and_then(|f| {
                let row = st.requests.iter().find(|r| r.id == f.row.id)?;
                Some(Focus {
                    row: row.clone(),
                    ..f
                })
            })
            .or_else(|| {
                st.requests
                    .iter()
                    .filter(|r| r.admitted())
                    .min_by_key(|r| (r.rank(), r.id))
                    .map(|r| Focus {
                        row: r.clone(),
                        ..Default::default()
                    })
            });
        let mut focus = kept;
        if let Some(f) = focus.as_mut() {
            // A request's start counts its prompt and its reuse together.
            // When this window's starts are exactly its prompt, the reuse
            // is its own.
            if !f.start_seen && f.row.started() {
                f.start_seen = true;
                if d_prompt > 0 && d_prompt == f.row.prompt_tokens as u64 {
                    f.cached = Some(d_reused as usize);
                }
            }
        }

        let busy = st.requests.iter().filter(|r| r.admitted()).count();
        let mut s = LiveStats {
            ctx_max: st.max_context,
            n_slots: st.lanes.max(busy).max(1),
            slots_busy: busy,
            spec_types: if st.drafted_tokens > 0 {
                SPEC_TYPE.to_string()
            } else {
                String::new()
            },
            // The engine's own clock: its prefill tokens over the GPU time
            // they took this window, cached prefixes never among them.
            prefill_tps: Some(if d_prefill_ms > 0.0 {
                (d_prefill as f64 * 1000.0 / d_prefill_ms) as f32
            } else {
                0.0
            }),
            ..Default::default()
        };
        if let Some(m) = st.memory {
            const GIB: f32 = 1024.0 * 1024.0 * 1024.0;
            s.weight_gb = Some(m.weights_bytes as f32 / GIB);
            s.kv_cache_gb = Some(m.kv_bytes as f32 / GIB);
            s.graph_gb = Some(m.other_bytes as f32 / GIB);
        }

        let shown = match &focus {
            Some(f) => {
                s.processing = true;
                Some(f.clone())
            }
            None => {
                // Idle: the request followed last, finished. The tokens it
                // made after the last poll are in the decode counter when it
                // was the only one running; only the first idle poll follows
                // a document that held it.
                if let Some(last) = self.last.as_mut() {
                    if alone_before(last.row.id) {
                        last.row.generated_tokens += d_decode as usize;
                    }
                }
                self.last.clone()
            }
        };
        if let Some(f) = &shown {
            s.id_task = f.row.id as i64;
            s.prompt_tokens = f.row.prompt_tokens;
            s.prompt_processed = f.row.prompt_processed.saturating_sub(f.cached.unwrap_or(0));
            s.cache_tokens = f.cached.unwrap_or(0);
            s.cache_unknown = f.cached.is_none();
            s.decoded = f.row.generated_tokens;
            s.decoded_present = true;
        }

        if focus.is_some() {
            self.last = focus.clone();
        }
        self.focus = focus;
        let spec = (st.drafted_tokens > 0).then_some(SpecMetrics {
            draft_tokens: st.drafted_tokens,
            accepted: st.accepted_draft_tokens,
            verify_steps: st.lane_cycles,
            n_decode: st.lane_cycles,
            tokens_predicted: st.decode_tokens,
            busy_secs: 0.0,
        });
        self.prev = Some(st.clone());
        (s, spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SERVER: &str = "/Users/u/splash/.venv/bin/python -u -P -m server.server \
        /Users/u/splash/install/models/qwen4 --model unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M \
        --binary /Users/u/splash/build/splash --port 8001 \
        --serve-record /Users/u/Library/Caches/splash/serve-8001.json --host 0.0.0.0";
    const PACKAGED: &str = "/Applications/Splash.app/Contents/Resources/python/bin/python3 \
        -u -P -m server.server /Users/u/Library/Application/models/m \
        --model mlx-community/Qwen3.8-27B-4bit \
        --binary /Applications/Splash.app/Contents/Resources/engine/splash --port 8000 \
        --serve-record /tmp/r/serve-8000.json";
    const LAUNCHER: &str = "python3.13 -u /Users/u/splash/install/launcher.py serve \
        --model mlx-community/Qwen3.8-27B-4bit";

    #[test]
    fn the_server_and_its_launcher_are_splash() {
        assert!(is_server(SERVER));
        assert!(is_server(PACKAGED));
        assert!(is_server(LAUNCHER));
        // The engine child listens on nothing; the agents are clients.
        assert!(!is_server(
            "/Users/u/splash/build/splash serve-native /Users/u/splash/install/models/q"
        ));
        assert!(!is_server(
            "python3 -u /Users/u/splash/install/launcher.py pi --port 8001"
        ));
        // Strata's module, and another project's `server.server`.
        assert!(!is_server(
            "python -m serve.server --engine strata --port 8080"
        ));
        assert!(!is_server("python -m server.server --port 9000"));
        assert!(!is_server(
            "python3 /opt/other/install/launcher.py serve --model a/b"
        ));
    }

    #[test]
    fn launch_reads_the_model_its_directory_and_a_socket() {
        let l = launch(SERVER);
        assert_eq!(
            l.model.as_deref(),
            Some("unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M")
        );
        assert_eq!(
            l.dir,
            Some(PathBuf::from("/Users/u/splash/install/models/qwen4"))
        );
        assert!(!l.unix_socket);
        let l = launch(LAUNCHER);
        assert_eq!(l.model.as_deref(), Some("mlx-community/Qwen3.8-27B-4bit"));
        assert_eq!(l.dir, None);
        assert!(launch(&format!("{PACKAGED} --host unix:/tmp/splash.sock")).unix_socket);
        assert_eq!(
            display_name("mlx-community/Qwen3.8-27B-4bit"),
            "Qwen3.8-27B-4bit"
        );
        assert_eq!(
            display_name("unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M"),
            "Qwen4-35B-A3B-GGUF:Q4_K_M"
        );
    }

    fn fixture() -> Status {
        parse_status(&std::fs::read_to_string("fixtures/splash-status.json").unwrap())
            .expect("the fixture is Splash's")
    }

    #[test]
    fn status_reads_requests_counters_and_memory() {
        let st = fixture();
        assert_eq!(st.max_context, 131072);
        assert_eq!(st.lanes, 4);
        assert_eq!(st.requests.len(), 3);
        assert_eq!(st.requests[1].phase, "decode");
        assert_eq!(st.requests[1].generated_tokens, 212);
        assert_eq!(st.decode_tokens, 18_340);
        assert_eq!(st.drafted_tokens, 21_000);
        assert_eq!(st.accepted_draft_tokens, 13_230);
        // b1: 900, b2: 1200 → 900 + 2400 lane cycles.
        assert_eq!(st.lane_cycles, 3300);
        let m = st.memory.unwrap();
        assert_eq!(m.kv_bytes, 2_147_483_648 + 402_653_184);
        assert_eq!(m.weights_bytes, 9_663_676_416 + 3_221_225_472);
        assert_eq!(m.other_bytes, 536_870_912);
        assert_eq!(st.stale_ms, None);
        assert!(Tracker::wants(&st));
    }

    #[test]
    fn a_stopped_server_is_still_splash_and_other_status_is_not() {
        let stopped = r#"{"capabilities":{"max_context_tokens":131072},
            "transport":{"ready":false,"stopped":true,"status_stale":true,"status_age_ms":0.0}}"#;
        let st = parse_status(stopped).unwrap();
        assert_eq!(st.max_context, 131072);
        assert!(st.requests.is_empty());
        // Stale and fresh-enough: skipped until it is old news.
        assert!(!Tracker::wants(&st));
        assert!(parse_status(r#"{"requests":[],"num_running":0}"#).is_none());
        assert!(parse_status("splash_ready 1\n").is_none());
    }

    fn row(id: u64, phase: &str, prompt: usize, processed: usize, generated: usize) -> Request {
        Request {
            id,
            phase: phase.into(),
            prompt_tokens: prompt,
            prompt_processed: processed,
            generated_tokens: generated,
        }
    }

    fn doc(requests: Vec<Request>) -> Status {
        Status {
            max_context: 32768,
            lanes: 4,
            requests,
            ..Default::default()
        }
    }

    #[test]
    fn a_lone_start_names_its_reused_prefix_and_reading_excludes_it() {
        let mut t = Tracker::default();
        let mut st = doc(vec![]);
        st.cache_prompt_tokens = 1000;
        st.cache_reused_tokens = 200;
        t.observe(&st);

        // Starts with 3,000 of its 4,000 prompt tokens reused, and reads on.
        let mut st = doc(vec![row(7, "prefill", 4000, 3500, 0)]);
        st.cache_prompt_tokens = 5000;
        st.cache_reused_tokens = 3200;
        st.prefill_tokens = 500;
        st.prefill_wall_ms = 250.0;
        let (s, _) = t.observe(&st);
        assert!(s.processing);
        assert!(!s.cache_unknown);
        assert_eq!(s.cache_tokens, 3000);
        assert_eq!(s.prompt_processed, 500);
        assert_eq!(s.prompt_tokens, 4000);
        // 500 tokens over 0.25 s of the engine's prefill time.
        assert_eq!(s.prefill_tps, Some(2000.0));
        assert_eq!(s.id_task, 7);
    }

    #[test]
    fn a_request_seen_mid_flight_has_an_unknown_prefix() {
        let mut t = Tracker::default();
        let (s, _) = t.observe(&doc(vec![row(3, "decode", 900, 900, 40)]));
        assert!(s.cache_unknown);
        assert_eq!(s.prompt_processed, 900);
        assert_eq!(s.decoded, 40);
        // No engine clock moved: the meter shows no prefill.
        assert_eq!(s.prefill_tps, Some(0.0));
    }

    #[test]
    fn two_starts_in_one_window_leave_the_prefix_unknown() {
        let mut t = Tracker::default();
        t.observe(&doc(vec![]));
        let mut st = doc(vec![
            row(1, "prefill", 600, 100, 0),
            row(2, "prefill", 400, 400, 0),
        ]);
        st.cache_prompt_tokens = 1000;
        st.cache_reused_tokens = 400;
        let (s, _) = t.observe(&st);
        assert_eq!(s.id_task, 1);
        assert!(s.cache_unknown);
        assert_eq!(s.slots_busy, 2);
        assert_eq!(s.n_slots, 4);
    }

    #[test]
    fn the_followed_request_stays_followed_while_others_come_and_go() {
        let mut t = Tracker::default();
        let (s, _) = t.observe(&doc(vec![row(5, "prefill", 100, 50, 0)]));
        assert_eq!(s.id_task, 5);
        // A decoding request appears; the reading one is still followed.
        let (s, _) = t.observe(&doc(vec![
            row(4, "decode", 100, 100, 9),
            row(5, "prefill", 100, 80, 0),
        ]));
        assert_eq!(s.id_task, 5);
        // It ends; the other is next.
        let (s, _) = t.observe(&doc(vec![row(4, "decode", 100, 100, 30)]));
        assert_eq!(s.id_task, 4);
        assert_eq!(s.decoded, 30);
        // A queued request holds no lane.
        let (s, _) = t.observe(&doc(vec![row(9, "queued", 100, 0, 0)]));
        assert!(!s.processing);
        assert_eq!(s.slots_busy, 0);
    }

    #[test]
    fn a_finished_request_is_replayed_with_its_last_tokens() {
        let mut t = Tracker::default();
        let mut st = doc(vec![row(2, "decode", 300, 300, 100)]);
        st.decode_tokens = 100;
        t.observe(&st);
        // Gone, 12 tokens later by the engine's counter.
        let mut st = doc(vec![]);
        st.decode_tokens = 112;
        let (s, _) = t.observe(&st);
        assert!(!s.processing);
        assert_eq!(s.id_task, 2);
        assert_eq!(s.decoded, 112);
        assert_eq!(s.prompt_tokens, 300);
        // The next idle poll repeats it, without adding again.
        let (s, _) = t.observe(&doc(vec![]));
        assert_eq!(s.decoded, 112);
    }

    #[test]
    fn drafting_counters_become_the_speculation_panel() {
        let mut t = Tracker::default();
        let (s, spec) = t.observe(&fixture());
        assert_eq!(s.spec_types, SPEC_TYPE);
        let spec = spec.unwrap();
        assert_eq!(spec.draft_tokens, 21_000);
        assert_eq!(spec.accepted, 13_230);
        assert_eq!(spec.verify_steps, 3300);
        assert_eq!(spec.tokens_predicted, 18_340);
        // Memory for the unified-memory bar.
        assert!((s.kv_cache_gb.unwrap() - 2.375).abs() < 1e-4);
        assert!((s.weight_gb.unwrap() - 12.0).abs() < 1e-4);
        assert!((s.graph_gb.unwrap() - 0.5).abs() < 1e-4);
        let (_, none) = t.observe(&doc(vec![]));
        assert!(none.is_none());
    }

    #[test]
    fn an_engine_restart_is_no_baseline() {
        let mut t = Tracker::default();
        let mut st = doc(vec![]);
        st.prefill_tokens = 50_000;
        st.prefill_wall_ms = 20_000.0;
        st.decode_tokens = 9_000;
        t.observe(&st);
        let mut st = doc(vec![row(0, "prefill", 800, 400, 0)]);
        st.prefill_tokens = 400;
        st.prefill_wall_ms = 100.0;
        let (s, _) = t.observe(&st);
        assert_eq!(s.prefill_tps, Some(0.0));
    }
}
