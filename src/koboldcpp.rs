//! KoboldCpp adapter.
//!
//! KoboldCpp (github.com/LostRuins/koboldcpp) is a llama.cpp fork with its
//! own HTTP server: `python koboldcpp.py …` or a packaged `koboldcpp*`
//! binary, on port 5001. It answers llama.cpp's `/slots` with 501, so the
//! llama.cpp poller has nothing to read there. Its open `GET /api/extra/perf`
//! reports the last finished request as the engine measured it (prompt and
//! generated tokens, milliseconds per token for each phase, draft successes
//! and failures), whether a request is running now (`idle`) and how many
//! wait (`queue`). Nothing counts tokens while a request runs, so a request
//! in flight is shown busy and its numbers land when it ends.
//!
//! The finished request is mapped onto [`StrataMetrics`], whose adapter
//! already turns "state plus the last request's server timings" into
//! [`crate::observe::LiveStats`].

use crate::observe::{http_get, HttpAuth, SpecMetrics};
use crate::strata::{StrataMetrics, StrataRequest};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// KoboldCpp's port when neither `--port` nor a positional port is given.
pub const DEFAULT_PORT: u16 = 5001;

/// KoboldCpp's `--draftamount` default.
const DEFAULT_DRAFT_AMOUNT: usize = 4;

/// A token's file name, lower-cased, without `.exe`; either separator.
fn base(token: &str) -> String {
    let b = token
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    b.strip_suffix(".exe").map(str::to_string).unwrap_or(b)
}

/// `koboldcpp.py` under an interpreter, or a packaged binary whose name
/// starts `koboldcpp` (`koboldcpp-linux-x64-cuda1210`, `koboldcpp_cu12.exe`,
/// `koboldcpp-mac-arm64`, …).
pub fn is_server(process_name: &str, cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let argv0 = toks.first().copied().unwrap_or(process_name);
    if base(argv0).starts_with("koboldcpp") {
        return true;
    }
    // `python3 koboldcpp.py …`, possibly after interpreter flags (`-u`).
    base(argv0).starts_with("python") && toks.iter().take(4).any(|t| base(t) == "koboldcpp.py")
}

/// What KoboldCpp was launched with: its command line over the `.kcpps`
/// settings file it may name (explicit arguments win, as in KoboldCpp).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Launch {
    pub model: Option<PathBuf>,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub ctx: Option<usize>,
    pub tensor_split: Vec<f32>,
    pub password: Option<String>,
    /// Tokens drafted per verify step, when a draft model is loaded.
    pub draft_depth: Option<usize>,
    /// `--parallelrequests`: more than one means finished requests cannot be
    /// told apart from the one the last poll saw running.
    pub parallel: Option<usize>,
}

/// A file a positional argument can name: weights, or a settings file.
fn is_model_file(t: &str) -> bool {
    let l = t.to_lowercase();
    [".gguf", ".bin", ".ggml", ".kcpps", ".kcppt"]
        .iter()
        .any(|e| l.ends_with(e))
        || l.starts_with("http://")
        || l.starts_with("https://")
}

fn is_settings_file(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("kcpps") || e.eq_ignore_ascii_case("kcppt"))
}

/// Read the launch from the command line, then fill what it leaves out from
/// the `.kcpps` file it names (`--config X`, or `X.kcpps` in the model's
/// place). A relative path is read from `cwd`, the server's own directory.
pub fn launch(cmdline: &str, cwd: Option<&Path>) -> Launch {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let mut l = Launch::default();
    let mut config: Option<PathBuf> = None;
    let mut draft = false;
    let mut positional_model_at = None;
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        let (key, inline) = match t.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v)),
            _ => (t, None),
        };
        let value = inline.or_else(|| toks.get(i + 1).copied());
        let step = usize::from(inline.is_none());
        match key {
            "--model" | "-m" => {
                if let Some(v) = value {
                    l.model = Some(PathBuf::from(v));
                    i += step;
                }
            }
            "--port" => {
                if let Some(v) = value {
                    l.port = v.parse().ok();
                    i += step;
                }
            }
            "--host" => {
                if let Some(v) = value {
                    l.host = Some(v.to_string());
                    i += step;
                }
            }
            "--contextsize" | "--ctx-size" | "-c" => {
                if let Some(v) = value {
                    l.ctx = v.parse().ok();
                    i += step;
                }
            }
            "--password" => {
                if let Some(v) = value {
                    l.password = Some(v.to_string());
                    i += step;
                }
            }
            "--config" => {
                if let Some(v) = value {
                    config = Some(PathBuf::from(v));
                    i += step;
                }
            }
            "--draftmodel" | "--model-draft" | "-md" => {
                if let Some(v) = value {
                    draft = !v.is_empty();
                    i += step;
                }
            }
            "--draftamount" | "--draft-max" | "--draft-n" | "--spec-draft-n-max" => {
                if let Some(v) = value {
                    l.draft_depth = v.parse().ok();
                    i += step;
                }
            }
            "--parallelrequests" => {
                if let Some(v) = value {
                    l.parallel = v.parse().ok();
                    i += step;
                }
            }
            // A space-separated list of ratios (`--tensor_split 7 3`).
            "--tensor_split" | "--tensorsplit" | "--tensor-split" | "-ts" => {
                if let Some(v) = inline {
                    l.tensor_split = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                } else {
                    while let Some(r) = toks.get(i + 1).and_then(|v| v.parse::<f32>().ok()) {
                        l.tensor_split.push(r);
                        i += 1;
                    }
                }
            }
            _ if i > 0
                && !t.starts_with('-')
                && is_model_file(t)
                && positional_model_at.is_none() =>
            {
                positional_model_at = Some(i);
                let p = PathBuf::from(t);
                if is_settings_file(&p) {
                    config.get_or_insert(p);
                } else if l.model.is_none() {
                    l.model = Some(p);
                }
            }
            // The positional port follows the positional model.
            _ if positional_model_at.is_some_and(|at| at + 1 == i) && l.port.is_none() => {
                l.port = t.parse().ok();
            }
            _ => {}
        }
        i += 1;
    }
    if let Some(path) = config {
        let path = match cwd {
            Some(dir) if path.is_relative() => dir.join(path),
            _ => path,
        };
        if let Some(text) = std::fs::read_to_string(&path).ok() {
            apply_settings(&mut l, &mut draft, &text);
        }
    }
    if draft && l.draft_depth.is_none() {
        l.draft_depth = Some(DEFAULT_DRAFT_AMOUNT);
    }
    if !draft {
        l.draft_depth = None;
    }
    l
}

/// Fill the fields the command line left out from a `.kcpps` file: a JSON
/// object keyed by KoboldCpp's own argument names.
fn apply_settings(l: &mut Launch, draft: &mut bool, text: &str) {
    let Ok(v) = serde_json::from_str::<Value>(text) else {
        return;
    };
    let str_at = |k: &str| v.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    let num_at = |k: &str| v.get(k).and_then(Value::as_u64);
    if l.model.is_none() {
        l.model = str_at("model_param")
            .or_else(|| {
                // `model` is a list (nargs='+') in current builds.
                v.get("model").and_then(|m| match m {
                    Value::Array(a) => a.first().and_then(Value::as_str),
                    Value::String(s) => Some(s.as_str()),
                    _ => None,
                })
            })
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
    }
    if l.port.is_none() {
        l.port = num_at("port_param")
            .or_else(|| num_at("port"))
            .and_then(|p| u16::try_from(p).ok());
    }
    if l.host.is_none() {
        l.host = str_at("host").map(str::to_string);
    }
    if l.ctx.is_none() {
        l.ctx = num_at("contextsize").map(|c| c as usize);
    }
    if l.password.is_none() {
        l.password = str_at("password").map(str::to_string);
    }
    if l.tensor_split.is_empty() {
        if let Some(a) = v.get("tensor_split").and_then(Value::as_array) {
            l.tensor_split = a
                .iter()
                .filter_map(|x| x.as_f64())
                .map(|x| x as f32)
                .collect();
        }
    }
    if !*draft {
        *draft = str_at("draftmodel").is_some();
    }
    if l.draft_depth.is_none() {
        l.draft_depth = num_at("draftamount").map(|d| d as usize);
    }
    if l.parallel.is_none() {
        l.parallel = num_at("parallelrequests").map(|p| p as usize);
    }
}

/// The served name: KoboldCpp prefixes its model list with `koboldcpp/`.
pub fn display_name(id: &str) -> String {
    id.strip_prefix("koboldcpp/").unwrap_or(id).to_string()
}

/// `GET /api/extra/perf`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Perf {
    /// Milliseconds per prompt token of the last request.
    pub last_process: f64,
    /// Milliseconds per generated token of the last request.
    pub last_eval: f64,
    pub last_token_count: usize,
    /// The last request's prompt; absent before KoboldCpp 1.80.
    pub last_input_count: usize,
    pub last_draft_success: u64,
    pub last_draft_failed: u64,
    pub total_gens: u64,
    pub queue: usize,
    pub idle: bool,
}

/// Parse `/api/extra/perf`. `None` unless the body has the request count
/// and the idle flag, so another server's JSON never matches.
pub fn parse_perf(body: &str) -> Option<Perf> {
    let v: Value = serde_json::from_str(body).ok()?;
    let f = |k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let total_gens = v.get("total_gens")?.as_u64()?;
    let idle = v.get("idle")?.as_u64()? != 0;
    Some(Perf {
        last_process: f("last_process"),
        last_eval: f("last_eval"),
        last_token_count: f("last_token_count") as usize,
        last_input_count: f("last_input_count") as usize,
        last_draft_success: f("last_draft_success") as u64,
        last_draft_failed: f("last_draft_failed") as u64,
        total_gens,
        queue: f("queue") as usize,
        idle,
    })
}

pub async fn poll_perf(host: &str, port: u16, auth: &HttpAuth) -> Option<Perf> {
    parse_perf(&http_get(host, port, "/api/extra/perf", auth).await.ok()?)
}

/// The context the server allocated (`/api/extra/true_max_context_length`).
pub async fn poll_context(host: &str, port: u16, auth: &HttpAuth) -> Option<usize> {
    let body = http_get(host, port, "/api/extra/true_max_context_length", auth)
        .await
        .ok()?;
    parse_value(&body)
}

fn parse_value(body: &str) -> Option<usize> {
    let v: Value = serde_json::from_str(body).ok()?;
    v.get("value")?
        .as_u64()
        .map(|n| n as usize)
        .filter(|&n| n > 0)
}

/// Whether `/api/extra/version` names KoboldCpp (`{"result":"KoboldCpp"}`).
pub async fn is_koboldcpp(host: &str, port: u16, auth: &HttpAuth) -> bool {
    http_get(host, port, "/api/extra/version", auth)
        .await
        .ok()
        .is_some_and(|b| names_koboldcpp(&b))
}

fn names_koboldcpp(body: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("result")?.as_str().map(|r| r == "KoboldCpp"))
        .unwrap_or(false)
}

/// Follows `/api/extra/perf` from poll to poll: the request count tells a
/// new finished request from the last one seen again, and each finished
/// request's drafts are added up into running totals.
#[derive(Debug, Default)]
pub struct Tracker {
    seen_gens: Option<u64>,
    spec: Option<SpecMetrics>,
}

impl Tracker {
    pub fn observe(
        &mut self,
        p: &Perf,
        ctx: usize,
        launch: &Launch,
    ) -> (StrataMetrics, Option<SpecMetrics>) {
        let fresh = match self.seen_gens {
            Some(seen) => p.total_gens > seen,
            // On attach, the last request the server lists is counted once.
            None => p.total_gens > 0,
        };
        // A counter that went backwards is a restarted server.
        if self.seen_gens.is_some_and(|seen| p.total_gens < seen) {
            self.spec = None;
        }
        self.seen_gens = Some(p.total_gens);
        let offered = p.last_draft_success + p.last_draft_failed;
        if fresh && offered > 0 {
            // Each verify step emits one token beyond the drafts it accepted.
            // When several requests ended between two polls only the last
            // one's drafts are known; the others are not counted.
            let output = p.last_token_count as u64;
            let accepted = p.last_draft_success.min(offered);
            let sp = self.spec.get_or_insert_with(SpecMetrics::default);
            sp.draft_tokens += offered;
            sp.accepted += accepted;
            sp.n_decode += output;
            sp.tokens_predicted += output;
            sp.verify_steps += output.saturating_sub(accepted);
            sp.busy_secs += p.last_eval * p.last_token_count as f64 / 1000.0;
        }
        let last = (p.total_gens > 0).then(|| StrataRequest {
            prompt_tokens: p.last_input_count,
            // KoboldCpp reuses a matching prefix but does not say how much.
            reused: 0,
            output_tokens: p.last_token_count,
            prompt_read: None,
            prompt_ms: p.last_process * p.last_input_count as f64,
            decode_ms: p.last_eval * p.last_token_count as f64,
        });
        let m = StrataMetrics {
            max_context: ctx,
            state: if p.idle { "idle" } else { "generating" }.to_string(),
            parallel: launch.parallel.unwrap_or(1),
            queued: p.queue,
            requests_done: p.total_gens,
            last,
            // A server reached by `--endpoint` has no command line to name
            // its draft model; the drafts it reports name it instead.
            speculation: (launch.draft_depth.is_some() || self.spec.is_some())
                .then(|| "draft".to_string()),
            spec_max: launch.draft_depth.unwrap_or(0),
            ..Default::default()
        };
        (m, self.spec.clone().filter(|sp| sp.draft_tokens > 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_its_launch_forms() {
        assert!(is_server("python3", "python3 koboldcpp.py --model m.gguf"));
        assert!(is_server(
            "python",
            "/usr/bin/python -u /opt/kcpp/koboldcpp.py m.gguf 5002"
        ));
        assert!(is_server(
            "koboldcpp-linu",
            "./koboldcpp-linux-x64-cuda1210 --model m.gguf"
        ));
        assert!(is_server(
            "koboldcpp_cu12.exe",
            "C:\\kcpp\\koboldcpp_cu12.exe m.gguf"
        ));
        // Windows hides another user's command line: the name is all there is.
        assert!(is_server("koboldcpp.exe", ""));
        assert!(!is_server("python3", "python3 -m http.server"));
        assert!(!is_server("less", "less koboldcpp.py"));
    }

    #[test]
    fn launch_reads_flags_and_positionals() {
        let l = launch(
            "./koboldcpp --model /m/Qwen3-8B-Q4_K_M.gguf --port 5002 --contextsize 16384 \
             --tensor_split 7 3 --usecuda 0 1 --host 192.168.1.5 --password hunter2 \
             --draftmodel /m/d.gguf --draftamount 6",
            None,
        );
        assert_eq!(l.model, Some(PathBuf::from("/m/Qwen3-8B-Q4_K_M.gguf")));
        assert_eq!(l.port, Some(5002));
        assert_eq!(l.ctx, Some(16384));
        assert_eq!(l.tensor_split, vec![7.0, 3.0]);
        assert_eq!(l.host.as_deref(), Some("192.168.1.5"));
        assert_eq!(l.password.as_deref(), Some("hunter2"));
        assert_eq!(l.draft_depth, Some(6));

        let p = launch(
            "python koboldcpp.py /m/llama.gguf 5005 --ctx-size=4096",
            None,
        );
        assert_eq!(p.model, Some(PathBuf::from("/m/llama.gguf")));
        assert_eq!(p.port, Some(5005));
        assert_eq!(p.ctx, Some(4096));
        assert_eq!(p.draft_depth, None);

        // A draft model without --draftamount drafts KoboldCpp's default.
        assert_eq!(
            launch("koboldcpp m.gguf -md d.gguf", None).draft_depth,
            Some(4)
        );
    }

    #[test]
    fn settings_file_fills_what_the_command_line_leaves_out() {
        let dir = std::env::temp_dir().join(format!("llmv-kcpp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("run.kcpps"),
            r#"{"model": ["/m/big.gguf"], "model_param": "", "port": 5001, "port_param": 5003,
                "contextsize": 32768, "tensor_split": [1, 1], "draftmodel": "", "host": ""}"#,
        )
        .unwrap();
        let l = launch(
            "koboldcpp --config run.kcpps --contextsize 8192",
            Some(&dir),
        );
        assert_eq!(l.model, Some(PathBuf::from("/m/big.gguf")));
        assert_eq!(l.port, Some(5003));
        assert_eq!(l.ctx, Some(8192), "the command line wins");
        assert_eq!(l.tensor_split, vec![1.0, 1.0]);
        assert_eq!(l.host, None);
        assert_eq!(l.draft_depth, None);
        // A settings file in the model's place.
        let pos = launch(
            &format!("koboldcpp {}", dir.join("run.kcpps").display()),
            None,
        );
        assert_eq!(pos.port, Some(5003));
        std::fs::remove_dir_all(&dir).ok();
    }

    const PERF: &str = r#"{"last_process": 0.5, "last_eval": 25.0, "last_token_count": 200,
        "last_input_count": 1000, "last_process_time": 0.5, "last_eval_time": 5.0,
        "last_process_speed": 2000.0, "last_eval_speed": 40.0, "last_seed": 1,
        "last_draft_success": 120, "last_draft_failed": 40, "total_gens": 3,
        "stop_reason": 1, "total_img_gens": 0, "queue": 1, "idle": 0,
        "hordeexitcounter": 0, "uptime": 99.0, "idletime": 0.0, "quiet": false}"#;

    #[test]
    fn perf_maps_onto_the_last_request() {
        let p = parse_perf(PERF).unwrap();
        assert!(!p.idle);
        assert_eq!(p.queue, 1);
        let launch = Launch {
            draft_depth: Some(4),
            ..Default::default()
        };
        let mut t = Tracker::default();
        let (m, spec) = t.observe(&p, 8192, &launch);
        assert_eq!(m.state, "generating");
        assert_eq!(m.requests_done, 3);
        let last = m.last.as_ref().unwrap();
        // ms per token times tokens: the server's own phase times.
        assert_eq!(last.prompt_ms, 500.0);
        assert_eq!(last.decode_ms, 5000.0);
        assert_eq!(m.speculation.as_deref(), Some("draft"));
        assert_eq!(m.spec_max, 4);
        let sp = spec.unwrap();
        assert_eq!(
            (sp.draft_tokens, sp.accepted, sp.verify_steps),
            (160, 120, 80)
        );

        // The same request seen again is not counted twice; the next one is.
        let (_, again) = t.observe(&p, 8192, &launch);
        assert_eq!(again.unwrap().draft_tokens, 160);
        let next = Perf {
            total_gens: 4,
            ..p.clone()
        };
        assert_eq!(t.observe(&next, 8192, &launch).1.unwrap().draft_tokens, 320);
    }

    #[test]
    fn idle_server_reports_the_finished_request_with_its_rates() {
        let p = Perf {
            idle: true,
            ..parse_perf(PERF).unwrap()
        };
        let (m, _) = Tracker::default().observe(&p, 8192, &Launch::default());
        let s = crate::strata::live_stats(&m);
        assert!(!s.processing);
        assert_eq!(s.prompt_tokens, 1000);
        assert_eq!(s.decoded, 200);
        assert_eq!(s.prefill_tps, Some(2000.0));
        assert_eq!(s.itl_sum, 5.0);
        assert_eq!(s.ctx_max, 8192);
    }

    #[test]
    fn foreign_json_is_not_perf() {
        assert!(parse_perf(r#"{"idle": 1}"#).is_none());
        assert!(parse_perf("<html>").is_none());
        assert_eq!(parse_value(r#"{"value": 16384}"#), Some(16384));
        assert!(names_koboldcpp(
            r#"{"result":"KoboldCpp","version":"1.126.2"}"#
        ));
        assert!(!names_koboldcpp(r#"{"result":"1.2.5"}"#));
        assert_eq!(display_name("koboldcpp/Qwen3-8B"), "Qwen3-8B");
    }
}
