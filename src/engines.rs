//! Recognising engines that are read through a shared adapter: the vLLM
//! dialects ([`crate::vllm::Dialect`]) and the llama.cpp servers that do not
//! call themselves `llama-server`.
//!
//! Each test looks at argv[0] and the subcommand, the shape an actual launch
//! takes, not at a substring anywhere in the command line: `sonar` is also
//! SonarQube's scanner, and a wrapper script that mentions an engine is not
//! the engine.

use std::path::Path;

/// A token's file name, lower-cased, without `.exe`; either separator.
fn base(token: &str) -> String {
    let b = token
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    b.strip_suffix(".exe").map(str::to_string).unwrap_or(b)
}

fn tokens(cmdline: &str) -> Vec<&str> {
    cmdline.split_whitespace().collect()
}

/// argv[0]'s base name, or the script an interpreter runs (`python
/// /venv/bin/lmdeploy serve …`, `python -m lmdeploy serve …`).
fn program(toks: &[&str]) -> Option<String> {
    let first = base(toks.first()?);
    if !first.starts_with("python") {
        return Some(first);
    }
    let mut it = toks.iter().skip(1);
    while let Some(t) = it.next() {
        match *t {
            "-m" => return it.next().map(|m| m.to_lowercase()),
            // Interpreter flags (`-u`, `-O`, `-X dev`).
            "-X" | "-W" => {
                it.next();
            }
            t if t.starts_with('-') => {}
            t => return Some(base(t)),
        }
    }
    None
}

/// The subcommand: the first bare token after the program.
fn has_subcommand(toks: &[&str], names: &[&str]) -> bool {
    toks.iter().any(|t| names.contains(t))
}

/// Sonar (`sonar serve MODEL`), and Aphrodite, its name until the rename
/// (`aphrodite run MODEL`, or its OpenAI module). Workers are named
/// `SONAR::EngineCore` and the like and are not servers (see
/// [`is_vllm_family_worker`]).
pub fn sonar_engine(cmdline: &str) -> Option<&'static str> {
    let toks = tokens(cmdline);
    let prog = program(&toks)?;
    let serving = has_subcommand(&toks, &["serve", "run"]);
    match prog.as_str() {
        "sonar" if serving => Some("sonar"),
        "aphrodite" if serving => Some("aphrodite"),
        m if m.starts_with("sonar.entrypoints") => Some("sonar"),
        m if m.starts_with("aphrodite.endpoints") || m.starts_with("aphrodite.entrypoints") => {
            Some("aphrodite")
        }
        _ => None,
    }
}

/// vLLM-family engines fork named helpers (`VLLM::EngineCore`,
/// `SONAR::Worker_TP0`) that inherit the server's command line; they hold
/// GPU memory but serve nothing.
pub fn is_vllm_family_worker(process_name: &str) -> bool {
    ["VLLM::", "SONAR::", "APHRODITE::"]
        .iter()
        .any(|p| process_name.starts_with(p))
}

/// `lmdeploy serve api_server MODEL`: the OpenAI server (not the gradio UI
/// or the proxy, which load nothing).
pub fn is_lmdeploy(cmdline: &str) -> bool {
    let toks = tokens(cmdline);
    program(&toks).is_some_and(|p| p == "lmdeploy")
        && has_subcommand(&toks, &["serve"])
        && has_subcommand(&toks, &["api_server"])
}

/// `trtllm-serve MODEL` (or `trtllm-serve serve MODEL`); not its
/// `disaggregated` front end, which routes to other servers.
pub fn is_trtllm(cmdline: &str) -> bool {
    let toks = tokens(cmdline);
    program(&toks).is_some_and(|p| p == "trtllm-serve")
        && !has_subcommand(&toks, &["disaggregated", "disaggregated_mpi_worker"])
}

/// `mistralrs serve …`, or the older `mistralrs-server` binary unless it
/// was started interactive.
pub fn is_mistralrs(cmdline: &str) -> bool {
    let toks = tokens(cmdline);
    match program(&toks).as_deref() {
        Some("mistralrs") => has_subcommand(&toks, &["serve"]),
        Some("mistralrs-server") => !has_subcommand(&toks, &["-i", "--interactive-mode"]),
        _ => false,
    }
}

/// The processes Hugging Face TGI runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgiRole {
    /// `text-generation-launcher`: holds the arguments, including `--port`.
    Launcher,
    /// `text-generation-router`: serves HTTP on the launcher's port.
    Router,
    /// `text-generation-server serve …`: a Python shard holding the weights.
    Shard,
}

pub fn tgi_role(cmdline: &str) -> Option<TgiRole> {
    match program(&tokens(cmdline))?.as_str() {
        "text-generation-launcher" => Some(TgiRole::Launcher),
        "text-generation-router" => Some(TgiRole::Router),
        "text-generation-server" => Some(TgiRole::Shard),
        _ => None,
    }
}

/// What TGI's `GET /info` says about the server.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TgiInfo {
    pub model_id: Option<String>,
    /// Prompt plus generated tokens per request: the window a request has.
    pub max_total_tokens: usize,
}

/// Parse `/info`. `None` unless `router` names TGI's, so another server's
/// `/info` never matches.
pub fn parse_tgi_info(body: &str) -> Option<TgiInfo> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    if !v.get("router")?.as_str()?.starts_with("text-generation") {
        return None;
    }
    Some(TgiInfo {
        model_id: v
            .get("model_id")
            .and_then(|m| m.as_str())
            .filter(|m| !m.is_empty())
            .map(str::to_string),
        max_total_tokens: v
            .get("max_total_tokens")
            .and_then(|m| m.as_u64())
            .unwrap_or(0) as usize,
    })
}

/// `python -m mlx_lm.server` / `mlx_lm.server` / `mlx_lm server`: Apple's
/// MLX server, which keeps no counters of its own.
pub fn is_mlx_lm(cmdline: &str) -> bool {
    let toks = tokens(cmdline);
    match program(&toks).as_deref() {
        Some("mlx_lm.server") => true,
        Some("mlx_lm") => has_subcommand(&toks, &["server"]),
        _ => false,
    }
}

/// A llamafile: `llamafile …` or a model-bundled `NAME.llamafile`. Its HTTP
/// server is llama.cpp's own, so it is read as llama.cpp; `--chat` and
/// `--cli` run no server.
pub fn is_llamafile(cmdline: &str) -> bool {
    let toks = tokens(cmdline);
    let Some(first) = toks.first() else {
        return false;
    };
    let b = base(first);
    (b == "llamafile" || b.ends_with(".llamafile"))
        && !has_subcommand(&toks, &["--chat", "--cli", "--help", "--version"])
}

/// The engine name for a process these tests recognise.
pub fn engine_name(cmdline: &str) -> Option<&'static str> {
    if let Some(e) = sonar_engine(cmdline) {
        Some(e)
    } else if is_lmdeploy(cmdline) {
        Some("lmdeploy")
    } else if is_trtllm(cmdline) {
        Some("trtllm")
    } else if is_mistralrs(cmdline) {
        Some("mistralrs")
    } else if tgi_role(cmdline).is_some() {
        Some("tgi")
    } else if is_mlx_lm(cmdline) {
        Some("mlx_lm")
    } else if is_llamafile(cmdline) {
        Some("llama.cpp")
    } else {
        None
    }
}

/// The port each engine listens on when its command line names none.
pub fn default_port(engine: &str) -> Option<u16> {
    Some(match engine {
        "koboldcpp" => crate::koboldcpp::DEFAULT_PORT,
        "sonar" | "aphrodite" => 2242,
        "lmdeploy" => 23333,
        "trtllm" => 8000,
        "mistralrs" => 1234,
        "tgi" => 3000,
        "mlx_lm" => 8080,
        _ => return None,
    })
}

/// The model a server names positionally: the first bare token after the
/// subcommand (`lmdeploy serve api_server MODEL`, `trtllm-serve MODEL`),
/// skipping flags and the values of the flags that take one.
pub fn positional_model(cmdline: &str, after: &[&str]) -> Option<String> {
    let toks = tokens(cmdline);
    let start = toks
        .iter()
        .rposition(|t| after.contains(&base(t).as_str()))?
        + 1;
    let mut i = start;
    while i < toks.len() {
        let t = toks[i];
        if t.starts_with('-') {
            // `--flag value` unless the flag carries its value or is a switch
            // followed by another flag.
            if !t.contains('=') && toks.get(i + 1).is_some_and(|n| !n.starts_with('-')) {
                // The value of the first flag is not the model; a positional
                // model normally comes straight after the subcommand.
                return None;
            }
            i += 1;
            continue;
        }
        return Some(t.to_string());
    }
    None
}

/// Display name for a model reference: a repo id or path's last part.
pub fn model_display_name(reference: &str) -> String {
    let trimmed = reference.trim_end_matches(['/', '\\']);
    Path::new(trimmed)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sonar_and_aphrodite() {
        assert_eq!(
            sonar_engine("/venv/bin/sonar serve Qwen/Qwen3-8B --port 2242"),
            Some("sonar")
        );
        assert_eq!(
            sonar_engine("python3 /venv/bin/aphrodite run m"),
            Some("aphrodite")
        );
        assert_eq!(
            sonar_engine("python -m aphrodite.endpoints.openai.api_server --model m"),
            Some("aphrodite")
        );
        assert_eq!(
            sonar_engine("python -m sonar.entrypoints.openai.api_server --model m"),
            Some("sonar")
        );
        // SonarQube's scanner and a bare `sonar --help` are not servers.
        assert_eq!(
            sonar_engine("/opt/sonar-scanner/bin/sonar-scanner -X"),
            None
        );
        assert_eq!(sonar_engine("sonar --help"), None);
        assert!(is_vllm_family_worker("SONAR::EngineCore"));
        assert!(!is_vllm_family_worker("sonar"));
    }

    #[test]
    fn lmdeploy_trtllm_mistralrs() {
        assert!(is_lmdeploy(
            "lmdeploy serve api_server internlm/internlm3-8b --server-port 23333"
        ));
        assert!(is_lmdeploy(
            "python3 -m lmdeploy serve api_server /models/q"
        ));
        assert!(!is_lmdeploy("lmdeploy serve gradio /models/q"));
        assert!(!is_lmdeploy("lmdeploy chat /models/q"));
        assert!(is_trtllm(
            "/usr/local/bin/trtllm-serve nvidia/Llama-3.1-8B --port 8001"
        ));
        assert!(is_trtllm("trtllm-serve serve /m --backend pytorch"));
        assert!(!is_trtllm("trtllm-serve disaggregated -c cfg.yaml"));
        assert!(is_mistralrs("mistralrs serve -m Qwen/Qwen3-4B -p 1234"));
        assert!(!is_mistralrs("mistralrs run -m Qwen/Qwen3-4B"));
        assert!(is_mistralrs("./mistralrs-server --port 1234 plain -m m"));
        assert!(!is_mistralrs("./mistralrs-server -i plain -m m"));
    }

    #[test]
    fn tgi_mlx_llamafile() {
        assert_eq!(
            tgi_role("text-generation-launcher --model-id m --port 8080"),
            Some(TgiRole::Launcher)
        );
        assert_eq!(
            tgi_role("/usr/local/bin/text-generation-router --port 80"),
            Some(TgiRole::Router)
        );
        assert_eq!(
            tgi_role("/opt/conda/bin/python3.11 /opt/conda/bin/text-generation-server serve m"),
            Some(TgiRole::Shard)
        );
        assert_eq!(tgi_role("text-generation-benchmark"), None);
        assert!(is_mlx_lm(
            "python -m mlx_lm.server --model mlx-community/Qwen3-4B-4bit"
        ));
        assert!(is_mlx_lm("/venv/bin/mlx_lm.server --model m"));
        assert!(is_mlx_lm("mlx_lm server --model m"));
        assert!(!is_mlx_lm("mlx_lm generate --model m"));
        assert!(is_llamafile("./Qwen3-8B.llamafile --server --port 8081"));
        assert!(is_llamafile("/usr/local/bin/llamafile -m m.gguf"));
        assert!(!is_llamafile("./Qwen3-8B.llamafile --cli -p hi"));
        assert_eq!(engine_name("./m.llamafile --server"), Some("llama.cpp"));
    }

    #[test]
    fn positionals() {
        assert_eq!(
            positional_model(
                "lmdeploy serve api_server /models/q --server-port 1",
                &["api_server"]
            ),
            Some("/models/q".to_string())
        );
        assert_eq!(
            positional_model(
                "trtllm-serve serve nvidia/m --port 1",
                &["serve", "trtllm-serve"]
            ),
            Some("nvidia/m".to_string())
        );
        assert_eq!(
            positional_model("/usr/bin/trtllm-serve nvidia/m", &["serve", "trtllm-serve"]),
            Some("nvidia/m".to_string())
        );
        assert_eq!(
            positional_model("lmdeploy serve api_server --tp 2", &["api_server"]),
            None
        );
        assert_eq!(model_display_name("Qwen/Qwen3-8B/"), "Qwen3-8B");
    }
}
