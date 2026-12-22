use std::path::{Path, PathBuf};

use crate::gguf::{self, GgufInfo};
use crate::offload::{self, Offload};
use crate::vision::{self, Place, Vision};

/// Information about a detected running LLM process
#[derive(Debug, Clone)]
pub struct DetectedModel {
    pub name: String,
    pub path: Option<PathBuf>,
    pub pid: u32,
    #[allow(dead_code)]
    pub process_name: String,
    pub engine: String,
    pub gpu_indices: Vec<u32>,
    pub mem_used_mb: u64,
    /// Address the pollers dial. A wildcard bind (`0.0.0.0`, `::`) stays
    /// on loopback, which can still reach it. A specific `--host` is kept,
    /// because `127.0.0.1` then refuses the connection.
    pub host: String,
    pub port: Option<u16>,
    pub ctx_max: Option<usize>,
    pub spec_type: Option<String>,
    #[allow(dead_code)]
    pub n_gpu_layers: Option<u32>,
    pub tensor_split: Vec<f32>,
    pub cmdline: String,
    pub gguf: Option<GgufInfo>,
    /// Weight byte layout from the tensor table (for bandwidth estimates).
    pub tensors: Option<gguf::TensorSummary>,
    /// Where llama.cpp's `-ot` / `--cpu-moe` / `--n-cpu-moe` rules put the
    /// tensors; `None` when the server was started without any.
    pub offload: Option<Offload>,
    /// Vision encoder, when the server has (or may have) one.
    pub vision: Option<Vision>,
    /// Bearer key the server names outside `cmdline`: the `api_key` in
    /// Strata's `--config` JSON, or the key of the process an `--endpoint`
    /// probe was merged with (its own cmdline is synthetic).
    pub api_key: Option<String>,
}

impl std::fmt::Display for DetectedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gpus = if self.gpu_indices.is_empty() {
            "?".into()
        } else {
            self.gpu_indices
                .iter()
                .map(|g| g.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        if self.pid == 0 {
            if let Some(port) = self.port {
                write!(
                    f,
                    "{} (:{port} · {} · GPU {gpus} · {} MB)",
                    self.name, self.engine, self.mem_used_mb
                )
            } else {
                write!(
                    f,
                    "{} ({} · GPU {gpus} · {} MB)",
                    self.name, self.engine, self.mem_used_mb
                )
            }
        } else {
            write!(
                f,
                "{} (PID {} · {} · GPU {gpus} · {} MB)",
                self.name, self.pid, self.engine, self.mem_used_mb
            )
        }
    }
}

impl DetectedModel {
    /// Stable identity for routing poller samples back to a slot.
    pub fn key(&self) -> u32 {
        if self.pid != 0 {
            self.pid
        } else if let Some(port) = self.port {
            (port as u32) | 0x8000_0000
        } else {
            0
        }
    }

    /// Short label for compact multi-model panels: the alias or file stem,
    /// trimmed of the quant/size noise that makes every name look the same.
    pub fn short_name(&self) -> String {
        let n = self.name.trim();
        let n = n.strip_prefix("models--").unwrap_or(n);
        let n = n.split('/').next_back().unwrap_or(n);
        // Drop a trailing quant tag so "Qwen3-8B-UD-Q4_K_XL" reads "Qwen3-8B".
        let mut parts: Vec<&str> = n.split('-').collect();
        while parts.len() > 1 {
            let last = parts[parts.len() - 1].to_ascii_uppercase();
            let quantish = last.starts_with('Q') && last.chars().any(|c| c.is_ascii_digit());
            if quantish
                || matches!(
                    last.as_str(),
                    "UD" | "GGUF" | "K" | "XL" | "M" | "S" | "L" | "0" | "1"
                )
            {
                parts.pop();
            } else {
                break;
            }
        }
        parts.join("-")
    }

    /// Whether this looks like a bare daemon with nothing loaded.
    fn is_idle_daemon(&self) -> bool {
        self.mem_used_mb == 0 && self.path.is_none() && self.gguf.is_none()
    }

    /// The engine as the panels name it: a llama-server that Ollama started
    /// is Ollama to whoever runs it, though it is polled as llama.cpp, and a
    /// llamafile is a llamafile.
    pub fn engine_label(&self) -> &str {
        if self.engine == "llama.cpp" && crate::ollama::is_runner(self) {
            "ollama"
        } else if self.engine == "llama.cpp" && crate::engines::is_llamafile(&self.cmdline) {
            "llamafile"
        } else {
            &self.engine
        }
    }

    pub fn n_layers(&self) -> usize {
        self.gguf.as_ref().map(|g| g.n_layers).unwrap_or(0)
    }

    pub fn n_heads(&self) -> usize {
        self.gguf.as_ref().map(|g| g.n_heads).unwrap_or(0)
    }

    pub fn n_experts(&self) -> usize {
        self.gguf.as_ref().map(|g| g.n_experts).unwrap_or(0)
    }

    pub fn n_experts_used(&self) -> usize {
        self.gguf.as_ref().map(|g| g.n_experts_used).unwrap_or(0)
    }
}

/// Populate model identity and tensor metadata after a model path is learned
/// from somewhere other than the process command line (for example llama.cpp
/// `/props` when the server was launched with `-hf`, or Basalt's `/props`
/// naming a `.basalt` pack).
pub fn load_gguf_metadata(model: &mut DetectedModel, path: PathBuf) {
    let path = resolve_model_path(model.pid, &path, &model.name);
    model.path = Some(path.clone());
    // An Ollama blob is a GGUF under its content hash, with no extension.
    // A `.basalt` pack is BASALTMF: its `meta` section carries the same
    // architecture key-values a GGUF header would.
    let ext = path.extension().and_then(|e| e.to_str());
    if ext != Some("gguf") && ext != Some("basalt") && !crate::ollama::is_blob(&path) {
        return;
    }
    let info = if ext == Some("basalt") {
        gguf::read_basalt_meta(&path)
    } else {
        gguf::read_info(&path)
    };
    if let Ok(info) = info {
        if model.name.starts_with('[') || model.name == "llama-server" || model.name.is_empty() {
            model.name = info.name.clone();
        }
        model.gguf = Some(info);
        // The tensor table is a GGUF concept; a BASALTMF pack's sections are
        // not tensors, so only GGUF-shaped files get one.
        if ext != Some("basalt") {
            match gguf::read_tensor_table(&path) {
                Ok(table) => {
                    model.offload = offload_for(model, &table);
                    model.tensors = Some(gguf::summarize_tensors(&table));
                }
                Err(_) => model.tensors = None,
            }
        }
    }
}

/// llama.cpp's buffer-type overrides applied to the tensor table.
fn offload_for(m: &DetectedModel, table: &[(String, u64)]) -> Option<Offload> {
    if m.engine != "llama.cpp" {
        return None;
    }
    let env = vision::read_environ(m.pid);
    let rules = offload::parse_rules(&m.cmdline, &env);
    if rules.is_empty() {
        return None;
    }
    // A process on one card can only have pinned tensors to that card.
    let single = (m.gpu_indices.len() == 1).then(|| m.gpu_indices[0]);
    // The CUDA probe is a child process; run it once, and only if a rule
    // names a CUDA device.
    let mut cuda: Option<Option<Vec<Option<u32>>>> = None;
    Some(offload::place(
        table,
        &rules,
        m.n_experts(),
        m.n_experts_used(),
        |family, ordinal| {
            if family == "CUDA" {
                let map = cuda.get_or_insert_with(|| vision::cuda_host_indices(&env));
                if let Some(g) = map
                    .as_ref()
                    .and_then(|v| v.get(ordinal as usize).copied().flatten())
                {
                    return Some(g);
                }
            }
            single
        },
    ))
}

/// The vision encoder a detected server has (or may have) loaded, from its
/// arguments, environment and weights config.
fn detect_vision(m: &DetectedModel) -> Option<Vision> {
    match m.engine.as_str() {
        "llama.cpp" => {
            let env = vision::read_environ(m.pid);
            let args = vision::parse_mmproj_args(&m.cmdline, &env);
            if args.loaded == Some(false) {
                return None;
            }
            Some(Vision {
                loaded: args.loaded,
                place: vision::llama_place(&args, m.pid, &env, &m.gpu_indices),
            })
        }
        "vllm" | "sglang" => {
            let dir = m.path.as_ref().filter(|p| p.is_dir())?;
            let txt = std::fs::read_to_string(dir.join("config.json")).ok()?;
            let v: serde_json::Value = serde_json::from_str(&txt).ok()?;
            // vLLM skips the encoder entirely in language-model-only mode.
            let text_only = m
                .cmdline
                .split_whitespace()
                .any(|t| t == "--language-model-only");
            (vision::hf_config_has_vision(&v) && !text_only).then(|| Vision {
                loaded: Some(true),
                // Sharded (or replicated) over the same cards as the model.
                place: Place::Gpus(m.gpu_indices.clone()),
            })
        }
        "nemochonk" => m.vision.clone(),
        _ => None,
    }
}

/// Settle the vision encoder from llama.cpp `/props` `modalities.vision`,
/// which reports what the server actually loaded.
pub fn apply_props_vision(model: &mut DetectedModel, loaded: bool) {
    if !loaded {
        model.vision = None;
        return;
    }
    if let Some(v) = &mut model.vision {
        v.loaded = Some(true);
        return;
    }
    // Found by port only: no command line or environment to place it by.
    let place = if model.pid == 0 {
        Place::Unknown
    } else {
        let env = vision::read_environ(model.pid);
        let args = vision::parse_mmproj_args(&model.cmdline, &env);
        vision::llama_place(&args, model.pid, &env, &model.gpu_indices)
    };
    model.vision = Some(Vision {
        loaded: Some(true),
        place,
    });
}

/// Undo the escapes mountinfo applies to mount points/roots
/// (\040 space, \011 tab, \013 newline).
fn unescape_mount(s: &str) -> String {
    s.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\013", "\n")
}

/// A containerized server reports its model path in its own mount
/// namespace (e.g. `/model`); that path doesn't exist on the host, so file
/// sizes and GGUF metadata would read nothing. Re-anchor it through
/// /proc/<pid>/mountinfo: mount device numbers are global (one kernel), so
/// the device of the mount containing the path identifies the host-side
/// mount, whose mount point is the host prefix.
fn resolve_container_path(pid: u32, path: &Path) -> Option<PathBuf> {
    let target = path.to_string_lossy().to_string();
    let info = std::fs::read_to_string(format!("/proc/{pid}/mountinfo")).ok()?;

    // The deepest mount in the process's table whose mount point is a
    // prefix of the target path.
    let mut best: Option<(String, String, String)> = None;
    for line in info.lines() {
        let f: Vec<&str> = line.splitn(6, ' ').collect();
        if f.len() < 6 {
            continue;
        }
        let mp = unescape_mount(f[4]);
        if target.starts_with(&mp)
            && best
                .as_ref()
                .map_or(true, |(_, _, bmp)| mp.len() > bmp.len())
        {
            best = Some((f[2].to_string(), unescape_mount(f[3]), mp));
        }
    }
    let (dev, root, mp) = best?;

    // Find that device in our own table: its mount point is the host
    // prefix of the mount root.
    let self_info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let mut host_prefix: Option<String> = None;
    for line in self_info.lines() {
        let f: Vec<&str> = line.splitn(6, ' ').collect();
        if f.len() >= 6 && f[2] == dev {
            let hmp = unescape_mount(f[4]);
            if host_prefix.as_ref().map_or(true, |p| hmp.len() > p.len()) {
                host_prefix = Some(hmp);
            }
        }
    }
    let host_prefix = host_prefix?;

    let suffix = target.strip_prefix(&mp).unwrap_or("");
    let host = format!("{host_prefix}{root}{suffix}");
    let host = host.trim_end_matches('/');
    let p = if host.is_empty() {
        PathBuf::from("/")
    } else {
        PathBuf::from(host)
    };
    // Only trust a re-anchored path that actually resolves on the host.
    p.exists().then_some(p)
}

/// Architecture fields from a HuggingFace-style `config.json`. Looks
/// under `text_config` when present (nested Qwen/Llama configs). Fills
/// the same struct as the GGUF header so the layers and experts panels
/// work for vLLM and SGLang safetensors dirs.
fn hf_config_info(dir: &Path) -> Option<GgufInfo> {
    let txt = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&txt).ok()?;
    let root = v.get("text_config").unwrap_or(&v);
    let usize_at =
        |obj: &serde_json::Value, k: &str| obj.get(k).and_then(|x| x.as_u64()).map(|n| n as usize);
    let pick = |k: &str| usize_at(root, k).or_else(|| usize_at(&v, k));
    let n_layers = pick("num_hidden_layers").unwrap_or(0);
    let n_heads = pick("num_attention_heads").unwrap_or(0);
    let n_kv_heads = pick("num_key_value_heads").unwrap_or(n_heads);
    let n_experts = pick("num_experts")
        .or_else(|| pick("num_local_experts"))
        .or_else(|| pick("n_routed_experts"))
        .unwrap_or(0);
    let layer_loop = root.get("loop_config").and_then(|l| {
        let lp = crate::gguf::LayerLoop {
            start: usize_at(l, "core_start")?,
            end: usize_at(l, "core_end")?,
            passes: usize_at(l, "num_passes")?,
        };
        (lp.passes > 1 && lp.end > lp.start).then_some(lp)
    });
    let n_experts_used = pick("num_experts_per_tok").unwrap_or(0);
    let ctx_train = pick("max_position_embeddings").unwrap_or(0);
    let n_embd = pick("hidden_size").unwrap_or(0);
    let architecture = root
        .get("model_type")
        .or_else(|| v.get("model_type"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if n_layers == 0 && ctx_train == 0 && n_heads == 0 {
        return None;
    }
    Some(GgufInfo {
        name,
        architecture,
        n_layers,
        n_heads,
        n_kv_heads,
        n_experts,
        n_experts_used,
        ctx_train,
        n_embd,
        n_mtp: 0,
        engram: None,
        quant: config_quant(&v),
        layer_loop,
    })
}

/// A Strata-native model file (`Model-SQ-15.strata`) has no header this
/// reads; the checkpoint's `config.json` sits beside it, and the quant tag is
/// what the file name adds to the folder's name (`SQ-15`).
fn strata_native_info(file: &Path) -> Option<GgufInfo> {
    let dir = file.parent()?;
    let mut info = hf_config_info(dir)?;
    let stem = file.file_stem()?.to_string_lossy();
    if let Some(tag) = stem
        .strip_prefix(info.name.as_str())
        .map(|t| t.trim_start_matches(['-', '_', '.']))
        .filter(|t| !t.is_empty())
    {
        info.quant = Some(tag.to_string());
    }
    Some(info)
}

/// MLX writes `quantization: {bits, mode}` (mode `affine`, or a format such
/// as `mxfp4`); Transformers writes `quantization_config.quant_method`.
fn config_quant(v: &serde_json::Value) -> Option<String> {
    if let Some(q) = v.get("quantization").filter(|q| q.is_object()) {
        let mode = q.get("mode").and_then(|m| m.as_str()).unwrap_or("affine");
        return match q.get("bits").and_then(|b| b.as_u64()) {
            Some(bits) if mode == "affine" => Some(format!("{bits}-bit")),
            _ => Some(mode.to_uppercase()),
        };
    }
    v.get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .map(str::to_uppercase)
}

/// Whether a process that `looks_like_llm` flagged as vLLM is actually a
/// vLLM helper rather than the server itself. The main process forks
/// named workers (`VLLM::EngineCore`, `VLLM::Worker_TPn`) that inherit
/// the parent's command line via fork -- so they too "contain vllm" and
/// carry a `--port` -- and a `docker run` client or wrapper script that
/// mentions vllm in its arguments is not a server at all. Only the bare
/// `vllm` main process can legitimately omit `--port` (vLLM's default is
/// 8000).
fn is_vllm_phantom(process_name: &str, cmdline: &str) -> bool {
    if process_name.starts_with("VLLM::") || process_name.starts_with("docker") {
        return true;
    }
    // A container entrypoint often launches vLLM through an interpreter
    // (`python3 /opt/venv/bin/vllm serve …`), so argv0 is `python3` and the
    // tokens contain no `vllm.entrypoints`; the comm still names the server.
    if Path::new(process_name)
        .file_name()
        .is_some_and(|f| f.to_string_lossy().eq_ignore_ascii_case("vllm"))
    {
        return false;
    }
    // The real server is the `vllm` launcher or the python module form,
    // whatever its comm says (python3, pt_main_thread, or a full
    // executable path on the nvidia-smi side). Wrapper scripts and
    // clients merely mention vllm somewhere in their arguments.
    let argv0_is_vllm = cmdline
        .split_whitespace()
        .next()
        .map(|t| Path::new(t).file_name().is_some_and(|f| f == "vllm"))
        .unwrap_or(false);
    !(argv0_is_vllm || cmdline.contains("vllm.entrypoints"))
}

/// A process that inherits a server's command line but serves nothing:
/// Sonar's named workers (`SONAR::EngineCore`), as vLLM's are, and a `docker`
/// client that names the engine.
fn is_helper_process(process_name: &str, cmdline: &str) -> bool {
    crate::engines::sonar_engine(cmdline).is_some()
        && (crate::engines::is_vllm_family_worker(process_name)
            || process_name.starts_with("docker"))
}

/// The host port of a containerised Python server, for the engines whose
/// images publish an internal port (vLLM and SGLang are resolved above).
/// TGI's image sets `PORT` rather than passing `--port`.
fn container_port(pid: u32, parsed: &ParsedCmd, cmdline: &str) -> Option<u16> {
    let Some(default) = crate::engines::default_port(&parsed.engine) else {
        return parsed.port;
    };
    if parsed.engine == "koboldcpp" || parsed.engine == "mlx_lm" {
        return parsed.port;
    }
    let named = cmdline
        .split_whitespace()
        .any(|t| matches!(t.split('=').next(), Some("--port" | "--server-port" | "-p")));
    let mut port = parsed.port;
    if parsed.engine == "tgi" && !named {
        if let Some(p) = crate::vision::read_environ(pid)
            .get("PORT")
            .and_then(|p| p.parse().ok())
        {
            port = Some(p);
        }
    }
    resolve_container_host_port(pid, port, port.unwrap_or(default))
}

/// What only the running process can tell about a KoboldCpp launch: a
/// `.kcpps` named relative to its directory, and the key it reads from
/// `KCPP_PASSWORD` when `--password` is not given.
fn apply_kobold_process(m: &mut DetectedModel) {
    let launch = kobold_launch(m);
    if m.path.is_none() {
        if let Some(model) = &launch.model {
            m.name = model
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            m.path = Some(model.clone());
        }
    }
    let named_port = m
        .cmdline
        .split_whitespace()
        .any(|t| t == "--port" || t.starts_with("--port="));
    if !named_port {
        if let Some(port) = launch.port {
            m.port = Some(port);
        }
    }
    if m.ctx_max.is_none() {
        m.ctx_max = launch.ctx;
    }
    if m.tensor_split.is_empty() {
        m.tensor_split = launch.tensor_split.clone();
    }
    if m.api_key.is_none() {
        m.api_key = launch.password.clone().or_else(|| {
            crate::vision::read_environ(m.pid)
                .get("KCPP_PASSWORD")
                .filter(|k| !k.is_empty())
                .cloned()
        });
    }
    if launch.draft_depth.is_some() {
        m.spec_type = Some("draft".into());
    }
}

/// A detected KoboldCpp server's launch, its `.kcpps` read from the
/// server's own directory.
pub fn kobold_launch(m: &DetectedModel) -> crate::koboldcpp::Launch {
    let cwd = (m.pid != 0).then(|| process_cwd(m.pid)).flatten();
    crate::koboldcpp::launch(&m.cmdline, cwd.as_deref())
}

/// SGLang forks `sglang::scheduler` (holds the GPU memory) and
/// `sglang::detokenizer`. Only the launcher process serves HTTP, so
/// workers are folded into their parent rather than listed as models.
fn is_sglang_worker(process_name: &str) -> bool {
    let base = Path::new(process_name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| process_name.to_string());
    base.starts_with("sglang::")
}

#[allow(dead_code)]
fn ppid_from_stat(txt: &str) -> Option<u32> {
    let rest = txt.rsplit_once(')')?.1;
    rest.split_whitespace().nth(1)?.parse().ok()
}

#[cfg(target_os = "linux")]
fn parent_pid(pid: u32) -> Option<u32> {
    let txt = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    ppid_from_stat(&txt)
}

#[cfg(not(target_os = "linux"))]
fn parent_pid(_pid: u32) -> Option<u32> {
    None
}

/// Native `strata --serve` under the Python HTTP front end is the engine
/// child: fold its GPU memory onto the parent and do not list it. A
/// standalone native run (timeout wrapping `strata-q36 --native …`, or
/// `--serve` whose parent is not `server.py`) is the model itself. When
/// the parent cannot be read, keep the old behaviour and hide the child.
fn fold_away_strata_engine(pid: u32, process_name: &str, cmdline: &str) -> bool {
    if !crate::strata::is_engine(process_name, cmdline) {
        return false;
    }
    // A wrapper script between them (`strata-inkling` split builds start
    // both halves from one `bash` launcher) makes the server a grandparent.
    let Some(mut p) = parent_pid(pid) else {
        return true;
    };
    for _ in 0..4 {
        if crate::strata::is_server(&read_cmdline(p).unwrap_or_default()) {
            return true;
        }
        match parent_pid(p) {
            Some(q) if q > 1 => p = q,
            _ => break,
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn process_cwd(pid: u32) -> Option<PathBuf> {
    std::fs::read_link(format!("/proc/{pid}/cwd")).ok()
}

#[cfg(not(target_os = "linux"))]
fn process_cwd(pid: u32) -> Option<PathBuf> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
    let pid = Pid::from_u32(pid);
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_cwd(UpdateKind::Always),
    );
    sys.process(pid)
        .and_then(|p| p.cwd().map(Path::to_path_buf))
}

/// A vLLM server in a Docker container reports its container-internal
/// port (`--port 8000` inside), but from the host it is reachable at the
/// published port (docker-proxy, e.g. `8003:8000`). This dashboard runs
/// in the host namespaces, so polling the container port would hit a
/// different service (or nothing). Re-anchor: if the server lives in a
/// different network namespace than we do, find the docker-proxy -- which
/// runs in our netns and carries `-container-ip` / `-host-port` in its
/// argv -- whose container IP appears in the server's namespace, and use
/// its host port. Without CAP_SYS_PTRACE the other namespace's tables are
/// unreadable; fall back to the command-line port in that case.
fn resolve_vllm_host_port(pid: u32, cmdline_port: Option<u16>) -> Option<u16> {
    resolve_container_host_port(pid, cmdline_port, 8000)
}

/// A containerized server reports its container-internal port, but from
/// the host it is reachable at the published port (docker-proxy). Re-anchor
/// when the process lives in a different network namespace.
fn resolve_container_host_port(
    pid: u32,
    cmdline_port: Option<u16>,
    default_port: u16,
) -> Option<u16> {
    let own = match std::fs::read_link("/proc/self/ns/net") {
        Ok(p) => p.to_string_lossy().into_owned(),
        Err(_) => return cmdline_port,
    };
    let server = match std::fs::read_link(format!("/proc/{pid}/ns/net")) {
        Ok(p) => p.to_string_lossy().into_owned(),
        // Same namespace as us (or unreadable): the command-line port is
        // already a host port.
        Err(_) => return cmdline_port,
    };
    if server == own {
        return cmdline_port.or(Some(default_port));
    }
    let ips = netns_ipv4s(pid)?;
    if ips.is_empty() {
        return cmdline_port;
    }
    let dir = std::fs::read_dir("/proc").ok()?;
    for ent in dir.flatten() {
        let proxy_pid: u32 = match ent.file_name().to_string_lossy().parse() {
            Ok(p) => p,
            Err(_) => continue,
        };
        let comm = match std::fs::read_to_string(format!("/proc/{proxy_pid}/comm")) {
            Ok(c) => c.trim().to_string(),
            Err(_) => continue,
        };
        if comm != "docker-proxy" {
            continue;
        }
        let args: Vec<String> = match std::fs::read(format!("/proc/{proxy_pid}/cmdline")) {
            Ok(raw) if !raw.is_empty() => raw
                .split(|b| *b == 0)
                .filter(|p| !p.is_empty())
                .map(|p| String::from_utf8_lossy(p).into_owned())
                .collect(),
            _ => continue,
        };
        let mut container_ip: Option<String> = None;
        let mut container_port: Option<u16> = None;
        let mut host_port: Option<u16> = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-container-ip" => {
                    if let Some(v) = args.get(i + 1) {
                        container_ip = Some(v.clone());
                        i += 1;
                    }
                }
                "-container-port" => {
                    if let Some(v) = args.get(i + 1) {
                        container_port = v.parse().ok();
                        i += 1;
                    }
                }
                "-host-port" => {
                    if let Some(v) = args.get(i + 1) {
                        host_port = v.parse().ok();
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        // A container can publish several ports (one docker-proxy each,
        // all sharing the container IP); only the mapping whose container
        // side is the server's own port is ours.
        if let (Some(ip), Some(port)) = (&container_ip, host_port) {
            if ips.iter().any(|x| x == ip)
                && container_port == Some(cmdline_port.unwrap_or(default_port))
            {
                return Some(port);
            }
        }
    }
    cmdline_port
}

/// The IPv4 addresses bound inside a process's network namespace, read
/// from its routing table (the `Local:` section of /proc/<pid>/net/
/// fib_trie).
fn netns_ipv4s(pid: u32) -> Option<Vec<String>> {
    let data = std::fs::read_to_string(format!("/proc/{pid}/net/fib_trie")).ok()?;
    Some(fib_local_ips(&data))
}

/// Parse the bound IPv4 addresses out of a fib_trie dump. Section
/// headers ("Local:", "Broadcast:", ...) sit at column 0; every other
/// line is indented. Under "Local:" each address is a two-line entry:
/// the bare address below a tree of `|`/`-`/`+` glyphs, then a line
/// starting with `/prefix` ("  /32 host LOCAL").
fn fib_local_ips(text: &str) -> Vec<String> {
    let mut section = "";
    let mut ips: Vec<String> = Vec::new();
    for line in text.lines() {
        if !line.starts_with(' ') && line.ends_with(':') {
            section = line;
            continue;
        }
        if section != "Local:" {
            continue;
        }
        // Drop the trie's tree glyphs; leaf lines then start with the
        // bare address, while subnet headers ("0.0.0.0/0 3 0 5") and the
        // "/32 host LOCAL" continuation lines fail the IPv4 check.
        let rest = line.trim_start_matches(|c: char| !c.is_ascii_alphanumeric());
        if rest.is_empty() {
            continue;
        }
        let first = rest.split(' ').next().unwrap_or("");
        if is_ipv4(first) {
            ips.push(first.to_string());
        }
    }
    ips
}

fn is_ipv4(s: &str) -> bool {
    let parts: Vec<&str> = s.split('.').collect();
    parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// Scan GPU compute apps + process cmdlines for inference servers.
/// Every server found is returned, best first; the caller decides how many
/// to monitor.
pub fn detect_models() -> Vec<DetectedModel> {
    let mut gpu_procs = nvidia_compute_apps();
    if gpu_procs.is_empty() {
        gpu_procs = amd_compute_apps();
    }
    let mut by_pid: std::collections::HashMap<u32, DetectedModel> =
        std::collections::HashMap::new();
    // SGLang workers and Strata's native engine hold the GPU memory; fold it
    // onto the PID that serves HTTP.
    let mut worker_gpu: std::collections::HashMap<u32, (u64, Vec<u32>)> =
        std::collections::HashMap::new();
    // Maya's vision helper, by the server that runs it: where the encoder is.
    let mut helper_place: std::collections::HashMap<u32, vision::Place> =
        std::collections::HashMap::new();
    // A Strata engine split across processes: each half's card and split
    // point, by the engine's parent.
    let mut split_halves: std::collections::HashMap<u32, Vec<(crate::strata::SplitHalf, u32)>> =
        std::collections::HashMap::new();
    let have_gpu_list = !gpu_procs.is_empty();

    for app in gpu_procs {
        let cmdline = read_cmdline(app.pid).unwrap_or_else(|| app.process_name.clone());
        let helper = crate::strata::is_helper(&app.process_name, &cmdline);
        let fold_engine = fold_away_strata_engine(app.pid, &app.process_name, &cmdline)
            || crate::engines::tgi_role(&cmdline) == Some(crate::engines::TgiRole::Shard);
        if is_sglang_worker(&app.process_name) || fold_engine || helper {
            if let Some(ppid) = parent_pid(app.pid) {
                let e = worker_gpu.entry(ppid).or_insert((0, Vec::new()));
                e.0 = e.0.saturating_add(app.mem_used_mb);
                if !e.1.contains(&app.gpu_index) {
                    e.1.push(app.gpu_index);
                }
                if let Some(half) = crate::strata::split_half(&cmdline) {
                    split_halves
                        .entry(ppid)
                        .or_default()
                        .push((half, app.gpu_index));
                }
                if helper {
                    helper_place.insert(
                        ppid,
                        vision::Place::Gpu {
                            device: None,
                            gpu: Some(app.gpu_index),
                        },
                    );
                }
            }
            continue;
        }
        if !looks_like_llm(&app.process_name, &cmdline) || is_self(app.pid, &cmdline) {
            continue;
        }
        let mut parsed = parse_cmdline(&app.process_name, &cmdline);
        if parsed.engine == "vllm" && is_vllm_phantom(&app.process_name, &cmdline) {
            continue;
        }
        if is_helper_process(&app.process_name, &cmdline) {
            continue;
        }
        if parsed.engine == "vllm" {
            parsed.port = resolve_vllm_host_port(app.pid, parsed.port);
        }
        if parsed.engine == "sglang" {
            parsed.port = resolve_container_host_port(app.pid, parsed.port, 30000);
        }
        parsed.port = container_port(app.pid, &parsed, &cmdline);
        let entry = by_pid.entry(app.pid).or_insert_with(|| DetectedModel {
            name: parsed.name.clone(),
            path: parsed.path.clone(),
            pid: app.pid,
            process_name: app.process_name.clone(),
            engine: parsed.engine.clone(),
            gpu_indices: Vec::new(),
            mem_used_mb: 0,
            host: parsed.host.clone(),
            port: parsed.port,
            ctx_max: parsed.ctx_max,
            spec_type: parsed.spec_type.clone(),
            n_gpu_layers: parsed.n_gpu_layers,
            tensor_split: parsed.tensor_split.clone(),
            cmdline: cmdline.clone(),
            gguf: None,
            tensors: None,
            offload: None,
            vision: None,
            api_key: None,
        });
        if !entry.gpu_indices.contains(&app.gpu_index) {
            entry.gpu_indices.push(app.gpu_index);
        }
        entry.mem_used_mb = entry.mem_used_mb.saturating_add(app.mem_used_mb);
    }

    // /proc scan for engines that might not appear in nvidia-smi
    for (pid, name, cmdline) in walk_proc_llms() {
        if by_pid.contains_key(&pid) {
            continue;
        }
        let mut parsed = parse_cmdline(&name, &cmdline);
        // vLLM forks named helpers (`VLLM::EngineCore`,
        // `VLLM::Worker_TPn`) that inherit the parent command line, and
        // `docker run` clients and wrapper scripts carry "vllm" in their
        // arguments; none of them serves an API. Drop them so the model
        // list is not full of duplicates of the real server.
        if parsed.engine == "vllm" && is_vllm_phantom(&name, &cmdline) {
            continue;
        }
        if is_sglang_worker(&name) {
            continue;
        }
        // TGI's shards hold the weights for the launcher; its router serves
        // the launcher's port. Neither is a second model.
        if is_helper_process(&name, &cmdline)
            || crate::engines::tgi_role(&cmdline)
                .is_some_and(|r| r != crate::engines::TgiRole::Launcher)
        {
            continue;
        }
        if crate::strata::is_helper(&name, &cmdline) {
            // Not on the driver's list of GPU processes: on the CPU, unless
            // there was no list to be on.
            if let Some(ppid) = parent_pid(pid) {
                helper_place.entry(ppid).or_insert(if have_gpu_list {
                    vision::Place::Cpu
                } else {
                    vision::Place::Unknown
                });
            }
            continue;
        }
        // Native `strata --serve` under the Python HTTP front end is the
        // engine child, not a second model. A standalone native run
        // (`strata-q36 --native … --tokens`, or `--serve` with no Python
        // parent) is the model itself.
        if fold_away_strata_engine(pid, &name, &cmdline) {
            continue;
        }
        // A vLLM server in a container reports its internal port;
        // re-anchor to the port published on the host.
        if parsed.engine == "vllm" {
            parsed.port = resolve_vllm_host_port(pid, parsed.port);
        }
        if parsed.engine == "sglang" {
            parsed.port = resolve_container_host_port(pid, parsed.port, 30000);
        }
        parsed.port = container_port(pid, &parsed, &cmdline);
        by_pid.insert(
            pid,
            DetectedModel {
                name: parsed.name,
                path: parsed.path,
                pid,
                process_name: name,
                engine: parsed.engine,
                gpu_indices: Vec::new(),
                mem_used_mb: 0,
                host: parsed.host,
                port: parsed.port,
                ctx_max: parsed.ctx_max,
                spec_type: parsed.spec_type,
                n_gpu_layers: parsed.n_gpu_layers,
                tensor_split: parsed.tensor_split,
                cmdline,
                gguf: None,
                tensors: None,
                offload: None,
                vision: None,
                api_key: None,
            },
        );
    }

    // An engine started through a wrapper script (`strata-inkling` split
    // builds run both halves from one `bash` launcher) has the server as a
    // grandparent: fold onto the nearest ancestor that serves.
    let owner = |pid: u32, by_pid: &std::collections::HashMap<u32, DetectedModel>| {
        let mut p = pid;
        for _ in 0..4 {
            if by_pid.contains_key(&p) {
                return Some(p);
            }
            p = parent_pid(p).filter(|&q| q > 1)?;
        }
        None
    };
    let helper_place: std::collections::HashMap<u32, vision::Place> = helper_place
        .into_iter()
        .filter_map(|(p, place)| Some((owner(p, &by_pid)?, place)))
        .collect();
    let mut helper_place = helper_place;
    let split_halves: std::collections::HashMap<u32, Vec<(crate::strata::SplitHalf, u32)>> =
        split_halves
            .into_iter()
            .filter_map(|(p, h)| Some((owner(p, &by_pid)?, h)))
            .collect();
    for (ppid, (mem, gpus)) in worker_gpu {
        let Some(ppid) = owner(ppid, &by_pid) else {
            continue;
        };
        if let Some(m) = by_pid.get_mut(&ppid) {
            m.mem_used_mb = m.mem_used_mb.saturating_add(mem);
            for g in gpus {
                if !m.gpu_indices.contains(&g) {
                    m.gpu_indices.push(g);
                }
            }
        }
    }

    // Engines pinned by environment (ZE_AFFINITY_MASK on Intel, which has
    // no compute-app table) have no driver-reported placement; recover it
    // from /proc/<pid>/environ. Only as a fallback: driver indices are
    // host indices, while an env mask inside a container can be relative
    // to the devices passed through.
    for m in by_pid.values_mut() {
        if m.gpu_indices.is_empty() {
            m.gpu_indices = env_gpu_affinity(m.pid);
        }
    }

    let mut models: Vec<DetectedModel> = by_pid.into_values().collect();
    for m in &mut models {
        if crate::strata::is_family(&m.engine) {
            apply_strata_config(m);
        }
        // RustingStrata's documented key variable keeps the key out of the
        // process list; only this user can read the environment.
        if m.engine == "rustingstrata" && m.api_key.is_none() {
            m.api_key = crate::rustingstrata::env_api_key(m.pid);
        }
        // Splash's launcher hands `--api-key` to its server as
        // `SPLASH_API_KEY`; a launcher without `--port` serves `SPLASH_PORT`.
        if m.engine == "splash" {
            if m.api_key.is_none() {
                m.api_key = crate::splash::env_api_key(m.pid);
            }
            let named_port = m
                .cmdline
                .split_whitespace()
                .any(|t| t == "--port" || t.starts_with("--port="));
            if m.port.is_some() && !named_port {
                m.port = Some(crate::splash::env_port(m.pid));
            }
        }
        // `ollama serve` listens where OLLAMA_HOST says, not on its command
        // line; a runner's `--port` is its own and stays.
        if m.engine == "ollama" && !crate::ollama::is_legacy_runner(&m.cmdline) {
            if let Some((host, port)) = crate::ollama::env_host(m.pid) {
                m.host = host;
                m.port = Some(port);
            }
        }
        if m.path.is_none() && m.engine == "rapid_mlx" {
            m.path = rapid_mlx_weights(m.pid, &m.name);
        }
        if m.engine == "koboldcpp" {
            apply_kobold_process(m);
        }
        if let Some(path) = m.path.clone() {
            // A containerized server reports the model path as seen from
            // its own mount namespace (e.g. /model); re-anchor it through
            // /proc/<pid>/mountinfo so the size (and the GGUF metadata
            // below) reads the host-side file.
            let resolved = resolve_model_path(m.pid, &path, &m.name);
            if crate::ollama::is_blob(&resolved) {
                // Named by its content hash: the tag is in the manifests
                // beside it, and failing those the GGUF's own name beats
                // `sha256-…`, which is kept only when neither is there.
                let stem = std::mem::take(&mut m.name);
                m.name = crate::ollama::names_for_blob(&resolved)
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                load_gguf_metadata(m, resolved);
                if m.name.is_empty() {
                    m.name = stem;
                }
            } else if resolved.extension().and_then(|e| e.to_str()) == Some("gguf") {
                load_gguf_metadata(m, resolved);
            } else if resolved.is_dir() {
                // Keep the resolved dir (load_gguf_metadata does the same for
                // a file) so the weight-size sum in main.rs can read it.
                m.path = Some(resolved.clone());
                // A safetensors dir has no GGUF header; read config.json
                // so layers/heads/experts populate the same panels. vLLM
                // and SGLang default context is max_position_embeddings
                // when --max-model-len / --context-length is absent.
                if let Some(info) = hf_config_info(&resolved) {
                    if m.ctx_max.is_none() && info.ctx_train > 0 {
                        m.ctx_max = Some(info.ctx_train);
                    }
                    if m.gguf.is_none() {
                        m.gguf = Some(info);
                    }
                }
                // The shard headers give the pipeline the same weight
                // layout a GGUF tensor table would, labelled est.
                if m.tensors.is_none() {
                    m.tensors = crate::safetensors::read_summary(&resolved).ok();
                }
            } else if resolved.extension().and_then(|e| e.to_str()) == Some("strata") {
                m.gguf = strata_native_info(&resolved);
                m.path = Some(resolved);
            } else if resolved.is_file() {
                load_gguf_metadata(m, resolved);
            }
        }
        m.gpu_indices.sort_unstable();
        if let Some(halves) = split_halves.get(&m.pid) {
            if let Some(split) = split_from_halves(halves, m.n_layers()) {
                m.tensor_split = split;
            }
        }
        m.vision = detect_vision(m);
        if let Some(place) = helper_place.remove(&m.pid) {
            m.vision = Some(Vision {
                loaded: Some(true),
                place,
            });
        }
    }

    // GPU memory first; when nvidia-smi is unavailable that is zero for all,
    // so fall back to "has a model loaded on its command line" and then to a
    // serving engine over a resident daemon (ollama with nothing loaded).
    models.sort_by_key(|m| {
        let has_model = m.path.is_some() || m.gguf.is_some();
        let engine_rank = match m.engine.as_str() {
            "llama.cpp" | "vllm" | "sglang" | "strata" | "nemochonk" | "maya" | "basalt"
            | "ninfer" | "tensorfold" | "rapid_mlx" | "rustingstrata" | "splash" | "exllamav2"
            | "tabbyapi" | "koboldcpp" | "sonar" | "aphrodite" | "lmdeploy" | "trtllm"
            | "mistralrs" | "tgi" | "mlx_lm" => 2,
            "ollama" => 0,
            _ => 1,
        };
        std::cmp::Reverse((m.mem_used_mb, has_model, engine_rank))
    });
    // An engine daemon with nothing loaded (ollama waiting for a request) is
    // noise next to a server that is actually serving a model.
    if models.iter().any(|m| !m.is_idle_daemon()) {
        models.retain(|m| !m.is_idle_daemon());
    }
    models
}

/// `tensor_split` (layers per host GPU index, as `layer_device` reads it)
/// for an engine split into a head on one card and a tail on another.
/// `None` unless both halves are seen, agree on the split and the head's card
/// comes first: `layer_device` walks the split in index order.
fn split_from_halves(
    halves: &[(crate::strata::SplitHalf, u32)],
    n_layers: usize,
) -> Option<Vec<f32>> {
    use crate::strata::SplitHalf;
    let head = halves.iter().find_map(|(h, g)| match h {
        SplitHalf::Head(k) => Some((*k, *g)),
        _ => None,
    })?;
    let tail = halves.iter().find_map(|(h, g)| match h {
        SplitHalf::Tail(k) => Some((*k, *g)),
        _ => None,
    })?;
    let (k, head_gpu, tail_gpu) = (head.0, head.1 as usize, tail.1 as usize);
    if tail.0 != k || head_gpu >= tail_gpu || n_layers == 0 || k >= n_layers {
        return None;
    }
    let mut split = vec![0.0; tail_gpu + 1];
    split[head_gpu] = k as f32;
    split[tail_gpu] = (n_layers - k) as f32;
    Some(split)
}

/// Strata's command line names only its `--config` JSON; the model's name,
/// first GGUF shard and context size are in there, and for Maya the engine,
/// its expert pack (which names the GGUF) and its cards.
fn apply_strata_config(m: &mut DetectedModel) {
    let Some(path) = crate::strata::config_path(&m.cmdline, process_cwd(m.pid).as_deref()) else {
        return;
    };
    // A server config is a small regular file; a FIFO (`--config
    // /dev/stdin`) would block the read, and a huge file is not a config.
    let small_file = std::fs::metadata(&path).is_ok_and(|md| md.is_file() && md.len() <= 4 << 20);
    let Some(cfg) = small_file
        .then(|| std::fs::read_to_string(&path).ok())
        .flatten()
        .and_then(|body| crate::strata::parse_config(&body))
    else {
        return;
    };
    if let Some(name) = cfg.model_name {
        m.name = name;
    }
    if cfg.maya {
        m.engine = "maya".into();
    }
    if cfg.nemo_chonk {
        m.engine = "nemochonk".into();
    }
    if m.path.is_none() {
        m.path = cfg
            .gguf
            .or_else(|| cfg.pack.as_deref().and_then(crate::strata::pack_gguf));
    }
    if m.ctx_max.is_none() {
        m.ctx_max = cfg.max_context;
    }
    m.api_key = cfg.api_key;
    if m.vision.is_none() {
        if let Some(_path) = cfg.vision.clone() {
            let place = match cfg.vision_device.as_deref() {
                Some("cpu") => Place::Cpu,
                Some("gpu") => Place::Gpu {
                    device: None,
                    gpu: None,
                },
                _ => Place::Unknown,
            };
            m.vision = Some(Vision {
                loaded: Some(true),
                place,
            });
        }
    }
    // The engine's own GPU memory names its cards; the config is the
    // fallback when the driver lists no processes.
    if m.gpu_indices.is_empty() {
        m.gpu_indices = cfg.gpus;
    }
}

/// This dashboard is itself a process with `--model` on its command line;
/// without this it would list itself as a running LLM.
fn is_self(pid: u32, cmdline: &str) -> bool {
    pid == std::process::id() || cmdline.contains("llm-visuals")
}

#[derive(Default)]
struct ParsedCmd {
    name: String,
    host: String,
    path: Option<PathBuf>,
    engine: String,
    port: Option<u16>,
    ctx_max: Option<usize>,
    spec_type: Option<String>,
    n_gpu_layers: Option<u32>,
    tensor_split: Vec<f32>,
}

fn looks_like_llm(process_name: &str, cmdline: &str) -> bool {
    if crate::strata::is_gpu_plan(process_name, cmdline) {
        return false;
    }
    let p = process_name.to_lowercase();
    let c = cmdline.to_lowercase();
    let keys = [
        "llama-server",
        "llama-cli",
        "llama.cpp",
        "ollama",
        "vllm",
        "sglang",
        "exllama",
        "text-generation",
        "aphrodite",
        "tensorrt-llm",
        "ninfer-serve",
        "lmdeploy",
        "kobold",
        "tabbyapi",
        "transformers",
    ];
    // A bare ".gguf" substring match is too loose: it fires on anything that
    // merely mentions a GGUF filename (a download, an `ls`, a `cp`), not just
    // a server loading one. `names_a_model` already validates that a
    // `--model`/`-m` flag actually points at a model file.
    //
    // The keyword search itself must not be a raw substring scan over the
    // whole command line either: a `bash -c '...pgrep -f "llama-server.*
    // --port 8090"...'` monitoring loop, or a path segment like
    // `run_vllm.sh`, contains these keywords without being the server. Match
    // only a whole argv token (or its path basename), the shape an actual
    // invocation takes.
    let token_matches = |t: &str| {
        keys.iter()
            .any(|k| t == *k || Path::new(t).file_name().is_some_and(|f| f == *k))
            // `python -m sglang.launch_server` is one argv token that is
            // not the bare keyword `sglang`.
            || t.contains("sglang.launch_server")
            || t.contains("sglang.srt.entrypoints")
    };
    keys.iter().any(|k| p.contains(k))
        || c.split_whitespace().any(token_matches)
        || crate::strata::is_server(cmdline)
        || crate::strata::is_native_run(process_name, cmdline)
        || crate::rustingstrata::is_server(process_name, cmdline)
        || crate::splash::is_server(cmdline)
        || crate::tensorfold::is_server(cmdline)
        // TabbyAPI: `python main.py --config ...` from its checkout or venv.
        || (is_tabby_main(cmdline) && (c.contains("tabby") || c.contains("exllama")))
        || crate::rapid_mlx::is_server(cmdline)
        || crate::koboldcpp::is_server(process_name, cmdline)
        || crate::engines::engine_name(cmdline).is_some()
        || names_a_model(cmdline)
}

/// Interpreters whose `-m` means "run this module", not "load this model".
/// Without this, `python3 -m http.server` and `gjs -m …/org.gnome.Shell.js`
/// both read as inference servers.
fn is_interpreter(argv0: &str) -> bool {
    let base = Path::new(argv0)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| argv0.to_string())
        .to_lowercase();
    let base = base.trim_end_matches(".exe").to_string();
    if base.starts_with("python") {
        return true;
    }
    matches!(
        base.as_str(),
        "gjs"
            | "node"
            | "nodejs"
            | "ruby"
            | "perl"
            | "bash"
            | "sh"
            | "zsh"
            | "java"
            | "dotnet"
            | "uv"
            | "uvx"
    )
}

/// Whether a `--model` / `-m` argument points at something that is plausibly
/// a model: a weights file, a path that exists, or a HuggingFace-style id.
fn is_model_ref(v: &str) -> bool {
    let lower = v.to_lowercase();
    if [".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx"]
        .iter()
        .any(|e| lower.ends_with(e))
    {
        return true;
    }
    if v.starts_with('/') || v.starts_with('.') || v.starts_with('~') {
        // A bare directory of weights counts; a random file on disk does not.
        return Path::new(v).is_dir();
    }
    // "org/name", the HuggingFace form.
    v.matches('/').count() == 1 && !v.contains('.') && v.len() > 3
}

/// Last-resort match for engines not in the keyword list: a command line that
/// actually names a model file.
fn names_a_model(cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let interpreter = toks.first().map(|t| is_interpreter(t)).unwrap_or(false);
    for (i, t) in toks.iter().enumerate() {
        let value = if let Some(v) = t.strip_prefix("--model=") {
            Some(v)
        } else if let Some(v) = t.strip_prefix("--model-path=") {
            Some(v)
        } else if matches!(*t, "--model" | "--model-path") || (*t == "-m" && !interpreter) {
            toks.get(i + 1).copied()
        } else {
            None
        };
        if value.map(is_model_ref).unwrap_or(false) {
            return true;
        }
    }
    false
}

fn engine_from(process_name: &str, cmdline: &str) -> String {
    let blob = format!("{process_name} {cmdline}").to_lowercase();
    if crate::splash::is_server(cmdline) {
        "splash".into()
    } else if let Some(engine) = crate::rustingstrata::engine_name(process_name, cmdline) {
        engine.into()
    } else if let Some(engine) = crate::strata::server_engine(cmdline) {
        engine.into()
    } else if let Some(engine) = crate::strata::native_engine_name(process_name, cmdline) {
        engine.into()
    } else if crate::tensorfold::is_server(cmdline) {
        "tensorfold".into()
    } else if crate::koboldcpp::is_server(process_name, cmdline) {
        "koboldcpp".into()
    } else if let Some(engine) = crate::engines::engine_name(cmdline) {
        engine.into()
    } else if blob.contains("ninfer-serve") {
        "ninfer".into()
    } else if blob.contains("llama-server") || blob.contains("llama.cpp") {
        "llama.cpp".into()
    } else if crate::rapid_mlx::is_server(cmdline) {
        "rapid_mlx".into()
    } else if blob.contains("ollama") {
        "ollama".into()
    } else if blob.contains("vllm") {
        "vllm".into()
    } else if blob.contains("sglang") {
        "sglang".into()
    } else if blob.contains("tabbyapi") || (blob.contains("exllama") && is_tabby_main(cmdline)) {
        "tabbyapi".into()
    } else if blob.contains("exllama") {
        "exllamav2".into()
    } else {
        "llm".into()
    }
}

/// TabbyAPI runs as `python main.py` (or `start.py`) from its checkout, so its
/// command line only names the interpreter's venv and the config file.
fn is_tabby_main(cmdline: &str) -> bool {
    cmdline.split_whitespace().any(|t| {
        t == "main.py" || t == "start.py" || t.ends_with("/main.py") || t.ends_with("/start.py")
    })
}

fn parse_cmdline(process_name: &str, cmdline: &str) -> ParsedCmd {
    let tokens: Vec<&str> = cmdline.split_whitespace().collect();
    let interpreter = tokens.first().map(|t| is_interpreter(t)).unwrap_or(false);
    let mut parsed = ParsedCmd {
        engine: engine_from(process_name, cmdline),
        ..Default::default()
    };

    if parsed.engine == "ninfer" {
        if let Some(path) = tokens.get(1).filter(|p| p.ends_with(".ninfer")) {
            let path = PathBuf::from(path);
            parsed.name = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            parsed.path = Some(path);
        }
    }
    let mut i = 0;
    // Only tokens after `serve` / `api-server` can be vLLM's positional
    // weights path; without this the catch-all below eats argv[0] (the
    // launcher binary's own path) or a stray flag value.
    let mut seen_serve = false;
    while i < tokens.len() {
        let t = tokens[i];
        let (key, inline) = if let Some((k, v)) = t.split_once('=') {
            (k, Some(v))
        } else {
            (t, None)
        };
        let next = || {
            inline
                .map(|s| s.to_string())
                .or_else(|| tokens.get(i + 1).map(|s| s.to_string()))
        };

        match key {
            "--model" | "-m" | "--model-path" | "--native" => {
                // An interpreter's `-m` runs a module, not a model; its
                // value is still a token to skip past.
                let is_model = !(t == "-m" && interpreter);
                if let Some(v) = next() {
                    if is_model {
                        let p = PathBuf::from(&v);
                        parsed.name = p
                            .file_stem()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or(v.clone());
                        parsed.path = Some(p);
                    }
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // TGI and mistral.rs name their weights (a repo id or a folder)
            // with `--model-id`; elsewhere it is only the served name.
            "--model-id" if matches!(parsed.engine.as_str(), "tgi" | "mistralrs") => {
                if let Some(v) = next() {
                    parsed.name = crate::engines::model_display_name(&v);
                    parsed.path = Some(PathBuf::from(v));
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--alias" | "--model-id" => {
                if let Some(v) = next() {
                    parsed.name = v;
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // LMDeploy's served name.
            "--model-name" if parsed.engine == "lmdeploy" => {
                if let Some(v) = next() {
                    parsed.name = v;
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--port" => {
                if let Some(v) = next() {
                    parsed.port = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // LMDeploy binds with `--server-name` / `--server-port`;
            // mistral.rs takes `-p` for its port.
            "--server-port" | "-p"
                if (key == "--server-port" && parsed.engine == "lmdeploy")
                    || (key == "-p" && parsed.engine == "mistralrs") =>
            {
                if let Some(v) = next() {
                    parsed.port = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--server-name" if parsed.engine == "lmdeploy" => {
                if let Some(v) = next() {
                    parsed.host = connect_host(&v);
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // Context flags: LMDeploy's session, TGI's total tokens per
            // request, TensorRT-LLM's and mistral.rs's sequence length.
            "--session-len" | "--session_len" | "--max-total-tokens" | "--max_seq_len"
            | "--max-seq-len"
                if matches!(
                    parsed.engine.as_str(),
                    "lmdeploy" | "tgi" | "trtllm" | "mistralrs"
                ) =>
            {
                if let Some(v) = next() {
                    parsed.ctx_max = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // llama-server (and vLLM, SGLang) bind with `--host`. Polling
            // loopback after `--host 192.168.x.x` connects nowhere.
            "--host" => {
                if let Some(v) = next() {
                    parsed.host = connect_host(&v);
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--ctx-size" | "--ctx_size" | "-c" | "--max-context" => {
                if let Some(v) = next() {
                    parsed.ctx_max = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // RustingStrata's window flag (its default is 4096; the runtime
            // window arrives in `/props` and `/api/stats`).
            "--ctx"
                if matches!(
                    parsed.engine.as_str(),
                    "rustingstrata" | "nemochonk" | "strata"
                ) =>
            {
                if let Some(v) = next() {
                    parsed.ctx_max = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // RustingStrata binds with one `--addr host:port`, not `--host` +
            // `--port`.
            "--addr" if parsed.engine == "rustingstrata" => {
                if let Some(v) = next() {
                    if let Some((host, port)) = v.rsplit_once(':') {
                        parsed.host = connect_host(host);
                        parsed.port = port.parse().ok();
                    }
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // SGLang's context-length flag (llama.cpp's is --ctx-size).
            "--context-length" | "--context_length" => {
                if let Some(v) = next() {
                    parsed.ctx_max = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // vLLM's context-length flag (llama.cpp's is --ctx-size).
            "--max-model-len" | "--max_model_len" => {
                if let Some(v) = next() {
                    parsed.ctx_max = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // vLLM's served-name flag: overrides both the displayed name
            // and the model_name label the metrics guard expects.
            "--served-model-name" | "--served_model_name" => {
                if let Some(v) = next() {
                    // vLLM accepts comma-separated names; the first is the
                    // primary identity.
                    parsed.name = v.split(',').next().unwrap_or(&v).to_string();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // TensorFold serves the checkpoint named after `serve`: a folder
            // or a Hugging Face repo, `--name` the served name.
            "serve" if parsed.engine == "tensorfold" => {
                if let Some(v) = next().filter(|v| !v.starts_with('-') && parsed.path.is_none()) {
                    let p = PathBuf::from(&v);
                    if parsed.name.is_empty() {
                        parsed.name = p
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or(v.clone());
                    }
                    parsed.path = Some(p);
                    i += 1;
                }
            }
            "--name" | "--context" if parsed.engine == "tensorfold" => {
                if let Some(v) = next() {
                    if key == "--name" {
                        parsed.name = v;
                    } else {
                        parsed.ctx_max = v.parse().ok();
                    }
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // vLLM takes the weights path positionally after `serve` /
            // `api-server`; there is no --model key to capture it.
            "serve" | "api-server" | "run" if is_vllm_like(&parsed.engine) => {
                seen_serve = true;
                if let Some(v) = next().filter(|_| parsed.path.is_none()) {
                    if !v.starts_with('-') {
                        let p = PathBuf::from(&v);
                        if parsed.name.is_empty() {
                            parsed.name = p
                                .file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or(v.clone());
                        }
                        parsed.path = Some(p);
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                }
            }
            "--spec-type"
            | "--spec_type"
            | "--speculative-algorithm"
            | "--speculative_algorithm" => {
                if let Some(v) = next() {
                    parsed.spec_type = Some(v);
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // Strata native: `--mtp N` is the draft depth; N>0 means MTP.
            "--mtp" => {
                if let Some(v) = next() {
                    if v.parse::<usize>().ok().is_some_and(|n| n > 0) {
                        parsed.spec_type = Some("mtp".into());
                    }
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--n-gpu-layers" | "-ngl" => {
                if let Some(v) = next() {
                    parsed.n_gpu_layers = v.parse().ok();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            "--tensor-split" | "--tensor_split" => {
                if let Some(v) = next() {
                    parsed.tensor_split =
                        v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                    if inline.is_none() {
                        i += 1;
                    }
                }
            }
            // vLLM also takes the weights path as a bare positional even
            // later in the argument list; the named arms above only catch
            // the direct `serve <path>` form. Require a path-shaped token
            // (a '/' or a weights extension) so bare values of unhandled
            // flags ("--dtype float16") are not mistaken for the model.
            _ if is_vllm_like(&parsed.engine)
                && seen_serve
                && !key.starts_with('-')
                && parsed.path.is_none()
                && (key.contains('/')
                    || key.ends_with(".gguf")
                    || key.ends_with(".safetensors")) =>
            {
                let p = PathBuf::from(&key);
                if parsed.name.is_empty() {
                    parsed.name = p
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| key.to_string());
                }
                parsed.path = Some(p);
            }
            _ => {}
        }
        i += 1;
    }

    // The weights named positionally after the subcommand.
    let positional = match parsed.engine.as_str() {
        "lmdeploy" => crate::engines::positional_model(cmdline, &["api_server"]),
        "trtllm" => crate::engines::positional_model(cmdline, &["serve", "trtllm-serve"]),
        _ => None,
    };
    if let Some(model) = positional.filter(|_| parsed.path.is_none()) {
        if parsed.name.is_empty() {
            parsed.name = crate::engines::model_display_name(&model);
        }
        parsed.path = Some(PathBuf::from(model));
    }
    if parsed.engine == "koboldcpp" {
        apply_kobold_launch(&mut parsed, &crate::koboldcpp::launch(cmdline, None));
    }
    if parsed.engine == "rapid_mlx" {
        if let Some(name) = crate::rapid_mlx::serve_model_name(cmdline) {
            parsed.name = name.clone();
            // `-m rapid_mlx` is the module, not the weights. A repo id
            // stays a name so the hub cache can resolve it. A local
            // directory is the path the tensor table is read from.
            parsed.path = local_weights_path(&name);
        }
    }
    if parsed.name.is_empty() {
        parsed.name = Path::new(process_name)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| process_name.to_string());
    }
    // llama.cpp treats an all-zero split (LM Studio passes `--tensor-split 0`)
    // as no split at all; taken literally it puts every weight on the CPU.
    if parsed.tensor_split.iter().all(|&s| s == 0.0) {
        parsed.tensor_split.clear();
    }
    if parsed.port.is_none() && matches!(parsed.engine.as_str(), "llama.cpp" | "ninfer") {
        parsed.port = Some(8080);
    }
    if parsed.engine == "tabbyapi" && (parsed.port.is_none() || parsed.host.is_empty()) {
        // The listen address lives in the YAML config, not on the command line.
        let config = tokens
            .iter()
            .position(|t| *t == "--config")
            .and_then(|i| tokens.get(i + 1))
            .map(|v| v.to_string())
            .or_else(|| {
                tokens
                    .iter()
                    .find_map(|t| t.strip_prefix("--config="))
                    .map(str::to_string)
            });
        if let Some(path) = config {
            let info = crate::tabby::config_info(Path::new(&path));
            if parsed.port.is_none() {
                parsed.port = info.port;
            }
            if parsed.host.is_empty() {
                parsed.host = info.host.unwrap_or_default();
            }
            if parsed.ctx_max.is_none() {
                parsed.ctx_max = info.max_seq_len;
            }
            if let Some(name) = info.model_name {
                parsed.name = name;
            }
        }
        if parsed.port.is_none() {
            parsed.port = Some(crate::tabby::DEFAULT_PORT);
        }
    }
    if parsed.port.is_none() && parsed.engine == "ollama" {
        parsed.port = Some(11434);
    }
    if parsed.port.is_none() {
        parsed.port = crate::engines::default_port(&parsed.engine);
    }
    if parsed.port.is_none() && parsed.engine == "sglang" {
        parsed.port = Some(30000);
    }
    if parsed.port.is_none() && parsed.engine == "tensorfold" {
        parsed.port = Some(crate::tensorfold::DEFAULT_PORT);
    }
    if parsed.port.is_none() && parsed.engine == "rapid_mlx" {
        parsed.port = Some(crate::rapid_mlx::DEFAULT_PORT);
    }
    if parsed.port.is_none() && parsed.engine == "rustingstrata" {
        parsed.port = Some(crate::rustingstrata::DEFAULT_PORT);
    }
    if parsed.engine == "splash" {
        // `-m server.server` is the module and `--model` a repo id; the
        // weights are the model directory the launcher assembled.
        let launch = crate::splash::launch(cmdline);
        if let Some(model) = &launch.model {
            parsed.name = crate::splash::display_name(model);
        }
        parsed.path = launch.dir;
        if launch.unix_socket {
            // Nothing listens on a port to poll.
            parsed.port = None;
        } else if parsed.port.is_none() {
            // The launcher's `SPLASH_PORT` is read once the pid is known.
            parsed.port = Some(crate::splash::DEFAULT_PORT);
        }
    }
    // The Python HTTP front end is the process that binds a port. A native
    // `strata --serve` / `--tokens` child talks over a pipe, so inventing
    // 8095 would have the poller hammer a port that is not there.
    if parsed.port.is_none() && crate::strata::is_server(cmdline) {
        parsed.port = Some(crate::strata::DEFAULT_PORT);
    }
    if parsed.host.is_empty() {
        parsed.host = "127.0.0.1".into();
    }
    parsed
}

/// vLLM and its fork share a command line: `serve MODEL`, `--max-model-len`.
fn is_vllm_like(engine: &str) -> bool {
    matches!(engine, "vllm" | "sonar" | "aphrodite")
}

/// KoboldCpp's own reading of its arguments (positional model and port, a
/// space-separated `--tensor_split`, the `.kcpps` settings) over the generic
/// flag pass, which reads only the llama.cpp-shaped part.
fn apply_kobold_launch(parsed: &mut ParsedCmd, l: &crate::koboldcpp::Launch) {
    if let Some(model) = &l.model {
        parsed.name = model
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        parsed.path = Some(model.clone());
    }
    if l.port.is_some() {
        parsed.port = l.port;
    }
    if let Some(host) = &l.host {
        parsed.host = connect_host(host);
    }
    if l.ctx.is_some() {
        parsed.ctx_max = l.ctx;
    }
    if !l.tensor_split.is_empty() {
        parsed.tensor_split = l.tensor_split.clone();
    }
    if l.draft_depth.is_some() {
        parsed.spec_type = Some("draft".into());
    }
}

/// Address to dial for a `--host` value. Wildcard binds accept local
/// connections; a concrete address does not.
pub(crate) fn connect_host(raw: &str) -> String {
    let trimmed = raw.trim();
    let bare = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if bare.is_empty()
        || bare.eq_ignore_ascii_case("localhost")
        || bare == "0.0.0.0"
        || bare == "::"
        || bare == "*"
    {
        "127.0.0.1".into()
    } else {
        bare.to_string()
    }
}

/// The server's API key: `--api-key` (first of a comma list) or the first
/// line of `--api-key-file`. llama-server answers /slots, /metrics and /props
/// with 401 without it.
pub fn api_key_from(cmdline: &str) -> Option<String> {
    let tokens: Vec<&str> = cmdline.split_whitespace().collect();
    for (i, t) in tokens.iter().enumerate() {
        let (key, inline) = match t.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (*t, None),
        };
        let value = || inline.or_else(|| tokens.get(i + 1).copied());
        let found = match key {
            "--api-key" => value()
                .and_then(|v| v.split(',').next())
                .map(str::to_string),
            "--api-key-file" => value()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .and_then(|s| s.lines().next().map(|l| l.trim().to_string())),
            _ => continue,
        };
        return found.filter(|k| !k.is_empty());
    }
    None
}

#[cfg(target_os = "linux")]
fn walk_proc_llms() -> Vec<(u32, String, String)> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return out;
    };
    for ent in dir.flatten() {
        let pid: u32 = match ent.file_name().to_string_lossy().parse() {
            Ok(p) => p,
            Err(_) => continue,
        };
        let cmdline = match read_cmdline(pid) {
            Some(c) if !c.is_empty() => c,
            _ => continue,
        };
        let name = std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .unwrap_or_default()
            .trim()
            .to_string();
        if looks_like_llm(&name, &cmdline) && !is_self(pid, &cmdline) {
            out.push((pid, name, cmdline));
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn read_cmdline(pid: u32) -> Option<String> {
    let raw = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    if raw.is_empty() {
        return None;
    }
    Some(
        raw.split(|b| *b == 0)
            .filter(|p| !p.is_empty())
            .map(|p| String::from_utf8_lossy(p).into_owned())
            .collect::<Vec<_>>()
            .join(" "),
    )
}

/// No /proc here (Windows, macOS): list processes through sysinfo.
#[cfg(not(target_os = "linux"))]
fn walk_proc_llms() -> Vec<(u32, String, String)> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::nothing().with_cmd(UpdateKind::Always),
    );
    sys.processes()
        .iter()
        .filter_map(|(pid, p)| {
            let pid = pid.as_u32();
            let name = p.name().to_string_lossy().into_owned();
            // Another user's or an elevated process hides its argv; its name
            // still identifies the engine and the default port.
            let cmdline = cmdline_of(p).unwrap_or_else(|| name.clone());
            (looks_like_llm(&name, &cmdline) && !is_self(pid, &cmdline))
                .then_some((pid, name, cmdline))
        })
        .collect()
}

/// GPUs a process is pinned to via its affinity environment
/// (`CUDA_VISIBLE_DEVICES`, or `ZE_AFFINITY_MASK` for Intel Level Zero).
/// Empty when neither is set or /proc/<pid>/environ is unreadable (needs
/// the same uid or root).
///
/// A process on a side-by-side legacy driver (its `LD_PRELOAD` holds the
/// `nvdriver` shim) counts devices on that driver alone; its indices are
/// moved past the open driver's GPUs to make them host indices.
fn env_gpu_affinity(pid: u32) -> Vec<u32> {
    let Ok(env) = std::fs::read_to_string(format!("/proc/{pid}/environ")) else {
        return Vec::new();
    };
    let mut out = parse_gpu_affinity(&env);
    if crate::nvdriver::legacy().is_some() && crate::nvdriver::environ_shim(&env).is_some() {
        let offset = crate::nvdriver::open_driver_gpu_count();
        out.iter_mut().for_each(|i| *i += offset);
    }
    out
}

/// Device indices from a NUL-separated environ block. Both variables are
/// comma lists; ZE_AFFINITY_MASK entries may name a tile (`2.0`), which
/// still lives on card 2. UUID entries are skipped.
fn parse_gpu_affinity(environ: &str) -> Vec<u32> {
    let mut out: Vec<u32> = environ
        .split('\0')
        .filter_map(|kv| kv.split_once('='))
        .filter(|(k, _)| matches!(*k, "CUDA_VISIBLE_DEVICES" | "ZE_AFFINITY_MASK"))
        .flat_map(|(_, v)| v.split(','))
        .filter_map(|d| d.split('.').next()?.trim().parse().ok())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(not(target_os = "linux"))]
fn read_cmdline(pid: u32) -> Option<String> {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
    let pid = Pid::from_u32(pid);
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_cmd(UpdateKind::Always),
    );
    cmdline_of(sys.process(pid)?)
}

#[cfg(not(target_os = "linux"))]
fn cmdline_of(p: &sysinfo::Process) -> Option<String> {
    let args: Vec<String> = p
        .cmd()
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    (!args.is_empty()).then(|| args.join(" "))
}

struct ComputeApp {
    pid: u32,
    process_name: String,
    gpu_index: u32,
    mem_used_mb: u64,
}

/// UUID → host index for every NVIDIA GPU, across drivers: a side-by-side
/// legacy driver's GPUs are numbered after the open driver's (`nvdriver`).
fn gpu_uuid_index_map() -> std::collections::HashMap<String, u32> {
    let mut map = std::collections::HashMap::new();
    let mut open_rows = None;
    for n in 0..crate::nvdriver::driver_count() {
        let rows: Option<Vec<(u32, String)>> = crate::nvdriver::command(n, "nvidia-smi")
            .args(["--query-gpu=index,uuid", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| parse_index_uuid(&String::from_utf8_lossy(&o.stdout)));
        if n == 0 {
            open_rows = rows.as_ref().map(|r| r.len() as u32);
        }
        let offset = crate::nvdriver::offset_for(n, open_rows);
        for (idx, uuid) in rows.into_iter().flatten() {
            map.insert(uuid, idx + offset);
        }
    }
    map
}

fn parse_index_uuid(csv: &str) -> Vec<(u32, String)> {
    csv.lines()
        .filter_map(|line| {
            let (idx, uuid) = line.split_once(',')?;
            let uuid = uuid.split(',').next()?.trim();
            Some((idx.trim().parse().ok()?, uuid.to_string()))
        })
        .collect()
}

fn nvidia_compute_apps() -> Vec<ComputeApp> {
    let uuid_map = gpu_uuid_index_map();
    // GPU UUIDs are unique across drivers, so the tables simply concatenate.
    let stdout: String = (0..crate::nvdriver::driver_count())
        .filter_map(|n| {
            crate::nvdriver::command(n, "nvidia-smi")
                .args([
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ])
                .output()
                .ok()
                .filter(|o| o.status.success())
        })
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned() + "\n")
        .collect();

    let mut apps = Vec::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 4 {
            continue;
        }
        let uuid = parts[0].trim();
        let pid = match parts[1].trim().parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let process_name = parts[2].trim().to_string();
        // Windows (WDDM) reports "[N/A]": keep the process, memory unknown.
        let mem_used = parts[3].trim().parse::<u64>().unwrap_or(0);
        let gpu_index = uuid_map.get(uuid).copied().unwrap_or(0);
        apps.push(ComputeApp {
            pid,
            process_name,
            gpu_index,
            mem_used_mb: mem_used,
        });
    }
    apps
}

#[derive(Debug, PartialEq, Eq)]
struct AmdClient {
    pdev: String,
    client_id: String,
    mem_used_kib: u64,
}

fn parse_amd_fdinfo(text: &str) -> Option<AmdClient> {
    let value = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .map(str::trim)
    };
    if value("drm-driver:")? != "amdgpu" {
        return None;
    }
    let mem_used_kib = value("drm-memory-vram:")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(AmdClient {
        pdev: value("drm-pdev:")?.to_string(),
        client_id: value("drm-client-id:")?.to_string(),
        mem_used_kib,
    })
}

#[cfg(target_os = "linux")]
fn amd_compute_apps() -> Vec<ComputeApp> {
    use std::collections::HashMap;

    let mut cards: Vec<(String, PathBuf)> = std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let suffix = name.to_str()?.strip_prefix("card")?.to_string();
            if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let device = entry.path().join("device");
            let vendor = std::fs::read_to_string(device.join("vendor")).ok()?;
            (vendor.trim() == "0x1002").then_some((suffix, device))
        })
        .collect();
    cards.sort_by_key(|(card, _)| card.parse::<u32>().unwrap_or(u32::MAX));
    let pdev_to_index: HashMap<String, u32> = cards
        .into_iter()
        .enumerate()
        .filter_map(|(index, (_, device))| {
            let uevent = std::fs::read_to_string(device.join("uevent")).ok()?;
            let pdev = uevent
                .lines()
                .find_map(|line| line.strip_prefix("PCI_SLOT_NAME="))?;
            Some((pdev.to_string(), index as u32))
        })
        .collect();
    if pdev_to_index.is_empty() {
        return Vec::new();
    }

    let mut clients: HashMap<(u32, u32, String), u64> = HashMap::new();
    let Ok(proc_dir) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    for process in proc_dir.flatten() {
        let Ok(pid) = process.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(fdinfo) = std::fs::read_dir(process.path().join("fdinfo")) else {
            continue;
        };
        for fd in fdinfo.flatten() {
            let Ok(text) = std::fs::read_to_string(fd.path()) else {
                continue;
            };
            let Some(client) = parse_amd_fdinfo(&text) else {
                continue;
            };
            let Some(&gpu_index) = pdev_to_index.get(&client.pdev) else {
                continue;
            };
            clients
                .entry((pid, gpu_index, client.client_id))
                .and_modify(|mem| *mem = (*mem).max(client.mem_used_kib))
                .or_insert(client.mem_used_kib);
        }
    }

    let mut per_process: HashMap<(u32, u32), u64> = HashMap::new();
    for ((pid, gpu_index, _), mem_kib) in clients {
        *per_process.entry((pid, gpu_index)).or_default() += mem_kib;
    }
    per_process
        .into_iter()
        .map(|((pid, gpu_index), mem_kib)| ComputeApp {
            pid,
            process_name: std::fs::read_to_string(format!("/proc/{pid}/comm"))
                .unwrap_or_default()
                .trim()
                .to_string(),
            gpu_index,
            mem_used_mb: mem_kib / 1024,
        })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn amd_compute_apps() -> Vec<ComputeApp> {
    Vec::new()
}

/// Parse an endpoint string into (host, port, path_prefix).
/// Handles "http://localhost:7000/v1", "localhost:7000", "7000", IPv6 "[::1]:8000", etc.
/// Rejects HTTPS since plain HTTP is required (no TLS support).
pub fn parse_endpoint(url: &str) -> Result<(String, u16, String), String> {
    let raw = url.trim();
    if raw.is_empty() {
        return Err("empty endpoint".to_string());
    }
    if raw.starts_with("https://") {
        return Err("HTTPS is not supported (plain HTTP only)".to_string());
    }
    let without_scheme = raw.strip_prefix("http://").unwrap_or(raw);
    let (host_port, path) = match without_scheme.split_once('/') {
        Some((hp, p)) => (hp, format!("/{}", p.trim_matches('/'))),
        None => (without_scheme, String::new()),
    };

    let (host, port) = if let Some(rest) = host_port.strip_prefix('[') {
        let (ip, rest) = rest
            .split_once(']')
            .ok_or_else(|| "unclosed IPv6 bracket in endpoint".to_string())?;
        let port = if let Some(p) = rest.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| format!("invalid port '{p}'"))?
        } else {
            8000
        };
        (ip.to_string(), port)
    } else {
        match host_port.split_once(':') {
            Some((h, p)) => {
                let port = p
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{p}'"))?;
                let host = if h.is_empty() { "127.0.0.1" } else { h };
                (host.to_string(), port)
            }
            None => {
                if let Ok(port) = host_port.parse::<u16>() {
                    ("127.0.0.1".to_string(), port)
                } else if host_port.is_empty() {
                    ("127.0.0.1".to_string(), 8000)
                } else if host_port.chars().all(|c| c.is_ascii_digit()) {
                    return Err(format!("port out of range '{host_port}'"));
                } else {
                    (host_port.to_string(), 8000)
                }
            }
        }
    };
    let host = if host == "localhost" {
        "127.0.0.1".to_string()
    } else {
        host
    };
    Ok((host, port, path))
}

/// Parse the first model from an OpenAI-compatible /v1/models response.
pub fn parse_v1_models_json(body: &str) -> Option<(String, Option<String>, Option<usize>, String)> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let data = v.get("data")?.as_array()?;
    let first = data.first()?;
    let id = first.get("id")?.as_str()?.to_string();
    let root = first.get("root").and_then(|r| r.as_str()).map(String::from);
    let max_len = first
        .get("max_model_len")
        .or_else(|| first.pointer("/meta/n_ctx"))
        .and_then(|m| m.as_u64())
        .map(|n| n as usize);
    let owned_by = first
        .get("owned_by")
        .and_then(|o| o.as_str())
        .unwrap_or("vllm")
        .to_string();
    Some((id, root, max_len, owned_by))
}

/// A `serve` argument that names a directory of weights. A hub repo id
/// (`org/name`) is not one: that stays a name and is resolved in the cache.
fn local_weights_path(name: &str) -> Option<PathBuf> {
    let path_shaped = name.starts_with('/')
        || name.starts_with('.')
        || name.starts_with('~')
        || name.ends_with(".gguf")
        || name.ends_with(".safetensors");
    path_shaped.then(|| PathBuf::from(name))
}

/// A local directory of weights if the serve argument names one, including
/// a relative path from the server's working directory. The hub cache is
/// the fallback, so a repo id still resolves and a local `models/qwen`
/// is not replaced by a cached alias.
fn rapid_mlx_weights(pid: u32, name: &str) -> Option<PathBuf> {
    if name.is_empty() {
        return None;
    }
    let resolved = resolve_model_path(pid, Path::new(name), name);
    if resolved.exists() {
        Some(resolved)
    } else {
        cached_snapshot(name)
    }
}

/// The cached snapshot for a repo id or a server alias, searching every hub root.
fn cached_snapshot(name: &str) -> Option<PathBuf> {
    if name.is_empty() {
        return None;
    }
    hf_hub_roots()
        .into_iter()
        .find_map(|hub| hf_hub_snapshot(&hub, &[name]))
}

/// Hugging Face hub cache roots to search for a repo snapshot.
fn hf_hub_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(home_env) = std::env::var("HF_HOME") {
        out.push(PathBuf::from(home_env).join("hub"));
    }
    if let Some(home) = crate::settings::home() {
        out.push(home.join(".cache").join("huggingface").join("hub"));
    }
    out
}

/// The snapshot of a hub repo to read: the one `refs/main` names, else the
/// most recently written. Commit hashes do not sort by age, so the directory
/// order says nothing. Only a snapshot that holds a model config counts.
fn hub_snapshot(repo: &Path) -> Option<PathBuf> {
    let snapshots = repo.join("snapshots");
    let usable = |p: &Path| {
        p.is_dir() && (p.join("config.json").exists() || p.join("tokenizer.json").exists())
    };
    if let Ok(rev) = std::fs::read_to_string(repo.join("refs").join("main")) {
        let rev = rev.trim();
        if !rev.is_empty() && rev.chars().all(|c| c.is_ascii_alphanumeric()) {
            let snap = snapshots.join(rev);
            if usable(&snap) {
                return Some(snap);
            }
        }
    }
    std::fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| usable(p))
        .max_by_key(|p| (p.metadata().and_then(|m| m.modified()).ok(), p.clone()))
}

/// How well a server's name for its model fits a cached repo's name (both
/// lower case): the needle's length, and whether it is the whole name.
/// `None` unless the needle is the name or its start up to a separator, so
/// `qwen4` is not an alias of `qwen42-test`.
fn alias_fit(needle: &str, repo_name: &str) -> Option<(usize, bool)> {
    let rest = repo_name.strip_prefix(needle)?;
    (rest.is_empty() || rest.starts_with(['-', '_'])).then_some((needle.len(), rest.is_empty()))
}

/// A cached repo snapshot for a repo id (`org/name`) or a server alias:
/// `qwen3.8-flash-next` finds `models--RadixArk--Qwen3.8-Flash-Next-NVFP4`
/// by the case-insensitive start of its repo name. Exact ids win.
///
/// An alias has to fit exactly one cached model. Two quants of one model
/// share a prefix and the alias cannot say which is loaded; the other one's
/// tensor table would be another model's numbers on screen, so an ambiguous
/// alias finds nothing and the pipeline says the table is unknown.
fn hf_hub_snapshot(hub: &Path, names: &[&str]) -> Option<PathBuf> {
    for name in names {
        if name.contains('/') {
            if let Some(snap) =
                hub_snapshot(&hub.join(format!("models--{}", name.replace('/', "--"))))
            {
                return Some(snap);
            }
        }
    }
    let needles: Vec<String> = names
        .iter()
        .map(|n| n.rsplit('/').next().unwrap_or(n).to_lowercase())
        .filter(|s| s.len() > 3)
        .collect();
    let mut hits: Vec<((usize, bool), PathBuf)> = Vec::new();
    for e in std::fs::read_dir(hub).ok()?.flatten() {
        let path = e.path();
        // The cache also holds `datasets--` and `spaces--` repos.
        let Some(repo) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("models--"))
        else {
            continue;
        };
        let name = repo.rsplit("--").next().unwrap_or(repo).to_lowercase();
        if let Some(fit) = needles.iter().filter_map(|n| alias_fit(n, &name)).max() {
            hits.push((fit, path));
        }
    }
    let best = hits.iter().map(|(fit, _)| *fit).max()?;
    let mut fitting = hits.into_iter().filter(|(fit, _)| *fit == best);
    let (_, repo) = fitting.next()?;
    if fitting.next().is_some() {
        return None;
    }
    hub_snapshot(&repo)
}

/// Look for local weights matching target_path or model_name on the host filesystem.
pub fn resolve_local_model_dir(target_path: &Path, model_name: &str) -> Option<PathBuf> {
    if target_path.is_dir() && target_path.join("config.json").exists() {
        return Some(target_path.to_path_buf());
    }
    let stem = target_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut candidates = Vec::new();
    if let Some(home) = crate::settings::home() {
        candidates.push(home.join("Downloads").join("models"));
        candidates.push(home.join("downloads").join("models"));
        candidates.push(home.join("Downloads"));
        candidates.push(home.join("downloads"));
        candidates.push(home.join("models"));
        candidates.push(home.join(".cache").join("huggingface").join("hub"));
    }
    candidates.push(PathBuf::from("./models"));
    candidates.push(PathBuf::from("."));

    let names_to_try: Vec<&str> = [stem.as_str(), model_name]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();

    for base in &candidates {
        for name in &names_to_try {
            let candidate = base.join(name);
            if candidate.is_dir()
                && (candidate.join("config.json").exists()
                    || candidate.join("tokenizer.json").exists())
            {
                return Some(candidate);
            }
        }
    }
    for hub in hf_hub_roots() {
        if let Some(snap) = hf_hub_snapshot(&hub, &names_to_try) {
            return Some(snap);
        }
    }
    None
}

/// Look for a local GGUF file matching target_path or model_name on the host filesystem.
pub fn resolve_local_model_file(target_path: &Path, model_name: &str) -> Option<PathBuf> {
    if target_path.is_file() {
        return Some(target_path.to_path_buf());
    }
    let stem = target_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut candidates = Vec::new();
    if let Some(home) = crate::settings::home() {
        candidates.push(home.join("Downloads").join("models"));
        candidates.push(home.join("downloads").join("models"));
        candidates.push(home.join("Downloads"));
        candidates.push(home.join("downloads"));
        candidates.push(home.join("models"));
    }
    candidates.push(PathBuf::from("./models"));
    candidates.push(PathBuf::from("."));

    let names_to_try: Vec<String> = [stem.as_str(), model_name]
        .into_iter()
        .filter(|s| !s.is_empty())
        .flat_map(|s| {
            let mut list = vec![s.to_string()];
            if !s.ends_with(".gguf") {
                list.push(format!("{s}.gguf"));
            }
            list
        })
        .collect();

    for base in &candidates {
        for name in &names_to_try {
            let candidate = base.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Re-anchor a model path (which may be container-internal, relative to the server's
/// working directory, or located in a standard user downloads/models folder) to a
/// readable path (file or directory) on the host.
pub fn resolve_model_path(pid: u32, path: &Path, model_name: &str) -> PathBuf {
    if path.is_absolute() && path.exists() {
        return path.to_path_buf();
    }
    if pid > 0 {
        if let Some(container_path) = resolve_container_path(pid, path) {
            if container_path.exists() {
                return container_path;
            }
        }
        #[cfg(target_os = "linux")]
        {
            let rel = path.strip_prefix("/").unwrap_or(path);
            let via_root = PathBuf::from(format!("/proc/{pid}/root")).join(rel);
            if via_root.exists() {
                return via_root;
            }
            let via_proc_cwd = PathBuf::from(format!("/proc/{pid}/cwd")).join(path);
            if via_proc_cwd.exists() {
                return via_proc_cwd;
            }
        }
        #[cfg(not(target_os = "linux"))]
        if let Some(cwd) = process_cwd(pid) {
            let via_cwd = cwd.join(path);
            if via_cwd.exists() {
                return via_cwd;
            }
        }
    }
    if path.exists() {
        return path.to_path_buf();
    }
    if let Some(local_file) = resolve_local_model_file(path, model_name) {
        return local_file;
    }
    if let Some(local_dir) = resolve_local_model_dir(path, model_name) {
        return local_dir;
    }
    path.to_path_buf()
}

/// The engine an OpenAI model list's `owned_by` names. Servers fill it in
/// differently: most with their own name, llama.cpp with `llamacpp`, Ollama
/// with the model's namespace (`library`), TGI with the model id, LM Studio
/// with `organization_owner` and mistral.rs with `local`. Only names that
/// identify an engine are taken; the scrapes that follow decide the rest.
fn engine_from_owned_by(owned_by: &str) -> Option<&'static str> {
    Some(match owned_by.to_ascii_lowercase().as_str() {
        "vllm" => "vllm",
        "sglang" => "sglang",
        "llamacpp" | "llama.cpp" => "llama.cpp",
        "library" | "ollama" => "ollama",
        "strata" => "strata",
        "nemochonk" => "nemochonk",
        "maya" => "maya",
        "basalt" => "basalt",
        "splash" => "splash",
        "tensorfold" => "tensorfold",
        "ninfer" => "ninfer",
        "rapid_mlx" | "rapid-mlx" => "rapid_mlx",
        "rustingstrata" => "rustingstrata",
        "tabbyapi" => "tabbyapi",
        "koboldcpp" => "koboldcpp",
        "lmdeploy" => "lmdeploy",
        "sonar" => "sonar",
        "aphrodite" | "pygmalionai" => "aphrodite",
        "tensorrt_llm" => "trtllm",
        _ => return None,
    })
}

/// Probe an HTTP inference server endpoint (OpenAI /v1, vLLM /metrics, llama.cpp /props, etc.).
pub async fn probe_endpoint(
    host: &str,
    port: u16,
    path_prefix: &str,
    auth: &crate::observe::HttpAuth,
) -> Option<DetectedModel> {
    use crate::observe::http_get;

    let models_path = if path_prefix.ends_with("/v1") {
        format!("{path_prefix}/models")
    } else if path_prefix.is_empty() || path_prefix == "/" {
        "/v1/models".to_string()
    } else {
        format!("{path_prefix}/v1/models")
    };

    let mut model_name: Option<String> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut ctx_max: Option<usize> = None;
    let mut engine = String::from("vllm");
    let mut endpoint_gpus = Vec::new();

    let first_res = http_get(host, port, &models_path, auth).await;
    if matches!(
        first_res,
        Err(crate::observe::HttpError::ConnectTimeout | crate::observe::HttpError::Connect(_))
    ) {
        return None;
    }
    if let Ok(body) = first_res {
        if let Some((id, root, max_len, owned_by)) = parse_v1_models_json(&body) {
            model_name = Some(id);
            if let Some(r) = root {
                model_path = Some(PathBuf::from(r));
            }
            ctx_max = max_len;
            if !owned_by.is_empty() {
                engine = if port == 11434 {
                    "ollama".to_string()
                } else {
                    engine_from_owned_by(&owned_by)
                        .unwrap_or("openai")
                        .to_string()
                };
            }
        }
    }
    if engine == "koboldcpp" {
        // Its list says `koboldcpp/NAME` with `root: "koboldcpp"`, no path.
        model_path = None;
        model_name = model_name.map(|n| crate::koboldcpp::display_name(&n));
        if let Some(ctx) = crate::koboldcpp::poll_context(host, port, auth).await {
            ctx_max = Some(ctx);
        }
    }

    // RustingStrata also calls its OpenAI `owned_by` "strata", but answers
    // `/props` with llama.cpp's shape plus `build_info: "rustingstrata …"`.
    // That keyless document names it with or without a loaded model, and
    // before `/metrics`, which a keyed server answers with 401.
    if engine == "strata" || model_name.is_none() {
        if let Some(p) = crate::rustingstrata::poll_props(host, port, auth).await {
            engine = "rustingstrata".to_string();
            if model_name.is_none() {
                model_name = p.model;
            }
            if model_path.is_none() {
                model_path = p.path;
            }
            if p.ctx > 0 {
                ctx_max = Some(p.ctx);
            }
        }
    }

    if engine == "ollama" || port == 11434 {
        engine = "ollama".to_string();
        // `/v1/models` lists every model pulled, loaded or not; the daemon's
        // slot shows the one it has loaded, so name it after that.
        // With nothing loaded it is just the daemon.
        if let Ok(body) = http_get(host, port, "/api/ps", auth).await {
            if let Some(loaded) = crate::ollama::parse_ps(&body) {
                match loaded.into_iter().next() {
                    Some(first) => {
                        model_name = Some(first.name);
                        if first.context_length > 0 {
                            ctx_max = Some(first.context_length);
                        }
                    }
                    None => model_name = Some("ollama".into()),
                }
            }
        }
        if model_name.is_none() {
            if let Ok(body) = http_get(host, port, "/api/tags", auth).await {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) {
                    if let Some(first) = v
                        .get("models")
                        .and_then(|m| m.as_array())
                        .and_then(|a| a.first())
                    {
                        if let Some(n) = first.get("name").and_then(|s| s.as_str()) {
                            model_name = Some(n.to_string());
                        }
                    }
                }
            }
        }
    }

    let mut vision: Option<Vision> = None;
    let mut saw_vllm_metrics = false;
    if let Ok(body) = http_get(host, port, "/metrics", auth).await {
        // Strata 0.1.40.2+ answers this request in Prometheus text under
        // vLLM's metric names, so it is recognised before the `vllm:` test
        // and asked again for the JSON document its adapter reads. Older
        // servers send that document whatever is asked.
        let strata = if crate::strata::is_prometheus_text(&body) {
            crate::strata::poll_metrics(host, port, auth).await
        } else {
            crate::strata::parse_metrics(&body)
        };
        if let Some(m) = strata {
            let nemo = m.nemo_chonk.clone();
            engine = if m.maya_version.is_some() {
                "maya"
            } else if m.basalt {
                "basalt"
            } else if nemo.is_some() {
                "nemochonk"
            } else {
                "strata"
            }
            .to_string();
            if let Some(n) = nemo {
                endpoint_gpus = n.gpu_indices;
                if n.images == Some(true) && vision.is_none() {
                    vision = Some(Vision {
                        loaded: Some(true),
                        place: Place::Unknown,
                    });
                }
            }
            if model_name.is_none() {
                model_name = m.model;
            }
            if m.max_context > 0 {
                ctx_max = Some(m.max_context);
            }
        } else if body.contains("strata_up") {
            // RustingStrata: Prometheus names `strata_*`, unlike the old
            // Strata's `strata:` samples. Its model list may be empty (the
            // chat page starts without a model), so `/props` still names it.
            engine = "rustingstrata".to_string();
            if model_name.is_none() {
                if let Some(p) = crate::rustingstrata::poll_props(host, port, auth).await {
                    model_name = p.model;
                    if model_path.is_none() {
                        model_path = p.path;
                    }
                    if ctx_max.is_none() && p.ctx > 0 {
                        ctx_max = Some(p.ctx);
                    }
                }
            }
        } else if body.contains("splash_decode_output_tokens_total") {
            engine = "splash".to_string();
        } else if body.contains("tensorfold:generation_tokens_total") {
            engine = "tensorfold".to_string();
            if model_name.is_none() {
                if let Some(h) = crate::tensorfold::poll_health(host, port, auth).await {
                    model_name = h.model;
                }
            }
        } else if body.contains("ninfer_generation_tokens_total") {
            engine = "ninfer".to_string();
            if let Some(c) = crate::ninfer::parse_metrics(&body) {
                model_name = c.model_name.or(model_name);
            }
        } else if body.contains("tabbyapi:tokens_predicted_total") {
            engine = "tabbyapi".to_string();
        } else if let Some(dialect) = crate::vllm::dialect_in(&body) {
            // vLLM, or a server that speaks its metrics in its own dialect.
            // Aphrodite builds still named so keep that name.
            saw_vllm_metrics = dialect.engines[0] == "vllm";
            if !dialect.engines.contains(&engine.as_str()) {
                engine = dialect.engines[0].to_string();
            }
            if let Some(c) = crate::vllm::parse_metrics(&body, dialect) {
                if model_name.is_none() {
                    model_name = c.model_name;
                }
            }
        } else if body.contains("llamacpp:") {
            engine = "llama.cpp".to_string();
        } else if body.contains("rapid_mlx_completion_tokens_total") {
            engine = "rapid_mlx".to_string();
        } else if body.contains("sglang:") {
            engine = "sglang".to_string();
        }
    }

    // TGI names its model list after the model and records its histograms
    // only once a request has run; `/info` names the router either way and
    // carries the context limit.
    if matches!(engine.as_str(), "openai" | "vllm" | "tgi") && !saw_vllm_metrics {
        if let Ok(body) = http_get(host, port, "/info", auth).await {
            if let Some(info) = crate::engines::parse_tgi_info(&body) {
                engine = "tgi".to_string();
                model_name = model_name.or(info.model_id.clone());
                if model_path.is_none() {
                    model_path = info.model_id.map(PathBuf::from);
                }
                if info.max_total_tokens > 0 {
                    ctx_max = Some(info.max_total_tokens);
                }
            }
        }
    }
    if engine == "openai" && crate::koboldcpp::is_koboldcpp(host, port, auth).await {
        engine = "koboldcpp".to_string();
        model_path = None;
        model_name = model_name.map(|n| crate::koboldcpp::display_name(&n));
        if let Some(ctx) = crate::koboldcpp::poll_context(host, port, auth).await {
            ctx_max = Some(ctx);
        }
    }

    // A Strata server started with an API key answers /v1/models and
    // /metrics with 401 when the key is missing or wrong, so nothing above
    // has recognised it. /health is served without the key and names the
    // service, the model and the context. The live numbers still need the
    // key, since they come from /metrics.
    if model_name.is_none() {
        if let Some(h) = crate::rustingstrata::poll_health(host, port, auth).await {
            // Servers that name themselves in `/health` (and answer it
            // without a key) when `/props` is behind a proxy or missing.
            engine = "rustingstrata".to_string();
            model_name = h.model;
            if ctx_max.is_none() && h.max_context > 0 {
                ctx_max = Some(h.max_context);
            }
        } else if let Some(h) = crate::strata::poll_health(host, port, auth).await {
            let nemo = h.family.as_deref() == Some("nemochonk");
            let images = h.images;
            engine = if h.maya {
                "maya"
            } else if h.basalt {
                "basalt"
            } else if nemo {
                "nemochonk"
            } else {
                "strata"
            }
            .to_string();
            if nemo && images == Some(true) && vision.is_none() {
                vision = Some(Vision {
                    loaded: Some(true),
                    place: Place::Unknown,
                });
            }
            model_name = h.model;
            if ctx_max.is_none() {
                ctx_max = (h.max_context > 0).then_some(h.max_context);
            }
        }
    }

    if model_name.is_none() && !saw_vllm_metrics {
        let mut got_props = false;
        if let Ok(props) = http_get(host, port, "/props", auth).await {
            if let Some(p) = crate::rustingstrata::parse_props(&props) {
                engine = "rustingstrata".to_string();
                model_name = p.model;
                model_path = p.path.or(model_path);
                if ctx_max.is_none() && p.ctx > 0 {
                    ctx_max = Some(p.ctx);
                }
                got_props = true;
            } else if let Some(p) = crate::observe::parse_llama_props(&props) {
                engine = "llama.cpp".to_string();
                model_name = p.model_alias.or(Some(p.model_path.clone()));
                model_path = Some(PathBuf::from(p.model_path));
                if p.vision == Some(true) {
                    vision = Some(Vision {
                        loaded: Some(true),
                        place: Place::Unknown,
                    });
                }
                got_props = true;
            }
        }
        if !got_props {
            for path in ["/server_info", "/get_server_info"] {
                if let Ok(info) = http_get(host, port, path, auth).await {
                    if let Some(i) = crate::sglang::parse_server_info(&info) {
                        engine = "sglang".to_string();
                        ctx_max = i.context_length;
                        if let Some(mp) = i.model_path {
                            model_name = Some(mp.clone());
                            model_path = Some(PathBuf::from(mp));
                        } else if model_name.is_none() {
                            model_name = Some(format!("sglang-{port}"));
                        }
                        break;
                    }
                }
            }
        }
    }

    let final_name = match model_name {
        Some(n) => n,
        None if saw_vllm_metrics => format!("vllm-{port}"),
        // `/metrics` named the engine and `/v1/models` did not. The
        // aggregate counters are still worth polling.
        None if engine == "rapid_mlx" => format!("rapid-mlx-{port}"),
        // A chat-page server with no model loaded still answers stats.
        None if engine == "rustingstrata" => format!("rustingstrata-{port}"),
        None => return None,
    };

    if model_path.is_none() {
        model_path = cached_snapshot(&final_name);
    }

    let mut resolved_path = model_path.clone();
    let mut gguf_info = None;
    let mut tensor_summary = None;
    if let Some(p) = &model_path {
        let resolved = resolve_model_path(0, p, &final_name);
        if resolved.extension().and_then(|e| e.to_str()) == Some("gguf") && resolved.is_file() {
            if let Ok(info) = gguf::read_info(&resolved) {
                if ctx_max.is_none() && info.ctx_train > 0 {
                    ctx_max = Some(info.ctx_train);
                }
                gguf_info = Some(info);
            }
            tensor_summary = gguf::read_tensor_summary(&resolved).ok();
            resolved_path = Some(resolved);
        } else if resolved.is_dir() {
            if let Some(info) = hf_config_info(&resolved) {
                if ctx_max.is_none() && info.ctx_train > 0 {
                    ctx_max = Some(info.ctx_train);
                }
                gguf_info = Some(info);
            }
            if tensor_summary.is_none() {
                tensor_summary = crate::safetensors::read_summary(&resolved).ok();
            }
            resolved_path = Some(resolved);
        }
    }

    let gpu_indices = endpoint_gpus;

    Some(DetectedModel {
        // Splash's model list says `OWNER/REPO`; its process scan names the
        // repo alone, and both should read alike.
        name: if engine == "splash" {
            crate::splash::display_name(&final_name)
        } else if engine == "koboldcpp" {
            crate::koboldcpp::display_name(&final_name)
        } else {
            final_name.clone()
        },
        path: resolved_path,
        pid: 0,
        process_name: format!("{engine} (:{port})"),
        engine,
        gpu_indices,
        mem_used_mb: 0,
        host: host.to_string(),
        port: Some(port),
        ctx_max,
        spec_type: None,
        n_gpu_layers: None,
        tensor_split: Vec::new(),
        cmdline: format!("{final_name} --port {port}"),
        gguf: gguf_info,
        tensors: tensor_summary,
        offload: None,
        vision,
        api_key: None,
    })
}

/// Probe candidate local ports for running inference servers.
pub async fn probe_local_endpoints(auth: &crate::observe::HttpAuth) -> Vec<DetectedModel> {
    const CANDIDATES: &[u16] = &[
        7000, 8000, 8080, 11434, 30000, 5000, 8001, 8081, 7001, 8095,
        // KoboldCpp, Sonar (Aphrodite) and LMDeploy's own defaults.
        5001, 2242, 23333,
    ];
    // A server bound to a LAN address never accepts a loopback connection.
    // The process scan reads `--host` when it can see the command line;
    // this probe covers the case where it cannot (another user, a container
    // publish). Linux reads the addresses from this process's fib_trie
    // rather than shelling out, and only a handful, so a box full of
    // virtual interfaces does not turn startup into a port scan.
    let hosts = probe_hosts();
    let mut tasks = tokio::task::JoinSet::new();
    for &port in CANDIDATES {
        for host in hosts.clone() {
            let auth = auth.clone();
            tasks.spawn(async move {
                let connect = tokio::net::TcpStream::connect((host.as_str(), port));
                if tokio::time::timeout(std::time::Duration::from_millis(60), connect)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .is_some()
                {
                    probe_endpoint(&host, port, "", &auth).await
                } else {
                    None
                }
            });
        }
    }

    let mut models = Vec::new();
    while let Some(res) = tasks.join_next().await {
        if let Ok(Some(model)) = res {
            models.push(model);
        }
    }
    models
}

fn probe_hosts() -> Vec<String> {
    #[allow(unused_mut)]
    let mut hosts = vec!["127.0.0.1".to_string()];
    #[cfg(target_os = "linux")]
    if let Some(ips) = netns_ipv4s(std::process::id()) {
        for ip in extra_probe_ips(&ips) {
            if !hosts.contains(&ip) {
                hosts.push(ip);
            }
        }
    }
    hosts
}

/// Non-loopback addresses worth a short connect attempt. Link-local and
/// the wildcard are not places a server is dialed.
fn extra_probe_ips(ips: &[String]) -> Vec<String> {
    ips.iter()
        .filter(|ip| {
            !ip.starts_with("127.") && ip.as_str() != "0.0.0.0" && !ip.starts_with("169.254.")
        })
        .take(7)
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn koboldcpp_launch_is_detected() {
        let cmd = "./koboldcpp-linux-x64 --model /m/Qwen3-8B-Q4_K_M.gguf --contextsize 16384 \
                   --tensor_split 3 1 --usecuda 0 1";
        assert!(super::looks_like_llm("koboldcpp-linu", cmd));
        let p = super::parse_cmdline("koboldcpp-linu", cmd);
        assert_eq!(p.engine, "koboldcpp");
        assert_eq!(p.name, "Qwen3-8B-Q4_K_M");
        assert_eq!(p.port, Some(5001));
        assert_eq!(p.ctx_max, Some(16384));
        assert_eq!(p.tensor_split, vec![3.0, 1.0]);
        let pos = super::parse_cmdline("python3", "python3 koboldcpp.py /m/l.gguf 5005");
        assert_eq!(pos.engine, "koboldcpp");
        assert_eq!(pos.port, Some(5005));
        assert_eq!(pos.path, Some(std::path::PathBuf::from("/m/l.gguf")));
    }

    #[test]
    fn vllm_shaped_servers_are_detected() {
        let sonar = super::parse_cmdline(
            "sonar",
            "/venv/bin/sonar serve /models/Qwen3-8B --max-model-len 32768 --port 2300",
        );
        assert_eq!(sonar.engine, "sonar");
        assert_eq!(sonar.port, Some(2300));
        assert_eq!(sonar.ctx_max, Some(32768));
        assert_eq!(
            sonar.path,
            Some(std::path::PathBuf::from("/models/Qwen3-8B"))
        );
        assert_eq!(
            super::parse_cmdline("aphrodite", "aphrodite run m").port,
            Some(2242)
        );

        let lmd = super::parse_cmdline(
            "lmdeploy",
            "/venv/bin/lmdeploy serve api_server /models/internlm3-8b --server-name 10.0.0.2 \
             --server-port 9000 --session-len 8192 --model-name internlm",
        );
        assert_eq!(lmd.engine, "lmdeploy");
        assert_eq!((lmd.host.as_str(), lmd.port), ("10.0.0.2", Some(9000)));
        assert_eq!(lmd.ctx_max, Some(8192));
        assert_eq!(lmd.name, "internlm");
        assert_eq!(
            lmd.path,
            Some(std::path::PathBuf::from("/models/internlm3-8b"))
        );
        assert_eq!(
            super::parse_cmdline("lmdeploy", "lmdeploy serve api_server /m").port,
            Some(23333)
        );

        let trt = super::parse_cmdline(
            "trtllm-serve",
            "/usr/local/bin/trtllm-serve nvidia/Llama-3.1-8B-FP8 --max_seq_len 4096",
        );
        assert_eq!(trt.engine, "trtllm");
        assert_eq!(trt.name, "Llama-3.1-8B-FP8");
        assert_eq!((trt.port, trt.ctx_max), (Some(8000), Some(4096)));

        let mrs = super::parse_cmdline("mistralrs", "mistralrs serve -m Qwen/Qwen3-4B -p 1300");
        assert_eq!(mrs.engine, "mistralrs");
        assert_eq!((mrs.name.as_str(), mrs.port), ("Qwen3-4B", Some(1300)));

        let tgi = super::parse_cmdline(
            "text-generation",
            "text-generation-launcher --model-id meta-llama/Llama-3.1-8B-Instruct --max-total-tokens 8192",
        );
        assert_eq!(tgi.engine, "tgi");
        assert_eq!(tgi.name, "Llama-3.1-8B-Instruct");
        assert_eq!((tgi.port, tgi.ctx_max), (Some(3000), Some(8192)));
    }

    #[test]
    fn llamafile_and_mlx_lm_are_detected() {
        let lf = super::parse_cmdline(
            "Qwen3-8B.llama",
            "./Qwen3-8B.llamafile --server --port 8090",
        );
        assert!(super::looks_like_llm(
            "Qwen3-8B.llama",
            "./Qwen3-8B.llamafile --server"
        ));
        assert_eq!(lf.engine, "llama.cpp");
        assert_eq!(lf.port, Some(8090));
        assert_eq!(
            super::parse_cmdline("llamafile", "llamafile -m /m/x.gguf").port,
            Some(8080)
        );
        // A chat-only run serves nothing and is not a model.
        assert!(!super::looks_like_llm("llamafile", "llamafile --chat"));

        let mlx = super::parse_cmdline(
            "python3.12",
            "python3.12 -m mlx_lm.server --model mlx-community/Qwen3-4B-4bit --port 8085",
        );
        assert_eq!(mlx.engine, "mlx_lm");
        assert_eq!(mlx.port, Some(8085));
        assert_eq!(mlx.name, "Qwen3-4B-4bit");
    }

    #[test]
    fn owned_by_names_only_engines() {
        use super::engine_from_owned_by as owner;
        assert_eq!(owner("llamacpp"), Some("llama.cpp"));
        assert_eq!(owner("koboldcpp"), Some("koboldcpp"));
        assert_eq!(owner("tensorrt_llm"), Some("trtllm"));
        assert_eq!(owner("pygmalionai"), Some("aphrodite"));
        assert_eq!(owner("tabbyAPI"), Some("tabbyapi"));
        // TGI's model id, LM Studio's and mistral.rs's placeholders.
        assert_eq!(owner("meta-llama/Llama-3.1-8B-Instruct"), None);
        assert_eq!(owner("organization_owner"), None);
        assert_eq!(owner("local"), None);
    }

    #[test]
    fn tabby_launch_is_detected() {
        let dir = std::env::temp_dir().join(format!("llmv-tabby-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = dir.join("model-run-9104.yml");
        std::fs::write(&cfg, "network:\n  host: 127.0.0.1\n  port: 9104\nmodel:\n  model_name: m\n  max_seq_len: 8192\n").unwrap();
        let cmd = format!(
            "/opt/exllamav3/venv/bin/python main.py --config {}",
            cfg.display()
        );
        assert!(super::looks_like_llm("python", &cmd));
        let model = super::parse_cmdline("python", &cmd);
        assert_eq!(model.engine, "tabbyapi");
        assert_eq!(model.port, Some(9104));
        assert_eq!(model.host, "127.0.0.1");
        assert_eq!(model.ctx_max, Some(8192));
        assert_eq!(model.name, "m");
        let bare = super::parse_cmdline("python", "/srv/tabbyAPI/venv/bin/python main.py");
        assert_eq!(bare.engine, "tabbyapi");
        assert_eq!(bare.port, Some(crate::tabby::DEFAULT_PORT));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ninfer_launch_is_detected() {
        let cmd = "ninfer-serve models/qwen.ninfer --model-id qwen-test --max-context 8192";
        assert!(super::looks_like_llm("ninfer-serve", cmd));
        let model = super::parse_cmdline("ninfer-serve", cmd);
        assert_eq!(model.engine, "ninfer");
        assert_eq!(model.name, "qwen-test");
        assert_eq!(model.ctx_max, Some(8192));
        assert_eq!(model.port, Some(8080));
    }

    #[test]
    fn an_interpreters_m_runs_a_module_not_a_model() {
        // Strata/Basalt's Python front end: `python3 -m serve.server` —
        // the module name is not a weights path, and leaving it there
        // would block the server config's model from being applied.
        let cmd =
            "python3 -m serve.server --engine-bin /opt/basalt/bin/basalt --config /srv/nemo.json";
        let parsed = super::parse_cmdline("python3", cmd);
        assert_eq!(parsed.engine, "basalt");
        assert_eq!(parsed.path, None);
        // The process-name fallback stands; the server config's alias
        // replaces it once apply_strata_config reads the file.
        assert_eq!(parsed.name, "python3");
        // A non-interpreter's `-m` is still the model flag (llama-server).
        let cmd = "llama-server -m /srv/models/m.gguf --port 8080";
        let parsed = super::parse_cmdline("llama-server", cmd);
        assert_eq!(parsed.path, Some(PathBuf::from("/srv/models/m.gguf")));
    }

    #[test]
    fn basalt_gpu_plan_is_not_a_model() {
        // The pack is a directory, so `--model <dir>` alone would read as a model.
        let pack = std::env::temp_dir();
        let plan = format!(
            "/opt/basalt/bin/basalt --model {} --kv fp8 --gpu-plan",
            pack.display()
        );
        assert!(!super::looks_like_llm("basalt", &plan));
        let serve = format!("/opt/basalt/bin/basalt --serve --model {}", pack.display());
        assert!(super::looks_like_llm("basalt", &serve));
    }

    #[test]
    fn tensorfold_launch_is_detected() {
        let cmd = "/opt/tensorfold-1.1.9-linux-aarch64/bin/tensorfold-native serve \
                   TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP --context 65536 --parallel 2";
        assert!(super::looks_like_llm("tensorfold-nati", cmd));
        let model = super::parse_cmdline("tensorfold-nati", cmd);
        assert_eq!(model.engine, "tensorfold");
        assert_eq!(model.name, "Qwen3.8-Flash-Next-MLX-4bit-MTP");
        assert_eq!(
            model.path,
            Some(PathBuf::from("TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP"))
        );
        assert_eq!(model.ctx_max, Some(65536));
        assert_eq!(model.port, Some(8080));

        let named = super::parse_cmdline(
            "tensorfold-nati",
            "tensorfold-native serve /m/flash-next --name=qfn --port 9000 --host 0.0.0.0",
        );
        assert_eq!(named.name, "qfn");
        assert_eq!(named.path, Some(PathBuf::from("/m/flash-next")));
        assert_eq!(named.port, Some(9000));
        // `pull` downloads; it serves nothing.
        assert!(!super::looks_like_llm(
            "tensorfold-nati",
            "tensorfold-native pull TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP"
        ));
    }

    #[test]
    fn native_strata_q36_run_is_detected() {
        // The Qwen3.6 engine binary, as launched for a tokens/bench pass:
        // no Python front end, no HTTP port, GGUF on `--native`.
        let cmd = "./strata-q36 --native /home/dingo/Programming/Strata-data/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --max-context 8192 --prefill auto --mtp 2 --tokens 9707 --n 24";
        assert!(super::looks_like_llm("strata-q36", cmd));
        let p = super::parse_cmdline("strata-q36", cmd);
        assert_eq!(p.engine, "strata");
        assert_eq!(p.ctx_max, Some(8192));
        assert_eq!(p.spec_type.as_deref(), Some("mtp"));
        assert_eq!(p.port, None);
        assert!(p
            .path
            .as_deref()
            .is_some_and(|p| p.ends_with("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")));
        assert_eq!(p.name, "Qwen3.6-35B-A3B-UD-Q4_K_XL");

        // A timeout(1) wrapper around that command is not the engine.
        assert!(!super::looks_like_llm(
            "timeout",
            "timeout 1500 ./strata-q36 --native /m/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --tokens 9707 --n 24"
        ));

        // The Python HTTP front end still gets the default port.
        let server = super::parse_cmdline(
            "python",
            ".venv/bin/python serve/server.py --engine strata --config strata-iq2_xs.json",
        );
        assert_eq!(server.engine, "strata");
        assert_eq!(server.port, Some(crate::strata::DEFAULT_PORT));

        // `--model` is the same GGUF flag on the smaller strata-q36 CLI.
        let p = super::parse_cmdline(
            "strata-q36",
            "strata-q36 --model /m/Qwen3.6-35B-A3B.gguf --serve --max-context 32768",
        );
        assert_eq!(p.engine, "strata");
        assert_eq!(p.port, None);
        assert!(p
            .path
            .as_deref()
            .is_some_and(|p| p.ends_with("Qwen3.6-35B-A3B.gguf")));
    }

    #[test]
    fn rapid_mlx_launch_uses_the_serve_model() {
        let cmd = "rapid-mlx serve qwen3.5-4b-4bit --port 8000";
        assert!(super::looks_like_llm("rapid-mlx", cmd));
        let model = super::parse_cmdline("rapid-mlx", cmd);
        assert_eq!(model.engine, "rapid_mlx");
        assert_eq!(model.name, "qwen3.5-4b-4bit");
        assert_eq!(model.port, Some(8000));

        // `python -m` must not become the model name, and the module
        // token must not stay behind as the weights path.
        let py = super::parse_cmdline("python", "python -m rapid_mlx serve qwen3.5-4b-4bit");
        assert_eq!(py.engine, "rapid_mlx");
        assert_eq!(py.name, "qwen3.5-4b-4bit");
        assert_eq!(py.port, Some(8000));
        assert!(py.path.is_none());

        let local = super::parse_cmdline("rmlx", "rmlx serve /models/qwen");
        assert_eq!(
            local.path.as_deref(),
            Some(std::path::Path::new("/models/qwen"))
        );
        let repo = super::parse_cmdline(
            "rapid-mlx",
            "rapid-mlx serve mlx-community/Qwen3.5-4B-MLX-4bit",
        );
        assert!(repo.path.is_none());
        assert_eq!(repo.name, "mlx-community/Qwen3.5-4B-MLX-4bit");
    }

    #[test]
    fn rapid_mlx_relative_dir_is_the_weights_path() {
        let name = format!("rapid-mlx-rel-{}", std::process::id());
        std::fs::create_dir(&name).unwrap();
        let found = super::rapid_mlx_weights(0, &name);
        let _ = std::fs::remove_dir(&name);
        let found = found.expect("local dir");
        assert!(found.ends_with(&name));
        assert!(super::rapid_mlx_weights(0, "org/not-a-local-rapid-mlx-dir-zz").is_none());
    }

    #[test]
    fn checkpoint_config_names_its_quantization() {
        let q = |body: &str| config_quant(&serde_json::from_str(body).unwrap());
        assert_eq!(
            q(r#"{"quantization": {"group_size": 32, "bits": 4, "mode": "affine"}}"#).as_deref(),
            Some("4-bit")
        );
        assert_eq!(
            q(r#"{"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}"#).as_deref(),
            Some("MXFP4")
        );
        assert_eq!(
            q(r#"{"quantization_config": {"quant_method": "fp8"}}"#).as_deref(),
            Some("FP8")
        );
        assert_eq!(q(r#"{"torch_dtype": "bfloat16"}"#), None);
    }

    use super::*;

    fn fake_hub(tag: &str) -> PathBuf {
        let hub = std::env::temp_dir().join(format!("lv-hub-{tag}-{}", std::process::id()));
        let snap = hub
            .join("models--Org--Qwen42-Test-Large")
            .join("snapshots")
            .join("abc123");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("config.json"), b"{}").unwrap();
        hub
    }

    #[test]
    fn hub_snapshot_finds_repo_ids_and_aliases() {
        let hub = fake_hub("id");
        assert_eq!(
            hf_hub_snapshot(&hub, &["Org/Qwen42-Test-Large"]),
            Some(
                hub.join("models--Org--Qwen42-Test-Large")
                    .join("snapshots")
                    .join("abc123")
            )
        );
        // A server that names the model by an alias still finds the cached repo.
        assert!(hf_hub_snapshot(&hub, &["qwen42-test"]).is_some());
        assert!(hf_hub_snapshot(&hub, &["something-else"]).is_none());
        let _ = std::fs::remove_dir_all(&hub);
    }

    fn add_repo(hub: &Path, dir: &str, snapshots: &[&str]) -> PathBuf {
        let repo = hub.join(dir);
        for snap in snapshots {
            let snap = repo.join("snapshots").join(snap);
            std::fs::create_dir_all(&snap).unwrap();
            std::fs::write(snap.join("config.json"), b"{}").unwrap();
        }
        repo
    }

    #[test]
    fn hub_alias_must_name_one_cached_model() {
        let hub = fake_hub("alias");
        let large = hub.join("models--Org--Qwen42-Test-Large");
        // An alias stops at a separator: `qwen4` is not a name for Qwen42,
        // and a repo whose name is only the start of the alias is another
        // model (the base of the quant being served).
        assert!(hf_hub_snapshot(&hub, &["qwen4"]).is_none());
        assert!(hf_hub_snapshot(&hub, &["qwen42-test-large-awq"]).is_none());
        // Datasets share the cache directory and are never weights.
        add_repo(&hub, "datasets--Org--Corpus-Test", &["d1"]);
        assert!(hf_hub_snapshot(&hub, &["corpus-test"]).is_none());
        // Two quants of one model: the alias cannot say which is loaded, and
        // the wrong one's tensor table would be wrong numbers on screen.
        add_repo(&hub, "models--Org--Qwen42-Test-Small", &["s1"]);
        assert!(hf_hub_snapshot(&hub, &["qwen42-test"]).is_none());
        // The whole name still picks its own repo, whoever else shares a prefix.
        add_repo(&hub, "models--Org--Qwen42-Test", &["b1"]);
        assert_eq!(
            hf_hub_snapshot(&hub, &["qwen42-test"]),
            Some(
                hub.join("models--Org--Qwen42-Test")
                    .join("snapshots")
                    .join("b1")
            )
        );
        assert_eq!(
            hf_hub_snapshot(&hub, &["/model", "Qwen42-Test-Large"]),
            Some(large.join("snapshots").join("abc123"))
        );
        let _ = std::fs::remove_dir_all(&hub);
    }

    #[test]
    fn hub_snapshot_follows_the_main_ref() {
        let hub = fake_hub("refs");
        // Commit hashes do not sort by age: `ffff` is the stale revision here.
        let repo = add_repo(&hub, "models--Org--Two-Revisions", &["ffff", "0a1b"]);
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "0a1b\n").unwrap();
        assert_eq!(
            hub_snapshot(&repo),
            Some(repo.join("snapshots").join("0a1b"))
        );
        // A ref to a snapshot that was never downloaded falls back to one that was.
        std::fs::write(repo.join("refs").join("main"), "dead").unwrap();
        assert!(hub_snapshot(&repo).is_some());
        let _ = std::fs::remove_dir_all(&hub);
    }

    #[test]
    fn index_uuid_rows_parse() {
        let csv = "0, GPU-b42a\n1, GPU-941a\nbad\n, GPU-x\n";
        assert_eq!(
            parse_index_uuid(csv),
            vec![(0, "GPU-b42a".to_string()), (1, "GPU-941a".to_string())]
        );
    }

    #[test]
    fn gpu_affinity_from_environ() {
        let env = "PATH=/bin\0ZE_AFFINITY_MASK=2.0,3\0CUDA_VISIBLE_DEVICES=GPU-ab12,3\0";
        assert_eq!(parse_gpu_affinity(env), vec![2, 3]);
        assert!(parse_gpu_affinity("CUDA_VISIBLE_DEVICES=\0").is_empty());
    }

    #[test]
    fn parse_llama_server_cmdline() {
        let cmd = "/home/dingo/models/llama.cpp/build/bin/llama-server --model /home/dingo/models/Qwen3.6-35B-A3B-MTP-UD-Q3_K_XL.gguf --alias qwen3.6-35b-a3b --host 0.0.0.0 --port 8080 --n-gpu-layers 99 --tensor-split 63,37 --spec-type draft-mtp --ctx-size 98304";
        let p = parse_cmdline("llama-server", cmd);
        assert_eq!(p.name, "qwen3.6-35b-a3b");
        assert_eq!(p.port, Some(8080));
        assert_eq!(p.ctx_max, Some(98304));
        assert_eq!(p.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(p.tensor_split, vec![63.0, 37.0]);
        assert_eq!(p.engine, "llama.cpp");
        // `--host 0.0.0.0` still answers on loopback. Dialing 0.0.0.0 does not.
        assert_eq!(p.host, "127.0.0.1");
        assert!(p
            .path
            .unwrap()
            .ends_with("Qwen3.6-35B-A3B-MTP-UD-Q3_K_XL.gguf"));
    }

    #[test]
    fn host_flag_is_the_address_pollers_dial() {
        let lan = parse_cmdline(
            "llama-server",
            "llama-server -m m.gguf --host 192.168.90.171 --port 8085",
        );
        assert_eq!(lan.host, "192.168.90.171");
        let eq = parse_cmdline("llama-server", "llama-server -m m.gguf --host=10.0.0.5");
        assert_eq!(eq.host, "10.0.0.5");
        let absent = parse_cmdline("llama-server", "llama-server -m m.gguf");
        assert_eq!(absent.host, "127.0.0.1");
        assert_eq!(connect_host("localhost"), "127.0.0.1");
        assert_eq!(connect_host("[::]"), "127.0.0.1");
        assert_eq!(connect_host("::1"), "::1");
    }

    #[test]
    fn lan_probe_skips_loopback_and_link_local() {
        let ips = vec![
            "127.0.0.1".into(),
            "0.0.0.0".into(),
            "169.254.1.1".into(),
            "172.17.0.3".into(),
            "192.168.90.171".into(),
        ];
        assert_eq!(
            extra_probe_ips(&ips),
            vec!["172.17.0.3".to_string(), "192.168.90.171".to_string()]
        );
    }

    // LM Studio's spawned llama-server: an ephemeral port, a fresh API key
    // per model load, and `--tensor-split 0`.
    const LM_STUDIO_CMD: &str = "/home/u/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.40.0/llama-server --model /home/u/.lmstudio/models/org/repo/model-Q5_K_S.gguf --host 127.0.0.1 --port 38387 --api-key K2Zzsecret --no-webui --ctx-size 229376 --n-gpu-layers 999999 --main-gpu 0 --tensor-split 0 --spec-type draft-mtp";

    #[test]
    fn all_zero_tensor_split_is_no_split() {
        let p = parse_cmdline("llama-server", LM_STUDIO_CMD);
        assert_eq!(p.port, Some(38387));
        assert!(p.tensor_split.is_empty());
        let p = parse_cmdline("llama-server", "llama-server -m m.gguf --tensor-split 0,0");
        assert!(p.tensor_split.is_empty());
    }

    #[test]
    fn parses_amd_drm_client_memory() {
        let text = "drm-driver:\tamdgpu\n\
                    drm-client-id:\t39\n\
                    drm-pdev:\t0000:43:00.0\n\
                    drm-memory-vram:\t15203992 KiB\n";
        assert_eq!(
            parse_amd_fdinfo(text),
            Some(AmdClient {
                pdev: "0000:43:00.0".into(),
                client_id: "39".into(),
                mem_used_kib: 15_203_992,
            })
        );
        assert!(parse_amd_fdinfo("drm-driver:\ti915\n").is_none());
    }

    #[test]
    fn api_key_from_server_cmdline() {
        assert_eq!(api_key_from(LM_STUDIO_CMD).as_deref(), Some("K2Zzsecret"));
        assert_eq!(
            api_key_from("llama-server --api-key=a,b").as_deref(),
            Some("a")
        );
        assert_eq!(api_key_from("llama-server --port 8080"), None);
        assert_eq!(api_key_from("llama-server --api-key"), None);
    }

    #[test]
    fn module_flags_are_not_models() {
        // `-m` after an interpreter runs a module; these are not LLM servers.
        assert!(!looks_like_llm(
            "python3",
            "/usr/bin/python3 -m http.server 8470"
        ));
        assert!(!looks_like_llm(
            "gjs",
            "/usr/bin/gjs -m /usr/share/gnome-shell/org.gnome.Shell.Notifications"
        ));
        assert!(!looks_like_llm(
            "python3",
            "/usr/local/bin/python3 -m uvicorn open_webui.main:app --host 0.0.0.0"
        ));
        // A real server naming a weights file still matches.
        assert!(looks_like_llm(
            "llama-server",
            "/opt/bin/llama-server -m /models/Qwen3-4B-Q6_K.gguf -c 8192"
        ));
        assert!(looks_like_llm(
            "serve",
            "./serve --model-path mistralai/Mistral-7B"
        ));
    }

    #[test]
    fn merely_mentioning_gguf_is_not_a_server() {
        // A download, copy, or listing of a .gguf file is not an inference
        // server; only a --model/-m flag pointing at one counts.
        assert!(!looks_like_llm(
            "bash",
            "bash -c hf download unsloth/Qwen3.8-GGUF UD-Q3_K_XL/model-00002-of-00003.gguf --local-dir ."
        ));
        assert!(!looks_like_llm("cp", "cp /models/foo.gguf /mnt/backup/"));
    }

    #[test]
    fn keyword_mention_inside_a_wrapper_script_is_not_a_server() {
        // A monitoring/load-test loop that merely names the server in a
        // pgrep pattern or a path segment is not the server itself; only a
        // whole argv token (or its path basename) counts as a real mention.
        assert!(!looks_like_llm(
            "bash",
            r#"bash -c while pgrep -f "llama-server.*--port 8090" >/dev/null; do sleep 1; done"#
        ));
        assert!(!looks_like_llm(
            "bash",
            "bash /home/seth/epyc/vllm-b70/run_vllm.sh"
        ));
        // A real invocation still matches, whether bare or as a full path.
        assert!(looks_like_llm(
            "llama-server",
            "/opt/bin/llama-server -m /models/Qwen3-4B-Q6_K.gguf -c 8192"
        ));
        assert!(looks_like_llm("vllm", "/opt/venv/bin/vllm serve /model"));
    }

    #[test]
    fn extract_model_equals_form() {
        let p = parse_cmdline("python3", "python3 serve.py --model=gpt2");
        assert_eq!(p.name, "gpt2");
    }

    #[test]
    fn vllm_phantoms_are_filtered() {
        // The real server: the bare `vllm` main process, with or without
        // an explicit --port (8000 is vLLM's default).
        assert!(!is_vllm_phantom(
            "vllm",
            "/opt/venv/bin/vllm serve /model --port 8000"
        ));
        assert!(!is_vllm_phantom("vllm", "/opt/venv/bin/vllm serve /model"));
        // Named helpers inherit the parent command line -- including
        // --port -- so the process name, not the arguments, decides.
        assert!(is_vllm_phantom(
            "VLLM::EngineCore",
            "/opt/venv/bin/vllm serve /model --port 8000"
        ));
        assert!(is_vllm_phantom(
            "VLLM::Worker_TP0",
            "/opt/venv/bin/vllm serve /model --port 8000"
        ));
        // A docker client or wrapper that merely mentions vllm in its
        // arguments is not a server.
        assert!(is_vllm_phantom(
            "docker",
            "docker run --rm --name steve image vllm serve /model --port 8000"
        ));
        assert!(is_vllm_phantom(
            "bash",
            "bash /home/seth/epyc/vllm-b70/run_vllm.sh"
        ));
        // The comm is rarely the literal "vllm": python entrypoints and
        // renamed mains are still the real server.
        assert!(!is_vllm_phantom(
            "python3",
            "/usr/bin/python3 -m vllm.entrypoints.openai.api_server --model /m"
        ));
        assert!(!is_vllm_phantom(
            "pt_main_thread",
            "/opt/venv/bin/vllm serve /model"
        ));
        // nvidia-smi reports the executable path, not the comm.
        assert!(!is_vllm_phantom(
            "/opt/venv/bin/vllm",
            "/opt/venv/bin/vllm serve /model"
        ));
        // An interpreter-launched container entrypoint: argv0 is python3
        // and there is no vllm.entrypoints token, but the comm is `vllm`.
        assert!(!is_vllm_phantom(
            "vllm",
            "/opt/venv/bin/python3 /opt/venv/bin/vllm serve /model --port 8000"
        ));
    }

    #[test]
    #[ignore = "live check: run on a host with real servers, e.g. docker run --pid:host"]
    fn detects_live_servers() {
        let models = detect_models();
        for m in &models {
            eprintln!(
                "detected: pid={} comm={} engine={} name={:?} port={:?} layers={} heads={} experts={}/{} path={:?} cmdline={}",
                m.pid, m.process_name, m.engine, m.name, m.port,
                m.n_layers(), m.n_heads(), m.n_experts_used(), m.n_experts(),
                m.path.as_ref().map(|p| p.display().to_string()),
                m.cmdline.chars().take(120).collect::<String>()
            );
        }
        assert!(
            !models.is_empty(),
            "no inference servers detected on this host"
        );
        // Topology must not fall back to the "1 layer" clamp when the
        // served model is a safetensors dir: either GGUF or HF config
        // metadata has to provide real numbers.
        assert!(
            models.iter().all(|m| m.n_layers() > 1),
            "layer count fell back to 1 — topology metadata missing"
        );
    }

    #[test]
    fn parse_vllm_serve_cmdline() {
        // argv[0] is a full path that must not be taken for the weights.
        let p = parse_cmdline(
            "vllm",
            "/opt/venv/bin/vllm serve /models/brain --port 8003 --max-model-len 40960 --served-model-name brain",
        );
        assert_eq!(p.engine, "vllm");
        assert_eq!(p.name, "brain");
        assert_eq!(p.path.as_deref(), Some(Path::new("/models/brain")));
        assert_eq!(p.port, Some(8003));
        assert_eq!(p.ctx_max, Some(40960));

        // Positional after unhandled flags: the flag's bare value must not
        // be taken for the weights either.
        let p = parse_cmdline(
            "vllm",
            "/opt/venv/bin/vllm serve --dtype float16 /models/qwen",
        );
        assert_eq!(p.path.as_deref(), Some(Path::new("/models/qwen")));
        assert_eq!(p.name, "qwen");

        // HuggingFace id as the positional.
        let p = parse_cmdline("vllm", "/opt/venv/bin/vllm serve Qwen/Qwen3-8B");
        assert_eq!(p.path.as_deref(), Some(Path::new("Qwen/Qwen3-8B")));
    }

    #[test]
    fn hf_config_ctx_reads_max_position_embeddings() {
        let dir = std::env::temp_dir().join("llm-visuals-test-hfcfg");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            "{\n  \"model_type\": \"qwen3\",\n  \"max_position_embeddings\": 40960,\n  \"vocab_size\": 151936\n}\n",
        )
        .unwrap();
        assert_eq!(hf_config_info(&dir).map(|g| g.ctx_train), Some(40960));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hf_config_reads_nested_text_config_and_experts() {
        let dir = std::env::temp_dir().join("llm-visuals-test-hfcfg-moe");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{
              "model_type": "qwen3_moe",
              "text_config": {
                "model_type": "qwen3_moe",
                "num_hidden_layers": 48,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "max_position_embeddings": 40960,
                "hidden_size": 2048
              }
            }"#,
        )
        .unwrap();
        let g = hf_config_info(&dir).expect("config");
        assert_eq!(g.n_layers, 48);
        assert_eq!(g.n_heads, 32);
        assert_eq!(g.n_kv_heads, 4);
        assert_eq!(g.n_experts, 128);
        assert_eq!(g.n_experts_used, 8);
        assert_eq!(g.ctx_train, 40960);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn strata_native_model_reads_the_checkpoint_config_beside_it() {
        let dir = std::env::temp_dir().join("llm-visuals-test-strata-native/Inkling-2-Mini");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{
              "model_type": "inkling2_loop",
              "text_config": {
                "model_type": "inkling2_loop_text",
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "hidden_size": 2304,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
              }
            }"#,
        )
        .unwrap();
        let g = strata_native_info(&dir.join("Inkling-2-Mini-SQ-15.strata")).expect("config");
        assert_eq!(g.n_layers, 24);
        assert_eq!(g.n_experts, 128);
        assert_eq!(g.n_experts_used, 8);
        assert_eq!(g.quant.as_deref(), Some("SQ-15"));
        let lp = g.layer_loop.expect("loop");
        assert_eq!((lp.start, lp.end, lp.passes), (6, 18, 3));
        assert_eq!(lp.visits(24), 48);
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }

    #[test]
    fn split_halves_become_a_tensor_split_by_host_gpu() {
        use crate::strata::SplitHalf::{Head, Tail};
        assert_eq!(
            split_from_halves(&[(Tail(12), 1), (Head(12), 0)], 24),
            Some(vec![12.0, 12.0])
        );
        assert_eq!(
            split_from_halves(&[(Head(8), 0), (Tail(8), 2)], 24),
            Some(vec![8.0, 0.0, 16.0])
        );
        // One half unseen, the halves disagree, or the head's card is later:
        // no split rather than a wrong one.
        assert_eq!(split_from_halves(&[(Head(12), 0)], 24), None);
        assert_eq!(split_from_halves(&[(Head(12), 0), (Tail(10), 1)], 24), None);
        assert_eq!(split_from_halves(&[(Head(12), 1), (Tail(12), 0)], 24), None);
        assert_eq!(split_from_halves(&[(Head(12), 0), (Tail(12), 1)], 0), None);
    }

    #[test]
    fn parse_sglang_launch_cmdline() {
        let cmd = "/usr/bin/python3 -m sglang.launch_server --model-path /models/Qwen3.8-27B --port 30000 --context-length 40960 --speculative-algorithm EAGLE --kv-cache-dtype fp8";
        assert!(looks_like_llm("python3", cmd));
        let p = parse_cmdline("python3", cmd);
        assert_eq!(p.engine, "sglang");
        assert_eq!(p.port, Some(30000));
        assert_eq!(p.ctx_max, Some(40960));
        assert_eq!(p.spec_type.as_deref(), Some("EAGLE"));
        assert!(p
            .path
            .as_deref()
            .is_some_and(|p| p.ends_with("Qwen3.8-27B")));

        // Default port when --port is omitted.
        let p = parse_cmdline(
            "python3",
            "python3 -m sglang.launch_server --model-path /models/qwen",
        );
        assert_eq!(p.port, Some(30000));
        assert!(looks_like_llm(
            "python3",
            "python3 -m sglang.launch_server --host 0.0.0.0"
        ));
    }

    #[test]
    fn sglang_workers_are_folded() {
        assert!(is_sglang_worker("sglang::scheduler"));
        assert!(is_sglang_worker("sglang::detokenizer"));
        assert!(!is_sglang_worker("python3"));
        // /proc/<pid>/stat: comm in parens, then state, then ppid.
        let stat =
            "4321 (sglang::scheduler) S 1200 1200 1200 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 0 0 0";
        assert_eq!(ppid_from_stat(stat), Some(1200));
    }

    #[test]
    fn fib_trie_local_ips_parsed() {
        // A real /proc/<pid>/net/fib_trie (docker bridge netns).
        let txt = "Local:\n  +-- 0.0.0.0/0 3 0 5\n     |-- 0.0.0.0\n        /0 universe UNICAST\n     +-- 127.0.0.0/8 2 0 2\n        +-- 127.0.0.0/31 1 0 0\n           |-- 127.0.0.0\n              /8 host LOCAL\n           |-- 127.0.0.1\n              /32 host LOCAL\n        |-- 127.255.255.255\n           /32 link BROADCAST\n     +-- 172.17.0.0/16 2 0 2\n        +-- 172.17.0.0/30 2 0 2\n           |-- 172.17.0.0\n              /16 link UNICAST\n           |-- 172.17.0.3\n              /32 host LOCAL\n        |-- 172.17.255.255\n           /32 link BROADCAST\nBroadcast:\n  +-- 0.0.0.0/0 2 0 2\n     |-- 255.255.255.255\n        /32 link BROADCAST\n";
        let ips = fib_local_ips(txt);
        assert!(ips.iter().any(|i| i == "127.0.0.1"));
        assert!(ips.iter().any(|i| i == "172.17.0.3"));
        // Subnet headers carry a /prefix, and other sections' addresses
        // must not leak in.
        assert!(!ips.iter().any(|i| i.contains('/')));
        assert!(!ips.iter().any(|i| i == "255.255.255.255"));
    }

    #[test]
    fn parse_endpoint_urls() {
        assert_eq!(
            parse_endpoint("http://localhost:7000/v1"),
            Ok(("127.0.0.1".into(), 7000, "/v1".into()))
        );
        assert_eq!(
            parse_endpoint("http://localhost:7000"),
            Ok(("127.0.0.1".into(), 7000, "".into()))
        );
        assert_eq!(
            parse_endpoint("localhost:7000/v1/"),
            Ok(("127.0.0.1".into(), 7000, "/v1".into()))
        );
        assert_eq!(
            parse_endpoint("7000"),
            Ok(("127.0.0.1".into(), 7000, "".into()))
        );
        assert_eq!(
            parse_endpoint("http://192.168.1.100:8000"),
            Ok(("192.168.1.100".into(), 8000, "".into()))
        );
        // IPv6 literal
        assert_eq!(
            parse_endpoint("http://[::1]:8000/v1"),
            Ok(("::1".into(), 8000, "/v1".into()))
        );
        // HTTPS rejection
        assert!(parse_endpoint("https://localhost:7000").is_err());
        // Invalid port
        assert!(parse_endpoint("localhost:99999").is_err());
    }

    #[test]
    fn parse_v1_models_response() {
        let json = r#"{"object":"list","data":[{"id":"LFM-2.6B-Longevity","object":"model","created":1789774371,"owned_by":"vllm","root":"/models/LFM-2.6B-Longevity-NVFP4","max_model_len":32768}]}"#;
        let (id, root, max_len, owned_by) = parse_v1_models_json(json).expect("models json");
        assert_eq!(id, "LFM-2.6B-Longevity");
        assert_eq!(root.as_deref(), Some("/models/LFM-2.6B-Longevity-NVFP4"));
        assert_eq!(max_len, Some(32768));
        assert_eq!(owned_by, "vllm");
    }

    #[test]
    fn detected_model_pid_zero_sentinel_and_key() {
        let m = DetectedModel {
            name: "test-model".into(),
            path: None,
            pid: 0,
            process_name: "vllm (:7000)".into(),
            engine: "vllm".into(),
            gpu_indices: vec![],
            mem_used_mb: 0,
            host: "127.0.0.1".into(),
            port: Some(7000),
            ctx_max: Some(4096),
            spec_type: None,
            n_gpu_layers: None,
            tensor_split: vec![],
            cmdline: "test --port 7000".into(),
            gguf: None,
            tensors: None,
            offload: None,
            vision: None,
            api_key: None,
        };
        assert_eq!(m.key(), (7000_u32) | 0x8000_0000);
        assert_eq!(format!("{m}"), "test-model (:7000 · vllm · GPU ? · 0 MB)");
    }

    #[test]
    fn basalt_pack_metadata_loads_like_a_gguf() {
        let dir = std::env::temp_dir().join(format!("llmv-md-basalt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.basalt");
        crate::gguf::tests::write_basalt_pack(
            &path,
            &serde_json::json!({
                "format": "basalt",
                "version": 2,
                "gguf_kv": {
                    "general.architecture": "qwen4exp",
                    "general.name": "T 35B",
                    "qwen4exp.block_count": 40,
                    "qwen4exp.expert_count": 256,
                    "qwen4exp.expert_used_count": 8,
                    "qwen4exp.attention.head_count": 16,
                    "qwen4exp.attention.head_count_kv": 2,
                    "qwen4exp.context_length": 1048576,
                    "qwen4exp.embedding_length": 2048
                }
            }),
        );
        let mut m = DetectedModel {
            name: "qwen4".into(),
            path: None,
            pid: 0,
            process_name: "basalt".into(),
            engine: "basalt".into(),
            gpu_indices: vec![0],
            mem_used_mb: 0,
            host: "127.0.0.1".into(),
            port: Some(30000),
            ctx_max: None,
            spec_type: None,
            n_gpu_layers: None,
            tensor_split: vec![],
            cmdline: String::new(),
            gguf: None,
            tensors: None,
            offload: None,
            vision: None,
            api_key: None,
        };
        super::load_gguf_metadata(&mut m, path.clone());
        std::fs::remove_dir_all(&dir).ok();
        let g = m.gguf.as_ref().expect("basalt meta loaded");
        assert_eq!(g.n_layers, 40);
        assert_eq!(g.n_experts, 256);
        assert_eq!(g.n_experts_used, 8);
        assert_eq!(m.n_heads(), 16);
        assert_eq!(m.ctx_max, None);
        // A BASALTMF pack has no GGUF tensor table to summarise.
        assert!(m.tensors.is_none());
        assert_eq!(m.path.as_deref(), Some(path.as_path()));
    }

    #[test]
    fn test_resolve_local_model_file_candidate() {
        let models_dir = PathBuf::from("./models");
        let _ = std::fs::create_dir_all(&models_dir);
        let test_file = models_dir.join("test_candidate_model.gguf");
        std::fs::write(&test_file, b"GGUF").unwrap();

        // Pass a non-existent path so is_file() is false, exercising bare-name
        // candidate resolution through the fallback directories (./models).
        let non_existent = Path::new("non_existent_dir/test_candidate_model");
        let resolved = resolve_local_model_file(non_existent, "test_candidate_model");
        assert_eq!(resolved.as_deref(), Some(test_file.as_path()));

        let _ = std::fs::remove_file(&test_file);
        // Only removes ./models if the test created it (it is then empty).
        let _ = std::fs::remove_dir(&models_dir);
    }

    #[test]
    fn test_resolve_model_path_preserves_directories() {
        let dir = std::env::temp_dir().join("test_container_model_dir");
        let _ = std::fs::create_dir_all(&dir);
        let config = dir.join("config.json");
        std::fs::write(&config, b"{}").unwrap();

        let resolved = resolve_model_path(0, &dir, "test_container_model");
        assert!(resolved.is_dir());
        assert_eq!(resolved, dir);

        let _ = std::fs::remove_file(config);
        let _ = std::fs::remove_dir(dir);
    }

    #[test]
    fn test_resolve_model_path_process_cwd() {
        let pid = std::process::id();
        let fname = "_test_cwd_resolution.gguf";
        let local_file = PathBuf::from(fname);
        std::fs::write(&local_file, b"GGUF").unwrap();

        let resolved = resolve_model_path(pid, &local_file, "test_cwd_model");
        assert!(resolved.is_file());
        assert!(resolved.ends_with(fname));

        let _ = std::fs::remove_file(local_file);
    }

    #[test]
    fn rustingstrata_launch_is_detected() {
        let cmd =
            "rustingstrata serve --model /m/qwen3.6-35b-a3b.gguf --addr 0.0.0.0:9123 --ctx 32768";
        assert!(super::looks_like_llm("rustingstrata", cmd));
        let m = super::parse_cmdline("rustingstrata", cmd);
        assert_eq!(m.engine, "rustingstrata");
        assert_eq!(m.port, Some(9123));
        // A wildcard bind still answers loopback.
        assert_eq!(m.host, "127.0.0.1");
        assert_eq!(m.ctx_max, Some(32768));
        assert_eq!(m.name, "qwen3.6-35b-a3b");

        let bare = super::parse_cmdline("rustingstrata", "rustingstrata");
        assert_eq!(bare.engine, "rustingstrata");
        assert_eq!(bare.port, Some(crate::rustingstrata::DEFAULT_PORT));

        // Its other verbs are not a server.
        assert!(!super::looks_like_llm(
            "rustingstrata",
            "rustingstrata stats"
        ));
    }

    #[test]
    fn model_list_meta_carries_the_context() {
        let (_, _, ctx, owned_by) = super::parse_v1_models_json(
            r#"{"object":"list","data":[{"id":"m","owned_by":"strata","meta":{"n_ctx":16384}}]}"#,
        )
        .unwrap();
        assert_eq!(ctx, Some(16384));
        assert_eq!(owned_by, "strata");
    }

    #[test]
    fn splash_server_is_detected_with_its_model_directory() {
        // What `splash serve` execs into, keeping the launcher's pid.
        let cmd = "/Users/u/splash/.venv/bin/python -u -P -m server.server \
            /Users/u/splash/install/models/qwen38 --model mlx-community/Qwen3.8-27B-4bit \
            --binary /Users/u/splash/build/splash --port 8001 \
            --serve-record /Users/u/Library/Caches/splash/serve-8001.json --host 0.0.0.0";
        assert!(super::looks_like_llm("python3.13", cmd));
        let m = super::parse_cmdline("python3.13", cmd);
        assert_eq!(m.engine, "splash");
        // A dotted version survives, where a file stem would cut it.
        assert_eq!(m.name, "Qwen3.8-27B-4bit");
        assert_eq!(
            m.path,
            Some(PathBuf::from("/Users/u/splash/install/models/qwen38"))
        );
        assert_eq!(m.port, Some(8001));
        assert_eq!(m.host, "127.0.0.1");

        // The launcher, still preparing the model: its port is the default
        // (or `SPLASH_PORT`, read from its environment once its pid is known).
        let launcher = "python3.13 -u /Users/u/splash/install/launcher.py serve \
            --model unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M";
        assert!(super::looks_like_llm("python3.13", launcher));
        let m = super::parse_cmdline("python3.13", launcher);
        assert_eq!(m.engine, "splash");
        assert_eq!(m.name, "Qwen4-35B-A3B-GGUF:Q4_K_M");
        assert_eq!(m.port, Some(crate::splash::DEFAULT_PORT));
        assert_eq!(m.path, None);

        // A UNIX socket has no port to poll.
        let m = super::parse_cmdline("python3.13", &format!("{cmd} --host unix:/tmp/s.sock"));
        assert_eq!(m.port, None);

        // The native engine is the server's child, not a model of its own.
        assert!(!super::looks_like_llm(
            "splash",
            "/Users/u/splash/build/splash serve-native /Users/u/splash/install/models/qwen38"
        ));
    }
}

#[cfg(test)]
mod nemo_chonk_cmdline_tests {
    #[test]
    fn native_nemo_cmdline_reads_model_and_context() {
        let cmd = "/opt/strata/engine/strata-nemochonk --serve --model /models/NemoChonk-Ultra.strata --ctx 524288 --vision /models/NemoChonk-Vision.strata --vision-mode cpu";
        let p = super::parse_cmdline("strata-nemochonk", cmd);
        assert_eq!(p.engine, "nemochonk");
        assert_eq!(p.ctx_max, Some(524288));
        assert_eq!(
            p.path,
            Some(std::path::PathBuf::from("/models/NemoChonk-Ultra.strata"))
        );
    }
}
