use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Architecture fields from a GGUF header (no tensors loaded).
#[derive(Debug, Clone, Default)]
pub struct GgufInfo {
    pub name: String,
    pub architecture: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub ctx_train: usize,
    #[allow(dead_code)]
    pub n_embd: usize,
    /// llama.cpp `nextn_predict_layers` (MTP draft depth). 0 if not MTP.
    pub n_mtp: usize,
    /// Hashed n-gram memory (llama.cpp "PLE / engrams"), if the model has one.
    pub engram: Option<Engram>,
    /// A checkpoint folder's quantization as its `config.json` states it
    /// (`4-bit`, `FP8`); a GGUF's is in its file name.
    pub quant: Option<String>,
    /// A looped model's recurrent core (`loop_config` in `config.json`):
    /// layers `[start, end)` run `passes` times per token.
    pub layer_loop: Option<LayerLoop>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerLoop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

impl LayerLoop {
    /// Layer visits per token over `n_layers`: the core counts `passes` times.
    pub fn visits(&self, n_layers: usize) -> usize {
        let core = self.end.min(n_layers).saturating_sub(self.start);
        n_layers - core + core * self.passes
    }
}

/// An engram module: a conditional-memory table indexed by hashing the last
/// `ngram_size` tokens, read once per token and added to the residual stream
/// at `layers`. llama.cpp stores it under the `<arch>.ple.*` keys and the
/// `per_layer_token_embd` tensor.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Engram {
    /// Transformer layers the memory is injected into.
    pub layers: Vec<usize>,
    /// Tokens hashed together for one lookup (3 = trigrams).
    pub ngram_size: usize,
    /// Hash heads per n-gram order; total heads = (ngram_size - 1) * this.
    pub heads_per_ngram: usize,
    /// Rows in the table: the sum of every head's vocabulary.
    pub n_slots: u64,
    /// Width of one row (`embedding_length_per_layer_input`).
    pub dim: usize,
}

impl Engram {
    pub fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }
}

impl GgufInfo {
    pub fn is_moe(&self) -> bool {
        self.n_experts > 1
    }
}

pub fn read_info(path: &Path) -> Result<GgufInfo, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = read_u32(&mut f)?;
    if version < 2 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let _n_tensors = read_u64(&mut f)?;
    let n_kv = read_u64(&mut f)? as usize;

    let mut map = Vec::with_capacity(n_kv.min(48));
    for _ in 0..n_kv {
        let key = read_string(&mut f)?;
        let ty = read_u32(&mut f)?;
        // Tokenizer tables are huge, so don't keep them. They are not always
        // last: a re-saved GGUF can put tokenizer.chat_template right after
        // general.architecture, so read past them rather than stopping.
        let val = read_value(&mut f, ty)?;
        if !key.starts_with("tokenizer.") {
            map.push((key, val));
        }
    }

    Ok(info_from_kv(&map, path))
}

/// The architecture fields every reader shares: a GGUF header and a
/// `.basalt` pack's `meta` section both end up as this key-value map.
fn info_from_kv(map: &[(String, Val)], path: &Path) -> GgufInfo {
    let architecture = kv_str(map, "general.architecture").unwrap_or_default();
    let prefix = if architecture.is_empty() {
        String::new()
    } else {
        format!("{architecture}.")
    };

    let n_layers = kv_usize(map, &format!("{prefix}block_count"))
        .or_else(|| kv_usize(map, "llama.block_count"))
        .unwrap_or(0);
    // Per-layer head counts (Hy4-Flash mixes 32- and 64-head layers) come as
    // an array; the widest layer stands for the model.
    let n_heads = kv_usize(map, &format!("{prefix}attention.head_count"))
        .or_else(|| {
            kv_arr(map, &format!("{prefix}attention.head_count"))
                .into_iter()
                .max()
                .map(|n| n as usize)
        })
        .unwrap_or(0);
    let n_kv_heads = kv_usize(map, &format!("{prefix}attention.head_count_kv")).unwrap_or(n_heads);
    let n_experts = kv_usize(map, &format!("{prefix}expert_count")).unwrap_or(0);
    let n_experts_used = kv_usize(map, &format!("{prefix}expert_used_count")).unwrap_or(0);
    let ctx_train = kv_usize(map, &format!("{prefix}context_length")).unwrap_or(0);
    let n_embd = kv_usize(map, &format!("{prefix}embedding_length")).unwrap_or(0);
    let n_mtp = kv_usize(map, &format!("{prefix}nextn_predict_layers")).unwrap_or(0);
    let engram = kv_usize(map, &format!("{prefix}ple.ngram_size"))
        .filter(|&n| n > 0)
        .map(|ngram_size| Engram {
            layers: kv_arr(map, &format!("{prefix}ple.layers"))
                .into_iter()
                .map(|v| v as usize)
                .collect(),
            ngram_size,
            heads_per_ngram: kv_usize(map, &format!("{prefix}ple.heads_per_ngram")).unwrap_or(0),
            n_slots: kv_arr(map, &format!("{prefix}ple.head_vocab_sizes"))
                .iter()
                .sum(),
            dim: kv_usize(map, &format!("{prefix}embedding_length_per_layer_input")).unwrap_or(0),
        });
    let name = kv_str(map, "general.name")
        .or_else(|| kv_str(map, "general.basename"))
        .unwrap_or_else(|| {
            path.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        });

    GgufInfo {
        name,
        architecture,
        n_layers,
        n_heads,
        n_kv_heads,
        n_experts,
        n_experts_used,
        ctx_train,
        n_embd,
        n_mtp,
        engram,
        quant: None,
        layer_loop: None,
    }
}

/// A `.basalt` pack (BASALTMF v2) keeps the same architecture key-values a
/// GGUF header would, flattened into the `meta` section's JSON under
/// `gguf_kv`. Read them so the layers/experts panels fill for Basalt
/// servers, whose command line never names the pack.
pub fn read_basalt_meta(path: &Path) -> Result<GgufInfo, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut head = [0u8; 64];
    f.read_exact(&mut head).map_err(|e| e.to_string())?;
    if &head[..8] != b"BASALTMF" {
        return Err("not a BASALTMF file".into());
    }
    let version = u32::from_le_bytes(head[8..12].try_into().unwrap());
    if version != 2 {
        return Err(format!("unsupported BASALTMF version {version}"));
    }
    const MAX_BASALT_SECTIONS: u32 = 1024;
    const MAX_BASALT_META_BYTES: u64 = 64 * 1024 * 1024;
    let file_len = f.metadata().map_err(|e| e.to_string())?.len();
    let n_sections = u32::from_le_bytes(head[12..16].try_into().unwrap());
    if n_sections > MAX_BASALT_SECTIONS {
        return Err(format!(
            "BASALTMF file has too many sections ({n_sections})"
        ));
    }
    // The section table follows the header: 128-byte entries of
    // (name[64], offset u64, size u64, sha256[32], reserved[16]).
    let mut meta: Option<(u64, u64)> = None;
    for i in 0..n_sections {
        let mut entry = [0u8; 128];
        f.seek(SeekFrom::Start(64 + i as u64 * 128))
            .map_err(|e| e.to_string())?;
        f.read_exact(&mut entry).map_err(|e| e.to_string())?;
        let name = String::from_utf8_lossy(&entry[..64]);
        if name.trim_end_matches('\0') == "meta" {
            let off = u64::from_le_bytes(entry[64..72].try_into().unwrap());
            let size = u64::from_le_bytes(entry[72..80].try_into().unwrap());
            meta = Some((off, size));
            break;
        }
    }
    let (off, size) = meta.ok_or("BASALTMF file has no meta section")?;
    if size > MAX_BASALT_META_BYTES || off.checked_add(size).is_none_or(|end| end > file_len) {
        return Err(format!(
            "BASALTMF meta section out of bounds (off={off}, size={size})"
        ));
    }
    let mut buf = vec![0u8; size as usize];
    f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    let kv = v
        .get("gguf_kv")
        .and_then(|g| g.as_object())
        .ok_or("meta section has no gguf_kv object")?;
    let mut map = Vec::with_capacity(kv.len());
    for (k, val) in kv {
        // Tokenizer tables are huge and say nothing about the architecture.
        if k.starts_with("tokenizer.") {
            continue;
        }
        map.push((k.clone(), json_val(val)));
    }
    Ok(info_from_kv(&map, path))
}

fn json_val(v: &serde_json::Value) -> Val {
    use serde_json::Value as J;
    match v {
        J::String(s) => Val::S(s.clone()),
        J::Number(n) => {
            if let Some(u) = n.as_u64() {
                Val::U(u)
            } else if let Some(i) = n.as_i64() {
                Val::I(i)
            } else {
                Val::F(n.as_f64().unwrap_or(0.0))
            }
        }
        J::Bool(b) => Val::B(*b),
        J::Array(a) if a.len() <= 256 => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                match x {
                    J::Number(n) => {
                        if let Some(u) = n.as_u64() {
                            out.push(u)
                        } else if let Some(i) = n.as_i64() {
                            out.push(i.max(0) as u64)
                        }
                    }
                    _ => {}
                }
            }
            Val::Arr(out)
        }
        _ => Val::Other,
    }
}

/// Where the bytes of a GGUF live: total, expert (MoE) tensors, the token
/// embedding table, and per-block totals. Sizes come from the gap between
/// consecutive tensor offsets, so no quantisation type table is needed.
#[derive(Debug, Clone, Default)]
pub struct TensorSummary {
    pub total_bytes: u64,
    /// `ffn_*_exps` tensors: only `n_experts_used / n_experts` of these are
    /// touched per token.
    pub expert_bytes: u64,
    /// `token_embd`: a row lookup, not a matmul, so it is not streamed per token.
    pub embd_bytes: u64,
    /// `per_layer_token_embd`: the engram table, also a row lookup per token.
    pub engram_bytes: u64,
    /// Bytes per transformer block (`blk.N.*`), indexed by N.
    pub block_bytes: Vec<u64>,
    pub n_tensors: usize,
    /// True when the table came from safetensors shard headers rather than a
    /// GGUF tensor table: the file bytes are exact, the bytes-per-token
    /// projection is an estimate and the UI labels it `est`.
    pub estimated: bool,
}

impl TensorSummary {
    /// Weight bytes read to produce one token (or one verification step of a
    /// speculative decoder): everything except the embedding lookup, with the
    /// expert tensors scaled by the routed fraction.
    pub fn active_bytes_per_token(&self, n_experts: usize, n_experts_used: usize) -> u64 {
        let dense = self
            .total_bytes
            .saturating_sub(self.expert_bytes)
            .saturating_sub(self.embd_bytes)
            .saturating_sub(self.engram_bytes);
        let experts = if n_experts > 0 && n_experts_used > 0 && n_experts_used < n_experts {
            (self.expert_bytes as f64 * n_experts_used as f64 / n_experts as f64) as u64
        } else {
            self.expert_bytes
        };
        dense + experts
    }
}

/// Sibling shards of a split GGUF (`name-00001-of-00003.gguf`), the given
/// file first. A file without the split suffix is its own single shard.
pub fn split_shards(path: &Path) -> Vec<std::path::PathBuf> {
    let Some(stem) = path.file_name().and_then(|n| n.to_str()) else {
        return vec![path.to_path_buf()];
    };
    // "<base>-<n>-of-<total>.gguf"
    let parse = || -> Option<(String, usize, usize, usize)> {
        let base = stem.strip_suffix(".gguf")?;
        let (head, total) = base.rsplit_once("-of-")?;
        let (name, n) = head.rsplit_once('-')?;
        let width = n.len();
        Some((
            name.to_string(),
            n.parse().ok()?,
            total.parse().ok()?,
            width,
        ))
    };
    let Some((name, n, total, width)) = parse() else {
        return vec![path.to_path_buf()];
    };
    if total == 0 || total > 256 || n == 0 || n > total {
        return vec![path.to_path_buf()];
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut out = vec![path.to_path_buf()];
    for i in 1..=total {
        if i == n {
            continue;
        }
        let p = dir.join(format!("{name}-{i:0width$}-of-{total:0width$}.gguf"));
        if p.exists() {
            out.push(p);
        }
    }
    out
}

/// Tensor byte layout of a model. A split GGUF is summed over every shard
/// found next to `path`; the first shard usually holds only the header.
pub fn read_tensor_summary(path: &Path) -> Result<TensorSummary, String> {
    Ok(summarize_tensors(&read_tensor_table(path)?))
}

/// Every tensor of a model with its size in bytes, across all shards.
pub fn read_tensor_table(path: &Path) -> Result<Vec<(String, u64)>, String> {
    let mut out = Vec::new();
    for shard in split_shards(path) {
        out.extend(read_tensor_table_one(&shard)?);
    }
    Ok(out)
}

/// The byte layout of a tensor table.
pub fn summarize_tensors(table: &[(String, u64)]) -> TensorSummary {
    let mut out = TensorSummary {
        n_tensors: table.len(),
        ..Default::default()
    };
    for (name, size) in table {
        let size = *size;
        out.total_bytes += size;
        if name.contains("_exps") {
            out.expert_bytes += size;
        }
        if name.starts_with("token_embd") {
            out.embd_bytes += size;
        }
        if name.starts_with("per_layer_token_embd") {
            out.engram_bytes += size;
        }
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some(n) = rest.split('.').next().and_then(|n| n.parse::<usize>().ok()) {
                if n < 4096 {
                    if out.block_bytes.len() <= n {
                        out.block_bytes.resize(n + 1, 0);
                    }
                    out.block_bytes[n] += size;
                }
            }
        }
    }
    out
}

/// Walk the whole header (including tokenizer arrays) to reach the tensor
/// info table. Takes ~100 ms on a 25 GB file; call it once per detection.
fn read_tensor_table_one(path: &Path) -> Result<Vec<(String, u64)>, String> {
    let file_len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = read_u32(&mut f)?;
    if version < 2 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = read_u64(&mut f)? as usize;
    let n_kv = read_u64(&mut f)? as usize;
    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = read_string(&mut f)?;
        let ty = read_u32(&mut f)?;
        let val = read_value(&mut f, ty)?;
        if key == "general.alignment" {
            if let Val::U(a) = val {
                if a > 0 {
                    alignment = a;
                }
            }
        }
    }
    let mut tensors: Vec<(String, u64)> = Vec::with_capacity(n_tensors.min(4096));
    for _ in 0..n_tensors {
        let name = read_string(&mut f)?;
        let n_dims = read_u32(&mut f)?;
        if n_dims > 8 {
            return Err("bad tensor dimension count".into());
        }
        for _ in 0..n_dims {
            let _ = read_u64(&mut f)?;
        }
        let _ty = read_u32(&mut f)?;
        let offset = read_u64(&mut f)?;
        tensors.push((name, offset));
    }
    let header_end = f.stream_position().map_err(|e| e.to_string())?;
    let data_start = (header_end + alignment - 1) / alignment * alignment;
    let data_len = file_len.saturating_sub(data_start);
    tensors.sort_by_key(|(_, off)| *off);
    let mut out = Vec::with_capacity(tensors.len());
    for i in 0..tensors.len() {
        let next = tensors.get(i + 1).map(|(_, o)| *o).unwrap_or(data_len);
        let size = next.saturating_sub(tensors[i].1);
        out.push((std::mem::take(&mut tensors[i].0), size));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum Val {
    U(u64),
    I(i64),
    F(f64),
    #[allow(dead_code)]
    B(bool),
    S(String),
    /// Short numeric array (long ones, e.g. tokenizer tables, are skipped).
    Arr(Vec<u64>),
    Other,
}

fn kv_str(map: &[(String, Val)], key: &str) -> Option<String> {
    map.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Val::S(s) => Some(s.clone()),
            _ => None,
        })
}

fn kv_usize(map: &[(String, Val)], key: &str) -> Option<usize> {
    map.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Val::U(n) => Some(*n as usize),
            Val::I(n) if *n >= 0 => Some(*n as usize),
            Val::F(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        })
}

fn kv_arr(map: &[(String, Val)], key: &str) -> Vec<u64> {
    map.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Val::Arr(a) => Some(a.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

fn read_u32(f: &mut File) -> Result<u32, String> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> Result<u64, String> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(f: &mut File) -> Result<String, String> {
    let n = read_u64(f)? as usize;
    if n > 1_000_000 {
        return Err("GGUF string too large".into());
    }
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_value(f: &mut File, ty: u32) -> Result<Val, String> {
    match ty {
        0 => Ok(Val::U(read_exact_n::<1>(f)?[0] as u64)),
        1 => Ok(Val::I(read_exact_n::<1>(f)?[0] as i8 as i64)),
        2 => {
            let b = read_exact_n::<2>(f)?;
            Ok(Val::U(u16::from_le_bytes(b) as u64))
        }
        3 => {
            let b = read_exact_n::<2>(f)?;
            Ok(Val::I(i16::from_le_bytes(b) as i64))
        }
        4 => Ok(Val::U(read_u32(f)? as u64)),
        5 => Ok(Val::I(read_u32(f)? as i32 as i64)),
        6 => {
            let b = read_exact_n::<4>(f)?;
            Ok(Val::F(f32::from_le_bytes(b) as f64))
        }
        7 => Ok(Val::B(read_exact_n::<1>(f)?[0] != 0)),
        8 => Ok(Val::S(read_string(f)?)),
        9 => read_array(f),
        10 => Ok(Val::U(read_u64(f)?)),
        11 => {
            let b = read_exact_n::<8>(f)?;
            Ok(Val::I(i64::from_le_bytes(b)))
        }
        12 => {
            let b = read_exact_n::<8>(f)?;
            Ok(Val::F(f64::from_le_bytes(b)))
        }
        _ => Err(format!("unknown GGUF value type {ty}")),
    }
}

fn read_exact_n<const N: usize>(f: &mut File) -> Result<[u8; N], String> {
    let mut b = [0u8; N];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}

/// Keep small integer arrays (layer lists, table sizes); skip everything else.
fn read_array(f: &mut File) -> Result<Val, String> {
    let at = read_u32(f)?;
    let n = read_u64(f)?;
    let keep = n <= 256 && matches!(at, 0..=5 | 10 | 11);
    let mut out = Vec::with_capacity(if keep { n as usize } else { 0 });
    for _ in 0..n {
        let v = read_value(f, at)?;
        if keep {
            match v {
                Val::U(u) => out.push(u),
                Val::I(i) => out.push(i.max(0) as u64),
                _ => {}
            }
        }
    }
    Ok(if keep { Val::Arr(out) } else { Val::Other })
}

/// Which GPU a layer lives on given llama.cpp `--tensor-split` percentages,
/// or — when no split is given — spread over the model's own GPUs
/// (`gpu_indices` from detection; empty means "unknown, assume GPU 0").
pub fn layer_device(layer: usize, n_layers: usize, split: &[f32], gpu_indices: &[u32]) -> usize {
    if n_layers == 0 {
        return 0;
    }
    if split.is_empty() {
        if gpu_indices.is_empty() {
            return 0;
        }
        // Even layer distribution over the serving GPUs (vLLM pipeline
        // parallelism style). A single-GPU server maps every layer to it.
        let idx = layer * gpu_indices.len() / n_layers;
        return gpu_indices[idx.min(gpu_indices.len() - 1)] as usize;
    }
    let total: f32 = split.iter().copied().sum::<f32>().max(1.0);
    let t = (layer as f32 + 0.5) / n_layers as f32 * total;
    let mut acc = 0.0;
    for (i, s) in split.iter().enumerate() {
        acc += *s;
        if t <= acc {
            return i;
        }
    }
    split.len() - 1
}

#[allow(dead_code)]
pub fn skip_rest(f: &mut File) -> Result<(), String> {
    f.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn tensor_split_63_37() {
        let split = [63.0, 37.0];
        assert_eq!(layer_device(0, 41, &split, &[]), 0);
        assert_eq!(layer_device(25, 41, &split, &[]), 0);
        assert_eq!(layer_device(40, 41, &split, &[]), 1);
    }

    #[test]
    fn single_gpu_server_pins_all_layers() {
        // exl3xpu-style: no tensor-split, one card (ZE_AFFINITY_MASK=2).
        assert_eq!(layer_device(0, 64, &[], &[2]), 2);
        assert_eq!(layer_device(63, 64, &[], &[2]), 2);
    }

    #[test]
    fn no_split_no_placement_falls_back_to_gpu0() {
        assert_eq!(layer_device(10, 64, &[], &[]), 0);
    }

    #[test]
    fn pipeline_even_distribution_over_own_gpus() {
        // 64 layers over GPUs 1,2 → 32 each, in gpu_indices order.
        assert_eq!(layer_device(0, 64, &[], &[1, 2]), 1);
        assert_eq!(layer_device(31, 64, &[], &[1, 2]), 1);
        assert_eq!(layer_device(32, 64, &[], &[1, 2]), 2);
        assert_eq!(layer_device(63, 64, &[], &[1, 2]), 2);
    }

    #[test]
    /// Set LLM_VISUALS_TEST_GGUF to a local MoE GGUF to exercise the reader
    /// against a real file; skipped otherwise.
    fn read_local_gguf_if_configured() {
        let Ok(p) = std::env::var("LLM_VISUALS_TEST_GGUF") else {
            return;
        };
        let path = Path::new(&p);
        if !path.exists() {
            return;
        }
        let info = read_info(path).expect("gguf header");
        eprintln!("{info:?}");
        assert!(info.n_layers > 0);
        assert!(info.n_heads > 0);
        assert!(!info.architecture.is_empty());
        let t = read_tensor_summary(path).expect("tensor table");
        eprintln!(
            "{} shards, {} tensors, {:.1} GB, engram {:.1} GB",
            split_shards(path).len(),
            t.n_tensors,
            t.total_bytes as f64 / 1e9,
            t.engram_bytes as f64 / 1e9
        );
        let file_len: u64 = split_shards(path)
            .iter()
            .map(|p| std::fs::metadata(p).unwrap().len())
            .sum();
        // Every byte of the data section belongs to some tensor.
        assert!(t.total_bytes > file_len / 2 && t.total_bytes <= file_len);
        // block_count may or may not include the MTP/nextn blocks.
        assert!(
            t.block_bytes.len() >= info.n_layers
                && t.block_bytes.len() <= info.n_layers + info.n_mtp + 1
        );
        if info.is_moe() {
            assert!(t.expert_bytes > t.total_bytes / 2);
        }
        assert!(t.active_bytes_per_token(info.n_experts, info.n_experts_used) < t.total_bytes);
    }

    /// Write a minimal GGUF header (no tensors) with the given KV pairs.
    fn write_header(path: &Path, kvs: &[(&str, u32, Vec<u8>)]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, v) in kvs {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(v);
        }
        std::fs::write(path, b).unwrap();
    }

    fn gguf_str(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn tokenizer_key_before_architecture_keys() {
        // Re-saved GGUFs (chat-template fixes) can carry tokenizer.chat_template
        // right after general.architecture, ahead of the shape keys.
        let dir = std::env::temp_dir().join(format!("llmv-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        write_header(
            &path,
            &[
                ("general.architecture", 8, gguf_str("deepseek4")),
                ("tokenizer.chat_template", 8, gguf_str("{{ messages }}")),
                ("deepseek4.block_count", 4, 43u32.to_le_bytes().to_vec()),
                ("deepseek4.expert_count", 4, 256u32.to_le_bytes().to_vec()),
                (
                    "deepseek4.expert_used_count",
                    4,
                    6u32.to_le_bytes().to_vec(),
                ),
            ],
        );
        let info = read_info(&path).expect("gguf header");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(info.n_layers, 43);
        assert_eq!(info.n_experts, 256);
        assert_eq!(info.n_experts_used, 6);
        assert!(info.is_moe());
    }

    #[test]
    fn split_shards_names_siblings() {
        let one = split_shards(Path::new("/nope/model.gguf"));
        assert_eq!(one.len(), 1);
        // Missing siblings are skipped, the named shard is kept first.
        let s = split_shards(Path::new("/nope/m-00002-of-00003.gguf"));
        assert_eq!(s.len(), 1);
        assert!(s[0].ends_with("m-00002-of-00003.gguf"));
    }

    #[test]
    fn summary_sorts_a_table_into_its_kinds() {
        let table: Vec<(String, u64)> = [
            ("token_embd.weight", 50),
            ("blk.0.attn_q.weight", 10),
            ("blk.0.ffn_up_exps.weight", 400),
            ("blk.1.ffn_down_exps.weight", 400),
            ("per_layer_token_embd.weight", 30),
            ("output.weight", 50),
        ]
        .iter()
        .map(|(n, s)| (n.to_string(), *s))
        .collect();
        let t = summarize_tensors(&table);
        assert_eq!(t.total_bytes, 940);
        assert_eq!(t.expert_bytes, 800);
        assert_eq!(t.embd_bytes, 50);
        assert_eq!(t.engram_bytes, 30);
        assert_eq!(t.block_bytes, vec![410, 400]);
        assert_eq!(t.n_tensors, 6);
    }

    #[test]
    fn active_bytes_scales_experts_only() {
        let t = TensorSummary {
            total_bytes: 1000,
            expert_bytes: 800,
            embd_bytes: 50,
            engram_bytes: 0,
            block_bytes: vec![],
            n_tensors: 3,
            estimated: false,
        };
        assert_eq!(t.active_bytes_per_token(0, 0), 950);
        assert_eq!(t.active_bytes_per_token(256, 8), 150 + 25);
    }

    /// A minimal BASALTMF v2 pack: 64-byte header, one section table entry,
    /// then the `meta` JSON. Mirrors `tools/model_file.py`'s layout.
    pub(crate) fn write_basalt_pack(path: &Path, meta: &serde_json::Value) {
        let json = serde_json::to_vec(meta).unwrap();
        let data_off = 64 + 128;
        let mut b = Vec::new();
        b.extend_from_slice(b"BASALTMF");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(data_off + json.len() as u64).to_le_bytes());
        b.extend_from_slice(&[0u8; 40]);
        let mut name = [0u8; 64];
        name[..4].copy_from_slice(b"meta");
        b.extend_from_slice(&name);
        b.extend_from_slice(&(data_off as u64).to_le_bytes());
        b.extend_from_slice(&(json.len() as u64).to_le_bytes());
        b.extend_from_slice(&[0u8; 32]);
        b.extend_from_slice(&[0u8; 16]);
        b.extend_from_slice(&json);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn basalt_pack_meta_feeds_the_same_panels() {
        let dir = std::env::temp_dir().join(format!("llmv-basalt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.basalt");
        write_basalt_pack(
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
                    "qwen4exp.embedding_length": 2048,
                    "qwen4exp.ple.ngram_size": 3,
                    "qwen4exp.ple.layers": [1],
                    "qwen4exp.ple.heads_per_ngram": 8,
                    "qwen4exp.ple.head_vocab_sizes": [100, 200],
                    "qwen4exp.embedding_length_per_layer_input": 128,
                    "tokenizer.ggml.model": "bpe"
                }
            }),
        );
        let info = read_basalt_meta(&path).expect("basalt meta");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(info.architecture, "qwen4exp");
        assert_eq!(info.name, "T 35B");
        assert_eq!(info.n_layers, 40);
        assert_eq!(info.n_heads, 16);
        assert_eq!(info.n_kv_heads, 2);
        assert_eq!(info.n_experts, 256);
        assert_eq!(info.n_experts_used, 8);
        assert!(info.is_moe());
        assert_eq!(info.ctx_train, 1048576);
        let e = info.engram.expect("engram");
        assert_eq!(e.ngram_size, 3);
        assert_eq!(e.layers, vec![1]);
        assert_eq!(e.heads_per_ngram, 8);
        assert_eq!(e.n_slots, 300);
        assert_eq!(e.dim, 128);
    }

    #[test]
    fn basalt_pack_rejects_foreign_files() {
        let dir = std::env::temp_dir().join(format!("llmv-basalt2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x.basalt");
        std::fs::write(&path, b"NOTBASALTMF....").unwrap();
        assert!(read_basalt_meta(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn basalt_pack_rejects_corrupt_header_bounds() {
        let dir = std::env::temp_dir().join(format!("llmv-basalt3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Huge section count rejected before looping.
        let path = dir.join("sections.basalt");
        let mut b = Vec::new();
        b.extend_from_slice(b"BASALTMF");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        b.extend_from_slice(&[0u8; 48]);
        std::fs::write(&path, &b).unwrap();
        assert!(read_basalt_meta(&path).is_err());

        // Meta section size past EOF rejected before allocating.
        let path2 = dir.join("size.basalt");
        let mut b2 = Vec::new();
        b2.extend_from_slice(b"BASALTMF");
        b2.extend_from_slice(&2u32.to_le_bytes());
        b2.extend_from_slice(&1u32.to_le_bytes());
        b2.extend_from_slice(&[0u8; 48]);
        let mut name = [0u8; 64];
        name[..4].copy_from_slice(b"meta");
        b2.extend_from_slice(&name);
        b2.extend_from_slice(&192u64.to_le_bytes());
        b2.extend_from_slice(&(128u64 << 20).to_le_bytes());
        b2.extend_from_slice(&[0u8; 48]);
        std::fs::write(&path2, &b2).unwrap();
        assert!(read_basalt_meta(&path2).is_err());

        std::fs::remove_dir_all(&dir).ok();
    }
}
