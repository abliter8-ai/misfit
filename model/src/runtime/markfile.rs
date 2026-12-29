//! markfile.rs - a server's saved states on disk: the system prompt's (torc-server's sysmark) and whole chats' (saved
//! when the server is idle), each written and read by Model::mark_save / mark_load. Each machine keeps its own layers'
//! half in TORC_MARK_DIR (by default `marks` next to the executable), one file per key (the model's identity, the
//! layers, the positions and the tokens: see Model::mark_key), with at most TORC_MARKS files (default 16, the oldest
//! removed; 0 keeps none and reads nothing).
//!
//! The file holds "TORCMRK1", the model's identity (u64), layers l0 / l1 and the positions (u32 each), the payload's
//! length (u64) and its BLAKE3 hash (32 bytes), then the payload (Model::state_bytes). A file that does not match all
//! of these is not loaded.

use std::path::PathBuf;

const MAGIC: &[u8; 8] = b"TORCMRK1";

/// The switches that change the numbers a state holds, so that the same tokens read with another value of one leave
/// another state. A new switch of that kind (SWITCHES.md: "not bit-identical", "changes the bits") belongs here.
const NUMERICS: [&str; 39] = [
    // the fast modes and what each of them turns on, which can also be set alone (lib.rs set_modes)
    "TORC_CPU_FAST",
    "TORC_QSA_IX",
    "TORC_ATTN_Q8",
    "TORC_ATTN_Q8_F16",
    "TORC_MIX_PLANES",
    "TORC_REC_SIGMA",
    "TORC_ATTN_FAST",
    "TORC_TAIL_SKIP",
    // the rounding tests, the reference paths and the cache's format
    "TORC_ATTN_EXACT",
    "TORC_ROUTER_F32",
    "TORC_REC_F32",
    "TORC_GDN_CHUNK",
    "TORC_MIX",
    "TORC_KV16",
    "TORC_KV",
    // the GPU and NPU tiers, and which rows the NPU computes and in what form
    "TORC_QWEN3VL_ROPE",
    "TORC_GPU_ATTN",
    "TORC_FITQ2_BACKEND",
    "TORC_METAL_GRAPH",
    "TORC_NPU",
    "TORC_NPU_HOT",
    "TORC_NPU_HOT_MB",
    "TORC_NPU_HOT_MIN",
    "TORC_NPU_MIN_N",
    "TORC_NPU_MAX_MB",
    "TORC_NPU_ROUTER",
    "TORC_NPU_EXACT",
    "TORC_NPU_NATIVE",
    "TORC_NPU_LAYER",
    "TORC_NPU_PIPE",
    "TORC_NPU_ATT_SPAN",
    "TORC_NPU_PROFILE",
    "TORC_GEMMA_NPU",
    // TP / FITQ2 dense-cache / disk-mark topology switches
    "TORC_TP_WIRE",
    "TORC_TP_WIRE_PREFILL",
    "TORC_TP_MODE",
    "TORC_FITQ2_DENSE_CACHE",
    "TORC_NEMO_DISK_MARKS",
    // not a number but the state's shape: without drafts it lacks the MTP block's rows
    "TORC_MTP",
];

/// This machine's build and the settings that change its numbers (the executable's size and time, NUMERICS, and
/// TORC_NGRAM_IDMAP and TORC_MTP_FILE with their files' size and time), folded into the identity a file is checked
/// against. So a state saved by another build, with the NPU, a GPU tier or a fast mode switched, with another id map or
/// with another MTP file is never read: a sequence resumed from it would not give the tokens of a fresh read (a GPU's
/// products, for example, are not the CPU's bits). TORC_MTP is in it too: a server without drafts saves a state without
/// the MTP block's rows, and one with drafts that read it would draft over nothing. With the NPU, whether the experts
/// come through the expert cache counts as well (the CPU then runs the ones the NPU has otherwise), and that can differ
/// from one start to the next with the memory that is free (Weights::load_with).
fn fingerprint() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let streamed = crate::switches::on("TORC_NPU") && !crate::tune::resident();
    *F.get_or_init(|| fingerprint_of(crate::switches::get)) ^ if streamed { 0x5EAD_E000_57EA_3ED1 } else { 0 }
}

/// fingerprint for the switch values `get` gives.
fn fingerprint_of(get: impl Fn(&str) -> Option<String>) -> u64 {
    let mut h = blake3::Hasher::new();
    if let Some(m) = std::env::current_exe().ok().and_then(|p| std::fs::metadata(p).ok()) {
        h.update(&m.len().to_le_bytes());
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        h.update(&t.to_le_bytes());
    }
    for v in NUMERICS {
        h.update(v.as_bytes());
        h.update(get(v).unwrap_or_default().as_bytes());
        h.update(&[0]);
    }
    // a file-valued setting: the file may change under the same name
    for v in ["TORC_NGRAM_IDMAP", "TORC_MTP_FILE"] {
        let p = get(v).unwrap_or_default();
        h.update(v.as_bytes());
        h.update(p.as_bytes());
        h.update(&[0]);
        if let Ok(m) = std::fs::metadata(&p) {
            h.update(&m.len().to_le_bytes());
            let t =
                m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            h.update(&t.to_le_bytes());
        }
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

const MAX_MARK_READ_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_TOK_READ_BYTES: u64 = 64 * 1024 * 1024;

/// How many files a machine keeps (TORC_MARKS, default 16; 0 turns it off).
pub fn keep() -> usize {
    crate::switches::num("TORC_MARKS").unwrap_or(16)
}

/// How many pinned immutable profile checkpoints a machine keeps (TORC_PROFILE_MARKS, default 64; 0 turns it off).
pub fn profile_keep() -> usize {
    crate::switches::num("TORC_PROFILE_MARKS").unwrap_or(64)
}

/// Byte budget for the pinned profile pool (TORC_PROFILE_MAX_MB, default 6144 MiB).
pub fn profile_max_bytes() -> u64 {
    crate::switches::num::<u64>("TORC_PROFILE_MAX_MB").unwrap_or(6144) * 1024 * 1024
}

fn dir() -> PathBuf {
    match crate::switches::get("TORC_MARK_DIR") {
        Some(d) => PathBuf::from(d),
        None => std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|p| p.join("marks")))
            .unwrap_or_else(|| PathBuf::from("marks")),
    }
}

fn pinned_dir() -> PathBuf {
    dir().join("pinned")
}

fn ensure_private_dir(d: &PathBuf) -> std::io::Result<()> {
    std::fs::create_dir_all(d)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn set_private_file(p: &PathBuf) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = p;
}

fn path_in(d: &PathBuf, key: u64, who: &str) -> PathBuf {
    d.join(format!("{key:016x}-{who}.mark"))
}

fn path(key: u64, who: &str) -> PathBuf {
    path_in(&dir(), key, who)
}

pub fn exists(key: u64, who: &str) -> bool {
    keep() > 0 && path(key, who).is_file()
}

pub fn exists_pinned(key: u64, who: &str) -> bool {
    profile_keep() > 0 && path_in(&pinned_dir(), key, who).is_file()
}

/// Writes the file (through a temporary name, so a crash never leaves half a file), then keeps the newest keep() files.
pub fn save(key: u64, who: &str, ident: u64, l0: u32, l1: u32, npos: u32, payload: &[u8]) -> std::io::Result<()> {
    let k = keep();
    if k == 0 {
        return Ok(());
    }
    save_in(&dir(), key, who, ident, l0, l1, npos, payload, k, None)
}

/// Saves an immutable pinned profile checkpoint in `pinned/` with separate retention & byte budget.
pub fn save_pinned(key: u64, who: &str, ident: u64, l0: u32, l1: u32, npos: u32, payload: &[u8]) -> std::io::Result<()> {
    let k = profile_keep();
    if k == 0 {
        return Ok(());
    }
    save_in(&pinned_dir(), key, who, ident, l0, l1, npos, payload, k, Some(profile_max_bytes()))
}

fn save_in(
    d: &PathBuf,
    key: u64,
    who: &str,
    ident: u64,
    l0: u32,
    l1: u32,
    npos: u32,
    payload: &[u8],
    max_keep: usize,
    max_bytes: Option<u64>,
) -> std::io::Result<()> {
    ensure_private_dir(d)?;
    let mut b = Vec::with_capacity(68 + payload.len());
    b.extend_from_slice(MAGIC);
    b.extend((ident ^ fingerprint()).to_le_bytes());
    for v in [l0, l1, npos] {
        b.extend(v.to_le_bytes());
    }
    b.extend((payload.len() as u64).to_le_bytes());
    b.extend_from_slice(blake3::hash(payload).as_bytes());
    b.extend_from_slice(payload);
    let p = path_in(d, key, who);
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, &b)?;
    set_private_file(&tmp);
    std::fs::rename(&tmp, &p)?;
    set_private_file(&p);
    prune_in(d, ident ^ fingerprint(), max_keep, max_bytes);
    Ok(())
}

/// The payload of the file for `key`, and its end layer, if the file is there and matches the identity, start layer and
/// positions asked for, and the end layer when one is asked for (None accepts whichever it holds, as for a main
/// machine's split).
pub fn load(key: u64, who: &str, ident: u64, l0: u32, l1: Option<u32>, npos: u32) -> Option<(Vec<u8>, u32)> {
    load_in(&dir(), key, who, ident, l0, l1, npos, keep() > 0)
}

/// Loads a pinned profile checkpoint from `pinned/`.
pub fn load_pinned(key: u64, who: &str, ident: u64, l0: u32, l1: Option<u32>, npos: u32) -> Option<(Vec<u8>, u32)> {
    load_in(&pinned_dir(), key, who, ident, l0, l1, npos, profile_keep() > 0)
}

fn load_in(
    d: &PathBuf,
    key: u64,
    who: &str,
    ident: u64,
    l0: u32,
    l1: Option<u32>,
    npos: u32,
    enabled: bool,
) -> Option<(Vec<u8>, u32)> {
    if !enabled {
        return None;
    }
    let p = path_in(d, key, who);
    let meta = std::fs::metadata(&p).ok()?;
    if meta.len() < 68 || meta.len() > MAX_MARK_READ_BYTES {
        eprintln!("marks: {} size {} out of bounds: not used", p.display(), meta.len());
        return None;
    }
    let b = std::fs::read(&p).ok()?;
    let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let ok = b.len() >= 68
        && &b[..8] == MAGIC
        && u64_at(8) == ident ^ fingerprint()
        && u32_at(16) == l0
        && l1.is_none_or(|l| u32_at(20) == l)
        && u32_at(24) == npos
        && u64_at(28) as usize == b.len() - 68
        && blake3::hash(&b[68..]).as_bytes()[..] == b[36..68];
    if !ok {
        eprintln!("marks: {} does not match this model or is damaged: not used", p.display());
        return None;
    }
    // touched, so the newest stay when the oldest are removed
    let _ = std::fs::File::options().append(true).open(&p).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    Some((b[68..].to_vec(), u32_at(20)))
}

/// Saves the tokens a main machine's state was saved after, next to its file (<key>-m.tok: the identity, then the
/// tokens), for index(), so that a new prompt can start from the longest saved state it begins with.
pub fn save_tokens(key: u64, ident: u64, tokens: &[u32]) -> std::io::Result<()> {
    save_tokens_in(&dir(), key, ident, tokens, keep() > 0)
}

/// Saves pinned profile prefix tokens into `pinned/<key>-m.tok`.
pub fn save_pinned_tokens(key: u64, ident: u64, tokens: &[u32]) -> std::io::Result<()> {
    save_tokens_in(&pinned_dir(), key, ident, tokens, profile_keep() > 0)
}

fn save_tokens_in(d: &PathBuf, key: u64, ident: u64, tokens: &[u32], enabled: bool) -> std::io::Result<()> {
    if !enabled {
        return Ok(());
    }
    ensure_private_dir(d)?;
    let mut b = Vec::with_capacity(8 + tokens.len() * 4);
    b.extend((ident ^ fingerprint()).to_le_bytes());
    for t in tokens {
        b.extend(t.to_le_bytes());
    }
    let p = d.join(format!("{key:016x}-m.tok"));
    let tmp = p.with_extension("tok.tmp");
    std::fs::write(&tmp, &b)?;
    set_private_file(&tmp);
    std::fs::rename(&tmp, &p)?;
    set_private_file(&p);
    Ok(())
}

/// The main machine's saved states for this model (ident): their tokens, from the .tok files that have their state
/// file.
pub fn index(ident: u64) -> Vec<Vec<u32>> {
    index_in(&dir(), ident)
}

/// The pinned profile states for this model (ident) in `pinned/`.
pub fn index_pinned(ident: u64) -> Vec<Vec<u32>> {
    index_in(&pinned_dir(), ident)
}

fn index_in(d: &PathBuf, ident: u64) -> Vec<Vec<u32>> {
    let Ok(rd) = std::fs::read_dir(d) else { return Vec::new() };
    rd.filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "tok") && p.with_extension("mark").is_file())
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() >= 8 && m.len() <= MAX_TOK_READ_BYTES))
        .filter_map(|p| std::fs::read(&p).ok())
        .filter(|b| {
            b.len() >= 8 && b.len() % 4 == 0 && u64::from_le_bytes(b[..8].try_into().unwrap()) == ident ^ fingerprint()
        })
        .map(|b| b[8..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
        .collect()
}

/// A file's identity (bytes 8..16), or 0 for a file that is too short or not a mark file.
fn file_ident(p: &PathBuf) -> u64 {
    use std::io::Read;
    let mut b = [0u8; 16];
    match std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut b)) {
        Ok(()) if &b[..8] == MAGIC => u64::from_le_bytes(b[8..16].try_into().unwrap()),
        _ => 0,
    }
}

/// Keeps the newest `max_keep` files of `mine` (and optionally caps total byte size across the folder),
/// while letting other models' states survive a switch away and back in the rotating pool.
fn prune_in(d: &PathBuf, mine: u64, max_keep: usize, max_bytes: Option<u64>) {
    let Ok(rd) = std::fs::read_dir(d) else { return };
    let mut v: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "mark"))
        .filter_map(|p| {
            let m = std::fs::metadata(&p).ok()?;
            Some((m.modified().ok()?, m.len(), p))
        })
        .collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    let (mut n_mine, mut n_other, mut bytes_used) = (0usize, 0usize, 0u64);
    for (_, sz, p) in v {
        let mine_hit = file_ident(&p) == mine;
        let over_count = if max_bytes.is_some() {
            n_mine += 1;
            n_mine > max_keep
        } else {
            let n = if mine_hit { &mut n_mine } else { &mut n_other };
            *n += 1;
            *n > max_keep
        };
        let tok_p = p.with_extension("tok");
        let tok_sz = std::fs::metadata(&tok_p).map_or(0, |m| m.len());
        let entry_bytes = sz.saturating_add(tok_sz);
        let over_bytes = max_bytes.is_some_and(|cap| bytes_used > 0 && bytes_used.saturating_add(entry_bytes) > cap);
        if over_count || over_bytes {
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_file(&tok_p);
        } else {
            bytes_used = bytes_used.saturating_add(entry_bytes);
        }
    }
}

/// The folder every test that saves states uses: TORC_MARK_DIR is one setting for the whole process, and the tests
/// run at the same time, so they share it and keep apart by their models' identities. One folder per test process, so
/// two `cargo test` runs never clear each other's files.
#[cfg(test)]
pub(crate) fn test_dir() {
    static D: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("torc-marks-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        crate::switches::set("TORC_MARK_DIR", &d.to_string_lossy());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_round_trip_and_refusals() {
        test_dir();
        let payload: Vec<u8> = (0..1000u32).flat_map(|v| v.to_le_bytes()).collect();
        save(7, "m", 42, 0, 22, 518, &payload).unwrap();
        save_tokens(7, 42, &[1, 2, 3]).unwrap();
        let (b, l1) = load(7, "m", 42, 0, None, 518).unwrap();
        assert_eq!((b, l1), (payload.clone(), 22));
        assert!(load(7, "m", 42, 0, Some(22), 518).is_some());
        // another model, another split asked for, or other positions: not loaded
        assert!(load(7, "m", 43, 0, None, 518).is_none());
        assert!(load(7, "m", 42, 0, Some(21), 518).is_none());
        assert!(load(7, "m", 42, 0, None, 517).is_none());
        assert_eq!(index(42), vec![vec![1, 2, 3]]);
        assert!(index(43).is_empty());
        // a damaged payload fails its hash
        let p = path(7, "m");
        let mut raw = std::fs::read(&p).unwrap();
        let n = raw.len();
        raw[n - 1] ^= 1;
        std::fs::write(&p, raw).unwrap();
        assert!(load(7, "m", 42, 0, None, 518).is_none());
    }

    /// A state read with fast mode on is not what the default reads, so it is refused once the mode is off again: every
    /// switch that changes a state's numbers changes the fingerprint, whether a mode set it or the run did.
    #[test]
    fn the_fingerprint_moves_with_every_switch_that_changes_the_numbers() {
        let plain = fingerprint_of(|_| None);
        assert_eq!(plain, fingerprint_of(|_| None));
        for name in [
            "TORC_CPU_FAST",
            "TORC_QSA_IX",
            "TORC_ATTN_Q8",
            "TORC_ATTN_Q8_F16",
            "TORC_MIX_PLANES",
            "TORC_REC_SIGMA",
            "TORC_ATTN_FAST",
            "TORC_GDN_CHUNK",
            "TORC_MIX",
            "TORC_KV",
            "TORC_NPU_ROUTER",
            "TORC_NPU",
            "TORC_NPU_LAYER",
            "TORC_NPU_PIPE",
            "TORC_KV16",
        ] {
            let with = |v: &'static str| fingerprint_of(move |n| (n == name).then(|| v.to_string()));
            assert_ne!(with("1"), plain, "{name}=1 leaves the fingerprint as it was");
            assert_ne!(with("1"), with("0"), "{name}: 1 and 0 give one fingerprint");
        }
        // a switch that only picks a kernel with the same bits leaves saved states readable
        assert_eq!(fingerprint_of(|n| (n == "TORC_ATTN_TILE").then(|| "1".to_string())), plain);
    }

    #[test]
    fn pinned_pool_isolated_and_bounded_budget() {
        test_dir();
        let payload = vec![42u8; 4096];
        save_pinned(101, "m", 77, 0, 40, 22000, &payload).unwrap();
        save_pinned_tokens(101, 77, &[10, 20, 30]).unwrap();
        for k in 200..220u64 {
            save(k, "m", 77, 0, 40, 512, &[1u8; 128]).unwrap();
        }
        assert!(load_pinned(101, "m", 77, 0, Some(40), 22000).is_some());
        assert_eq!(index_pinned(77), vec![vec![10, 20, 30]]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dm = std::fs::metadata(pinned_dir()).unwrap().permissions().mode() & 0o777;
            let fm = std::fs::metadata(path_in(&pinned_dir(), 101, "m")).unwrap().permissions().mode() & 0o777;
            assert_eq!(dm, 0o700);
            assert_eq!(fm, 0o600);
        }
    }
}
