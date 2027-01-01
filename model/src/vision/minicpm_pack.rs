//! minicpm_pack.rs - narrow read-only readers for MiniCPM-o 5.5 BF16 vision packs (`.faf` v7) and frozen
//! `.safetensors` reference fixtures. No external runtime or service dependency; original files are never modified.
//! Unknown container versions, dtypes, or tensor layouts are rejected explicitly.

use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const FAF_MAGIC: &[u8; 8] = b"FASTASFK";
const FAF_VERSION: u32 = 7;
const FAF_DTYPE_BF16: u8 = 3;

/// Metadata for a single BF16 tensor inside a `.faf` v7 file.
#[derive(Clone, Debug)]
pub struct FafTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub offset: usize,
    pub byte_len: usize,
    pub crc: u64,
}

/// Read-only memory-mapped `.faf` v7 BF16 vision pack.
pub struct FafVisionPack {
    mmap: Mmap,
    pub kv: HashMap<String, String>,
    pub tensors: HashMap<String, FafTensorInfo>,
}

fn read_u8(buf: &[u8], off: &mut usize) -> Result<u8, String> {
    if *off + 1 > buf.len() {
        return Err("truncated u8 in .faf metadata".into());
    }
    let v = buf[*off];
    *off += 1;
    Ok(v)
}

fn read_u16(buf: &[u8], off: &mut usize) -> Result<u16, String> {
    if *off + 2 > buf.len() {
        return Err("truncated u16 in .faf metadata".into());
    }
    let v = u16::from_le_bytes([buf[*off], buf[*off + 1]]);
    *off += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > buf.len() {
        return Err("truncated u32 in .faf metadata".into());
    }
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > buf.len() {
        return Err("truncated u64 in .faf metadata".into());
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

impl FafVisionPack {
    /// Open and validate a BF16 MiniCPM-o 5.5 vision `.faf` v7 pack without modifying it.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|e| format!("{}: open failed: {e}", path_ref.display()))?;
        // SAFETY: read-only mapping of an immutable model asset file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("{}: mmap failed: {e}", path_ref.display()))?;
        let bytes = &mmap[..];
        if bytes.len() < 128 {
            return Err(format!("{}: file too small for .faf header ({} bytes)", path_ref.display(), bytes.len()));
        }
        if &bytes[..8] != FAF_MAGIC {
            return Err(format!("{}: unrecognised magic (expected FASTASFK)", path_ref.display()));
        }
        let mut h = 8usize;
        let ver = read_u32(bytes, &mut h)?;
        if ver != FAF_VERSION {
            return Err(format!("{}: unsupported .faf version {ver} (expected {FAF_VERSION})", path_ref.display()));
        }
        let hdr_sz = read_u32(bytes, &mut h)? as usize;
        let _align = read_u32(bytes, &mut h)?;
        let _meta_off = read_u32(bytes, &mut h)?;
        let meta_len = read_u64(bytes, &mut h)? as usize;
        let data_off = read_u64(bytes, &mut h)? as usize;
        let file_size = read_u64(bytes, &mut h)? as usize;
        let _hdr_crc = read_u64(bytes, &mut h)?;

        let meta_end = hdr_sz.checked_add(meta_len).ok_or("metadata range overflow")?;
        if hdr_sz < 128 || meta_end > bytes.len() || data_off < meta_end {
            return Err(format!("{}: invalid .faf header bounds", path_ref.display()));
        }
        if file_size != bytes.len() {
            return Err(format!(
                "{}: declared file_size {file_size} != actual file size {}",
                path_ref.display(),
                bytes.len()
            ));
        }
        let data_end = file_size;

        let mb = &bytes[hdr_sz..meta_end];
        let mut o = 0usize;
        let n_kv = read_u32(mb, &mut o)? as usize;
        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let kl = read_u16(mb, &mut o)? as usize;
            if o + kl > mb.len() {
                return Err("truncated kv key".into());
            }
            let k = std::str::from_utf8(&mb[o..o + kl]).map_err(|e| format!("invalid kv key utf8: {e}"))?.to_string();
            o += kl;
            let vl = read_u32(mb, &mut o)? as usize;
            if o + vl > mb.len() {
                return Err("truncated kv value".into());
            }
            let v = std::str::from_utf8(&mb[o..o + vl]).map_err(|e| format!("invalid kv val utf8: {e}"))?.to_string();
            o += vl;
            kv.insert(k, v);
        }

        let kind = kv.get("kind").map(String::as_str).unwrap_or("");
        let family = kv.get("vision_family").map(String::as_str).unwrap_or("");
        let layout = kv.get("layout").map(String::as_str).unwrap_or("");
        if kind != "vision" || family != "minicpm_siglip" || layout != "bf16" {
            return Err(format!(
                "{}: unrecognised vision pack layout (kind={kind:?}, vision_family={family:?}, layout={layout:?}); \
                 expected kind=vision, vision_family=minicpm_siglip, layout=bf16",
                path_ref.display()
            ));
        }

        let n_tensors = read_u32(mb, &mut o)? as usize;
        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nl = read_u16(mb, &mut o)? as usize;
            if o + nl > mb.len() {
                return Err("truncated tensor name".into());
            }
            let name =
                std::str::from_utf8(&mb[o..o + nl]).map_err(|e| format!("invalid tensor name utf8: {e}"))?.to_string();
            o += nl;
            let dt = read_u8(mb, &mut o)?;
            let ndim = read_u8(mb, &mut o)? as usize;
            if dt != FAF_DTYPE_BF16 {
                return Err(format!("{}: tensor {name} has unsupported dtype code {dt} (expected BF16={FAF_DTYPE_BF16})", path_ref.display()));
            }
            if ndim == 0 || ndim > 4 {
                return Err(format!("{}: tensor {name} has unsupported ndim {ndim}", path_ref.display()));
            }
            let mut dims = Vec::with_capacity(ndim);
            let mut nelem = 1usize;
            for _ in 0..ndim {
                let d = read_u64(mb, &mut o)? as usize;
                nelem = nelem.checked_mul(d).ok_or_else(|| format!("tensor {name} dims overflow"))?;
                dims.push(d);
            }
            let g1 = read_u64(mb, &mut o)?;
            let g2 = read_u64(mb, &mut o)?;
            let flags = read_u32(mb, &mut o)?;
            let offset = read_u64(mb, &mut o)? as usize;
            let byte_len = read_u64(mb, &mut o)? as usize;
            let crc = read_u64(mb, &mut o)?;
            if g1 != 0 || g2 != 0 || flags != 0x10000 {
                return Err(format!(
                    "{}: tensor {name} has unexpected layout metadata (g=({g1},{g2}), flags={flags:#x})",
                    path_ref.display()
                ));
            }
            let expect_len = nelem.checked_mul(2).ok_or_else(|| format!("tensor {name} byte len overflow"))?;
            if byte_len != expect_len {
                return Err(format!(
                    "{}: tensor {name} byte_len {byte_len} != expected {expect_len} for dims {dims:?}",
                    path_ref.display()
                ));
            }
            let end = offset.checked_add(byte_len).ok_or("tensor offset overflow")?;
            if offset < data_off || end > data_end {
                return Err(format!("{}: tensor {name} data range {offset}..{end} out of bounds", path_ref.display()));
            }
            if tensors.contains_key(&name) {
                return Err(format!("{}: duplicate tensor {name}", path_ref.display()));
            }
            tensors.insert(name.clone(), FafTensorInfo { name, dims, offset, byte_len, crc });
        }
        if o != mb.len() {
            return Err(format!(
                "{}: trailing unparsed bytes in .faf metadata ({o} != {})",
                path_ref.display(),
                mb.len()
            ));
        }
        Ok(Self { mmap, kv, tensors })
    }

    /// Raw little-endian BF16 bytes for a tensor, verifying its exact expected dimensions.
    pub fn tensor_bytes(&self, name: &str, expect_dims: &[usize]) -> Result<&[u8], String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.dims != expect_dims {
            return Err(format!("tensor {name}: got dims {:?}, expected {:?}", t.dims, expect_dims));
        }
        Ok(&self.mmap[t.offset..t.offset + t.byte_len])
    }

    /// Copy a BF16 tensor into an aligned `Vec<u16>`.
    pub fn tensor_bf16(&self, name: &str, expect_dims: &[usize]) -> Result<Vec<u16>, String> {
        let raw = self.tensor_bytes(name, expect_dims)?;
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok(out)
    }

    /// Widen a BF16 tensor directly into `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str, expect_dims: &[usize]) -> Result<Vec<f32>, String> {
        let raw = self.tensor_bytes(name, expect_dims)?;
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct SafetensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Minimal read-only `.safetensors` reader for frozen BF16/I32 reference fixtures.
pub struct SafetensorsFile {
    mmap: Mmap,
    data_base: usize,
    pub tensors: HashMap<String, SafetensorInfo>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(|e| format!("{}: open failed: {e}", path_ref.display()))?;
        // SAFETY: read-only mapping of an immutable fixture file.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("{}: mmap failed: {e}", path_ref.display()))?;
        let bytes = &mmap[..];
        if bytes.len() < 8 {
            return Err(format!("{}: file too small for safetensors header", path_ref.display()));
        }
        let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_base = 8usize.checked_add(hdr_len).ok_or("safetensors header overflow")?;
        if data_base > bytes.len() {
            return Err(format!("{}: safetensors header exceeds file length", path_ref.display()));
        }
        let root: Value = serde_json::from_slice(&bytes[8..data_base])
            .map_err(|e| format!("{}: invalid safetensors JSON header: {e}", path_ref.display()))?;
        let obj = root.as_object().ok_or("safetensors header is not an object")?;
        let mut tensors = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{k}: missing dtype"))?.to_string();
            let shape_arr = v.get("shape").and_then(Value::as_array).ok_or_else(|| format!("{k}: missing shape"))?;
            let shape: Result<Vec<usize>, String> = shape_arr
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize).ok_or_else(|| format!("{k}: invalid shape dim")))
                .collect();
            let shape = shape?;
            let offs = v
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{k}: missing data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("{k}: invalid data_offsets"));
            }
            let start = offs[0].as_u64().ok_or("invalid start offset")? as usize;
            let end = offs[1].as_u64().ok_or("invalid end offset")? as usize;
            if start > end || data_base + end > bytes.len() {
                return Err(format!("{k}: data_offsets {start}..{end} out of bounds"));
            }
            tensors.insert(k.clone(), SafetensorInfo { dtype, shape, start, end });
        }
        Ok(Self { mmap, data_base, tensors })
    }

    pub fn bf16_to_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if info.dtype != "BF16" {
            return Err(format!("{name}: expected BF16, got {}", info.dtype));
        }
        let raw = &self.mmap[self.data_base + info.start..self.data_base + info.end];
        let expect = info.shape.iter().product::<usize>() * 2;
        if raw.len() != expect {
            return Err(format!("{name}: byte len {} != expected {expect}", raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
        }
        Ok((info.shape.clone(), out))
    }

    pub fn bf16_raw(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if info.dtype != "BF16" {
            return Err(format!("{name}: expected BF16, got {}", info.dtype));
        }
        let raw = &self.mmap[self.data_base + info.start..self.data_base + info.end];
        let expect = info.shape.iter().product::<usize>() * 2;
        if raw.len() != expect {
            return Err(format!("{name}: byte len {} != expected {expect}", raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok((info.shape.clone(), out))
    }

    pub fn i32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<i32>), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if info.dtype != "I32" {
            return Err(format!("{name}: expected I32, got {}", info.dtype));
        }
        let raw = &self.mmap[self.data_base + info.start..self.data_base + info.end];
        let expect = info.shape.iter().product::<usize>() * 4;
        if raw.len() != expect {
            return Err(format!("{name}: byte len {} != expected {expect}", raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for c in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok((info.shape.clone(), out))
    }
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        // Preserve inf; force quiet NaN payload if NaN.
        let top = (bits >> 16) as u16;
        return if (bits & 0x007f_ffff) != 0 { top | 0x0040 } else { top };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}
