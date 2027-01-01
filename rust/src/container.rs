//! LPGZ v1 file and recursive directory container format (`.lp.gz`).
//!
//! Layout:
//! - Header (32 B): `"LPGZ"` | u8 ver(1) | u8 mode(0=file, 1=dir) | u16 flags(0)
//!   | u64 orig_size | u64 n_items | u64 meta_off(32)
//! - Manifest @ `meta_off`: `n_items` x { u32 path_len | path | u32 perm | u64 orig_size
//!   | u32 crc32 | u64 payload_off | u64 payload_len }
//! - Item payload @ `payload_off`: u32 n_blocks | `n_blocks` x { u32 rel_off, u32 len } | block data

use std::fs::{self, File};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::engine::{
    block_size_for_len, compress_blocks_parallel, crc32, decompress_block_with_ctx,
    resolve_threads, CompressOptions, WorkerContext,
};
use crate::model::Model;

const LPGZ_MAGIC: &[u8; 4] = b"LPGZ";
const LPGZ_HEADER_LEN: usize = 32;

/// Returns `true` if `buf` starts with the LPGZ container magic (`"LPGZ"`).
pub fn is_lpgz_container(buf: &[u8]) -> bool {
    buf.len() >= 4 && &buf[..4] == LPGZ_MAGIC
}

struct InputItem {
    rel: String,
    data: Vec<u8>,
    perm: u32,
}

fn file_perm(meta: &fs::Metadata) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o7777
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        0o644
    }
}

fn walk_dir_recursive(root: &Path, rel_prefix: &str, out: &mut Vec<InputItem>) -> io::Result<()> {
    let cur_dir = if rel_prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel_prefix)
    };
    let mut entries: Vec<_> = fs::read_dir(&cur_dir)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let rel = if rel_prefix.is_empty() {
            name_str.into_owned()
        } else {
            format!("{rel_prefix}/{name_str}")
        };
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.is_dir() {
            walk_dir_recursive(root, &rel, out)?;
        } else if meta.is_file() {
            let data = fs::read(&path)?;
            out.push(InputItem {
                rel,
                data,
                perm: file_perm(&meta),
            });
        }
    }
    Ok(())
}

/// Compresses a single file or recursive directory into an LPGZ v1 `.lp.gz` container.
///
/// Returns `(n_items, total_in, total_out)`.
pub fn compress_path(
    model: &Model,
    input: &Path,
    output: &Path,
    opts: &CompressOptions,
) -> io::Result<(usize, u64, u64)> {
    let meta = fs::metadata(input)?;
    let mut items = Vec::new();
    let mode: u8;

    if meta.is_dir() {
        mode = 1;
        walk_dir_recursive(input, "", &mut items)?;
    } else if meta.is_file() {
        mode = 0;
        let rel = input
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "data".to_string());
        let data = fs::read(input)?;
        items.push(InputItem {
            rel,
            data,
            perm: file_perm(&meta),
        });
    } else {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "input must be a regular file or directory",
        ));
    }

    if items.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "no files to compress",
        ));
    }

    let n_items = items.len();
    let mut item_blocks: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_items);
    let mut paylens: Vec<u64> = Vec::with_capacity(n_items);
    let mut crcs: Vec<u32> = Vec::with_capacity(n_items);
    let mut total_in: u64 = 0;

    for item in &items {
        let len = item.data.len();
        total_in += len as u64;
        crcs.push(crc32(&item.data));
        if len == 0 {
            item_blocks.push(Vec::new());
            paylens.push(4);
        } else {
            let blocks = compress_blocks_parallel(model, &item.data, opts, None);
            let mut plen = 4usize + blocks.len() * 8;
            for b in &blocks {
                plen += b.len();
            }
            item_blocks.push(blocks);
            paylens.push(plen as u64);
        }
    }

    let mut manifest_size: usize = 0;
    for item in &items {
        manifest_size += 4 + item.rel.len() + 4 + 8 + 4 + 8 + 8;
    }

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);

    // 32-byte header
    let mut hdr = [0u8; LPGZ_HEADER_LEN];
    hdr[0..4].copy_from_slice(LPGZ_MAGIC);
    hdr[4] = 1; // ver
    hdr[5] = mode;
    hdr[6] = 0;
    hdr[7] = 0;
    hdr[8..16].copy_from_slice(&total_in.to_le_bytes());
    hdr[16..24].copy_from_slice(&(n_items as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(LPGZ_HEADER_LEN as u64).to_le_bytes());
    writer.write_all(&hdr)?;

    // Manifest
    let mut payload_cursor: u64 = (LPGZ_HEADER_LEN + manifest_size) as u64;
    for i in 0..n_items {
        let rel_bytes = items[i].rel.as_bytes();
        writer.write_all(&(rel_bytes.len() as u32).to_le_bytes())?;
        writer.write_all(rel_bytes)?;
        writer.write_all(&items[i].perm.to_le_bytes())?;
        writer.write_all(&(items[i].data.len() as u64).to_le_bytes())?;
        writer.write_all(&crcs[i].to_le_bytes())?;
        writer.write_all(&payload_cursor.to_le_bytes())?;
        writer.write_all(&paylens[i].to_le_bytes())?;
        payload_cursor += paylens[i];
    }

    // Item payloads
    for blocks in &item_blocks {
        let nb = blocks.len();
        writer.write_all(&(nb as u32).to_le_bytes())?;
        if nb == 0 {
            continue;
        }
        let mut rel: u32 = (4 + nb * 8) as u32;
        for b in blocks {
            writer.write_all(&rel.to_le_bytes())?;
            writer.write_all(&(b.len() as u32).to_le_bytes())?;
            rel = rel.wrapping_add(b.len() as u32);
        }
        for b in blocks {
            writer.write_all(b)?;
        }
    }

    writer.flush()?;
    Ok((n_items, total_in, payload_cursor))
}

fn rd_u32(buf: &[u8], off: &mut usize) -> io::Result<u32> {
    if *off + 4 > buf.len() {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "LPGZ container truncated",
        ));
    }
    let v = u32::from_le_bytes([buf[*off], buf[*off + 1], buf[*off + 2], buf[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn rd_u64(buf: &[u8], off: &mut usize) -> io::Result<u64> {
    if *off + 8 > buf.len() {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "LPGZ container truncated",
        ));
    }
    let v = u64::from_le_bytes([
        buf[*off],
        buf[*off + 1],
        buf[*off + 2],
        buf[*off + 3],
        buf[*off + 4],
        buf[*off + 5],
        buf[*off + 6],
        buf[*off + 7],
    ]);
    *off += 8;
    Ok(v)
}

fn sanitize_rel_path(rel: &str) -> io::Result<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(c) => clean.push(c),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("unsafe path in LPGZ manifest: '{rel}'"),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "empty path in LPGZ manifest",
        ));
    }
    Ok(clean)
}

/// Decompresses an LPGZ v1 `.lp.gz` container into `outdir`.
///
/// Returns the number of extracted items.
pub fn decompress_path(
    model: &Model,
    input: &Path,
    outdir: &Path,
    opts: &CompressOptions,
) -> io::Result<usize> {
    let buf = fs::read(input)?;
    if buf.len() < LPGZ_HEADER_LEN || !is_lpgz_container(&buf) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "not an LPGZ container",
        ));
    }
    if buf[4] != 1 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("unsupported LPGZ version: {}", buf[4]),
        ));
    }

    let mut hdr_off = 16usize;
    let n_items = rd_u64(&buf, &mut hdr_off)? as usize;
    let meta_off = rd_u64(&buf, &mut hdr_off)? as usize;
    if meta_off > buf.len() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "LPGZ manifest offset out of bounds",
        ));
    }

    struct ManifestEntry {
        rel_path: PathBuf,
        perm: u32,
        orig_size: usize,
        crc: u32,
        payload_off: usize,
        payload_len: usize,
    }

    let mut entries = Vec::with_capacity(n_items);
    let mut off = meta_off;
    for _ in 0..n_items {
        let plen = rd_u32(&buf, &mut off)? as usize;
        if plen >= 4096 || off + plen > buf.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "manifest path out of bounds",
            ));
        }
        let rel_str = std::str::from_utf8(&buf[off..off + plen]).map_err(|_| {
            io::Error::new(ErrorKind::InvalidData, "manifest path is not valid UTF-8")
        })?;
        let rel_path = sanitize_rel_path(rel_str)?;
        off += plen;

        let perm = rd_u32(&buf, &mut off)?;
        let orig_size = rd_u64(&buf, &mut off)? as usize;
        let crc = rd_u32(&buf, &mut off)?;
        let payload_off = rd_u64(&buf, &mut off)? as usize;
        let payload_len = rd_u64(&buf, &mut off)? as usize;

        if payload_off
            .checked_add(payload_len)
            .map_or(true, |end| end > buf.len())
        {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "item payload out of bounds",
            ));
        }

        entries.push(ManifestEntry {
            rel_path,
            perm,
            orig_size,
            crc,
            payload_off,
            payload_len,
        });
    }

    // Allocate output buffers for all items and collect block decompression jobs.
    let mut datas: Vec<Vec<u8>> = entries
        .iter()
        .map(|e| vec![0u8; e.orig_size])
        .collect();

    struct JobSpec {
        pay_start: usize,
        pay_end: usize,
        out_len: usize,
    }

    let mut job_specs: Vec<JobSpec> = Vec::new();
    let mut job_slices: Vec<&mut [u8]> = Vec::new();

    for (entry, data) in entries.iter().zip(datas.iter_mut()) {
        let pay = &buf[entry.payload_off..entry.payload_off + entry.payload_len];
        let mut p_off = 0usize;
        let nb = rd_u32(pay, &mut p_off)? as usize;
        if nb == 0 {
            if entry.orig_size != 0 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "non-empty item has 0 blocks",
                ));
            }
            continue;
        }
        let block_size = block_size_for_len(entry.orig_size);
        let expected_nb = entry.orig_size.div_ceil(block_size);
        if nb != expected_nb {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("item block count mismatch: got {nb}, expected {expected_nb}"),
            ));
        }
        if 4 + nb * 8 > pay.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "item block table truncated",
            ));
        }

        for (b, dst_chunk) in data.chunks_mut(block_size).enumerate() {
            let rel_off = rd_u32(pay, &mut p_off)? as usize;
            let blen = rd_u32(pay, &mut p_off)? as usize;
            let b_end = rel_off
                .checked_add(blen)
                .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "block offset overflow"))?;
            if b_end > pay.len() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "item block payload out of bounds",
                ));
            }
            let block_out = if b == nb - 1 {
                entry.orig_size - b * block_size
            } else {
                block_size
            };
            job_specs.push(JobSpec {
                pay_start: entry.payload_off + rel_off,
                pay_end: entry.payload_off + b_end,
                out_len: block_out,
            });
            job_slices.push(dst_chunk);
        }
    }

    let n_jobs = job_specs.len();
    let nt = resolve_threads(opts.threads, n_jobs);

    if nt <= 1 {
        let mut ctx = WorkerContext::new();
        for (spec, dst) in job_specs.iter().zip(job_slices.into_iter()) {
            decompress_block_with_ctx(
                model,
                &mut ctx,
                &buf[spec.pay_start..spec.pay_end],
                spec.out_len,
                dst,
            )
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        }
    } else {
        let jobs: Vec<Mutex<Option<(JobSpec, &mut [u8])>>> = job_specs
            .into_iter()
            .zip(job_slices.into_iter())
            .map(|pair| Mutex::new(Some(pair)))
            .collect();
        let next_job = AtomicUsize::new(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let buf_ref = &buf;

        std::thread::scope(|scope| {
            for _ in 0..nt {
                let jobs_ref = &jobs;
                let next_ref = &next_job;
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut ctx = WorkerContext::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs_ref.len() {
                            break;
                        }
                        if err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let (spec, dst) = jobs_ref[idx].lock().unwrap().take().unwrap();
                        if let Err(e) = decompress_block_with_ctx(
                            model,
                            &mut ctx,
                            &buf_ref[spec.pay_start..spec.pay_end],
                            spec.out_len,
                            dst,
                        ) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(io::Error::new(ErrorKind::InvalidData, e));
        }
    }

    fs::create_dir_all(outdir)?;
    for (entry, data) in entries.iter().zip(datas.iter()) {
        let got_crc = crc32(data);
        if got_crc != entry.crc {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "CRC32 mismatch for '{}': expected {:#010x}, got {:#010x}",
                    entry.rel_path.display(),
                    entry.crc,
                    got_crc
                ),
            ));
        }
        let full_path = outdir.join(&entry.rel_path);
        if let Some(parent) = full_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&full_path, data)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&full_path, fs::Permissions::from_mode(entry.perm));
        }
    }

    Ok(n_items)
}
