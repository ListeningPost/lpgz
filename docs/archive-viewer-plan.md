# Cross-Platform `.lp.gz` Archive Inspection & Desktop Viewer Plan

## Goal
Enable users on **macOS, Linux, and Windows** to install LPGZ once, inspect folder archives (directory structure, filenames, extensions, sizes, permissions, ratios) without full decompression, and double-click `.lp.gz` files in Finder, File Explorer, or Linux file managers to browse and open/extract individual files or folders.

---

## Current Baseline (Already in Place)
The `LPGZ v1` container format (`rust/src/container.rs`) already stores an uncompressed manifest at byte offset `32`:

```text
Header (32 B):  "LPGZ" | u8 ver(1) | u8 mode(0=file, 1=dir) | u16 flags | u64 orig_size | u64 n_items | u64 meta_off(32)
Manifest:       n_items × { u32 path_len | utf8 rel_path | u32 perm | u64 orig_size | u32 crc32 | u64 payload_off | u64 payload_len }
Item Payload:   u32 n_blocks | n_blocks × { u32 rel_off, u32 len } | compressed blocks
```

Because the manifest is uncompressed and indexed by byte offset:
- **Listing archive contents is `O(manifest)`** with zero decompression.
- **Single-file extraction/preview is `O(single file)`** via direct seek to `payload_off`.
- No breaking format change is required to support filenames, extensions, or folder trees.

---

## Phased Implementation Plan

### Phase 1 — CLI & C ABI Manifest Inspection (~0.5 day)
- **`rust/src/container.rs`**:
  - Add `list_entries(path) -> io::Result<ArchiveManifest>` reading only the header + manifest.
  - Add `extract_entry(archive_path, rel_path, writer)` for random-access single-file extraction using `payload_off` / `payload_len`.
  - *(Optional, backwards-compatible)* Reserve an extended header flag for `mtime` and empty-directory entries.
- **`rust/src/main.rs`**:
  - Add `lpgz list <archive.lp.gz> [--json]` (`-l`) to print folder tree, filenames, extensions, sizes, and ratios.
  - Add `lpgz extract <archive.lp.gz> --file <rel/path> [-o <out>]`.
- **`rust/src/c_abi.rs` & `include/lpgz.h`**:
  - Expose C ABI manifest iteration and single-entry extraction so native shell extensions and third-party archive tools can reuse the core library.

### Phase 2 — Cross-Platform Desktop Viewer & OS Installers (~3–5 days)
Build a lightweight desktop app (e.g., **Tauri** or pure-Rust `egui`) linking the `lpgz` crate directly (single binary, ~5–10 MB, no external runtime):
- **Viewer UX**:
  - Tree view of archived folders with filenames, extensions, file-type icons, original vs. compressed size, and compression ratio.
  - Click/double-click any file inside the archive to extract to a temp file and open with the OS default application (or preview inline for text/images/PDF).
  - Extract selected files/folders or extract all, plus drag-and-drop creation of `.lp.gz` archives.
- **OS File Association & Packaging**:
  - **macOS**: `.app` / `.dmg` (and Homebrew cask) with `CFBundleDocumentTypes` + `UTExportedTypeDeclarations` for `.lp.gz` / `.lpgz` (plus Apple code signing & notarization for distribution).
  - **Windows**: `.msi` / `.exe` (WiX/NSIS + `winget`) registering `.lp.gz` file association, icon, and Explorer right-click `"Open / Extract with LPGZ"` context menu.
  - **Linux**: `.deb` / `.rpm` / `AppImage` / AUR shipping a `shared-mime-info` XML (`application/x-lpgz`) and `.desktop` handler for Nautilus, Dolphin, and Thunar.

### Phase 3 — Native File Manager Extensions *(Optional Follow-On)*
- **macOS Quick Look (`QLPreviewProvider`)** (~2–3 days): Spacebar preview on `.lp.gz` in Finder renders the archive directory tree.
- **7-Zip External Codec DLL** (~2–3 days): Thin wrapper over `c_abi.rs` enabling browsing in 7-Zip / PeaZip / Keka.
- **Virtual Folder Mounting** (~2–4 weeks across all three OSes):
  - Linux: read-only FUSE mount (`lpgz mount`) via `fuser` (~1–2 days).
  - Windows: ProjFS / WinFsp virtual directory (~3–5 days) or COM `IShellFolder` (~1–2 weeks).
  - macOS: `NSFileProviderReplicatedExtension` (~1–2 weeks).

---

## Verification Criteria
- `lpgz list` returns accurate paths, filenames, extensions, sizes, and ratios on multi-GB archives in `< 10 ms` without decompressing payloads.
- `lpgz extract --file <rel/path>` restores single files with exact SHA-256 parity.
- Clean install on macOS, Windows, and Linux associates `.lp.gz` so double-clicking opens the folder tree and allows viewing/extracting individual files.
