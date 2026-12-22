---
name: similar-image-finder
description: Find visually similar images from a query image by scanning local folders and network shares, ranking results by texture-first similarity (uniform LBP + gradient orientation + colour histogram), and producing a self-contained HTML report with clickable originals. Use when a user asks to find similar / lookalike / matching images, locate another version of a design asset, search a design resource library, or compare an image against a folder or shared drive.
agent_created: true
---

# Similar Image Finder

## Overview

Locate images whose **texture and colour** resemble a query image. Scan any local folder or UNC network share recursively, cache extracted features for fast repeat searches, and output a ranked HTML report with clickable links to the original files.

Pure Pillow + NumPy implementation — no OpenCV, no IMAGEHASH, no model download. Handles very large TIFF/JPEG safely via `draft()`/`thumbnail()`.

## Hard Rules

- **Never write into a scanned source folder.** Cache and reports always go to a separate writable directory. This is critical for read-only network shares (UNC paths).
- Treat source folders as read-only: scan, extract, and read thumbnails only. Never rename, move, overwrite, or delete source images.
- When a match is reported, link to the original asset path, not the cached thumbnail.

## Workflow Decision Tree

| User request | Action |
|---|---|
| "Find images similar to X in folder Y" | Run `run` with `--dirs Y` |
| "Find this design asset in our shared library" | Run `run` with `--dirs \\server\share\...` and `--map-originals` |
| Repeated searches in the same folders | Run `index` once, then `search` with `--cache` |
| "More emphasis on texture / colour" | Adjust `--weights` (see Tuning) |
| "Give me a table instead" | Add `--csv` |

## Standard Procedure

All commands use Python 3 with Pillow and NumPy preinstalled. Scripts live in `scripts/`; the HTML template lives in `assets/`.

### 1. Choose a cache directory

Use a writable location outside the source, for example `~/.cache/similar-image-finder` or `<workspace>/.workbuddy/image-similarity-cache`. Never place the cache inside the scanned share.

### 2. Run the one-shot command

```bash
python scripts/find_similar.py run \
  --query "<path/to/query.jpg>" \
  --dirs "\\\\server\\share\\design-resources" "/path/to/local/folder" \
  --cache "~/.cache/similar-image-finder" \
  --report "./similar-images-report.html" \
  --top 24 --workers 4 --map-originals
```

`run` builds/updates the cache incrementally, ranks results, and writes the report. Print the report path to the user and present the HTML file.

### 3. Repeat searches without rescanning

```bash
python scripts/find_similar.py index --dirs <dirs...> --cache <cache> --workers 4
python scripts/find_similar.py search --query <image> --cache <cache> --report <html> --top 24
```

`index` skips unchanged files (mtime + size). Add `--refresh` only when features need re-extraction.

### 4. Verify

- Confirm `[index] saved N images` printed a non-zero count.
- Confirm the report contains result cards and each card's "打开原文件" link points to a real source path.
- Open the HTML report for the user.

## Parameters

| Flag | Meaning |
|---|---|
| `--query` | Query image path (required for `search`/`run`) |
| `--dirs` | One or more folders to scan recursively (`index`/`run`) |
| `--cache` | Writable cache directory; auto-created |
| `--report` | Output HTML report path |
| `--csv` | Optional CSV export: rank, similarity, display path, index path, bytes |
| `--top` | Max results, default 24 |
| `--min-score` | Drop results below this weighted cosine score, default 0 |
| `--workers` | Parallel extraction processes, default 4 |
| `--refresh` | Force re-extraction of all features |
| `--map-originals` | Index JPG/TIF previews but report sibling PSB/TIF originals; PSB files use a sibling preview for indexing |
| `--weights` | JSON override of layer weights, e.g. `'{"color":0.15,"hog":0.35}'` |
| `--no-thumbs` | Skip thumbnails for fastest text-only runs |

## Tuning

Default feature weights: `lbp_r1` 0.22, `lbp_r2` 0.22, `hog` 0.16, `color` 0.20, `layout` 0.20 (texture + structure 80%, colour 20%). Weights are normalised automatically.

- Stronger texture focus: `'{"lbp_r1":0.3,"lbp_r2":0.3,"hog":0.25,"color":0.10,"layout":0.05}'`
- Stronger colour focus: `'{"color":0.45,"lbp_r1":0.15,"lbp_r2":0.15,"hog":0.15,"layout":0.10}'`
- Edge/pattern focus: raise `hog`.
- Find same-source variants (resize/recolour): raise `layout`.

Feature layers: `lbp_r1` fine uniform-LBP texture, `lbp_r2` coarse uniform-LBP texture, `hog` gradient orientation (edges/patterns), `color` HSV joint histogram + RGB moments, `layout` 16×16 spatial luminance structure. See `references/algorithm.md` for details and troubleshooting.

## Notes

- UNC paths must be quoted and use doubled backslashes in shell commands. Relative paths are resolved against the current working directory.
- First scan of a large library is the slow step; subsequent searches reuse the cache.
- Similarity is a weighted cosine score in [0, 1]. Treat it as relative ranking, not an absolute threshold; prefer inspecting the top results visually.
- Generated reports are self-contained (thumbnails embedded as base64) and can be moved or shared.
