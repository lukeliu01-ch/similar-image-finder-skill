#!/usr/bin/env python3
"""Find texture/colour-similar images across local folders or network shares.

Subcommands:
  index   Scan folders and build an incremental feature cache (never writes to source folders).
  search  Compare a query image against the cache and emit ranked results / HTML report.
  run     index + search + report in one shot (recommended).
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import sys
import urllib.parse
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from image_features import DEFAULT_WEIGHTS, extract_features, similarity

INDEX_NAME = "index.npz"
TEMPLATE_NAME = "report_template.html"
INDEX_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
PREVIEW_EXTS = (".tif", ".tiff", ".png", ".webp", ".jpg", ".jpeg", ".bmp", ".gif")
ORIGINAL_EXTS = (".psb", ".tif", ".tiff")
QUALITY = {".tif": 5, ".tiff": 5, ".png": 4, ".webp": 3, ".jpg": 2, ".jpeg": 2, ".bmp": 1, ".gif": 1}


# --------------------------------------------------------------------------- cache

def load_index(cache_dir: str) -> dict | None:
    path = os.path.join(cache_dir, INDEX_NAME)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return {
                "paths": [str(x) for x in data["paths"]],
                "displays": [str(x) for x in data["displays"]],
                "vectors": data["vectors"].astype(np.float32),
                "mtimes": data["mtimes"],
                "sizes": data["sizes"],
                "meta": json.loads(str(data["meta"])),
            }
    except Exception as exc:
        print(f"[warn] cache unreadable ({exc}); rebuilding", file=sys.stderr)
        return None


def save_index(cache_dir: str, paths, displays, vectors, mtimes, sizes, dirs) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    meta = {
        "version": 1,
        "dirs": list(dirs),
        "updated": datetime.now().isoformat(timespec="seconds"),
        "count": len(paths),
    }
    np.savez_compressed(
        os.path.join(cache_dir, INDEX_NAME),
        paths=np.array(paths),
        displays=np.array(displays),
        vectors=np.asarray(vectors, dtype=np.float32),
        mtimes=np.asarray(mtimes, dtype=np.int64),
        sizes=np.asarray(sizes, dtype=np.int64),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )


# --------------------------------------------------------------------------- walking

def resolve_entries(files, map_originals: bool):
    """Map indexable files to (index_path, display_path), preferring PSB/TIF originals."""
    entries = []
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        stem = os.path.splitext(os.path.basename(path))[0]
        folder = os.path.dirname(path)
        if ext == ".psb":
            if not map_originals:
                continue
            for candidate_ext in PREVIEW_EXTS:
                candidate = os.path.join(folder, stem + candidate_ext)
                if os.path.exists(candidate):
                    entries.append((candidate, path))
                    break
            continue
        display = path
        if map_originals and ext not in ORIGINAL_EXTS:
            for candidate_ext in ORIGINAL_EXTS:
                candidate = os.path.join(folder, stem + candidate_ext)
                if os.path.exists(candidate):
                    display = candidate
                    break
        entries.append((path, display))
    entries.sort(key=lambda pair: -QUALITY.get(os.path.splitext(pair[0])[1].lower(), 0))
    seen = set()
    unique = []
    for index_path, display_path in entries:
        if display_path in seen:
            continue
        seen.add(display_path)
        unique.append((index_path, display_path))
    return unique


def collect_files(dirs) -> list[str]:
    found = []
    for folder in dirs:
        folder = os.path.abspath(os.path.expanduser(folder))
        if not os.path.isdir(folder):
            print(f"[warn] not a directory, skipped: {folder}", file=sys.stderr)
            continue
        for root, subdirs, names in os.walk(folder, onerror=lambda e: print(f"[warn] walk: {e}", file=sys.stderr)):
            subdirs[:] = [d for d in subdirs if not d.startswith(".")]
            for name in names:
                if os.path.splitext(name)[1].lower() in INDEX_EXTS:
                    found.append(os.path.join(root, name))
    return sorted(found)


def _extract_worker(item):
    index_path, display_path = item
    try:
        return index_path, display_path, extract_features(index_path), None
    except Exception as exc:
        return index_path, display_path, None, f"{type(exc).__name__}: {exc}"


def build_index(dirs, cache_dir, workers=4, refresh=False, map_originals=False) -> dict:
    files = collect_files(dirs)
    entries = resolve_entries(files, map_originals)
    old = load_index(cache_dir)
    old_map = {}
    if old and not refresh:
        for i, path in enumerate(old["paths"]):
            old_map[path] = (int(old["mtimes"][i]), int(old["sizes"][i]), old["vectors"][i])

    todo = []
    for index_path, display_path in entries:
        try:
            stat = os.stat(index_path)
        except OSError:
            continue
        stamp = (int(stat.st_mtime_ns), int(stat.st_size))
        cached = old_map.get(index_path)
        if not refresh and cached and cached[0] == stamp[0] and cached[1] == stamp[1]:
            continue
        todo.append((index_path, display_path))

    print(f"[index] entries={len(entries)} cached={len(entries) - len(todo)} extract={len(todo)}")
    fresh = {}
    if todo:
        from multiprocessing import Pool

        with Pool(processes=max(1, workers)) as pool:
            for index_path, display_path, vector, error in pool.imap_unordered(_extract_worker, todo, chunksize=4):
                if error:
                    print(f"[warn] {index_path}: {error}", file=sys.stderr)
                    continue
                fresh[index_path] = (display_path, vector)

    paths, displays, vectors, mtimes, sizes = [], [], [], [], []
    for index_path, display_path in entries:
        if index_path in fresh:
            display_path, vector = fresh[index_path]
            try:
                stat = os.stat(index_path)
            except OSError:
                continue
            stamp = (int(stat.st_mtime_ns), int(stat.st_size))
        elif index_path in old_map:
            mtime, size, vector = old_map[index_path]
            stamp = (mtime, size)
        else:
            continue
        paths.append(index_path)
        displays.append(display_path)
        vectors.append(vector)
        mtimes.append(stamp[0])
        sizes.append(stamp[1])

    save_index(cache_dir, paths, displays, vectors, mtimes, sizes, dirs)
    print(f"[index] saved {len(paths)} images to {cache_dir}")
    return load_index(cache_dir)


# --------------------------------------------------------------------------- search

def file_url(path: str) -> str:
    normalized = path.replace("\\", "/")
    if normalized.startswith("//"):
        return "file://" + urllib.parse.quote(normalized[2:], safe="/:@")
    if len(normalized) > 1 and normalized[1] == ":":
        normalized = "/" + normalized
    return "file:///" + urllib.parse.quote(normalized, safe="/:@")


def human_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def make_thumb(path: str, max_px: int = 220):
    """Return (data_uri, width, height) for a small preview; never fatal."""
    try:
        with Image.open(path) as im:
            original_size = im.size
            try:
                im.draft("RGB", (max_px * 2, max_px * 2))
            except Exception:
                pass
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            im.save(buffer, "JPEG", quality=74)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"), original_size
    except Exception:
        return "", (0, 0)


def search(query: str, index: dict, top: int, min_score: float, weights: dict, with_thumbs: bool = True):
    query = os.path.abspath(os.path.expanduser(query))
    if not os.path.isfile(query):
        raise FileNotFoundError(query)
    query_vector = extract_features(query)
    vectors = index["vectors"]
    scores = np.array([similarity(query_vector, vector, weights) for vector in vectors], dtype=np.float32)
    order = np.argsort(-scores)

    results = []
    seen_displays = set()
    for i in order:
        score = float(scores[i])
        if score < min_score:
            break
        display = index["displays"][i]
        if display in seen_displays:
            continue
        seen_displays.add(display)
        thumb, size_wh = make_thumb(index["paths"][i]) if with_thumbs else ("", (0, 0))
        results.append(
            {
                "score": score,
                "path": index["paths"][i],
                "display": display,
                "size": int(index["sizes"][i]),
                "thumb": thumb,
                "width": size_wh[0],
                "height": size_wh[1],
            }
        )
        if len(results) >= top:
            break

    query_thumb, query_wh = make_thumb(query, 300) if with_thumbs else ("", (0, 0))
    return {
        "query": query,
        "query_thumb": query_thumb,
        "query_size": query_wh,
        "results": results,
        "scanned": len(index["paths"]),
        "weights": weights,
    }


# --------------------------------------------------------------------------- report

def _result_card(rank: int, item: dict) -> str:
    pct = item["score"] * 100
    thumb = f'<img src="{item["thumb"]}" alt="">' if item["thumb"] else '<div class="no-thumb">无预览</div>'
    dims = f'{item["width"]}×{item["height"]}' if item["width"] else "—"
    return f"""    <article class="card">
      <div class="thumb">{thumb}</div>
      <div class="body">
        <div class="head"><span class="rank">#{rank}</span><span class="score">{pct:.1f}%</span></div>
        <div class="bar"><i style="width:{pct:.1f}%"></i></div>
        <div class="path" title="{html.escape(item['display'])}">{html.escape(item['display'])}</div>
        <div class="meta">{dims} · {human_size(item['size'])}</div>
        <div class="actions">
          <a href="{file_url(item['display'])}">打开原文件</a>
          <a href="{file_url(os.path.dirname(item['display']))}">打开文件夹</a>
        </div>
      </div>
    </article>"""


def write_report(result: dict, output: str) -> None:
    template_path = Path(__file__).resolve().parent.parent / "assets" / TEMPLATE_NAME
    template = template_path.read_text(encoding="utf-8")
    query_html = ""
    if result["query_thumb"]:
        query_html = f'<img class="query-img" src="{result["query_thumb"]}" alt="query">'
    qw, qh = result["query_size"]
    weight = result["weights"]
    summary_html = (
        f"<b>{result['scanned']}</b> 张已索引图片 · "
        f"<b>{len(result['results'])}</b> 个结果 · "
        f"纹理+结构 {int((weight['lbp_r1'] + weight['lbp_r2'] + weight['hog'] + weight['layout']) * 100)}% / "
        f"颜色 {int(weight['color'] * 100)}%"
    )
    cards = "\n".join(_result_card(i, item) for i, item in enumerate(result["results"], 1))
    rendered = (
        template.replace("{{QUERY_HTML}}", query_html)
        .replace("{{QUERY_PATH}}", html.escape(result["query"]))
        .replace("{{QUERY_SIZE}}", f"{qw}×{qh}" if qw else "")
        .replace("{{SUMMARY_HTML}}", summary_html)
        .replace("{{RESULTS_HTML}}", cards or '<p class="empty">未找到符合条件的结果。</p>')
        .replace("{{TIMESTAMP}}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    output = os.path.abspath(os.path.expanduser(output))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    Path(output).write_text(rendered, encoding="utf-8")
    print(f"[report] {output}")


def write_csv(result: dict, output: str) -> None:
    output = os.path.abspath(os.path.expanduser(output))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "similarity", "display_path", "index_path", "bytes"])
        for rank, item in enumerate(result["results"], 1):
            writer.writerow([rank, f"{item['score']:.5f}", item["display"], item["path"], item["size"]])
    print(f"[csv] {output}")


# --------------------------------------------------------------------------- cli

def parse_weights(raw: str | None) -> dict:
    weights = dict(DEFAULT_WEIGHTS)
    if raw:
        weights.update(json.loads(raw))
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Texture-first similar image finder")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--cache", required=True, help="Cache directory (never inside a read-only source share)")
        p.add_argument("--dirs", nargs="+", default=[], help="Folders to scan recursively (index/run only)")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--refresh", action="store_true", help="Re-extract all features")
        p.add_argument("--map-originals", action="store_true", help="Index JPG previews but report PSB/TIF originals")
        p.add_argument("--query", default=None)
        p.add_argument("--top", type=int, default=24)
        p.add_argument("--min-score", type=float, default=0.0)
        p.add_argument("--weights", default=None, help='JSON overrides, e.g. \'{"color":0.15,"hog":0.35}\'')
        p.add_argument("--report", default=None)
        p.add_argument("--csv", default=None)
        p.add_argument("--no-thumbs", action="store_true")

    for name in ("index", "search", "run"):
        common(sub.add_parser(name))

    args = parser.parse_args()
    if args.command in ("search", "run") and not args.query:
        parser.error("--query is required for search/run")
    cache_dir = os.path.abspath(os.path.expanduser(args.cache))
    os.makedirs(cache_dir, exist_ok=True)
    weights = parse_weights(args.weights)

    if args.command in ("index", "run"):
        if not args.dirs:
            parser.error("--dirs is required for index/run")
        index = build_index(args.dirs, cache_dir, args.workers, args.refresh, args.map_originals)
    else:
        index = load_index(cache_dir)
        if index is None:
            parser.error("no cache found; run the index (or run) command first")

    result = search(args.query, index, args.top, args.min_score, weights, not args.no_thumbs)
    for i, item in enumerate(result["results"][:10], 1):
        print(f"{i:>2}. {item['score'] * 100:5.1f}%  {item['display']}")
    if args.report:
        write_report(result, args.report)
    if args.csv:
        write_csv(result, args.csv)


if __name__ == "__main__":
    main()
