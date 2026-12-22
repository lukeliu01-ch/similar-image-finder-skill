# Algorithm Reference

## Feature vector (635 dims)

| Layer | Dims | Method | Captures |
|---|---|---|---|
| `lbp_r1` | 59 | Circular uniform LBP, radius 1, 8 samples, bilinear-interpolated | Fine texture/grain |
| `lbp_r2` | 59 | Circular uniform LBP, radius 2, 8 samples | Coarse texture/weave |
| `hog` | 144 | 4×4 cells × 9 unsigned gradient-orientation bins, L2-normalised | Edges, patterns, structure |
| `color` | 117 | HSV joint H-S histogram (18×6) + V histogram (3) + RGB mean/std | Colour distribution |
| `layout` | 256 | 16×16 mean-subtracted luminance map, L2-normalised | Spatial structure; separates same-source variants from merely similar statistics |

Uniform LBP: a circular 8-bit pattern with ≤2 transitions gets a unique bin; all others collapse into bin 58. This is rotation-tolerant and robust to noise.

## Distance

Per layer: cosine similarity. Final score: `sum(weight[layer] * cosine[layer])`, in [0, 1]. Weights are normalised to sum 1.

Interpretation is relative. Images from the same family usually score noticeably higher than unrelated ones, but absolute values vary by content type. Use `--min-score` only after observing score distribution on a sample.

## Large files

`extract_features()` calls `Image.draft()` then `thumbnail()` before decoding to a 256×256 RGB array. A 25512×51024 @720dpi TIFF is downsampled safely without loading the full-resolution pixel data into the feature pipeline. `make_thumb()` uses the same approach for previews.

## PSB / original-file mapping

Photoshop Big (.psb) cannot be decoded by Pillow. With `--map-originals`:

- For each `.psb`, a same-stem preview (`.tif`, `.tiff`, `.png`, `.webp`, `.jpg`, ...) is indexed; the report links to the `.psb`.
- For each preview image, a same-stem `.psb`/`.tif`/`.tiff` in the same folder becomes the reported original.
- Results are deduplicated by displayed original path, preferring higher-quality preview extensions.

This follows the design-library rule: previews are for locating only; deliverables and links must reference the original PSB/TIF.

## Cache format

`<cache>/index.npz` (compressed NumPy archive):

- `paths`: indexed (preview) file paths
- `displays`: original file paths shown in the report
- `vectors`: float32 feature matrix, shape `(N, 635)`
- `mtimes`, `sizes`: incremental-sync stamps
- `meta`: JSON with dirs, update time, count

Incremental sync compares `(st_mtime_ns, st_size)`; unchanged files reuse cached vectors. `--refresh` forces re-extraction.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[index] saved 0 images` | Verify `--dirs` paths exist and contain supported extensions (.jpg/.jpeg/.png/.bmp/.webp/.gif/.tif/.tiff) |
| Permission errors on UNC share | Confirm read access; never write cache there; reduce `--workers` |
| Poor matches | Try `--weights` preset; inspect top 20 visually; add `--top 40` |
| Slow first scan | Expected; lower `--workers` on spinning disks, raise on SSD. Reuse cache for later searches |
| Report links do not open | UNC paths require the share to be reachable; `file://` links use forward slashes |
| Wrong file reported | Disable `--map-originals` to compare previews directly |

## Supported extensions

`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.gif`, `.tif`, `.tiff` (indexing). `.psb` is handled via `--map-originals` only.
