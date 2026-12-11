# Dataset report

## Inventory

| Local asset | Photos | Sketches | Paired count | Dimensions |
|---|---:|---:|---:|---|
| `eval_data/cufs_real_photos/` and `eval_data/cufs_real_sketches/` | 188 | 188 | 188 filename-ID matches (pair semantics need dataset provenance confirmation) | 200x250 each |
| `eval_data/ffhq_test/` | 250 | 0 | 0 | 512x512 |

Header dimensions and counts were inspected using Python standard-library file parsing. No transformations were made. The inference pipeline's `load_rgb` subsequently warps/resizes each source to a square 256x256 with cubic interpolation, so aspect ratio is not preserved.

All 188 numeric IDs match between the CUFS-named photo and sketch directories. Exact SHA-256 checks found no byte-identical duplicates within any of the three image folders. This detects exact duplicates only; perceptual duplicates were not tested.

## Split, pairing, and limitations

Saved metrics mention a CUFS 170/18 split (seed 42) for one FID/KID experiment, but no split manifest is stored. Other saved metrics use 250 FFHQ images. Existing per-image CSV filenames identify FFHQ samples but do not provide paired sketches. CUFS photo and sketch filenames use parallel numeric IDs, and the complete ID sets match; dataset documentation was not present, so the identity relationship is plausible but not externally verified here. Do not describe the whole 188-set as a held-out test split without the original split protocol.

No annotation files, missing-ID discrepancy, dataset license, consent documentation, or source/download information were found. The image sets should not be redistributed or described as consented until licensing and provenance are confirmed by the authors.
