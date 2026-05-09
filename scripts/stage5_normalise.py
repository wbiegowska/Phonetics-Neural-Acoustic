"""
Stage 5 — Normalise
====================
Reads features_acoustic.csv, features_whisper.npz, features_xlsr.npz and:
  1. Applies Lobanov normalisation to F1/F2/F3 (computed on vowels only, applied per speaker)
  2. Applies PCA to Whisper and XLS-R vectors → d=2 (visualisation) and d=50 (clustering)
  3. Applies UMAP to Whisper and XLS-R vectors → d=2 (visualisation)
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

try:
    import umap
    UMAP_AVAILABLE = True
except Exception as e:
    print(f"[WARNING] Could not import umap-learn due to: {e}")
    print("          UMAP outputs will be skipped. PCA and Normalisation will proceed.\n")
    UMAP_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

INPUT_ACOUSTIC  = "features_acoustic.csv"
INPUT_WHISPER   = "features_whisper.npz"
INPUT_XLSR      = "features_xlsr.npz"

OUTPUT_ACOUSTIC = "features_acoustic_norm.csv"
OUTPUT_WH_PCA   = "features_whisper_pca.npz"
OUTPUT_XL_PCA   = "features_xlsr_pca.npz"
OUTPUT_WH_UMAP  = "features_whisper_umap.npz"
OUTPUT_XL_UMAP  = "features_xlsr_umap.npz"

PCA_DIMS_VIZ        = 2    # for visualisation plots
PCA_DIMS_CLUSTERING = 50   # for clustering and distance matrices
UMAP_DIMS           = 2    # UMAP always to 2D for visualisation
UMAP_N_NEIGHBORS    = 15   # standard default
UMAP_MIN_DIST       = 0.1  # standard default
RANDOM_STATE        = 42

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: LOBANOV NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

print("Loading acoustic features...")
df = pd.read_csv(INPUT_ACOUSTIC)

print("Applying Lobanov normalisation to F1, F2, and F3...")

# Lobanov  computed ONLY over vowel tokens per speaker \
vowel_mask = df['phoneme_class'].str.contains('vowel', case=False, na=False)

df['f1_norm'] = np.nan
df['f2_norm'] = np.nan
df['f3_norm'] = np.nan

n_speakers_normalised = 0
for spk, spk_df in df.groupby('speaker'):
    # Get only the vowel tokens for this speaker to calculate the parameters
    spk_vowels = spk_df[vowel_mask[spk_df.index]]
    
    f1_vals = spk_vowels['f1'].dropna()
    f2_vals = spk_vowels['f2'].dropna()
    f3_vals = spk_vowels['f3'].dropna()

    if len(f1_vals) < 2 or len(f2_vals) < 2:
        print(f"  [WARNING] Speaker {spk} has too few valid F1/F2 values — skipping Lobanov")
        continue

    f1_mean, f1_std = f1_vals.mean(), f1_vals.std()
    f2_mean, f2_std = f2_vals.mean(), f2_vals.std()
    f3_mean, f3_std = f3_vals.mean(), f3_vals.std()

    if f1_std == 0 or f2_std == 0:
        print(f"  [WARNING] Speaker {spk} has zero std — skipping Lobanov")
        continue

    spk_rows = (df['speaker'] == spk)
    df.loc[spk_rows, 'f1_norm'] = (df.loc[spk_rows, 'f1'] - f1_mean) / f1_std
    df.loc[spk_rows, 'f2_norm'] = (df.loc[spk_rows, 'f2'] - f2_mean) / f2_std
    
    if pd.notna(f3_std) and f3_std > 0:
        df.loc[spk_rows, 'f3_norm'] = (df.loc[spk_rows, 'f3'] - f3_mean) / f3_std
        
    n_speakers_normalised += 1

df.to_csv(OUTPUT_ACOUSTIC, index=False, encoding='utf-8')

print(f"  Lobanov applied to {n_speakers_normalised} speakers")
print(f"  Saved to '{OUTPUT_ACOUSTIC}'")

# Quick sanity check: per-speaker mean of normalised values should be ~0 (on vowels)
spk_means = df[vowel_mask].groupby('speaker')['f1_norm'].mean()
print(f"  Per-speaker F1_norm mean (should be ~0): min={spk_means.min():.3f}, max={spk_means.max():.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: PCA ON NEURAL REPRESENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

def apply_pca(matrix, n_components, label):
    """Standardise then apply PCA. Returns reduced matrix."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    
    safe_components = min(n_components, matrix.shape[1], matrix.shape[0])
    pca = PCA(n_components=safe_components, random_state=RANDOM_STATE)
    
    reduced = pca.fit_transform(scaled)
    explained = pca.explained_variance_ratio_.cumsum()[-1] * 100
    print(f"  {label}: {matrix.shape[1]}d → {reduced.shape[1]}d "
          f"({explained:.1f}% variance explained)")
    return reduced, pca, scaler

# ── Whisper ──────────────────────────────────────────────────────────────────
print("\nLoading Whisper features...")
wh = np.load(INPUT_WHISPER)
wh_valid_mask = wh['valid_mask']
wh_lower_raw  = wh['layer_lower'][wh_valid_mask]   # shape (N_valid, 1024)
wh_upper_raw  = wh['layer_upper'][wh_valid_mask]

print(f"  Valid Whisper tokens: {wh_valid_mask.sum()} / {len(wh_valid_mask)}")
print("Applying PCA to Whisper...")

wh_lower_50d, _, _ = apply_pca(wh_lower_raw, PCA_DIMS_CLUSTERING, "Whisper lower 50d")
wh_upper_50d, _, _ = apply_pca(wh_upper_raw, PCA_DIMS_CLUSTERING, "Whisper upper 50d")
wh_lower_2d,  _, _ = apply_pca(wh_lower_raw, PCA_DIMS_VIZ,        "Whisper lower 2d")
wh_upper_2d,  _, _ = apply_pca(wh_upper_raw, PCA_DIMS_VIZ,        "Whisper upper 2d")

np.savez_compressed(
    OUTPUT_WH_PCA,
    layer_lower=wh_lower_50d,
    layer_upper=wh_upper_50d,
    layer_lower_2d=wh_lower_2d,
    layer_upper_2d=wh_upper_2d,
    valid_mask=wh_valid_mask,
)
print(f"  Saved to '{OUTPUT_WH_PCA}'")

# ── XLS-R ────────────────────────────────────────────────────────────────────
print("\nLoading XLS-R features...")
xl = np.load(INPUT_XLSR)
xl_valid_mask  = xl['valid_mask']
xl_lower_raw   = xl['layer_lower'][xl_valid_mask]
xl_middle_raw  = xl['layer_middle'][xl_valid_mask]
xl_upper_raw   = xl['layer_upper'][xl_valid_mask]

print(f"  Valid XLS-R tokens: {xl_valid_mask.sum()} / {len(xl_valid_mask)}")
print("Applying PCA to XLS-R...")

xl_lower_50d,  _, _ = apply_pca(xl_lower_raw,  PCA_DIMS_CLUSTERING, "XLS-R lower  50d")
xl_middle_50d, _, _ = apply_pca(xl_middle_raw, PCA_DIMS_CLUSTERING, "XLS-R middle 50d")
xl_upper_50d,  _, _ = apply_pca(xl_upper_raw,  PCA_DIMS_CLUSTERING, "XLS-R upper  50d")
xl_lower_2d,   _, _ = apply_pca(xl_lower_raw,  PCA_DIMS_VIZ,        "XLS-R lower  2d")
xl_middle_2d,  _, _ = apply_pca(xl_middle_raw, PCA_DIMS_VIZ,        "XLS-R middle 2d")
xl_upper_2d,   _, _ = apply_pca(xl_upper_raw,  PCA_DIMS_VIZ,        "XLS-R upper  2d")

np.savez_compressed(
    OUTPUT_XL_PCA,
    layer_lower=xl_lower_50d,
    layer_middle=xl_middle_50d,
    layer_upper=xl_upper_50d,
    layer_lower_2d=xl_lower_2d,
    layer_middle_2d=xl_middle_2d,
    layer_upper_2d=xl_upper_2d,
    valid_mask=xl_valid_mask,
)
print(f"  Saved to '{OUTPUT_XL_PCA}'")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: UMAP ON NEURAL REPRESENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

if UMAP_AVAILABLE:
    print("\nApplying UMAP to Whisper (this takes a few minutes)...")

    def apply_umap(matrix, label):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(matrix)
        reducer = umap.UMAP(
            n_components=UMAP_DIMS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            random_state=RANDOM_STATE,
            verbose=False,
        )
        reduced = reducer.fit_transform(scaled)
        print(f"  {label}: {matrix.shape[1]}d → {reduced.shape[1]}d (UMAP)")
        return reduced

    wh_lower_umap_2d  = apply_umap(wh_lower_raw, "Whisper lower")
    wh_upper_umap_2d  = apply_umap(wh_upper_raw, "Whisper upper")
    np.savez_compressed(
        OUTPUT_WH_UMAP,
        layer_lower_2d=wh_lower_umap_2d,
        layer_upper_2d=wh_upper_umap_2d,
        valid_mask=wh_valid_mask,
    )
    print(f"  Saved to '{OUTPUT_WH_UMAP}'")

    print("\nApplying UMAP to XLS-R...")
    xl_lower_umap_2d  = apply_umap(xl_lower_raw,  "XLS-R lower")
    xl_middle_umap_2d = apply_umap(xl_middle_raw, "XLS-R middle")
    xl_upper_umap_2d  = apply_umap(xl_upper_raw,  "XLS-R upper")
    np.savez_compressed(
        OUTPUT_XL_UMAP,
        layer_lower_2d=xl_lower_umap_2d,
        layer_middle_2d=xl_middle_umap_2d,
        layer_upper_2d=xl_upper_umap_2d,
        valid_mask=xl_valid_mask,
    )
    print(f"  Saved to '{OUTPUT_XL_UMAP}'")

print(f"\n{'='*55}")
print(f"  Stage 5 Complete!")
print(f"  All normalised features saved.")
print(f"{'='*55}")
