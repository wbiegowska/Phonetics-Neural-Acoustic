"""
Stage 6 — Descriptive Statistics and Visualisation
====================================================
Corresponds to Section 5 of the project PDF.
Generates:
  Section 5.1 — Acoustic:
    - Summary stats (mean, median, std, IQR, CV) per phoneme × group
    - Variance decomposition (inter/intra-speaker/residual)
    - Vowel chart with 95% confidence ellipses
    - Boxplots F1/F2 by phoneme and group
    - Violin/strip plots of intra-speaker variability
  Section 5.2 — Neural:
    - PCA and UMAP 2D projections (coloured by phoneme, L1, gender)
    - Between-class variance ratio
    - Within/between-phoneme cosine similarity ratio
  Section 5.3 — Cross-representation:
    - Representational Similarity Matrices
    - Mantel test (Spearman rank correlation)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import seaborn as sns
from scipy.spatial.distance import pdist, cosine
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading normalised data...")
df = pd.read_csv("features_acoustic_norm.csv")

vowels = df[df['phoneme_class'] == 'oral_vowel'].copy()
vowels['group'] = vowels['L1'] + "/" + vowels['gender']

# Load neural data
wh_pca   = np.load("features_whisper_pca.npz")
xl_pca   = np.load("features_xlsr_pca.npz")
wh_valid = wh_pca['valid_mask']
xl_valid = xl_pca['valid_mask']

# Align neural arrays with the dataframe using valid_mask
df_wh = df[wh_valid].reset_index(drop=True)
df_xl = df[xl_valid].reset_index(drop=True)

vowels_wh = df_wh[df_wh['phoneme_class'] == 'oral_vowel'].copy()
vowels_xl = df_xl[df_xl['phoneme_class'] == 'oral_vowel'].copy()
vowels_wh['group'] = vowels_wh['L1'] + "/" + vowels_wh['gender']
vowels_xl['group'] = vowels_xl['L1'] + "/" + vowels_xl['gender']

# 2D neural arrays (for visualisation)
wh_upper_2d = wh_pca['layer_upper_2d']
xl_upper_2d = xl_pca['layer_upper_2d']

# 50D arrays (for distance/cosine calculations) — vowel rows only
vowel_idx_wh = vowels_wh.index.tolist()
vowel_idx_xl = vowels_xl.index.tolist()

wh_upper_50d = wh_pca['layer_upper'][vowel_idx_wh]
xl_upper_50d = xl_pca['layer_upper'][vowel_idx_xl]

# ─────────────────────────────────────────────────────────────────────────────
# 2. SECTION 5.1 — ACOUSTIC DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Section 5.1: Acoustic Features ---")

# Summary stats per phoneme × group
stats = vowels.groupby(['phoneme', 'group']).agg(
    mean_f1=('f1_norm', 'mean'),
    median_f1=('f1_norm', 'median'),
    std_f1=('f1_norm', 'std'),
    iqr_f1=('f1_norm', lambda x: x.quantile(0.75) - x.quantile(0.25)),
    cv_f1=('f1_norm', lambda x: x.std() / abs(x.mean()) if x.mean() != 0 else np.nan),
    mean_f2=('f2_norm', 'mean'),
    std_f2=('f2_norm', 'std'),
    n=('f1_norm', 'count'),
).reset_index()
stats.to_csv("results/acoustic_summary_stats.csv", index=False)
print("  Saved: results/acoustic_summary_stats.csv")

# Variance decomposition for F1 (Section 5.1, Equation 2)
print("\n  Variance decomposition for F1_norm:")
decomp_rows = []
for ph in sorted(vowels['phoneme'].unique()):
    ph_data = vowels[vowels['phoneme'] == ph]['f1_norm'].dropna()
    if len(ph_data) < 5:
        continue
    total_var = ph_data.var()
    spk_means = vowels[vowels['phoneme'] == ph].groupby('speaker')['f1_norm'].mean()
    inter_var = spk_means.var()
    intra_var = vowels[vowels['phoneme'] == ph].groupby('speaker')['f1_norm'].var().mean()
    residual  = max(0, total_var - inter_var - intra_var)
    decomp_rows.append({
        'phoneme': ph, 'total_var': round(total_var, 4),
        'inter_speaker': round(inter_var, 4),
        'intra_speaker': round(intra_var, 4),
        'residual': round(residual, 4),
    })
    print(f"  /{ph}/  total={total_var:.3f}  inter={inter_var:.3f}  "
          f"intra={intra_var:.3f}  residual={residual:.3f}")
pd.DataFrame(decomp_rows).to_csv("results/variance_decomposition.csv", index=False)

# Plot 1: Vowel chart (F1 vs F2, axes inverted per IPA convention)
print("\n  Generating vowel chart...")
phoneme_list = sorted(vowels['phoneme'].unique())
palette = sns.color_palette("tab20", len(phoneme_list))
color_map = dict(zip(phoneme_list, palette))

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, group_col, title in zip(
    axes, ['phoneme', 'group'],
    ["By phoneme (all speakers)", "By speaker group"]
):
    hue_order = sorted(vowels[group_col].unique())
    sns.scatterplot(data=vowels, x='f2_norm', y='f1_norm',
                    hue=group_col, hue_order=hue_order,
                    alpha=0.35, s=15, ax=ax)

    # Confidence ellipses (95%) per phoneme
    for ph in phoneme_list:
        sub = vowels[vowels['phoneme'] == ph][['f2_norm', 'f1_norm']].dropna()
        if len(sub) < 5:
            continue
        cov = np.cov(sub.values.T)
        mean = sub.mean().values
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        chi2_val = 5.991  # 95% CI for 2 DOF
        w, h = 2 * np.sqrt(chi2_val * vals)
        ell = Ellipse(mean, width=w, height=h, angle=angle,
                      edgecolor=color_map[ph], facecolor='none',
                      linewidth=1.2, alpha=0.7)
        ax.add_patch(ell)
        ax.annotate(f'/{ph}/', mean, fontsize=7, ha='center', va='center',
                    color=color_map[ph], fontweight='bold')

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("F2 (Lobanov normalised)")
    ax.set_ylabel("F1 (Lobanov normalised)")
    ax.set_title(title)

fig.suptitle("French oral vowels — Lobanov normalised formant space", fontsize=13)
plt.tight_layout()
plt.savefig("results/vowel_chart.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: results/vowel_chart.png")

# Plot 2: Boxplots F1/F2 by phoneme and group
fig, axes = plt.subplots(2, 1, figsize=(14, 10))
for ax, feat, label in zip(axes, ['f1_norm', 'f2_norm'], ['F1 normalised', 'F2 normalised']):
    order = sorted(vowels['phoneme'].unique())
    sns.boxplot(data=vowels, x='phoneme', y=feat, hue='group',
                order=order, ax=ax, palette='Set2')
    ax.set_title(f"{label} distribution by phoneme and group")
    ax.set_xlabel("Phoneme")
    ax.set_ylabel(label)
plt.tight_layout()
plt.savefig("results/formant_boxplots.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: results/formant_boxplots.png")

# Plot 3: Violin + strip plot of intra-speaker variability (Section 5.1 viz #3)
print("  Generating intra-speaker variability plots...")
target_phonemes = ['a', 'i', 'u', 'e', 'ɛ', 'y']
available = [p for p in target_phonemes if p in vowels['phoneme'].unique()]
if available:
    sub = vowels[vowels['phoneme'].isin(available)]
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.violinplot(data=sub, x='phoneme', y='f1_norm', hue='L1',
                   split=True, inner=None, palette='muted', alpha=0.6, ax=ax)
    sns.stripplot(data=sub, x='phoneme', y='f1_norm', hue='L1',
                  dodge=True, size=3, alpha=0.5, palette='dark:.3', ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title='L1')
    ax.set_title("Intra-speaker F1 variability across repetitions (selected vowels)")
    ax.set_xlabel("Phoneme")
    ax.set_ylabel("F1 normalised")
    plt.tight_layout()
    plt.savefig("results/intra_speaker_variability.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: results/intra_speaker_variability.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. SECTION 5.2 — NEURAL REPRESENTATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Section 5.2: Neural Representations ---")

def plot_2d_projection(coords_2d, df_meta, color_col, title, filename):
    """Generic 2D scatter coloured by a metadata column."""
    vals = df_meta[color_col].values
    unique_vals = sorted(set(vals))
    pal = sns.color_palette("tab20", len(unique_vals))
    cmap = dict(zip(unique_vals, pal))

    fig, ax = plt.subplots(figsize=(9, 7))
    for val in unique_vals:
        mask = vals == val
        ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1],
                   c=[cmap[val]], label=str(val), alpha=0.45, s=12)
    ax.legend(title=color_col, bbox_to_anchor=(1.01, 1), loc='upper left',
              fontsize=8, markerscale=2)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=300, bbox_inches='tight')
    plt.close()

# PCA projections — 3 colouring schemes × 2 models = 6 plots
for model_name, coords_2d, df_meta in [
    ("Whisper", wh_upper_2d, df_wh),
    ("XLS-R",   xl_upper_2d, df_xl),
]:
    for col in ['phoneme', 'L1', 'gender']:
        fn = f"neural_pca_{model_name.lower()}_{col}.png"
        plot_2d_projection(coords_2d, df_meta, col,
                           f"{model_name} upper layer — PCA 2D — coloured by {col}", fn)
        print(f"  Saved: results/{fn}")

# UMAP projections 
try:
    wh_umap = np.load("features_whisper_umap.npz")
    xl_umap = np.load("features_xlsr_umap.npz")

    for model_name, umap_data, df_meta in [
        ("Whisper", wh_umap, df_wh),
        ("XLS-R",   xl_umap, df_xl),
    ]:
        coords = umap_data['layer_upper_2d'] if 'layer_upper_2d' in umap_data else umap_data['layer_lower_2d']
        for col in ['phoneme', 'L1', 'gender']:
            fn = f"neural_umap_{model_name.lower()}_{col}.png"
            plot_2d_projection(coords, df_meta, col,
                               f"{model_name} upper layer — UMAP 2D — coloured by {col}", fn)
            print(f"  Saved: results/{fn}")
except FileNotFoundError:
    print("  UMAP files not found — skipping UMAP plots (run Stage 5 with umap-learn)")

# Between-class variance ratio in 2D space
def between_class_variance_ratio(coords_2d, labels):
    overall_mean = coords_2d.mean(axis=0)
    total_var = np.sum((coords_2d - overall_mean) ** 2)
    between_var = 0.0
    for lbl in np.unique(labels):
        g = coords_2d[labels == lbl]
        between_var += len(g) * np.sum((g.mean(axis=0) - overall_mean) ** 2)
    return between_var / total_var if total_var > 0 else np.nan

labels_wh = df_wh['phoneme'].values
labels_xl = df_xl['phoneme'].values

ratio_wh = between_class_variance_ratio(wh_upper_2d, labels_wh)
ratio_xl = between_class_variance_ratio(xl_upper_2d, labels_xl)
print(f"\n  Between-class variance ratio:")
print(f"    Whisper upper PCA 2D: {ratio_wh:.4f}")
print(f"    XLS-R   upper PCA 2D: {ratio_xl:.4f}")

# Within / between phoneme cosine similarity ratio (Section 5.2 bullet 3)
print("\n  Cosine similarity (within vs between phoneme):")
similarity_rows = []
for model_name, feats, labels in [
    ("Whisper", wh_upper_50d, vowels_wh['phoneme'].values),
    ("XLS-R",   xl_upper_50d, vowels_xl['phoneme'].values),
]:
    within_sims, between_sims = [], []
    unique_ph = np.unique(labels)

    for ph in unique_ph:
        ph_vecs = feats[labels == ph]
        if len(ph_vecs) < 2:
            continue
        # Sample at most 200 pairs to keep runtime manageable
        idx = np.random.choice(len(ph_vecs), min(len(ph_vecs), 30), replace=False)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                sim = 1 - cosine(ph_vecs[idx[i]], ph_vecs[idx[j]])
                within_sims.append(sim)

    for i, ph1 in enumerate(unique_ph):
        for ph2 in unique_ph[i + 1:]:
            v1 = feats[labels == ph1].mean(axis=0)
            v2 = feats[labels == ph2].mean(axis=0)
            between_sims.append(1 - cosine(v1, v2))

    within_mean  = np.mean(within_sims)  if within_sims  else np.nan
    between_mean = np.mean(between_sims) if between_sims else np.nan
    ratio = within_mean / between_mean if between_mean > 0 else np.nan
    print(f"    {model_name}: within={within_mean:.4f}  between={between_mean:.4f}  ratio={ratio:.4f}")
    similarity_rows.append({'model': model_name, 'within': within_mean,
                            'between': between_mean, 'ratio': ratio})

pd.DataFrame(similarity_rows).to_csv("results/cosine_similarity_ratios.csv", index=False)

# ─────────────────────────────────────────────────────────────────────────────
# 4. SECTION 5.3 — CROSS-REPRESENTATION COMPARISON (MANTEL TEST)
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Section 5.3: Mantel Test (Representational Similarity) ---")

# Use speaker × phoneme centroids for RSM (manageable matrix size)
common_spk = set(vowels_wh['speaker'].unique()) & set(vowels_xl['speaker'].unique())
common_ph  = set(vowels_wh['phoneme'].unique()) & set(vowels_xl['phoneme'].unique())

def build_centroids(df_meta, feats, speakers, phonemes):
    rows_ac, rows_ne = [], []
    idx_map = []
    for spk in sorted(speakers):
        for ph in sorted(phonemes):
            mask = (df_meta['speaker'] == spk) & (df_meta['phoneme'] == ph)
            if mask.sum() == 0:
                continue
            ac = df_meta.loc[mask, ['f1_norm', 'f2_norm']].dropna()
            ne = feats[mask.values]
            if len(ac) == 0 or len(ne) == 0:
                continue
            rows_ac.append(ac.mean().values)
            rows_ne.append(ne.mean(axis=0))
            idx_map.append((spk, ph))
    return np.array(rows_ac), np.array(rows_ne), idx_map

cents_ac_wh, cents_ne_wh, idx_wh = build_centroids(
    vowels_wh.reset_index(drop=True), wh_upper_50d,
    common_spk, common_ph
)
cents_ac_xl, cents_ne_xl, idx_xl = build_centroids(
    vowels_xl.reset_index(drop=True), xl_upper_50d,
    common_spk, common_ph
)

if len(cents_ac_wh) > 1 and len(cents_ac_xl) > 1:
    dist_ac_wh = pdist(cents_ac_wh, 'euclidean')
    dist_ne_wh = pdist(cents_ne_wh, 'cosine')
    dist_ac_xl = pdist(cents_ac_xl, 'euclidean')
    dist_ne_xl = pdist(cents_ne_xl, 'cosine')
    dist_ne_wh2 = pdist(cents_ne_wh, 'cosine')
    dist_ne_xl2 = pdist(cents_ne_xl, 'cosine')

    r_ac_wh, p_ac_wh = spearmanr(dist_ac_wh, dist_ne_wh)
    r_ac_xl, p_ac_xl = spearmanr(dist_ac_xl, dist_ne_xl)
    r_wh_xl, p_wh_xl = spearmanr(dist_ne_wh2, dist_ne_xl2)

    print(f"  Mantel r (Acoustic vs Whisper): {r_ac_wh:.4f}  p={p_ac_wh:.4f}")
    print(f"  Mantel r (Acoustic vs XLS-R):   {r_ac_xl:.4f}  p={p_ac_xl:.4f}")
    print(f"  Mantel r (Whisper  vs XLS-R):   {r_wh_xl:.4f}  p={p_wh_xl:.4f}")

    mantel_df = pd.DataFrame([
        {'comparison': 'Acoustic vs Whisper', 'r': r_ac_wh, 'p': p_ac_wh},
        {'comparison': 'Acoustic vs XLS-R',   'r': r_ac_xl, 'p': p_ac_xl},
        {'comparison': 'Whisper vs XLS-R',    'r': r_wh_xl, 'p': p_wh_xl},
    ])
    mantel_df.to_csv("results/mantel_test_results.csv", index=False)

print("\n--- Stage 6 complete. All outputs in results/ ---")
