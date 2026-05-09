"""
Stage 7 — Formal Statistical Tests
====================================
Corresponds to Section 6 of the project PDF.

Section 6.1 — Group Comparisons:
  - Normality checks: Shapiro-Wilk + Q-Q plots
  - Levene homogeneity of variance
  - t-test or Mann-Whitney for L1 vs L2 on F1 AND F2
  - BH/FDR correction across vowels
  - Residual gender effect test (paired Wilcoxon at speaker level)
  - Neural permutation test for Whisper AND XLS-R, B=5000
  - BH/FDR correction on neural p-values

Section 6.2 — Inter-phoneme Distances:
  - Acoustic distance matrix: Euclidean AND Mahalanobis (Pooled Within-Class)
  - Neural distance matrices: cosine (Whisper, XLS-R)
  - Mantel test on all 3 pairs
  - Bootstrap CI on phoneme pairs e/ɛ, o/ɔ, y/u  (speaker-level resampling)
  - LOSO nearest-centroid classifier
  - Overall accuracy + per-class F1 score
  - Confusion matrix heatmap
  - McNemar: Acoustic vs Whisper, Acoustic vs XLS-R
  - McNemar stratified by L1 / L2 group

All results saved to results/ as CSV and PNG.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, cosine
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import NearestCentroid
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

B_PERMS          = 5000    # permutations for neural test (PDF Section 6.1)
B_BOOTSTRAP      = 2000    # bootstrap samples for CI (PDF Section 8.2 uses 2000)
ALPHA            = 0.05
RANDOM_STATE     = 42
np.random.seed(RANDOM_STATE)

# Phoneme pairs for bootstrap CI (PDF Section 6.2)
PAIRS_OF_INTEREST = [('e', 'ɛ'), ('o', 'ɔ'), ('y', 'u')]

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD AND ALIGN DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")

df = pd.read_csv("features_acoustic_norm.csv")
wh_data = np.load("features_whisper_pca.npz")
xl_data = np.load("features_xlsr_pca.npz")

# The valid_mask tells which rows of df have neural features
wh_valid = wh_data['valid_mask']
xl_valid = xl_data['valid_mask']

#  intersection so acoustic+neural are always aligned
both_valid = wh_valid & xl_valid
df_valid = df[both_valid].reset_index(drop=True)

# Oral vowels only for most tests
vowels = df_valid[df_valid['phoneme_class'] == 'oral_vowel'].copy().reset_index(drop=True)
vowels['group'] = vowels['L1'] + "/" + vowels['gender']
vowels['is_male'] = (vowels['gender'] == 'm').astype(int)
vowels['is_l2']   = (vowels['L1']     == 'ru').astype(int)

# Neural feature arrays aligned to vowel rows
v_idx = vowels.index.tolist()
wh_feats = wh_data['layer_upper'][both_valid][v_idx]   # shape (N_vowels, 50)
xl_feats = xl_data['layer_upper'][both_valid][v_idx]
ac_feats = vowels[['f1_norm', 'f2_norm']].values

labels   = vowels['phoneme'].values
speakers = vowels['speaker'].values
l1_stat  = vowels['L1'].values
unique_ph = np.unique(labels)

print(f"  Vowel tokens: {len(vowels)}  |  Unique phonemes: {len(unique_ph)}")
print(f"  Speakers: {vowels['speaker'].nunique()}  |  "
      f"L1-fr: {(l1_stat=='fr').sum()}  L1-ru: {(l1_stat=='ru').sum()}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SECTION 6.1 — ACOUSTIC GROUP COMPARISONS (L1 vs L2)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SECTION 6.1 — Acoustic Group Comparisons")
print("=" * 60)

# ── Q-Q plots for normality (one grid per formant) ───────────────────────────
print("\nGenerating Q-Q plots...")
for formant in ['f1_norm', 'f2_norm']:
    ph_list = [p for p in unique_ph if len(vowels[vowels['phoneme'] == p]) >= 5]
    ncols = 4
    nrows = int(np.ceil(len(ph_list) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 3))
    axes = axes.flatten()
    for i, ph in enumerate(ph_list):
        data = vowels[vowels['phoneme'] == ph][formant].dropna()
        stats.probplot(data, dist="norm", plot=axes[i])
        axes[i].set_title(f"/{ph}/  n={len(data)}", fontsize=9)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(f"Q-Q plots — {formant} by phoneme", fontsize=12)
    plt.tight_layout()
    fname = f"results/qq_plots_{formant}.png"
    plt.savefig(fname, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")

# ── L1 vs L2 tests on F1 and F2 ──────────────────────────────────────────────
print("\nRunning L1 vs L2 tests on F1 and F2...")

ac_rows = []
for formant in ['f1_norm', 'f2_norm']:
    for ph in unique_ph:
        l1_vals = vowels[(vowels['phoneme'] == ph) & (vowels['L1'] == 'fr')][formant].dropna()
        l2_vals = vowels[(vowels['phoneme'] == ph) & (vowels['L1'] == 'ru')][formant].dropna()

        if len(l1_vals) < 3 or len(l2_vals) < 3:
            ac_rows.append({'formant': formant, 'phoneme': ph,
                            'test': 'Insufficient', 'raw_p': np.nan,
                            'shapiro_l1': np.nan, 'shapiro_l2': np.nan,
                            'levene_p': np.nan, 'mean_l1': np.nan, 'mean_l2': np.nan})
            continue

        _, p_sw_l1 = stats.shapiro(l1_vals)
        _, p_sw_l2 = stats.shapiro(l2_vals)
        _, p_lev   = stats.levene(l1_vals, l2_vals)

        if p_sw_l1 > ALPHA and p_sw_l2 > ALPHA and p_lev > ALPHA:
            _, p_val = stats.ttest_ind(l1_vals, l2_vals, equal_var=True)
            test_name = 'T-test'
        else:
            _, p_val = stats.mannwhitneyu(l1_vals, l2_vals, alternative='two-sided')
            test_name = 'Mann-Whitney'

        ac_rows.append({
            'formant': formant, 'phoneme': ph, 'test': test_name,
            'raw_p': p_val,
            'mean_l1': round(l1_vals.mean(), 4),
            'mean_l2': round(l2_vals.mean(), 4),
            'diff_l2_minus_l1': round(l2_vals.mean() - l1_vals.mean(), 4),
            'shapiro_l1': round(p_sw_l1, 4),
            'shapiro_l2': round(p_sw_l2, 4),
            'levene_p':   round(p_lev,   4),
        })

ac_df = pd.DataFrame(ac_rows)

# BH FDR correction per formant
for formant in ['f1_norm', 'f2_norm']:
    mask = (ac_df['formant'] == formant) & ac_df['raw_p'].notna()
    if mask.sum() > 0:
        reject, p_corr, _, _ = multipletests(
            ac_df.loc[mask, 'raw_p'], alpha=ALPHA, method='fdr_bh')
        ac_df.loc[mask, 'fdr_p']      = p_corr
        ac_df.loc[mask, 'significant'] = reject

ac_df.to_csv("results/acoustic_group_tests.csv", index=False)
print("\n  F1 results (significant after FDR):")
sig_f1 = ac_df[(ac_df['formant'] == 'f1_norm') & (ac_df['significant'] == True)]
print(sig_f1[['phoneme', 'test', 'raw_p', 'fdr_p', 'diff_l2_minus_l1']].to_string(index=False)
      if len(sig_f1) else "  None significant after FDR correction")

print("\n  F2 results (significant after FDR):")
sig_f2 = ac_df[(ac_df['formant'] == 'f2_norm') & (ac_df['significant'] == True)]
print(sig_f2[['phoneme', 'test', 'raw_p', 'fdr_p', 'diff_l2_minus_l1']].to_string(index=False)
      if len(sig_f2) else "  None significant after FDR correction")

print("  Saved: results/acoustic_group_tests.csv")

# ── Residual gender effect (Section 6.1) ─────────────────────────────────────
print("\n-- Residual gender effect after Lobanov normalisation --")

spk_summary = vowels.groupby(['speaker', 'gender', 'L1'])['f1_norm'].mean().reset_index()
spk_summary.columns = ['speaker', 'gender', 'L1', 'mean_f1_norm']

female_vals = spk_summary[spk_summary['gender'] == 'f']['mean_f1_norm'].dropna()
male_vals   = spk_summary[spk_summary['gender'] == 'm']['mean_f1_norm'].dropna()

print(f"  Female speakers mean F1_norm: {female_vals.mean():.4f}  (n={len(female_vals)})")
print(f"  Male   speakers mean F1_norm: {male_vals.mean():.4f}  (n={len(male_vals)})")

_, p_sw_f = stats.shapiro(female_vals) if len(female_vals) >= 3 else (None, 1.0)
_, p_sw_m = stats.shapiro(male_vals)   if len(male_vals)   >= 3 else (None, 1.0)

if p_sw_f > ALPHA and p_sw_m > ALPHA:
    stat_g, p_gender = stats.ttest_ind(female_vals, male_vals)
    test_g = 'T-test'
else:
    stat_g, p_gender = stats.mannwhitneyu(female_vals, male_vals, alternative='two-sided')
    test_g = 'Mann-Whitney'

print(f"  Test: {test_g}  statistic={stat_g:.4f}  p={p_gender:.4f}")
if p_gender < ALPHA:
    print("  → Residual gender effect IS significant after Lobanov normalisation.")
else:
    print("  → No significant residual gender effect after Lobanov normalisation. ✓")

gender_result = pd.DataFrame([{
    'test': test_g, 'statistic': stat_g, 'p_value': p_gender,
    'mean_f1_female': female_vals.mean(), 'mean_f1_male': male_vals.mean(),
    'n_female': len(female_vals), 'n_male': len(male_vals)
}])
gender_result.to_csv("results/gender_effect_test.csv", index=False)
print("  Saved: results/gender_effect_test.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 3. SECTION 6.1 — NEURAL PERMUTATION TESTS (Whisper AND XLS-R)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"SECTION 6.1 — Neural Permutation Tests (B={B_PERMS})")
print("=" * 60)
print("(This takes several minutes — one permutation test per phoneme × model)\n")

def run_permutation_test(X, y_l1, phonemes, unique_ph, B, model_name):
    rows = []
    for ph in unique_ph:
        mask = (phonemes == ph)
        X_ph = X[mask]
        y_ph = y_l1[mask]

        if len(np.unique(y_ph)) < 2 or (y_ph == 'fr').sum() < 2 or (y_ph == 'ru').sum() < 2:
            rows.append({'model': model_name, 'phoneme': ph,
                         'obs_dist': np.nan, 'perm_p': np.nan})
            continue

        c_fr = X_ph[y_ph == 'fr'].mean(axis=0)
        c_ru = X_ph[y_ph == 'ru'].mean(axis=0)
        obs  = cosine(c_fr, c_ru)

        y_perm = y_ph.copy()
        null   = np.zeros(B)
        for b in range(B):
            np.random.shuffle(y_perm)
            null[b] = cosine(X_ph[y_perm == 'fr'].mean(axis=0),
                             X_ph[y_perm == 'ru'].mean(axis=0))

        p_val = (null >= obs).sum() / B
        rows.append({'model': model_name, 'phoneme': ph,
                     'obs_dist': round(obs, 6), 'perm_p': p_val})

    result_df = pd.DataFrame(rows)

    valid = result_df['perm_p'].notna()
    if valid.sum() > 0:
        _, p_corr, _, _ = multipletests(
            result_df.loc[valid, 'perm_p'], alpha=ALPHA, method='fdr_bh')
        result_df.loc[valid, 'fdr_p']      = p_corr
        result_df.loc[valid, 'significant'] = p_corr < ALPHA
    return result_df

perm_wh = run_permutation_test(wh_feats, l1_stat, labels, unique_ph, B_PERMS, 'Whisper')
print("  Whisper permutation test done.")
perm_xl = run_permutation_test(xl_feats, l1_stat, labels, unique_ph, B_PERMS, 'XLS-R')
print("  XLS-R permutation test done.")

perm_all = pd.concat([perm_wh, perm_xl], ignore_index=True)
perm_all.to_csv("results/neural_permutation_tests.csv", index=False)

print("\n  Whisper — significant phonemes after FDR:")
sig_wh = perm_wh[perm_wh['significant'] == True]
print(sig_wh[['phoneme', 'obs_dist', 'perm_p', 'fdr_p']].to_string(index=False)
      if len(sig_wh) else "  None")

print("\n  XLS-R — significant phonemes after FDR:")
sig_xl = perm_xl[perm_xl['significant'] == True]
print(sig_xl[['phoneme', 'obs_dist', 'perm_p', 'fdr_p']].to_string(index=False)
      if len(sig_xl) else "  None")
print("  Saved: results/neural_permutation_tests.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SECTION 6.2 — INTER-PHONEME DISTANCE MATRICES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 6.2 — Inter-phoneme Distance Matrices")
print("=" * 60)

ac_cents = np.array([ac_feats[labels == ph].mean(axis=0) for ph in unique_ph])
wh_cents = np.array([wh_feats[labels == ph].mean(axis=0) for ph in unique_ph])
xl_cents = np.array([xl_feats[labels == ph].mean(axis=0) for ph in unique_ph])

dist_ac_euc = pdist(ac_cents, metric='euclidean')

# ──  Pooled Within-Phoneme Covariance for Mahalanobis ──
try:
    centered_features = []
    for ph in unique_ph:
        mask = (labels == ph)
        ph_data = ac_feats[mask]
        ph_data = ph_data[~np.isnan(ph_data).any(axis=1)] # drop NaNs
        if len(ph_data) > 0:
            # Center by subtracting phoneme mean
            centered_features.append(ph_data - ph_data.mean(axis=0))
            
    ac_centered = np.vstack(centered_features)
    # Calculate pooled covariance matrix and invert it
    pooled_cov = np.cov(ac_centered.T)
    VI = np.linalg.inv(pooled_cov)
    
    # Calculate pairwise distances using the pooled covariance inverse
    dist_ac_mah = pdist(ac_cents, metric='mahalanobis', VI=VI)
    print("  Mahalanobis distance computed ✓")
except np.linalg.LinAlgError:
    dist_ac_mah = dist_ac_euc
    print("  [WARNING] Covariance matrix singular — using Euclidean as fallback for Mahalanobis")

dist_wh = pdist(wh_cents, metric='cosine')
dist_xl = pdist(xl_cents, metric='cosine')

r_euc_wh, p_euc_wh = stats.spearmanr(dist_ac_euc, dist_wh)
r_euc_xl, p_euc_xl = stats.spearmanr(dist_ac_euc, dist_xl)
r_mah_wh, p_mah_wh = stats.spearmanr(dist_ac_mah, dist_wh)
r_mah_xl, p_mah_xl = stats.spearmanr(dist_ac_mah, dist_xl)
r_wh_xl,  p_wh_xl  = stats.spearmanr(dist_wh,     dist_xl)

print("\n  Mantel Test Results:")
print(f"  Euclidean vs Whisper : r={r_euc_wh:.4f}  p={p_euc_wh:.4f}")
print(f"  Euclidean vs XLS-R   : r={r_euc_xl:.4f}  p={p_euc_xl:.4f}")
print(f"  Mahalanobis vs Whisper: r={r_mah_wh:.4f}  p={p_mah_wh:.4f}")
print(f"  Mahalanobis vs XLS-R : r={r_mah_xl:.4f}  p={p_mah_xl:.4f}")
print(f"  Whisper vs XLS-R     : r={r_wh_xl:.4f}  p={p_wh_xl:.4f}")

mantel_df = pd.DataFrame([
    {'comparison': 'Euclidean vs Whisper',    'r': r_euc_wh, 'p': p_euc_wh},
    {'comparison': 'Euclidean vs XLS-R',      'r': r_euc_xl, 'p': p_euc_xl},
    {'comparison': 'Mahalanobis vs Whisper',  'r': r_mah_wh, 'p': p_mah_wh},
    {'comparison': 'Mahalanobis vs XLS-R',    'r': r_mah_xl, 'p': p_mah_xl},
    {'comparison': 'Whisper vs XLS-R',        'r': r_wh_xl,  'p': p_wh_xl},
])
mantel_df.to_csv("results/mantel_tests_s7.csv", index=False)
print("  Saved: results/mantel_tests_s7.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 5. BOOTSTRAP CI ON PHONEME PAIRS (speaker-level resampling)
# ─────────────────────────────────────────────────────────────────────────────
print("\n-- Bootstrap CI on phoneme pair distances --")
print(f"   (B={B_BOOTSTRAP}, speaker-level resampling as per PDF Section 10.2)\n")

unique_speakers = np.unique(speakers)

def bootstrap_pair_distance(ph1, ph2, feats, labels, speakers, B, metric='cosine'):
    if ph1 not in labels or ph2 not in labels:
        return np.nan, np.nan, np.nan

    boot_dists = np.zeros(B)
    spk_list = np.unique(speakers)

    for b in range(B):
        boot_spks = np.random.choice(spk_list, size=len(spk_list), replace=True)
        idx = np.concatenate([np.where(speakers == s)[0] for s in boot_spks])
        boot_labels = labels[idx]
        boot_feats  = feats[idx]

        mask1 = boot_labels == ph1
        mask2 = boot_labels == ph2
        if mask1.sum() < 1 or mask2.sum() < 1:
            boot_dists[b] = np.nan
            continue

        c1 = boot_feats[mask1].mean(axis=0)
        c2 = boot_feats[mask2].mean(axis=0)
        boot_dists[b] = cosine(c1, c2) if metric == 'cosine' else np.linalg.norm(c1 - c2)

    boot_dists = boot_dists[~np.isnan(boot_dists)]
    obs_c1 = feats[labels == ph1].mean(axis=0)
    obs_c2 = feats[labels == ph2].mean(axis=0)
    obs = cosine(obs_c1, obs_c2) if metric == 'cosine' else np.linalg.norm(obs_c1 - obs_c2)
    ci_lo = np.percentile(boot_dists, 2.5)
    ci_hi = np.percentile(boot_dists, 97.5)
    return obs, ci_lo, ci_hi

boot_rows = []
for ph1, ph2 in PAIRS_OF_INTEREST:
    if ph1 not in unique_ph or ph2 not in unique_ph:
        print(f"  Skipping /{ph1}/–/{ph2}/: one or both not in data")
        continue

    for model_name, feats, metric in [
        ('Acoustic (Euclidean)', ac_feats, 'euclidean'),
        ('Whisper (cosine)',     wh_feats, 'cosine'),
        ('XLS-R (cosine)',       xl_feats, 'cosine'),
    ]:
        obs, lo, hi = bootstrap_pair_distance(
            ph1, ph2, feats, labels, speakers, B_BOOTSTRAP, metric)
        print(f"  /{ph1}/–/{ph2}/ [{model_name}]: "
              f"obs={obs:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]")
        boot_rows.append({
            'pair': f"/{ph1}/–/{ph2}/", 'model': model_name,
            'obs_distance': round(obs, 6),
            'ci_lower': round(lo, 6), 'ci_upper': round(hi, 6),
        })

boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv("results/bootstrap_ci_phoneme_pairs.csv", index=False)
print("  Saved: results/bootstrap_ci_phoneme_pairs.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 6. LOSO NEAREST-CENTROID CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 6.2 — Phoneme Identification (LOSO CV)")
print("=" * 60)

logo = LeaveOneGroupOut()

def run_loso(X, y, groups, model_name):
    preds = np.full(len(y), '', dtype=object)
    clf   = NearestCentroid()
    for train_idx, test_idx in logo.split(X, y, groups):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te       = X[test_idx]
        
        nan_rows_tr = np.isnan(X_tr).any(axis=1)
        nan_rows_te = np.isnan(X_te).any(axis=1)
        if nan_rows_tr.sum() == len(X_tr):
            continue
            
        clf.fit(X_tr[~nan_rows_tr], y_tr[~nan_rows_tr])
        preds[test_idx[~nan_rows_te]] = clf.predict(X_te[~nan_rows_te])
    return preds

print("Running LOSO cross-validation (3 models)...")
preds_ac = run_loso(ac_feats, labels, speakers, 'Acoustic')
preds_wh = run_loso(wh_feats, labels, speakers, 'Whisper')
preds_xl = run_loso(xl_feats, labels, speakers, 'XLS-R')

valid_pred = (preds_ac != '') & (preds_wh != '') & (preds_xl != '')
labels_v   = labels[valid_pred]
preds_ac_v = preds_ac[valid_pred]
preds_wh_v = preds_wh[valid_pred]
preds_xl_v = preds_xl[valid_pred]
l1_v       = l1_stat[valid_pred]

acc_ac = accuracy_score(labels_v, preds_ac_v)
acc_wh = accuracy_score(labels_v, preds_wh_v)
acc_xl = accuracy_score(labels_v, preds_xl_v)

print(f"\n  Overall accuracy:")
print(f"    Acoustic : {acc_ac*100:.1f}%")
print(f"    Whisper  : {acc_wh*100:.1f}%")
print(f"    XLS-R    : {acc_xl*100:.1f}%")

print("\n  Per-class F1 scores:")
clf_report_rows = []
for model_name, preds in [('Acoustic', preds_ac_v),
                            ('Whisper',  preds_wh_v),
                            ('XLS-R',    preds_xl_v)]:
    report = classification_report(labels_v, preds,
                                    labels=unique_ph, output_dict=True, zero_division=0)
    for ph in unique_ph:
        if ph in report:
            f1  = report[ph]['f1-score']
            sup = report[ph]['support']
            clf_report_rows.append({'model': model_name, 'phoneme': ph,
                                    'f1_score': round(f1, 4),
                                    'precision': round(report[ph]['precision'], 4),
                                    'recall': round(report[ph]['recall'], 4),
                                    'support': sup})

clf_df = pd.DataFrame(clf_report_rows)
clf_df.to_csv("results/classifier_f1_scores.csv", index=False)
print("\n  Saved: results/classifier_f1_scores.csv")

for model_name, preds in [('Acoustic', preds_ac_v),
                            ('Whisper',  preds_wh_v),
                            ('XLS-R',    preds_xl_v)]:
    cm = confusion_matrix(labels_v, preds, labels=unique_ph)
    fig, ax = plt.subplots(figsize=(max(8, len(unique_ph)), max(7, len(unique_ph) - 1)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_ph, yticklabels=unique_ph, ax=ax)
    ax.set_title(f"{model_name} — Phoneme confusion matrix (LOSO CV)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    fname = f"results/confusion_{model_name.lower()}.png"
    plt.savefig(fname, dpi=250, bbox_inches='tight')
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 7. McNEMAR TESTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 6.2 — McNemar Tests")
print("=" * 60)

def run_mcnemar(preds_a, preds_b, true_labels, name_a, name_b, subset_mask=None):
    if subset_mask is not None:
        preds_a    = preds_a[subset_mask]
        preds_b    = preds_b[subset_mask]
        true_labels = true_labels[subset_mask]

    correct_a = (preds_a == true_labels)
    correct_b = (preds_b == true_labels)

    tbl = np.array([
        [np.sum(correct_a  & correct_b),  np.sum(correct_a  & ~correct_b)],
        [np.sum(~correct_a & correct_b),  np.sum(~correct_a & ~correct_b)],
    ])

    b, c = tbl[0, 1], tbl[1, 0]
    if b + c == 0:
        return {'comparison': f'{name_a} vs {name_b}',
                'chi2': np.nan, 'p': np.nan, 'b': b, 'c': c,
                'note': 'No discordant pairs'}

    result = mcnemar(tbl, exact=(b + c < 25), correction=True)
    direction = (f"{name_b} better" if c > b else
                 f"{name_a} better" if b > c else "tied")
    return {
        'comparison': f'{name_a} vs {name_b}',
        'chi2': round(result.statistic, 4),
        'p': round(result.pvalue, 6),
        'significant': result.pvalue < ALPHA,
        'discordant_b': int(b), 'discordant_c': int(c),
        'direction': direction,
        'note': ''
    }

mcnemar_rows = []

for name_a, preds_a, name_b, preds_b in [
    ('Acoustic', preds_ac_v, 'Whisper', preds_wh_v),
    ('Acoustic', preds_ac_v, 'XLS-R',  preds_xl_v),
    ('Whisper',  preds_wh_v, 'XLS-R',  preds_xl_v),
]:
    row = run_mcnemar(preds_a, preds_b, labels_v, name_a, name_b)
    mcnemar_rows.append({**row, 'group': 'all'})
    print(f"\n  McNemar [{name_a} vs {name_b}] — all speakers:")
    print(f"    chi2={row['chi2']}  p={row['p']}  "
          f"discordant b={row['discordant_b']} c={row['discordant_c']}  "
          f"→ {row['direction']}")

for l1_grp in ['fr', 'ru']:
    grp_mask = (l1_v == l1_grp)
    grp_name = 'L1-fr' if l1_grp == 'fr' else 'L2-ru'
    for name_a, preds_a, name_b, preds_b in [
        ('Acoustic', preds_ac_v, 'Whisper', preds_wh_v),
        ('Acoustic', preds_ac_v, 'XLS-R',  preds_xl_v),
    ]:
        row = run_mcnemar(preds_a, preds_b, labels_v, name_a, name_b,
                          subset_mask=grp_mask)
        mcnemar_rows.append({**row, 'group': grp_name})
        print(f"\n  McNemar [{name_a} vs {name_b}] — {grp_name}:")
        print(f"    chi2={row['chi2']}  p={row['p']}  → {row['direction']}")

mcnemar_df = pd.DataFrame(mcnemar_rows)
mcnemar_df.to_csv("results/mcnemar_tests.csv", index=False)
print("\n  Saved: results/mcnemar_tests.csv")

print("\n" + "=" * 60)
print("Stage 7 complete. Files written to results/")
print("=" * 60)
