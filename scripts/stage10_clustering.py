"""
Stage 10 — Hierarchical Clustering
==================================
Corresponds to Section 9 of the project guidelines.

Performs Agglomerative Clustering (Ward's minimum variance) to discover
phonological structure without prior labels. Evaluates the discovered
clusters against ground-truth phonetic labels using the Adjusted Rand Index (ARI).
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data for clustering...")
df = pd.read_csv("features_acoustic_norm.csv")
wh_data = np.load("features_whisper_pca.npz")
xl_data = np.load("features_xlsr_pca.npz")

valid_mask = wh_data['valid_mask'] & xl_data['valid_mask']
df_valid = df[valid_mask].reset_index(drop=True)

wh_feats = wh_data['layer_upper'][valid_mask]
xl_feats = xl_data['layer_upper'][valid_mask]

# ─────────────────────────────────────────────────────────────────────────────
# DICTIONARIES FOR GROUND TRUTH LABELS
# ─────────────────────────────────────────────────────────────────────────────
# Based on standard IPA classifications for French/Russian vowels
FRONT_BACK_MAP = {
    'i':'front', 'e':'front', 'ɛ':'front', 'a':'front', 'y':'front', 'ø':'front', 
    'œ':'front', 'u':'back', 'o':'back', 'ɔ':'back', 'ɑ':'back', 'ə':'central', 
    'ɪ':'front', 'ʉ':'central', 'ə̰':'central', 'aː':'front', 'u:':'back', 
    'i̥':'front', 'y̥':'front', 'ø̰':'front', 'a̰':'front', 'ɛ̰':'front'
}

HEIGHT_MAP = {
    'i':'high', 'y':'high', 'u':'high', 'ɪ':'high', 'ʉ':'high', 
    'e':'mid', 'ø':'mid', 'o':'mid', 'ə':'mid', 'ɛ':'mid', 'œ':'mid', 'ɔ':'mid', 
    'a':'low', 'ɑ':'low', 'ə̰':'mid', 'aː':'low', 'u:':'high', 
    'i̥':'high', 'y̥':'high', 'ø̰':'mid', 'a̰':'low', 'ɛ̰':'mid'
}

results_ari = []

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1: CLUSTER FRENCH ORAL VOWELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Task 1: Clustering French Oral Vowels ---")
# Filter for L1 French Oral Vowels to prevent L2 interference
vowels_fr = df_valid[(df_valid['L1'] == 'fr') & (df_valid['phoneme_class'] == 'oral_vowel')].copy()

# Map the ground truth labels
vowels_fr['front_back'] = vowels_fr['phoneme'].map(FRONT_BACK_MAP)
vowels_fr['height'] = vowels_fr['phoneme'].map(HEIGHT_MAP)

# Drop any rows where the mapping failed or acoustic features are missing
vowels_fr = vowels_fr.dropna(subset=['front_back', 'height', 'f1_norm', 'f2_norm'])
idx_fr = vowels_fr.index.tolist()

X_ac = vowels_fr[['f1_norm', 'f2_norm']].values
X_wh = wh_feats[idx_fr]
X_xl = xl_feats[idx_fr]

y_fb = vowels_fr['front_back'].values
y_ht = vowels_fr['height'].values

models = [("Acoustic", X_ac), ("Whisper", X_wh), ("XLS-R", X_xl)]

for name, X in models:
    # Cluster into 2 (Front vs Back)
    preds_2 = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(X)
    ari_fb = adjusted_rand_score(y_fb, preds_2)
    
    # Cluster into 3 (High vs Mid vs Low)
    preds_3 = AgglomerativeClustering(n_clusters=3, linkage='ward').fit_predict(X)
    ari_ht = adjusted_rand_score(y_ht, preds_3)
    
    results_ari.append({'Task': 'Front/Back (K=2)', 'Model': name, 'ARI': round(ari_fb, 4)})
    results_ari.append({'Task': 'Height (K=3)', 'Model': name, 'ARI': round(ari_ht, 4)})
    
    print(f"  {name:10s} -> Front/Back ARI: {ari_fb:.4f} | Height ARI: {ari_ht:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 2: CLUSTER CONSONANTS VS VOWELS (NEURAL ONLY)
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Task 2: Clustering Consonants vs. Vowels ---")
cv_mask = df_valid['phoneme_class'].isin(['oral_vowel', 'nasal_vowel', 'consonant'])
df_cv = df_valid[cv_mask].copy()

# Create binary ground truth
df_cv['is_vowel'] = df_cv['phoneme_class'].str.contains('vowel').astype(int)
y_cv = df_cv['is_vowel'].values
idx_cv = df_cv.index.tolist()

X_cv_wh = wh_feats[idx_cv]
X_cv_xl = xl_feats[idx_cv]

for name, X in [("Whisper", X_cv_wh), ("XLS-R", X_cv_xl)]:
    preds_cv = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(X)
    ari_cv = adjusted_rand_score(y_cv, preds_cv)
    results_ari.append({'Task': 'Consonant/Vowel (K=2)', 'Model': name, 'ARI': round(ari_cv, 4)})
    print(f"  {name:10s} -> Consonant/Vowel ARI: {ari_cv:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# TASK 3: CLUSTER SPEAKERS & PLOT DENDROGRAMS
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- Task 3: Clustering Speakers (L1 and Gender) ---")
#a single robust representation vector per speaker by taking 
# the mean of their entire neural/acoustic space across all tokens.
speakers = df_valid['speaker'].unique()

spk_ac, spk_wh, spk_xl, spk_l1, spk_gen = [], [], [], [], []

for spk in speakers:
    mask = (df_valid['speaker'] == spk)
    
    # Acoustic (mean of vowels only, dropping NaNs)
    ac_data = df_valid.loc[mask, ['f1_norm', 'f2_norm']].dropna().values
    spk_ac.append(ac_data.mean(axis=0) if len(ac_data) > 0 else np.array([0, 0]))
    
    # Neural (mean of all valid tokens)
    spk_wh.append(wh_feats[mask].mean(axis=0))
    spk_xl.append(xl_feats[mask].mean(axis=0))
    
    # Ground truth labels
    spk_l1.append(df_valid.loc[mask, 'L1'].values[0])
    spk_gen.append(df_valid.loc[mask, 'gender'].values[0])

spk_ac = np.array(spk_ac)
spk_wh = np.array(spk_wh)
spk_xl = np.array(spk_xl)

# Build labels for the dendrogram
spk_labels = [f"{l1}_{gen}_{spk}" for l1, gen, spk in zip(spk_l1, spk_gen, speakers)]

def plot_dendrogram(X, title, filename):
    Z = linkage(X, method='ward')
    plt.figure(figsize=(10, 6))
    dendrogram(Z, labels=spk_labels, leaf_rotation=90, leaf_font_size=10)
    plt.title(f"Speaker Clustering Dendrogram ({title})")
    plt.ylabel("Ward's Distance")
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=300)
    plt.close()

spk_models = [("Acoustic", spk_ac), ("Whisper", spk_wh), ("XLS-R", spk_xl)]

for name, X in spk_models:
    # Plot Dendrogram
    plot_dendrogram(X, name, f"dendrogram_{name.lower()}.png")
    
    # Calculate ARI for K=2 (Testing against L1 and Gender)
    preds_spk = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(X)
    ari_l1 = adjusted_rand_score(spk_l1, preds_spk)
    ari_gen = adjusted_rand_score(spk_gen, preds_spk)
    
    results_ari.append({'Task': 'Speaker L1 (K=2)', 'Model': name, 'ARI': round(ari_l1, 4)})
    results_ari.append({'Task': 'Speaker Gender (K=2)', 'Model': name, 'ARI': round(ari_gen, 4)})
    
    print(f"  {name:10s} -> L1 Recovery ARI: {ari_l1:.4f} | Gender Recovery ARI: {ari_gen:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SAVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
pd.DataFrame(results_ari).to_csv("results/clustering_ari_summary.csv", index=False)

print(f"\n{'='*55}")
print("  Dendrograms saved to 'results/'")
print("  ARI Summary saved to 'results/clustering_ari_summary.csv'")
print(f"{'='*55}\n")
