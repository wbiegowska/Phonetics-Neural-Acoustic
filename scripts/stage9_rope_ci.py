"""
Stage 9 — Confidence Intervals & ROPE
=====================================
Corresponds to Section 8 of the project guidelines.

1. Calculates 95% Confidence Intervals for L1/L2 acoustic contrasts (in Hz)
   using Mixed-Effects Models (Wald CIs as Python proxy for Profile Likelihood).
2. Calculates 95% Bootstrap CIs for neural contrasts (Cosine distance) using 
   speaker-level resampling.
3. Classifies all contrasts against a Region of Practical Equivalence (ROPE):
   - Acoustic ROPE: [-20, +20] Hz
   - Neural ROPE: [0.00, 0.05] Cosine Distance
"""

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial.distance import cosine
import warnings

warnings.filterwarnings('ignore')
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & ROPE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
# Acoustic ROPE is defined by the PDF as [-20, +20] Hz
ACOUSTIC_ROPE_LOW = -20.0
ACOUSTIC_ROPE_HIGH = 20.0


NEURAL_ROPE_MAX = 0.05

B_BOOTSTRAP = 2000
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA 
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("features_acoustic_norm.csv")
wh_data = np.load("features_whisper_pca.npz")
xl_data = np.load("features_xlsr_pca.npz")

valid_mask = wh_data['valid_mask'] & xl_data['valid_mask']
df_valid = df[valid_mask].reset_index(drop=True)

vowels = df_valid[df_valid['phoneme_class'] == 'oral_vowel'].copy().reset_index(drop=True)
v_idx = vowels.index.tolist()

wh_feats = wh_data['layer_upper'][valid_mask][v_idx]
xl_feats = xl_data['layer_upper'][valid_mask][v_idx]

labels = vowels['phoneme'].values
speakers = vowels['speaker'].values
l1_stat = vowels['L1'].values
unique_ph = np.unique(labels)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTION: ROPE CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
def classify_rope(ci_low, ci_high, rope_low, rope_high):
    """
    Classifies a Confidence Interval against ROPE boundaries.
    - Equivalent: CI is completely inside the ROPE.
    - Non-equivalent: CI is completely outside the ROPE.
    - Indeterminate: CI crosses the ROPE boundary.
    """
    if ci_high <= rope_high and ci_low >= rope_low:
        return "Equivalent"
    elif ci_high < rope_low or ci_low > rope_high:
        return "Non-equivalent"
    else:
        return "Indeterminate"

results = []

# ─────────────────────────────────────────────────────────────────────────────
# 2. ACOUSTIC CIs (Hz) & ROPE CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"ACOUSTIC ROPE CLASSIFICATION (ROPE = [{ACOUSTIC_ROPE_LOW} Hz, +{ACOUSTIC_ROPE_HIGH} Hz])")
print("="*60)

for ph in unique_ph:
    sub = vowels[vowels['phoneme'] == ph].dropna(subset=['f1', 'L1', 'speaker'])
    
    # Need sufficient data from both groups to run a mixed model
    if len(sub['L1'].unique()) < 2 or len(sub) < 10:
        continue
        
    try:
        # Fit MixedLM predicting raw F1 (Hz) based on L1, with speaker random intercept
        # C(L1, Treatment('fr')) ensures French is the baseline (0), and Russian is the contrast.
        mdl = smf.mixedlm("f1 ~ C(L1, Treatment('fr'))", sub, groups=sub['speaker']).fit(reml=False)
        
        # The coefficient for Russian represents the L2 - L1 difference in Hz
        coef_name = "C(L1, Treatment('fr'))[T.ru]"
        mean_diff = mdl.params[coef_name]
        ci_low, ci_high = mdl.conf_int().loc[coef_name]
        
        # Classify against ROPE
        classification = classify_rope(ci_low, ci_high, ACOUSTIC_ROPE_LOW, ACOUSTIC_ROPE_HIGH)
        
        results.append({
            'Modality': 'Acoustic (F1 Hz)',
            'Phoneme': ph,
            'Contrast_Mean': mean_diff,
            'CI_Lower': ci_low,
            'CI_Upper': ci_high,
            'ROPE_Status': classification
        })
        print(f" /{ph}/ : Diff = {mean_diff:>6.1f} Hz | 95% CI [{ci_low:>6.1f}, {ci_high:>6.1f}] -> {classification}")
        
    except Exception:
        # Skip if model fails to converge
        pass

# ─────────────────────────────────────────────────────────────────────────────
# 3. NEURAL CIs (Cosine) & ROPE CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"NEURAL ROPE CLASSIFICATION (ROPE = [0.00, {NEURAL_ROPE_MAX}] Cosine Distance)")
print("="*60)

unique_speakers = np.unique(speakers)

def get_neural_bootstrap_ci(feats, labels, l1_stat, speakers, ph, B):
    boot_dists = np.zeros(B)
    for b in range(B):
        # 1. Resample speakers with replacement
        boot_spks = np.random.choice(unique_speakers, size=len(unique_speakers), replace=True)
        
        # 2. Extract their tokens
        idx = np.concatenate([np.where(speakers == s)[0] for s in boot_spks])
        b_feats, b_l1, b_labels = feats[idx], l1_stat[idx], labels[idx]
        
        # 3. Calculate distance for this specific phoneme
        mask_fr = (b_labels == ph) & (b_l1 == 'fr')
        mask_ru = (b_labels == ph) & (b_l1 == 'ru')
        
        if mask_fr.sum() < 1 or mask_ru.sum() < 1:
            boot_dists[b] = np.nan
            continue
            
        c_fr = b_feats[mask_fr].mean(axis=0)
        c_ru = b_feats[mask_ru].mean(axis=0)
        boot_dists[b] = cosine(c_fr, c_ru)
        
    boot_dists = boot_dists[~np.isnan(boot_dists)]
    
    if len(boot_dists) < (B * 0.5):
        return np.nan, np.nan, np.nan
        
    mean_dist = np.mean(boot_dists)
    ci_low = np.percentile(boot_dists, 2.5)
    ci_high = np.percentile(boot_dists, 97.5)
    return mean_dist, ci_low, ci_high

for model_name, feats in [("Whisper PC50", wh_feats), ("XLS-R PC50", xl_feats)]:
    print(f"\nBootstrapping {model_name} (B={B_BOOTSTRAP}) Speaker-Level Resampling...")
    
    for ph in unique_ph:
        mean_dist, ci_low, ci_high = get_neural_bootstrap_ci(feats, labels, l1_stat, speakers, ph, B_BOOTSTRAP)
        
        if np.isnan(mean_dist):
            continue
            
        # Neural ROPE is [0.0, 0.05]. 
        classification = classify_rope(ci_low, ci_high, 0.0, NEURAL_ROPE_MAX)
        
        results.append({
            'Modality': model_name,
            'Phoneme': ph,
            'Contrast_Mean': mean_dist,
            'CI_Lower': ci_low,
            'CI_Upper': ci_high,
            'ROPE_Status': classification
        })
        print(f" /{ph}/ : Dist = {mean_dist:.4f} | 95% CI [{ci_low:.4f}, {ci_high:.4f}] -> {classification}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────────────
df_results = pd.DataFrame(results)
df_results.to_csv("results/rope_classifications.csv", index=False)

print(f"\n{'='*55}")
print("  Stage 9 Complete!")
print("  ROPE Classifications saved to 'results/rope_classifications.csv'")
print("  *Note for PDF: Statsmodels uses Wald CIs as standard instead of Profile Likelihood.*")
print(f"{'='*55}\n")
