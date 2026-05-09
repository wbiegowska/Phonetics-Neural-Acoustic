"""
Stage 8 — Linear Mixed-Effects Models (LMEMs)
=============================================
Corresponds to Section 7 of the project guidelines.

Fits mixed-effects models for:
  - Acoustic data: f1_norm
  - Neural data: PC1 to PC5 for both Whisper and XLS-R
  
Fixed effects: L1, gender, phoneme, and L1*gender interaction.
Random effects: Speaker (intercept).

Performs Likelihood Ratio Tests (LRT) and AIC comparisons 
between nested models (Base vs Interaction).
Computes pseudo-R2 (Marginal and Conditional).
"""

import os
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy.stats import chi2
import warnings

warnings.filterwarnings('ignore')
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD AND PREPARE DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data for Linear Mixed-Effects Models...")
df = pd.read_csv("features_acoustic_norm.csv")
wh_data = np.load("features_whisper_pca.npz")
xl_data = np.load("features_xlsr_pca.npz")

valid_mask = wh_data['valid_mask'] & xl_data['valid_mask']
df_valid = df[valid_mask].reset_index(drop=True)


vowels = df_valid[df_valid['phoneme_class'] == 'oral_vowel'].copy().reset_index(drop=True)
v_idx = vowels.index.tolist()

# Extract PC1 through PC5 for both neural models
pca_cols = []
for i in range(5):
    wh_col, xl_col = f'wh_pc{i+1}', f'xl_pc{i+1}'
    vowels[wh_col] = wh_data['layer_upper'][valid_mask][v_idx][:, i]
    vowels[xl_col] = xl_data['layer_upper'][valid_mask][v_idx][:, i]
    pca_cols.extend([wh_col, xl_col])

# Ensure categorical variables are treated as categories
vowels['L1'] = vowels['L1'].astype('category')
vowels['gender'] = vowels['gender'].astype('category')
vowels['phoneme'] = vowels['phoneme'].astype('category')
vowels['speaker'] = vowels['speaker'].astype('category')

req_cols = ['f1_norm', 'L1', 'gender', 'phoneme', 'speaker'] + pca_cols
vowels = vowels.dropna(subset=req_cols)

print(f"Dataset prepared: {len(vowels)} tokens ready for modeling.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2. HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def likelihood_ratio_test(model_base, model_complex):
    """Performs a Likelihood Ratio Test between two nested models."""
    lr_stat = -2 * (model_base.llf - model_complex.llf)
    df_diff = model_complex.df_modelwc - model_base.df_modelwc
    p_val = chi2.sf(lr_stat, df_diff)
    return lr_stat, p_val

def compute_pseudo_r2(model):
    """Computes Nakagawa's Marginal and Conditional R-squared."""
    var_fixed = np.var(model.predict())
    var_random = model.cov_re.iloc[0, 0]
    var_resid = model.scale
    total_var = var_fixed + var_random + var_resid
    
    r2_marg = var_fixed / total_var if total_var > 0 else np.nan
    r2_cond = (var_fixed + var_random) / total_var if total_var > 0 else np.nan
    return r2_marg, r2_cond

# ─────────────────────────────────────────────────────────────────────────────
# 3. RUN MODELS
# ─────────────────────────────────────────────────────────────────────────────
# Define the targets: F1 and the first 5 PCs of both Neural Models
targets = [('Acoustic (F1_norm)', 'f1_norm')]
for i in range(5):
    targets.append((f'Whisper (PC{i+1})', f'wh_pc{i+1}'))
    targets.append((f'XLS-R (PC{i+1})', f'xl_pc{i+1}'))

results = []

print("Fitting Mixed-Effects Models (this will take 1-2 minutes)...")
for name, target in targets:
    # 1. Base Model: Main effects only
    base_formula = f"{target} ~ L1 + gender + phoneme"
    mdl_base = smf.mixedlm(base_formula, vowels, groups=vowels['speaker']).fit(reml=False)
    
    # 2. Complex Model: Adds L1 * Gender interaction
    complex_formula = f"{target} ~ L1 * gender + phoneme"
    mdl_complex = smf.mixedlm(complex_formula, vowels, groups=vowels['speaker']).fit(reml=False)
    
    # 3. Compare and select
    lr_stat, p_val = likelihood_ratio_test(mdl_base, mdl_complex)
    better_model = mdl_complex if p_val < 0.05 else mdl_base
    choice = "Interaction" if p_val < 0.05 else "Base"
    
    # 4. Variance explained
    r2_m, r2_c = compute_pseudo_r2(better_model)
    
    print(f"[{name}] Best: {choice} | LRT p={p_val:.4f} | R2_Marg={r2_m:.3f} | R2_Cond={r2_c:.3f}")
    
    results.append({
        'Target': name,
        'AIC_Base': round(mdl_base.aic, 2),
        'AIC_Complex': round(mdl_complex.aic, 2),
        'LRT_Stat': round(lr_stat, 2),
        'LRT_p_value': p_val,
        'Best_Model': choice,
        'Marginal_R2': round(r2_m, 4),
        'Conditional_R2': round(r2_c, 4)
    })

# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv("results/lmem_results.csv", index=False)

print(f"\n{'='*55}")
print("  Stage 8 Complete!")
print("  Summary saved to 'results/lmem_results.csv'")
print(f"{'='*55}\n")
