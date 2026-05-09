"""
Stage 2 — Extract Acoustic Features
=====================================
Reads phonemes.csv and extracts:
  - F1, F2, F3 at midpoint for vowels (gender-specific LPC settings)
  - F1, F2, F3 at 25% and 75% for long vowels (duration > 80ms)
  - f0 (mean pitch) for voiced segments
  - Duration for ALL phoneme classes (required for consonant clustering)
  - Spectral Centre of Gravity (SCG) for fricatives
  - Missing value report per phoneme class and speaker group
"""

import pandas as pd
import parselmouth
from parselmouth.praat import call
import os
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

INPUT_CSV  = "phonemes.csv"
OUTPUT_CSV = "features_acoustic.csv"

N_FORMANTS         = 5
MAX_FORMANT_FEMALE = 5000   # Hz standard for female speakers 
MAX_FORMANT_MALE   = 4500   # Hz standard for male speakers
WINDOW_LENGTH      = 0.025  # 25ms analysis window 
LONG_VOWEL_MS      = 80     # threshold for 25%/75% trajectory measurements

# IPA symbols for fricatives that need SCG
FRICATIVES = {'f', 'v', 's', 'z', 'ʃ', 'ʒ', 'ç', 'x', 'ʂ', 'ʐ', 'ɬ', 'ʁ', 'h'}

# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

print(f"Loading {INPUT_CSV}...")
df = pd.read_csv(INPUT_CSV)

# Initialize columns
new_cols = ['f1', 'f2', 'f3', 'f1_25', 'f2_25', 'f1_75', 'f2_75', 'f0', 'scg', 'error']
for col in new_cols:
    if col == 'error':
        df[col] = None
    else:
        df[col] = np.nan

grouped = df.groupby('wav_path')
n_files = len(grouped)
print(f"Extracting features for {len(df)} tokens across {n_files} WAV files...")

# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION LOOP (Optimized by WAV file)
# ─────────────────────────────────────────────────────────────────────────────

processed = 0

for wav_path, group in grouped:
    processed += 1
    if processed % 100 == 0:
        print(f"  [{processed}/{n_files}] Audio files processed...")
        
    if not os.path.exists(wav_path):
        df.loc[group.index, 'error'] = 'WAV_MISSING'
        continue
        
    try:
        # Load audio once per file
        sound = parselmouth.Sound(wav_path).convert_to_mono()
        duration = sound.get_total_duration()
        pitch_obj = sound.to_pitch()
        
        # Pre-compute both formant objects once per file to save time
        formant_f = sound.to_formant_burg(max_number_of_formants=N_FORMANTS, maximum_formant=MAX_FORMANT_FEMALE, window_length=WINDOW_LENGTH)
        formant_m = sound.to_formant_burg(max_number_of_formants=N_FORMANTS, maximum_formant=MAX_FORMANT_MALE, window_length=WINDOW_LENGTH)
        
    except Exception as e:
        df.loc[group.index, 'error'] = f"WAV_LOAD_ERROR: {str(e)[:50]}"
        continue

    # Loop through the phonemes in this specific WAV file
    for idx, row in group.iterrows():
        pclass = row['phoneme_class']
        phoneme = str(row['phoneme'])
        gender = str(row['gender']).lower()
        
        # Consonants that are not fricatives: only need duration 
        if pclass == 'consonant' and phoneme not in FRICATIVES:
            continue
            
        onset  = row['onset_s']
        offset = row['offset_s']

        # Correct for cases where times exceed WAV duration
        if onset >= duration:
            onset  = 0.0
            offset = row['duration_ms'] / 1000.0

        # Clip to valid range
        onset  = max(0.0, min(onset,  duration - 0.001))
        offset = max(onset + 0.001, min(offset, duration))
        midpoint = onset + (offset - onset) / 2.0

        if midpoint <= 0 or midpoint >= duration:
            df.at[idx, 'error'] = 'TIME_OUT_OF_BOUNDS'
            continue

        # ── SCG for fricatives ────────────────────────────────────────────────
        if phoneme in FRICATIVES:
            try:
                segment = sound.extract_part(
                    from_time=onset, to_time=offset,
                    window_shape=parselmouth.WindowShape.RECTANGULAR,
                    relative_width=1.0, preserve_times=False
                )
                spectrum = segment.to_spectrum()
                scg = call(spectrum, "Get centre of gravity", 2)
                if not np.isnan(scg) and scg > 0:
                    df.at[idx, 'scg'] = round(scg, 2)
            except Exception as e:
                df.at[idx, 'error'] = f'SCG_ERROR: {str(e)[:30]}'
            continue # Fricatives don't need formants, move to next token

        # ── Formants for vowels and glides ────────────────────────────────────
        tgt_formant = formant_f if gender == 'f' else formant_m

        def safe_formant(n, t):
            try:
                v = tgt_formant.get_value_at_time(n, t)
                return round(v, 2) if (v is not None and not np.isnan(v)) else np.nan
            except Exception:
                return np.nan

        # Midpoint formants
        df.at[idx, 'f1'] = safe_formant(1, midpoint)
        df.at[idx, 'f2'] = safe_formant(2, midpoint)
        df.at[idx, 'f3'] = safe_formant(3, midpoint)

        # 25%/75% trajectory for long vowels
        if pclass == 'oral_vowel' and row['duration_ms'] > LONG_VOWEL_MS:
            t25 = onset + (offset - onset) * 0.25
            t75 = onset + (offset - onset) * 0.75
            df.at[idx, 'f1_25'] = safe_formant(1, t25)
            df.at[idx, 'f2_25'] = safe_formant(2, t25)
            df.at[idx, 'f1_75'] = safe_formant(1, t75)
            df.at[idx, 'f2_75'] = safe_formant(2, t75)

        # ── f0 (pitch) ────────────────────────────────────────────────────────
        try:
            f0_vals = []
            for t in [onset + (offset - onset) * p for p in [0.25, 0.5, 0.75]]:
                v = pitch_obj.get_value_at_time(t)
                if v is not None and not np.isnan(v) and v > 0:
                    f0_vals.append(v)
            if f0_vals:
                df.at[idx, 'f0'] = round(np.mean(f0_vals), 2)
        except Exception:
            pass

df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{'='*55}")
print(f"  Stage 2 Complete!")
print(f"  Saved to '{OUTPUT_CSV}'")
print(f"{'='*55}\n")

df_out = df
vowels = df_out[df_out['phoneme_class'] == 'oral_vowel']
nasals = df_out[df_out['phoneme_class'] == 'nasal_vowel']
conson = df_out[df_out['phoneme_class'] == 'consonant']
frics  = df_out[df_out['phoneme'].isin(FRICATIVES)]

print("-- F1/F2 extraction (oral vowels) --")
print(f"  Total oral vowel tokens : {len(vowels)}")
print(f"  F1 successfully extracted: {vowels['f1'].notna().sum()}")
print(f"  F1 missing (NaN):          {vowels['f1'].isna().sum()}")

print("\n-- SCG extraction (fricatives) --")
print(f"  Total fricative tokens   : {len(frics)}")
print(f"  SCG successfully extracted: {frics['scg'].notna().sum()}")
print(f"  SCG missing (NaN):          {frics['scg'].isna().sum()}")

print("\n-- Long vowel trajectories (>80ms) --")
long_v = vowels[vowels['duration_ms'] > LONG_VOWEL_MS]
print(f"  Long vowel tokens (>80ms): {len(long_v)}")
print(f"  25% F1 extracted:          {long_v['f1_25'].notna().sum()}")
print(f"  75% F1 extracted:          {long_v['f1_75'].notna().sum()}")

# ── Missing value report per phoneme class and group (required by PDF) ────────
print("\n-- Missing value rate per phoneme class (F1) --")
for cls in ['oral_vowel', 'nasal_vowel', 'glide']:
    sub = df_out[df_out['phoneme_class'] == cls]
    if len(sub) == 0:
        continue
    miss = sub['f1'].isna().sum()
    print(f"  {cls:15s}: {miss}/{len(sub)} missing ({miss/len(sub)*100:.1f}%)")

print("\n-- Missing value rate per L1 group (oral vowels only) --")
for grp, sub in vowels.groupby(['L1', 'gender']):
    miss = sub['f1'].isna().sum()
    print(f"  {grp[0]}/{grp[1]}: {miss}/{len(sub)} missing ({miss/len(sub)*100:.1f}%)")

print("\n-- Missing value rate per phoneme (oral vowels, F1) --")
miss_by_ph = vowels.groupby('phoneme').apply(
    lambda x: pd.Series({'total': len(x), 'missing': x['f1'].isna().sum()})
).reset_index()
miss_by_ph['rate_%'] = (miss_by_ph['missing'] / miss_by_ph['total'] * 100).round(1)
print(miss_by_ph[miss_by_ph['missing'] > 0].to_string(index=False))
if miss_by_ph['missing'].sum() == 0:
    print("  No missing values for any phoneme.")

print("\n-- Errors encountered --")
err = df_out[df_out['error'].notna()]['error'].value_counts()
if len(err):
    print(err.to_string())
else:
    print("  None.")
