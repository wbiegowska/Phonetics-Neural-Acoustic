"""
Stage 1 — Parse Corpus
======================
Reads all TextGrid files across 19 speaker folders and produces
a single CSV table: one row per phoneme token.

"""

import os
import re
import pandas as pd
from praatio import textgrid   # pip install praatio

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  
# ─────────────────────────────────────────────────────────────────────────────

CORPUS_DIR   = "/home/biegowska/stats/data/wav_et_textgrids/FRcorp_textgrids_only"  
OUTPUT_CSV = "phonemes.csv"
ERROR_LOG  = "parse_errors.csv"      # missing-word events logged here

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load the two helper CSVs
# ─────────────────────────────────────────────────────────────────────────────

metadata = pd.read_csv("data/metadata_RUFR.csv", sep=";")
corr     = pd.read_csv("data/RUFRcorr.csv",      sep="\t")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Build lookup
# ─────────────────────────────────────────────────────────────────────────────

lookup = corr.melt(
    id_vars=["Word", "Ipa"],
    value_vars=["occ.1", "occ.2", "occ.3", "occ.4", "occ.5", "occ.6"],
    var_name="rep_label",
    value_name="recording_num",
)
lookup["repetition"] = lookup["rep_label"].str.extract(r"(\d)").astype(int)
lookup = lookup.dropna(subset=["recording_num", "Word"])
lookup = lookup[lookup["Word"] != "distractor"]
lookup["recording_num"] = lookup["recording_num"].astype(int)


def normalize(s):
    """Lowercase, strip, and normalize apostrophe variants to straight quote."""
    return s.lower().strip().replace('\u2019', "'").replace('\u02bc', "'")


ORAL_VOWEL_BASES = set('aeiouøœɑəɛɔɪʉy')
GLIDE_BASES      = set('jwɥ')

def classify_phoneme(p):
    if not p:
        return 'silence'
    base = p[0]
    has_nasal = '\u0303' in p    # combining tilde ̃

    if base in GLIDE_BASES:
        return 'glide'
    if base in ORAL_VOWEL_BASES:
        return 'nasal_vowel' if has_nasal else 'oral_vowel'
    return 'consonant'

def find_word_boundaries(words_tier, target_word):
    target_norm = normalize(target_word)
    for e in words_tier.entries:
        if normalize(e.label) == target_norm:
            return e.start, e.end
    parts = [normalize(p) for p in target_word.split()]
    matched = [e for e in words_tier.entries if normalize(e.label) in parts]
    if matched:
        return matched[0].start, matched[-1].end

    return None, None

# ─────────────────────────────────────────────────────────────────────────────
# 4. Main loop
# ─────────────────────────────────────────────────────────────────────────────

all_rows   = []
error_rows = []    # will become parse_errors.csv
n_missing  = 0
n_parsed   = 0

for spk_row in metadata.itertuples():
    spk_id = str(spk_row.spk)
    l1     = spk_row.L1
    gender = spk_row.Gender

    spk_folder = os.path.join(CORPUS_DIR, spk_id)
    if not os.path.isdir(spk_folder):
        spk_folder = os.path.join(CORPUS_DIR, spk_id.upper())
    if not os.path.isdir(spk_folder):
        spk_folder = os.path.join(CORPUS_DIR, spk_id.lower())
    if not os.path.isdir(spk_folder):
        print(f"  [WARNING] No folder found for speaker '{spk_id}' -- skipping")
        error_rows.append({
            "type": "missing_speaker_folder", "speaker": spk_id,
            "L1": l1, "gender": gender, "word": "", "repetition": "",
            "tg_file": "", "detail": f"No folder found for '{spk_id}'"
        })
        n_missing += 1
        continue

    tg_files = sorted([f for f in os.listdir(spk_folder) if f.endswith(".TextGrid")])

    for tg_filename in tg_files:
        m = re.search(r"FRcorp(\d+)\.TextGrid", tg_filename, re.IGNORECASE)
        if not m:
            print(f"  [WARNING] Unexpected filename: {tg_filename}")
            continue
        rec_num = int(m.group(1))

        target = lookup[lookup["recording_num"] == rec_num]
        if target.empty:
            continue

        word       = target.iloc[0]["Word"]
        ipa        = target.iloc[0]["Ipa"]
        repetition = target.iloc[0]["repetition"]

        tg_path = os.path.join(spk_folder, tg_filename)
        try:
            tg = textgrid.openTextgrid(tg_path, includeEmptyIntervals=True)
        except Exception as e:
            print(f"  [ERROR] Could not parse {tg_filename}: {e}")
            error_rows.append({
                "type": "textgrid_parse_error", "speaker": spk_id,
                "L1": l1, "gender": gender, "word": word, "repetition": repetition,
                "tg_file": tg_filename, "detail": str(e)
            })
            continue

        words_tier  = tg.getTier("words")
        phones_tier = tg.getTier("phones")

        word_onset, word_offset = find_word_boundaries(words_tier, word)

        if word_onset is None:
            labels = [e.label for e in words_tier.entries if e.label]
            print(f"  [WARNING] '{word}' not found in words tier of {tg_filename}")
            print(f"           Available labels: {labels}")
            error_rows.append({
                "type": "word_not_found", "speaker": spk_id,
                "L1": l1, "gender": gender, "word": word, "repetition": repetition,
                "tg_file": tg_filename,
                "detail": f"Available labels: {labels}"
            })
            continue

        wav_path = tg_path.replace(".TextGrid", ".wav")

        for interval in phones_tier.entries:
            if interval.label == "":
                continue
            if (interval.start >= word_onset - 0.001 and
                    interval.end <= word_offset + 0.001):

                all_rows.append({
                    "speaker":        spk_id,
                    "L1":             l1,
                    "gender":         gender,
                    "word":           word,
                    "ipa_word":       ipa,
                    "repetition":     repetition,
                    "phoneme":        interval.label,
                    "phoneme_class":  classify_phoneme(interval.label),
                    "onset_s":        round(interval.start, 5),
                    "offset_s":       round(interval.end,   5),
                    "duration_ms":    round((interval.end - interval.start) * 1000, 2),
                    "wav_path":       wav_path,
                    "tg_file":        tg_filename,
                })

        n_parsed += 1

# ─────────────────────────────────────────────────────────────────────────────
# 5. Save
# ─────────────────────────────────────────────────────────────────────────────

df = pd.DataFrame(all_rows)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

# Save error log
err_df = pd.DataFrame(error_rows)
err_df.to_csv(ERROR_LOG, index=False, encoding="utf-8")

print(f"\n{'='*55}")
print(f"  Done!")
print(f"  {n_parsed} recordings parsed")
print(f"  {n_missing} speaker folders not found")
print(f"  {len(df)} phoneme tokens written to '{OUTPUT_CSV}'")
print(f"  {len(err_df)} errors logged to '{ERROR_LOG}'")
print(f"{'='*55}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Sanity checks
# ─────────────────────────────────────────────────────────────────────────────

print("-- Speakers per group (L1 x gender) --")
print(df.groupby(["L1", "gender"])["speaker"].nunique().to_string())

print("\n-- Token count per word --")
word_counts = df.groupby("word")["phoneme"].count().sort_values()
for word, count in word_counts.items():
    avg = count / 114   # 19 speakers x 6 repetitions
    flag = "  OK" if avg >= 2 else "  !! LOW -- likely still missing"
    print(f"  {word:20s}: {count:5d} tokens  ({avg:.1f} phonemes/token){flag}")

print("\n-- Phoneme class breakdown --")
print(df["phoneme_class"].value_counts().to_string())

print("\n-- Oral vowel inventory (these go into the vowel chart) --")
oral = df[df["phoneme_class"] == "oral_vowel"]
print(oral.groupby("phoneme")["speaker"].count().sort_values(ascending=False).to_string())

print("\n-- Missing value report (for your report) --")
total_expected = lookup.shape[0] * metadata.shape[0]  # words x speakers 
total_parsed   = n_parsed

# Safely check for 'type' column only if there were errors
if not err_df.empty and "type" in err_df.columns:
    total_missing = len(err_df[err_df["type"] == "word_not_found"])
else:
    total_missing = 0

print(f"  Expected recordings:  {total_expected}")
print(f"  Successfully parsed:  {total_parsed}")
print(f"  Word-not-found events:{total_missing}")

if total_expected > 0:
    print(f"  Missing rate:         {total_missing/total_expected*100:.1f}%")

if not err_df.empty and "type" in err_df.columns:
    print(f"\n  Error breakdown by type:")
    print(err_df["type"].value_counts().to_string())
else:
    print("\n  Error breakdown by type: No errors recorded.")
# ------------------------------------------------------------------

print("\n-- Phoneme duration stats (ms) --")
print(df["duration_ms"].describe().round(1).to_string())

print("\n-- First 5 rows --")
print(df.head(5).to_string(index=False))
