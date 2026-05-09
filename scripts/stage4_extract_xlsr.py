"""
Stage 4 — Extract Neural Representations (XLS-R)
================================================
Reads phonemes.csv, processes the corresponding WAV files through
XLS-R (Wav2Vec2-Large), and extracts hidden states from specified layers.

"""

import os
import torch
import numpy as np
import pandas as pd
import parselmouth
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
import warnings
import traceback

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

INPUT_CSV = "features_acoustic.csv"
OUTPUT_NPZ = "features_xlsr.npz"

MODEL_ID = "facebook/wav2vec2-large-xlsr-53"

LAYER_LOWER  = 3   # From layers 1-6
LAYER_MIDDLE = 9   # From layers 7-12
LAYER_UPPER  = 18  # From layers 13-24

SAMPLE_RATE = 16000
FRAME_DURATION = 0.02  # Wav2Vec2 CNN stride equates to exactly 20ms per frame

# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

print(f"Loading {MODEL_ID} (this will download ~1.2GB)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
model = Wav2Vec2Model.from_pretrained(MODEL_ID).to(device)
model.eval()

df = pd.read_csv(INPUT_CSV)
N_TOKENS = len(df)
HIDDEN_SIZE = model.config.hidden_size  # 1024 for wav2vec2-large

# Initialize arrays to store the vectors for all three layers
features_lower  = np.full((N_TOKENS, HIDDEN_SIZE), np.nan, dtype=np.float32)
features_middle = np.full((N_TOKENS, HIDDEN_SIZE), np.nan, dtype=np.float32)
features_upper  = np.full((N_TOKENS, HIDDEN_SIZE), np.nan, dtype=np.float32)

grouped = df.groupby('wav_path')
n_files = len(grouped)

print(f"\nProcessing {n_files} unique audio files...")

# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION LOOP
# ─────────────────────────────────────────────────────────────────────────────

processed_count = 0
error_count = 0
first_error_printed = False

with torch.no_grad():
    for wav_path, group in grouped:
        processed_count += 1
        
        if processed_count % 100 == 0:
            print(f"  [{processed_count}/{n_files}] Processed...")
            
        if not os.path.exists(wav_path):
            error_count += len(group)
            continue
            
        try:
            # 1. Load Audio using Parselmouth 
            sound = parselmouth.Sound(wav_path).convert_to_mono()
            
            if sound.sampling_frequency != SAMPLE_RATE:
                sound = sound.resample(new_frequency=SAMPLE_RATE, precision=50)
                
            y = sound.values[0] 
            audio_duration = sound.get_total_duration()
            
            # 2. Prepare for Wav2Vec2
            inputs = processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            input_values = inputs.input_values.to(device)
            
            # 3. Forward Pass
            # output_hidden_states=True returns a tuple of all layers
            outputs = model(input_values, output_hidden_states=True)
            
            h_lower  = outputs.hidden_states[LAYER_LOWER][0].cpu().numpy() 
            h_middle = outputs.hidden_states[LAYER_MIDDLE][0].cpu().numpy() 
            h_upper  = outputs.hidden_states[LAYER_UPPER][0].cpu().numpy()
            
            # 4. Extract token-specific segments
            for original_idx, row in group.iterrows():
                onset = row['onset_s']
                offset = row['offset_s']
                
                # Check for the clip vs session time issue
                if onset > audio_duration:
                    onset = 0.0
                    offset = row['duration_ms'] / 1000.0
                    
                start_frame = int(onset / FRAME_DURATION)
                end_frame   = int(offset / FRAME_DURATION)
                
                if start_frame == end_frame:
                    end_frame = start_frame + 1
                
                # Slicing and Pooling
                pool_lower  = np.mean(h_lower[start_frame:end_frame, :], axis=0)
                pool_middle = np.mean(h_middle[start_frame:end_frame, :], axis=0)
                pool_upper  = np.mean(h_upper[start_frame:end_frame, :], axis=0)
                
                features_lower[original_idx]  = pool_lower
                features_middle[original_idx] = pool_middle
                features_upper[original_idx]  = pool_upper
                
        except Exception as e:
            if not first_error_printed:
                print(f"\n[CRITICAL ERROR] Extraction failed on file: {wav_path}")
                traceback.print_exc()
                print("-" * 50)
                first_error_printed = True
            error_count += len(group)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE & SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

valid_mask = ~np.isnan(features_lower[:, 0])
n_valid = valid_mask.sum()

np.savez_compressed(
    OUTPUT_NPZ, 
    layer_lower=features_lower, 
    layer_middle=features_middle,
    layer_upper=features_upper,
    valid_mask=valid_mask
)

print(f"\n{'='*55}")
print(f"  XLS-R Neural vectors saved to '{OUTPUT_NPZ}'")
print(f"{'='*55}\n")
print(f"-- XLS-R Extraction Performance --")
print(f"  Target tokens:       {N_TOKENS}")
print(f"  Successfully pooled: {n_valid}")
print(f"  Failed/Missing:      {N_TOKENS - n_valid}")
