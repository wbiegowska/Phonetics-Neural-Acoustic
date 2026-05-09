"""
Stage 3 — Extract Neural Representations (Whisper)
==================================================
Reads features_acoustic.csv (or phonemes.csv), processes the 
corresponding WAV files through Whisper-Medium, and extracts 
hidden states from a lower (6) and upper (18) encoder layer.


"""

import os
import torch
import numpy as np
import pandas as pd
import parselmouth
from transformers import WhisperProcessor, WhisperModel
import warnings
import traceback

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

INPUT_CSV = "features_acoustic.csv" # Using Stage 2 output to keep pipeline sequential
OUTPUT_NPZ = "features_whisper.npz"

MODEL_ID = "openai/whisper-medium"

# The PDF requires at least two layers: one from lower half, one from upper
LAYER_LOWER = 6   # From layers 1-8
LAYER_UPPER = 18  # From layers 17-24

SAMPLE_RATE = 16000
FRAME_DURATION = 0.02  # Whisper encoder outputs exactly 1 frame per 20ms

# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

print(f"Loading {MODEL_ID}...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperModel.from_pretrained(MODEL_ID).to(device)
model.eval()

print(f"Loading {INPUT_CSV}...")
df = pd.read_csv(INPUT_CSV)
N_TOKENS = len(df)
HIDDEN_SIZE = model.config.d_model  # 1024 for whisper-medium

# Initialize arrays to store the vectors for both layers
features_lower = np.full((N_TOKENS, HIDDEN_SIZE), np.nan, dtype=np.float32)
features_upper = np.full((N_TOKENS, HIDDEN_SIZE), np.nan, dtype=np.float32)

grouped = df.groupby('wav_path')
n_files = len(grouped)

print(f"Extracting neural features across {n_files} unique audio files...")

# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION LOOP
# ─────────────────────────────────────────────────────────────────────────────

processed_count = 0
error_count = 0

with torch.no_grad():
    for wav_path, group in grouped:
        processed_count += 1
        
        if processed_count % 100 == 0:
            print(f"  [{processed_count}/{n_files}] Audio files processed...")
            
        if not os.path.exists(wav_path):
            error_count += len(group)
            continue
            
        try:
            # 1. Load Audio using Parselmouth & ensure 16kHz for Whisper
            sound = parselmouth.Sound(wav_path).convert_to_mono()
            if sound.sampling_frequency != SAMPLE_RATE:
                sound = sound.resample(new_frequency=SAMPLE_RATE, precision=50)
                
            y = sound.values[0] 
            audio_duration = sound.get_total_duration()
            
            # 2. Process input features for Whisper
            input_features = processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            input_features = input_features.to(device)
            
            # 3. Forward Pass through the Encoder ONLY 
            encoder_outputs = model.encoder(input_features, output_hidden_states=True)
            hidden_states = encoder_outputs.hidden_states
            
            h_lower = hidden_states[LAYER_LOWER][0].cpu().numpy() 
            h_upper = hidden_states[LAYER_UPPER][0].cpu().numpy()
            
            # 4. Extract token-specific segments
            for original_idx, row in group.iterrows():
                onset = row['onset_s']
                offset = row['offset_s']
                
                # Boundary safety checks
                if onset > audio_duration:
                    onset = 0.0
                    offset = row['duration_ms'] / 1000.0
                    
                # Calculate frames (each frame is 20ms)
                start_frame = int(onset / FRAME_DURATION)
                end_frame   = int(offset / FRAME_DURATION)
                
                # If the phoneme is so short it falls inside a single frame, capture that 1 frame
                if start_frame >= end_frame:
                    end_frame = start_frame + 1
                    
                # Prevent out-of-bounds indexing if the audio was slightly shorter than TextGrid
                max_frame = h_lower.shape[0]
                start_frame = min(start_frame, max_frame - 1)
                end_frame = min(end_frame, max_frame)
                
                # Slicing and Average Pooling across the time dimension
                pool_lower = np.mean(h_lower[start_frame:end_frame, :], axis=0)
                pool_upper = np.mean(h_upper[start_frame:end_frame, :], axis=0)
                
                features_lower[original_idx] = pool_lower
                features_upper[original_idx] = pool_upper
                
        except Exception as e:
            error_count += len(group)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE & SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

# Create a boolean mask of rows that were successfully processed
valid_mask = ~np.isnan(features_lower[:, 0])
n_valid = valid_mask.sum()

np.savez_compressed(
    OUTPUT_NPZ, 
    layer_lower=features_lower, 
    layer_upper=features_upper,
    valid_mask=valid_mask
)

print(f"\n{'='*55}")
print(f"  Stage 3 Complete!")
print(f"  Neural vectors saved to '{OUTPUT_NPZ}'")
print(f"{'='*55}\n")
print(f"-- Whisper Extraction Performance --")
print(f"  Target tokens:       {N_TOKENS}")
print(f"  Successfully pooled: {n_valid}")
print(f"  Failed/Missing:      {N_TOKENS - n_valid}")
if error_count > 0:
    print(f"  (Errors encountered on {error_count} tokens due to unreadable audio)")
