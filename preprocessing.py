import pandas as pd
import numpy as np
import librosa
import os
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION (Updated for your folder structure)
# ==========================================
# We assume your folder "UrbanSound8K" is inside "Sound_Project"
DATA_HOME = 'UrbanSound8K' 
METADATA_PATH = os.path.join(DATA_HOME, 'UrbanSound8K.csv')

# Audio settings
N_MELS = 128
MAX_LEN = 174

def extract_features(file_path):
    try:
        # Load audio (resamples to 22050 Hz)
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        
        # Convert to Mel Spectrogram
        melspectrogram = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=N_MELS)
        log_mel_spectrogram = librosa.power_to_db(melspectrogram, ref=np.max)
        
        return log_mel_spectrogram
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ==========================================
# 2. MAIN PROCESSING LOOP
# ==========================================
if not os.path.exists(METADATA_PATH):
    print(f"❌ ERROR: Could not find metadata file at: {METADATA_PATH}")
    print("Please make sure the 'UrbanSound8K' folder is inside 'Sound_Project'")
    exit()

df = pd.read_csv(METADATA_PATH)
features = []
labels = []

print(f"Found {len(df)} files. Starting conversion...")

for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    # Construct the path to the specific audio file
    # Example: UrbanSound8K/fold1/100032-3-0-0.wav
    fold_name = f"fold{row['fold']}"
    file_name = row['slice_file_name']
    file_path = os.path.join(DATA_HOME, fold_name, file_name)
    
    data = extract_features(file_path)
    
    if data is not None:
        # Pad or Truncate to ensure fixed size (174 width)
        if data.shape[1] > MAX_LEN:
            data = data[:, :MAX_LEN]
        else:
            pad_width = MAX_LEN - data.shape[1]
            data = np.pad(data, pad_width=((0, 0), (0, pad_width)), mode='constant')
            
        features.append(data)
        labels.append(row['classID'])

# Convert to numpy arrays
X = np.array(features)
y = np.array(labels)

# Reshape for CNN input (batch, height, width, channels)
X = X.reshape(X.shape[0], N_MELS, MAX_LEN, 1)

# Save output
np.save('X_data.npy', X)
np.save('y_data.npy', y)

print("\n✅ SUCCESS!")
print(f"Saved features to 'X_data.npy' and 'y_data.npy'")
print(f"Data Shape: {X.shape}")