import pandas as pd
import os
import shutil
from pathlib import Path

def setup_simple():
    print("=== SIMPLE TTS SETUP ===")
    
    # Doc Excel
    df = pd.read_excel('textAudio.xlsx')
    print(f"Doc duoc {len(df)} ban ghi tu Excel")
    
    # Tao thu muc
    os.makedirs("train_data", exist_ok=True)
    os.makedirs("val_data", exist_ok=True)
    
    # Chia data
    train_count = 0
    val_count = 0
    
    for i, row in df.iterrows():
        audio_name = row['Tên AUDIO']
        content = row['NỘI DUNG']
        
        # Kiem tra file audio
        audio_path = f"audio/{audio_name}"
        if os.path.exists(audio_path):
            if i < len(df) * 0.9:  # 90% train
                dest = f"train_data/{audio_name}"
                train_count += 1
            else:  # 10% val
                dest = f"val_data/{audio_name}"
                val_count += 1
            
            # Copy file
            shutil.copy2(audio_path, dest)
    
    print(f"Train: {train_count} files")
    print(f"Val: {val_count} files")
    print("Done!")

if __name__ == "__main__":
    setup_simple()
