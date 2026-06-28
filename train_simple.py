import os
import subprocess
import sys

def install_tts():
    print("=== CAI DAT TTS ===")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "TTS"])
        print("✓ TTS da cai dat")
    except:
        print("✗ Loi cai dat TTS")

def create_training_script():
    print("=== TAO SCRIPT TRAINING ===")
    
    script_content = '''
import os
from TTS.api import TTS

# Khoi tao TTS
tts = TTS("tts_models/multilingual/multi-dataset/your_tts")

# Training voi data cua ban
tts.train(
    train_csv="train_data/train_files.csv",
    eval_csv="val_data/val_files.csv", 
    output_path="models/",
    num_epochs=1000,
    batch_size=16,
    learning_rate=1e-4
)

print("Training hoan thanh!")
'''
    
    with open("start_training.py", "w", encoding="utf-8") as f:
        f.write(script_content)
    
    print("✓ Tao script training")

def create_metadata():
    print("=== TAO METADATA ===")
    
    # Tao file list cho training
    train_files = []
    for file in os.listdir("train_data"):
        if file.endswith(".wav"):
            # Lay text tu Excel
            # O day ban can map file name voi text
            train_files.append(f"train_data/{file}|text_placeholder")
    
    with open("train_data/train_files.csv", "w", encoding="utf-8") as f:
        f.write("audio_path|text\n")
        for line in train_files:
            f.write(line + "\n")
    
    # Tao file list cho validation  
    val_files = []
    for file in os.listdir("val_data"):
        if file.endswith(".wav"):
            val_files.append(f"val_data/{file}|text_placeholder")
    
    with open("val_data/val_files.csv", "w", encoding="utf-8") as f:
        f.write("audio_path|text\n")
        for line in val_files:
            f.write(line + "\n")
    
    print("✓ Tao metadata files")

def main():
    print("=== SETUP TRAINING ===")
    
    # Cai dat TTS
    install_tts()
    
    # Tao metadata
    create_metadata()
    
    # Tao script training
    create_training_script()
    
    print("\n=== HUONG DAN ===")
    print("1. Chay: python start_training.py")
    print("2. Cho training hoan thanh")
    print("3. Test model")

if __name__ == "__main__":
    main()
