import pandas as pd
import os
import shutil

def create_metadata():
    print("=== TAO METADATA CHO TRAINING ===")
    
    # Doc Excel
    df = pd.read_excel('textAudio.xlsx')
    
    # Tao mapping file name -> text
    name_to_text = {}
    for _, row in df.iterrows():
        audio_name = row['Tên AUDIO']
        content = row['NỘI DUNG']
        name_to_text[audio_name] = content
    
    # Tao train metadata
    train_files = []
    for file in os.listdir("train_data"):
        if file.endswith(".wav"):
            text = name_to_text.get(file, "text_not_found")
            train_files.append(f"train_data/{file}|{text}")
    
    with open("train_metadata.csv", "w", encoding="utf-8") as f:
        f.write("audio_path|text\n")
        for line in train_files:
            f.write(line + "\n")
    
    # Tao val metadata
    val_files = []
    for file in os.listdir("val_data"):
        if file.endswith(".wav"):
            text = name_to_text.get(file, "text_not_found")
            val_files.append(f"val_data/{file}|{text}")
    
    with open("val_metadata.csv", "w", encoding="utf-8") as f:
        f.write("audio_path|text\n")
        for line in val_files:
            f.write(line + "\n")
    
    print(f"Tao train metadata: {len(train_files)} files")
    print(f"Tao val metadata: {len(val_files)} files")
    print("Done!")

if __name__ == "__main__":
    create_metadata()
