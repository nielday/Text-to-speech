import torch
import torch.nn as nn
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path

# Set UTF-8 encoding for console output
sys.stdout.reconfigure(encoding='utf-8')

# Import model classes từ file training
from train_tacotron2_simple import Tacotron2, text_to_sequence, load_audio

def test_tacotron2_model():
    """Test Tacotron2 model đã training"""
    print("=== TEST TACOTRON2 MODEL ===")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = Tacotron2().to(device)
    
    # Load trained weights
    if os.path.exists("tacotron2_final.pth"):
        model.load_state_dict(torch.load("tacotron2_final.pth", map_location=device))
        model.eval()
        print("Model loaded successfully!")
    else:
        print("No trained model found!")
        return
    
    # Test texts
    test_texts = [
        "Xin chao, day la mo hinh Text to Speech tieng Viet",
        "Toi la Bich, rat vui duoc gap ban",
        "Chuc ban mot ngay tot lanh va hanh phuc",
        "Cam on ban da su dung he thong nay",
        "Tieng Viet rat dep va de hoc"
    ]
    
    print(f"\nTesting with {len(test_texts)} texts...")
    
    for i, text in enumerate(test_texts):
        print(f"\nText {i+1}: {text}")
        
        try:
            # Convert text to sequence
            text_seq = text_to_sequence(text).to(device)
            
            # Generate mel spectrogram
            with torch.no_grad():
                outputs = model(text_seq.unsqueeze(0))
                mel = outputs["mel"]
            
            print(f"Generated mel shape: {mel.shape}")
            
            # Convert mel to audio (simplified)
            mel_np = mel.cpu().numpy().squeeze()
            
            # Generate audio from mel
            audio = librosa.feature.inverse.mel_to_stft(mel_np)
            audio = librosa.griffinlim(audio, hop_length=256)
            
            # Save audio
            output_path = f"test_output_{i+1}.wav"
            sf.write(output_path, audio, 22050)
            print(f"Saved: {output_path}")
            
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nTEST COMPLETED!")
    print("Check the generated .wav files!")

def test_fastspeech2_model():
    """Test FastSpeech2 model nếu có"""
    print("\n=== TEST FASTSPEECH2 MODEL ===")
    
    # Check if FastSpeech2 model exists
    fastspeech2_files = [f for f in os.listdir(".") if f.startswith("fastspeech2_") and f.endswith(".pth")]
    
    if not fastspeech2_files:
        print("❌ No FastSpeech2 model found!")
        return
    
    print(f"✅ Found FastSpeech2 models: {fastspeech2_files}")
    
    # Load best model
    best_model = "fastspeech2_best.pth"
    if os.path.exists(best_model):
        print(f"🎯 Using best model: {best_model}")
    else:
        # Use the latest checkpoint
        latest_checkpoint = max(fastspeech2_files, key=lambda x: int(x.split('_')[-1].split('.')[0]) if x.split('_')[-1].split('.')[0].isdigit() else 0)
        print(f"🎯 Using latest checkpoint: {latest_checkpoint}")
        best_model = latest_checkpoint
    
    # Import FastSpeech2 model
    try:
        from fastspeech2_advanced import FastSpeech2
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = FastSpeech2().to(device)
        model.load_state_dict(torch.load(best_model, map_location=device))
        model.eval()
        
        print("✅ FastSpeech2 model loaded!")
        
        # Test with sample text
        test_text = "Xin chao, day la FastSpeech2 model"
        print(f"📝 Testing: {test_text}")
        
        # Convert text to sequence
        text_seq = torch.LongTensor([ord(c) % 256 for c in test_text if ord(c) < 256]).to(device)
        
        # Generate mel spectrogram
        with torch.no_grad():
            outputs = model(text_seq.unsqueeze(0))
            mel = outputs["mel"]
        
        print(f"✅ Generated mel shape: {mel.shape}")
        print("🎉 FastSpeech2 test completed!")
        
    except Exception as e:
        print(f"❌ Error loading FastSpeech2: {e}")

def compare_models():
    """So sánh các models"""
    print("\n=== MODEL COMPARISON ===")
    
    # Check available models
    tacotron2_exists = os.path.exists("tacotron2_final.pth")
    fastspeech2_exists = any(f.startswith("fastspeech2_") for f in os.listdir("."))
    
    print(f"📊 Tacotron2: {'✅ Available' if tacotron2_exists else '❌ Not found'}")
    print(f"📊 FastSpeech2: {'✅ Available' if fastspeech2_exists else '❌ Not found'}")
    
    if tacotron2_exists:
        tacotron2_size = os.path.getsize("tacotron2_final.pth") / (1024*1024)
        print(f"📁 Tacotron2 size: {tacotron2_size:.1f} MB")
    
    if fastspeech2_exists:
        fastspeech2_files = [f for f in os.listdir(".") if f.startswith("fastspeech2_") and f.endswith(".pth")]
        if fastspeech2_files:
            latest_fs2 = max(fastspeech2_files, key=lambda x: int(x.split('_')[-1].split('.')[0]) if x.split('_')[-1].split('.')[0].isdigit() else 0)
            fastspeech2_size = os.path.getsize(latest_fs2) / (1024*1024)
            print(f"📁 FastSpeech2 size: {fastspeech2_size:.1f} MB")
            print(f"📁 Latest checkpoint: {latest_fs2}")

def main():
    """Main test function"""
    print("🎯 TESTING TRAINED MODELS")
    print("=" * 50)
    
    # Test Tacotron2
    test_tacotron2_model()
    
    # Test FastSpeech2
    test_fastspeech2_model()
    
    # Compare models
    compare_models()
    
    print("\n🎉 ALL TESTS COMPLETED!")
    print("📁 Check the generated audio files!")

if __name__ == "__main__":
    main()
