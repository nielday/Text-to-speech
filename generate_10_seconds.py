import torch
import librosa
import soundfile as sf
import numpy as np
import os

# Import model classes
from train_tacotron2_simple import Tacotron2, text_to_sequence

def generate_10_seconds():
    """Tạo đoạn nói 10 giây"""
    print("=== GENERATE 10 SECONDS AUDIO ===")
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load model
    model = Tacotron2().to(device)
    
    if os.path.exists("tacotron2_final.pth"):
        model.load_state_dict(torch.load("tacotron2_final.pth", map_location=device))
        model.eval()
        print("Model loaded successfully!")
    else:
        print("No model found!")
        return
    
    # Text dài hơn để tạo 10 giây
    long_text = """
    Xin chao, day la mo hinh Text to Speech tieng Viet. 
    Toi la Bich, rat vui duoc gap ban. 
    Chuc ban mot ngay tot lanh va hanh phuc. 
    Cam on ban da su dung he thong nay. 
    Tieng Viet rat dep va de hoc. 
    Chung ta cung nhau hoc tap va phat trien.
    """
    
    print(f"Text length: {len(long_text)} characters")
    print(f"Text: {long_text[:100]}...")
    
    try:
        # Convert text
        text_seq = text_to_sequence(long_text).to(device)
        print(f"Text sequence length: {len(text_seq)}")
        
        # Generate mel
        with torch.no_grad():
            outputs = model(text_seq.unsqueeze(0))
            mel = outputs["mel"]
        
        print(f"Generated mel shape: {mel.shape}")
        
        # Convert to audio
        mel_np = mel.cpu().numpy().squeeze()
        
        # Reshape if needed
        if len(mel_np.shape) == 1:
            mel_np = mel_np.reshape(1, -1)
        
        # Generate audio
        audio = librosa.feature.inverse.mel_to_stft(mel_np)
        audio = librosa.griffinlim(audio, hop_length=256)
        
        # Ensure 10 seconds
        target_duration = 10.0  # seconds
        target_samples = int(22050 * target_duration)
        
        if len(audio) < target_samples:
            # Pad with silence
            padding = np.zeros(target_samples - len(audio))
            audio = np.concatenate([audio, padding])
        elif len(audio) > target_samples:
            # Truncate
            audio = audio[:target_samples]
        
        # Save
        output_path = "10_seconds_output.wav"
        sf.write(output_path, audio, 22050)
        
        # Calculate actual duration
        actual_duration = len(audio) / 22050
        print(f"Audio saved: {output_path}")
        print(f"Actual duration: {actual_duration:.2f} seconds")
        print("SUCCESS!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def generate_multiple_samples():
    """Tạo nhiều mẫu khác nhau"""
    print("\n=== GENERATE MULTIPLE SAMPLES ===")
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Tacotron2().to(device)
    model.load_state_dict(torch.load("tacotron2_final.pth", map_location=device))
    model.eval()
    
    # Different texts
    texts = [
        "Xin chao, day la mo hinh Text to Speech tieng Viet. Toi la Bich, rat vui duoc gap ban.",
        "Chuc ban mot ngay tot lanh va hanh phuc. Cam on ban da su dung he thong nay.",
        "Tieng Viet rat dep va de hoc. Chung ta cung nhau hoc tap va phat trien.",
        "Toi yeu Viet Nam, dat nuoc xinh dep voi nhung con nguoi than thien va hieu khach.",
        "Hoc tap la mot hanh trinh dai va thu vi. Hay luon giu vung niem tin va kien tri."
    ]
    
    for i, text in enumerate(texts):
        print(f"\nGenerating sample {i+1}: {text[:50]}...")
        
        try:
            # Generate audio
            text_seq = text_to_sequence(text).to(device)
            
            with torch.no_grad():
                outputs = model(text_seq.unsqueeze(0))
                mel = outputs["mel"]
            
            mel_np = mel.cpu().numpy().squeeze()
            if len(mel_np.shape) == 1:
                mel_np = mel_np.reshape(1, -1)
            
            audio = librosa.feature.inverse.mel_to_stft(mel_np)
            audio = librosa.griffinlim(audio, hop_length=256)
            
            # Save
            output_path = f"sample_{i+1}.wav"
            sf.write(output_path, audio, 22050)
            
            duration = len(audio) / 22050
            print(f"Saved: {output_path} ({duration:.2f}s)")
            
        except Exception as e:
            print(f"Error in sample {i+1}: {e}")

if __name__ == "__main__":
    # Generate 10 seconds
    generate_10_seconds()
    
    # Generate multiple samples
    generate_multiple_samples()
    
    print("\n=== COMPLETED ===")
    print("Check the generated .wav files!")
