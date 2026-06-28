import torch
import librosa
import soundfile as sf
import numpy as np
from train_tacotron2_simple import Tacotron2, text_to_sequence

def load_trained_model():
    """Load model đã training"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Tacotron2().to(device)
    
    # Load weights
    model.load_state_dict(torch.load("tacotron2_final.pth", map_location=device))
    model.eval()
    
    return model, device

def text_to_speech(text, model, device):
    """Chuyển text thành speech"""
    # Convert text to sequence
    text_seq = text_to_sequence(text).to(device)
    
    # Generate mel spectrogram
    with torch.no_grad():
        outputs = model(text_seq.unsqueeze(0))
        mel = outputs["mel"]
    
    # Convert mel to audio (simplified)
    mel_np = mel.cpu().numpy().squeeze()
    
    # Generate audio from mel (simplified)
    audio = librosa.feature.inverse.mel_to_stft(mel_np)
    audio = librosa.griffinlim(audio, hop_length=256)
    
    return audio

def test_model():
    """Test model với text mẫu"""
    print("=== TEST MODEL ===")
    
    # Load model
    model, device = load_trained_model()
    print("✓ Model loaded successfully")
    
    # Test texts
    test_texts = [
        "Xin chao, day la mo hinh Text to Speech tieng Viet",
        "Toi la Bich, rat vui duoc gap ban",
        "Chuc ban mot ngay tot lanh"
    ]
    
    for i, text in enumerate(test_texts):
        print(f"\nGenerating audio for: {text}")
        
        try:
            # Generate audio
            audio = text_to_speech(text, model, device)
            
            # Save audio
            output_path = f"output_{i+1}.wav"
            sf.write(output_path, audio, 22050)
            print(f"✓ Saved: {output_path}")
            
        except Exception as e:
            print(f"✗ Error: {e}")

if __name__ == "__main__":
    test_model()
