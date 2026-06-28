import torch
import librosa
import soundfile as sf
import numpy as np
import os

# Import model classes
from train_tacotron2_simple import Tacotron2, text_to_sequence

def simple_test():
    """Test model đơn giản"""
    print("=== SIMPLE MODEL TEST ===")
    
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
    
    # Test text
    test_text = "Xin chao, day la mo hinh Text to Speech tieng Viet"
    print(f"Testing: {test_text}")
    
    try:
        # Convert text
        text_seq = text_to_sequence(test_text).to(device)
        print(f"Text sequence length: {len(text_seq)}")
        
        # Generate mel
        with torch.no_grad():
            outputs = model(text_seq.unsqueeze(0))
            mel = outputs["mel"]
        
        print(f"Generated mel shape: {mel.shape}")
        
        # Convert to audio
        mel_np = mel.cpu().numpy().squeeze()
        
        # Simple audio generation
        if len(mel_np.shape) == 1:
            # If 1D, reshape to 2D
            mel_np = mel_np.reshape(1, -1)
        
        # Generate audio
        audio = librosa.feature.inverse.mel_to_stft(mel_np)
        audio = librosa.griffinlim(audio, hop_length=256)
        
        # Save
        output_path = "simple_test_output.wav"
        sf.write(output_path, audio, 22050)
        print(f"Audio saved: {output_path}")
        print("SUCCESS!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    simple_test()
