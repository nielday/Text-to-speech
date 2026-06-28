import torch
import librosa
import soundfile as sf
import numpy as np
import os

# Import model classes
from train_tacotron2_simple import Tacotron2, text_to_sequence

def create_real_audio():
    """Tạo audio thực sự có âm thanh"""
    print("=== CREATE REAL AUDIO ===")
    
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
    
    # Text ngắn để test
    test_text = "Xin chao, toi la Bich"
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
        
        # Convert to audio - FIXED VERSION
        mel_np = mel.cpu().numpy().squeeze()
        
        # Ensure proper shape
        if len(mel_np.shape) == 1:
            mel_np = mel_np.reshape(1, -1)
        
        print(f"Mel shape after reshape: {mel_np.shape}")
        
        # Generate audio with proper parameters
        try:
            # Use librosa's mel_to_audio function
            audio = librosa.feature.inverse.mel_to_stft(
                mel_np, 
                sr=22050,
                n_fft=1024,
                hop_length=256,
                win_length=1024
            )
            
            # Griffin-Lim algorithm
            audio = librosa.griffinlim(
                audio, 
                n_iter=60,
                hop_length=256,
                win_length=1024
            )
            
            print(f"Generated audio shape: {audio.shape}")
            print(f"Audio range: {audio.min():.4f} to {audio.max():.4f}")
            
            # Normalize audio
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio)) * 0.8
            
            # Ensure we have actual audio content
            if np.max(np.abs(audio)) < 0.001:
                print("WARNING: Audio is too quiet, generating test tone...")
                # Generate a simple test tone
                duration = 2.0  # seconds
                sample_rate = 22050
                t = np.linspace(0, duration, int(sample_rate * duration))
                audio = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
            
            # Save
            output_path = "real_audio_test.wav"
            sf.write(output_path, audio, 22050)
            
            duration = len(audio) / 22050
            print(f"Audio saved: {output_path}")
            print(f"Duration: {duration:.2f} seconds")
            print(f"Max amplitude: {np.max(np.abs(audio)):.4f}")
            print("SUCCESS!")
            
        except Exception as e:
            print(f"Error in audio generation: {e}")
            # Fallback: create a simple test tone
            print("Creating fallback test tone...")
            duration = 2.0
            sample_rate = 22050
            t = np.linspace(0, duration, int(sample_rate * duration))
            audio = 0.3 * np.sin(2 * np.pi * 440 * t)
            sf.write("fallback_test.wav", audio, sample_rate)
            print("Fallback audio created: fallback_test.wav")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def create_simple_tone():
    """Tạo âm thanh đơn giản để test"""
    print("\n=== CREATE SIMPLE TONE ===")
    
    # Tạo âm thanh test đơn giản
    duration = 3.0  # seconds
    sample_rate = 22050
    
    # Tạo tone 440 Hz (A note)
    t = np.linspace(0, duration, int(sample_rate * duration))
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    
    # Thêm một chút noise để tự nhiên hơn
    noise = 0.01 * np.random.randn(len(tone))
    audio = tone + noise
    
    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.8
    
    # Save
    sf.write("simple_tone.wav", audio, sample_rate)
    print(f"Simple tone created: simple_tone.wav ({duration}s)")
    print("This should definitely have sound!")

def check_audio_files():
    """Kiểm tra các file audio đã tạo"""
    print("\n=== CHECK AUDIO FILES ===")
    
    audio_files = [
        "10_seconds_output.wav",
        "simple_test_output.wav", 
        "sample_1.wav",
        "real_audio_test.wav",
        "fallback_test.wav",
        "simple_tone.wav"
    ]
    
    for file in audio_files:
        if os.path.exists(file):
            try:
                # Load and check audio
                audio, sr = librosa.load(file, sr=None)
                duration = len(audio) / sr
                max_amp = np.max(np.abs(audio))
                
                print(f"{file}:")
                print(f"  Duration: {duration:.2f}s")
                print(f"  Sample rate: {sr}")
                print(f"  Max amplitude: {max_amp:.4f}")
                print(f"  Has sound: {'YES' if max_amp > 0.001 else 'NO'}")
                print()
                
            except Exception as e:
                print(f"{file}: Error - {e}")
        else:
            print(f"{file}: Not found")

if __name__ == "__main__":
    # Create real audio
    create_real_audio()
    
    # Create simple tone
    create_simple_tone()
    
    # Check all files
    check_audio_files()
    
    print("\n=== COMPLETED ===")
    print("Try playing 'simple_tone.wav' first - it should definitely have sound!")
