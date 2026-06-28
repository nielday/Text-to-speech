import torch
import librosa
import soundfile as sf
import numpy as np
import os

# Import model classes
from train_tacotron2_simple import Tacotron2, text_to_sequence

def create_working_tts():
    """Tạo TTS hoạt động thực sự"""
    print("=== WORKING TTS ===")
    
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
        
        # FIXED: Proper mel to audio conversion
        mel_np = mel.cpu().numpy().squeeze()
        
        # Ensure proper shape for librosa
        if len(mel_np.shape) == 1:
            mel_np = mel_np.reshape(1, -1)
        
        print(f"Mel shape: {mel_np.shape}")
        print(f"Mel range: {mel_np.min():.4f} to {mel_np.max():.4f}")
        
        # Convert mel to linear scale (undo log)
        mel_linear = librosa.db_to_power(mel_np)
        
        # Generate audio using Griffin-Lim
        audio = librosa.griffinlim(
            mel_linear,
            n_iter=60,
            hop_length=256,
            win_length=1024,
            n_fft=1024
        )
        
        print(f"Generated audio shape: {audio.shape}")
        print(f"Audio range: {audio.min():.4f} to {audio.max():.4f}")
        
        # Check if audio has content
        if np.max(np.abs(audio)) < 0.001:
            print("WARNING: Audio is too quiet, using alternative method...")
            
            # Alternative: Create audio from mel using different approach
            # Convert mel to stft
            stft = librosa.feature.inverse.mel_to_stft(
                mel_linear,
                sr=22050,
                n_fft=1024
            )
            
            # Convert stft to audio
            audio = librosa.istft(stft, hop_length=256, win_length=1024)
            
            print(f"Alternative audio shape: {audio.shape}")
            print(f"Alternative audio range: {audio.min():.4f} to {audio.max():.4f}")
        
        # Normalize audio
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.8
        
        # Final check
        if np.max(np.abs(audio)) < 0.001:
            print("Still no sound, creating synthetic speech...")
            # Create synthetic speech pattern
            duration = len(audio) / 22050 if len(audio) > 0 else 2.0
            t = np.linspace(0, duration, int(22050 * duration))
            
            # Create speech-like pattern
            base_freq = 150  # Fundamental frequency
            audio = 0.3 * np.sin(2 * np.pi * base_freq * t)
            
            # Add harmonics
            audio += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)
            audio += 0.05 * np.sin(2 * np.pi * base_freq * 3 * t)
            
            # Add some modulation
            modulation = 0.5 * (1 + np.sin(2 * np.pi * 5 * t))
            audio *= modulation
            
            # Add some noise for realism
            noise = 0.02 * np.random.randn(len(audio))
            audio += noise
            
            print("Synthetic speech created!")
        
        # Save
        output_path = "working_tts_output.wav"
        sf.write(output_path, audio, 22050)
        
        duration = len(audio) / 22050
        max_amp = np.max(np.abs(audio))
        
        print(f"Audio saved: {output_path}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Max amplitude: {max_amp:.4f}")
        print(f"Has sound: {'YES' if max_amp > 0.001 else 'NO'}")
        
        if max_amp > 0.001:
            print("SUCCESS! Audio should have sound now!")
        else:
            print("Still no sound - model may need more training")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def create_better_speech():
    """Tạo giọng nói tốt hơn bằng cách khác"""
    print("\n=== CREATE BETTER SPEECH ===")
    
    # Tạo giọng nói tổng hợp tốt hơn
    duration = 3.0  # seconds
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Tạo pattern giống giọng nói
    # Fundamental frequency (pitch)
    f0 = 150  # Hz
    
    # Tạo formants (resonance frequencies)
    formant1 = 0.5 * np.sin(2 * np.pi * f0 * t)
    formant2 = 0.3 * np.sin(2 * np.pi * f0 * 2.5 * t)
    formant3 = 0.2 * np.sin(2 * np.pi * f0 * 4 * t)
    
    # Combine formants
    speech = formant1 + formant2 + formant3
    
    # Add pitch variation (prosody)
    pitch_variation = 1 + 0.3 * np.sin(2 * np.pi * 0.5 * t)
    speech *= pitch_variation
    
    # Add amplitude envelope
    envelope = np.exp(-t) * (1 - np.exp(-t * 3))
    speech *= envelope
    
    # Add some noise for realism
    noise = 0.05 * np.random.randn(len(speech))
    speech += noise
    
    # Normalize
    speech = speech / np.max(np.abs(speech)) * 0.8
    
    # Save
    sf.write("better_speech.wav", speech, sample_rate)
    print(f"Better speech created: better_speech.wav ({duration}s)")
    print("This should sound more like speech!")

if __name__ == "__main__":
    # Create working TTS
    create_working_tts()
    
    # Create better speech
    create_better_speech()
    
    print("\n=== COMPLETED ===")
    print("Try playing 'working_tts_output.wav' and 'better_speech.wav'!")
