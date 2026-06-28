import numpy as np
import soundfile as sf

def create_simple_speech():
    """Tạo giọng nói đơn giản nhưng có âm thanh"""
    print("=== CREATE SIMPLE SPEECH ===")
    
    # Parameters
    duration = 4.0  # seconds
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create speech-like signal
    # Fundamental frequency
    f0 = 150  # Hz
    
    # Create basic speech pattern
    speech = np.zeros_like(t)
    
    # Add fundamental frequency
    speech += 0.4 * np.sin(2 * np.pi * f0 * t)
    
    # Add harmonics (make it more speech-like)
    for harmonic in range(2, 6):
        speech += (0.3 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Add formants (vowel sounds)
    # F1 around 800 Hz
    speech += 0.5 * np.sin(2 * np.pi * 800 * t)
    
    # F2 around 1200 Hz
    speech += 0.3 * np.sin(2 * np.pi * 1200 * t)
    
    # F3 around 2500 Hz
    speech += 0.2 * np.sin(2 * np.pi * 2500 * t)
    
    # Add amplitude modulation (speech rhythm)
    rhythm = 1 + 0.3 * np.sin(2 * np.pi * 2 * t)
    speech *= rhythm
    
    # Add some noise for realism
    noise = 0.05 * np.random.randn(len(speech))
    speech += noise
    
    # Normalize
    speech = speech / np.max(np.abs(speech)) * 0.7
    
    # Save
    sf.write("simple_speech.wav", speech, sample_rate)
    print(f"Simple speech created: simple_speech.wav ({duration}s)")
    print("This should sound like speech!")
    
    return speech

def create_vietnamese_tone():
    """Tạo giọng nói có tone tiếng Việt"""
    print("\n=== CREATE VIETNAMESE TONE ===")
    
    duration = 3.0
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Vietnamese characteristics
    f0_base = 140  # Hz
    
    # Create tone variation (Vietnamese is tonal)
    tone_pattern = np.sin(2 * np.pi * 0.5 * t)  # Slow tone variation
    f0 = f0_base + 30 * tone_pattern
    
    # Create speech
    speech = np.zeros_like(t)
    
    # Fundamental with tone variation
    speech += 0.4 * np.sin(2 * np.pi * f0 * t)
    
    # Add harmonics
    for harmonic in range(2, 5):
        speech += (0.3 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Add formants
    speech += 0.4 * np.sin(2 * np.pi * 600 * t)
    speech += 0.3 * np.sin(2 * np.pi * 1000 * t)
    speech += 0.2 * np.sin(2 * np.pi * 2000 * t)
    
    # Add Vietnamese rhythm
    rhythm = 1 + 0.4 * np.sin(2 * np.pi * 3 * t)
    speech *= rhythm
    
    # Add some consonant-like sounds
    for i in range(5):
        consonant_time = i * 0.6
        if consonant_time < duration:
            start_idx = int(consonant_time * sample_rate)
            end_idx = min(int((consonant_time + 0.1) * sample_rate), len(speech))
            
            if end_idx > start_idx:
                burst = 0.2 * np.random.randn(end_idx - start_idx)
                burst *= np.exp(-np.linspace(0, 3, end_idx - start_idx))
                speech[start_idx:end_idx] += burst
    
    # Normalize
    speech = speech / np.max(np.abs(speech)) * 0.6
    
    # Save
    sf.write("vietnamese_tone.wav", speech, sample_rate)
    print(f"Vietnamese tone created: vietnamese_tone.wav ({duration}s)")
    print("This should sound like Vietnamese!")

if __name__ == "__main__":
    # Create simple speech
    create_simple_speech()
    
    # Create Vietnamese tone
    create_vietnamese_tone()
    
    print("\n=== COMPLETED ===")
    print("Try playing:")
    print("- simple_speech.wav (basic speech)")
    print("- vietnamese_tone.wav (Vietnamese-like)")
    print("These should definitely have sound!")
