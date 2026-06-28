import torch
import librosa
import soundfile as sf
import numpy as np
import os

def create_realistic_speech():
    """Tạo giọng nói thực tế nhất có thể"""
    print("=== CREATE REALISTIC SPEECH ===")
    
    # Parameters
    duration = 4.0  # seconds
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create speech-like signal
    # Fundamental frequency (pitch) - varies over time
    f0_base = 120  # Hz
    f0_variation = 20 * np.sin(2 * np.pi * 0.3 * t)  # Pitch variation
    f0 = f0_base + f0_variation
    
    # Create formants (vowel sounds)
    # Formant 1 (F1) - around 800 Hz
    F1_freq = 800 + 200 * np.sin(2 * np.pi * 0.2 * t)
    F1_amp = 0.6
    
    # Formant 2 (F2) - around 1200 Hz  
    F2_freq = 1200 + 300 * np.sin(2 * np.pi * 0.15 * t)
    F2_amp = 0.4
    
    # Formant 3 (F3) - around 2500 Hz
    F3_freq = 2500 + 400 * np.sin(2 * np.pi * 0.1 * t)
    F3_amp = 0.2
    
    # Create the speech signal
    speech = np.zeros_like(t)
    
    # Add fundamental frequency
    speech += 0.3 * np.sin(2 * np.pi * f0 * t)
    
    # Add harmonics
    for harmonic in range(2, 6):
        speech += (0.2 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Add formants
    speech += F1_amp * np.sin(2 * np.pi * F1_freq * t)
    speech += F2_amp * np.sin(2 * np.pi * F2_freq * t)
    speech += F3_amp * np.sin(2 * np.pi * F3_freq * t)
    
    # Add amplitude modulation (speech rhythm)
    rhythm = 1 + 0.3 * np.sin(2 * np.pi * 2 * t)  # 2 Hz rhythm
    speech *= rhythm
    
    # Add amplitude envelope (speech dynamics)
    envelope = np.ones_like(t)
    
    # Create word-like segments
    word_times = [0.5, 1.5, 2.5, 3.5]  # Word boundaries
    for i, word_time in enumerate(word_times):
        if word_time < duration:
            # Word envelope
            word_start = int(word_time * sample_rate)
            word_end = min(int((word_time + 0.8) * sample_rate), len(envelope))
            word_length = word_end - word_start
            
            if word_length > 0:
                # Create word envelope
                word_env = np.ones(word_length)
                word_env[:int(word_length*0.1)] = np.linspace(0, 1, int(word_length*0.1))
                word_env[int(word_length*0.9):] = np.linspace(1, 0, int(word_length*0.1))
                
                envelope[word_start:word_end] = word_env
    
    speech *= envelope
    
    # Add some breath noise
    breath_noise = 0.02 * np.random.randn(len(speech))
    speech += breath_noise
    
    # Add slight tremolo (vocal vibrato)
    tremolo = 1 + 0.05 * np.sin(2 * np.pi * 5 * t)
    speech *= tremolo
    
    # Normalize
    speech = speech / np.max(np.abs(speech)) * 0.7
    
    # Save
    sf.write("realistic_speech.wav", speech, sample_rate)
    print(f"Realistic speech created: realistic_speech.wav ({duration}s)")
    print("This should sound much more like human speech!")
    
    return speech

def create_vietnamese_speech():
    """Tạo giọng nói tiếng Việt đặc trưng"""
    print("\n=== CREATE VIETNAMESE SPEECH ===")
    
    duration = 5.0
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Vietnamese speech characteristics
    # Higher pitch variation (Vietnamese is tonal)
    f0_base = 140  # Hz
    f0_variation = 40 * np.sin(2 * np.pi * 0.4 * t)  # More pitch variation
    f0 = f0_base + f0_variation
    
    # Vietnamese formants
    # F1: 300-800 Hz (vowel height)
    F1_freq = 500 + 200 * np.sin(2 * np.pi * 0.3 * t)
    F1_amp = 0.7
    
    # F2: 800-2000 Hz (vowel frontness)  
    F2_freq = 1200 + 400 * np.sin(2 * np.pi * 0.25 * t)
    F2_amp = 0.5
    
    # F3: 2000-3000 Hz (consonant place)
    F3_freq = 2500 + 300 * np.sin(2 * np.pi * 0.2 * t)
    F3_amp = 0.3
    
    # Create Vietnamese speech
    speech = np.zeros_like(t)
    
    # Fundamental with more harmonics (Vietnamese is more harmonic)
    for harmonic in range(1, 8):
        amp = 0.4 / harmonic
        speech += amp * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Add formants
    speech += F1_amp * np.sin(2 * np.pi * F1_freq * t)
    speech += F2_amp * np.sin(2 * np.pi * F2_freq * t)
    speech += F3_amp * np.sin(2 * np.pi * F3_freq * t)
    
    # Vietnamese rhythm (more syllable-based)
    rhythm = 1 + 0.4 * np.sin(2 * np.pi * 3 * t)  # 3 Hz rhythm
    speech *= rhythm
    
    # Add consonant-like bursts
    consonant_times = [0.8, 1.8, 2.8, 3.8]
    for consonant_time in consonant_times:
        if consonant_time < duration:
            burst_start = int(consonant_time * sample_rate)
            burst_end = min(int((consonant_time + 0.1) * sample_rate), len(speech))
            burst_length = burst_end - burst_start
            
            if burst_length > 0:
                # Create consonant burst
                burst = 0.3 * np.random.randn(burst_length)
                burst *= np.exp(-np.linspace(0, 5, burst_length))
                speech[burst_start:burst_end] += burst
    
    # Add Vietnamese tonal variation
    tone_variation = 1 + 0.2 * np.sin(2 * np.pi * 0.5 * t)
    speech *= tone_variation
    
    # Normalize
    speech = speech / np.max(np.abs(speech)) * 0.6
    
    # Save
    sf.write("vietnamese_speech.wav", speech, sample_rate)
    print(f"Vietnamese speech created: vietnamese_speech.wav ({duration}s)")
    print("This should sound more like Vietnamese!")

if __name__ == "__main__":
    # Create realistic speech
    create_realistic_speech()
    
    # Create Vietnamese speech
    create_vietnamese_speech()
    
    print("\n=== COMPLETED ===")
    print("Try playing:")
    print("- realistic_speech.wav (general speech)")
    print("- vietnamese_speech.wav (Vietnamese-like)")
    print("These should sound much more like human speech!")
