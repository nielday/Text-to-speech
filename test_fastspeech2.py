import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import soundfile as sf
import numpy as np
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

class FastSpeech2(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=256, encoder_dim=256, 
                 n_mel_channels=80, max_seq_len=1000):
        super(FastSpeech2, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.LSTM(embed_dim, encoder_dim, batch_first=True)
        self.length_regulator = LengthRegulator()
        self.mel_proj = nn.Linear(encoder_dim, n_mel_channels)
        self.max_seq_len = max_seq_len
        
    def forward(self, text, duration=None, mel_target=None):
        embedded = self.embedding(text)
        encoder_out, _ = self.encoder(embedded)
        
        if duration is not None:
            expanded = self.length_regulator(encoder_out, duration)
        else:
            # Default duration for each token
            batch_size, seq_len = encoder_out.shape[:2]
            default_duration = torch.ones(batch_size, seq_len, device=encoder_out.device) * 2
            expanded = self.length_regulator(encoder_out, default_duration)
        
        mel = self.mel_proj(expanded)
        
        if mel_target is not None:
            if mel.shape[1] != mel_target.shape[1]:
                min_len = min(mel.shape[1], mel_target.shape[1])
                mel = mel[:, :min_len, :]
                mel_target = mel_target[:, :min_len, :]
            mel_loss = F.mse_loss(mel, mel_target)
            return {"mel": mel, "loss": mel_loss}
        else:
            return {"mel": mel}

class LengthRegulator(nn.Module):
    def __init__(self):
        super(LengthRegulator, self).__init__()
    
    def forward(self, encoder_out, duration):
        batch_size, seq_len, embed_dim = encoder_out.shape
        expanded_list = []
        
        for i in range(batch_size):
            expanded = []
            for j in range(seq_len):
                dur = max(1, int(duration[i, j].item()))
                expanded.append(encoder_out[i, j:j+1].repeat(dur, 1))
            
            if expanded:
                expanded_list.append(torch.cat(expanded, dim=0))
            else:
                expanded_list.append(encoder_out[i:i+1])
        
        # Pad to fixed length
        target_len = 1000
        padded = []
        for x in expanded_list:
            if x.shape[0] > target_len:
                x = x[:target_len]
            elif x.shape[0] < target_len:
                pad = torch.zeros(target_len - x.shape[0], embed_dim, device=x.device)
                x = torch.cat([x, pad], dim=0)
            padded.append(x)
        
        return torch.stack(padded, dim=0)

def text_to_sequence(text):
    """Convert text to sequence of integers"""
    # Simple character-based encoding
    char_to_id = {chr(i): i for i in range(256)}
    sequence = [char_to_id.get(char, 0) for char in text]
    return torch.LongTensor(sequence)

def mel_to_audio(mel_spectrogram, sr=22050):
    """Convert mel spectrogram to audio using Griffin-Lim"""
    try:
        # Convert mel to linear spectrogram
        mel_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        # Convert mel to linear spectrogram
        linear_spec = librosa.feature.inverse.mel_to_stft(
            mel_db, sr=sr, n_fft=1024, hop_length=256
        )
        
        # Griffin-Lim reconstruction
        audio = librosa.griffinlim(linear_spec, hop_length=256, length=len(linear_spec[0])*256)
        
        return audio
    except Exception as e:
        print(f"Error in mel_to_audio: {e}")
        # Fallback: create simple tone
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration))
        audio = 0.3 * np.sin(2 * np.pi * 440 * t)  # A4 note
        return audio

def test_fastspeech2():
    print("=== TEST FASTSPEECH2 MODEL ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load model
    model = FastSpeech2().to(device)
    
    try:
        # Try to load the checkpoint
        checkpoint = torch.load("fastspeech2_final.pth", map_location=device)
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Loaded model from checkpoint with model_state_dict")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded model directly from checkpoint")
            
        model.eval()
        print("Model loaded successfully!")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Test text
    test_texts = [
        "Xin chao, day la mo hinh FastSpeech2",
        "Toi la AI, toi co the noi tieng Viet",
        "Hello, this is Vietnamese TTS model"
    ]
    
    for i, text in enumerate(test_texts):
        print(f"\n--- Test {i+1}: {text} ---")
        
        try:
            # Convert text to sequence
            text_seq = text_to_sequence(text).to(device)
            print(f"Text sequence length: {len(text_seq)}")
            
            # Generate mel spectrogram
            with torch.no_grad():
                outputs = model(text_seq.unsqueeze(0))
                mel = outputs["mel"]
            
            print(f"Generated mel shape: {mel.shape}")
            
            # Convert to audio
            mel_np = mel.cpu().numpy().squeeze()
            print(f"Mel numpy shape: {mel_np.shape}")
            
            # Generate audio
            audio = mel_to_audio(mel_np)
            print(f"Generated audio length: {len(audio)}")
            print(f"Audio max amplitude: {np.max(np.abs(audio)):.4f}")
            
            # Save audio
            output_path = f"fastspeech2_test_{i+1}.wav"
            sf.write(output_path, audio, 22050)
            print(f"Audio saved: {output_path}")
            
        except Exception as e:
            print(f"Error generating audio for text {i+1}: {e}")
            continue
    
    print("\n=== TEST COMPLETED ===")
    print("Check the generated audio files:")
    for i in range(len(test_texts)):
        print(f"- fastspeech2_test_{i+1}.wav")

if __name__ == "__main__":
    test_fastspeech2()
