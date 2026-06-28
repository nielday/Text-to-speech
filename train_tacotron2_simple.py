import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt

class Tacotron2(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=256, encoder_dim=256, 
                 n_mel_channels=80):
        super(Tacotron2, self).__init__()
        
        # Text encoder
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.LSTM(embed_dim, encoder_dim, batch_first=True)
        
        # Mel projection
        self.mel_proj = nn.Linear(encoder_dim, n_mel_channels)
        
    def forward(self, text, mel_target=None):
        # Encode text
        embedded = self.embedding(text)
        encoder_out, _ = self.encoder(embedded)
        
        # Average pooling over sequence
        pooled = encoder_out.mean(dim=1)  # [batch, encoder_dim]
        
        # Generate mel spectrogram
        mel_out = self.mel_proj(pooled)  # [batch, n_mel_channels]
        
        if mel_target is not None:
            # Training mode - compute loss
            loss = nn.MSELoss()(mel_out, mel_target.mean(dim=1))
            return {"mel": mel_out, "loss": loss}
        else:
            # Inference mode
            return {"mel": mel_out}

def load_audio(file_path, sr=22050):
    """Load and preprocess audio file"""
    audio, _ = librosa.load(file_path, sr=sr)
    
    # Extract mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio, 
        sr=sr, 
        n_mels=80,
        hop_length=256,
        win_length=1024
    )
    mel = librosa.power_to_db(mel, ref=np.max)
    
    return torch.FloatTensor(mel).T

def text_to_sequence(text, vocab_size=256):
    """Convert text to sequence of integers"""
    # Simple character-level encoding
    sequence = [ord(c) % vocab_size for c in text if ord(c) < vocab_size]
    return torch.LongTensor(sequence)

def create_dataset():
    """Create dataset from metadata"""
    print("=== TAO DATASET ===")
    
    # Load metadata
    train_df = pd.read_csv("train_metadata.csv", sep="|")
    val_df = pd.read_csv("val_metadata.csv", sep="|")
    
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    
    return train_df, val_df

def train_model():
    """Main training function"""
    print("=== BAT DAU TRAINING TACOTRON2 ===")
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = Tacotron2().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    
    # Load dataset
    train_df, val_df = create_dataset()
    
    # Training loop
    model.train()
    for epoch in range(100):  # 100 epochs for demo
        total_loss = 0
        batch_count = 0
        
        for idx, row in train_df.iterrows():
            try:
                # Load audio
                audio_path = row['audio_path']
                if not os.path.exists(audio_path):
                    continue
                    
                mel = load_audio(audio_path).to(device)
                text = text_to_sequence(row['text']).to(device)
                
                # Forward pass
                outputs = model(text.unsqueeze(0), mel.unsqueeze(0))
                loss = outputs["loss"]
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                batch_count += 1
                
                if batch_count % 100 == 0:
                    print(f"Epoch {epoch}, Batch {batch_count}, Loss: {loss.item():.4f}")
                    
            except Exception as e:
                print(f"Error processing {row['audio_path']}: {e}")
                continue
        
        avg_loss = total_loss / max(batch_count, 1)
        print(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f"checkpoint_epoch_{epoch}.pth")
            print(f"Saved checkpoint at epoch {epoch}")
    
    # Save final model
    torch.save(model.state_dict(), "tacotron2_final.pth")
    print("=== TRAINING HOAN THANH ===")

def test_model():
    """Test the trained model"""
    print("=== TEST MODEL ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Tacotron2().to(device)
    
    # Load trained weights
    if os.path.exists("tacotron2_final.pth"):
        model.load_state_dict(torch.load("tacotron2_final.pth"))
        model.eval()
        
        # Test with sample text
        test_text = "Xin chao, day la mo hinh Text to Speech tieng Viet"
        text_seq = text_to_sequence(test_text).to(device)
        
        with torch.no_grad():
            outputs = model(text_seq.unsqueeze(0))
            mel = outputs["mel"]
            
        # Convert mel to audio (simplified)
        mel_np = mel.cpu().numpy()
        print(f"Generated mel spectrogram shape: {mel_np.shape}")
        print("Model test completed!")
    else:
        print("No trained model found!")

if __name__ == "__main__":
    print("=== TACOTRON2 TRAINING SCRIPT ===")
    print("1. Training model...")
    train_model()
    
    print("\n2. Testing model...")
    test_model()
    
    print("\n=== HOAN THANH ===")
    print("Model da duoc training va luu tai: tacotron2_final.pth")
