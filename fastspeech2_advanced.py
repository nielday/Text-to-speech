import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import json

class FastSpeech2(nn.Module):
    """FastSpeech2 - Advanced TTS Model"""
    def __init__(self, vocab_size=256, embed_dim=256, n_mel_channels=80, 
                 n_heads=4, n_layers=4, max_seq_len=1000):
        super(FastSpeech2, self).__init__()
        
        # Text encoder
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim)
        
        # Multi-head attention layers
        self.encoder_layers = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads) for _ in range(n_layers)
        ])
        
        # Duration predictor
        self.duration_predictor = DurationPredictor(embed_dim)
        
        # Mel decoder
        self.mel_decoder = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads) for _ in range(n_layers)
        ])
        
        # Output layers
        self.mel_proj = nn.Linear(embed_dim, n_mel_channels)
        self.pitch_predictor = nn.Linear(embed_dim, 1)
        self.energy_predictor = nn.Linear(embed_dim, 1)
        
    def forward(self, text, mel_target=None, duration_target=None):
        # Text encoding
        embedded = self.embedding(text)
        embedded = self.pos_encoding(embedded)
        
        # Encoder
        encoder_out = embedded
        for layer in self.encoder_layers:
            encoder_out = layer(encoder_out)
        
        # Duration prediction
        duration_pred = self.duration_predictor(encoder_out)
        
        # Length regulation
        if duration_target is not None:
            # Training mode
            expanded = self.length_regulator(encoder_out, duration_target)
        else:
            # Inference mode
            expanded = self.length_regulator(encoder_out, duration_pred)
        
        # Mel decoder
        mel_out = expanded
        for layer in self.mel_decoder:
            mel_out = layer(mel_out)
        
        # Output projections
        mel = self.mel_proj(mel_out)
        pitch = self.pitch_predictor(expanded)
        energy = self.energy_predictor(expanded)
        
        if mel_target is not None:
            # Training mode - compute losses with size matching
            # Ensure mel and mel_target have same size
            if mel.shape[1] != mel_target.shape[1]:
                # Truncate or pad to match
                min_len = min(mel.shape[1], mel_target.shape[1])
                mel = mel[:, :min_len, :]
                mel_target = mel_target[:, :min_len, :]
            
            mel_loss = F.mse_loss(mel, mel_target)
            duration_loss = F.mse_loss(duration_pred, duration_target)
            pitch_loss = F.mse_loss(pitch, self.extract_pitch(mel_target))
            energy_loss = F.mse_loss(energy, self.extract_energy(mel_target))
            
            total_loss = mel_loss + 0.1 * duration_loss + 0.1 * pitch_loss + 0.1 * energy_loss
            
            return {
                "mel": mel,
                "duration": duration_pred,
                "pitch": pitch,
                "energy": energy,
                "loss": total_loss,
                "mel_loss": mel_loss,
                "duration_loss": duration_loss
            }
        else:
            # Inference mode
            return {
                "mel": mel,
                "duration": duration_pred,
                "pitch": pitch,
                "energy": energy
            }
    
    def length_regulator(self, encoder_out, duration):
        """Length regulator for duration modeling - simplified"""
        batch_size, seq_len, embed_dim = encoder_out.shape
        
        # Simple expansion - repeat each token based on duration
        expanded_list = []
        for i in range(batch_size):
            expanded = []
            for j in range(seq_len):
                dur = max(1, int(duration[i, j].item()))  # At least 1
                expanded.append(encoder_out[i, j:j+1].repeat(dur, 1))
            if expanded:
                expanded_list.append(torch.cat(expanded, dim=0))
            else:
                expanded_list.append(encoder_out[i:i+1])
        
        # Pad to fixed length to avoid size mismatch
        target_len = 1000  # Fixed target length
        padded = []
        for x in expanded_list:
            if x.shape[0] > target_len:
                x = x[:target_len]
            elif x.shape[0] < target_len:
                pad = torch.zeros(target_len - x.shape[0], embed_dim, device=x.device)
                x = torch.cat([x, pad], dim=0)
            padded.append(x)
        
        return torch.stack(padded, dim=0)
    
    def extract_pitch(self, mel):
        """Extract pitch from mel spectrogram"""
        # Simplified pitch extraction
        return torch.mean(mel, dim=-1, keepdim=True)
    
    def extract_energy(self, mel):
        """Extract energy from mel spectrogram"""
        # Simplified energy extraction
        return torch.mean(mel, dim=-1, keepdim=True)

class TransformerBlock(nn.Module):
    """Transformer block with self-attention"""
    def __init__(self, embed_dim, n_heads):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
    
    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # Feed forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x

class DurationPredictor(nn.Module):
    """Duration predictor network"""
    def __init__(self, embed_dim):
        super(DurationPredictor, self).__init__()
        self.conv1 = nn.Conv1d(embed_dim, embed_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, 3, padding=1)
        self.linear = nn.Linear(embed_dim, 1)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # x: [batch, seq_len, embed_dim]
        x = x.transpose(1, 2)  # [batch, embed_dim, seq_len]
        x = F.relu(self.conv1(x))
        x = self.dropout(x)
        x = F.relu(self.conv2(x))
        x = self.dropout(x)
        x = x.transpose(1, 2)  # [batch, seq_len, embed_dim]
        x = self.linear(x)  # [batch, seq_len, 1]
        return x.squeeze(-1)

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, embed_dim, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * 
                           (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TTSDataset(Dataset):
    """Advanced TTS Dataset"""
    def __init__(self, metadata_file, max_text_len=100, max_audio_len=1000):
        self.df = pd.read_csv(metadata_file, sep="|")
        self.max_text_len = max_text_len
        self.max_audio_len = max_audio_len
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load audio
        audio_path = row['audio_path']
        if not os.path.exists(audio_path):
            return None
            
        mel = self.load_audio(audio_path)
        text = self.text_to_sequence(row['text'])
        
        # Truncate if too long
        if len(text) > self.max_text_len:
            text = text[:self.max_text_len]
        if mel.shape[0] > self.max_audio_len:
            mel = mel[:self.max_audio_len]
        
        # Create duration target (simplified)
        duration = torch.ones(len(text))
        
        return {
            'text': text,
            'mel': mel,
            'duration': duration
        }
    
    def load_audio(self, file_path, sr=22050):
        """Load and preprocess audio"""
        audio, _ = librosa.load(file_path, sr=sr)
        
        # Extract mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=80,
            hop_length=256, win_length=1024
        )
        mel = librosa.power_to_db(mel, ref=np.max)
        
        # Truncate to fixed length to avoid size issues
        max_len = 1000
        if mel.shape[1] > max_len:
            mel = mel[:, :max_len]
        elif mel.shape[1] < max_len:
            # Pad with zeros
            pad_width = max_len - mel.shape[1]
            mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant')
        
        return torch.FloatTensor(mel).T
    
    def text_to_sequence(self, text):
        """Convert text to sequence"""
        sequence = [ord(c) % 256 for c in text if ord(c) < 256]
        return torch.LongTensor(sequence)

def collate_fn(batch):
    """Custom collate function"""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    
    # Pad sequences
    texts = [item['text'] for item in batch]
    mels = [item['mel'] for item in batch]
    durations = [item['duration'] for item in batch]
    
    # Pad text
    max_text_len = max([len(t) for t in texts])
    padded_texts = []
    for t in texts:
        if len(t) < max_text_len:
            t = torch.cat([t, torch.zeros(max_text_len - len(t), dtype=torch.long)])
        padded_texts.append(t)
    
    # Pad mel to fixed length
    target_mel_len = 1000
    padded_mels = []
    for m in mels:
        if m.shape[0] > target_mel_len:
            m = m[:target_mel_len]
        elif m.shape[0] < target_mel_len:
            pad = torch.zeros(target_mel_len - m.shape[0], m.shape[1])
            m = torch.cat([m, pad], dim=0)
        padded_mels.append(m)
    
    # Pad duration
    padded_durations = []
    for d in durations:
        if len(d) < max_text_len:
            d = torch.cat([d, torch.zeros(max_text_len - len(d))])
        padded_durations.append(d)
    
    return {
        'text': torch.stack(padded_texts),
        'mel': torch.stack(padded_mels),
        'duration': torch.stack(padded_durations)
    }

def train_fastspeech2():
    """Train FastSpeech2 model"""
    print("=== FASTSPEECH2 TRAINING ===")
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = FastSpeech2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    # Create datasets
    train_dataset = TTSDataset("train_metadata.csv")
    val_dataset = TTSDataset("val_metadata.csv")
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, 
                             collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, 
                           collate_fn=collate_fn, num_workers=2)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(200):  # 200 epochs
        model.train()
        total_loss = 0
        batch_count = 0
        
        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                continue
                
            try:
                text = batch['text'].to(device)
                mel = batch['mel'].to(device)
                duration = batch['duration'].to(device)
                
                # Forward pass
                outputs = model(text, mel, duration)
                loss = outputs['loss']
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                batch_count += 1
                
                if batch_idx % 50 == 0:
                    print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
                    
            except Exception as e:
                print(f"Error in batch {batch_idx}: {e}")
                continue
        
        # Validation
        if epoch % 10 == 0:
            model.eval()
            val_loss = 0
            val_count = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    if batch is None:
                        continue
                        
                    try:
                        text = batch['text'].to(device)
                        mel = batch['mel'].to(device)
                        duration = batch['duration'].to(device)
                        
                        outputs = model(text, mel, duration)
                        val_loss += outputs['loss'].item()
                        val_count += 1
                    except:
                        continue
            
            if val_count > 0:
                val_loss /= val_count
                print(f"Epoch {epoch}, Validation Loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < best_loss:
                    best_loss = val_loss
                    torch.save(model.state_dict(), "fastspeech2_best.pth")
                    print(f"New best model saved! Loss: {val_loss:.4f}")
        
        # Save checkpoint
        if epoch % 20 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': total_loss / max(batch_count, 1),
            }, f"fastspeech2_checkpoint_epoch_{epoch}.pth")
            print(f"Checkpoint saved at epoch {epoch}")
        
        scheduler.step()
        avg_loss = total_loss / max(batch_count, 1)
        print(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")
    
    # Save final model
    torch.save(model.state_dict(), "fastspeech2_final.pth")
    print("=== FASTSPEECH2 TRAINING COMPLETED ===")

if __name__ == "__main__":
    train_fastspeech2()
