import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

class MangalaTransformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, device='cpu'):
        super(MangalaTransformer, self).__init__()
        self.device = device
        
        # 1. GİRDİ KATMANI
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(14, d_model))
        
        # 2. TRANSFORMER BLOKLARI
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. ÇIKIŞ KATMANLARI
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 6),
            nn.Softmax(dim=1)
        )
        
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )
        
        # Modeli başlatırken direkt cihaza gönder
        self.to(self.device)

    def forward(self, x):
        # Eğer veri CPU'da kaldıysa GPU'ya çek (Garanti olsun)
        if x.device != self.device:
            x = x.to(self.device)

        # [Batch, 14] -> [Batch, 14, 1]
        x = x.unsqueeze(-1)
        x = self.input_proj(x)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = x.reshape(x.size(0), -1)
        
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value

    def predict(self, state_numpy):
        """MCTS için tekli tahmin"""
        self.eval()
        with torch.no_grad():
            # Numpy -> Tensor (GPU)
            state_tensor = torch.tensor(state_numpy, dtype=torch.float32, device=self.device).unsqueeze(0)
            
            policy, value = self.forward(state_tensor)
            
            # Tensor (GPU) -> Numpy (CPU)
            # MCTS CPU'da çalıştığı için sonucu geri çekmemiz lazım
            return policy.cpu().numpy()[0], value.item()

    def save_checkpoint(self, folder="v2_alphazero", filename="checkpoint.pth"):
        if not os.path.exists(folder):
            os.makedirs(folder)
        filepath = os.path.join(folder, filename)
        torch.save(self.state_dict(), filepath)

    def load_checkpoint(self, filepath):
        if os.path.exists(filepath):
            # Map location ile GPU uyumlu yükle
            self.load_state_dict(torch.load(filepath, map_location=self.device))
            print(f"Model yüklendi (Cihaz: {self.device}): {filepath}")
        else:
            print("Kaydedilmiş model bulunamadı, sıfırdan başlanıyor.")