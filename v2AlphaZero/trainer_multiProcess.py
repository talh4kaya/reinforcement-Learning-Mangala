import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.multiprocessing as mp  
from game import MangalaGame
from mcts import MCTS
from model import MangalaTransformer
import random
import os
import time

def play_game_worker(model_state_dict, num_sims):
    """
    Bu fonksiyon ayrı bir işlemci çekirdeğinde çalışır.
    Kendi oyununu oynar ve veriyi geri döndürür.
    """
    game = MangalaGame()
    
    # CPU üzerinde çalışacak küçük model kopyası
    model = MangalaTransformer(device='cpu')
    model.load_state_dict(model_state_dict)
    
    mcts = MCTS(model, num_simulations=num_sims)
    
    train_examples = []
    
    while True:
        root_probs = mcts.search(game)
        train_examples.append([game.get_state(), root_probs, None])
        
        # Eğitim sırasında keşif (Exploration) için rastgelelik
        action = np.random.choice(len(root_probs), p=root_probs)
        game.step(action)
        
        reward, game_over = game.get_result(game.current_player)
        
        if game_over:
            return_data = []
            current_reward = reward 
            for i in range(len(train_examples) - 1, -1, -1):
                state, probs, _ = train_examples[i]
                return_data.append((state, probs, current_reward))
                current_reward = -current_reward 
            return return_data

class AlphaZeroTrainerPro:
    def __init__(self):
        # --- GPU KONTROLÜ ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 PRO MODU: {self.device} ile eğitim. Çekirdekler ateşleniyor!")
        
        # --- PARALEL İŞLEM AYARLARI ---
        # Bilgisayarındaki çekirdek sayısını bulur (Örn: 12)
        # 2 tanesini sisteme bırakır, gerisini sömürür.
        self.num_workers = max(1, os.cpu_count() - 2) 
        print(f"🔥 Aktif İşçi Sayısı (CPU Çekirdekleri): {self.num_workers}")

        self.num_iterations = 1000
        self.num_mcts_sims = 25       # İşçi başına simülasyon
        self.batch_size = 512        
        self.epochs = 10              
        
        self.model = MangalaTransformer(device=self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        if os.path.exists("v2_alphazero/best_model.pth"):
            self.model.load_checkpoint("v2_alphazero/best_model.pth")

    def train(self):
        for i in range(1, self.num_iterations + 1):
            start_time = time.time()
            print(f"\n--- İterasyon {i}/{self.num_iterations} (Multiprocessing) ---")
            
            # A. PARALEL VERİ TOPLAMA
            # Modelin son halini CPU formatına çevirip sözlük olarak alıyoruz
            cpu_model_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
            
            # İşçilere gönderilecek argümanlar
            worker_args = [(cpu_model_state, self.num_mcts_sims) for _ in range(self.num_workers)]
            
            print(f"⚡ {self.num_workers} çekirdek aynı anda oyun oynuyor...")
            
            # Havuz (Pool) oluştur ve işçileri sal
            with mp.Pool(processes=self.num_workers) as pool:
                # map fonksiyonu sonuçları bekler ve listeler
                results = pool.starmap(play_game_worker, worker_args)
            
            # Sonuçları tek listede birleştir
            iteration_examples = []
            for game_data in results:
                iteration_examples += game_data
            
            # Veri sayısını ve süreyi yaz
            duration = time.time() - start_time
            print(f"📊 Toplanan Veri: {len(iteration_examples)} hamle ({duration:.1f} saniye)")
            
            # B. GPU EĞİTİMİ
            random.shuffle(iteration_examples)
            self.train_neural_network(iteration_examples)
            
            # C. KAYDET
            self.model.save_checkpoint(folder="v2_alphazero", filename="best_model.pth")
            print("💾 Model güncellendi ve kaydedildi.")

    def train_neural_network(self, examples):
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            batch_count = 0
            
            for i in range(0, len(examples), self.batch_size):
                batch = examples[i : i + self.batch_size]
                
                states = torch.tensor(np.array([x[0] for x in batch]), dtype=torch.float32).to(self.device)
                target_pis = torch.tensor(np.array([x[1] for x in batch]), dtype=torch.float32).to(self.device)
                target_vs = torch.tensor(np.array([x[2] for x in batch]), dtype=torch.float32).to(self.device)
                
                out_pi, out_v = self.model(states)
                loss_v = F.mse_loss(out_v.view(-1), target_vs)
                loss_pi = -torch.sum(target_pis * torch.log(out_pi + 1e-8)) / target_pis.size(0)
                loss = loss_v + loss_pi
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                batch_count += 1

if __name__ == "__main__":
    # Windows'ta multiprocessing için bu satır zorunludur
    mp.set_start_method('spawn', force=True)
    
    trainer = AlphaZeroTrainerPro()
    trainer.train()