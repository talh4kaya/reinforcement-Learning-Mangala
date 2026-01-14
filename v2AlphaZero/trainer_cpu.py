import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from game import MangalaGame
from mcts import MCTS
from model import MangalaTransformer
import random
import os

# --- CPU İÇİN ÖZEL AYARLAR ---
# GPU olmadığı için Batch Size ve Simülasyon sayısını düşürdük.
# Bu sayede işlemci boğulmadan eğitim yapabilir.

class AlphaZeroTrainerCPU:
    def __init__(self):
        self.device = torch.device("cpu")
        print(f"🐢 MOD: CPU kullanılıyor. Biraz yavaş olabilir ama kararlıdır.")

        # Ayarlar (Hafifletilmiş)
        self.num_iterations = 1000
        self.num_self_play_games = 5   # Az oyun
        self.num_mcts_sims = 20        # Az düşünme (Hız için)
        self.batch_size = 32           # Küçük paketler
        self.epochs = 2                # Az tekrar
        
        self.model = MangalaTransformer(device=self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.mcts = MCTS(self.model, num_simulations=self.num_mcts_sims)
        
        if os.path.exists("v2_alphazero/best_model.pth"):
            self.model.load_checkpoint("v2_alphazero/best_model.pth")

    def execute_episode(self):
        train_examples = []
        game = MangalaGame()
        self.mcts = MCTS(self.model, num_simulations=self.num_mcts_sims)

        while True:
            root_probs = self.mcts.search(game)
            train_examples.append([game.get_state(), root_probs, None])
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

    def train(self):
        for i in range(1, self.num_iterations + 1):
            print(f"--- İterasyon {i}/{self.num_iterations} (CPU Modu) ---")
            
            iteration_examples = []
            print(f"🎮 Maç yapılıyor... ({self.num_self_play_games} adet)")
            
            for _ in range(self.num_self_play_games):
                iteration_examples += self.execute_episode()
            
            random.shuffle(iteration_examples)
            self.train_neural_network(iteration_examples)
            self.model.save_checkpoint(folder="v2_alphazero", filename="best_model.pth")
            print("💾 Model kaydedildi.")

    def train_neural_network(self, examples):
        self.model.train()
        for epoch in range(self.epochs):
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

if __name__ == "__main__":
    trainer = AlphaZeroTrainerCPU()
    trainer.train()