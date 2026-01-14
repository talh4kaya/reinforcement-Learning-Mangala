import numpy as np
import torch
import os
import sys
import random
from stable_baselines3 import PPO
from game import MangalaGame
from mcts import MCTS
from model import MangalaTransformer

# --- RENKLİ ÇIKTILAR İÇİN ---
class Colors:
    PPO = '\033[94m'      # Mavi
    ALPHA = '\033[92m'    # Yeşil
    RESET = '\033[0m'
    BOLD = '\033[1m'
    RED = '\033[91m'

def load_ppo_agent(path):
    """PPO Modelini Yükler"""
   
    if not os.path.exists(path + ".zip") and not os.path.exists(path):
        print(f"❌ PPO Modeli bulunamadı: {path}")
        return None
    
    if path.endswith(".zip"):
        path = path[:-4]
        
    return PPO.load(path)

def load_alphazero_agent(device):
    """AlphaZero Modelini Yükler"""
    model = MangalaTransformer(device=device)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "best_model.pth")
    
    if os.path.exists(model_path):
        try:
            model.load_checkpoint(model_path)
        except:
            
            model.load_state_dict(torch.load(model_path, map_location=device))
            
        model.eval() 
        print(f"✅ AlphaZero (best_model) yüklendi: {model_path}")
        return model
    else:
        print(f"⚠️ AlphaZero modeli ({model_path}) bulunamadı! Rastgele oynayacak.")
        return model

def get_ppo_move(model, game):
    """PPO'nun hamle yapmasını sağlar (Adaptör)"""
    # Normalize et
    obs = game.get_state() / 48.0
    
    # Tahmin et
    action, _ = model.predict(obs, deterministic=True)
    
    # Hata yönetimi
    valid_moves = game.get_valid_moves()
    if action not in valid_moves:
        if valid_moves:
            action = random.choice(valid_moves)
        else:
            return None 
        
    return action

def get_alphazero_move(mcts, game):
    """AlphaZero'nun MCTS ile düşünüp hamle yapması"""
    mcts.num_simulations = 50 
    probs = mcts.search(game)
    action = np.argmax(probs)
    return action

def run_arena(num_games=10):
    print(f"\n{Colors.BOLD}🏟️  ARENA AÇILDI: PPO vs ALPHAZERO  🏟️{Colors.RESET}")
    print("-" * 50)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dosya_adi = "mangala_monster_final" 
    
    ppo_path = os.path.join(current_dir, dosya_adi)
    
    print(f"📂 PPO Modeli aranıyor: {ppo_path}.zip")
    
    if not os.path.exists(ppo_path + ".zip"):
         print(f"{Colors.RED}❌ PPO Modeli bulunamadı!{Colors.RESET}")
         print(f"Lütfen '{dosya_adi}.zip' dosyasını şu klasörün içine koyduğundan emin ol:")
         print(f"➡️  {current_dir}")
         return

    ppo_model = load_ppo_agent(ppo_path)
    if ppo_model is None: return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    az_model = load_alphazero_agent(device)
    
    mcts = MCTS(az_model, num_simulations=50)

    # Skor Tablosu
    ppo_wins = 0
    az_wins = 0
    draws = 0

    for i in range(1, num_games + 1):
        print(f"\n🎮 Maç {i}/{num_games} Başlıyor...")
        game = MangalaGame()
        
        # Sırayla başla
        ppo_is_p1 = (i % 2 != 0)
        
        if ppo_is_p1:
            print(f"🔵 P1: {Colors.PPO}PPO (Monster){Colors.RESET} | 🟢 P2: {Colors.ALPHA}AlphaZero{Colors.RESET}")
        else:
            print(f"🟢 P1: {Colors.ALPHA}AlphaZero{Colors.RESET} | 🔵 P2: {Colors.PPO}PPO (Monster){Colors.RESET}")

        while not game.game_over:
            if game.current_player == 1:
                if ppo_is_p1: action = get_ppo_move(ppo_model, game)
                else: action = get_alphazero_move(mcts, game)
            else:
                if ppo_is_p1: action = get_alphazero_move(mcts, game)
                else: action = get_ppo_move(ppo_model, game)
            
            if action is None: break # Oyun bitti hatası
            game.step(action)

        # Maç Bitti
        p1_score = game.board[6]
        p2_score = game.board[13]
        
        winner_color = ""
        winner_name = ""
        
        if game.winner == 1: 
            if ppo_is_p1: 
                ppo_wins += 1
                winner_name = "PPO"
                winner_color = Colors.PPO
            else: 
                az_wins += 1
                winner_name = "AlphaZero"
                winner_color = Colors.ALPHA
        elif game.winner == 2: 
            if ppo_is_p1: 
                az_wins += 1
                winner_name = "AlphaZero"
                winner_color = Colors.ALPHA
            else: 
                ppo_wins += 1
                winner_name = "PPO"
                winner_color = Colors.PPO
        else:
            draws += 1
            winner_name = "Berabere"
        
        print(f"   🏁 Sonuç: {winner_color}{winner_name}{Colors.RESET} kazandı! (P1: {p1_score} - P2: {p2_score})")

    print("\n" + "="*50)
    print(f"{Colors.BOLD}🏆 TURNUVA SONUCU 🏆{Colors.RESET}")
    print(f"{Colors.PPO}PPO (Monster) Galibiyeti : {ppo_wins}{Colors.RESET}")
    print(f"{Colors.ALPHA}AlphaZero Galibiyeti     : {az_wins}{Colors.RESET}")
    print(f"Berabere                   : {draws}")
    print("="*50)

if __name__ == "__main__":
    run_arena()