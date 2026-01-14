import torch
import numpy as np
from game import MangalaGame
from mcts import MCTS
from model import MangalaTransformer
import os
import time

# --- RENKLİ KONSOL İÇİN ---
class Colors:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def play_with_alphazero():
    print(f"\n{Colors.BOLD}🎮  SEN vs ALPHAZERO (TRANSFORMER)  🎮{Colors.RESET}")
    print("=" * 50)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Cihaz: {device}")
    
    model = MangalaTransformer(device=device)
    

    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(current_dir, "best_model.pth")
    print(f" Model şurada aranıyor: {model_path}") 

    if not os.path.exists(model_path):
        print(f"{Colors.RED}❌ Model dosyası bulunamadı!{Colors.RESET}")
        print(f"Lütfen 'best_model.pth' dosyasını {current_dir} içine koyduğundan emin ol.")
        return

    # Güvenlik uyarısını kapatmak için weights_only=False ekleyebilirsin ama şart değil
    # Eğer hata verirse: torch.load(model_path, map_location=device, weights_only=False)
    try:
        model.load_checkpoint(model_path)
    except:
        # Eski versiyon torch kullanıyorsan direkt yükle
        model.load_state_dict(torch.load(model_path, map_location=device))
        
    model.eval() 
    print(f"{Colors.GREEN}✅ AlphaZero Beyni Yüklendi!{Colors.RESET}")

    # 2. Oyun Başlasın
    game = MangalaGame()
    
    # İnsan oynarken MCTS'e daha fazla düşünme payı verelim 
    mcts = MCTS(model, num_simulations=100) 

    while not game.game_over:
        print(f"\n{'-'*30}")
        # Tahtayı çiz (game.py içindeki board listesini manuel çizdiriyoruz)
        # Rakip (P2) Üstte, Sen (P1) Altta varsayımıyla (MangalaGame yapısına göre)
        # MangalaGame'de: 0-5 (P1), 6 (Hazine), 7-12 (P2), 13 (Hazine)
        
        # Görselleştirmeyi İnsan P2 (Üst), AI P1 (Alt) olacak şekilde ayarlayalım
        # KODDAKİ MANTIK: 
        # MangalaGame sınıfında Current Player 1 başlar.
        # Biz AlphaZero'yu P1 (Alt), Seni P2 (Üst) yapalım veya tam tersi.
        # Genelde AI P1 (Alt) olur.
        
        board = game.board
        print(f"SEN (P2 - Üst):  {board[12:6:-1]} | Hazine: {board[13]}")
        print(f"AI  (P1 - Alt):  {board[0:6]}      | Hazine: {board[6]}")
        
        if game.current_player == 1:
            # --- ALPHAZERO SIRASI ---
            print(f"\n🤖 {Colors.BLUE}AlphaZero Düşünüyor...{Colors.RESET}")
            
            start_time = time.time()
            # MCTS ile en iyi hamleyi ara
            probs = mcts.search(game)
            duration = time.time() - start_time
            
            # En iyi hamleyi seç
            action = np.argmax(probs)
            confidence = probs[action] * 100
            
            print(f"   💭 Düşünme Süresi: {duration:.2f}sn")
            print(f"   📊 Güven: %{confidence:.1f}")
            print(f"   👉 Oynanan Kuyu: {action} (Taş Sayısı: {game.board[action]})")
            
            game.step(action)
            
        else:
           
            print(f"\n {Colors.GREEN}SIRA SENDE (Üst Kısım: 7-12 arası){Colors.RESET}")
            
            valid_moves = game.get_valid_moves()
            # Kullanıcıdan 7-12 arası giriş bekle ama bunu 0-5'e çevir
            while True:
                try:
                    user_input = int(input("Hangi kuyu? (7-12): "))
                    # Kullanıcı 7 dediğinde sistemde 0. indeks (P2'nin 0'ı)
                    # MangalaGame motoru P2 için 0-5 arası action bekler
                    # game.step fonksiyonuna bakarsak: offset + action kullanıyor.
                    # Yani kullanıcı 7 dediyse, motor için bu 0 demektir.
                    action = user_input - 7
                    
                    if action in valid_moves:
                        break
                    else:
                        print(f"{Colors.RED}❌ Geçersiz hamle! O kuyu boş veya senin değil.{Colors.RESET}")
                except ValueError:
                    print("Lütfen sayı girin.")
            
            game.step(action)

    # --- OYUN BİTTİ ---
    print("\n" + "="*50)
    print(f"{Colors.BOLD}🏁 OYUN BİTTİ!{Colors.RESET}")
    print(f"AlphaZero (P1): {game.board[6]}")
    print(f"Sen       (P2): {game.board[13]}")
    
    if game.winner == 1:
        print(f"{Colors.BLUE}🤖 ALPHAZERO KAZANDI!{Colors.RESET}")
    elif game.winner == 2:
        print(f"{Colors.GREEN}🏆 TEBRİKLER! SEN KAZANDIN!{Colors.RESET}")
    else:
        print("🤝 BERABERE!")

if __name__ == "__main__":
    play_with_alphazero()