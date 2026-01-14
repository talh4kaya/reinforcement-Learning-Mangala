import pygame
import sys
import os
import torch
import numpy as np
import time
from game import MangalaGame
from mcts import MCTS
from model import MangalaTransformer

# --- PROFESYONEL RENK PALETİ (Modern Dark Theme) ---
COLORS = {
    'BG': (30, 30, 35),           # Koyu Antrasit Arka Plan
    'BOARD': (45, 45, 50),        # Tahta Zemini
    'PIT': (60, 60, 65),          # Kuyu Rengi
    'PIT_BORDER': (80, 80, 85),   # Kuyu Çerçevesi
    'STONE': (220, 220, 220),     # Açık Gri Taşlar
    'HUMAN_ACCENT': (46, 204, 113), # Neon Yeşil (Senin rengin)
    'AI_ACCENT': (52, 152, 219),    # Neon Mavi (AI rengi)
    'HIGHLIGHT': (241, 196, 15),    # Sarı (Seçim vurgusu)
    'TEXT': (236, 240, 241),      # Beyazımsı Metin
    'SHADOW': (20, 20, 25)        # Gölge
}

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

class MangalaGUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("AlphaZero Mangala: Neural Engine")
        self.clock = pygame.time.Clock()
        
        # Fontlar
        self.font_big = pygame.font.SysFont("Segoe UI", 50, bold=True)
        self.font_med = pygame.font.SysFont("Segoe UI", 32, bold=True)
        self.font_small = pygame.font.SysFont("Consolas", 20)
        
        # Oyun Durumu
        self.game = MangalaGame()
        self.ai_model, self.device = self.load_ai()
        self.mcts = MCTS(self.ai_model, num_simulations=50) if self.ai_model else None
        
        self.ai_confidence = 0.0
        self.last_ai_move = -1
        self.message = "Oyun Başladı! Sıra Sende."
        
        # Kuyu Pozisyonlarını Hesapla
        self.pits = {} # {index: Rect}
        self.init_coordinates()

    def load_ai(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Model ismini buradan değiştirebilirsin
        model_name = "best_model.pth" 
        model_path = os.path.join(current_dir, model_name)
        
        print(f"Model aranıyor: {model_path}")
        model = MangalaTransformer(device=device)
        
        if os.path.exists(model_path):
            try:
                model.load_checkpoint(model_path)
            except:
                model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            return model, device
        return None, device

    def init_coordinates(self):
        """Kuyuların yerlerini matematiksel olarak hesapla"""
        center_x = SCREEN_WIDTH // 2
        center_y = SCREEN_HEIGHT // 2
        pit_w, pit_h = 100, 100
        gap = 20
        
        total_w = (6 * pit_w) + (5 * gap)
        start_x = center_x - (total_w // 2) + (pit_w // 2)
        
        # P2 (SEN) - Üst Satır (12 -> 7)
        y_top = center_y - 80
        for i in range(6):
            # Mangala mantığında üst taraf sağdan sola değil, soldan sağa 12..7 dizilir görsel olarak
            # Ama indeks olarak: 12 en sol, 7 en sağ (veya tam tersi, game logic'e göre)
            # Game logic: P2'nin kuyuları 7,8,9,10,11,12
            # Klasik tahtada 12 en soldadır.
            
            x = start_x + (i * (pit_w + gap))
            pit_idx = 12 - i 
            rect = pygame.Rect(0, 0, pit_w, pit_w)
            rect.center = (x, y_top)
            self.pits[pit_idx] = rect

        # P1 (AI) - Alt Satır (0 -> 5)
        y_bot = center_y + 80
        for i in range(6):
            x = start_x + (i * (pit_w + gap))
            pit_idx = i
            rect = pygame.Rect(0, 0, pit_w, pit_w)
            rect.center = (x, y_bot)
            self.pits[pit_idx] = rect

        # Hazineler
        t_width = 120
        t_height = 300
        
        # P2 Hazine (Sol) - Index 13
        self.pits[13] = pygame.Rect(start_x - pit_w - gap - (t_width//2) - 20, center_y - (t_height//2), t_width, t_height)
        
        # P1 Hazine (Sağ) - Index 6
        self.pits[6] = pygame.Rect(start_x + total_w - (pit_w//2) + gap + 20, center_y - (t_height//2), t_width, t_height)

    def draw_glowing_rect(self, rect, color, width=4):
        """Parlayan çerçeve efekti"""
        pygame.draw.rect(self.screen, color, rect, width, border_radius=15)
        # Glow efekti için daha ince ve şeffaf bir katman (basit)
        glow_rect = rect.inflate(6, 6)
        # Pygame'de alpha draw karmaşık olduğu için basit outline ile yetiniyoruz
        pygame.draw.rect(self.screen, color, glow_rect, 1, border_radius=18)

    def draw(self):
        self.screen.fill(COLORS['BG'])
        
        # --- UI PANELI (Üst ve Alt) ---
        # Aktif oyuncuyu vurgula
        p2_color = COLORS['HUMAN_ACCENT'] if self.game.current_player == 2 else (100,100,100)
        p1_color = COLORS['AI_ACCENT'] if self.game.current_player == 1 else (100,100,100)
        
        # SEN (Üst)
        name_p2 = self.font_med.render("👤 SEN (P2)", True, p2_color)
        self.screen.blit(name_p2, (200, 30))
        
        # AI (Alt)
        name_p1 = self.font_med.render("🤖 ALPHAZERO (P1)", True, p1_color)
        self.screen.blit(name_p1, (200, SCREEN_HEIGHT - 60))

        # AI Confidence Bar
        if self.ai_confidence > 0:
            conf_text = self.font_small.render(f"AI Güven: %{self.ai_confidence:.1f}", True, COLORS['AI_ACCENT'])
            self.screen.blit(conf_text, (550, SCREEN_HEIGHT - 60))
            # Bar
            pygame.draw.rect(self.screen, (50,50,50), (750, SCREEN_HEIGHT - 55, 200, 10), border_radius=5)
            pygame.draw.rect(self.screen, COLORS['AI_ACCENT'], (750, SCREEN_HEIGHT - 55, 2 * self.ai_confidence, 10), border_radius=5)

        # Durum Mesajı (Ortada)
        msg_surf = self.font_small.render(self.message, True, COLORS['TEXT'])
        msg_rect = msg_surf.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2))
        self.screen.blit(msg_surf, msg_rect)

        # --- TAHTA ALANI ---
        mouse_pos = pygame.mouse.get_pos()
        valid_moves = self.game.get_valid_moves()

        # Hazineleri Çiz
        for idx in [13, 6]:
            rect = self.pits[idx]
            color = COLORS['HUMAN_ACCENT'] if idx == 13 else COLORS['AI_ACCENT']
            
            # Gölge
            shadow = rect.move(4, 4)
            pygame.draw.rect(self.screen, COLORS['SHADOW'], shadow, border_radius=20)
            # Ana Kutu
            pygame.draw.rect(self.screen, COLORS['PIT'], rect, border_radius=20)
            pygame.draw.rect(self.screen, color, rect, 3, border_radius=20)
            
            # Sayı
            count = self.game.board[idx]
            txt = self.font_big.render(str(count), True, COLORS['TEXT'])
            txt_rect = txt.get_rect(center=rect.center)
            self.screen.blit(txt, txt_rect)

        # Kuyuları Çiz (Küçükler)
        display_order = [12, 11, 10, 9, 8, 7, 0, 1, 2, 3, 4, 5]
        
        for idx in display_order:
            rect = self.pits[idx]
            
            # Gölge
            pygame.draw.circle(self.screen, COLORS['SHADOW'], (rect.centerx+3, rect.centery+3), 45)
            
            # Kuyu Rengi
            base_color = COLORS['PIT']
            border_color = COLORS['PIT_BORDER']
            
            # HOVER EFEKTI (Sadece insan sırası ve geçerli hamleyse)
            is_human_turn = (self.game.current_player == 2)
            is_valid = False
            
            if is_human_turn and (7 <= idx <= 12):
                # P2 için action hesabı: idx - 7
                action = idx - 7
                if action in valid_moves:
                    is_valid = True
                    if rect.collidepoint(mouse_pos):
                        base_color = (70, 80, 70) # Hafif aydınlanma
                        border_color = COLORS['HUMAN_ACCENT']
            
            # Son AI hamlesi vurgusu
            if self.last_ai_move == idx and not is_human_turn:
                 border_color = COLORS['HIGHLIGHT']
            
            pygame.draw.circle(self.screen, base_color, rect.center, 45)
            pygame.draw.circle(self.screen, border_color, rect.center, 45, width=3)
            
            # Taş Sayısı
            count = self.game.board[idx]
            txt_color = COLORS['TEXT']
            if count == 0: txt_color = (100,100,100) # Boşsa sönük yaz
            
            txt = self.font_med.render(str(count), True, txt_color)
            txt_rect = txt.get_rect(center=rect.center)
            self.screen.blit(txt, txt_rect)

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            # Oyun Bitti Kontrolü
            if self.game.game_over:
                self.message = f"OYUN BİTTİ! Kazanan: {'SEN' if self.game.winner == 2 else 'ALPHAZERO'}"
                self.draw()
                time.sleep(3) # 3 Saniye bekle
                running = False
                continue

            # Olayları işle
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                # --- İNSAN HAMLESİ (MOUSE) ---
                if self.game.current_player == 2 and event.type == pygame.MOUSEBUTTONDOWN:
                    mouse_pos = pygame.mouse.get_pos()
                    valid_moves = self.game.get_valid_moves()
                    
                    for idx in range(7, 13):
                        if self.pits[idx].collidepoint(mouse_pos):
                            action = idx - 7
                            if action in valid_moves:
                                self.game.step(action)
                                self.message = "Sen oynadın. AlphaZero düşünüyor..."
                                self.ai_confidence = 0 # Sıfırla
            
            self.draw()
            self.clock.tick(30)

            # --- AI HAMLESİ ---
            if self.game.current_player == 1 and not self.game.game_over:
                # Ekrana "Düşünüyor" yazsın diye draw çağırıp biraz bekletiyoruz
                pygame.event.pump()
                
                if self.mcts:
                    # MCTS Hesaplaması
                    probs = self.mcts.search(self.game)
                    action = np.argmax(probs)
                    self.ai_confidence = probs[action] * 100
                else:
                    action = np.random.choice(self.game.get_valid_moves())
                    self.ai_confidence = 50.0

                time.sleep(0.5) # İnsani gecikme
                self.game.step(action)
                self.last_ai_move = action # Vurgulamak için kaydet
                self.message = f"AlphaZero {action} kuyusunu oynadı."

        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    gui = MangalaGUI()
    gui.run()