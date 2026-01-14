import gymnasium as gym
import numpy as np
from gymnasium import spaces
import random
from stable_baselines3 import PPO
import os
import torch

# =============================================================================
# 1. YARDIMCI FONKSİYONLAR
# =============================================================================

def tahtayi_ters_cevir(board):
    """
    Tahtayı rakibin (P2) bakış açısına göre ters çevirir.
    Normalde P1 (0-6) oynar. P2 oynayacağı zaman tahtayı çevirip
    ona 'Sanki P1'mişsin gibi' gösteririz.
    """
    # P1 (0-5 + 6) ile P2 (7-12 + 13) yer değiştiriyor
    yeni_board = board[7:13] + [board[13]] + board[0:6] + [board[6]]
    return np.array(yeni_board, dtype=np.float32)

# =============================================================================
# 2. MANGALA GYM ORTAMI (Sınıf)
# =============================================================================

class MangalaEnv(gym.Env):
    def __init__(self):
        super(MangalaEnv, self).__init__()
        # Gözlem: 0.0 ile 1.0 arasında normalize edilmiş değerler
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(14,), dtype=np.float32)
        # Aksiyon: 6 kuyu seçimi
        self.action_space = spaces.Discrete(6)
        
        self.board = [0] * 14
        self.rakip_model = None 

    def rakip_ata(self, model):
        """Eğitilmiş bir modeli rakip (P2) olarak atar."""
        self.rakip_model = model

    def _get_obs(self):
        """Tahtayı 48'e bölerek 0-1 arasına sıkıştırır (Yapay Zeka bunu sever)"""
        return np.array(self.board, dtype=np.float32) / 48.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Tahtayı başlangıç konumuna getir (Her kuyuda 4 taş)
        self.board = [4 if i not in [6, 13] else 0 for i in range(14)]
        return self._get_obs(), {}

    def _hamle_yap(self, kuyu_index, oyuncu):
        """
        Oyun motorunun kalbi. Taşları dağıtır ve kuralları uygular.
        Dönenler: (Gecerli_mi, Tekrar_Oyna_mi)
        """
        # --- KONTROLLER ---
        if self.board[kuyu_index] == 0: 
            return False, False # Boş kuyu oynanamaz
        
        # --- TAŞ ALMA ---
        tas_sayisi = self.board[kuyu_index]
        if tas_sayisi == 1:
            self.board[kuyu_index] = 0
            elimdeki_tas = 1
        else:
            self.board[kuyu_index] = 1
            elimdeki_tas = tas_sayisi - 1

        # --- TAŞ DAĞITMA ---
        pos = kuyu_index
        while elimdeki_tas > 0:
            pos = (pos + 1) % 14
            # P1 rakip hazineye (13), P2 rakip hazineye (6) atmaz
            if oyuncu == 1 and pos == 13: continue 
            if oyuncu == 2 and pos == 6: continue  
            
            self.board[pos] += 1
            elimdeki_tas -= 1
            
        # --- KURALLAR ---
        tekrar_oyna = False
        
        # KURAL A: HAZİNE (Son taş hazineye gelirse tekrar oyna)
        if oyuncu == 1 and pos == 6:
            return True, True
        elif oyuncu == 2 and pos == 13:
            return True, True

        # KURAL B: ÇİFT YAPMA (Rakip bölgeye düşerse ve çift yaparsa al)
        if oyuncu == 1 and (7 <= pos <= 12) and self.board[pos] % 2 == 0:
            kazanc = self.board[pos]
            self.board[pos] = 0
            self.board[6] += kazanc
            
        elif oyuncu == 2 and (0 <= pos <= 5) and self.board[pos] % 2 == 0:
            kazanc = self.board[pos]
            self.board[pos] = 0
            self.board[13] += kazanc

        # KURAL C: BOŞ KUYU (Kendi boş kuyuna düşerse karşılıklı al)
        elif oyuncu == 1 and (0 <= pos <= 5) and self.board[pos] == 1:
            karsi_kuyu_index = 12 - pos
            if self.board[karsi_kuyu_index] > 0: # Karşıda taş varsa
                toplam_kazanc = self.board[pos] + self.board[karsi_kuyu_index]
                self.board[pos] = 0
                self.board[karsi_kuyu_index] = 0
                self.board[6] += toplam_kazanc

        elif oyuncu == 2 and (7 <= pos <= 12) and self.board[pos] == 1:
            karsi_kuyu_index = 12 - pos
            if self.board[karsi_kuyu_index] > 0:
                toplam_kazanc = self.board[pos] + self.board[karsi_kuyu_index]
                self.board[pos] = 0
                self.board[karsi_kuyu_index] = 0
                self.board[13] += toplam_kazanc

        return True, False

    def _oyun_bitti_mi(self):
        """Oyun bitiş kontrolü ve kalan taşları toplama"""
        p1_sum = sum(self.board[0:6])
        p2_sum = sum(self.board[7:13])
        
        if p1_sum == 0:
            self.board[6] += p2_sum # P1 bitirdi, rakibinkileri de alır
            for i in range(7,13): self.board[i] = 0
            return True
        if p2_sum == 0:
            self.board[13] += p1_sum
            for i in range(0,6): self.board[i] = 0
            return True
        return False

    def step(self, action):
        """
        Eğitim sırasındaki tek bir adım.
        """
        # --- 1. BİZİM AJAN (P1) HAMLESİ ---
        if self.board[action] == 0:
            # Geçersiz hamle cezası
            return self._get_obs(), -5.0, False, False, {}

        gecerli, tekrar_oyna = self._hamle_yap(action, oyuncu=1)
        
        # Oyun bitti mi kontrolü
        if self._oyun_bitti_mi():
            reward = 20.0 if self.board[6] > self.board[13] else -20.0
            return self._get_obs(), reward, True, False, {}

        # Tekrar oynama hakkı varsa, turu hemen bitirip ödül veriyoruz
        if tekrar_oyna:
            return self._get_obs(), 2.0, False, False, {}

        # --- 2. RAKİP (P2) HAMLESİ ---
        rakip_oynuyor = True
        while rakip_oynuyor:
            rakip_action = -1
            
            # A) EĞER ZEKİ RAKİP VARSA (SELF-PLAY)
            if self.rakip_model is not None:
                try:
                    # Tahtayı ters çevirip rakibe veriyoruz
                    ters_obs = tahtayi_ters_cevir(self.board)
                    # Normalizasyonu unutmuyoruz!
                    ters_obs = ters_obs / 48.0
                    
                    action_p2, _ = self.rakip_model.predict(ters_obs, deterministic=True)
                    gercek_action = action_p2 + 7
                    
                    if self.board[gercek_action] > 0:
                        rakip_action = gercek_action
                except:
                    pass 
            
            # B) MODEL YOKSA VEYA HATA YAPTIYSA -> RASTGELE
            if rakip_action == -1:
                secenekler = [i for i in range(7, 13) if self.board[i] > 0]
                if not secenekler: break
                rakip_action = random.choice(secenekler)

            # Hamleyi uygula
            _, rakip_tekrar = self._hamle_yap(rakip_action, oyuncu=2)
            
            # Rakip oynarken oyun biterse
            if self._oyun_bitti_mi():
                reward = 20.0 if self.board[6] > self.board[13] else -20.0
                return self._get_obs(), reward, True, False, {}
                
            if not rakip_tekrar:
                rakip_oynuyor = False

        # Tur tamamlandı, ara ödül
        reward = (self.board[6] - self.board[13]) * 0.05
        return self._get_obs(), reward, False, False, {}

    def render(self):
        print(f"Rakip (Üst): {self.board[12:6:-1]} | Hazine: {self.board[13]}")
        print(f"Sen   (Alt): {self.board[0:6]}      | Hazine: {self.board[6]}")


# =============================================================================
# 3. SELF-PLAY EĞİTİM DÖNGÜSÜ (MONSTER AI)
# =============================================================================

# Ortam ve Modeli Başlat
env = MangalaEnv()

# 3 Katmanlı, 256 Nöronlu Büyük Beyin
policy_kwargs = dict(net_arch=[256, 256, 256])

# learning_rate=0.0003: Standart öğrenme hızı
model = PPO("MlpPolicy", env, verbose=0, policy_kwargs=policy_kwargs, learning_rate=0.0003) 

# --- AYARLAR ---
TOPLAM_ADIM = 1000000 
TUR_BASINA_ADIM = 50000
TUR_SAYISI = TOPLAM_ADIM // TUR_BASINA_ADIM

print(f"🚀 MONSTER EĞİTİMİ BAŞLIYOR: Toplam {TUR_SAYISI} Tur.")

en_son_sampiyon = None

for tur in range(1, TUR_SAYISI + 1):
    print(f"\n--- TUR {tur}/{TUR_SAYISI} Başlıyor ---")
    
    # 1. RAKİBİ AYARLA
    if en_son_sampiyon is not None:
        print(f"⚔️  Rakip: Bir önceki versiyon (Gen_{tur-1})")
        env.rakip_ata(en_son_sampiyon)
    else:
        print("🎲 Rakip: Rastgele Bot (Başlangıç)")
    
    # 2. EĞİT
    model.learn(total_timesteps=TUR_BASINA_ADIM, reset_num_timesteps=False)
    
    # 3. KAYDET
    dosya_adi = f"mangala_gen_{tur}"
    model.save(dosya_adi)
    
    # 4. YÜKLE
    en_son_sampiyon = PPO.load(dosya_adi)
    print(f"✅ Tur bitti. Bot güçlendi.")

print("\n🏆 TÜM EĞİTİM BİTTİ! FİNAL CANAVAR HAZIR.")
model.save("mangala_monster_final")


# =============================================================================
# 4. BÜYÜK MAÇ: İNSAN vs MONSTER AI
# =============================================================================

print("\n" + "="*50)
print("🎮  BOSS FIGHT: SEN vs MONSTER AI  🎮")
print("Sen (P2) Üst Taraftasın (Kuyular: 7, 8, 9, 10, 11, 12)")
print("AI  (P1) Alt Tarafta    (Kuyular: 0, 1, 2, 3, 4, 5)")
print("="*50 + "\n")

# Hafızayı temizle ve final modeli yükle
del model, env
model = PPO.load("mangala_monster_final")
env = MangalaEnv()
obs, _ = env.reset()

oyun_devam = True
sira = 1 

env.render() 

while oyun_devam:
    
    if sira == 1:
        # --- YAPAY ZEKA (P1) OYNUYOR ---
        print("\n🤖 Yapay Zeka Düşünüyor...")
        
        # Obs zaten _get_obs() sayesinde normalize geliyor, dokunma
        action, _ = model.predict(obs, deterministic=True)
        
        if env.board[action] == 0:
            print(f"⚠️ AI {action} oynamak istedi ama boştu. Rota yeniden oluşturuluyor...")
            secenekler = [i for i in range(0, 6) if env.board[i] > 0]
            if secenekler:
                action = random.choice(secenekler) # Rastgele geçerli bir tanesini seç
            else:
                # Hiç hamle kalmadıysa oyun zaten bitmiştir
                oyun_devam = False
                break

        # --- ALPHAGO İSTATİSTİK ---
        obs_tensor = torch.as_tensor(obs).to(model.device).unsqueeze(0)
        value = model.policy.predict_values(obs_tensor)[0].item()
        
        # Ödüllerimiz -20 ile +20 arası olduğu için formülü güncelledim
        kazanma_yuzdesi = ((value + 20) / 40) * 100 
        kazanma_yuzdesi = max(0, min(100, kazanma_yuzdesi))

        print(f"📊 AI Güveni: %{kazanma_yuzdesi:.1f} (Skor Tahmini: {value:.2f})")
        if kazanma_yuzdesi > 80: print("💬 AI: 'Bu iş bitti.'")
            
        print(f"🤖 AI {action} numaralı kuyuyu oynadı.")
        
        gecerli, tekrar_oyna = env._hamle_yap(action, oyuncu=1)
        
        if not gecerli:
            print("⚠️ AI Hatalı hamle yaptı, pas geçiyor.")
            sira = 2
            continue

        env.render()
        
        if env._oyun_bitti_mi():
            oyun_devam = False
            break
            
        if tekrar_oyna:
            print("✨ AI son taşı hazineye attı! Tekrar oynuyor.")
        else:
            sira = 2 # Sıra sana

    else:
        # --- İNSAN (P2) OYNUYOR ---
        print("\n👤 SIRA SENDE (7 ile 12 arası kuyu seç)")
        
        try:
            secim = int(input("Hangi kuyu? : "))
        except ValueError:
            print("❌ Lütfen sayı gir!")
            continue

        if not (7 <= secim <= 12):
            print("❌ Sadece kendi bölgeni (7-12) oynayabilirsin!")
            continue
        if env.board[secim] == 0:
            print("❌ O kuyu boş!")
            continue

        gecerli, tekrar_oyna = env._hamle_yap(secim, oyuncu=2)
        env.render()

        if env._oyun_bitti_mi():
            oyun_devam = False
            break
            
        if tekrar_oyna:
            print("✨ Son taşı hazineye attın! Tekrar senin.")
        else:
            sira = 1 # Sıra AI'ya

# --- SONUÇ ---
print("\n🏁 MAÇ SONUCU 🏁")
print(f"Monster AI: {env.board[6]}")
print(f"Sen       : {env.board[13]}")

if env.board[13] > env.board[6]:
    print(f"🏆 TEBRİKLER! {env.board[13] - env.board[6]} farkla kazandın!")
elif env.board[6] > env.board[13]:
    print(f"🤖 KAYBETTİN... AI {env.board[6] - env.board[13]} farkla kazandı.")
else:
    print("🤝 BERABERE!")

