import numpy as np

class MangalaOyunu:
    def __init__(self):
        # Tahtayı başlatıyoruz. 
        # 14 tane '0' olan bir liste yapıyoruz başta.
        self.board = [0] * 14  
        
        # Sonra her kuyuya 4 taş koyuyoruz.
        # Hazinelere (6. ve 13. indeks) taş koymuyoruz.
        for i in range(14):
            if i != 6 and i != 13: # Eğer hazine değilse
                self.board[i] = 4

    def tahtayi_ciz(self):
        # Bu fonksiyon sadece biz ekranda ne olup bittiğini görelim diye.
        
        # Rakibin kuyularını (7-12) ters çevirip göstermeliyiz ki
        # gerçek tahtadaki gibi karşımızda dursunlar.
        print("       ".ljust(25), self.board[12], self.board[11], self.board[10], self.board[9], self.board[8], self.board[7])
        print("P2 (Rakip) [13]-->", self.board[13], "                    ", self.board[6], "<-- [6] P1 (Sen)")
        print("       ".ljust(25), self.board[0], self.board[1], self.board[2], self.board[3], self.board[4], self.board[5])
        print("-" * 50)

    def hamle_yap(self, kuyu_indexi, oyuncu):
        # --- KONTROLLER ---
        # Önceki kontroller aynen duruyor (Sıra kimde, kuyu boş mu vb.)
        if oyuncu == 1 and not (0 <= kuyu_indexi <= 5): return False
        if oyuncu == 2 and not (7 <= kuyu_indexi <= 12): return False
        if self.board[kuyu_indexi] == 0: return False

        # --- ADIM 1: TAŞLARI ELİMİZE ALMA (SENİN MANTIĞIN) ---
        tas_sayisi = self.board[kuyu_indexi]
        elimdeki_tas = 0
        
        if tas_sayisi == 1:
            self.board[kuyu_indexi] = 0  # Tek taş varsa al, kuyu boşalır.
            elimdeki_tas = 1
        else:
            self.board[kuyu_indexi] = 1  # Çok taş varsa, 1 tanesi evde kalır.
            elimdeki_tas = tas_sayisi - 1 # Kalanı elimize alırız.

        # --- ADIM 2: DAĞITMA ---
        su_anki_konum = kuyu_indexi
        
        while elimdeki_tas > 0:
            # Bir sağa kay
            su_anki_konum = (su_anki_konum + 1) % 14
            
            # Rakip hazineye (P1 için 13, P2 için 6) taş konmaz, atla.
            if oyuncu == 1 and su_anki_konum == 13: continue
            if oyuncu == 2 and su_anki_konum == 6: continue
            
            # Taşı bırak
            self.board[su_anki_konum] += 1
            elimdeki_tas -= 1
        
        # --- ADIM 3: KURALLAR (SON TAŞ NEREYE GELDİ?) ---
        # Son taşın düştüğü yer 'su_anki_konum' değişkeninde tutuluyor.
        
        tekrar_oynama_hakki = False # Varsayılan olarak sıra geçer
        
        # KURAL A: Son taş HAZİNEYE gelirse tekrar oyna.
        if oyuncu == 1 and su_anki_konum == 6:
            tekrar_oynama_hakki = True
            print("Son taş hazineye geldi! P1 tekrar oynar.")
            
        elif oyuncu == 2 and su_anki_konum == 13:
            tekrar_oynama_hakki = True
            print("Son taş hazineye geldi! P2 tekrar oynar.")

        # KURAL B: ÇİFT YAPMA KURALI (Rakip kuyuyu çift yaparsa hepsini al)
        # P1 oynuyorsa ve son taş P2 bölgesine (7-12) geldiyse
        elif oyuncu == 1 and (7 <= su_anki_konum <= 12):
            # Eğer son taşla birlikte orası ÇİFT sayı olduysa (2, 4, 6...)
            if self.board[su_anki_konum] % 2 == 0:
                kazanc = self.board[su_anki_konum]
                self.board[su_anki_konum] = 0 # Rakibi boşalt
                self.board[6] += kazanc       # Hazineye at
                print(f"P1 Çift Yaptı! {kazanc} taş kazandı.")

        # P2 oynuyorsa ve son taş P1 bölgesine (0-5) geldiyse
        elif oyuncu == 2 and (0 <= su_anki_konum <= 5):
            if self.board[su_anki_konum] % 2 == 0:
                kazanc = self.board[su_anki_konum]
                self.board[su_anki_konum] = 0
                self.board[13] += kazanc
                print(f"P2 Çift Yaptı! {kazanc} taş kazandı.")

        # KURAL C: BOŞ KUYU KURALI (Son taş kendi boş kuyuna gelirse)
        # Bu kural biraz karmaşıktır: Kendi boş kuyuna denk getirirsen,
        # hem o tek taşı hem de tam karşısındaki rakip kuyuyu alırsın.
        else:
            # P1 oynuyor, kendi bölgesi (0-5) ve taş sayısı 1 (yani boştu, şimdi 1 oldu)
            if oyuncu == 1 and (0 <= su_anki_konum <= 5) and self.board[su_anki_konum] == 1:
                # Karşı kuyunun indeksini bulma formülü: 12 - index
                karsi_kuyu = 12 - su_anki_konum 
                if self.board[karsi_kuyu] > 0: # Karşıda taş varsa
                    toplam_kazanc = self.board[su_anki_konum] + self.board[karsi_kuyu]
                    self.board[su_anki_konum] = 0
                    self.board[karsi_kuyu] = 0
                    self.board[6] += toplam_kazanc
                    print(f"P1 Boş Kuyu Avı Yaptı! {toplam_kazanc} taş kazandı.")

            # P2 için aynısı
            elif oyuncu == 2 and (7 <= su_anki_konum <= 12) and self.board[su_anki_konum] == 1:
                karsi_kuyu = 12 - su_anki_konum
                if self.board[karsi_kuyu] > 0:
                    toplam_kazanc = self.board[su_anki_konum] + self.board[karsi_kuyu]
                    self.board[su_anki_konum] = 0
                    self.board[karsi_kuyu] = 0
                    self.board[13] += toplam_kazanc
                    print(f"P2 Boş Kuyu Avı Yaptı! {toplam_kazanc} taş kazandı.")

        self.tahtayi_ciz()
        
        # Sonraki adım için bilgileri dön
        return True, tekrar_oynama_hakki

    def oyun_bitti_mi(self):
        # Python'da dilimleme (slicing) ile toplam alalım
        # self.board[0:6] -> 0,1,2,3,4,5. elemanları alır
        p1_bölgesi_toplam = sum(self.board[0:6])
        p2_bölgesi_toplam = sum(self.board[7:13])
        
        oyun_bitti = False
        
        # DURUM 1: P1'in taşları bitti
        if p1_bölgesi_toplam == 0:
            print("OYUN BİTTİ! P1 tarafı boşaldı.")
            # Kural: P1, P2'nin kalan taşlarını (p2_bölgesi_toplam) da alır.
            self.board[6] += p2_bölgesi_toplam
            
            # P2'nin kuyularını sıfırla (görsel temizlik)
            for i in range(7, 13):
                self.board[i] = 0
            oyun_bitti = True
            
        # DURUM 2: P2'nin taşları bitti
        elif p2_bölgesi_toplam == 0:
            print("OYUN BİTTİ! P2 tarafı boşaldı.")
            # Kural: P2, P1'in kalan taşlarını da alır.
            self.board[13] += p1_bölgesi_toplam
            
            # P1'in kuyularını sıfırla
            for i in range(0, 6):
                self.board[i] = 0
            oyun_bitti = True
            
        return oyun_bitti
    
    def step(self, action):
        # action: Yapay zekanın seçtiği kuyu (0-5 arası)
        
        # 1. Hamleyi Yapmaya Çalış
        # self.turn -> 0 ise P1, 1 ise P2 demek olsun.
        gecerli_mi, tekrar_oyna = self.hamle_yap(action, oyuncu=1) # Şimdilik sadece P1 (Ajan) oynuyor gibi yazalım
        
        if not gecerli_mi:
            # GEÇERSİZ HAMLE CEZASI
            # AI boş kuyuya tıklarsa veya saçmalarsa büyük ceza verip oyunu bitirmeliyiz
            # yoksa sonsuz döngüye girer.
            return np.array(self.board), -10, False, False, {"hata": "Gecersiz Hamle"}

        # 2. Oyun Bitti mi Kontrolü
        terminated = self.oyun_bitti_mi()
        
        # 3. Ödül Hesaplama (Reward Engineering)
        reward = 0
        
        if terminated:
            # Oyun bittiyse kim kazandı?
            p1_skor = self.board[6]
            p2_skor = self.board[13]
            
            if p1_skor > p2_skor:
                reward = 100 # KAZANDIN!
            elif p1_skor < p2_skor:
                reward = -100 # KAYBETTİN
            else:
                reward = 0 # BERABERE
        else:
            # Oyun bitmediyse ara ödüller (Shaping)
            # Hazine farkını ödül olarak verelim
            reward = (self.board[6] - self.board[13]) * 0.1 

        return np.array(self.board), reward, terminated, False, {}
    

    # HIZLI BİR OYUN SİMÜLASYONU
oyun = MangalaOyunu()
oyun.tahtayi_ciz()

print("--- Rastgele Oyun Başlıyor ---")
import random

sira = 1 # Önce P1 başlasın
oyun_devam = True

while oyun_devam:
    print(f"\nSıra Oyuncu {sira}'de...")
    
    # Basit bir Yapay Zeka (Rastgele tuşa basan maymun)
    # Sadece dolu kuyuları seçsin
    secenekler = []
    if sira == 1:
        secenekler = [i for i in range(0, 6) if oyun.board[i] > 0]
    else:
        secenekler = [i for i in range(7, 13) if oyun.board[i] > 0]
    
    if not secenekler: # Yapacak hamle kalmadıysa (Aslında oyun bitmiş olmalı)
        break
        
    secilen_kuyu = random.choice(secenekler)
    print(f"Oyuncu {sira} seçtiği kuyu: {secilen_kuyu}")
    
    basarili, tekrar_oyna = oyun.hamle_yap(secilen_kuyu, sira)
    
    # Oyun bitti mi kontrolü
    if oyun.oyun_bitti_mi():
        oyun.tahtayi_ciz()
        print(f"SKORLAR -> P1: {oyun.board[6]} | P2: {oyun.board[13]}")
        break
    
    # Sıra değişimi (Eğer tekrar oynama hakkı yoksa)
    if not tekrar_oyna:
        sira = 2 if sira == 1 else 1

    # Tahtayı göster (Çok hızlı akmaması için input koyabilirsin)
    # oyun.tahtayi_ciz()