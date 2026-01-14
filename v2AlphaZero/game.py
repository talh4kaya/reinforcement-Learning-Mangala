import numpy as np
import copy

class MangalaGame:
    def __init__(self):
        # 14 Kuyu: 0-5 (P1), 6 (P1 Hazine), 7-12 (P2), 13 (P2 Hazine)
        self.board = [4] * 14
        self.board[6] = 0
        self.board[13] = 0
        self.current_player = 1 # 1: P1, 2: P2
        self.game_over = False
        self.winner = 0 # 0: Yok, 1: P1, 2: P2, 3: Berabere

    def clone(self):
        """Oyunun tam bir kopyasını döndürür (MCTS Simülasyonu için şart)"""
        new_game = MangalaGame()
        new_game.board = list(self.board) # Hızlı kopyalama
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        return new_game

    def get_state(self):
        """Yapay Zeka (Transformer) için tahtayı döndürür"""
        # P2 oynuyorsa tahtayı ters çevirip verelim (Canonical Form)
        # Böylece yapay zeka her zaman "Ben P1'im" diye düşünür.
        if self.current_player == 1:
            return np.array(self.board, dtype=np.float32)
        else:
            # Tahtayı ters çevir (P1 <-> P2 yer değiştir)
            reversed_board = self.board[7:13] + [self.board[13]] + self.board[0:6] + [self.board[6]]
            return np.array(reversed_board, dtype=np.float32)

    def get_valid_moves(self):
        """Geçerli hamlelerin listesini döndürür (0-5 arası indeksler)"""
        if self.game_over: return []
        
        offset = 0 if self.current_player == 1 else 7
        moves = []
        for i in range(6):
            if self.board[offset + i] > 0:
                moves.append(i) # Yapay zeka için hep 0-5 arası döndürürüz
        return moves

    def step(self, action):
        """
        Hamleyi uygular.
        action: 0-5 arası bir sayı (Hangi kuyuyu seçtiği)
        """
        # Gerçek tahta üzerindeki indeksi bul
        offset = 0 if self.current_player == 1 else 7
        kuyu_index = offset + action

        if self.board[kuyu_index] == 0:
            raise ValueError(f"Gecersiz hamle! Kuyu bos. P{self.current_player}, Action: {action}")

        # --- TAŞ ALMA ---
        tas_sayisi = self.board[kuyu_index]
        self.board[kuyu_index] = 0
        
        if tas_sayisi == 1:
            # Tek taş varsa yana koyulur, kuyu boş kalır
            elimdeki_tas = 1
        else:
            # Çok taş varsa 1 tanesi evde kalır
            self.board[kuyu_index] = 1
            elimdeki_tas = tas_sayisi - 1

        # --- DAĞITMA ---
        pos = kuyu_index
        while elimdeki_tas > 0:
            pos = (pos + 1) % 14
            # Rakip hazineye taş atılmaz
            if self.current_player == 1 and pos == 13: continue
            if self.current_player == 2 and pos == 6: continue
            
            self.board[pos] += 1
            elimdeki_tas -= 1

        # --- KURALLAR VE SIRA DEĞİŞİMİ ---
        tekrar_oyna = False

        # 1. Son taş hazineye geldi mi?
        hazine_index = 6 if self.current_player == 1 else 13
        if pos == hazine_index:
            tekrar_oyna = True

        # 2. Çift Yapma Rakip bölge
        rakip_bolge_bas = 7 if self.current_player == 1 else 0
        rakip_bolge_son = 12 if self.current_player == 1 else 5
        
        if rakip_bolge_bas <= pos <= rakip_bolge_son:
            if self.board[pos] % 2 == 0:
                kazanc = self.board[pos]
                self.board[pos] = 0
                self.board[hazine_index] += kazanc

        # 3. Boş Kuyu 
        kendi_bolge_bas = 0 if self.current_player == 1 else 7
        kendi_bolge_son = 5 if self.current_player == 1 else 12
        
        if kendi_bolge_bas <= pos <= kendi_bolge_son:
            if self.board[pos] == 1: 
                karsi_index = 12 - pos
                if self.board[karsi_index] > 0:
                    toplam = self.board[pos] + self.board[karsi_index]
                    self.board[pos] = 0
                    self.board[karsi_index] = 0
                    self.board[hazine_index] += toplam

        # --- OYUN BİTTİ Mİ? ---
        if self.check_game_over():
            self.game_over = True
            # Kazananı belirle
            if self.board[6] > self.board[13]: self.winner = 1
            elif self.board[13] > self.board[6]: self.winner = 2
            else: self.winner = 3 # Berabere
            return # Oyun bitti, sıra değişmez

        # Sıra değişimi
        if not tekrar_oyna:
            self.current_player = 2 if self.current_player == 1 else 1

    def check_game_over(self):
        p1_sum = sum(self.board[0:6])
        p2_sum = sum(self.board[7:13])
        
        if p1_sum == 0:
            self.board[6] += p2_sum
            for i in range(7,13): self.board[i] = 0
            return True
        if p2_sum == 0:
            self.board[13] += p1_sum
            for i in range(0,6): self.board[i] = 0
            return True
        return False
        
    def get_result(self, player_perspective):
        """
        MCTS için oyun sonucunu döndürür.
        player_perspective: Hangi oyuncu için soruyoruz?
        Sonuç: +1 (Kazandı), -1 (Kaybetti), 0 (Devam/Berabere)
        """
        if not self.game_over:
            return 0, False
        
        if self.winner == 3: return 0, True # Berabere
        if self.winner == player_perspective: return 1, True
        return -1, True