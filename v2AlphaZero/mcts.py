import math
import numpy as np

class MCTSNode:
    def __init__(self, game, parent=None, action_taken=None, prior=0):
        self.game = game
        self.parent = parent
        self.action_taken = action_taken
        
        self.children = {} # {action: Node}
        self.visit_count = 0 
        self.value_sum = 0   
        self.prior = prior   
        
    def is_expanded(self):
        return len(self.children) > 0

    def value(self):
        # Ortalama değer (Q-Value)
        if self.visit_count == 0: return 0
        return self.value_sum / self.visit_count

    def select(self, c_puct=1.0):
        """En iyi çocuğu seç (PUCT Formülü)"""
        best_child = None
        best_ucb = -float('inf')

        for action, child in self.children.items():
            # AlphaZero Formülü: Q + U
            u = c_puct * child.prior * math.sqrt(self.visit_count) / (1 + child.visit_count)
            
            # Kritik Nokta: Eğer sıra değiştiyse (Rakip oynuyorsa) değeri ters çevir
            # Çünkü rakip için "İyi" olan bizim için "Kötü"dür.
            q_value = -child.value() 
            
            ucb_score = q_value + u 

            if ucb_score > best_ucb:
                best_ucb = ucb_score
                best_child = child
                
        return best_child

    def expand(self, policy):
        """Olası hamleleri ağaca ekle"""
        valid_moves = self.game.get_valid_moves()
        
        for action in valid_moves:
            # Policy'den o hamlenin olasılığını al, yoksa 0
            prob = policy[action] if action < len(policy) else 0
            
            # Yeni bir oyun durumu (Node) yarat
            next_game_state = self.game.clone()
            next_game_state.step(action)
            
            # Çocuğu listeye ekle
            self.children[action] = MCTSNode(next_game_state, parent=self, action_taken=action, prior=prob)

    def backpropagate(self, value):
        """Sonucu yukarı taşı"""
        self.visit_count += 1
        self.value_sum += value
        if self.parent:
            # Bir üst kata çıkarken değeri ters çevir (Minimax mantığı)
            self.parent.backpropagate(-value)

class MCTS:
    def __init__(self, model, num_simulations=50):
        self.model = model
        self.num_simulations = num_simulations 

    def search(self, game):
        # Kök düğümü oluştur
        root = MCTSNode(game)
        
        # 1. Sinir Ağı ile Kökü Genişlet (İlk Tahmin)
        # Modelden tahmin al: policy (hamle olasılıkları), value (kazanma şansı)
        state = game.get_state()
        policy, _ = self.model.predict(state) 
        root.expand(policy) 

        # 2. Simülasyon Döngüsü (Geleceği Düşünme)
        for _ in range(self.num_simulations):
            node = root
            
            # A) SEÇME (Selection): Yaprağa kadar in
            while node.is_expanded():
                node = node.select()
            
            # B) DEĞERLENDİRME & GENİŞLETME
            # Oyun bitti mi?
            value, is_terminal = node.game.get_result(node.game.current_player)
            
            # Değer, o anki oyuncunun bakış açısına göre olmalı
            # get_result bize (Kazandı: 1, Kaybetti: -1) dönüyor.
            
            if not is_terminal:
                # Bitmediyse Sinir Ağına sor
                policy, v = self.model.predict(node.game.get_state())
                node.expand(policy)
                value = v # Modelin tahmini değeri (-1 ile 1 arası)
            
            # C) GERİ YAYILIM (Backpropagation)
            node.backpropagate(value)

        # 3. Sonuç: Ziyaret sayılarına göre hareket et
        action_probs = np.zeros(6) 
        for action, child in root.children.items():
            action_probs[action] = child.visit_count
            
        # Olasılıkları normalize et
        sum_visits = np.sum(action_probs)
        if sum_visits > 0:
            action_probs /= sum_visits
        else:
            # Çok nadir durumda (hepsi geçersizse) eşit dağıt
            action_probs[:] = 1.0 / 6
            
        return action_probs