# 🧠 Mangala AI: AlphaZero (Transformer) vs. PPO

![Mangala AI Screenshot](screenshot.png)

> **"Can a newborn AI, capable of thinking (Search), beat a veteran AI that relies on intuition (Policy)?"**

This project explores Reinforcement Learning by applying it to the traditional Turkish strategy game, **Mangala (Mancala)**. It implements and compares two distinct AI architectures:
1.  **Monster PPO:** A standard Proximal Policy Optimization agent trained for millions of steps.
2.  **AlphaZero (Custom):** A recreation of DeepMind's AlphaZero algorithm, implemented from scratch using **MCTS** and a **Transformer** neural network.

## 🏆 The Arena Results

After training the AlphaZero model from scratch (self-play), it was pitted against the fully trained PPO model. Despite having significantly less training data, AlphaZero's ability to "think ahead" (MCTS) allowed it to dominate.

| Agent A | Agent B | Result | Score (A-B) |
| :--- | :--- | :--- | :--- |
| **AlphaZero** | PPO (Monster) | **WIN** | **32 - 16** |
| PPO (Monster) | **AlphaZero** | LOSS | 21 - 27 |
| **AlphaZero** | PPO (Monster) | **WIN** | **33 - 15** |
| ... | ... | ... | ... |

**Final Tournament Score:**
* **AlphaZero Wins:** 6
* **PPO Wins:** 3
* **Draws:** 1

## 🚀 Features

* **AlphaZero from Scratch:** Complete implementation of Monte Carlo Tree Search (MCTS) coupled with a Deep Neural Network.
* **Transformer Architecture:** Instead of standard ResNets (used in Chess/Go), this project uses a Transformer Encoder to process the board state as a sequence.
* **Multiprocessing Trainer:** Custom training loop that utilizes all CPU cores for self-play data generation and the GPU for model training (`trainer_pro.py`).
* **Modern GUI:** A cyberpunk-themed Pygame interface to play against the AI, featuring real-time confidence metrics and move visualization.
* **Arena Mode:** A script to simulate tournaments between different model versions.

## 🛠️ Technologies & Architecture

### V1: PPO Baseline
* **Library:** Stable-Baselines3
* **Approach:** Model-free RL using `MlpPolicy`.
* **Strategy:** Learns heuristics based on board states but lacks lookahead capabilities.

### V2: AlphaZero (The Core)
* **Library:** PyTorch
* **Algorithm:** MCTS (Monte Carlo Tree Search) for policy improvement + PUCT formula for node selection.
* **Network:** 
  * *Input:* 14 board pits.
  * *Backbone:* Transformer Encoder (Self-Attention to understand pit relationships).
  * *Heads:* Dual-head output (Policy Head for move probabilities, Value Head for win/loss estimation).
* **Hardware:** Optimized for RTX 3060 (CUDA) with CPU multiprocessing support.

## 📂 Project Structure

```bash
├── v1_ppo_baseline/
│   └── mangala_monster_final.zip
├── v2_alphazero/
│   ├── game.py
│   ├── mcts.py
│   ├── model.py
│   ├── trainer_pro.py
│   ├── arena.py
│   ├── gui.py
│   └── best_model.pth
├── requirements.txt
└── README.md
```

## 💻 How to Run

```bash
git clone https://github.com/YOUR_USERNAME/mangala-ai-rl.git
cd mangala-ai-rl
pip install -r requirements.txt
cd v2_alphazero
python gui.py
```

## 📜 License
MIT License.
