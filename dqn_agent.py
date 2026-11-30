import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dqn_model import DQN
from replay_buffer import ReplayBuffer


class DQNAgent:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Online Network
        self.online_net = DQN().to(self.device)

        # Target Network
        self.target_net = DQN().to(self.device)

        self.target_net.load_state_dict(
            self.online_net.state_dict()
        )

        self.target_net.eval()

        # 最適化アルゴリズム
        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=0.001
        )

        # 損失関数
        self.criterion = nn.SmoothL1Loss()

        # Replay Buffer
        self.memory = ReplayBuffer(
            capacity=10000
        )

        # 学習パラメータ
        self.gamma = 0.99
        self.batch_size = 64

        # ε-greedy
        self.epsilon = 0.8
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.795

    # 行動選択
    def select_action(self, board, legal_moves):

        if not legal_moves:
            return None

        # 探索：ランダムな合法手を選択
        if random.random() < self.epsilon:
            return random.choice(legal_moves)

        # 盤面をTensorに変換
        state = torch.tensor(
            board.flatten(),
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        # Q値を予測
        with torch.no_grad():

            q_values = self.online_net(state)[0]

        # 座標を行動番号に変換
        legal_actions = [
            row * 6 + col
            for row, col in legal_moves
        ]

        # 合法手のQ値だけ取得
        legal_q_values = q_values[legal_actions]

        # 最大Q値を取得
        max_q = legal_q_values.max()

        # 最大値が同じ場合はランダムに選択
        best_indices = torch.where(
            legal_q_values == max_q
        )[0].tolist()

        best_index = random.choice(best_indices)

        return legal_moves[best_index]

    # 経験を保存
    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_legal_moves
    ):

        self.memory.add(
            state,
            action,
            reward,
            next_state,
            done,
            next_legal_moves
        )

    # εを減衰
    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # 学習処理
    def train_step(self):

        # 経験が足りない場合は学習しない
        if len(self.memory) < self.batch_size:
            return None

        # ミニバッチを取得
        batch = self.memory.sample(
            self.batch_size
        )

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            next_legal_moves
        ) = zip(*batch)

        # Tensorに変換
        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        ).view(self.batch_size, 36)

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        ).view(self.batch_size, 36)

        # 座標を行動番号に変換
        actions = torch.tensor(
            [
                row * 6 + col
                for row, col in actions
            ],
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.bool,
            device=self.device
        )

        # Online NetworkでQ値を予測
        q_values = self.online_net(states)

        # 選択した行動のQ値を取得
        predicted_q = q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Target Networkで目標Q値を計算
        with torch.no_grad():

            next_q_values = self.target_net(
                next_states
            )

            target_q = rewards.clone()

            for i in range(self.batch_size):

                # 終了状態なら報酬のみ
                if dones[i].item():
                    continue

                # 次の合法手
                legal_actions = [
                    row * 6 + col
                    for row, col in next_legal_moves[i]
                ]

                if not legal_actions:
                    continue

                # 合法手に対応するQ値だけ取得
                legal_q_values = next_q_values[
                    i, legal_actions
                ]

                max_next_q = legal_q_values.max()

                target_q[i] += (
                    self.gamma * max_next_q
                )

        # 損失計算
        loss = self.criterion(
            predicted_q,
            target_q
        )

        # 勾配を初期化
        self.optimizer.zero_grad()

        # 誤差逆伝播
        loss.backward()

        # 勾配のクリッピング
        torch.nn.utils.clip_grad_norm_(
            self.online_net.parameters(),
            max_norm=10.0
        )

        # 重みを更新
        self.optimizer.step()

        return loss.item()

    # Target Networkを更新
    def update_target_network(self):

        self.target_net.load_state_dict(
            self.online_net.state_dict()
        )

    # 学習済みモデルを保存
    def save_model(self, path):

        torch.save(
            self.online_net.state_dict(),
            path
        )

    # 学習済みモデルを読み込む
    def load_model(self, path):

        state_dict = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.online_net.load_state_dict(state_dict)

        self.update_target_network()