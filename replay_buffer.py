import random
from collections import deque


class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    # 経験を保存
    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_legal_moves
    ):

        experience = (
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done,
            list(next_legal_moves)
        )

        self.buffer.append(experience)

    # ランダムに経験を取得
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    # 保存件数を取得
    def __len__(self):
        return len(self.buffer)