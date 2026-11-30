import random

def select_action(q_values, epsilon):
    # 探索
    if random.random() < epsilon:
        return random.choice(list(q_values.keys()))

    # 活用
    return max(q_values, key=q_values.get)


current_q = 0.5
reward = 0
max_next_q = 0.8

# 学習パラメータ
alpha = 0.1
gamma = 0.9
epsilon = 0.2

q_table = {
    "state": {
        "A": 0.0,
        "B": 0.0,
        "C": 0.0
    }
}

def update_q_update(
        current_q,
        reward,
        max_next_q,
        alpha,
        gamma
        ):
    new_q = current_q + alpha * (
        reward + gamma * max_next_q - current_q
    )

    return new_q

def environment(action):
    rewards = {
        "A": 0,
        "B": 1,
        "C": 5
    }

    reward = rewards[action]

    next_state = "state"

    return next_state, reward


episodes = 1000

for episode in range(episodes):
    state = "state"

    q_values = q_table[state]

    action = select_action(q_values, epsilon)

    next_state, reward = environment(action)

    max_next_q = max(q_table[next_state].values())

    current_q = q_table[state][action]

    q_table[state][action] = update_q_update(
        current_q,
        reward,
        max_next_q,
        alpha,
        gamma
    )

print(q_table)