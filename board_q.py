import numpy as np
import random
import pickle


# ========================================
# 1. 基本設定
# ========================================

BOARD_SIZE = 6

DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Qテーブル
# {state: {action: Q値}}
q_table = {}


# ========================================
# 2. 盤面の初期化
# ========================================

def create_board():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=int)

    board[2, 2] = -1
    board[2, 3] = 1
    board[3, 2] = 1
    board[3, 3] = -1

    return board


# ========================================
# 3. 石を置いたときに反転する石を取得
# ========================================

def get_flips(board, row, col, player):

    if board[row, col] != 0:
        return []

    flips = []

    for dr, dc in DIRECTIONS:

        r = row + dr
        c = col + dc

        direction_flips = []

        while (
            0 <= r < BOARD_SIZE
            and 0 <= c < BOARD_SIZE
        ):

            if board[r, c] == -player:
                direction_flips.append((r, c))

            elif board[r, c] == player:

                if direction_flips:
                    flips.extend(direction_flips)

                break

            else:
                break

            r += dr
            c += dc

    return flips


# ========================================
# 4. 合法手の取得
# ========================================

def get_legal_moves(board, player):

    legal_moves = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):

            flips = get_flips(
                board, row, col, player
            )

            if flips:
                legal_moves.append((row, col))

    return legal_moves


# ========================================
# 5. 石を置く
# ========================================

def place_stone(board, row, col, player):

    flips = get_flips(
        board, row, col, player
    )

    if not flips:
        return False

    board[row, col] = player

    for r, c in flips:
        board[r, c] = player

    return True


# ========================================
# 6. ゲーム終了判定
# ========================================

def is_game_over(board):

    black_moves = get_legal_moves(board, 1)
    white_moves = get_legal_moves(board, -1)

    return not black_moves and not white_moves


# ========================================
# 7. 勝敗判定
# ========================================

def get_result(board):

    black_count = np.sum(board == 1)
    white_count = np.sum(board == -1)

    if black_count > white_count:
        return 1

    elif white_count > black_count:
        return -1

    else:
        return 0


# ========================================
# 8. 報酬の計算
# ========================================

def calculate_reward(board):

    result = get_result(board)

    if result == 1:
        return 1.0

    elif result == -1:
        return -1.0

    else:
        return 0.0


# ========================================
# 9. 状態の取得
# ========================================

def get_state(board):

    return tuple(board.flatten())


# ========================================
# 10. Q値の取得
# ========================================

def get_q_values(state, legal_moves):

    if state not in q_table:

        q_table[state] = {
            action: 0.0
            for action in legal_moves
        }

    return q_table[state]


# ========================================
# 11. ε-greedy法による行動選択
# ========================================

def choose_action(state, legal_moves, epsilon):

    q_values = get_q_values(
        state, legal_moves
    )

    # 探索
    if random.random() < epsilon:
        return random.choice(legal_moves)

    # 活用
    max_q = max(q_values.values())

    best_actions = [
        action
        for action, q_value in q_values.items()
        if q_value == max_q
    ]

    return random.choice(best_actions)


# ========================================
# 12. Q学習の更新
# ========================================

def update_q_value(
    state,
    action,
    reward,
    next_state,
    next_legal_moves,
    alpha,
    gamma,
    done
):

    current_q = q_table[state][action]

    if done or not next_legal_moves:
        max_next_q = 0.0

    else:
        next_q_values = get_q_values(
            next_state,
            next_legal_moves
        )

        max_next_q = max(next_q_values.values())

    new_q = current_q + alpha * (
        reward + gamma * max_next_q - current_q
    )

    q_table[state][action] = new_q


# ========================================
# 13. 黒の行動後、次の黒の手番まで進める
# ========================================

def advance_to_black_turn(board):

    while not is_game_over(board):

        # 白の手番
        white_moves = get_legal_moves(board, -1)

        if white_moves:

            row, col = random.choice(white_moves)

            place_stone(
                board, row, col, -1
            )

        # 黒が次に置けるか確認
        black_moves = get_legal_moves(board, 1)

        if black_moves:
            break

    return board


# ========================================
# 14. 1ゲーム分の学習
# ========================================

def play_episode(alpha, gamma, epsilon):

    board = create_board()

    while not is_game_over(board):

        # 黒の合法手
        legal_moves = get_legal_moves(board, 1)

        # 黒がパスする場合
        if not legal_moves:

            board = advance_to_black_turn(board)

            continue

        # 現在の状態
        state = get_state(board)

        # 行動選択
        action = choose_action(
            state,
            legal_moves,
            epsilon
        )

        row, col = action

        # 黒が石を置く
        place_stone(
            board, row, col, 1
        )

        # 白の行動後、次の黒の手番まで進める
        board = advance_to_black_turn(board)

        # ゲーム終了判定
        done = is_game_over(board)

        # 次の状態
        next_state = get_state(board)

        # 次の合法手
        next_legal_moves = get_legal_moves(board, 1)

        # 終了時のみ報酬を与える
        reward = (
            calculate_reward(board)
            if done
            else 0.0
        )

        # Q値の更新
        update_q_value(
            state,
            action,
            reward,
            next_state,
            next_legal_moves,
            alpha,
            gamma,
            done
        )

    return calculate_reward(board)


# ========================================
# 15. 学習処理
# ========================================

def train(
    episodes=1000,
    alpha=0.1,
    gamma=0.9,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.995
):

    results = {
        "win": 0,
        "lose": 0,
        "draw": 0
    }

    history = []

    for episode in range(episodes):

        reward = play_episode(
            alpha,
            gamma,
            epsilon
        )

        if reward == 1:
            results["win"] += 1

        elif reward == -1:
            results["lose"] += 1

        else:
            results["draw"] += 1

        history.append(reward)

        # εを少しずつ減らす
        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

    return results, history


# ========================================
# 16. 学習済みAIの対戦
# ========================================

def play_evaluation_game():

    board = create_board()

    while not is_game_over(board):

        # 黒（AI）
        black_moves = get_legal_moves(board, 1)

        if black_moves:

            state = get_state(board)

            q_values = q_table.get(state, {})

            max_q = max(
                q_values.get(action, 0.0)
                for action in black_moves
            )

            best_actions = [
                action
                for action in black_moves
                if q_values.get(action, 0.0) == max_q
            ]

            action = random.choice(best_actions)

            row, col = action

            place_stone(
                board, row, col, 1
            )

        # 白（ランダム）
        white_moves = get_legal_moves(board, -1)

        if white_moves:

            row, col = random.choice(white_moves)

            place_stone(
                board, row, col, -1
            )

    return calculate_reward(board)


# ========================================
# 17. 評価処理
# ========================================

def evaluate(games=100):

    results = {
        "win": 0,
        "lose": 0,
        "draw": 0
    }

    for _ in range(games):

        reward = play_evaluation_game()

        if reward == 1:
            results["win"] += 1

        elif reward == -1:
            results["lose"] += 1

        else:
            results["draw"] += 1

    win_rate = results["win"] / games * 100

    return results, win_rate


# ========================================
# 18. Qテーブルの保存
# ========================================

def save_q_table(filename="model/q_table.pkl"):

    with open(filename, "wb") as f:
        pickle.dump(q_table, f)


# ========================================
# 19. Qテーブルの読み込み
# ========================================

def load_q_table(filename="model/q_table.pkl"):

    with open(filename, "rb") as f:
        return pickle.load(f)


# ========================================
# 20. 直接実行した場合のみ学習する
# ========================================

if __name__ == "__main__":

    results, history = train(
        episodes=3000,
        alpha=0.15,
        gamma=0.8,
        epsilon=0.4
    )

    print("学習結果:", results)

    save_q_table()

    evaluation_results, win_rate = evaluate(
        games=200
    )

    print("評価結果:", evaluation_results)
    print(f"勝率: {win_rate:.2f}%")
