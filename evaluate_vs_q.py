import random

import board_q as q
from dqn_agent import DQNAgent


def choose_q_action(board):
    """Q-learning AIの行動選択"""

    state = q.get_state(board)
    legal_moves = q.get_legal_moves(board, 1)

    q_values = q.q_table.get(state, {})

    max_q = max(
        q_values.get(action, 0.0)
        for action in legal_moves
    )

    best_actions = [
        action
        for action in legal_moves
        if q_values.get(action, 0.0) == max_q
    ]

    return random.choice(best_actions)


def play_game(agent, dqn_player):
    """
    1試合実行する。

    dqn_player:
        1  = DQNが黒
       -1  = DQNが白
    """

    board = q.create_board()
    current_player = 1

    while not q.is_game_over(board):

        legal_moves = q.get_legal_moves(
            board,
            current_player
        )

        # 合法手がなければパス
        if not legal_moves:
            current_player *= -1
            continue

        # AI自身の視点に盤面を変換する
        # 自分の石を1、相手の石を-1に統一
        if current_player == 1:
            perspective_board = board.copy()
        else:
            perspective_board = -board.copy()

        if current_player == dqn_player:
            # DQNの行動選択
            action = agent.select_action(
                perspective_board,
                legal_moves
            )
        else:
            # Q-learningの行動選択
            action = choose_q_action(
                perspective_board
            )

        row, col = action

        # 実際の盤面に石を置く
        q.place_stone(
            board,
            row,
            col,
            current_player
        )

        current_player *= -1

    # 勝敗判定
    result = q.get_result(board)

    if result == dqn_player:
        return "win"
    elif result == 0:
        return "draw"
    else:
        return "lose"


def evaluate_vs_q(games=100):

    # Qテーブル読み込み
    q.q_table = q.load_q_table("q_table.pkl")

    # DQNモデル読み込み
    agent = DQNAgent()
    agent.load_model("models/dqn_othello.pth")

    # 評価時はランダム行動を無効化
    agent.epsilon = 0.0

    results = {
        "win": 0,
        "draw": 0,
        "lose": 0
    }

    for game in range(games):

        # 前半はDQNが黒、後半は白
        dqn_player = 1 if game < games // 2 else -1

        result = play_game(
            agent,
            dqn_player
        )

        results[result] += 1

        color = "黒" if dqn_player == 1 else "白"

        print(
            f"Game {game + 1}/{games}: "
            f"DQN={color}, 結果={result}"
        )

    win_rate = results["win"] / games * 100
    draw_rate = results["draw"] / games * 100
    lose_rate = results["lose"] / games * 100

    print("\n===== DQN vs Q-learning =====")
    print(f"対戦数    : {games}")
    print(f"DQN勝利   : {results['win']}")
    print(f"引き分け  : {results['draw']}")
    print(f"DQN敗北   : {results['lose']}")
    print(f"勝率      : {win_rate:.2f}%")
    print(f"引き分け率: {draw_rate:.2f}%")
    print(f"敗北率    : {lose_rate:.2f}%")


if __name__ == "__main__":
    evaluate_vs_q(games=100)
