import numpy as np

from othello_env import OthelloEnv
from dqn_agent import DQNAgent


def evaluate_dqn(num_games=100):
    # 環境とエージェントを作成
    env = OthelloEnv()
    agent = DQNAgent()

    # 学習済みモデルを読み込む
    agent.load_model("models/dqn_othello.pth")

    # 評価時はランダム行動を無効化
    agent.epsilon = 0.0

    wins = 0
    draws = 0
    losses = 0

    for game in range(num_games):
        state = env.reset()
        done = False

        while not done:
            # 黒（DQN）の合法手を取得
            legal_moves = env.get_legal_moves(
                state,
                env.BLACK
            )

            # DQNが次の行動を選択
            action = agent.select_action(
                state,
                legal_moves
            )

            # 黒が行動し、その後の白（ランダムAI）の行動も進める
            next_state, reward, done, info = env.step(action)

            state = next_state

        # 最終盤面の石数を比較
        black_count = np.count_nonzero(state == env.BLACK)
        white_count = np.count_nonzero(state == env.WHITE)

        if black_count > white_count:
            wins += 1
        elif black_count == white_count:
            draws += 1
        else:
            losses += 1

        print(
            f"Game {game + 1}/{num_games}: "
            f"黒={black_count}, 白={white_count}"
        )

    # 結果を集計
    win_rate = wins / num_games * 100
    draw_rate = draws / num_games * 100
    loss_rate = losses / num_games * 100

    print("\n===== DQN 評価結果 =====")
    print(f"対戦数    : {num_games}")
    print(f"勝利      : {wins}")
    print(f"引き分け  : {draws}")
    print(f"敗北      : {losses}")
    print(f"勝率      : {win_rate:.2f}%")
    print(f"引き分け率: {draw_rate:.2f}%")
    print(f"敗北率    : {loss_rate:.2f}%")


if __name__ == "__main__":
    evaluate_dqn(num_games=100)
