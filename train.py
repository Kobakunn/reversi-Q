import os

from othello_env import OthelloEnv
from dqn_agent import DQNAgent


def train(episodes=1000):

    env = OthelloEnv()
    agent = DQNAgent()

    training_steps = 0

    results = {
        "black_win": 0,
        "draw": 0,
        "white_win": 0
    }

    for episode in range(1, episodes + 1):

        # ゲームを初期化
        state = env.reset()

        done = False
        episode_losses = []

        while not done:

            # 黒の合法手を取得
            legal_moves = env.get_legal_moves(
                state,
                env.BLACK
            )

            # 行動を選択
            action = agent.select_action(
                state,
                legal_moves
            )

            # 環境を進める
            next_state, reward, done, info = env.step(
                action
            )

            # 経験を保存
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done,
                info["legal_moves"]
            )

            # 学習
            loss = agent.train_step()

            if loss is not None:

                episode_losses.append(loss)

                training_steps += 1

                # 1000回の学習更新ごとにTarget Networkを更新
                if training_steps % 1000 == 0:

                    agent.update_target_network()

            # εを減衰
            agent.decay_epsilon()

            # 次の状態へ
            state = next_state

        # 対局結果を記録
        if reward == 1:

            results["black_win"] += 1

        elif reward == -1:

            results["white_win"] += 1

        else:

            results["draw"] += 1

        # 100エピソードごとに進捗を表示
        if episode % 100 == 0:

            avg_loss = (
                sum(episode_losses) / len(episode_losses)
                if episode_losses else 0
            )

            print(
                f"Episode: {episode}/{episodes}, "
                f"Black Win: {results['black_win']}, "
                f"Draw: {results['draw']}, "
                f"White Win: {results['white_win']}, "
                f"Epsilon: {agent.epsilon:.3f}, "
                f"Loss: {avg_loss:.4f}"
            )

    # モデル保存用ディレクトリ
    os.makedirs("models", exist_ok=True)

    # 学習済みモデルを保存
    agent.save_model(
        "models/dqn_othello.pth"
    )

    print("\n学習完了！")
    print("対局結果:", results)

    return agent, results


if __name__ == "__main__":

    train(episodes=5000)