from pathlib import Path
import random

import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

import board_q as q
import minimax_agent
from dqn_agent import DQNAgent


BASE_DIR = Path(__file__).resolve().parent
Q_TABLE_PATH = BASE_DIR / "models" / "q_table.pkl"
DQN_MODEL_PATH = BASE_DIR / "models" / "dqn_othello.pth"
MINIMAX_DEPTH = 4

app = Flask(__name__)
app.secret_key = "dev-secret-key"  # 本番環境では環境変数などで管理する


# ========================================
# 学習済みAIの読み込み
# ========================================

if Q_TABLE_PATH.exists():
    q.q_table = q.load_q_table(str(Q_TABLE_PATH))
else:
    q.q_table = {}
    print(f"警告: Qテーブルが見つかりません: {Q_TABLE_PATH}")


dqn_agent = None
dqn_load_error = None

if DQN_MODEL_PATH.exists():
    try:
        dqn_agent = DQNAgent()
        dqn_agent.load_model(str(DQN_MODEL_PATH))
        dqn_agent.epsilon = 0.0

        if hasattr(dqn_agent, "online_net"):
            dqn_agent.online_net.eval()

        print("DQNモデルを読み込みました")
    except Exception as exc:
        dqn_agent = None
        dqn_load_error = str(exc)
        print(f"DQNモデルの読み込みに失敗しました: {exc}")
else:
    dqn_load_error = f"DQNモデルが見つかりません: {DQN_MODEL_PATH}"
    print(dqn_load_error)


# ========================================
# AIの行動選択
# ========================================

def ai_move(board, ai_mode):
    """選択されたAIが黒（1）の合法手を1手打つ。"""

    legal_moves = q.get_legal_moves(board, 1)
    if not legal_moves:
        return board, None

    if ai_mode == "dqn":
        if dqn_agent is None:
            raise RuntimeError(
                dqn_load_error or "DQNモデルを利用できません。"
            )

        action = dqn_agent.select_action(board, legal_moves)

    elif ai_mode == "minimax":
        action = minimax_agent.find_best_move(
            board, depth=MINIMAX_DEPTH
        )
        if action is None:
            return board, None

    else:
        # Q-learningは学習済みQテーブルから最大Q値の合法手を選ぶ
        state = q.get_state(board)
        q_values = q.q_table.get(state, {})

        max_q = max(q_values.get(action, 0.0) for action in legal_moves)
        best_actions = [
            action
            for action in legal_moves
            if q_values.get(action, 0.0) == max_q
        ]
        action = random.choice(best_actions)

    row, col = action
    q.place_stone(board, row, col, 1)
    return board, action


# ========================================
# 人間（白）の手番までゲームを進める
# ========================================

def advance_to_human_turn(board, ai_mode):
    last_ai_move = None

    while not q.is_game_over(board):
        black_moves = q.get_legal_moves(board, 1)

        if black_moves:
            board, action = ai_move(board, ai_mode)
            if action is not None:
                last_ai_move = action

        # 人間（白）が打てるなら、ここでAIの処理を終了
        white_moves = q.get_legal_moves(board, -1)
        if white_moves:
            break

        # 白がパスならループを続け、黒（AI）の次の手番へ

    return board, last_ai_move


# ========================================
# ゲーム開始・難易度選択
# ========================================

@app.route("/", methods=["GET"])
def index():
    if "board" not in session or "ai_mode" not in session:
        return render_template(
            "index.html",
            game_started=False,
            dqn_available=dqn_agent is not None,
            dqn_error=dqn_load_error,
            minimax_available=True,
            error_message=None,
        )

    board = np.array(session["board"], dtype=int)
    ai_mode = session.get("ai_mode", "q")
    ai_thinking = session.get("ai_thinking", False)

    legal_moves = q.get_legal_moves(board, -1)
    legal_move_keys = [f"{row},{col}" for row, col in legal_moves]

    if ai_thinking:
        legal_move_keys = []

    game_over = q.is_game_over(board)
    result = q.get_result(board) if game_over else None

    black_count = int(np.sum(board == 1))
    white_count = int(np.sum(board == -1))
    empty_count = int(np.sum(board == 0))

    last_ai_move = session.get("last_ai_move")
    last_ai_move_key = None
    if last_ai_move is not None:
        last_ai_move_key = f"{last_ai_move[0]},{last_ai_move[1]}"

    ai_labels = {
        "q": "Q-learning AI（初級）",
        "dqn": "DQN AI（中級）",
        "minimax": f"Minimax AI（上級）",
    }

    return render_template(
        "index.html",
        game_started=True,
        dqn_available=dqn_agent is not None,
        dqn_error=dqn_load_error,
        minimax_available=True,
        error_message=None,
        board=board.tolist(),
        legal_move_keys=legal_move_keys,
        game_over=game_over,
        result=result,
        black_count=black_count,
        white_count=white_count,
        empty_count=empty_count,
        ai_thinking=ai_thinking,
        last_ai_move_key=last_ai_move_key,
        ai_mode=ai_mode,
        ai_label=ai_labels.get(ai_mode, "Q-learning AI（初級）"),
    )


@app.route("/start", methods=["POST"])
def start():
    ai_mode = request.form.get("ai_mode", "q")

    if ai_mode not in ("q", "dqn", "minimax"):
        ai_mode = "q"

    if ai_mode == "dqn" and dqn_agent is None:
        return render_template(
            "index.html",
            game_started=False,
            dqn_available=False,
            dqn_error=dqn_load_error,
            minimax_available=True,
            error_message="DQNモデルを読み込めないため、上級AIを開始できません。",
        )

    session.clear()
    session["ai_mode"] = ai_mode
    session["board"] = q.create_board().tolist()
    session["ai_thinking"] = False
    return redirect(url_for("index"))


# ========================================
# 人間の操作
# ========================================

@app.route("/move", methods=["POST"])
def move():
    if "board" not in session:
        return redirect(url_for("index"))

    board = np.array(session["board"], dtype=int)

    if session.get("ai_thinking", False) or q.is_game_over(board):
        return redirect(url_for("index"))

    try:
        row = int(request.form["row"])
        col = int(request.form["col"])
    except (KeyError, ValueError):
        return redirect(url_for("index"))

    legal_moves = q.get_legal_moves(board, -1)
    if (row, col) not in legal_moves:
        return redirect(url_for("index"))

    q.place_stone(board, row, col, -1)
    session.pop("last_ai_move", None)
    session["board"] = board.tolist()

    session["ai_thinking"] = not q.is_game_over(board)
    return redirect(url_for("index"))


@app.route("/ai_move", methods=["POST"])
def ai_move_route():
    if "board" not in session:
        return jsonify({"status": "error", "message": "ゲームが開始されていません。"}), 400

    if not session.get("ai_thinking", False):
        return jsonify({"status": "skipped"})

    board = np.array(session["board"], dtype=int)
    ai_mode = session.get("ai_mode", "q")

    try:
        board, last_ai_move = advance_to_human_turn(board, ai_mode)
    except Exception as exc:
        app.logger.exception("AIの行動中にエラーが発生しました")
        session["ai_thinking"] = False
        return jsonify({"status": "error", "message": str(exc)}), 500

    session["board"] = board.tolist()
    if last_ai_move is not None:
        session["last_ai_move"] = list(last_ai_move)

    session["ai_thinking"] = False
    return jsonify({"status": "success"})


# ========================================
# リセット（難易度選択画面に戻る）
# ========================================

@app.route("/reset", methods=["POST"])
def reset():
    session.clear()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
