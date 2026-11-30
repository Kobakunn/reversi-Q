import random
import numpy as np


class OthelloEnv:

    BOARD_SIZE = 6

    BLACK = 1
    WHITE = -1
    EMPTY = 0

    DIRECTIONS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    def __init__(self):
        self.board = None

    # 初期盤面を作成
    def create_board(self):

        board = np.zeros(
            (self.BOARD_SIZE, self.BOARD_SIZE),
            dtype=np.int8
        )

        board[2, 2] = self.WHITE
        board[2, 3] = self.BLACK
        board[3, 2] = self.BLACK
        board[3, 3] = self.WHITE

        return board

    # ゲームを初期化
    def reset(self):

        self.board = self.create_board()

        return self.board.copy()

    # 盤面の範囲内か確認
    def is_inside(self, row, col):

        return (
            0 <= row < self.BOARD_SIZE
            and 0 <= col < self.BOARD_SIZE
        )

    # 指定位置に置いた場合に反転する石を取得
    def get_flips(self, board, row, col, player):

        if not self.is_inside(row, col):
            return []

        if board[row, col] != self.EMPTY:
            return []

        flips = []

        for dr, dc in self.DIRECTIONS:

            r = row + dr
            c = col + dc

            direction_flips = []

            while self.is_inside(r, c):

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

    # 合法手を取得
    def get_legal_moves(self, board, player):

        legal_moves = []

        for row in range(self.BOARD_SIZE):
            for col in range(self.BOARD_SIZE):

                flips = self.get_flips(
                    board,
                    row,
                    col,
                    player
                )

                if flips:
                    legal_moves.append((row, col))

        return legal_moves

    # 石を配置
    def place_stone(self, board, row, col, player):

        flips = self.get_flips(
            board,
            row,
            col,
            player
        )

        if not flips:
            raise ValueError("不正な手です")

        board[row, col] = player

        for r, c in flips:
            board[r, c] = player

        return board

    # ゲーム終了判定
    def is_game_over(self, board):

        black_moves = self.get_legal_moves(
            board,
            self.BLACK
        )

        white_moves = self.get_legal_moves(
            board,
            self.WHITE
        )

        return not black_moves and not white_moves

    # 黒から見た勝敗を取得
    def get_result(self, board):

        black_count = np.sum(board == self.BLACK)
        white_count = np.sum(board == self.WHITE)

        if black_count > white_count:
            return 1

        elif black_count < white_count:
            return -1

        else:
            return 0

    # 白の行動を進め、次の黒の手番まで進行
    def advance_to_black_turn(self, board):

        while not self.is_game_over(board):

            white_moves = self.get_legal_moves(
                board,
                self.WHITE
            )

            # 白に合法手があればランダムに行動
            if white_moves:

                action = random.choice(white_moves)

                row, col = action

                self.place_stone(
                    board,
                    row,
                    col,
                    self.WHITE
                )

            # 黒の合法手を確認
            black_moves = self.get_legal_moves(
                board,
                self.BLACK
            )

            if black_moves:
                break

            # 黒に合法手がなければパスし、
            # 次の白の手番へ進む

        return board

    # 黒AIの行動を実行
    def step(self, action):

        if self.board is None:
            raise RuntimeError("reset()を先に実行してください")

        legal_moves = self.get_legal_moves(
            self.board,
            self.BLACK
        )

        if action not in legal_moves:
            raise ValueError("不正な行動です")

        row, col = action

        # 黒が石を配置
        self.place_stone(
            self.board,
            row,
            col,
            self.BLACK
        )

        # 白の手番を進め、次の黒の手番にする
        self.advance_to_black_turn(self.board)

        # ゲーム終了判定
        done = self.is_game_over(self.board)

        # 終了時だけ報酬を与える
        if done:
            reward = self.get_result(self.board)
        else:
            reward = 0

        next_state = self.board.copy()

        # 次の黒の合法手
        next_legal_moves = self.get_legal_moves(
            self.board,
            self.BLACK
        )

        info = {
            "legal_moves": next_legal_moves
        }

        return next_state, reward, done, info