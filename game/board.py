import random
import numpy as np

def create_board():
    board = np.zeros((6, 6), dtype=int)

    board[2, 2] = -1
    board[2, 3] = 1
    board[3, 2] = 1
    board[3, 3] = -1

    return board


DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    ( 0, -1),          ( 0, 1),
    ( 1, -1), ( 1, 0), ( 1, 1)
]

def get_flips(board, row, col, player):

    if board[row, col] != 0:
        return []
    

    opponent = -player
    flips = []

    for dr, dc in DIRECTIONS:
        r = row + dr
        c = col + dc
        line = []

        while 0 <= r < 6 and 0 <= c < 6:
            if board[r, c] == opponent:
                line.append((r, c))

            elif board[r, c] == player:
                if line:
                    flips.extend(line)
                break

            else:
                break

            r += dr
            c += dc

    return flips


def get_legal_moves(board, player):
    legal_moves = []

    for row in range(6):
        for col in range(6):
            flips = get_flips(board, row, col, player)

            if flips:
                legal_moves.append((row, col))

    return legal_moves


board = create_board()

legal_moves = get_legal_moves(board, 1)

print(legal_moves)


def place_stone(board, row, col, player):
    flips = get_flips(board, row, col, player)
    if not flips:
        raise ValueError("その場所には石を置けません")

    board[row, col] = player

    for r, c in flips:
        board[r, c] = player

    return board


def is_game_over(board):

    black_moves = get_legal_moves(board, 1)
    whitw_moves = get_legal_moves(board, -1)

    return len(black_moves) == 0 and len(whitw_moves) == 0


def get_result(board):

    black_count = np.count_nonzero(board == 1)
    white_count = np.count_nonzero(board == -1)

    if black_count > white_count:
        winner = "黒の勝利"
    elif white_count > black_count:
        winner = "白の勝利"
    else:
        winner = "引きわけ"

    return {
        "black": black_count,
        "white": white_count,
        "winner": winner
    }

def print_board(board):
    symbols = {
        0: "・",
        1: "●",
        -1: "○"
    }

    print("  0 1 2 3 4 5")

    for row in range(6):
        print(row,  end=" ")

        for col in range(6):
            print(symbols[board[row, col]], end=" ")

        print()

board = create_board()
print_board(board)

def play_random_game():
    board = create_board()

    player = 1

    while not is_game_over(board):
        legal_moves = get_legal_moves(board, player)

        if not legal_moves:
            player *= -1
            continue

        row, col = random.choice(legal_moves)

        place_stone(board, row, col, player)

        player *= -1

        print_board(board)

    result = get_result(board)

    print("黒:", result["black"])
    print("白:", result["white"])

    return result

play_random_game()