import numpy as np

import board_q as q


BLACK = 1
WHITE = -1
DEFAULT_DEPTH = 4

CORNERS = [
    (0, 0),
    (0, q.BOARD_SIZE - 1),
    (q.BOARD_SIZE - 1, 0),
    (q.BOARD_SIZE - 1, q.BOARD_SIZE - 1),
]


def count_score(board):
    """Return the difference in stone counts from Black's perspective."""
    black_count = int(np.sum(board == BLACK))
    white_count = int(np.sum(board == WHITE))
    return black_count - white_count


def corner_score(board):
    """Reward Black for owning corners and penalize White's corner ownership."""
    score = 0

    for row, col in CORNERS:
        if board[row, col] == BLACK:
            score += 100
        elif board[row, col] == WHITE:
            score -= 100

    return score


def mobility_score(board):
    """Compare the number of legal moves available to each player."""
    black_moves = q.get_legal_moves(board, BLACK)
    white_moves = q.get_legal_moves(board, WHITE)
    return len(black_moves) - len(white_moves)


def corner_proximity_score(board):
    """Penalize risky X/C squares while the corresponding corner is empty.

    This is a simple heuristic. The true safety of these squares can depend
    on the surrounding position, so the weights can be tuned later.
    """
    size = q.BOARD_SIZE
    score = 0

    corner_positions = [
        ((0, 0), [(1, 1)], [(0, 1), (1, 0)]),
        ((0, size - 1), [(1, size - 2)], [(0, size - 2), (1, size - 1)]),
        ((size - 1, 0), [(size - 2, 1)], [(size - 2, 0), (size - 1, 1)]),
        (
            (size - 1, size - 1),
            [(size - 2, size - 2)],
            [(size - 2, size - 1), (size - 1, size - 2)],
        ),
    ]

    for corner, x_squares, c_squares in corner_positions:
        if board[corner] != 0:
            continue

        for row, col in x_squares:
            if board[row, col] == BLACK:
                score -= 25
            elif board[row, col] == WHITE:
                score += 25

        for row, col in c_squares:
            if board[row, col] == BLACK:
                score -= 10
            elif board[row, col] == WHITE:
                score += 10

    return score


def evaluate_board(board):
    """Evaluate a non-terminal board from Black's perspective."""
    occupied_cells = int(np.count_nonzero(board))
    progress = occupied_cells / board.size

    # Stone count becomes more important as the board fills.
    if progress < 0.40:
        disc_weight = 0.2
    elif progress < 0.75:
        disc_weight = 1.0
    else:
        disc_weight = 5.0

    return (
        count_score(board) * disc_weight
        + corner_score(board)
        + mobility_score(board) * 5
        + corner_proximity_score(board)
    )


def _terminal_score(board):
    """Return a terminal score that dominates ordinary heuristic scores."""
    result = q.get_result(board)
    difference = count_score(board)

    if result == BLACK:
        return 100000 + difference
    if result == WHITE:
        return -100000 + difference
    return 0


def _ordered_moves(moves):
    """Try corner moves first to make alpha-beta pruning more effective."""
    return sorted(moves, key=lambda move: move in CORNERS, reverse=True)


def minimax(board, depth, player, alpha=float("-inf"), beta=float("inf")):
    """Return the minimax score for the current position.

    Args:
        board: 6x6 NumPy board. This function does not mutate the caller's board.
        depth: Number of stone placements remaining to search.
        player: BLACK (1) for Max or WHITE (-1) for Min.
        alpha: Best lower bound currently known to Max.
        beta: Best upper bound currently known to Min.
    """
    black_moves = q.get_legal_moves(board, BLACK)
    white_moves = q.get_legal_moves(board, WHITE)

    # The game ends only when neither player has a legal move.
    if not black_moves and not white_moves:
        return _terminal_score(board)

    if depth <= 0:
        return evaluate_board(board)

    legal_moves = black_moves if player == BLACK else white_moves

    # A pass does not place a stone, so depth is not decreased.
    if not legal_moves:
        return minimax(board, depth, -player, alpha, beta)

    if player == BLACK:
        best_score = float("-inf")

        for row, col in _ordered_moves(legal_moves):
            next_board = board.copy()
            q.place_stone(next_board, row, col, BLACK)

            score = minimax(
                next_board, depth - 1, WHITE, alpha, beta
            )
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if alpha >= beta:
                break

        return best_score

    best_score = float("inf")

    for row, col in _ordered_moves(legal_moves):
        next_board = board.copy()
        q.place_stone(next_board, row, col, WHITE)

        score = minimax(
            next_board, depth - 1, BLACK, alpha, beta
        )
        best_score = min(best_score, score)
        beta = min(beta, best_score)

        if alpha >= beta:
            break

    return best_score


def find_best_move(board, depth=DEFAULT_DEPTH):
    """Choose the best legal move for the Black AI.

    Returns:
        (row, col) tuple, or None when Black has no legal move.
    """
    legal_moves = q.get_legal_moves(board, BLACK)
    if not legal_moves:
        return None

    best_move = None
    best_score = float("-inf")
    alpha = float("-inf")
    beta = float("inf")

    for row, col in _ordered_moves(legal_moves):
        next_board = board.copy()
        q.place_stone(next_board, row, col, BLACK)

        score = minimax(
            next_board, depth - 1, WHITE, alpha, beta
        )

        if score > best_score:
            best_score = score
            best_move = (row, col)

        alpha = max(alpha, best_score)

    return best_move


# Alternative descriptive name, if preferred by the calling code.
choose_move = find_best_move
