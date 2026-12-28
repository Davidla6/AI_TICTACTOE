/*
 * Implementasi C opsional untuk akselerasi Environment Tic-Tac-Toe 6x6 (k=4)
 * dan Minimax Alpha-Beta (urutan tengah dulu, 54 jendela 4 petak).
 * Kompilasi (Linux/macOS/MinGW Windows):
 *   gcc -O3 -shared -fPIC tictactoe_c.c -o libtictactoe.so
 */

#include <stdint.h>
#include <stdlib.h>

#define N 6
#define CELLS 36
#define NUM_WIN 54
#define TERMINAL_VAL 100000

static int WINDOWS[NUM_WIN][4];
static int CENTER_ORDER[CELLS];
static int initialized = 0;

static void init_tables(void) {
    if (initialized) return;
    int w = 0;
    /* Horizontal: 6 * 3 = 18 */
    for (int r = 0; r < N; r++)
        for (int c = 0; c <= N - 4; c++) {
            for (int i = 0; i < 4; i++) WINDOWS[w][i] = r * N + (c + i);
            w++;
        }
    /* Vertical: 6 * 3 = 18 */
    for (int r = 0; r <= N - 4; r++)
        for (int c = 0; c < N; c++) {
            for (int i = 0; i < 4; i++) WINDOWS[w][i] = (r + i) * N + c;
            w++;
        }
    /* Diagonal turun-kanan: 3 * 3 = 9 */
    for (int r = 0; r <= N - 4; r++)
        for (int c = 0; c <= N - 4; c++) {
            for (int i = 0; i < 4; i++) WINDOWS[w][i] = (r + i) * N + (c + i);
            w++;
        }
    /* Diagonal naik-kanan: 3 * 3 = 9 */
    for (int r = 3; r < N; r++)
        for (int c = 0; c <= N - 4; c++) {
            for (int i = 0; i < 4; i++) WINDOWS[w][i] = (r - i) * N + (c + i);
            w++;
        }

    /* Urutan tengah dulu */
    int idx = 0;
    for (int i = 0; i < CELLS; i++) CENTER_ORDER[idx++] = i;
    for (int i = 0; i < CELLS - 1; i++) {
        for (int j = i + 1; j < CELLS; j++) {
            int ai = CENTER_ORDER[i], aj = CENTER_ORDER[j];
            int ri = ai / N, ci = ai % N;
            int rj = aj / N, cj = aj % N;
            int di = (2 * ri - 5) * (2 * ri - 5) + (2 * ci - 5) * (2 * ci - 5);
            int dj = (2 * rj - 5) * (2 * rj - 5) + (2 * cj - 5) * (2 * cj - 5);
            if (dj < di || (dj == di && aj < ai)) {
                int tmp = CENTER_ORDER[i];
                CENTER_ORDER[i] = CENTER_ORDER[j];
                CENTER_ORDER[j] = tmp;
            }
        }
    }
    initialized = 1;
}

int check_winner(const int8_t *board, int8_t player) {
    init_tables();
    for (int w = 0; w < NUM_WIN; w++) {
        if (board[WINDOWS[w][0]] == player &&
            board[WINDOWS[w][1]] == player &&
            board[WINDOWS[w][2]] == player &&
            board[WINDOWS[w][3]] == player) {
            return 1;
        }
    }
    return 0;
}

int evaluate_board_c(const int8_t *board, int8_t player) {
    init_tables();
    int score = 0;
    int8_t opp = -player;
    for (int w = 0; w < NUM_WIN; w++) {
        int pc = 0, oc = 0;
        for (int i = 0; i < 4; i++) {
            int8_t v = board[WINDOWS[w][i]];
            if (v == player) pc++;
            else if (v == opp) oc++;
        }
        if (pc > 0 && oc == 0) {
            if (pc == 1) score += 1;
            else if (pc == 2) score += 10;
            else if (pc == 3) score += 100;
        } else if (oc > 0 && pc == 0) {
            if (oc == 1) score -= 1;
            else if (oc == 2) score -= 10;
            else if (oc == 3) score -= 100;
        }
    }
    const int centers[4] = {14, 15, 20, 21}; /* (2,2), (2,3), (3,2), (3,3) */
    for (int i = 0; i < 4; i++) {
        if (board[centers[i]] == player) score += 3;
        else if (board[centers[i]] == opp) score -= 3;
    }
    return score;
}

static int alphabeta(int8_t *board, int depth, int max_depth, int alpha, int beta,
                     int maximizing, int8_t root_player, int moves_played) {
    if (depth == 0 || moves_played >= CELLS) {
        return evaluate_board_c(board, root_player);
    }
    int8_t turn = maximizing ? root_player : (int8_t)(-root_player);
    int best = maximizing ? -10000000 : 10000000;

    for (int i = 0; i < CELLS; i++) {
        int a = CENTER_ORDER[i];
        if (board[a] != 0) continue;
        board[a] = turn;
        int val;
        if (check_winner(board, turn)) {
            int d_used = max_depth - depth + 1;
            val = maximizing ? (TERMINAL_VAL - d_used) : -(TERMINAL_VAL - d_used);
        } else {
            val = alphabeta(board, depth - 1, max_depth, alpha, beta,
                            !maximizing, root_player, moves_played + 1);
        }
        board[a] = 0;

        if (maximizing) {
            if (val > best) best = val;
            if (best > alpha) alpha = best;
        } else {
            if (val < best) best = val;
            if (best < beta) beta = best;
        }
        if (beta <= alpha) break;
    }
    return best;
}

int minimax_best_move(int8_t *board, int8_t player, int depth) {
    init_tables();
    int moves_played = 0;
    for (int i = 0; i < CELLS; i++)
        if (board[i] != 0) moves_played++;

    int best_val = -10000000;
    int best_move = -1;
    int alpha = -10000000;
    int beta = 10000000;

    for (int i = 0; i < CELLS; i++) {
        int a = CENTER_ORDER[i];
        if (board[a] != 0) continue;
        board[a] = player;
        int val;
        if (check_winner(board, player)) {
            val = TERMINAL_VAL - 1;
        } else {
            val = alphabeta(board, depth - 1, depth, alpha, beta,
                            0, player, moves_played + 1);
        }
        board[a] = 0;
        if (val > best_val) {
            best_val = val;
            best_move = a;
        }
        if (best_val > alpha) alpha = best_val;
    }
    return best_move;
}