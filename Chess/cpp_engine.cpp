// Fast C++17 Bitboard Chess Engine, Canonical 119x8x8 Encoder,
// Multi-Threaded Double-Buffered MCTS Self-Play Pool with Pure-LibTorch / Reusable-Pinned Inference,
// Direct-Mapped Transposition Eval Cache, Node Arena, and Multi-Threaded PGN Parser.

#include <torch/extension.h>
#include <torch/script.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace az {

constexpr int BLACK_C = 0;
constexpr int WHITE_C = 1;

constexpr int PAWN = 0;
constexpr int KNIGHT = 1;
constexpr int BISHOP = 2;
constexpr int ROOK = 3;
constexpr int QUEEN = 4;
constexpr int KING = 5;

constexpr int ACTION_PLANES = 73;
constexpr int ACTION_SIZE = 8 * 8 * ACTION_PLANES;
constexpr int HISTORY_LEN = 8;
constexpr int INPUT_CHANNELS = 119;
constexpr int MAX_LEGAL = 256;

constexpr uint64_t BB_DARK = 0xAA55AA55AA55AA55ULL;
constexpr uint64_t BB_LIGHT = 0x55AA55AA55AA55AAULL;
constexpr uint64_t RANK_1 = 0x00000000000000FFULL;
constexpr uint64_t RANK_8 = 0xFF00000000000000ULL;

inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
inline int clz64(uint64_t x) { return __builtin_clzll(x); }
inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }

static uint64_t KNIGHT_ATK[64];
static uint64_t KING_ATK[64];
static uint64_t PAWN_ATK[2][64];
// Directions: 0:N(+8), 1:NE(+9), 2:E(+1), 3:NW(+7), 4:S(-8), 5:SW(-9), 6:W(-1), 7:SE(-7)
static uint64_t RAY_MASKS[8][64];
static uint64_t BETWEEN_BB[64][64];
static uint64_t LINE_BB[64][64];
static uint8_t CASTLE_MASK[64];

static uint64_t ZOBRIST_PSQ[2][6][64];
static uint64_t ZOBRIST_TURN;
static uint64_t ZOBRIST_CASTLE[16];
static uint64_t ZOBRIST_EP[64];

static std::vector<int16_t> ENCODE_LUT;
static bool TABLES_INIT = false;

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tables() {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    for (int sq = 0; sq < 64; ++sq) CASTLE_MASK[sq] = 15;
    CASTLE_MASK[0] = ~2;
    CASTLE_MASK[4] = ~3;
    CASTLE_MASK[7] = ~1;
    CASTLE_MASK[56] = ~8;
    CASTLE_MASK[60] = ~12;
    CASTLE_MASK[63] = ~4;

    const int k_dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    const int k_df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    const int ray_dr[8] = {1, 1, 0, 1, -1, -1, 0, -1};
    const int ray_df[8] = {0, 1, 1, -1, 0, -1, -1, 1};

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3;
        int f = sq & 7;
        uint64_t kn = 0, kg = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + k_dr[i], nf = f + k_df[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= (1ULL << ((nr << 3) | nf));
            int kr = r + ray_dr[i], kf = f + ray_df[i];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) kg |= (1ULL << ((kr << 3) | kf));
            uint64_t ray = 0;
            int rr = r + ray_dr[i], rf = f + ray_df[i];
            while (rr >= 0 && rr < 8 && rf >= 0 && rf < 8) {
                ray |= (1ULL << ((rr << 3) | rf));
                rr += ray_dr[i];
                rf += ray_df[i];
            }
            RAY_MASKS[i][sq] = ray;
        }
        KNIGHT_ATK[sq] = kn;
        KING_ATK[sq] = kg;

        uint64_t wp = 0, bp = 0;
        if (r + 1 < 8) {
            if (f - 1 >= 0) wp |= (1ULL << (((r + 1) << 3) | (f - 1)));
            if (f + 1 < 8) wp |= (1ULL << (((r + 1) << 3) | (f + 1)));
        }
        if (r - 1 >= 0) {
            if (f - 1 >= 0) bp |= (1ULL << (((r - 1) << 3) | (f - 1)));
            if (f + 1 < 8) bp |= (1ULL << (((r - 1) << 3) | (f + 1)));
        }
        PAWN_ATK[WHITE_C][sq] = wp;
        PAWN_ATK[BLACK_C][sq] = bp;
    }

    // BETWEEN_BB and LINE_BB
    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            BETWEEN_BB[s1][s2] = 0ULL;
            LINE_BB[s1][s2] = 0ULL;
            if (s1 == s2) continue;
            int r1 = s1 >> 3, f1 = s1 & 7;
            int r2 = s2 >> 3, f2 = s2 & 7;
            int dr = r2 - r1, df = f2 - f1;
            if (dr == 0 || df == 0 || std::abs(dr) == std::abs(df)) {
                int sr = (dr == 0) ? 0 : (dr > 0 ? 1 : -1);
                int sf = (df == 0) ? 0 : (df > 0 ? 1 : -1);
                uint64_t btw = 0ULL;
                int cr = r1 + sr, cf = f1 + sf;
                while (cr != r2 || cf != f2) {
                    btw |= (1ULL << ((cr << 3) | cf));
                    cr += sr;
                    cf += sf;
                }
                BETWEEN_BB[s1][s2] = btw;
                uint64_t line = (1ULL << s1) | (1ULL << s2) | btw;
                cr = r1 - sr; cf = f1 - sf;
                while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                    line |= (1ULL << ((cr << 3) | cf));
                    cr -= sr;
                    cf -= sf;
                }
                cr = r2 + sr; cf = f2 + sf;
                while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                    line |= (1ULL << ((cr << 3) | cf));
                    cr += sr;
                    cf += sf;
                }
                LINE_BB[s1][s2] = line;
            }
        }
    }

    // Zobrist keys
    uint64_t zseed = 0x123456789ABCDEF0ULL;
    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 6; ++pt) {
            for (int sq = 0; sq < 64; ++sq) {
                ZOBRIST_PSQ[c][pt][sq] = splitmix64(zseed);
            }
        }
    }
    ZOBRIST_TURN = splitmix64(zseed);
    for (int i = 0; i < 16; ++i) ZOBRIST_CASTLE[i] = splitmix64(zseed);
    for (int sq = 0; sq < 64; ++sq) ZOBRIST_EP[sq] = splitmix64(zseed);

    // AlphaZero 8x8x73 ENCODE_LUT
    ENCODE_LUT.assign(2 * 64 * 64 * 5, -1);
    const int az_dirs[8][2] = {
        {-1, 0}, {-1, 1}, {0, 1}, {1, 1},
        {1, 0}, {1, -1}, {0, -1}, {-1, -1}
    };
    const int az_knight[8][2] = {
        {-1, 2}, {1, 2}, {-2, 1}, {2, 1},
        {-2, -1}, {2, -1}, {-1, -2}, {1, -2}
    };
    auto to_local = [](int sq, bool is_white, int& fx, int& fy) {
        int file_idx = sq & 7;
        int rank_idx = sq >> 3;
        if (is_white) {
            fx = file_idx;
            fy = rank_idx;
        } else {
            fx = 7 - file_idx;
            fy = 7 - rank_idx;
        }
    };
    for (int is_w = 0; is_w < 2; ++is_w) {
        bool is_white = (is_w == 1);
        int p_offset = is_white ? 0 : 20480;
        for (int from_sq = 0; from_sq < 64; ++from_sq) {
            int ff, fr;
            to_local(from_sq, is_white, ff, fr);
            int local_from = fr * 8 + ff;
            for (int to_sq = 0; to_sq < 64; ++to_sq) {
                if (from_sq == to_sq) continue;
                int tf, tr;
                to_local(to_sq, is_white, tf, tr);
                int dx = tf - ff;
                int dy = tr - fr;
                int base_idx = p_offset + from_sq * 320 + to_sq * 5;

                int knight_idx = -1;
                for (int k = 0; k < 8; ++k) {
                    if (az_knight[k][0] == dx && az_knight[k][1] == dy) {
                        knight_idx = k;
                        break;
                    }
                }
                if (knight_idx >= 0) {
                    int action = local_from * ACTION_PLANES + (56 + knight_idx);
                    ENCODE_LUT[base_idx] = static_cast<int16_t>(action);
                    ENCODE_LUT[base_idx + 4] = static_cast<int16_t>(action);
                } else {
                    int distance = std::max(std::abs(dx), std::abs(dy));
                    int step_x = (dx == 0) ? 0 : (dx > 0 ? 1 : -1);
                    int step_y = (dy == 0) ? 0 : (dy > 0 ? 1 : -1);
                    if (dx == 0 || dy == 0 || std::abs(dx) == std::abs(dy)) {
                        int dir_idx = 0;
                        for (int d = 0; d < 8; ++d) {
                            if (az_dirs[d][0] == step_x && az_dirs[d][1] == step_y) {
                                dir_idx = d;
                                break;
                            }
                        }
                        int plane = dir_idx * 7 + distance - 1;
                        int action = local_from * ACTION_PLANES + plane;
                        ENCODE_LUT[base_idx] = static_cast<int16_t>(action);
                        if (dy == 1 && (dx == -1 || dx == 0 || dx == 1)) {
                            ENCODE_LUT[base_idx + 4] = static_cast<int16_t>(action);
                        }
                    }
                }
                if (dy == 1 && (dx == -1 || dx == 0 || dx == 1)) {
                    for (int pi = 0; pi < 3; ++pi) {
                        int plane = 64 + (dx + 1) * 3 + pi;
                        ENCODE_LUT[base_idx + (pi + 1)] = static_cast<int16_t>(local_from * ACTION_PLANES + plane);
                    }
                }
            }
        }
    }
}

inline uint64_t pos_ray_atk(int dir, int sq, uint64_t occ) {
    uint64_t ray = RAY_MASKS[dir][sq];
    uint64_t b = ray & occ;
    if (b) ray ^= RAY_MASKS[dir][ctz64(b)];
    return ray;
}

inline uint64_t neg_ray_atk(int dir, int sq, uint64_t occ) {
    uint64_t ray = RAY_MASKS[dir][sq];
    uint64_t b = ray & occ;
    if (b) ray ^= RAY_MASKS[dir][63 - clz64(b)];
    return ray;
}

inline uint64_t rook_atk(int sq, uint64_t occ) {
    return pos_ray_atk(0, sq, occ) | pos_ray_atk(2, sq, occ) |
           neg_ray_atk(4, sq, occ) | neg_ray_atk(6, sq, occ);
}

inline uint64_t bishop_atk(int sq, uint64_t occ) {
    return pos_ray_atk(1, sq, occ) | pos_ray_atk(3, sq, occ) |
           neg_ray_atk(5, sq, occ) | neg_ray_atk(7, sq, occ);
}

struct Move {
    uint8_t from;
    uint8_t to;
    uint8_t promo; // 0=none, 1=N, 2=B, 3=R, 4=Q
    int16_t action;
};

struct HistoryFrame {
    uint64_t bb[12];
};

struct Board {
    uint64_t pieces[2][6];
    uint64_t occ[2];
    uint64_t occ_all;
    uint8_t turn;
    uint8_t castling;
    int8_t ep_square;
    uint16_t halfmove_clock;
    uint16_t fullmove_number;

    static Board initial() {
        init_tables();
        Board b{};
        b.pieces[WHITE_C][PAWN]   = 0x000000000000FF00ULL;
        b.pieces[WHITE_C][KNIGHT] = 0x0000000000000042ULL;
        b.pieces[WHITE_C][BISHOP] = 0x0000000000000024ULL;
        b.pieces[WHITE_C][ROOK]   = 0x0000000000000081ULL;
        b.pieces[WHITE_C][QUEEN]  = 0x0000000000000008ULL;
        b.pieces[WHITE_C][KING]   = 0x0000000000000010ULL;

        b.pieces[BLACK_C][PAWN]   = 0x00FF000000000000ULL;
        b.pieces[BLACK_C][KNIGHT] = 0x4200000000000000ULL;
        b.pieces[BLACK_C][BISHOP] = 0x2400000000000000ULL;
        b.pieces[BLACK_C][ROOK]   = 0x8100000000000000ULL;
        b.pieces[BLACK_C][QUEEN]  = 0x0800000000000000ULL;
        b.pieces[BLACK_C][KING]   = 0x1000000000000000ULL;

        b.turn = WHITE_C;
        b.castling = 15;
        b.ep_square = -1;
        b.halfmove_clock = 0;
        b.fullmove_number = 1;
        b.sync_occ();
        return b;
    }

    static Board from_fen(const std::string& fen) {
        init_tables();
        Board b{};
        b.ep_square = -1;
        size_t pos = 0;
        int rank = 7, file = 0;
        while (pos < fen.size() && fen[pos] != ' ') {
            char c = fen[pos++];
            if (c == '/') {
                --rank;
                file = 0;
            } else if (c >= '1' && c <= '8') {
                file += (c - '0');
            } else {
                int color = (c >= 'A' && c <= 'Z') ? WHITE_C : BLACK_C;
                char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
                int pt = PAWN;
                if (lc == 'n') pt = KNIGHT;
                else if (lc == 'b') pt = BISHOP;
                else if (lc == 'r') pt = ROOK;
                else if (lc == 'q') pt = QUEEN;
                else if (lc == 'k') pt = KING;
                b.pieces[color][pt] |= (1ULL << ((rank << 3) | file));
                ++file;
            }
        }
        if (pos < fen.size() && fen[pos] == ' ') ++pos;
        b.turn = (pos < fen.size() && fen[pos] == 'b') ? BLACK_C : WHITE_C;
        while (pos < fen.size() && fen[pos] != ' ') ++pos;
        if (pos < fen.size() && fen[pos] == ' ') ++pos;
        b.castling = 0;
        while (pos < fen.size() && fen[pos] != ' ') {
            char c = fen[pos++];
            if (c == 'K') b.castling |= 1;
            else if (c == 'Q') b.castling |= 2;
            else if (c == 'k') b.castling |= 4;
            else if (c == 'q') b.castling |= 8;
        }
        if (pos < fen.size() && fen[pos] == ' ') ++pos;
        if (pos < fen.size() && fen[pos] != '-') {
            int ef = fen[pos] - 'a';
            int er = fen[pos + 1] - '1';
            b.ep_square = static_cast<int8_t>((er << 3) | ef);
        }
        while (pos < fen.size() && fen[pos] != ' ') ++pos;
        if (pos < fen.size() && fen[pos] == ' ') ++pos;
        if (pos < fen.size()) {
            size_t next_sp = fen.find(' ', pos);
            b.halfmove_clock = static_cast<uint16_t>(std::stoi(fen.substr(pos, next_sp - pos)));
            b.fullmove_number = (next_sp != std::string::npos)
                                    ? static_cast<uint16_t>(std::stoi(fen.substr(next_sp + 1)))
                                    : 1;
        } else {
            b.halfmove_clock = 0;
            b.fullmove_number = 1;
        }
        b.sync_occ();
        b.castling = b.clean_castling_rights();
        return b;
    }

    inline void sync_occ() {
        occ[0] = pieces[0][0] | pieces[0][1] | pieces[0][2] | pieces[0][3] | pieces[0][4] | pieces[0][5];
        occ[1] = pieces[1][0] | pieces[1][1] | pieces[1][2] | pieces[1][3] | pieces[1][4] | pieces[1][5];
        occ_all = occ[0] | occ[1];
    }

    uint8_t clean_castling_rights() const {
        uint8_t c = castling;
        uint64_t wr = pieces[WHITE_C][ROOK] & RANK_1;
        uint64_t br = pieces[BLACK_C][ROOK] & RANK_8;
        if (!(pieces[WHITE_C][KING] & (1ULL << 4))) c &= ~3;
        if (!(wr & (1ULL << 7))) c &= ~1;
        if (!(wr & (1ULL << 0))) c &= ~2;
        if (!(pieces[BLACK_C][KING] & (1ULL << 60))) c &= ~12;
        if (!(br & (1ULL << 63))) c &= ~4;
        if (!(br & (1ULL << 56))) c &= ~8;
        return c;
    }

    inline bool is_sq_attacked_occ(int sq, int by_color, uint64_t custom_occ) const {
        if (PAWN_ATK[by_color ^ 1][sq] & pieces[by_color][PAWN]) return true;
        if (KNIGHT_ATK[sq] & pieces[by_color][KNIGHT]) return true;
        if (KING_ATK[sq] & pieces[by_color][KING]) return true;
        uint64_t bq = pieces[by_color][BISHOP] | pieces[by_color][QUEEN];
        if (bq && (bishop_atk(sq, custom_occ) & bq)) return true;
        uint64_t rq = pieces[by_color][ROOK] | pieces[by_color][QUEEN];
        if (rq && (rook_atk(sq, custom_occ) & rq)) return true;
        return false;
    }

    inline bool is_sq_attacked(int sq, int by_color) const {
        return is_sq_attacked_occ(sq, by_color, occ_all);
    }

    inline bool in_check() const {
        uint64_t kb = pieces[turn][KING];
        return kb ? is_sq_attacked(ctz64(kb), turn ^ 1) : false;
    }

    inline int piece_type_at(int color, int sq) const {
        uint64_t m = 1ULL << sq;
        for (int pt = 0; pt < 6; ++pt) {
            if (pieces[color][pt] & m) return pt;
        }
        return -1;
    }

    inline bool is_capture_move(int to_sq, int pt) const {
        if (occ[turn ^ 1] & (1ULL << to_sq)) return true;
        return (pt == PAWN && to_sq == ep_square);
    }

    Board apply_unchecked(uint8_t from_sq, uint8_t to_sq, uint8_t promo) const {
        Board nb = *this;
        int us = turn;
        int them = us ^ 1;
        uint64_t from_bb = 1ULL << from_sq;
        uint64_t to_bb = 1ULL << to_sq;
        int moved_pt = piece_type_at(us, from_sq);
        int cap_pt = piece_type_at(them, to_sq);
        bool is_ep = (moved_pt == PAWN && to_sq == ep_square && cap_pt < 0);

        nb.pieces[us][moved_pt] ^= from_bb;
        if (cap_pt >= 0) {
            nb.pieces[them][cap_pt] ^= to_bb;
        } else if (is_ep) {
            int cap_sq = (us == WHITE_C) ? (to_sq - 8) : (to_sq + 8);
            nb.pieces[them][PAWN] ^= (1ULL << cap_sq);
        }

        if (promo != 0) nb.pieces[us][promo] |= to_bb;
        else nb.pieces[us][moved_pt] |= to_bb;

        if (moved_pt == KING && std::abs(static_cast<int>(to_sq) - static_cast<int>(from_sq)) == 2) {
            if (to_sq == 6) nb.pieces[WHITE_C][ROOK] ^= (1ULL << 7) | (1ULL << 5);
            else if (to_sq == 2) nb.pieces[WHITE_C][ROOK] ^= (1ULL << 0) | (1ULL << 3);
            else if (to_sq == 62) nb.pieces[BLACK_C][ROOK] ^= (1ULL << 63) | (1ULL << 61);
            else if (to_sq == 58) nb.pieces[BLACK_C][ROOK] ^= (1ULL << 56) | (1ULL << 59);
        }

        nb.castling &= CASTLE_MASK[from_sq] & CASTLE_MASK[to_sq];
        if (moved_pt == PAWN && std::abs(static_cast<int>(to_sq) - static_cast<int>(from_sq)) == 16) {
            nb.ep_square = static_cast<int8_t>((from_sq + to_sq) >> 1);
        } else {
            nb.ep_square = -1;
        }

        nb.halfmove_clock = (moved_pt == PAWN || cap_pt >= 0 || is_ep) ? 0 : (halfmove_clock + 1);
        if (us == BLACK_C) nb.fullmove_number = fullmove_number + 1;
        nb.turn = them;
        nb.sync_occ();
        return nb;
    }

    bool has_insufficient_material_side(int c) const {
        if (pieces[c][PAWN] | pieces[c][ROOK] | pieces[c][QUEEN]) return false;
        if (pieces[c][KNIGHT]) {
            return popcnt64(occ[c]) <= 2 && !(occ[c ^ 1] & ~pieces[c ^ 1][KING] & ~pieces[c ^ 1][QUEEN]);
        }
        if (pieces[c][BISHOP]) {
            uint64_t all_b = pieces[0][BISHOP] | pieces[1][BISHOP];
            bool same_color = (!(all_b & BB_DARK)) || (!(all_b & BB_LIGHT));
            return same_color && !(pieces[0][PAWN] | pieces[1][PAWN]) && !(pieces[0][KNIGHT] | pieces[1][KNIGHT]);
        }
        return true;
    }

    bool is_insufficient_material() const {
        return has_insufficient_material_side(WHITE_C) && has_insufficient_material_side(BLACK_C);
    }

    // Pin-aware, check-mask fast legal move generator (no Board copy for non-ep normal moves!)
    void generate_legal_moves(std::vector<Move>& out) const {
        out.clear();
        uint64_t kbb = pieces[turn][KING];
        if (!kbb) return;
        const int us = turn;
        const int them = us ^ 1;
        const int king_sq = ctz64(kbb);
        const int p_offset = (us == WHITE_C) ? 0 : 20480;
        const uint64_t own_occ = occ[us];
        const uint64_t bq = pieces[them][BISHOP] | pieces[them][QUEEN];
        const uint64_t rq = pieces[them][ROOK] | pieces[them][QUEEN];

        const uint64_t checkers =
            (PAWN_ATK[us][king_sq] & pieces[them][PAWN]) |
            (KNIGHT_ATK[king_sq] & pieces[them][KNIGHT]) |
            (bq ? (bishop_atk(king_sq, occ_all) & bq) : 0ULL) |
            (rq ? (rook_atk(king_sq, occ_all) & rq) : 0ULL);

        auto push_move = [&](int from_sq, int to_sq, uint8_t promo) {
            int16_t action = ENCODE_LUT[p_offset + from_sq * 320 + to_sq * 5 + promo];
            out.push_back(Move{static_cast<uint8_t>(from_sq), static_cast<uint8_t>(to_sq), promo, action});
        };

        // King moves (always checked against occ_no_king)
        const uint64_t occ_no_king = occ_all ^ kbb;
        uint64_t katks = KING_ATK[king_sq] & ~own_occ;
        while (katks) {
            int to_sq = ctz64(katks);
            katks &= katks - 1;
            if (!is_sq_attacked_occ(to_sq, them, occ_no_king)) {
                push_move(king_sq, to_sq, 0);
            }
        }

        // Castling (only when not in check)
        if (!checkers) {
            if (us == WHITE_C && king_sq == 4) {
                if ((castling & 1) && !(occ_all & ((1ULL << 5) | (1ULL << 6))) &&
                    !is_sq_attacked_occ(5, BLACK_C, occ_all) && !is_sq_attacked_occ(6, BLACK_C, occ_all)) {
                    push_move(4, 6, 0);
                }
                if ((castling & 2) && !(occ_all & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
                    !is_sq_attacked_occ(3, BLACK_C, occ_all) && !is_sq_attacked_occ(2, BLACK_C, occ_all)) {
                    push_move(4, 2, 0);
                }
            } else if (us == BLACK_C && king_sq == 60) {
                if ((castling & 4) && !(occ_all & ((1ULL << 61) | (1ULL << 62))) &&
                    !is_sq_attacked_occ(61, WHITE_C, occ_all) && !is_sq_attacked_occ(62, WHITE_C, occ_all)) {
                    push_move(60, 62, 0);
                }
                if ((castling & 8) && !(occ_all & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
                    !is_sq_attacked_occ(59, WHITE_C, occ_all) && !is_sq_attacked_occ(58, WHITE_C, occ_all)) {
                    push_move(60, 58, 0);
                }
            }
        }

        // Double check: only king moves are legal
        if (checkers & (checkers - 1)) return;

        // Compute pinned pieces for us
        uint64_t pinned = 0ULL;
        uint64_t pinners =
            (bq ? (bishop_atk(king_sq, occ[them]) & bq) : 0ULL) |
            (rq ? (rook_atk(king_sq, occ[them]) & rq) : 0ULL);
        while (pinners) {
            int psq = ctz64(pinners);
            pinners &= pinners - 1;
            uint64_t btw = BETWEEN_BB[king_sq][psq] & occ_all;
            if (btw && (btw & (btw - 1)) == 0 && (btw & own_occ)) {
                pinned |= btw;
            }
        }

        const uint64_t target_mask = checkers
                                         ? (BETWEEN_BB[king_sq][ctz64(checkers)] | checkers)
                                         : ~own_occ;

        // Pawns
        uint64_t pawns = pieces[us][PAWN];
        const int push_dir = (us == WHITE_C) ? 8 : -8;
        const int start_rank = (us == WHITE_C) ? 1 : 6;
        const int promo_rank = (us == WHITE_C) ? 6 : 1;
        while (pawns) {
            int sq = ctz64(pawns);
            pawns &= pawns - 1;
            int r = sq >> 3;
            uint64_t sq_mask = (pinned & (1ULL << sq)) ? (target_mask & LINE_BB[king_sq][sq]) : target_mask;

            int one = sq + push_dir;
            if (!(occ_all & (1ULL << one))) {
                if (sq_mask & (1ULL << one)) {
                    if (r == promo_rank) {
                        push_move(sq, one, 4);
                        push_move(sq, one, 3);
                        push_move(sq, one, 2);
                        push_move(sq, one, 1);
                    } else {
                        push_move(sq, one, 0);
                    }
                }
                if (r == start_rank) {
                    int two = one + push_dir;
                    if (!(occ_all & (1ULL << two)) && (sq_mask & (1ULL << two))) {
                        push_move(sq, two, 0);
                    }
                }
            }

            uint64_t cap_mask = PAWN_ATK[us][sq] & occ[them] & sq_mask;
            while (cap_mask) {
                int to_sq = ctz64(cap_mask);
                cap_mask &= cap_mask - 1;
                if (r == promo_rank) {
                    push_move(sq, to_sq, 4);
                    push_move(sq, to_sq, 3);
                    push_move(sq, to_sq, 2);
                    push_move(sq, to_sq, 1);
                } else {
                    push_move(sq, to_sq, 0);
                }
            }

            if (ep_square >= 0 && (PAWN_ATK[us][sq] & (1ULL << ep_square))) {
                Board nb = apply_unchecked(static_cast<uint8_t>(sq), static_cast<uint8_t>(ep_square), 0);
                if (!nb.is_sq_attacked(king_sq, them)) {
                    push_move(sq, ep_square, 0);
                }
            }
        }

        // Knights (pinned knights cannot move)
        uint64_t knights = pieces[us][KNIGHT] & ~pinned;
        while (knights) {
            int sq = ctz64(knights);
            knights &= knights - 1;
            uint64_t atk = KNIGHT_ATK[sq] & target_mask;
            while (atk) {
                int to_sq = ctz64(atk);
                atk &= atk - 1;
                push_move(sq, to_sq, 0);
            }
        }

        // Bishops
        uint64_t bishops = pieces[us][BISHOP];
        while (bishops) {
            int sq = ctz64(bishops);
            bishops &= bishops - 1;
            uint64_t atk = bishop_atk(sq, occ_all) & target_mask;
            if (pinned & (1ULL << sq)) atk &= LINE_BB[king_sq][sq];
            while (atk) {
                int to_sq = ctz64(atk);
                atk &= atk - 1;
                push_move(sq, to_sq, 0);
            }
        }

        // Rooks
        uint64_t rooks = pieces[us][ROOK];
        while (rooks) {
            int sq = ctz64(rooks);
            rooks &= rooks - 1;
            uint64_t atk = rook_atk(sq, occ_all) & target_mask;
            if (pinned & (1ULL << sq)) atk &= LINE_BB[king_sq][sq];
            while (atk) {
                int to_sq = ctz64(atk);
                atk &= atk - 1;
                push_move(sq, to_sq, 0);
            }
        }

        // Queens
        uint64_t queens = pieces[us][QUEEN];
        while (queens) {
            int sq = ctz64(queens);
            queens &= queens - 1;
            uint64_t atk = (bishop_atk(sq, occ_all) | rook_atk(sq, occ_all)) & target_mask;
            if (pinned & (1ULL << sq)) atk &= LINE_BB[king_sq][sq];
            while (atk) {
                int to_sq = ctz64(atk);
                atk &= atk - 1;
                push_move(sq, to_sq, 0);
            }
        }
    }

    bool has_legal_ep() const {
        if (ep_square < 0) return false;
        uint64_t candidates = PAWN_ATK[turn ^ 1][ep_square] & pieces[turn][PAWN];
        while (candidates) {
            int from_sq = ctz64(candidates);
            candidates &= candidates - 1;
            Board nb = apply_unchecked(static_cast<uint8_t>(from_sq), static_cast<uint8_t>(ep_square), 0);
            uint64_t kb = nb.pieces[turn][KING];
            if (kb && !nb.is_sq_attacked(ctz64(kb), turn ^ 1)) return true;
        }
        return false;
    }

    uint64_t zobrist() const {
        uint64_t h = ZOBRIST_CASTLE[castling & 15];
        if (turn == WHITE_C) h ^= ZOBRIST_TURN;
        for (int c = 0; c < 2; ++c) {
            for (int pt = 0; pt < 6; ++pt) {
                uint64_t bb = pieces[c][pt];
                while (bb) {
                    int sq = ctz64(bb);
                    bb &= bb - 1;
                    h ^= ZOBRIST_PSQ[c][pt][sq];
                }
            }
        }
        if (has_legal_ep()) {
            h ^= ZOBRIST_EP[ep_square];
        }
        return h;
    }

    HistoryFrame frame() const {
        HistoryFrame f{};
        for (int pt = 0; pt < 6; ++pt) {
            f.bb[pt] = pieces[WHITE_C][pt];
            f.bb[6 + pt] = pieces[BLACK_C][pt];
        }
        return f;
    }
};

struct State {
    Board board;
    std::array<HistoryFrame, HISTORY_LEN> history{};
    int history_len = 0;
    std::vector<uint64_t> rep_hashes;
    std::vector<Move> moves;
    uint64_t z_hash = 0;
    bool terminal = false;
    int8_t winner = -1;
    int rep_count = 1;

    static State initial() {
        State s;
        s.board = Board::initial();
        s.history[0] = s.board.frame();
        s.history_len = 1;
        s.z_hash = s.board.zobrist();
        s.rep_hashes.push_back(s.z_hash);
        s.finalize();
        return s;
    }

    static State from_fen(const std::string& fen) {
        State s;
        s.board = Board::from_fen(fen);
        s.history[0] = s.board.frame();
        s.history_len = 1;
        s.z_hash = s.board.zobrist();
        s.rep_hashes.push_back(s.z_hash);
        s.finalize();
        return s;
    }

    void finalize() {
        uint64_t cur_h = rep_hashes.back();
        int rc = 0;
        for (uint64_t h : rep_hashes) {
            if (h == cur_h) ++rc;
        }
        rep_count = rc;

        if (board.is_insufficient_material()) {
            terminal = true;
            winner = -1;
            moves.clear();
            return;
        }
        board.generate_legal_moves(moves);
        if (moves.empty()) {
            terminal = true;
            winner = board.in_check() ? static_cast<int8_t>(board.turn ^ 1) : -1;
            return;
        }
        if (board.halfmove_clock >= 100 || rep_count >= 3) {
            terminal = true;
            winner = -1;
            moves.clear();
            return;
        }
        terminal = false;
        winner = -1;
    }

    State apply_move(const Move& mv) const {
        State ns;
        ns.board = board.apply_unchecked(mv.from, mv.to, mv.promo);
        ns.history[0] = ns.board.frame();
        int keep = std::min(history_len, HISTORY_LEN - 1);
        for (int i = 0; i < keep; ++i) ns.history[i + 1] = history[i];
        ns.history_len = keep + 1;

        ns.z_hash = ns.board.zobrist();
        if (ns.board.halfmove_clock == 0 || ns.board.castling != board.castling) {
            ns.rep_hashes.reserve(1);
            ns.rep_hashes.push_back(ns.z_hash);
        } else {
            ns.rep_hashes.reserve(rep_hashes.size() + 1);
            ns.rep_hashes = rep_hashes;
            ns.rep_hashes.push_back(ns.z_hash);
        }
        ns.finalize();
        return ns;
    }

    State apply_action(int16_t action) const {
        for (const auto& mv : moves) {
            if (mv.action == action) return apply_move(mv);
        }
        throw std::runtime_error("illegal action in State::apply_action");
    }

    float outcome_for(int player) const {
        if (!terminal || winner < 0) return 0.0f;
        return (winner == player) ? 1.0f : -1.0f;
    }

    float terminal_value() const { return outcome_for(board.turn); }

    void encode_fp16(c10::Half* out_ptr) const {
        std::memset(out_ptr, 0, INPUT_CHANNELS * 64 * sizeof(c10::Half));
        const bool is_white = (board.turn == WHITE_C);
        const c10::Half one_h(1.0f);

        for (int f = 0; f < history_len; ++f) {
            const HistoryFrame& hf = history[f];
            c10::Half* f_base = out_ptr + f * 12 * 64;
            for (int p = 0; p < 12; ++p) {
                int dst_p = is_white ? p : (p < 6 ? p + 6 : p - 6);
                uint64_t bb = hf.bb[p];
                c10::Half* p_base = f_base + dst_p * 64;
                while (bb) {
                    int sq = ctz64(bb);
                    bb &= bb - 1;
                    int rank = sq >> 3;
                    int file = sq & 7;
                    int row = is_white ? (7 - rank) : rank;
                    int col = is_white ? file : (7 - file);
                    p_base[row * 8 + col] = one_h;
                }
            }
        }

        const int offset = HISTORY_LEN * 12;
        bool has_cap = false, has_promo = false, has_castle = false, has_ep = false;
        for (const auto& mv : moves) {
            int pt = board.piece_type_at(board.turn, mv.from);
            if (!has_cap && board.is_capture_move(mv.to, pt)) has_cap = true;
            if (!has_promo && mv.promo != 0) has_promo = true;
            if (!has_castle && pt == KING && std::abs(static_cast<int>(mv.to) - static_cast<int>(mv.from)) == 2) has_castle = true;
            if (!has_ep && pt == PAWN && mv.to == board.ep_square &&
                !(board.occ[board.turn ^ 1] & (1ULL << mv.to))) {
                has_ep = true;
            }
            if (has_cap && has_promo && has_castle && has_ep) break;
        }

        int us = board.turn;
        int them = us ^ 1;
        int own_nk = popcnt64(board.occ[us] & ~board.pieces[us][KING]);
        int opp_nk = popcnt64(board.occ[them] & ~board.pieces[them][KING]);

        float meta[23] = {
            (board.castling & (us == WHITE_C ? 1 : 4)) ? 1.0f : 0.0f,
            (board.castling & (us == WHITE_C ? 2 : 8)) ? 1.0f : 0.0f,
            (board.castling & (us == WHITE_C ? 4 : 1)) ? 1.0f : 0.0f,
            (board.castling & (us == WHITE_C ? 8 : 2)) ? 1.0f : 0.0f,
            0.0f,
            std::min(board.halfmove_clock / 100.0f, 1.0f),
            std::min(board.fullmove_number / 200.0f, 1.0f),
            board.in_check() ? 1.0f : 0.0f,
            (rep_count >= 2) ? 1.0f : 0.0f,
            is_white ? 1.0f : 0.0f,
            board.is_insufficient_material() ? 1.0f : 0.0f,
            0.0f,
            0.0f,
            std::min(static_cast<float>(moves.size()) / 64.0f, 1.0f),
            has_cap ? 1.0f : 0.0f,
            has_promo ? 1.0f : 0.0f,
            has_castle ? 1.0f : 0.0f,
            has_ep ? 1.0f : 0.0f,
            std::min(static_cast<float>(own_nk) / 15.0f, 1.0f),
            std::min(static_cast<float>(opp_nk) / 15.0f, 1.0f),
            1.0f,
            0.0f,
            0.0f,
        };

        for (int m = 0; m < 23; ++m) {
            if (meta[m] != 0.0f) {
                c10::Half val(meta[m]);
                c10::Half* dst = out_ptr + (offset + m) * 64;
                for (int i = 0; i < 64; ++i) dst[i] = val;
            }
        }
        if (board.ep_square >= 0) {
            int er = board.ep_square >> 3;
            int ef = board.ep_square & 7;
            int row = is_white ? (7 - er) : er;
            int col = is_white ? ef : (7 - ef);
            out_ptr[(offset + 4) * 64 + row * 8 + col] = one_h;
        }
    }
};

// -------------------- Node Arena & Direct-Mapped Transposition Cache --------------------

struct MCTSNode {
    State state;
    bool expanded = false;
    double total_n = 0.0;
    double value_est = 0.0;
    std::vector<float> raw_p;
    std::vector<float> p;
    std::vector<double> n;
    std::vector<double> q;
    std::vector<MCTSNode*> children;

    MCTSNode() = default;
    explicit MCTSNode(State s) : state(std::move(s)) {}

    void reset(State s) {
        state = std::move(s);
        expanded = false;
        total_n = 0.0;
        value_est = 0.0;
        raw_p.clear();
        p.clear();
        n.clear();
        q.clear();
        children.clear();
    }

    void init_edges(const float* priors_ptr) {
        size_t m = state.moves.size();
        raw_p.resize(m);
        p.resize(m);
        n.assign(m, 0.0);
        q.assign(m, 0.0);
        children.assign(m, nullptr);
        double total = 0.0;
        for (size_t i = 0; i < m; ++i) {
            float v = priors_ptr[i];
            if (std::isfinite(v) && v > 0.0f) total += v;
        }
        if (total <= 0.0 || !std::isfinite(total)) {
            float u = m > 0 ? (1.0f / static_cast<float>(m)) : 0.0f;
            for (size_t i = 0; i < m; ++i) raw_p[i] = p[i] = u;
        } else {
            double inv = 1.0 / total;
            for (size_t i = 0; i < m; ++i) {
                float v = (std::isfinite(priors_ptr[i]) && priors_ptr[i] > 0.0f)
                              ? static_cast<float>(priors_ptr[i] * inv)
                              : 0.0f;
                raw_p[i] = p[i] = v;
            }
        }
        expanded = true;
    }

    void add_root_noise(std::mt19937_64& rng, double alpha, double fraction) {
        if (!expanded || raw_p.empty()) return;
        std::gamma_distribution<double> gamma_dist(alpha, 1.0);
        std::vector<double> noise(raw_p.size());
        double sum = 0.0;
        for (size_t i = 0; i < noise.size(); ++i) {
            double g = gamma_dist(rng);
            noise[i] = g;
            sum += g;
        }
        if (sum <= 0.0) return;
        double one_minus = 1.0 - fraction;
        double inv = fraction / sum;
        for (size_t i = 0; i < raw_p.size(); ++i) {
            p[i] = static_cast<float>(one_minus * raw_p[i] + inv * noise[i]);
        }
    }
};

struct NodeArena {
    std::deque<MCTSNode> storage;
    std::vector<MCTSNode*> free_list;

    MCTSNode* alloc(State s) {
        if (!free_list.empty()) {
            MCTSNode* node = free_list.back();
            free_list.pop_back();
            node->reset(std::move(s));
            return node;
        }
        storage.emplace_back(std::move(s));
        return &storage.back();
    }

    void free_subtree(MCTSNode* root, MCTSNode* keep = nullptr) {
        if (!root || root == keep) return;
        std::vector<MCTSNode*> stack;
        stack.push_back(root);
        while (!stack.empty()) {
            MCTSNode* cur = stack.back();
            stack.pop_back();
            for (MCTSNode* ch : cur->children) {
                if (ch && ch != keep) stack.push_back(ch);
            }
            cur->children.clear();
            free_list.push_back(cur);
        }
    }
};

struct EvalCache {
    struct Entry {
        uint64_t hash = 0;
        uint16_t n_moves = 0;
        bool valid = false;
        float value = 0.0f;
        std::vector<float> priors;
    };
    static constexpr size_t SIZE = 32768;
    static constexpr size_t MASK = SIZE - 1;
    std::vector<Entry> table;

    EvalCache() : table(SIZE) {}

    bool lookup(uint64_t h, size_t n_moves, MCTSNode* dst) const {
        const Entry& e = table[h & MASK];
        if (!e.valid || e.hash != h || e.n_moves != n_moves || e.priors.size() != n_moves) {
            return false;
        }
        dst->init_edges(e.priors.data());
        dst->value_est = static_cast<double>(e.value);
        return true;
    }

    void insert(uint64_t h, size_t n_moves, const float* priors_ptr, float val) {
        Entry& e = table[h & MASK];
        e.hash = h;
        e.n_moves = static_cast<uint16_t>(n_moves);
        e.valid = true;
        e.value = val;
        e.priors.assign(priors_ptr, priors_ptr + n_moves);
    }
};

// -------------------- Reusable-Pinned C++ / LibTorch Inference Engine --------------------

struct ReusableEvalBuffers {
    bool is_cuda = false;
    int cap_batch = 0;
    int cap_legal = MAX_LEGAL;
    torch::Tensor obs_cpu;
    torch::Tensor legal_cpu;
    torch::Tensor lens_cpu;
    torch::Tensor priors_cpu;
    torch::Tensor values_cpu;

    void ensure(int batch, int max_l, bool cuda) {
        if (cuda == is_cuda && batch <= cap_batch && max_l <= cap_legal && obs_cpu.defined()) {
            return;
        }
        is_cuda = cuda;
        cap_batch = std::max(cap_batch, std::max(64, batch));
        cap_legal = std::max(cap_legal, std::max(MAX_LEGAL, max_l));
        auto pin_opts_h = torch::TensorOptions().dtype(torch::kFloat16).pinned_memory(cuda);
        auto pin_opts_i = torch::TensorOptions().dtype(torch::kInt64).pinned_memory(cuda);
        auto pin_opts_f = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(cuda);
        obs_cpu = torch::empty({cap_batch, INPUT_CHANNELS, 8, 8}, pin_opts_h);
        legal_cpu = torch::zeros({cap_batch, cap_legal}, pin_opts_i);
        lens_cpu = torch::empty({cap_batch}, pin_opts_i);
        priors_cpu = torch::empty({cap_batch, cap_legal}, pin_opts_f);
        values_cpu = torch::empty({cap_batch}, pin_opts_f);
    }
};

class JitInferenceRunner {
public:
    torch::jit::Module module;
    torch::Device device = torch::kCPU;
    torch::ScalarType eval_dtype = torch::kFloat32;
    bool channels_last = false;
    bool loaded = false;

    void load_from_bytes(
        const std::string& bytes,
        const std::string& device_str,
        const std::string& dtype_str,
        bool use_channels_last
    ) {
        std::istringstream iss(bytes);
        device = torch::Device(device_str);
        module = torch::jit::load(iss, device);
        module.eval();
        if (dtype_str == "bfloat16") eval_dtype = torch::kBFloat16;
        else if (dtype_str == "float16") eval_dtype = torch::kFloat16;
        else eval_dtype = torch::kFloat32;
        channels_last = use_channels_last && device.is_cuda();
        loaded = true;
    }

    void forward_masked_softmax(
        const torch::Tensor& obs_view,
        const torch::Tensor& legal_view,
        const torch::Tensor& lens_view,
        torch::Tensor& out_priors_view,
        torch::Tensor& out_values_view
    ) {
        c10::InferenceMode guard;
        torch::Tensor obs_dev = obs_view.to(device, /*non_blocking=*/device.is_cuda()).to(eval_dtype);
        if (channels_last) {
            obs_dev = obs_dev.contiguous(torch::MemoryFormat::ChannelsLast);
        }
        torch::Tensor legal_dev = legal_view.to(device, /*non_blocking=*/device.is_cuda());
        torch::Tensor lens_dev = lens_view.to(device, /*non_blocking=*/device.is_cuda());

        auto iv = module.forward({obs_dev}).toTuple();
        torch::Tensor logits = iv->elements()[0].toTensor().to(torch::kFloat32);
        torch::Tensor values = iv->elements()[1].toTensor().to(torch::kFloat32);

        int64_t max_l = legal_dev.size(1);
        torch::Tensor gathered = torch::gather(logits, 1, legal_dev);
        torch::Tensor col_idx = torch::arange(max_l, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0);
        torch::Tensor valid_mask = col_idx < lens_dev.unsqueeze(1);
        gathered = gathered.masked_fill(~valid_mask, -std::numeric_limits<float>::infinity());
        torch::Tensor priors = torch::softmax(gathered, 1);
        priors = torch::where(valid_mask, priors, 0.0f);
        priors = torch::nan_to_num(priors, 0.0);

        out_priors_view.copy_(priors.to(torch::kCPU), /*non_blocking=*/false);
        out_values_view.copy_(values.to(torch::kCPU), /*non_blocking=*/false);
    }
};

// -------------------- Double-Buffered MCTS Self-Play Pool --------------------

struct RecordedStep {
    torch::Tensor obs;        // (119, 8, 8) float16
    torch::Tensor legal_idx;  // (L,) int16
    torch::Tensor legal_prob; // (L,) float16
    float root_val;
    int player;
};

struct FinishedGame {
    std::vector<RecordedStep> steps;
    int winner;
    std::string reason;
};

struct EvalSlot {
    std::mutex mtx;
    std::condition_variable cv;
    bool ready = false;
    bool in_flight = false;
    std::vector<c10::Half> obs_buf;
    std::vector<int16_t> legal_buf;
    std::vector<int16_t> len_buf;
    int max_legal = 1;
    std::vector<float> priors_out;
    std::vector<float> values_out;
};

struct EvalCoordinator {
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<EvalSlot*> slots;
    std::deque<int> queue;
    int active_workers = 0;

    void submit_async(int slot_id, int max_l) {
        EvalSlot* slot = slots[slot_id];
        {
            std::lock_guard<std::mutex> slk(slot->mtx);
            slot->max_legal = max_l;
            slot->ready = false;
            slot->in_flight = true;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            queue.push_back(slot_id);
        }
        cv.notify_one();
    }

    void wait_slot(int slot_id) {
        EvalSlot* slot = slots[slot_id];
        if (!slot->in_flight) return;
        std::unique_lock<std::mutex> slk(slot->mtx);
        slot->cv.wait(slk, [&]() { return slot->ready; });
        slot->in_flight = false;
    }

    void mark_worker_done() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            --active_workers;
        }
        cv.notify_one();
    }
};

static int select_edge_idx(
    const MCTSNode& node,
    double c_puct,
    double fpu_reduction,
    bool is_root,
    double forced_k
) {
    size_t m = node.state.moves.size();
    if (m <= 1) return 0;
    double total_n = node.total_n;

    if (is_root && forced_k > 0.0 && total_n > 0.0) {
        for (size_t i = 0; i < m; ++i) {
            if (node.n[i] > 0.0) {
                double n_forced = std::sqrt(forced_k * static_cast<double>(node.p[i]) * total_n);
                if (node.n[i] < n_forced) return static_cast<int>(i);
            }
        }
    }

    double factor = c_puct * std::sqrt(total_n + 1.0);
    double fpu_val = (total_n > 0.0) ? (node.value_est - fpu_reduction) : node.value_est;
    int best_i = 0;
    double best_score = -1e18;
    for (size_t i = 0; i < m; ++i) {
        double ni = node.n[i];
        double qi = (ni > 0.0) ? node.q[i] : fpu_val;
        double score = qi + factor * static_cast<double>(node.p[i]) / (1.0 + ni);
        if (score > best_score) {
            best_score = score;
            best_i = static_cast<int>(i);
        }
    }
    return best_i;
}

static void compute_visit_probs(
    const MCTSNode& root,
    double temperature,
    bool policy_pruning,
    double c_puct,
    double forced_k,
    std::vector<float>& out_probs
) {
    size_t m = root.state.moves.size();
    out_probs.assign(m, 0.0f);
    if (m == 0) return;

    std::vector<double> eff_n(m);
    for (size_t i = 0; i < m; ++i) eff_n[i] = root.n[i];

    if (policy_pruning && forced_k > 0.0 && root.total_n > 0.0 && m > 1) {
        size_t best_i = 0;
        for (size_t i = 1; i < m; ++i) {
            if (eff_n[i] > eff_n[best_i]) best_i = i;
        }
        double factor = c_puct * std::sqrt(root.total_n + 1.0);
        double best_score = root.q[best_i] + factor * static_cast<double>(root.p[best_i]) / (1.0 + eff_n[best_i]);
        for (size_t i = 0; i < m; ++i) {
            if (i == best_i || eff_n[i] <= 0.0) continue;
            double n_forced = std::sqrt(forced_k * static_cast<double>(root.p[i]) * root.total_n);
            double denom = std::max(1e-6, best_score - root.q[i]);
            double target_n = (factor * static_cast<double>(root.p[i]) / denom) - 1.0;
            double pruned = std::max(0.0, std::min(eff_n[i], std::max(target_n, eff_n[i] - n_forced)));
            if (pruned <= 1.0) pruned = 0.0;
            eff_n[i] = pruned;
        }
    }

    double sum_n = 0.0;
    for (double v : eff_n) sum_n += v;
    if (sum_n <= 0.0) {
        float u = 1.0f / static_cast<float>(m);
        std::fill(out_probs.begin(), out_probs.end(), u);
        return;
    }

    if (temperature < 1e-3) {
        size_t best_i = 0;
        for (size_t i = 1; i < m; ++i) {
            if (eff_n[i] > eff_n[best_i]) best_i = i;
        }
        out_probs[best_i] = 1.0f;
        return;
    }

    double inv_t = 1.0 / temperature;
    double s_sum = 0.0;
    std::vector<double> scaled(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        if (eff_n[i] > 0.0) {
            double v = (inv_t == 1.0) ? eff_n[i] : std::pow(eff_n[i], inv_t);
            scaled[i] = v;
            s_sum += v;
        }
    }
    if (s_sum <= 0.0) {
        float u = 1.0f / static_cast<float>(m);
        std::fill(out_probs.begin(), out_probs.end(), u);
        return;
    }
    double inv_s = 1.0 / s_sum;
    for (size_t i = 0; i < m; ++i) out_probs[i] = static_cast<float>(scaled[i] * inv_s);
}

struct GameSlot {
    MCTSNode* root = nullptr;
    int ply = 0;
    int random_opening_target = 0;
    bool resign_allowed = false;
    int low_val_streak[2] = {0, 0};
    std::vector<RecordedStep> trajectory;
};

struct SelfPlayConfig {
    int num_games = 32;
    int concurrent_games = 32;
    int num_workers = 7;
    int simulations = 160;
    int fast_simulations = 32;
    double playout_cap_prob = 0.25;
    double c_puct = 1.5;
    double fpu_reduction = 0.25;
    double forced_playouts_k = 2.0;
    bool policy_pruning = true;
    int temperature_moves = 24;
    double temperature = 1.0;
    int max_plies = 300;
    bool tree_reuse = true;
    bool has_resign = false;
    double resign_threshold = -0.92;
    int resign_plies = 3;
    double resign_disable_prob = 0.1;
    int random_opening_plies = 0;
    double random_opening_prob = 0.0;
    int target_eval_batch = 512;
    double batch_coalesce_ms = 1.0;
    uint64_t seed = 7;
};

// Half-pool state machine enabling Pool A / Pool B CPU-GPU overlap
struct HalfPool {
    int slot_id = 0;
    std::vector<GameSlot> games;
    std::vector<bool> is_full;
    std::vector<int> budgets;
    int sim_idx = 0;
    int max_sims = 0;
    enum Stage { NEED_ROUND_INIT, WAIT_ROOTS, WAIT_LEAVES } stage = NEED_ROUND_INIT;

    std::vector<MCTSNode*> pending_nodes;
    int pending_max_l = 1;
    std::vector<std::vector<std::pair<MCTSNode*, int>>> paths;
};

static void worker_thread_fn(
    int wid,
    int num_games_w,
    int conc_w,
    const SelfPlayConfig& cfg,
    EvalCoordinator& coord,
    std::vector<FinishedGame>& out_games
) {
    std::mt19937_64 rng(cfg.seed + static_cast<uint64_t>(wid) * 1009ULL + 17ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    NodeArena arena;
    EvalCache cache;
    std::atomic<int> next_game{0};

    auto make_game = [&]() -> GameSlot {
        GameSlot gs;
        gs.root = arena.alloc(State::initial());
        gs.ply = 0;
        gs.resign_allowed = cfg.has_resign && (u01(rng) >= cfg.resign_disable_prob);
        if (cfg.random_opening_plies > 0 && u01(rng) < cfg.random_opening_prob) {
            std::uniform_int_distribution<int> r_dist(1, cfg.random_opening_plies);
            gs.random_opening_target = r_dist(rng);
        }
        return gs;
    };

    int games_assigned = 0;
    auto try_spawn_game = [&](GameSlot& out_gs) -> bool {
        if (games_assigned >= num_games_w) return false;
        ++games_assigned;
        out_gs = make_game();
        return true;
    };

    HalfPool pools[2];
    int conc_a = (conc_w >= 2) ? (conc_w / 2) : conc_w;
    int conc_b = conc_w - conc_a;
    pools[0].slot_id = wid * 2;
    pools[1].slot_id = wid * 2 + 1;
    for (int i = 0; i < conc_a; ++i) {
        GameSlot gs;
        if (try_spawn_game(gs)) pools[0].games.push_back(std::move(gs));
    }
    for (int i = 0; i < conc_b; ++i) {
        GameSlot gs;
        if (try_spawn_game(gs)) pools[1].games.push_back(std::move(gs));
    }

    const bool use_playout_cap = (cfg.playout_cap_prob > 0.0 && cfg.playout_cap_prob < 1.0 &&
                                  cfg.fast_simulations < cfg.simulations);
    std::vector<float> probs_tmp;
    out_games.reserve(num_games_w);

    auto submit_nodes_async = [&](HalfPool& hp, std::vector<MCTSNode*>& nodes) {
        hp.pending_nodes.clear();
        for (MCTSNode* nd : nodes) {
            if (!cache.lookup(nd->state.z_hash, nd->state.moves.size(), nd)) {
                hp.pending_nodes.push_back(nd);
            }
        }
        if (hp.pending_nodes.empty()) return false;
        EvalSlot* sl = coord.slots[hp.slot_id];
        int n = static_cast<int>(hp.pending_nodes.size());
        int max_l = 1;
        for (int i = 0; i < n; ++i) {
            int l = static_cast<int>(hp.pending_nodes[i]->state.moves.size());
            if (l > max_l) max_l = l;
        }
        hp.pending_max_l = max_l;
        sl->obs_buf.resize(static_cast<size_t>(n) * INPUT_CHANNELS * 64);
        sl->legal_buf.assign(static_cast<size_t>(n) * max_l, 0);
        sl->len_buf.resize(n);
        for (int i = 0; i < n; ++i) {
            const State& st = hp.pending_nodes[i]->state;
            st.encode_fp16(sl->obs_buf.data() + static_cast<size_t>(i) * INPUT_CHANNELS * 64);
            int l = static_cast<int>(st.moves.size());
            sl->len_buf[i] = static_cast<int16_t>(l);
            for (int j = 0; j < l; ++j) {
                sl->legal_buf[static_cast<size_t>(i) * max_l + j] = st.moves[j].action;
            }
        }
        coord.submit_async(hp.slot_id, max_l);
        return true;
    };

    auto finish_wait_nodes = [&](HalfPool& hp) {
        if (hp.pending_nodes.empty()) return;
        coord.wait_slot(hp.slot_id);
        EvalSlot* sl = coord.slots[hp.slot_id];
        int n = static_cast<int>(hp.pending_nodes.size());
        int max_l = hp.pending_max_l;
        for (int i = 0; i < n; ++i) {
            MCTSNode* nd = hp.pending_nodes[i];
            const float* pr = sl->priors_out.data() + static_cast<size_t>(i) * max_l;
            float val = sl->values_out[i];
            nd->init_edges(pr);
            nd->value_est = static_cast<double>(val);
            cache.insert(nd->state.z_hash, nd->state.moves.size(), pr, val);
        }
        hp.pending_nodes.clear();
    };

    auto finish_game = [&](GameSlot& gs, int winner, const std::string& reason) {
        FinishedGame fg;
        fg.winner = winner;
        fg.reason = reason;
        fg.steps = std::move(gs.trajectory);
        out_games.push_back(std::move(fg));
        arena.free_subtree(gs.root);
        gs.root = nullptr;
    };

    auto prepare_round_or_step = [&](HalfPool& hp) {
        while (!hp.games.empty()) {
            if (hp.stage == HalfPool::NEED_ROUND_INIT) {
                // Advance any random opening moves immediately
                std::vector<GameSlot> remaining;
                remaining.reserve(hp.games.size());
                for (auto& gs : hp.games) {
                    while (!gs.root->state.terminal && gs.ply < gs.random_opening_target) {
                        const auto& mvs = gs.root->state.moves;
                        std::uniform_int_distribution<size_t> mdist(0, mvs.size() - 1);
                        State nxt = gs.root->state.apply_move(mvs[mdist(rng)]);
                        arena.free_subtree(gs.root);
                        gs.root = arena.alloc(std::move(nxt));
                        gs.ply += 1;
                    }
                    if (gs.root->state.terminal || gs.ply >= cfg.max_plies) {
                        int w = gs.root->state.winner;
                        std::string r = gs.root->state.terminal ? (w >= 0 ? "win" : "draw") : "max_plies";
                        finish_game(gs, w, r);
                        GameSlot repl;
                        if (try_spawn_game(repl)) remaining.push_back(std::move(repl));
                    } else {
                        remaining.push_back(std::move(gs));
                    }
                }
                hp.games = std::move(remaining);
                if (hp.games.empty()) return;

                hp.is_full.assign(hp.games.size(), true);
                hp.budgets.assign(hp.games.size(), cfg.simulations);
                if (use_playout_cap) {
                    for (size_t i = 0; i < hp.games.size(); ++i) {
                        bool full = u01(rng) < cfg.playout_cap_prob;
                        hp.is_full[i] = full;
                        hp.budgets[i] = full ? cfg.simulations : cfg.fast_simulations;
                    }
                }
                hp.max_sims = *std::max_element(hp.budgets.begin(), hp.budgets.end());
                hp.sim_idx = 0;
                hp.paths.resize(hp.games.size());

                std::vector<MCTSNode*> unexp;
                for (auto& gs : hp.games) {
                    if (!gs.root->state.terminal && !gs.root->expanded) {
                        unexp.push_back(gs.root);
                    }
                }
                if (submit_nodes_async(hp, unexp)) {
                    hp.stage = HalfPool::WAIT_ROOTS;
                    return; // Yield so other pool can run while GPU computes!
                }
                hp.stage = HalfPool::WAIT_ROOTS;
                // Fallthrough immediately if all roots hit cache!
            }

            if (hp.stage == HalfPool::WAIT_ROOTS) {
                finish_wait_nodes(hp);
                for (auto& gs : hp.games) {
                    if (!gs.root->state.terminal) gs.root->add_root_noise(rng, 0.3, 0.25);
                }
                // Start sim 0
                std::vector<MCTSNode*> leaves;
                for (size_t i = 0; i < hp.games.size(); ++i) {
                    hp.paths[i].clear();
                    if (hp.sim_idx >= hp.budgets[i] || hp.games[i].root->state.terminal) continue;
                    MCTSNode* node = hp.games[i].root;
                    double fk = hp.is_full[i] ? cfg.forced_playouts_k : 0.0;
                    bool at_root = true;
                    while (node->expanded && !node->state.terminal) {
                        int idx = select_edge_idx(*node, cfg.c_puct, cfg.fpu_reduction, at_root, fk);
                        at_root = false;
                        hp.paths[i].push_back({node, idx});
                        if (!node->children[idx]) {
                            node->children[idx] = arena.alloc(node->state.apply_move(node->state.moves[idx]));
                        }
                        node = node->children[idx];
                    }
                    if (!node->state.terminal) leaves.push_back(node);
                }
                hp.stage = HalfPool::WAIT_LEAVES;
                if (submit_nodes_async(hp, leaves)) {
                    return; // Yield to other half-pool while GPU runs!
                }
            }

            if (hp.stage == HalfPool::WAIT_LEAVES) {
                finish_wait_nodes(hp);
                for (size_t i = 0; i < hp.games.size(); ++i) {
                    if (hp.paths[i].empty()) continue;
                    auto [last_p, last_idx] = hp.paths[i].back();
                    MCTSNode* leaf = last_p->children[last_idx];
                    double val = leaf->state.terminal ? static_cast<double>(leaf->state.terminal_value()) : leaf->value_est;
                    for (auto it = hp.paths[i].rbegin(); it != hp.paths[i].rend(); ++it) {
                        val = -val;
                        MCTSNode* par = it->first;
                        int idx = it->second;
                        double new_n = par->n[idx] + 1.0;
                        par->n[idx] = new_n;
                        par->total_n += 1.0;
                        par->q[idx] += (val - par->q[idx]) / new_n;
                    }
                }
                ++hp.sim_idx;
                if (hp.sim_idx < hp.max_sims) {
                    std::vector<MCTSNode*> leaves;
                    for (size_t i = 0; i < hp.games.size(); ++i) {
                        hp.paths[i].clear();
                        if (hp.sim_idx >= hp.budgets[i] || hp.games[i].root->state.terminal) continue;
                        MCTSNode* node = hp.games[i].root;
                        double fk = hp.is_full[i] ? cfg.forced_playouts_k : 0.0;
                        bool at_root = true;
                        while (node->expanded && !node->state.terminal) {
                            int idx = select_edge_idx(*node, cfg.c_puct, cfg.fpu_reduction, at_root, fk);
                            at_root = false;
                            hp.paths[i].push_back({node, idx});
                            if (!node->children[idx]) {
                                node->children[idx] = arena.alloc(node->state.apply_move(node->state.moves[idx]));
                            }
                            node = node->children[idx];
                        }
                        if (!node->state.terminal) leaves.push_back(node);
                    }
                    if (submit_nodes_async(hp, leaves)) {
                        return; // Yield!
                    }
                    continue;
                }

                // All sims done for this round -> apply move & advance games
                std::vector<GameSlot> next_games;
                next_games.reserve(hp.games.size());
                for (size_t i = 0; i < hp.games.size(); ++i) {
                    GameSlot& gs = hp.games[i];
                    MCTSNode* root = gs.root;
                    int resigned_winner = -1;
                    if (gs.resign_allowed && root->expanded && !root->q.empty()) {
                        double best_q = *std::max_element(root->q.begin(), root->q.end());
                        int turn = root->state.board.turn;
                        if (best_q < cfg.resign_threshold && root->value_est < cfg.resign_threshold) {
                            gs.low_val_streak[turn] += 1;
                        } else {
                            gs.low_val_streak[turn] = 0;
                        }
                        if (gs.low_val_streak[turn] >= cfg.resign_plies) resigned_winner = turn ^ 1;
                    }
                    if (resigned_winner >= 0) {
                        finish_game(gs, resigned_winner, "resign");
                        GameSlot repl;
                        if (try_spawn_game(repl)) next_games.push_back(std::move(repl));
                        continue;
                    }

                    double tau = (gs.ply < cfg.temperature_moves) ? cfg.temperature : 0.0;
                    bool prune = cfg.policy_pruning && hp.is_full[i];
                    compute_visit_probs(*root, tau, prune, cfg.c_puct, hp.is_full[i] ? cfg.forced_playouts_k : 0.0, probs_tmp);
                    int picked_idx = 0;
                    if (probs_tmp.size() > 1) {
                        std::discrete_distribution<int> pdist(probs_tmp.begin(), probs_tmp.end());
                        picked_idx = pdist(rng);
                    }

                    if (hp.is_full[i]) {
                        RecordedStep rec;
                        rec.obs = torch::empty({INPUT_CHANNELS, 8, 8}, torch::kFloat16);
                        root->state.encode_fp16(rec.obs.data_ptr<c10::Half>());
                        int64_t l_sz = static_cast<int64_t>(root->state.moves.size());
                        rec.legal_idx = torch::empty({l_sz}, torch::kInt16);
                        rec.legal_prob = torch::empty({l_sz}, torch::kFloat16);
                        int16_t* li_ptr = rec.legal_idx.data_ptr<int16_t>();
                        c10::Half* lp_ptr = rec.legal_prob.data_ptr<c10::Half>();
                        for (int64_t k = 0; k < l_sz; ++k) {
                            li_ptr[k] = root->state.moves[k].action;
                            lp_ptr[k] = c10::Half(probs_tmp[k]);
                        }
                        rec.root_val = static_cast<float>(root->value_est);
                        rec.player = root->state.board.turn;
                        gs.trajectory.push_back(std::move(rec));
                    }

                    MCTSNode* next_root = nullptr;
                    if (cfg.tree_reuse && root->children[picked_idx]) {
                        next_root = root->children[picked_idx];
                        arena.free_subtree(root, next_root);
                    } else {
                        next_root = arena.alloc(root->state.apply_move(root->state.moves[picked_idx]));
                        arena.free_subtree(root);
                    }
                    gs.root = next_root;
                    gs.ply += 1;

                    if (gs.root->state.terminal || gs.ply >= cfg.max_plies) {
                        int w = gs.root->state.winner;
                        std::string r = gs.root->state.terminal ? (w >= 0 ? "win" : "draw") : "max_plies";
                        finish_game(gs, w, r);
                        GameSlot repl;
                        if (try_spawn_game(repl)) next_games.push_back(std::move(repl));
                    } else {
                        next_games.push_back(std::move(gs));
                    }
                }
                hp.games = std::move(next_games);
                hp.stage = HalfPool::NEED_ROUND_INIT;
            }
        }
    };

    while (!pools[0].games.empty() || !pools[1].games.empty()) {
        if (!pools[0].games.empty()) prepare_round_or_step(pools[0]);
        if (!pools[1].games.empty()) prepare_round_or_step(pools[1]);
    }
    (void)next_game;
    coord.mark_worker_done();
}

// -------------------- Fast Multi-Threaded C++ PGN Parser --------------------

static bool parse_san_and_find_move(const Board& b, const std::vector<Move>& legal, const std::string& raw_tok, Move& out_mv) {
    if (raw_tok.empty()) return false;
    std::string tok = raw_tok;
    while (!tok.empty() && (tok.back() == '+' || tok.back() == '#' || tok.back() == '!' || tok.back() == '?')) {
        tok.pop_back();
    }
    if (tok.empty()) return false;

    if (tok == "O-O" || tok == "0-0") {
        uint8_t fsq = (b.turn == WHITE_C) ? 4 : 60;
        uint8_t tsq = (b.turn == WHITE_C) ? 6 : 62;
        for (const auto& mv : legal) {
            if (mv.from == fsq && mv.to == tsq && b.piece_type_at(b.turn, fsq) == KING) {
                out_mv = mv;
                return true;
            }
        }
        return false;
    }
    if (tok == "O-O-O" || tok == "0-0-0") {
        uint8_t fsq = (b.turn == WHITE_C) ? 4 : 60;
        uint8_t tsq = (b.turn == WHITE_C) ? 2 : 58;
        for (const auto& mv : legal) {
            if (mv.from == fsq && mv.to == tsq && b.piece_type_at(b.turn, fsq) == KING) {
                out_mv = mv;
                return true;
            }
        }
        return false;
    }

    uint8_t promo = 0;
    size_t eq_pos = tok.find('=');
    if (eq_pos != std::string::npos && eq_pos + 1 < tok.size()) {
        char pc = tok[eq_pos + 1];
        if (pc == 'Q' || pc == 'q') promo = 4;
        else if (pc == 'R' || pc == 'r') promo = 3;
        else if (pc == 'B' || pc == 'b') promo = 2;
        else if (pc == 'N' || pc == 'n') promo = 1;
        tok = tok.substr(0, eq_pos);
    }
    if (tok.size() < 2) return false;
    char tf_c = tok[tok.size() - 2];
    char tr_c = tok[tok.size() - 1];
    if (tf_c < 'a' || tf_c > 'h' || tr_c < '1' || tr_c > '8') return false;
    uint8_t to_sq = static_cast<uint8_t>(((tr_c - '1') << 3) | (tf_c - 'a'));
    std::string prefix = tok.substr(0, tok.size() - 2);

    int pt = PAWN;
    size_t p_idx = 0;
    if (!prefix.empty()) {
        char c0 = prefix[0];
        if (c0 == 'N') { pt = KNIGHT; p_idx = 1; }
        else if (c0 == 'B') { pt = BISHOP; p_idx = 1; }
        else if (c0 == 'R') { pt = ROOK; p_idx = 1; }
        else if (c0 == 'Q') { pt = QUEEN; p_idx = 1; }
        else if (c0 == 'K') { pt = KING; p_idx = 1; }
    }

    int req_file = -1, req_rank = -1;
    for (size_t i = p_idx; i < prefix.size(); ++i) {
        char c = prefix[i];
        if (c == 'x') continue;
        if (c >= 'a' && c <= 'h') req_file = c - 'a';
        else if (c >= '1' && c <= '8') req_rank = c - '1';
    }

    for (const auto& mv : legal) {
        if (mv.to != to_sq || mv.promo != promo) continue;
        if (b.piece_type_at(b.turn, mv.from) != pt) continue;
        if (req_file >= 0 && (mv.from & 7) != req_file) continue;
        if (req_rank >= 0 && (mv.from >> 3) != req_rank) continue;
        out_mv = mv;
        return true;
    }
    return false;
}

static bool extract_header(const std::string& text, const std::string& key, std::string& val) {
    std::string pat = "[" + key + " \"";
    size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    size_t end = text.find('"', pos);
    if (end == std::string::npos) return false;
    val = text.substr(pos, end - pos);
    return true;
}

py::tuple cpp_parse_pgn_batch(
    const std::vector<std::string>& game_texts,
    int min_elo,
    int skip_opening_plies,
    int sample_stride,
    int max_samples,
    int num_workers
) {
    init_tables();
    int total_games = static_cast<int>(game_texts.size());
    int W = std::max(1, std::min(num_workers, std::max(1, total_games)));
    sample_stride = std::max(1, sample_stride);

    struct ParsedChunk {
        std::vector<c10::Half> obs;
        std::vector<int64_t> actions;
        std::vector<float> values;
    };
    std::vector<ParsedChunk> chunks(W);
    std::atomic<int> next_idx{0};
    std::atomic<int> total_collected{0};

    auto worker = [&](int wid) {
        ParsedChunk& out = chunks[wid];
        while (true) {
            if (max_samples > 0 && total_collected.load(std::memory_order_relaxed) >= max_samples) break;
            int gidx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (gidx >= total_games) break;
            const std::string& txt = game_texts[gidx];

            std::string variant;
            if (extract_header(txt, "Variant", variant) && !variant.empty() && variant != "Standard") continue;

            std::string res_str;
            if (!extract_header(txt, "Result", res_str)) continue;
            float white_val = 0.0f;
            if (res_str == "1-0") white_val = 1.0f;
            else if (res_str == "0-1") white_val = -1.0f;
            else if (res_str == "1/2-1/2") white_val = 0.0f;
            else continue;

            if (min_elo > 0) {
                std::string we, be;
                if (!extract_header(txt, "WhiteElo", we) || !extract_header(txt, "BlackElo", be)) continue;
                try {
                    int w_elo = std::stoi(we);
                    int b_elo = std::stoi(be);
                    if (std::min(w_elo, b_elo) < min_elo) continue;
                } catch (...) {
                    continue;
                }
            }

            // Find end of header lines (lines starting with '[')
            size_t mstart = 0;
            while (mstart < txt.size()) {
                while (mstart < txt.size() &&
                       (txt[mstart] == ' ' || txt[mstart] == '\t' || txt[mstart] == '\r' || txt[mstart] == '\n')) {
                    ++mstart;
                }
                if (mstart < txt.size() && txt[mstart] == '[') {
                    size_t eol = txt.find('\n', mstart);
                    mstart = (eol == std::string::npos) ? txt.size() : (eol + 1);
                } else {
                    break;
                }
            }

            State st = State::initial();
            int ply = 0;
            size_t i = mstart;
            size_t N = txt.size();
            int rav_depth = 0;
            bool in_brace = false;
            std::string tok;

            auto process_tok = [&](const std::string& t) -> bool {
                if (t.empty()) return true;
                if (t == "1-0" || t == "0-1" || t == "1/2-1/2" || t == "*") return false;
                if (t[0] == '$') return true;
                if (t.back() == '.' || (t[0] >= '0' && t[0] <= '9' && t != "0-0" && t != "0-0-0")) {
                    // Could be e.g. "1.e4" without space!
                    size_t dot = t.rfind('.');
                    if (dot == std::string::npos || dot + 1 >= t.size()) return true;
                    std::string after = t.substr(dot + 1);
                    if (st.terminal) return false;
                    Move mv{};
                    if (!parse_san_and_find_move(st.board, st.moves, after, mv)) return false;
                    if (ply >= skip_opening_plies && (ply - skip_opening_plies) % sample_stride == 0) {
                        size_t old_sz = out.obs.size();
                        out.obs.resize(old_sz + INPUT_CHANNELS * 64);
                        st.encode_fp16(out.obs.data() + old_sz);
                        out.actions.push_back(static_cast<int64_t>(mv.action));
                        out.values.push_back((st.board.turn == WHITE_C) ? white_val : -white_val);
                        total_collected.fetch_add(1, std::memory_order_relaxed);
                    }
                    st = st.apply_move(mv);
                    ++ply;
                    return true;
                }
                if (st.terminal) return false;
                Move mv{};
                if (!parse_san_and_find_move(st.board, st.moves, t, mv)) return false;
                if (ply >= skip_opening_plies && (ply - skip_opening_plies) % sample_stride == 0) {
                    size_t old_sz = out.obs.size();
                    out.obs.resize(old_sz + INPUT_CHANNELS * 64);
                    st.encode_fp16(out.obs.data() + old_sz);
                    out.actions.push_back(static_cast<int64_t>(mv.action));
                    out.values.push_back((st.board.turn == WHITE_C) ? white_val : -white_val);
                    total_collected.fetch_add(1, std::memory_order_relaxed);
                }
                st = st.apply_move(mv);
                ++ply;
                return true;
            };

            while (i < N) {
                char c = txt[i++];
                if (in_brace) {
                    if (c == '}') in_brace = false;
                    continue;
                }
                if (c == ';') {
                    while (i < N && txt[i] != '\n') ++i;
                    continue;
                }
                if (c == '{') {
                    if (!tok.empty() && rav_depth == 0) {
                        if (!process_tok(tok)) break;
                        tok.clear();
                    }
                    in_brace = true;
                    continue;
                }
                if (c == '(') {
                    if (!tok.empty() && rav_depth == 0) {
                        if (!process_tok(tok)) break;
                        tok.clear();
                    }
                    ++rav_depth;
                    continue;
                }
                if (c == ')') {
                    if (rav_depth > 0) --rav_depth;
                    continue;
                }
                if (rav_depth > 0) continue;
                if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                    if (!tok.empty()) {
                        if (!process_tok(tok)) break;
                        tok.clear();
                        if (max_samples > 0 && total_collected.load(std::memory_order_relaxed) >= max_samples) break;
                    }
                } else {
                    tok.push_back(c);
                }
            }
            if (!tok.empty() && rav_depth == 0 && !in_brace) {
                process_tok(tok);
            }
        }
    };

    {
        py::gil_scoped_release release;
        std::vector<std::thread> threads;
        threads.reserve(W);
        for (int w = 0; w < W; ++w) threads.emplace_back(worker, w);
        for (auto& th : threads) th.join();
    }

    int64_t total_n = 0;
    for (const auto& c : chunks) total_n += static_cast<int64_t>(c.actions.size());
    if (max_samples > 0 && total_n > max_samples) total_n = max_samples;

    torch::Tensor states_t = torch::empty({total_n, INPUT_CHANNELS, 8, 8}, torch::kFloat16);
    torch::Tensor actions_t = torch::empty({total_n}, torch::kInt64);
    torch::Tensor values_t = torch::empty({total_n}, torch::kFloat32);

    c10::Half* s_dst = states_t.data_ptr<c10::Half>();
    int64_t* a_dst = actions_t.data_ptr<int64_t>();
    float* v_dst = values_t.data_ptr<float>();

    int64_t cursor = 0;
    for (const auto& c : chunks) {
        int64_t take = std::min(static_cast<int64_t>(c.actions.size()), total_n - cursor);
        if (take <= 0) break;
        std::memcpy(s_dst + cursor * INPUT_CHANNELS * 64, c.obs.data(), static_cast<size_t>(take) * INPUT_CHANNELS * 64 * sizeof(c10::Half));
        std::memcpy(a_dst + cursor, c.actions.data(), static_cast<size_t>(take) * sizeof(int64_t));
        std::memcpy(v_dst + cursor, c.values.data(), static_cast<size_t>(take) * sizeof(float));
        cursor += take;
    }
    return py::make_tuple(states_t, actions_t, values_t);
}

// -------------------- Python Test Helpers & Self-Play Entry Point --------------------

std::vector<int> cpp_legal_actions(const std::string& fen) {
    State st = State::from_fen(fen);
    std::vector<int> out;
    out.reserve(st.moves.size());
    for (const auto& m : st.moves) out.push_back(m.action);
    return out;
}

bool cpp_is_terminal(const std::string& fen) { return State::from_fen(fen).terminal; }

torch::Tensor cpp_encode_fen(const std::string& fen) {
    State st = State::from_fen(fen);
    torch::Tensor t = torch::empty({INPUT_CHANNELS, 8, 8}, torch::kFloat16);
    st.encode_fp16(t.data_ptr<c10::Half>());
    return t.to(torch::kFloat32);
}

py::tuple cpp_play_actions(const std::vector<int>& actions) {
    State st = State::initial();
    for (int act : actions) st = st.apply_action(static_cast<int16_t>(act));
    torch::Tensor t = torch::empty({INPUT_CHANNELS, 8, 8}, torch::kFloat16);
    st.encode_fp16(t.data_ptr<c10::Half>());
    std::vector<int> legal;
    legal.reserve(st.moves.size());
    for (const auto& m : st.moves) legal.push_back(m.action);
    return py::make_tuple(t.to(torch::kFloat32), legal, st.terminal, static_cast<int>(st.winner));
}

uint64_t cpp_perft(const std::string& fen, int depth) {
    struct Rec {
        static uint64_t go(const Board& b, int d) {
            if (d == 0) return 1;
            std::vector<Move> mvs;
            b.generate_legal_moves(mvs);
            if (d == 1) return mvs.size();
            uint64_t nodes = 0;
            for (const auto& mv : mvs) nodes += go(b.apply_unchecked(mv.from, mv.to, mv.promo), d - 1);
            return nodes;
        }
    };
    return Rec::go(Board::from_fen(fen), depth);
}

static ReusableEvalBuffers* get_global_pinned() {
    static auto* ptr = new ReusableEvalBuffers();
    return ptr;
}

static JitInferenceRunner* get_global_jit() {
    static auto* ptr = new JitInferenceRunner();
    return ptr;
}

void cpp_release_resources() {
    auto* pinned = get_global_pinned();
    pinned->obs_cpu = torch::Tensor();
    pinned->legal_cpu = torch::Tensor();
    pinned->lens_cpu = torch::Tensor();
    pinned->priors_cpu = torch::Tensor();
    pinned->values_cpu = torch::Tensor();
    pinned->cap_batch = 0;

    auto* jit = get_global_jit();
    jit->module = torch::jit::Module();
    jit->loaded = false;
}

void cpp_load_jit_model(
    const std::string& model_bytes,
    const std::string& device_str,
    const std::string& dtype_str,
    bool use_channels_last
) {
    get_global_jit()->load_from_bytes(model_bytes, device_str, dtype_str, use_channels_last);
}

py::list cpp_run_self_play(
    py::object eval_fn_obj,
    bool use_cpp_jit,
    bool is_cuda,
    int num_games,
    int concurrent_games,
    int num_workers,
    int simulations,
    int fast_simulations,
    double playout_cap_prob,
    double c_puct,
    double fpu_reduction,
    double forced_playouts_k,
    bool policy_pruning,
    int temperature_moves,
    double temperature,
    int max_plies,
    bool tree_reuse,
    py::object resign_threshold_obj,
    int resign_plies,
    double resign_disable_prob,
    int random_opening_plies,
    double random_opening_prob,
    int target_eval_batch,
    double batch_coalesce_ms,
    uint64_t seed
) {
    init_tables();
    if (use_cpp_jit && !get_global_jit()->loaded) {
        throw std::runtime_error("use_cpp_jit=True but no TorchScript model loaded");
    }

    SelfPlayConfig cfg;
    cfg.num_games = std::max(1, num_games);
    cfg.concurrent_games = std::max(1, std::min(concurrent_games, cfg.num_games));
    cfg.num_workers = std::max(1, std::min(num_workers, cfg.num_games));
    cfg.simulations = std::max(1, simulations);
    cfg.fast_simulations = std::max(1, fast_simulations);
    cfg.playout_cap_prob = playout_cap_prob;
    cfg.c_puct = c_puct;
    cfg.fpu_reduction = fpu_reduction;
    cfg.forced_playouts_k = forced_playouts_k;
    cfg.policy_pruning = policy_pruning;
    cfg.temperature_moves = temperature_moves;
    cfg.temperature = temperature;
    cfg.max_plies = max_plies;
    cfg.tree_reuse = tree_reuse;
    if (!resign_threshold_obj.is_none()) {
        cfg.has_resign = true;
        cfg.resign_threshold = resign_threshold_obj.cast<double>();
    }
    cfg.resign_plies = resign_plies;
    cfg.resign_disable_prob = resign_disable_prob;
    cfg.random_opening_plies = random_opening_plies;
    cfg.random_opening_prob = random_opening_prob;
    cfg.target_eval_batch = std::max(1, target_eval_batch);
    cfg.batch_coalesce_ms = std::max(0.0, batch_coalesce_ms);
    cfg.seed = seed;

    int W = cfg.num_workers;
    std::vector<int> games_per_w(W);
    for (int i = 0; i < W; ++i) {
        games_per_w[i] = cfg.num_games / W + (i < (cfg.num_games % W) ? 1 : 0);
    }
    int conc_per_w = std::max(1, (cfg.concurrent_games + W - 1) / W);

    EvalCoordinator coord;
    int total_slots = W * 2;
    std::vector<std::unique_ptr<EvalSlot>> slot_owners(total_slots);
    coord.slots.resize(total_slots);
    for (int i = 0; i < total_slots; ++i) {
        slot_owners[i] = std::make_unique<EvalSlot>();
        coord.slots[i] = slot_owners[i].get();
    }
    coord.active_workers = W;

    std::vector<std::vector<FinishedGame>> per_worker_games(W);
    std::vector<std::thread> threads;
    threads.reserve(W);

    py::function eval_fn;
    if (!use_cpp_jit) {
        eval_fn = eval_fn_obj.cast<py::function>();
    }

    {
        py::gil_scoped_release release;
        for (int i = 0; i < W; ++i) {
            threads.emplace_back(
                worker_thread_fn,
                i,
                games_per_w[i],
                conc_per_w,
                std::cref(cfg),
                std::ref(coord),
                std::ref(per_worker_games[i])
            );
        }

        std::vector<int> batch_sids;
        while (true) {
            batch_sids.clear();
            int total_b = 0;
            int max_l = 1;
            {
                std::unique_lock<std::mutex> lk(coord.mtx);
                coord.cv.wait(lk, [&]() { return !coord.queue.empty() || coord.active_workers == 0; });
                if (coord.queue.empty() && coord.active_workers == 0) break;
                while (!coord.queue.empty() && total_b < cfg.target_eval_batch) {
                    int sid = coord.queue.front();
                    coord.queue.pop_front();
                    batch_sids.push_back(sid);
                    total_b += static_cast<int>(coord.slots[sid]->len_buf.size());
                    max_l = std::max(max_l, coord.slots[sid]->max_legal);
                }
                if (cfg.batch_coalesce_ms > 0.0 && coord.active_workers > 1 &&
                    static_cast<int>(batch_sids.size()) < coord.active_workers &&
                    total_b < cfg.target_eval_batch) {
                    auto deadline = std::chrono::steady_clock::now() +
                                    std::chrono::microseconds(static_cast<int64_t>(cfg.batch_coalesce_ms * 1000.0));
                    while (static_cast<int>(batch_sids.size()) < coord.active_workers &&
                           total_b < cfg.target_eval_batch) {
                        if (!coord.cv.wait_until(lk, deadline, [&]() {
                                return !coord.queue.empty() || coord.active_workers == 0;
                            })) {
                            break;
                        }
                        if (coord.queue.empty() && coord.active_workers == 0) break;
                        while (!coord.queue.empty() && total_b < cfg.target_eval_batch) {
                            int sid = coord.queue.front();
                            coord.queue.pop_front();
                            batch_sids.push_back(sid);
                            total_b += static_cast<int>(coord.slots[sid]->len_buf.size());
                            max_l = std::max(max_l, coord.slots[sid]->max_legal);
                        }
                    }
                }
            }

            if (batch_sids.empty()) continue;

            auto* pinned = get_global_pinned();
            pinned->ensure(total_b, max_l, is_cuda);
            torch::Tensor obs_view = pinned->obs_cpu.narrow(0, 0, total_b);
            torch::Tensor legal_view = pinned->legal_cpu.narrow(0, 0, total_b).narrow(1, 0, max_l);
            torch::Tensor lens_view = pinned->lens_cpu.narrow(0, 0, total_b);
            legal_view.zero_();

            c10::Half* obs_dst = obs_view.data_ptr<c10::Half>();
            int64_t* leg_dst = legal_view.data_ptr<int64_t>();
            int64_t* len_dst = lens_view.data_ptr<int64_t>();

            int row = 0;
            for (int sid : batch_sids) {
                const EvalSlot* sl = coord.slots[sid];
                int n = static_cast<int>(sl->len_buf.size());
                int sl_l = sl->max_legal;
                std::memcpy(obs_dst + static_cast<size_t>(row) * INPUT_CHANNELS * 64,
                            sl->obs_buf.data(),
                            static_cast<size_t>(n) * INPUT_CHANNELS * 64 * sizeof(c10::Half));
                for (int i = 0; i < n; ++i) {
                    int li = sl->len_buf[i];
                    len_dst[row + i] = li;
                    for (int j = 0; j < li; ++j) {
                        leg_dst[static_cast<size_t>(row + i) * max_l + j] = sl->legal_buf[static_cast<size_t>(i) * sl_l + j];
                    }
                }
                row += n;
            }

            torch::Tensor out_priors_view = pinned->priors_cpu.narrow(0, 0, total_b).narrow(1, 0, max_l);
            torch::Tensor out_values_view = pinned->values_cpu.narrow(0, 0, total_b);

            if (use_cpp_jit) {
                get_global_jit()->forward_masked_softmax(
                    obs_view, legal_view, lens_view, out_priors_view, out_values_view
                );
            } else {
                py::gil_scoped_acquire acquire;
                py::tuple res = eval_fn(obs_view, legal_view, lens_view).cast<py::tuple>();
                out_priors_view.copy_(res[0].cast<torch::Tensor>().to(torch::kCPU, torch::kFloat32));
                out_values_view.copy_(res[1].cast<torch::Tensor>().to(torch::kCPU, torch::kFloat32));
            }

            const float* pr_ptr = out_priors_view.data_ptr<float>();
            const float* vl_ptr = out_values_view.data_ptr<float>();
            int64_t p_stride = out_priors_view.stride(0);
            int cursor = 0;
            for (int sid : batch_sids) {
                EvalSlot* sl = coord.slots[sid];
                int n = static_cast<int>(sl->len_buf.size());
                int sl_l = sl->max_legal;
                sl->priors_out.resize(static_cast<size_t>(n) * sl_l);
                sl->values_out.resize(n);
                for (int i = 0; i < n; ++i) {
                    std::memcpy(sl->priors_out.data() + static_cast<size_t>(i) * sl_l,
                                pr_ptr + static_cast<int64_t>(cursor + i) * p_stride,
                                static_cast<size_t>(sl_l) * sizeof(float));
                    sl->values_out[i] = vl_ptr[cursor + i];
                }
                cursor += n;
                {
                    std::lock_guard<std::mutex> slk(sl->mtx);
                    sl->ready = true;
                }
                sl->cv.notify_one();
            }
        }

        for (auto& th : threads) th.join();
    }

    py::list out;
    for (int w = 0; w < W; ++w) {
        for (auto& fg : per_worker_games[w]) {
            py::list samples;
            for (auto& step : fg.steps) {
                double outcome = 0.0;
                if (fg.winner >= 0) outcome = (step.player == fg.winner) ? 1.0 : -1.0;
                samples.append(py::make_tuple(step.obs, step.legal_idx, step.legal_prob, outcome, static_cast<double>(step.root_val)));
            }
            py::object winner_obj = (fg.winner < 0) ? py::none() : py::cast(fg.winner == WHITE_C);
            out.append(py::make_tuple(samples, winner_obj, fg.reason));
        }
    }
    return out;
}

} // namespace az

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("legal_actions", &az::cpp_legal_actions, "Return legal AlphaZero action indices for FEN");
    m.def("is_terminal", &az::cpp_is_terminal, "Return whether FEN is terminal");
    m.def("encode_fen", &az::cpp_encode_fen, "Return canonical 119x8x8 tensor for FEN");
    m.def("play_actions", &az::cpp_play_actions, "Play AlphaZero actions from initial board and return (obs, legal, terminal, winner)");
    m.def("perft", &az::cpp_perft, "Compute exact legal-move perft count");
    m.def("parse_pgn_batch", &az::cpp_parse_pgn_batch, "Multi-threaded C++ SAN PGN parser and 119x8x8 encoder");
    m.def("load_jit_model", &az::cpp_load_jit_model, "Load serialized TorchScript model into C++ inference runner");
    m.def("release_resources", &az::cpp_release_resources, "Release cached pinned and TorchScript CUDA tensors before exit");
    m.def("run_self_play", &az::cpp_run_self_play, "Run double-buffered multi-threaded C++ MCTS self-play pool");
}
