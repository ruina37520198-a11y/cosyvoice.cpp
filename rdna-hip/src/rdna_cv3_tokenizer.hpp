#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// ============================================================================
// Standalone Qwen2 / CosyVoice3 Byte-Level BPE Tokenizer (reads .rcv3 tok_blob)
// Zero external dependencies (no ICU, no PCRE); exact UTF-8 + GPT-2 byte-encoder!
// ============================================================================
struct Rcv3Tokenizer {
    std::vector<std::string> id_to_token;
    std::vector<int32_t>     token_types; // 1=normal, 3=control/special
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> special_to_id;
    std::vector<std::string> special_sorted; // longest-first for greedy matching
    std::unordered_map<std::string, int32_t> bpe_ranks;
    std::string byte_to_utf8[256];

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_encoder() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
            byte_to_utf8[b] = cp_to_utf8(cp);
        }
    }

    void load_from_blob(const uint8_t* blob, size_t blob_len) {
        if (!blob || blob_len < 12)
            throw std::runtime_error("Tokenizer blob truncated (header)");
        init_byte_encoder();
        id_to_token.clear();
        token_types.clear();
        token_to_id.clear();
        special_to_id.clear();
        special_sorted.clear();
        bpe_ranks.clear();

        const uint8_t* p = blob;
        const uint8_t* end = blob + blob_len;
        auto need = [&](size_t n) {
            if (n > static_cast<size_t>(end - p))
                throw std::runtime_error("Tokenizer blob truncated");
        };
        auto rd_u32 = [&]() -> uint32_t { need(4); uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
        auto rd_i32 = [&]() -> int32_t  { need(4); int32_t v;  std::memcpy(&v, p, 4); p += 4; return v; };

        uint32_t n_vocab = rd_u32();
        uint32_t n_merges = rd_u32();
        uint32_t regex_len = rd_u32();
        if (n_vocab == 0 || n_vocab > 2000000u || n_merges > 2000000u)
            throw std::runtime_error("Tokenizer blob unreasonable vocab/merges count");
        need(regex_len);
        p += regex_len; // skip regex string

        id_to_token.resize(n_vocab);
        token_types.resize(n_vocab);
        token_to_id.reserve(n_vocab * 2);

        for (uint32_t i = 0; i < n_vocab; ++i) {
            int32_t tp = rd_i32();
            uint32_t len = rd_u32();
            need(len);
            std::string tok(reinterpret_cast<const char*>(p), len);
            p += len;
            id_to_token[i] = tok;
            token_types[i] = tp;
            token_to_id[tok] = static_cast<int32_t>(i);
            if (tp == 3 && !tok.empty()) {
                special_to_id[tok] = static_cast<int32_t>(i);
                special_sorted.push_back(tok);
            }
        }
        std::sort(special_sorted.begin(), special_sorted.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

        bpe_ranks.reserve(n_merges * 2);
        for (uint32_t i = 0; i < n_merges; ++i) {
            uint32_t len = rd_u32();
            need(len);
            std::string m(reinterpret_cast<const char*>(p), len);
            p += len;
            bpe_ranks[m] = static_cast<int32_t>(i);
        }
    }

    static uint32_t decode_utf8(std::string_view s, size_t i, size_t& len) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) { len = 1; return b0; }
        if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            len = 2;
            return ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i+1]) & 0x3Fu);
        }
        if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            len = 3;
            return ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i+1]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i+2]) & 0x3Fu);
        }
        if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            len = 4;
            return ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i+1]) & 0x3Fu) << 12)
                 | ((static_cast<uint8_t>(s[i+2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i+3]) & 0x3Fu);
        }
        len = 1;
        return b0;
    }

    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true; // Latin-1..IPA
        if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek & Cyrillic
        if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Extended Additional
        if (cp == 0x3005 || cp == 0x3031 || cp == 0x3032 || cp == 0x303B || cp == 0x303C) return true; // 々, CJK iteration
        if (cp >= 0x3041 && cp <= 0x3096) return true; // Hiragana
        if (cp >= 0x309D && cp <= 0x309F) return true; // Hiragana iteration
        if (cp >= 0x30A1 && cp <= 0x30FA) return true; // Katakana
        if (cp >= 0x30FC && cp <= 0x30FF) return true; // ー, Katakana iteration
        if (cp >= 0x31F0 && cp <= 0x31FF) return true; // Katakana Phonetic Extensions
        if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
        if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
        if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compatibility
        if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A)) return true; // Fullwidth Latin
        if (cp >= 0xFF66 && cp <= 0xFF9F) return true; // Halfwidth Katakana
        if (cp >= 0x20000 && cp <= 0x323AF) return true; // CJK Ext B..G
        return false;
    }

    static bool is_digit(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
    }

    static bool is_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x3000;
    }

    // Qwen2 pre-tokenizer regex equivalent:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> qwen2_pretokenize(std::string_view text) {
        std::vector<std::string> out;
        size_t n = text.size();
        size_t i = 0;
        auto match_contraction = [&](size_t pos) -> size_t {
            if (pos + 1 >= n || text[pos] != '\'') return 0;
            auto lo = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; };
            char c1 = lo(text[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
            if (pos + 2 < n) {
                char c2 = lo(text[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
            }
            return 0;
        };

        while (i < n) {
            if (size_t cl = match_contraction(i)) {
                out.emplace_back(text.substr(i, cl));
                i += cl;
                continue;
            }
            size_t len = 0;
            uint32_t cp = decode_utf8(text, i, len);

            // Single digit \p{N}
            if (is_digit(cp)) {
                out.emplace_back(text.substr(i, len));
                i += len;
                continue;
            }

            // [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_letter(cp)) {
                size_t j = i + len;
                while (j < n) {
                    size_t l2 = 0;
                    uint32_t c2 = decode_utf8(text, j, l2);
                    if (!is_letter(c2)) break;
                    j += l2;
                }
                out.emplace_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && i + len < n) {
                size_t l2 = 0;
                uint32_t c2 = decode_utf8(text, i + len, l2);
                if (is_letter(c2)) {
                    size_t j = i + len + l2;
                    while (j < n) {
                        size_t l3 = 0;
                        uint32_t c3 = decode_utf8(text, j, l3);
                        if (!is_letter(c3)) break;
                        j += l3;
                    }
                    out.emplace_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            //  ?[^\s\p{L}\p{N}]+[\r\n]*
            if (!is_space(cp)) {
                size_t j = i + len;
                while (j < n) {
                    size_t l2 = 0;
                    uint32_t c2 = decode_utf8(text, j, l2);
                    if (is_space(c2) || is_letter(c2) || is_digit(c2)) break;
                    j += l2;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                out.emplace_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp == ' ' && i + 1 < n) {
                size_t l2 = 0;
                uint32_t c2 = decode_utf8(text, i + 1, l2);
                if (!is_space(c2) && !is_letter(c2) && !is_digit(c2)) {
                    size_t j = i + 1 + l2;
                    while (j < n) {
                        size_t l3 = 0;
                        uint32_t c3 = decode_utf8(text, j, l3);
                        if (is_space(c3) || is_letter(c3) || is_digit(c3)) break;
                        j += l3;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                    out.emplace_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            // Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
            size_t j = i + len;
            size_t last_nl = (cp == '\r' || cp == '\n') ? j : 0;
            while (j < n) {
                size_t l2 = 0;
                uint32_t c2 = decode_utf8(text, j, l2);
                if (!is_space(c2)) break;
                j += l2;
                if (c2 == '\r' || c2 == '\n') last_nl = j;
            }
            if (last_nl > i) {
                out.emplace_back(text.substr(i, last_nl - i));
                i = last_nl;
            } else if (j < n && j - i > len) {
                // \s+(?!\S) leaves the final space to attach to the next word/punct!
                size_t prev = i;
                while (prev < j) {
                    size_t l2 = 0;
                    decode_utf8(text, prev, l2);
                    if (prev + l2 == j) break;
                    prev += l2;
                }
                out.emplace_back(text.substr(i, prev - i));
                i = prev;
            } else {
                out.emplace_back(text.substr(i, j - i));
                i = j;
            }
        }
        return out;
    }

    void bpe_encode_word(std::string_view raw_word, std::vector<int>& out) const {
        if (raw_word.empty()) return;
        const size_t n = raw_word.size();
        if (n == 1) {
            const auto& sym = byte_to_utf8[static_cast<unsigned char>(raw_word[0])];
            auto it = token_to_id.find(sym);
            if (it != token_to_id.end()) out.push_back(it->second);
            return;
        }

        // O(L log L) doubly-linked list + min-heap BPE with exact leftmost-tie-breaking parity!
        std::vector<std::string> syms(n);
        std::vector<int> prev_i(n), next_i(n);
        std::vector<uint8_t> alive(n, 1);
        for (size_t i = 0; i < n; ++i) {
            syms[i] = byte_to_utf8[static_cast<unsigned char>(raw_word[i])];
            prev_i[i] = static_cast<int>(i) - 1;
            next_i[i] = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
        }

        struct MergeCand {
            int rank;
            int left;
            int right;
            bool operator>(const MergeCand& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left; // deterministic leftmost tie-break!
            }
        };
        std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
        std::string key;
        key.reserve(32);

        auto try_push = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            key.clear();
            key.append(syms[l]);
            key.push_back(' ');
            key.append(syms[r]);
            auto it = bpe_ranks.find(key);
            if (it != bpe_ranks.end()) {
                pq.push(MergeCand{it->second, l, r});
            }
        };

        for (size_t i = 0; i + 1 < n; ++i) {
            try_push(static_cast<int>(i), static_cast<int>(i + 1));
        }

        while (!pq.empty()) {
            MergeCand c = pq.top();
            pq.pop();
            if (!alive[c.left] || !alive[c.right] || next_i[c.left] != c.right) continue;
            // Re-verify exact current pair rank (a prior merge may have updated syms[c.left] or syms[c.right])
            key.clear();
            key.append(syms[c.left]);
            key.push_back(' ');
            key.append(syms[c.right]);
            auto it = bpe_ranks.find(key);
            if (it == bpe_ranks.end() || it->second != c.rank) continue;

            syms[c.left].append(syms[c.right]);
            alive[c.right] = 0;
            int rr = next_i[c.right];
            next_i[c.left] = rr;
            if (rr >= 0) prev_i[rr] = c.left;

            if (prev_i[c.left] >= 0) try_push(prev_i[c.left], c.left);
            if (rr >= 0)             try_push(c.left, rr);
        }

        for (int cur = 0; cur >= 0; cur = next_i[cur]) {
            if (!alive[cur]) continue;
            auto it = token_to_id.find(syms[cur]);
            if (it != token_to_id.end()) out.push_back(it->second);
        }
    }

    std::vector<int> encode(std::string_view text, bool parse_special = true) const {
        std::vector<int> out;
        auto encode_plain = [&](std::string_view chunk) {
            if (chunk.empty()) return;
            auto words = qwen2_pretokenize(chunk);
            for (const auto& w : words) bpe_encode_word(w, out);
        };

        if (!parse_special) {
            encode_plain(text);
            return out;
        }

        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            int32_t best_id = -1;
            for (const auto& sp : special_sorted) {
                size_t f = text.find(sp, pos);
                if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.size() > best_len))) {
                    best_pos = f;
                    best_len = sp.size();
                    best_id = special_to_id.at(sp);
                }
            }
            if (best_pos == std::string::npos) {
                encode_plain(text.substr(pos));
                break;
            }
            if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos));
            out.push_back(best_id);
            pos = best_pos + best_len;
        }
        return out;
    }
};
