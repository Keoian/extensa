#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/core/env_once.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace extensa::models::qwen4_moe {

bool stoch_calib_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_STOCH_CALIB");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

bool stoch_kcand32_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_STOCH_KCAND32");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool stoch_tree_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_STOCH_TREE");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool stoch_ema_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_STOCH_EMA");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return stoch_calib_enabled();
}

bool draft_shaping_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DRAFT_SHAPING");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

float draft_shaping_scale() {
    const char* env = EXTENSA_ENV("EXTENSA_DRAFT_SCALE");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v > 0.0f) {
            return std::clamp(v, 0.1f, 2.0f);
        }
    }
    return 0.6f;
}

float draft_shaping_top_p() {
    const char* env = EXTENSA_ENV("EXTENSA_DRAFT_TOPP");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v > 0.0f) {
            return std::clamp(v, 0.05f, 1.0f);
        }
    }
    return 0.9f;
}

bool causal_trim_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_CAUSAL_TRIM");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;  // Opt-in: live 8 GB RTX 5060 A/B showed V=8 MOE_STREAM8 outperforms trimmed V
}

float causal_trim_tau(bool greedy) {
    if (greedy) {
        const char* env = EXTENSA_ENV("EXTENSA_TRIM_TAU_GREEDY");
        if (env != nullptr && env[0] != '\0') {
            char* end = nullptr;
            const float v = std::strtof(env, &end);
            if (end != env && std::isfinite(v) && v >= 0.0f) return std::clamp(v, 0.0f, 1.0f);
        }
        return 0.25f;
    }
    const char* env = EXTENSA_ENV("EXTENSA_TRIM_TAU");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v >= 0.0f) return std::clamp(v, 0.0f, 1.0f);
    }
    return 0.35f;
}

uint32_t causal_trim_kmin() {
    const char* env = EXTENSA_ENV("EXTENSA_TRIM_KMIN");
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        return static_cast<uint32_t>(std::clamp(v, 1, 7));
    }
    return 2u;
}

bool df2_p0_kcand40_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DF2_P0_KCAND40");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool df2_slot_shaping_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_DF2_SLOT_SHAPING");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

bool causal_6p2_tree_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_CAUSAL_6P2_TREE");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

float causal_6p2_entropy_thresh() {
    const char* env = EXTENSA_ENV("EXTENSA_6P2_ENTROPY_THRESH");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v >= 0.0f) {
            return std::clamp(v, 0.0f, 10.0f);
        }
    }
    return 2.0f;
}

bool online_spec_bias_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_ONLINE_SPEC_BIAS");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

float online_spec_alpha() {
    const char* env = EXTENSA_ENV("EXTENSA_ONLINE_SPEC_ALPHA");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v >= 0.0f) {
            return std::clamp(v, 0.0f, 2.0f);
        }
    }
    return 0.35f;
}

bool sam_shadow_view_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_SAM_SHADOW_VIEW");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

bool moe_tail_mask_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_MOE_TAIL_MASK");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

float moe_tail_mask_tau() {
    const char* env = EXTENSA_ENV("EXTENSA_MOE_TAIL_TAU");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (end != env && std::isfinite(v) && v >= 0.0f) {
            return std::clamp(v, 0.0f, 0.50f);
        }
    }
    return 0.10f;
}

bool overlap_q8_router_enabled() {
    const char* env = EXTENSA_ENV("EXTENSA_OVERLAP_Q8_ROUTER");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return true;
}

uint32_t compute_moe_tail_mask_window(const float* causal_slot_probs,
                                      uint32_t current_V,
                                      float tau,
                                      uint32_t min_tail_p) {
    if (causal_slot_probs == nullptr || tau <= 0.0f || current_V <= min_tail_p + 1u) {
        return current_V;
    }
    double cum = 1.0;
    for (uint32_t j = 0u; j < min_tail_p && j + 1u < current_V; ++j) {
        cum *= static_cast<double>(std::clamp(causal_slot_probs[j], 0.01f, 0.99f));
    }
    for (uint32_t p = min_tail_p; p + 1u < current_V; ++p) {
        if (cum < static_cast<double>(tau)) {
            return p + 1u;
        }
        cum *= static_cast<double>(std::clamp(causal_slot_probs[p], 0.01f, 0.99f));
    }
    return current_V;
}

uint32_t compute_causal_trim_window(const float* conf,
                                    const float* conf_expected,
                                    uint32_t max_V,
                                    bool greedy,
                                    float tau_override,
                                    uint32_t kmin_override) {
    if (max_V <= 2u || conf == nullptr || conf_expected == nullptr) return max_V;
    const uint32_t max_drafts = max_V - 1u;
    const float tau = (tau_override >= 0.0f) ? tau_override : causal_trim_tau(greedy);
    const uint32_t kmin = (kmin_override > 0u) ? kmin_override : causal_trim_kmin();
    if (tau <= 0.0f) return max_V;
    double run = 1.0;
    uint32_t k = 0u;
    while (k < max_drafts && run * static_cast<double>(conf_expected[k]) >= static_cast<double>(tau)) {
        run *= static_cast<double>(conf[k]);
        ++k;
    }
    const uint32_t keep = std::min<uint32_t>(max_drafts, std::max<uint32_t>(k, kmin));
    return keep + 1u;
}

bool parse_spec_relaxed_spec(const char* raw, SpecRelaxedConfig& out) {
    out = SpecRelaxedConfig{};
    if (raw == nullptr || raw[0] == '\0') return true;
    const std::string s(raw);
    if (s == "0" || s == "off" || s == "false") {
        out.tau = 0.0f;
        out.min_entropy = 1.2f;
        return true;
    }
    if (s == "1" || s == "on" || s == "true") {
        out.tau = 0.5f;
        out.min_entropy = 1.2f;
        return true;
    }
    const size_t slash = s.find('/');
    auto parse_f = [](const std::string& tok, float lo, float hi, float& dst) -> bool {
        if (tok.empty()) return false;
        char* end = nullptr;
        const float v = std::strtof(tok.c_str(), &end);
        if (end == tok.c_str() || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) return false;
        dst = v;
        return true;
    };
    if (slash == std::string::npos) {
        if (!parse_f(s, 0.0f, 5.0f, out.tau)) return false;
        out.min_entropy = 1.2f;
        return true;
    }
    if (!parse_f(s.substr(0, slash), 0.0f, 5.0f, out.tau)) return false;
    if (!parse_f(s.substr(slash + 1u), 0.0f, 10.0f, out.min_entropy)) return false;
    return true;
}

SpecRelaxedConfig spec_relaxed_from_env() {
    SpecRelaxedConfig cfg{};
    const char* env = EXTENSA_ENV("EXTENSA_SPEC_RELAXED");
    if (env != nullptr && env[0] != '\0') {
        SpecRelaxedConfig parsed{};
        if (parse_spec_relaxed_spec(env, parsed)) cfg = parsed;
    }
    return cfg;
}

TreeVerifyHostResult verify_tree_spectr_gbv_host(const TreeSpecDesc& tree,
                                                 const int32_t* node_toks,
                                                 const int32_t* target_ids,
                                                 const float* target_probs,
                                                 const uint32_t* target_cnts,
                                                 uint32_t target_stride,
                                                 const DraftPosDist* draft_dists,
                                                 bool use_block_verify,
                                                 uint64_t seed,
                                                 int32_t base_pos,
                                                 int32_t eos_id,
                                                 int32_t eot_id) {
    constexpr uint32_t kMaxN = TreeSpecDesc::kMaxNodes;
    constexpr uint32_t kMaxK = DraftPosDist::kMaxK;
    TreeVerifyHostResult out{};
    const uint32_t n = std::min<uint32_t>(std::max<uint32_t>(tree.n_nodes, 1u), kMaxN);

    auto lookup_q_norm = [&](uint32_t child_node, int32_t tok_id) -> double {
        if (child_node == 0u || child_node >= n) return 0.0;
        if (tree.is_det(child_node) || draft_dists == nullptr) {
            return (tok_id == node_toks[child_node]) ? 1.0 : 0.0;
        }
        const DraftPosDist& qd = draft_dists[child_node - 1u];
        const uint32_t cnt = std::min<uint32_t>(qd.count, kMaxK);
        if (cnt == 0u) return (tok_id == node_toks[child_node]) ? 1.0 : 0.0;
        double sum_all = 0.0;
        double match = 0.0;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const double p = static_cast<double>(qd.probs[i]);
            sum_all += p;
            if (qd.ids[i] == tok_id) match += p;
        }
        return (sum_all > 0.0) ? (match / sum_all) : 0.0;
    };

    auto sample_from_weights = [&](uint32_t node, const double* w, double total_w, uint32_t sample_pos,
                                   uint32_t purpose, uint32_t sub_seq) -> int32_t {
        const uint32_t pc = std::min<uint32_t>(target_cnts[node], kMaxK);
        const int32_t* ids = target_ids + static_cast<size_t>(node) * target_stride;
        if (pc == 0u) return -1;
        if (total_w <= 1e-15) {
            // Exact fallback to normalized target p_node
            const float* ps = target_probs + static_cast<size_t>(node) * target_stride;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq));
            int32_t pick = ids[pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(ps[i]);
                if (draw <= 0.0) { pick = ids[i]; break; }
            }
            return pick;
        }
        double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose, sub_seq)) * total_w;
        int32_t chosen = ids[0];
        for (uint32_t i = 0u; i < pc; ++i) {
            if (w[i] <= 0.0) continue;
            chosen = ids[i];
            draw -= w[i];
            if (draw <= 0.0) break;
        }
        return chosen;
    };

    double w_buf[kMaxN][kMaxK]{};
    double cur_W[kMaxN]{};
    uint8_t rem_children[kMaxN]{};

    auto init_node = [&](uint32_t u, double r_u) {
        const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
        const float* ps = target_probs + static_cast<size_t>(u) * target_stride;
        double sum = 0.0;
        for (uint32_t i = 0u; i < pc; ++i) {
            w_buf[u][i] = r_u * static_cast<double>(ps[i]);
            sum += w_buf[u][i];
        }
        cur_W[u] = sum;
        rem_children[u] = tree.child_mask[u];
    };

    auto apply_child_reject = [&](uint32_t u, uint32_t c) {
        const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
        const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
        double Z = 0.0;
        for (uint32_t i = 0u; i < pc; ++i) {
            const double qx = lookup_q_norm(c, ids[i]);
            const double diff = w_buf[u][i] - qx;
            w_buf[u][i] = (diff > 0.0) ? diff : 0.0;
            Z += w_buf[u][i];
        }
        // Exact vocabulary-wide identity: Zbar = sum_y max(0, q_c(y) - w_u(y)) = (1 - W_u) + Z
        const double Zbar = (1.0 - cur_W[u]) + Z;
        if (Zbar > 1e-15 && Z > 0.0) {
            const double inv_zb = 1.0 / Zbar;
            for (uint32_t i = 0u; i < pc; ++i) w_buf[u][i] *= inv_zb;
            cur_W[u] = Z * inv_zb;
        } else {
            for (uint32_t i = 0u; i < pc; ++i) w_buf[u][i] = 0.0;
            cur_W[u] = 0.0;
        }
    };

    uint32_t win_u = 0u;
    int32_t bonus_tok = -1;

    if (use_block_verify) {
        // Exact iterative DFS SpecTr-GBV / Traversal Verification (Sun et al. Alg 6 + Sequoia without-replacement)
        init_node(0u, 1.0);
        uint32_t u = 0u;
        for (;;) {
            if (rem_children[u] != 0u) {
                uint32_t c = 0u;
                while (((rem_children[u] >> c) & 1u) == 0u) ++c;
                rem_children[u] &= static_cast<uint8_t>(~(1u << c));

                const int32_t xc = node_toks[c];
                const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
                const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
                double wc = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    if (ids[i] == xc) { wc = w_buf[u][i]; break; }
                }
                const double qc = lookup_q_norm(c, xc);
                const double r_c = (qc > 0.0) ? std::min(1.0, wc / qc) : 0.0;
                if (r_c <= 0.0) {
                    apply_child_reject(u, c);
                    continue;
                }
                init_node(c, r_c);
                u = c;
            } else {
                const double Wu = cur_W[u];
                const double U = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(tree.depth[u])),
                                    ops::kPhiloxTreeAccept, u));
                if (u == 0u || U < Wu) {
                    win_u = u;
                    bonus_tok = sample_from_weights(
                        u, w_buf[u], Wu,
                        static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                        ops::kPhiloxTreeCorrect, u);
                    break;
                }
                const uint32_t c = u;
                u = tree.parent[c];
                apply_child_reject(u, c);
            }
        }
    } else {
        // Exact Top-Down Sequoia without-replacement residual verification
        uint32_t u = 0u;
        for (;;) {
            init_node(u, 1.0);
            uint8_t cm = tree.child_mask[u];
            bool accepted_child = false;
            while (cm != 0u) {
                uint32_t c = 0u;
                while (((cm >> c) & 1u) == 0u) ++c;
                cm &= static_cast<uint8_t>(~(1u << c));

                const int32_t xc = node_toks[c];
                const uint32_t pc = std::min<uint32_t>(target_cnts[u], kMaxK);
                const int32_t* ids = target_ids + static_cast<size_t>(u) * target_stride;
                double wc = 0.0;
                for (uint32_t i = 0u; i < pc; ++i) {
                    if (ids[i] == xc) { wc = w_buf[u][i]; break; }
                }
                const double qc = lookup_q_norm(c, xc);
                const double a = (qc > 0.0) ? std::min(1.0, wc / qc) : 0.0;
                const double U = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                                    ops::kPhiloxTreeAccept, c));
                if (U < a) {
                    u = c;
                    accepted_child = true;
                    break;
                }
                apply_child_reject(u, c);
            }
            if (!accepted_child) {
                win_u = u;
                bonus_tok = sample_from_weights(
                    u, w_buf[u], cur_W[u],
                    static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(tree.depth[u])),
                    ops::kPhiloxTreeCorrect, u);
                break;
            }
        }
    }

    const uint32_t d = tree.depth[win_u];
    out.matched_drafts = d;
    out.accepted = d + 1u;
    out.win_leaf = win_u;
    out.bonus_tok = bonus_tok;
    out.stopped_on_eos = 0u;
    for (uint32_t k = 1u; k <= d; ++k) {
        const uint32_t node = tree.anc(win_u, k);
        const int32_t dt = node_toks[node];
        out.win_tokens[k - 1u] = dt;
        if (dt == eos_id || dt == eot_id) {
            out.matched_drafts = k;
            out.accepted = k + 1u;
            out.win_leaf = node;
            out.stopped_on_eos = 1u;
            out.bonus_tok = -1;
            break;
        }
    }
    out.win_path_packed = tree.pack_path_to(out.win_leaf);
    return out;
}

// ============================================================================
// Wave 2: Shadow-View Suffix Automaton (JSON-escaped, Unified Diff, Poly-Prog)
// ============================================================================

std::string json_unescape_view(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0u; i < src.size(); ++i) {
        const char c = src[i];
        if (c == '\\' && i + 1u < src.size()) {
            const char n = src[i + 1u];
            switch (n) {
                case '"':  out.push_back('"');  ++i; continue;
                case '\\': out.push_back('\\'); ++i; continue;
                case 'n':  out.push_back('\n'); ++i; continue;
                case 'r':  out.push_back('\r'); ++i; continue;
                case 't':  out.push_back('\t'); ++i; continue;
                case '/':  out.push_back('/');  ++i; continue;
                default: break;
            }
        }
        out.push_back(c);
    }
    return out;
}

std::string json_escape_for_string(std::string_view src) {
    std::string out;
    out.reserve(src.size() + src.size() / 8u);
    for (char c : src) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:   out.push_back(c);   break;
        }
    }
    return out;
}

namespace {

inline bool is_diff_header_line(std::string_view line) {
    return line.starts_with("+++") || line.starts_with("---") || line.starts_with("@@ ") ||
           line.starts_with("diff --git");
}

inline bool has_json_escape_marker(std::string_view s) {
    for (size_t i = 0u; i + 1u < s.size(); ++i) {
        if (s[i] == '\\') {
            const char n = s[i + 1u];
            if (n == 'n' || n == '"' || n == '\\' || n == 't' || n == 'r') return true;
        }
    }
    return false;
}

inline bool has_diff_prefix_marker(std::string_view s) {
    if (s.find("@@ ") != std::string_view::npos || s.find("\n@@") != std::string_view::npos) {
        return true;
    }
    for (size_t i = 0u; i + 2u < s.size(); ++i) {
        if (s[i] == '\n' && (s[i + 1u] == '+' || s[i + 1u] == '-')) {
            // Skip horizontal rules (`---`, `+++`) and standard Markdown bullet lists (`- Item`, `+ Item`)
            if (i + 3u < s.size() && s[i + 1u] == s[i + 2u] && s[i + 2u] == s[i + 3u]) continue;
            if (s[i + 2u] == ' ' && (i + 3u >= s.size() || s[i + 3u] != ' ')) continue;
            return true;
        }
    }
    return false;
}

inline bool parse_signed_int_with_pad(std::string_view tok, int64_t& out_val, uint32_t& out_pad_width) {
    if (tok.empty()) return false;
    size_t pos = 0u;
    bool neg = false;
    if (tok[0] == '-' || tok[0] == '+') {
        neg = (tok[0] == '-');
        pos = 1u;
    }
    if (pos >= tok.size() || (tok.size() - pos) > 15u) return false;
    uint32_t digits = 0u;
    uint64_t acc = 0ull;
    const bool zero_padded = ((tok.size() - pos) > 1u && tok[pos] == '0');
    for (size_t i = pos; i < tok.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(tok[i]);
        if (c < '0' || c > '9') return false;
        acc = acc * 10ull + static_cast<uint64_t>(c - '0');
        ++digits;
    }
    if (digits == 0u) return false;
    out_val = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
    out_pad_width = zero_padded ? digits : 0u;
    return true;
}

inline std::string format_int_with_pad(int64_t val, uint32_t pad_width) {
    std::string s;
    bool neg = (val < 0);
    uint64_t mag = neg ? static_cast<uint64_t>(-(val + 1)) + 1ull : static_cast<uint64_t>(val);
    std::string digits = std::to_string(mag);
    if (pad_width > digits.size()) {
        digits.insert(0u, pad_width - digits.size(), '0');
    }
    if (neg) s.push_back('-');
    s.append(digits);
    return s;
}

struct ParsedLineSlot {
    std::string_view prefix;
    int64_t val{0};
    uint32_t pad_width{0u};
    std::string_view suffix;
    bool valid{false};
};

inline ParsedLineSlot parse_first_int_in_line(std::string_view line) {
    ParsedLineSlot res{};
    size_t i = 0u;
    while (i < line.size()) {
        const bool is_sign = (line[i] == '-' && i + 1u < line.size() &&
                              std::isdigit(static_cast<unsigned char>(line[i + 1u])));
        const bool is_dig = std::isdigit(static_cast<unsigned char>(line[i])) != 0;
        if (is_sign || is_dig) {
            size_t j = is_sign ? (i + 1u) : i;
            while (j < line.size() && std::isdigit(static_cast<unsigned char>(line[j]))) ++j;
            int64_t v = 0;
            uint32_t pw = 0u;
            if (parse_signed_int_with_pad(line.substr(i, j - i), v, pw)) {
                res.prefix = line.substr(0u, i);
                res.val = v;
                res.pad_width = pw;
                res.suffix = line.substr(j);
                res.valid = true;
                return res;
            }
            i = j;
        } else {
            ++i;
        }
    }
    return res;
}

}  // namespace

std::string diff_strip_prefix_view(std::string_view src, char* out_active_prefix) {
    std::string out;
    out.reserve(src.size());
    char active = '\0';
    size_t pos = 0u;
    while (pos < src.size()) {
        const size_t nl = src.find('\n', pos);
        const bool has_nl = (nl != std::string_view::npos);
        const std::string_view line = has_nl ? src.substr(pos, nl - pos) : src.substr(pos);
        if (!line.empty() && !is_diff_header_line(line) && (line[0] == '+' || line[0] == '-')) {
            active = line[0];
            out.append(line.substr(1u));
        } else {
            out.append(line);
        }
        if (has_nl) {
            out.push_back('\n');
            pos = nl + 1u;
        } else {
            break;
        }
    }
    if (out_active_prefix) *out_active_prefix = active;
    return out;
}

std::string diff_reapply_prefix(std::string_view src, char prefix) {
    if (prefix != '+' && prefix != '-') return std::string(src);
    std::string out;
    out.reserve(src.size() + src.size() / 16u + 4u);
    for (size_t i = 0u; i < src.size(); ++i) {
        out.push_back(src[i]);
        if (src[i] == '\n' && i + 1u < src.size()) {
            out.push_back(prefix);
        }
    }
    return out;
}

bool predict_poly_progression(const int64_t* vals, size_t n, int64_t& out_next, uint32_t& out_degree) {
    if (vals == nullptr || n < 2u) return false;
    const size_t m = std::min<size_t>(n, 8u);
    const int64_t* v = vals + (n - m);

    // Build Newton forward differences table (max order 3) using wide arithmetic to avoid overflow.
    int64_t d[4][8]{};
    for (size_t i = 0u; i < m; ++i) d[0][i] = v[i];
    for (size_t order = 1u; order <= 3u && order < m; ++order) {
        for (size_t i = 0u; i + order < m; ++i) {
            const int64_t a = d[order - 1u][i + 1u];
            const int64_t b = d[order - 1u][i];
            if ((b > 0 && a < std::numeric_limits<int64_t>::min() + b) ||
                (b < 0 && a > std::numeric_limits<int64_t>::max() + b)) {
                return false;
            }
            d[order][i] = a - b;
        }
    }

    auto all_equal = [&](size_t order, size_t count) -> bool {
        if (count < 2u) return false;
        const int64_t ref = d[order][0];
        for (size_t i = 1u; i < count; ++i) {
            if (d[order][i] != ref) return false;
        }
        return true;
    };

    // Degree 0 (constant): requires >= 2 identical samples
    if (all_equal(0u, m)) {
        out_next = d[0][m - 1u];
        out_degree = 0u;
        return true;
    }
    // Degree 1 (linear): requires >= 3 samples with constant 1st diff, OR 2 samples with unit step +/-1
    if (m >= 3u && all_equal(1u, m - 1u)) {
        out_next = d[0][m - 1u] + d[1][m - 2u];
        out_degree = 1u;
        return true;
    }
    if (m == 2u && (d[1][0] == 1 || d[1][0] == -1)) {
        out_next = d[0][1] + d[1][0];
        out_degree = 1u;
        return true;
    }
    // Degree 2 (quadratic): requires >= 4 samples with constant 2nd diff
    if (m >= 4u && all_equal(2u, m - 2u)) {
        out_next = d[0][m - 1u] + d[1][m - 2u] + d[2][m - 3u];
        out_degree = 2u;
        return true;
    }
    // Degree 3 (cubic): requires >= 5 samples with constant 3rd diff
    if (m >= 5u && all_equal(3u, m - 3u)) {
        out_next = d[0][m - 1u] + d[1][m - 2u] + d[2][m - 3u] + d[3][m - 4u];
        out_degree = 3u;
        return true;
    }
    return false;
}

ShadowViewSam::ShadowViewSam() { reset(); }

void ShadowViewSam::reset() {
    raw_text_.clear();
    canon_text_.clear();
    token_raw_end_.clear();
    nodes_.clear();
    overflow_.clear();
    nodes_.emplace_back();  // root state 0: link=-1, len=0
    last_ = 0;
    indexed_tokens_ = 0u;
    has_diff_lines_ = false;
    prev_at_line_start_ = true;
    prev_escape_pending_ = false;
}

int32_t ShadowViewSam::find_edge(int32_t st, uint8_t ch) const {
    const auto& n = nodes_[static_cast<size_t>(st)];
    for (uint8_t i = 0u; i < n.n_inline; ++i) {
        if (n.keys[i] == ch) return n.dsts[i];
    }
    if (n.overflow >= 0) {
        for (const auto& kv : overflow_[static_cast<size_t>(n.overflow)]) {
            if (kv.first == ch) return kv.second;
        }
    }
    return -1;
}

void ShadowViewSam::set_edge(int32_t st, uint8_t ch, int32_t dst) {
    auto& n = nodes_[static_cast<size_t>(st)];
    for (uint8_t i = 0u; i < n.n_inline; ++i) {
        if (n.keys[i] == ch) {
            n.dsts[i] = dst;
            return;
        }
    }
    if (n.n_inline < 4u) {
        n.keys[n.n_inline] = ch;
        n.dsts[n.n_inline] = dst;
        ++n.n_inline;
        return;
    }
    if (n.overflow < 0) {
        n.overflow = static_cast<int32_t>(overflow_.size());
        overflow_.emplace_back();
    }
    auto& ov = overflow_[static_cast<size_t>(n.overflow)];
    for (auto& kv : ov) {
        if (kv.first == ch) {
            kv.second = dst;
            return;
        }
    }
    ov.emplace_back(ch, dst);
}

void ShadowViewSam::sam_extend_byte(uint8_t ch, int32_t pos) {
    const int32_t cur = static_cast<int32_t>(nodes_.size());
    nodes_.emplace_back();
    nodes_[static_cast<size_t>(cur)].len = nodes_[static_cast<size_t>(last_)].len + 1;
    nodes_[static_cast<size_t>(cur)].last_pos = pos;

    int32_t p = last_;
    while (p >= 0 && find_edge(p, ch) < 0) {
        set_edge(p, ch, cur);
        p = nodes_[static_cast<size_t>(p)].link;
    }
    if (p < 0) {
        nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = find_edge(p, ch);
        if (nodes_[static_cast<size_t>(p)].len + 1 == nodes_[static_cast<size_t>(q)].len) {
            nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(nodes_.size());
            ByteSamNode cl = nodes_[static_cast<size_t>(q)];
            cl.len = nodes_[static_cast<size_t>(p)].len + 1;
            if (cl.overflow >= 0) {
                const int32_t new_ov = static_cast<int32_t>(overflow_.size());
                overflow_.push_back(overflow_[static_cast<size_t>(cl.overflow)]);
                cl.overflow = new_ov;
            }
            nodes_.push_back(cl);
            while (p >= 0 && find_edge(p, ch) == q) {
                set_edge(p, ch, clone);
                p = nodes_[static_cast<size_t>(p)].link;
            }
            nodes_[static_cast<size_t>(q)].link = clone;
            nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    int32_t up = nodes_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 16 && up > 0; ++hop) {
        auto& ust = nodes_[static_cast<size_t>(up)];
        if (ust.last_pos == pos) break;
        if (ust.last_pos >= 0 && ust.last_pos < pos) ust.prev_pos = ust.last_pos;
        ust.last_pos = pos;
        up = ust.link;
    }
    last_ = cur;
}

void ShadowViewSam::rebuild_canon_sam() {
    nodes_.clear();
    overflow_.clear();
    nodes_.reserve(canon_text_.size() * 2u + 16u);
    nodes_.emplace_back();
    last_ = 0;
    for (size_t i = 0u; i < canon_text_.size(); ++i) {
        sam_extend_byte(static_cast<uint8_t>(canon_text_[i]), static_cast<int32_t>(i));
    }
}

void ShadowViewSam::extend_raw_text(std::string_view text) {
    if (text.empty()) return;
    raw_text_.append(text);
    // Keep bounded window (<= 64 KiB) so memory & rebuild stay tiny on very long contexts.
    if (raw_text_.size() > kMaxRawBytes + 8192u) {
        const size_t drop = raw_text_.size() - kMaxRawBytes;
        raw_text_.erase(0u, drop);
        for (auto& off : token_raw_end_) off = (off > drop) ? static_cast<uint32_t>(off - drop) : 0u;
        char dp = '\0';
        canon_text_ = diff_strip_prefix_view(raw_text_, &dp);
        has_diff_lines_ = (dp == '+' || dp == '-');
        prev_at_line_start_ = (!raw_text_.empty() && raw_text_.back() == '\n');
        prev_escape_pending_ = false;
        rebuild_canon_sam();
        return;
    }

    // Stream-canonicalize `text` into `canon_text_` (strip unified diff +/- markers while preserving
    // raw source escape literals like C++/Python `\n` intact for exact JSON-unescape matching!).
    for (size_t i = 0u; i < text.size(); ++i) {
        const char c = text[i];
        if (prev_at_line_start_ && (c == '+' || c == '-')) {
            const bool triple = (i + 2u < text.size() && text[i + 1u] == c && text[i + 2u] == c);
            if (!triple) {
                has_diff_lines_ = true;
                prev_at_line_start_ = false;
                continue;
            }
        }
        const int32_t pos = static_cast<int32_t>(canon_text_.size());
        canon_text_.push_back(c);
        sam_extend_byte(static_cast<uint8_t>(c), pos);
        prev_at_line_start_ = (c == '\n');
    }
}

void ShadowViewSam::sync_tokens(const int32_t* history,
                                size_t count,
                                const std::function<std::string(int32_t)>& decode_tok) {
    if (!decode_tok) return;
    if (count < indexed_tokens_) {
        reset();
    }
    if (history == nullptr || count == 0u) return;
    for (size_t i = indexed_tokens_; i < count; ++i) {
        const std::string piece = decode_tok(history[i]);
        extend_raw_text(piece);
        token_raw_end_.push_back(static_cast<uint32_t>(raw_text_.size()));
    }
    indexed_tokens_ = count;
}

bool ShadowViewSam::query_canon_suffix(std::string_view query,
                                       int32_t max_valid_end_pos,
                                       int32_t& out_end_pos,
                                       uint32_t& out_match_len) const {
    out_end_pos = -1;
    out_match_len = 0u;
    if (query.empty() || nodes_.size() <= 1u || max_valid_end_pos < 0) return false;

    int32_t st = 0;
    uint32_t cur_len = 0u;
    for (size_t i = 0u; i < query.size(); ++i) {
        const uint8_t ch = static_cast<uint8_t>(query[i]);
        while (st > 0 && find_edge(st, ch) < 0) {
            st = nodes_[static_cast<size_t>(st)].link;
            cur_len = static_cast<uint32_t>(nodes_[static_cast<size_t>(st)].len);
        }
        const int32_t nxt = find_edge(st, ch);
        if (nxt >= 0) {
            st = nxt;
            ++cur_len;
        } else {
            st = 0;
            cur_len = 0u;
        }
    }

    // Walk suffix links from the final state (matching a suffix of `query`!) to find the longest
    // earlier occurrence with end_pos <= max_valid_end_pos (strictly before the current tail).
    int32_t cand_st = st;
    uint32_t cand_len = cur_len;
    while (cand_st > 0 && cand_len >= 12u) {
        const auto& n = nodes_[static_cast<size_t>(cand_st)];
        int32_t chosen_pos = -1;
        if (n.last_pos >= 0 && n.last_pos <= max_valid_end_pos) {
            chosen_pos = n.last_pos;
        } else if (n.prev_pos >= 0 && n.prev_pos <= max_valid_end_pos) {
            chosen_pos = n.prev_pos;
        }
        if (chosen_pos >= 0) {
            out_end_pos = chosen_pos;
            out_match_len = cand_len;
            return true;
        }
        cand_st = n.link;
        if (cand_st > 0) {
            cand_len = static_cast<uint32_t>(nodes_[static_cast<size_t>(cand_st)].len);
        }
    }
    return false;
}

ShadowViewSam::Proposal ShadowViewSam::propose_text(std::string_view anchor_text,
                                                    std::string& out_continuation,
                                                    uint32_t max_bytes,
                                                    size_t prompt_bytes) const {
    out_continuation.clear();
    Proposal prop{};
    if (max_bytes == 0u) return prop;

    // Assemble recent tail window (<= 512 bytes) = tail of raw_text_ + anchor_text.
    const size_t raw_tail_len = std::min<size_t>(raw_text_.size(), 512u);
    std::string tail;
    tail.reserve(raw_tail_len + anchor_text.size());
    tail.append(raw_text_.data() + (raw_text_.size() - raw_tail_len), raw_tail_len);
    tail.append(anchor_text);
    if (tail.size() < 6u) return prop;

    // 1. Degree 0..3 Numeric Progression Predictor (line-template AND inline comma-separated progressions!)
    {
        // Pattern A: Line-based repeating template `<prefix><INT><suffix>\n`
        std::vector<std::string_view> lines;
        size_t p = 0u;
        while (p <= tail.size()) {
            const size_t nl = tail.find('\n', p);
            if (nl == std::string_view::npos) {
                lines.push_back(std::string_view(tail).substr(p));
                break;
            }
            lines.push_back(std::string_view(tail).substr(p, nl - p));
            p = nl + 1u;
        }
        if (lines.size() >= 3u) {
            const std::string_view cur_line = lines.back();
            // Collect up to 6 complete preceding lines matching identical prefix & suffix around an integer
            std::vector<ParsedLineSlot> parsed;
            const size_t n_complete = lines.size() - 1u;
            const size_t start_l = (n_complete > 6u) ? (n_complete - 6u) : 0u;
            for (size_t i = start_l; i < n_complete; ++i) {
                const auto pl = parse_first_int_in_line(lines[i]);
                if (pl.valid) parsed.push_back(pl);
            }
            if (parsed.size() >= 2u) {
                const auto& ref = parsed.back();
                std::vector<int64_t> seq;
                uint32_t pad_w = ref.pad_width;
                for (size_t idx = parsed.size(); idx > 0u; --idx) {
                    const auto& pl = parsed[idx - 1u];
                    if (pl.prefix == ref.prefix && pl.suffix == ref.suffix) {
                        seq.push_back(pl.val);
                        if (pl.pad_width > 0u) pad_w = pl.pad_width;
                    } else {
                        break;
                    }
                }
                std::reverse(seq.begin(), seq.end());
                const bool cur_matches_prefix =
                    (cur_line.empty() || (cur_line.size() <= ref.prefix.size() &&
                                          ref.prefix.starts_with(cur_line)));
                int64_t next_v = 0;
                uint32_t deg = 0u;
                if (seq.size() >= 2u && cur_matches_prefix &&
                    predict_poly_progression(seq.data(), seq.size(), next_v, deg)) {
                    // Emit up to 3 predicted continuation lines (capped to max_bytes)
                    std::string rem_prefix(ref.prefix.substr(cur_line.size()));
                    std::vector<int64_t> ext = seq;
                    for (uint32_t step = 0u; step < 3u && out_continuation.size() < max_bytes; ++step) {
                        if (step > 0u) {
                            if (!predict_poly_progression(ext.data(), ext.size(), next_v, deg)) break;
                            rem_prefix = std::string(ref.prefix);
                        }
                        std::string chunk = rem_prefix + format_int_with_pad(next_v, pad_w) +
                                            std::string(ref.suffix) + "\n";
                        if (out_continuation.size() + chunk.size() > max_bytes) {
                            if (out_continuation.empty()) {
                                out_continuation = chunk.substr(0u, max_bytes);
                            }
                            break;
                        }
                        out_continuation.append(chunk);
                        ext.push_back(next_v);
                    }
                    if (!out_continuation.empty()) {
                        prop.kind = MatchKind::NumericProg;
                        prop.match_bytes = static_cast<uint32_t>(
                            seq.size() * (ref.prefix.size() + ref.suffix.size() + 2u));
                        prop.poly_degree = deg;
                        prop.from_prompt = false;
                        return prop;
                    }
                }
            }
        }

        // Pattern B: Inline delimiter-separated numeric sequence (e.g. `0, 1, 4, 9, `)
        auto try_inline_sep = [&](std::string_view sep) -> bool {
            if (tail.size() <= sep.size() + 2u) return false;
            if (!std::string_view(tail).ends_with(sep)) return false;
            size_t end = tail.size() - sep.size();
            std::vector<int64_t> seq;
            uint32_t pad_w = 0u;
            for (int iter = 0; iter < 6 && end > 0u; ++iter) {
                size_t start = end;
                while (start > 0u && std::isdigit(static_cast<unsigned char>(tail[start - 1u]))) --start;
                if (start > 0u && tail[start - 1u] == '-' && start < end) --start;
                int64_t v = 0;
                uint32_t pw = 0u;
                if (start == end || !parse_signed_int_with_pad(std::string_view(tail).substr(start, end - start), v, pw)) {
                    break;
                }
                seq.push_back(v);
                if (pw > 0u) pad_w = pw;
                if (start >= sep.size() && std::string_view(tail).substr(start - sep.size(), sep.size()) == sep) {
                    end = start - sep.size();
                } else {
                    break;
                }
            }
            if (seq.size() < 3u) return false;
            std::reverse(seq.begin(), seq.end());
            int64_t next_v = 0;
            uint32_t deg = 0u;
            if (!predict_poly_progression(seq.data(), seq.size(), next_v, deg)) return false;
            std::vector<int64_t> ext = seq;
            for (uint32_t step = 0u; step < 3u && out_continuation.size() < max_bytes; ++step) {
                if (step > 0u) {
                    if (!predict_poly_progression(ext.data(), ext.size(), next_v, deg)) break;
                    out_continuation.append(sep);
                }
                out_continuation.append(format_int_with_pad(next_v, pad_w));
                ext.push_back(next_v);
            }
            if (out_continuation.size() > max_bytes) out_continuation.resize(max_bytes);
            prop.kind = MatchKind::NumericProg;
            prop.match_bytes = static_cast<uint32_t>(seq.size() * (sep.size() + 2u));
            prop.poly_degree = deg;
            prop.from_prompt = false;
            return !out_continuation.empty();
        };
        if (try_inline_sep(", ") || try_inline_sep(",")) {
            return prop;
        }
    }

    // Only run canonical byte SAM views when canonical history is large enough to hold an earlier occurrence
    if (canon_text_.size() < 32u) return prop;
    const size_t query_raw_len = std::min<size_t>(tail.size(), 192u);
    const std::string_view recent_raw(tail.data() + (tail.size() - query_raw_len), query_raw_len);
    // Strict safety margin so we never match the live tail against itself
    const int32_t max_valid_end = static_cast<int32_t>(canon_text_.size()) - 24;
    if (max_valid_end < 16) return prop;

    // 2. JSON-Escaped Shadow View (e.g. write_file JSON string copying raw source code from prompt!)
    if (has_json_escape_marker(recent_raw)) {
        const std::string q_canon = json_unescape_view(recent_raw);
        int32_t end_pos = -1;
        uint32_t match_len = 0u;
        if (query_canon_suffix(q_canon, max_valid_end, end_pos, match_len) && match_len >= 16u &&
            end_pos >= 0 && static_cast<size_t>(end_pos + 1) < canon_text_.size()) {
            const size_t start = static_cast<size_t>(end_pos + 1);
            const size_t raw_take = std::min<size_t>(max_bytes, canon_text_.size() - start);
            const std::string_view raw_cont(canon_text_.data() + start, raw_take);
            out_continuation = json_escape_for_string(raw_cont);
            if (out_continuation.size() > max_bytes) {
                // Avoid slicing in the middle of a 2-byte escape sequence (`\n`, `\"`, `\\`)
                size_t cut = max_bytes;
                if (cut > 0u && out_continuation[cut - 1u] == '\\') --cut;
                out_continuation.resize(cut);
            }
            if (!out_continuation.empty()) {
                prop.kind = MatchKind::JsonEscaped;
                prop.match_bytes = match_len;
                prop.from_prompt = (prompt_bytes == 0u || static_cast<size_t>(end_pos) < prompt_bytes);
                return prop;
            }
        }
    }

    // 3. Unified Diff +/- Prefix Stripping Shadow View
    const bool tail_is_diff = has_diff_prefix_marker(recent_raw);
    if (tail_is_diff || has_diff_lines_) {
        char active_prefix = '\0';
        const std::string q_canon = diff_strip_prefix_view(recent_raw, &active_prefix);
        int32_t end_pos = -1;
        uint32_t match_len = 0u;
        if (query_canon_suffix(q_canon, max_valid_end, end_pos, match_len) && match_len >= 16u &&
            end_pos >= 0 && static_cast<size_t>(end_pos + 1) < canon_text_.size()) {
            const size_t start = static_cast<size_t>(end_pos + 1);
            const size_t raw_take = std::min<size_t>(max_bytes, canon_text_.size() - start);
            const std::string_view raw_cont(canon_text_.data() + start, raw_take);
            out_continuation = tail_is_diff ? diff_reapply_prefix(raw_cont, active_prefix) : std::string(raw_cont);
            if (out_continuation.size() > max_bytes) out_continuation.resize(max_bytes);
            if (!out_continuation.empty()) {
                prop.kind = MatchKind::UnifiedDiff;
                prop.match_bytes = match_len;
                prop.from_prompt = (prompt_bytes == 0u || static_cast<size_t>(end_pos) < prompt_bytes);
                return prop;
            }
        }
    }

    return prop;
}

ShadowViewSam::Proposal ShadowViewSam::propose_tokens(
    const int32_t* history,
    size_t history_len,
    int32_t anchor_tok,
    int32_t* out_tokens,
    uint32_t max_tokens,
    const std::function<std::string(int32_t)>& decode_tok,
    const std::function<std::vector<int32_t>(std::string_view)>& encode_text,
    int32_t eos_id,
    int32_t eot_id,
    size_t prompt_tokens) {
    Proposal prop{};
    if (!decode_tok || !encode_text || out_tokens == nullptr || max_tokens == 0u || anchor_tok < 0) {
        return prop;
    }
    sync_tokens(history, history_len, decode_tok);
    const std::string anchor_str = decode_tok(anchor_tok);
    size_t prompt_bytes = 0u;
    if (prompt_tokens > 0u && prompt_tokens <= token_raw_end_.size()) {
        prompt_bytes = token_raw_end_[prompt_tokens - 1u];
    }

    std::string cont;
    prop = propose_text(anchor_str, cont, std::min<uint32_t>(128u, max_tokens * 12u), prompt_bytes);
    if (prop.kind == MatchKind::None || cont.empty()) {
        prop.count = 0u;
        return prop;
    }

    // BPE boundary-exact tokenization: prepend up to 2 preceding tokens + anchor_tok so merges align cleanly.
    const size_t k_ctx = std::min<size_t>(history_len, 2u);
    std::vector<int32_t> prefix_ids;
    prefix_ids.reserve(k_ctx + 1u);
    std::string combined;
    for (size_t i = history_len - k_ctx; i < history_len; ++i) {
        prefix_ids.push_back(history[i]);
        combined.append(decode_tok(history[i]));
    }
    prefix_ids.push_back(anchor_tok);
    combined.append(anchor_str);
    combined.append(cont);

    const std::vector<int32_t> enc = encode_text(combined);
    if (enc.size() <= prefix_ids.size()) {
        prop.kind = MatchKind::None;
        prop.count = 0u;
        return prop;
    }

    // Verify exact prefix alignment through anchor_tok (or direct anchor_tok boundary).
    size_t start_idx = 0u;
    bool aligned = true;
    for (size_t i = 0u; i < prefix_ids.size(); ++i) {
        if (enc[i] != prefix_ids[i]) {
            aligned = false;
            break;
        }
    }
    if (aligned) {
        start_idx = prefix_ids.size();
    } else {
        // Fallback: encode anchor_str + cont directly and check leading anchor_tok
        const std::vector<int32_t> enc2 = encode_text(anchor_str + cont);
        if (enc2.size() <= 1u || enc2[0] != anchor_tok) {
            prop.kind = MatchKind::None;
            prop.count = 0u;
            return prop;
        }
        uint32_t take = 0u;
        for (size_t i = 1u; i < enc2.size() && take < max_tokens; ++i) {
            const int32_t t = enc2[i];
            if (t < 0 || (eos_id >= 0 && t == eos_id) || (eot_id >= 0 && t == eot_id)) break;
            out_tokens[take++] = t;
        }
        prop.count = take;
        if (take == 0u) prop.kind = MatchKind::None;
        return prop;
    }

    uint32_t take = 0u;
    for (size_t i = start_idx; i < enc.size() && take < max_tokens; ++i) {
        const int32_t t = enc[i];
        if (t < 0 || (eos_id >= 0 && t == eos_id) || (eot_id >= 0 && t == eot_id)) break;
        out_tokens[take++] = t;
    }
    prop.count = take;
    if (take == 0u) prop.kind = MatchKind::None;
    return prop;
}

}  // namespace extensa::models::qwen4_moe
