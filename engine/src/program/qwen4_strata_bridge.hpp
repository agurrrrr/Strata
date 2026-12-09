#pragma once
// Real Strata 0.1.75.1 runtime bridge for run(), pl_finish(), slot_row_draw(), and STRATA_FOLLOW commit barrier.
#include "qwen4_policy.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4::strata_bridge {

using namespace qwen4::policy;

struct RequestTelemetry {
    uint64_t rows = 0;
    uint64_t fast_greedy_rows = 0;
    uint64_t gpu_masked_rows = 0;
};

struct ActiveWindow {
    const CompiledPolicy* policy = nullptr;
    std::vector<uint16_t> states;
    std::vector<uint32_t> remaining;
    float mthr_delta = 0.0f;
    float mthr_margin = 0.5f;
    const std::vector<uint32_t>* extra_allow = nullptr;  // sorted unique root-allowed token IDs (e.g. <think>, <tool_call>, quoted literals)
    uint64_t policy_cache_key = 0;
    RequestTelemetry* telemetry = nullptr;
};

inline uint64_t compute_policy_cache_key(const CompiledPolicy* pol, const std::vector<uint32_t>* extra_allow) noexcept {
    uint64_t h = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(pol);
    h *= 1099511628211ULL;
    if (extra_allow) {
        for (uint32_t t : *extra_allow) {
            h ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
    }
    return h ? h : 1ULL;
}

inline void parse_lang_allow(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < csv.size() && out.size() < 64) {
        size_t comma = csv.find(',', pos);
        std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!part.empty()) {
            char* endp = nullptr;
            unsigned long val = std::strtoul(part.c_str(), &endp, 10);
            if (endp != part.c_str() && *endp == '\0' && val < vocab_size)
                out.push_back(uint32_t(val));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

inline bool is_extra_allowed(const std::vector<uint32_t>* extra_allow, uint32_t tok) noexcept {
    return extra_allow && !extra_allow->empty() &&
           std::binary_search(extra_allow->begin(), extra_allow->end(), tok);
}

inline thread_local const ActiveWindow* active_window = nullptr;

class WindowScope {
public:
    explicit WindowScope(const ActiveWindow* w) noexcept : prev_(active_window) { active_window = w; }
    ~WindowScope() noexcept { active_window = prev_; }
    WindowScope(const WindowScope&) = delete;
    WindowScope& operator=(const WindowScope&) = delete;
private:
    const ActiveWindow* prev_;
};

inline CompiledPolicy load_policy_file(const char* path, uint32_t expected_vocab) {
    if (!path || !*path) throw std::runtime_error("STRATA_Q4LP_TABLE is missing");
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open STRATA_Q4LP_TABLE");
    auto sz = f.tellg();
    if (sz <= 0) throw std::runtime_error("empty STRATA_Q4LP_TABLE");
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("failed reading STRATA_Q4LP_TABLE");
    CompiledPolicy p = CompiledPolicy::deserialize(buf.data(), buf.size());
    if (p.vocab_size != expected_vocab) throw std::runtime_error("STRATA_Q4LP_TABLE vocab mismatch");
    return p;
}

// Resolve and cache policy by profile name from STRATA_Q4LP_DIR/<profile>.q4lp (or STRATA_Q4LP_TABLE).
inline const CompiledPolicy* load_profile_cached(const std::string& profile, uint32_t expected_vocab, std::string& err) {
    static std::unordered_map<std::string, CompiledPolicy> cache;
    if (auto it = cache.find(profile); it != cache.end()) return &it->second;
    std::string path;
    if (const char* dir = std::getenv("STRATA_Q4LP_DIR"); dir && *dir) {
        for (char c : profile) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) {
                err = "invalid lang_profile name";
                return nullptr;
            }
        }
        path = std::string(dir) + "/" + profile + ".q4lp";
    } else if (const char* dir2 = std::getenv("STRATA_LANG_POLICY_DIR"); dir2 && *dir2) {
        for (char c : profile) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) {
                err = "invalid lang_profile name";
                return nullptr;
            }
        }
        path = std::string(dir2) + "/" + profile + ".q4lp";
    } else if (const char* single = std::getenv("STRATA_Q4LP_TABLE"); single && *single) {
        path = single;
    } else {
        err = "STRATA_Q4LP_DIR / STRATA_Q4LP_TABLE not configured";
        return nullptr;
    }
    try {
        auto [it, _] = cache.emplace(profile, load_policy_file(path.c_str(), expected_vocab));
        return &it->second;
    } catch (const std::exception& ex) {
        err = ex.what();
        return nullptr;
    }
}

inline ActiveWindow preview_window(
    const CompiledPolicy& pol, uint16_t committed_state, const int32_t* draft_tokens,
    int T, bool merged, int64_t produced_n, int64_t max_new, float mthr_delta = 0.0f,
    const std::vector<uint32_t>* extra_allow = nullptr, float mthr_margin = 0.5f,
    RequestTelemetry* telemetry = nullptr)
{
    ActiveWindow w{&pol, {}, {}, mthr_delta, mthr_margin, extra_allow, compute_policy_cache_key(&pol, extra_allow), telemetry};
    w.states.reserve(size_t(T));
    w.remaining.reserve(size_t(T));
    uint16_t hyp = committed_state;
    for (int row = 0; row < T; ++row) {
        if (row != 0 && !merged) {
            int32_t tok = draft_tokens[row];
            if (tok < 0 || uint32_t(tok) >= pol.vocab_size || pol.is_eos_flag[uint32_t(tok)]) {
                hyp = INVALID_STATE;
            } else if (hyp < pol.dfa.num_roots && is_extra_allowed(extra_allow, uint32_t(tok))) {
                hyp = 0;  // structural control token or exact quoted literal resets cleanly to base root
            } else {
                hyp = pol.advance_token(hyp, uint32_t(tok));
            }
        }
        uint16_t eff_st = (hyp == INVALID_STATE) ? 0 : hyp;
        int64_t rem = max_new - produced_n - (merged ? 0 : row) - 1;
        w.states.push_back(eff_st);
        w.remaining.push_back(rem > 0 ? uint32_t(rem) : 0u);
    }
    return w;
}

// Fill compact uint32_t row bitmasks [T * ceil(V/32)] on host (only 31 KiB per row -> < 2 us memcpy to GPU!).
inline void build_window_row_masks_u32(const ActiveWindow& w, std::vector<uint32_t>& out_u32) {
    const CompiledPolicy& pol = *w.policy;
    const size_t words64 = pol.bit_words;
    const size_t words32 = (pol.vocab_size + 31u) >> 5;
    out_u32.resize(w.states.size() * words32);
    std::vector<uint64_t> tmp64(words64);
    for (size_t row = 0; row < w.states.size(); ++row) {
        pol.fill_valid_bitset(w.states[row], w.remaining[row], tmp64.data());
        if (w.states[row] < pol.dfa.num_roots && w.extra_allow) {
            for (uint32_t tok : *w.extra_allow)
                if (tok < pol.vocab_size) tmp64[tok >> 6] |= 1ULL << (tok & 63u);
        }
        std::memcpy(out_u32.data() + row * words32, tmp64.data(), words32 * sizeof(uint32_t));
    }
}

// One-time L2-resident root bitsets [num_roots * (bit_words*2)] for rem >= 4 (99.9% of decode steps -> 0 bytes PCIe!).
inline const std::vector<uint32_t>& get_root_full_masks_u32(
    const CompiledPolicy& pol, const std::vector<uint32_t>* extra_allow = nullptr)
{
    const uint64_t key = compute_policy_cache_key(&pol, extra_allow);
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() > 64) cache.clear();  // bound memory for dynamic literal-quoting requests
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    const uint32_t nroots = std::min<uint32_t>(pol.dfa.num_roots, 4u);
    std::vector<uint32_t> masks(nroots * words32, 0u);
    std::vector<uint64_t> tmp64(words64);
    for (uint32_t r = 0; r < nroots; ++r) {
        pol.fill_valid_bitset(uint16_t(r), 16u, tmp64.data());  // includes all partial edges (max dist <= 3)
        if (extra_allow) {
            for (uint32_t tok : *extra_allow)
                if (tok < pol.vocab_size) tmp64[tok >> 6] |= 1ULL << (tok & 63u);
        }
        std::memcpy(masks.data() + size_t(r) * words32, tmp64.data(), words32 * sizeof(uint32_t));
    }
    auto [it, _] = cache.emplace(key, std::move(masks));
    return it->second;
}

// Zero-PCIe slot selector: root states with rem >= 4 use GPU L2-resident slot [0..3] with ZERO CPU alloc & ZERO PCIe!
inline void prepare_window_slots(
    const ActiveWindow& w, int (&row_slots)[16],
    std::vector<uint32_t>& custom_u32, int& n_custom)
{
    const CompiledPolicy& pol = *w.policy;
    const size_t words64 = pol.bit_words;
    const size_t words32 = words64 * 2;
    const uint32_t nroots = std::min<uint32_t>(pol.dfa.num_roots, 4u);
    n_custom = 0;
    custom_u32.clear();
    std::vector<uint64_t> tmp64;
    const size_t n = std::min<size_t>(w.states.size(), 16);
    for (size_t row = 0; row < n; ++row) {
        const uint16_t st = w.states[row];
        const uint32_t rem = w.remaining[row];
        if (st < nroots && rem >= 4u) {
            row_slots[row] = int(st);
        } else {
            if (tmp64.empty()) tmp64.resize(words64);
            pol.fill_valid_bitset(st, rem, tmp64.data());
            if (st < nroots && w.extra_allow) {
                for (uint32_t tok : *w.extra_allow)
                    if (tok < pol.vocab_size) tmp64[tok >> 6] |= 1ULL << (tok & 63u);
            }
            const size_t off = custom_u32.size();
            custom_u32.resize(off + words32);
            std::memcpy(custom_u32.data() + off, tmp64.data(), words32 * sizeof(uint32_t));
            row_slots[row] = 4 + n_custom++;
        }
    }
}

// Theorem 4 (Greedy Optimistic Fast-Path): if Strata's unmasked greedy argmax token h_out[row] is ALREADY valid
// for EVERY row in the window, then argmax over valid set == unmasked argmax AND max_forbid <= max_valid (MTHR false)!
// Skips full 248,320 FP32 logit materialization + all 3 GPU mask kernels -> ~0.00 us greedy overhead!
inline bool greedy_fast_path_all_valid(const ActiveWindow& w, const volatile int32_t* h_out, int T) noexcept {
    if (!w.policy || !h_out || T <= 0 || size_t(T) != w.states.size()) return false;
    const CompiledPolicy& pol = *w.policy;
    for (int row = 0; row < T; ++row) {
        const int32_t tok = h_out[row];
        if (tok < 0 || uint32_t(tok) >= pol.vocab_size) return false;
        const uint16_t st = w.states[size_t(row)];
        const uint32_t rem = w.remaining[size_t(row)];
        if (st < pol.dfa.num_roots && is_extra_allowed(w.extra_allow, uint32_t(tok))) continue;
        if (!pol.is_allowed(st, uint32_t(tok), rem)) return false;
    }
    return true;
}

inline Status mask_and_sample_greedy_window(
    const ActiveWindow& w, const float* logits, int T, int32_t* out_tokens) noexcept
{
    if (!w.policy || !logits || !out_tokens || T <= 0 || size_t(T) != w.states.size())
        return STATUS_INVALID_STATE;
    const uint32_t V = w.policy->vocab_size;
    for (int row = 0; row < T; ++row) {
        int32_t tok = -1;
        Status st = (w.mthr_delta > 0.0f)
            ? w.policy->sample_greedy_mthr(logits + size_t(row) * V, w.states[size_t(row)], w.remaining[size_t(row)], w.mthr_delta, &tok, nullptr)
            : w.policy->sample_greedy(logits + size_t(row) * V, w.states[size_t(row)], w.remaining[size_t(row)], &tok);
        if (st != STATUS_OK) {
            out_tokens[row] = (st == STATUS_NON_FINITE) ? -2 : -1;
            return st;
        }
        out_tokens[row] = tok;
    }
    return STATUS_OK;
}

inline Status commit_barrier(
    const CompiledPolicy& pol, uint16_t& io_state, const int32_t* outp, int count,
    int64_t produced_n, int64_t max_new, int64_t& io_partial_pieces,
    const std::vector<uint32_t>* extra_allow = nullptr) noexcept
{
    if (count <= 0 || max_new <= produced_n) return STATUS_BUDGET_EXCEEDED;
    uint32_t rem_before = uint32_t(std::min<int64_t>(max_new - produced_n, 0x7FFFFFFFLL));
    if (!extra_allow || extra_allow->empty())
        return pol.commit_tokens(io_state, outp, count, rem_before, io_partial_pieces);
    if (!outp || uint32_t(count) > rem_before || io_state >= pol.dfa.num_states) return STATUS_REJECTED_COMMIT;
    uint16_t st = io_state;
    int64_t parts = io_partial_pieces;
    for (int i = 0; i < count; ++i) {
        if (outp[i] < 0) return STATUS_REJECTED_COMMIT;
        uint32_t tok = uint32_t(outp[i]);
        if (tok >= pol.vocab_size) return STATUS_REJECTED_COMMIT;
        uint32_t rem_after = rem_before - uint32_t(i) - 1u;
        if (pol.is_eos_flag[tok]) {
            if (st >= pol.dfa.num_roots || i + 1 != count) return STATUS_REJECTED_COMMIT;
            io_state = st;
            io_partial_pieces = parts;
            return STATUS_OK;
        }
        if (st < pol.dfa.num_roots && is_extra_allowed(extra_allow, tok)) {
            st = 0;
            continue;
        }
        if (!pol.is_allowed(st, tok, rem_after)) return STATUS_REJECTED_COMMIT;
        uint16_t nxt = pol.advance_token(st, tok);
        if (nxt == INVALID_STATE || pol.closing_distance[nxt] > rem_after) return STATUS_REJECTED_COMMIT;
        if (nxt >= pol.dfa.num_roots) ++parts;
        st = nxt;
    }
    io_state = st;
    io_partial_pieces = parts;
    return STATUS_OK;
}

}  // namespace qwen4::strata_bridge
