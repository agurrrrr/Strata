"""Deny-by-default checkpoint qualification registry, strict KV recovery guard, and REAL Strata 0.1.75.1-0.1.77 patcher."""
from __future__ import annotations
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import threading
import numpy as np
from .engine import INVALID_STATE, STATUS_EMPTY_SUPPORT, STATUS_OK, PolicyEngine, VisibleStreamGuard, VisibleStreamViolation, VocabPack
from .ucd import DEFAULT_UCD_DIR

RECOVERY_SCHEMA_VERSION = "q4lp-conv-v3"
VALID_CHANNELS = frozenset(("visible", "thinking", "tool"))


class ProtectedRouteUnavailableError(RuntimeError): pass


@dataclass(frozen=True)
class PathQualificationEvidence:
    """Explicit deny-by-default evidence bound to a specific engine binary & sampler execution path."""
    engine_bin_sha: str
    sampler_path: str
    forced_mutation_rejected: bool
    empty_support_verified: bool
    parser_fallback_verified: bool


@dataclass(frozen=True)
class CheckpointIdentity:
    weight_pack_sha: str; engine_bin_sha: str; sampler_path: str; mtp_mode: str; structured_output_mode: str; lora_sha: str | None = None

    def release_key(self, compile_asset_sha: str) -> str:
        return hashlib.sha256(json.dumps({
            "compile_asset_sha": compile_asset_sha, "weight_pack_sha": self.weight_pack_sha, "engine_bin_sha": self.engine_bin_sha,
            "sampler_path": self.sampler_path, "mtp_mode": self.mtp_mode, "structured_output_mode": self.structured_output_mode,
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class CertifiedRoute:
    identity: CheckpointIdentity; profile: str; compile_asset_sha: str; release_key: str
    engine: PolicyEngine; table_reused: bool; lora_active: bool; exhaustive_verified: bool


class CheckpointRegistry:
    """Deny-by-default checkpoint qualification registry (Design §11)."""

    def __init__(self, ucd_dir: Path = DEFAULT_UCD_DIR):
        self.ucd_dir, self._lock = ucd_dir, threading.RLock()
        self._cache: dict[tuple[str, str, str], tuple[PolicyEngine, bool]] = {}
        self._loras: set[tuple[str, str, str]] = set()
        self._routes: dict[str, CertifiedRoute] = {}

    def approve_lora(self, weight_pack_sha: str, lora_sha: str, engine_bin_sha: str) -> None:
        with self._lock: self._loras.add((weight_pack_sha, lora_sha, engine_bin_sha))

    def _smoke(self, eng: PolicyEngine, profile: str) -> None:
        assert eng.vocab is not None
        for r in range(eng.num_roots):
            if eng.closing_distance(r) != 0 or any(not eng.is_allowed(r, e, 0) for e in eng.vocab.eos_ids):
                raise ValueError(f"root {r} EOS/distance failure")
        for st in range(eng.num_roots, eng.num_states):
            if any(eng.is_allowed(st, e, 10) for e in eng.vocab.eos_ids):
                raise ValueError(f"mid-scalar {st} allowed EOS")
        if eng.sample_greedy(np.full(eng.vocab_size, -np.inf, dtype=np.float32), 0, 10) != (STATUS_EMPTY_SUPPORT, -1):
            raise ValueError("empty-support did not return sentinel -1")
        if profile in ("ko", "en", "de", "fr", "es"):
            logits = np.full(eng.vocab_size, -10.0, dtype=np.float32)
            for tid, raw in enumerate(eng.vocab.tokens):
                if int(eng.vocab.token_types[tid]) in (1, 6):
                    if raw in (b"\xe4\xb8\x89", b"\xd0\x90", b"\xe6\xbc\xa2"): logits[tid] = 100.0
                    elif raw == b"a": logits[tid] = 1.0
            logits[eng.vocab.eos_ids[0]] = 0.5
            sc, ch = eng.sample_greedy(logits, 0, 4)
            if sc != STATUS_OK or eng.vocab.tokens[ch] in (b"\xe4\xb8\x89", b"\xd0\x90", b"\xe6\xbc\xa2"):
                raise ValueError("induced forbidden token won")
        if profile in ("ko", "en", "de", "fr", "es", "ru", "uk", "sr-Cyrl"):
            g = VisibleStreamGuard(profile, registered_tools=frozenset(("allowed_tool",)), ucd_dir=self.ucd_dir)
            try: g.feed("<tool_call><function=unknown_tool>東京</tool_call>"); g.finish()
            except VisibleStreamViolation: pass
            else: raise ValueError("unregistered tool_call leaked Han")

    def stage_and_activate(self, profile: str, identity: CheckpointIdentity, vocab: VocabPack, *,
                           path_evidence: PathQualificationEvidence | None = None,
                           exhaustive_check: bool = False) -> CertifiedRoute:
        # DENY BY DEFAULT: refuse activation without explicit bound PathQualificationEvidence!
        if (path_evidence is None
                or path_evidence.engine_bin_sha != identity.engine_bin_sha
                or path_evidence.sampler_path != identity.sampler_path
                or not path_evidence.forced_mutation_rejected
                or not path_evidence.empty_support_verified
                or not path_evidence.parser_fallback_verified):
            raise ProtectedRouteUnavailableError(
                f"missing or mismatched PathQualificationEvidence for {identity.engine_bin_sha}/{identity.sampler_path}"
            )

        key = (profile, vocab.pieces_sha256, vocab.control_schema_sha256)
        with self._lock: entry = self._cache.get(key)
        reused = entry is not None
        if reused:
            eng, ex_done = entry
        else:
            eng, ex_done = PolicyEngine(profile, vocab, ucd_dir=self.ucd_dir), False

        # Never silently skip exhaustive_check on a cached engine that was not exhaustively verified!
        if exhaustive_check and not ex_done:
            if eng.verify_exhaustive_equivalence() != 0:
                raise ProtectedRouteUnavailableError("exhaustive equivalence check failed")
            ex_done = True

        try: self._smoke(eng, profile)
        except Exception as exc: raise ProtectedRouteUnavailableError(f"structural qualification failed: {exc}") from exc

        with self._lock:
            lora_on = identity.lora_sha is not None and (identity.weight_pack_sha, identity.lora_sha, identity.engine_bin_sha) in self._loras
            asset_sha = eng.compile_asset_fingerprint
            route = CertifiedRoute(identity, profile, asset_sha, identity.release_key(asset_sha), eng, reused, lora_on, ex_done)
            self._cache[key] = (eng, ex_done)
            self._routes[profile] = route
        return route

    def active_route(self, profile: str) -> CertifiedRoute:
        with self._lock: route = self._routes.get(profile)
        if route is None: raise ProtectedRouteUnavailableError(f"no certified route for {profile!r}")
        return route


@dataclass(frozen=True)
class ConversationSnapshot:
    schema_version: str; weight_pack_sha: str; engine_bin_sha: str; sampler_path: str
    pieces_sha256: str; lora_sha: str | None; policy_fingerprint: str
    turn_index: int; committed_tokens: tuple[int, ...]; dfa_state: int
    emitted_byte_offset: int; pending_utf8_len: int; channel: str; literal_counts: tuple[int, ...] = ()


def restore_conversation_state(snapshot: dict | ConversationSnapshot | None, route: CertifiedRoute, *, new_turn: bool = False) -> tuple[str, int]:
    """Strict provenance + state consistency check for KV/conversation recovery (Design §11)."""
    if new_turn: return "NEW_TURN_RESET", 0
    if snapshot is None: return "CACHE_MISS_REPREFILL", 0
    if isinstance(snapshot, dict):
        req = ("schema_version", "weight_pack_sha", "engine_bin_sha", "sampler_path", "pieces_sha256",
               "policy_fingerprint", "turn_index", "committed_tokens", "dfa_state", "emitted_byte_offset",
               "pending_utf8_len", "channel")
        if any(k not in snapshot for k in req): return "RESTORE_REJECTED", 0
        if snapshot["schema_version"] != RECOVERY_SCHEMA_VERSION: return "CACHE_MISS_REPREFILL", 0
        snap = ConversationSnapshot(
            snapshot["schema_version"], snapshot["weight_pack_sha"], snapshot["engine_bin_sha"], snapshot["sampler_path"],
            snapshot["pieces_sha256"], snapshot.get("lora_sha"), snapshot["policy_fingerprint"], int(snapshot["turn_index"]),
            tuple(snapshot["committed_tokens"]), int(snapshot["dfa_state"]), int(snapshot["emitted_byte_offset"]),
            int(snapshot["pending_utf8_len"]), str(snapshot["channel"]), tuple(snapshot.get("literal_counts", ())),
        )
    else:
        snap = snapshot

    # Validate structural invariants on snapshot metadata (rejects -1 offset, unknown channel, negative counts!)
    if (snap.turn_index < 0 or snap.emitted_byte_offset < 0 or snap.pending_utf8_len < 0 or snap.pending_utf8_len > 3
            or snap.channel not in VALID_CHANNELS or any(c < 0 for c in snap.literal_counts)):
        return "RESTORE_REJECTED", 0

    assert route.engine.vocab is not None
    exp_lora = route.identity.lora_sha if route.lora_active else None
    if (snap.schema_version != RECOVERY_SCHEMA_VERSION
            or snap.weight_pack_sha != route.identity.weight_pack_sha
            or snap.engine_bin_sha != route.identity.engine_bin_sha
            or snap.sampler_path != route.identity.sampler_path
            or snap.pieces_sha256 != route.engine.vocab.pieces_sha256
            or snap.lora_sha != exp_lora
            or snap.policy_fingerprint != route.compile_asset_sha):
        return "CACHE_MISS_REPREFILL", 0

    st, total_bytes = 0, 0
    for tok in snap.committed_tokens:
        if not (0 <= tok < route.engine.vocab_size): return "RESTORE_REJECTED", 0
        st = route.engine.advance_token(st, tok)
        if st == INVALID_STATE: return "RESTORE_REJECTED", 0
        total_bytes += len(route.engine.vocab.tokens[tok])

    # Consistency: emitted_byte_offset + pending_utf8_len must not exceed prefix bytes,
    # and mid-scalar DFA state requires pending_utf8_len > 0 (root state requires 0)!
    if snap.emitted_byte_offset + snap.pending_utf8_len > total_bytes:
        return "RESTORE_REJECTED", 0
    if (st >= route.engine.num_roots and snap.pending_utf8_len == 0) or (st < route.engine.num_roots and snap.pending_utf8_len != 0):
        return "RESTORE_REJECTED", 0
    return ("RESTORE_OK", st) if st == snap.dfa_state else ("RESTORE_REJECTED", 0)


def _sub1(src: str, pairs: list[tuple[str, str]], name: str) -> str:
    for old, new in pairs:
        if (n := src.count(old)) != 1: raise ValueError(f"{name}: expected 1 match (found {n})")
        src = src.replace(old, new, 1)
    return src


_VER_RUN_CALL_RE = re.compile(r"\bver\s*\.\s*run\s*\(")


def _patch_generate_ver_run(src: str) -> str:
    """Patch generate.cpp serve decode ver.run() call site(s) for Strata 0.1.75.1/0.1.76 or 0.1.77.

    Scoped to the serve serial decode slice [pl_commit_async .. YIELDED] and fail-closed if ANY
    extra/unrecognized `ver.run(...)` call appears inside that slice (preventing unscoped bypasses).
    """
    pl_anchor = "if (!V1(A).pl_commit_async(a + 1, err)) return die(err);"
    yd_anchor = 'if (yielded_at >= 0) std::printf("YIELDED %d %lld\\n", yielded_slot, (long long) yielded_at);'
    if src.count(pl_anchor) != 1 or src.count(yd_anchor) != 1:
        raise ValueError("engine/src/program/generate.cpp: could not locate unique serve decode slice boundaries")
    pl_pos = src.index(pl_anchor)
    yd_pos = src.index(yd_anchor)
    if yd_pos <= pl_pos:
        raise ValueError("engine/src/program/generate.cpp: invalid serve decode slice order")

    seg = src[pl_pos:yd_pos]
    old_01751 = "                if (!ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {"
    old_0177_init = "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);"
    old_0177_retry = "                    run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);"
    n_75 = seg.count(old_01751)
    n_77 = seg.count(old_0177_init)
    total_ver_runs = len(_VER_RUN_CALL_RE.findall(seg))

    if n_77 == 1 and n_75 == 0:
        n_retry = seg.count(old_0177_retry)
        if n_retry != 1:
            raise ValueError(
                f"engine/src/program/generate.cpp: expected 1 Strata 0.1.77 OOM retry ver.run match (found {n_retry})"
            )
        init_pos = seg.index(old_0177_init)
        retry_pos = seg.index(old_0177_retry)
        if retry_pos <= init_pos:
            raise ValueError("engine/src/program/generate.cpp: Strata 0.1.77 retry ver.run precedes initial call")
        if total_ver_runs != 2:
            raise ValueError(
                f"engine/src/program/generate.cpp: unexpected extra ver.run() call in Strata 0.1.77 decode slice (found {total_ver_runs}, expected 2)"
            )
        new_0177_init = (
            "                auto q4lp_run_ver = [&]() -> bool {\n"
            "                    if (!q4lp_active_policy) return ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                    auto q4lp_w = qwen4::strata_bridge::preview_window(*q4lp_active_policy, q4lp_state, window.data(), T, merged, produced_n, max_new, req_lang_mthr, q4lp_extra_allow.empty() ? nullptr : &q4lp_extra_allow, req_lang_margin, &q4lp_tel);\n"
            "                    qwen4::strata_bridge::WindowScope q4lp_scope(&q4lp_w);\n"
            "                    return ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                };\n"
            "                bool run_ok = q4lp_run_ver();"
        )
        seg = seg.replace(old_0177_init, new_0177_init, 1)
        seg = seg.replace(old_0177_retry, "                    run_ok = q4lp_run_ver();", 1)
        return src[:pl_pos] + seg + src[yd_pos:]
    if n_75 == 1 and n_77 == 0:
        if total_ver_runs != 1:
            raise ValueError(
                f"engine/src/program/generate.cpp: unexpected extra ver.run() call in Strata 0.1.75.1 decode slice (found {total_ver_runs}, expected 1)"
            )
        new_01751 = (
            "                const bool q4lp_run_ok = [&] {\n"
            "                    if (!q4lp_active_policy) return ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                    auto q4lp_w = qwen4::strata_bridge::preview_window(*q4lp_active_policy, q4lp_state, window.data(), T, merged, produced_n, max_new, req_lang_mthr, q4lp_extra_allow.empty() ? nullptr : &q4lp_extra_allow, req_lang_margin, &q4lp_tel);\n"
            "                    qwen4::strata_bridge::WindowScope q4lp_scope(&q4lp_w);\n"
            "                    return ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                }();\n"
            "                if (!q4lp_run_ok || drive.d.failed) {"
        )
        seg = seg.replace(old_01751, new_01751, 1)
        return src[:pl_pos] + seg + src[yd_pos:]
    raise ValueError(
        f"engine/src/program/generate.cpp: expected unique Strata 0.1.75.1 or 0.1.77 ver.run anchor (found legacy={n_75}, v0177={n_77})"
    )


def patch_strata_01751(strata_root: Path, *, server_only_text: str | None = None) -> dict[str, str]:
    """Generate COMPLETE compilable Strata 0.1.75.1 - 0.1.77 (v0.2.29) 5-file zero-copy GPU enforcement patch.

    Covers:
    1. engine/include/strata/kernels/sampler.hpp: SamplerParams.q4lp_strict + q4lp_apply_mask_and_sample_gpu decl
    2. engine/src/kernels/cuda/sampler.cu: L2-resident factored bitset GPU kernel + MTHR + sentinel guard (off-path untouched!)
    3. engine/src/core/verify.cpp: BOTH Verifier::run() AND Verifier::pl_finish() zero-copy GPU bitset mask + sentinel check
    4. engine/src/program/generate.cpp: lang_profile=/lang_mthr= request keys, policy load, WindowScope on run() (incl.
       Strata 0.1.77 DFlash2 + OOM narrow-window retry loop) & pl_finish(), AND post-STRATA_FOLLOW commit_barrier BEFORE
       ver.commit() / pl_commit_async()!
    5. terminal/serve/server.py: resolve_language_plan in Service.prepare(), VisibleStreamGuard on all visible content in
       Service.run() (OpenAI + Responses + Anthropic), engine key forwarding, and X-Strata-Lang-Policy header!
    """
    specs = {
        # 1. sampler.hpp: declare q4lp_strict + zero-copy GPU factored bitset mask & sample entrypoint
        "engine/include/strata/kernels/sampler.hpp": ("", [
            (
                "    bool gumbel = false;         // STRATA_SPEC_GUMBEL=1: Gumbel-max pick keyed by (seed, counter, token id) - see sampler.cu\n"
                "};",
                "    bool gumbel = false;         // STRATA_SPEC_GUMBEL=1: Gumbel-max pick keyed by (seed, counter, token id) - see sampler.cu\n"
                "    bool q4lp_strict = false;    // Q4LP strict protected mode (off-path leaves false & untouched)\n"
                "};",
            ),
            (
                "void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,\n"
                "                   const SamplerParams& p, int* out, void* stream);",
                "void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,\n"
                "                   const SamplerParams& p, int* out, void* stream);\n"
                "bool q4lp_mask_head_logits_gpu(float* head_logits, int n_tokens, int n_vocab, int bit_words_u32,\n"
                "                               uint64_t policy_cache_key, const uint32_t* host_root_masks_u32, int root_count,\n"
                "                               const uint32_t* host_target_bits_u32, const int* row_slots,\n"
                "                               const uint32_t* host_custom_masks_u32, int n_custom_rows,\n"
                "                               float mthr_delta, float mthr_margin, void* stream);\n"
                "bool q4lp_sentinel_guard_and_reset_gpu(int* out, int n_tokens, float mthr_delta, float mthr_margin, void* stream);\n"
                "void q4lp_read_and_reset_gpu_telemetry(uint64_t* forbid_top1_blocked, uint64_t* mthr_triggered);",
            ),
        ]),
        # 2. sampler.cu: zero-copy GPU L2-resident factored bitset + MTHR + sentinel guard (off-path 100% untouched!)
        "engine/src/kernels/cuda/sampler.cu": ('#include "qwen4_gpu_mask.cuh"\n', [
            (
                "    const cudaError_t e = cudaGetLastError();\n"
                "    if (e != cudaSuccess) {\n"
                "        std::fprintf(stderr, \"sample_tokens launch: %s\\n\", cudaGetErrorString(e));",
                "    const cudaError_t e = cudaGetLastError();\n"
                "    if (e != cudaSuccess) {\n"
                "        std::fprintf(stderr, \"sample_tokens launch: %s\\n\", cudaGetErrorString(e));",
            ),
            (
                "    if (p.greedy || p.temperature <= 0.0f) {\n"
                "        // Without penalties (shmem == 0: no window) on sm_90+",
                "    if (p.greedy || p.temperature <= 0.0f) {\n"
                "        // Without penalties (shmem == 0: no window) on sm_90+",
            ),
            (
                "        // A tie between two `-inf` candidates leaves `wi == n_vocab`, and the serial version answered 0.\n"
                "        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;",
                "        // Off-path keeps upstream 0; q4lp_strict emits -1 (empty support sentinel) before post-guard.\n"
                "        if (lane == 0) out[t] = (wi < n_vocab) ? wi : (p.q4lp_strict ? -1 : 0);",
            ),
        ]),
        # 3. verify.cpp: hook BOTH Verifier::run() (incl. --spec / sample_tokens_spec / --layer-split!) AND Verifier::pl_finish()!
        "engine/src/core/verify.cpp": ('#include "qwen4_strata_bridge.hpp"\n', [
            (
                "    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;\n"
                "    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {\n"
                "        ensure_full_logits(T, false);\n"
                "        ensure_head_logits(T);\n"
                "        SamplerParams sp = sampling_;\n"
                "        sp.counter = (uint64_t) pos0;",
                "    const auto* q4lp_win = qwen4::strata_bridge::active_window;\n"
                "    if (q4lp_win && (!head_sampling_ || measure || sampling_.logit_bias != nullptr || q4lp_win->states.size() != (size_t) T)) {\n"
                "        err = \"q4lp: unsupported verify::run path\";\n"
                "        return false;\n"
                "    }\n"
                "    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;\n"
                "    const bool q4lp_fast_greedy = q4lp_win != nullptr && !sampled && hist_d_ == nullptr &&\n"
                "        qwen4::strata_bridge::greedy_fast_path_all_valid(*q4lp_win, (const volatile int32_t*) h_out_, T);\n"
                "    if (q4lp_win != nullptr && q4lp_win->telemetry != nullptr) {\n"
                "        q4lp_win->telemetry->rows += (uint64_t) T;\n"
                "        if (q4lp_fast_greedy) q4lp_win->telemetry->fast_greedy_rows += (uint64_t) T;\n"
                "        else q4lp_win->telemetry->gpu_masked_rows += (uint64_t) T;\n"
                "    }\n"
                "    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || (q4lp_win != nullptr && !q4lp_fast_greedy))) {\n"
                "        ensure_full_logits(T, false);\n"
                "        ensure_head_logits(T);\n"
                "        SamplerParams sp = sampling_;\n"
                "        sp.counter = (uint64_t) pos0;\n"
                "        if (q4lp_win != nullptr) {\n"
                "            sp.q4lp_strict = true;\n"
                "            int q_slots[16] = {};\n"
                "            std::vector<uint32_t> q_custom;\n"
                "            int q_ncustom = 0;\n"
                "            qwen4::strata_bridge::prepare_window_slots(*q4lp_win, q_slots, q_custom, q_ncustom);\n"
                "            const auto& q_roots = qwen4::strata_bridge::get_root_full_masks_u32(*q4lp_win->policy, q4lp_win->extra_allow);\n"
                "            const int q_w32 = (int) (q4lp_win->policy->bit_words * 2);\n"
                "            const auto* q_tbits = reinterpret_cast<const uint32_t*>(q4lp_win->policy->target_script_bits.data());\n"
                "            if (!q4lp_mask_head_logits_gpu(head_logits_, T, (int) n_vocab_, q_w32, q4lp_win->policy_cache_key, q_roots.data(), (int) q4lp_win->policy->dfa.num_roots, q_tbits, q_slots, q_custom.empty() ? nullptr : q_custom.data(), q_ncustom, q4lp_win->mthr_delta, q4lp_win->mthr_margin, cs_)) {\n"
                "                err = \"q4lp: GPU mask launch failed in run()\";\n"
                "                return false;\n"
                "            }\n"
                "        }",
            ),
            (
                "        if (judged) ++spec_windows;\n"
                "        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);",
                "        if (judged) ++spec_windows;\n"
                "        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
                "        if (q4lp_win != nullptr && !q4lp_sentinel_guard_and_reset_gpu(m_out_, T, q4lp_win->mthr_delta, q4lp_win->mthr_margin, cs_)) {\n"
                "            err = \"q4lp: sentinel guard failed in run()\";\n"
                "            return false;\n"
                "        }",
            ),
            (
                "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable\n"
                "            err = \"verify: the head sampling failed\";\n"
                "            return false;\n"
                "        }",
                "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable\n"
                "            err = \"verify: the head sampling failed\";\n"
                "            return false;\n"
                "        }\n"
                "        if (q4lp_win != nullptr) {\n"
                "            for (int t = 0; t < T; ++t) {\n"
                "                const int32_t picked = ((volatile int32_t*) h_out_)[t];\n"
                "                if (picked == -2) { err = \"q4lp: non-finite logits in run()\"; return false; }\n"
                "                if (picked < 0) { err = \"q4lp: empty valid support in run()\"; return false; }\n"
                "            }\n"
                "        }",
            ),
            (
                "    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {\n"
                "        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)\n"
                "        SamplerParams sp = sampling_;\n"
                "        sp.counter = (uint64_t) last_pos0_;\n"
                "        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
                "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {\n"
                "            err = \"verify: the head sampling failed\";\n"
                "            return false;\n"
                "        }\n"
                "    }",
                "    const auto* q4lp_win = qwen4::strata_bridge::active_window;\n"
                "    if (q4lp_win != nullptr) {\n"
                "        if (!head_sampling_ || sampling_.logit_bias != nullptr || q4lp_win->states.size() != (size_t) T) {\n"
                "            err = \"q4lp: unsupported pl_finish sampling path\";\n"
                "            return false;\n"
                "        }\n"
                "        const bool q4lp_fast_greedy = !sampled && hist_d_ == nullptr &&\n"
                "            qwen4::strata_bridge::greedy_fast_path_all_valid(*q4lp_win, (const volatile int32_t*) h_out_, T);\n"
                "        if (q4lp_win->telemetry != nullptr) {\n"
                "            q4lp_win->telemetry->rows += (uint64_t) T;\n"
                "            if (q4lp_fast_greedy) q4lp_win->telemetry->fast_greedy_rows += (uint64_t) T;\n"
                "            else q4lp_win->telemetry->gpu_masked_rows += (uint64_t) T;\n"
                "        }\n"
                "        if (!q4lp_fast_greedy) {\n"
                "            ensure_full_logits(T, false);\n"
                "            ensure_head_logits(T);\n"
                "            SamplerParams sp = sampling_;\n"
                "            sp.counter = (uint64_t) last_pos0_;\n"
                "            sp.q4lp_strict = true;\n"
                "            int q_slots[16] = {};\n"
                "            std::vector<uint32_t> q_custom;\n"
                "            int q_ncustom = 0;\n"
                "            qwen4::strata_bridge::prepare_window_slots(*q4lp_win, q_slots, q_custom, q_ncustom);\n"
                "            const auto& q_roots = qwen4::strata_bridge::get_root_full_masks_u32(*q4lp_win->policy, q4lp_win->extra_allow);\n"
                "            const int q_w32 = (int) (q4lp_win->policy->bit_words * 2);\n"
                "            const auto* q_tbits = reinterpret_cast<const uint32_t*>(q4lp_win->policy->target_script_bits.data());\n"
                "            if (!q4lp_mask_head_logits_gpu(head_logits_, T, (int) n_vocab_, q_w32, q4lp_win->policy_cache_key, q_roots.data(), (int) q4lp_win->policy->dfa.num_roots, q_tbits, q_slots, q_custom.empty() ? nullptr : q_custom.data(), q_ncustom, q4lp_win->mthr_delta, q4lp_win->mthr_margin, cs_)) {\n"
                "                err = \"q4lp: GPU mask launch failed in pl_finish()\";\n"
                "                return false;\n"
                "            }\n"
                "            sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
                "            if (!q4lp_sentinel_guard_and_reset_gpu(m_out_, T, q4lp_win->mthr_delta, q4lp_win->mthr_margin, cs_) || cudaStreamSynchronize(cs_) != cudaSuccess) {\n"
                "                err = \"q4lp: GPU sample/guard failed in pl_finish()\";\n"
                "                return false;\n"
                "            }\n"
                "            for (int t = 0; t < T; ++t) {\n"
                "                const int32_t picked = ((volatile int32_t*) h_out_)[t];\n"
                "                if (picked == -2) { err = \"q4lp: non-finite logits in pl_finish\"; return false; }\n"
                "                if (picked < 0) { err = \"q4lp: empty valid support in pl_finish\"; return false; }\n"
                "            }\n"
                "        }\n"
                "    } else if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {\n"
                "        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)\n"
                "        SamplerParams sp = sampling_;\n"
                "        sp.counter = (uint64_t) last_pos0_;\n"
                "        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
                "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {\n"
                "            err = \"verify: the head sampling failed\";\n"
                "            return false;\n"
                "        }\n"
                "    }",
            ),
        ]),
        # 4. generate.cpp: full request parsing, policy loading, WindowScope on run() & pl_finish(), AND post-STRATA_FOLLOW commit_barrier!
        "engine/src/program/generate.cpp": ('#include "qwen4_strata_bridge.hpp"\n', [
            (
                "            bool req_bias_present = false;",
                "            bool req_bias_present = false;\n"
                "            std::string req_lang_profile;\n"
                "            std::string req_lang_allow;\n"
                "            float req_lang_mthr = 0.0f;\n"
                "            float req_lang_margin = 0.5f;",
            ),
            (
                "                    else if (key == \"pen_from\") req_pen_from = std::atoll(tok.c_str() + eq + 1);",
                "                    else if (key == \"lang_profile\") req_lang_profile = tok.substr(eq + 1);\n"
                "                    else if (key == \"lang_allow\") req_lang_allow = tok.substr(eq + 1);\n"
                "                    else if (key == \"lang_mthr\") req_lang_mthr = fv;\n"
                "                    else if (key == \"lang_margin\") req_lang_margin = fv;\n"
                "                    else if (key == \"pen_from\") req_pen_from = std::atoll(tok.c_str() + eq + 1);",
            ),
            (
                "            std::string emb_path;\n"
                "            if (geni && endp != nullptr) {",
                "            const qwen4::policy::CompiledPolicy* q4lp_active_policy = nullptr;\n"
                "            uint16_t q4lp_state = 0;\n"
                "            int64_t q4lp_partial_pieces = 0;\n"
                "            std::vector<uint32_t> q4lp_extra_allow;\n"
                "            qwen4::strata_bridge::RequestTelemetry q4lp_tel;\n"
                "            if (!req_lang_profile.empty()) {\n"
                "                if (geni || req_prefill_only || req_bias_present || req_logprobs >= 0 || o.batch ||\n"
                "                    (use_mtp && mtp.coupled())) {\n"
                "                    std::printf(\"ERR lang_profile requires text path without batch/logprobs/logit_bias/coupled-mtp\\n\");\n"
                "                    continue;\n"
                "                }\n"
                "                std::string q4lp_err;\n"
                "                q4lp_active_policy = qwen4::strata_bridge::load_profile_cached(req_lang_profile, (uint32_t) n_vocab, q4lp_err);\n"
                "                if (!q4lp_active_policy) {\n"
                "                    std::printf(\"ERR lang_profile: %s\\n\", q4lp_err.c_str());\n"
                "                    continue;\n"
                "                }\n"
                "                if (!req_lang_allow.empty())\n"
                "                    qwen4::strata_bridge::parse_lang_allow(req_lang_allow, (uint32_t) n_vocab, q4lp_extra_allow);\n"
                "            }\n"
                "            std::string emb_path;\n"
                "            if (geni && endp != nullptr) {",
            ),
            (
                "                            if (!v.pl_finish(outp.data(), err)) return die(err);",
                "                            {\n"
                "                                if (q4lp_active_policy) {\n"
                "                                    auto q4lp_w = qwen4::strata_bridge::preview_window(*q4lp_active_policy, q4lp_state, A.tok, A.T, false, produced_n, max_new, req_lang_mthr, q4lp_extra_allow.empty() ? nullptr : &q4lp_extra_allow, req_lang_margin, &q4lp_tel);\n"
                "                                    qwen4::strata_bridge::WindowScope q4lp_scope(&q4lp_w);\n"
                "                                    if (!v.pl_finish(outp.data(), err)) return die(err);\n"
                "                                } else {\n"
                "                                    if (!v.pl_finish(outp.data(), err)) return die(err);\n"
                "                                }\n"
                "                            }",
            ),
            (
                "                    if (!V1(A).pl_commit_async(a + 1, err)) return die(err);",
                "                    if (q4lp_active_policy) {\n"
                "                        const int q_cnt = (int) std::min<int64_t>(a + 1, max_new - produced_n);\n"
                "                        if (q_cnt > 0 && qwen4::strata_bridge::commit_barrier(*q4lp_active_policy, q4lp_state, outp.data(), q_cnt, produced_n, max_new, q4lp_partial_pieces, q4lp_extra_allow.empty() ? nullptr : &q4lp_extra_allow) != qwen4::policy::STATUS_OK)\n"
                "                            return die(\"q4lp: commit barrier rejected token before KV commit\");\n"
                "                    }\n"
                "                    if (!V1(A).pl_commit_async(a + 1, err)) return die(err);",
            ),
            (
                "                if (!ver.commit(a + 1, err)) {",
                "                if (q4lp_active_policy) {\n"
                "                    const int q_first = merged ? a : 0;\n"
                "                    const int q_cnt = (int) std::min<int64_t>(a - q_first + 1, max_new - produced_n);\n"
                "                    if (q_cnt > 0 && qwen4::strata_bridge::commit_barrier(*q4lp_active_policy, q4lp_state, outv.data() + q_first, q_cnt, produced_n, max_new, q4lp_partial_pieces, q4lp_extra_allow.empty() ? nullptr : &q4lp_extra_allow) != qwen4::policy::STATUS_OK) {\n"
                "                        if (adapt_thr.joinable()) adapt_thr.join();\n"
                "                        std::printf(\"ERR q4lp: commit barrier rejected token before ver.commit\\n\");\n"
                "                        return 1;\n"
                "                    }\n"
                "                }\n"
                "                if (!ver.commit(a + 1, err)) {",
            ),
            (
                "            if (yielded_at >= 0) std::printf(\"YIELDED %d %lld\\n\", yielded_slot, (long long) yielded_at);",
                "            if (q4lp_active_policy) {\n"
                "                uint64_t q_forbid_top1 = 0, q_mthr_hits = 0;\n"
                "                strata::kernels::q4lp_read_and_reset_gpu_telemetry(&q_forbid_top1, &q_mthr_hits);\n"
                "                std::fprintf(stderr, \"strata serve: q4lp profile=%s rows=%llu fast_greedy=%llu gpu_masked=%llu forbid_top1_blocked=%llu mthr_triggered=%llu extra_allow=%zu mthr=%.2f margin=%.2f\\n\",\n"
                "                             req_lang_profile.c_str(), (unsigned long long) q4lp_tel.rows,\n"
                "                             (unsigned long long) q4lp_tel.fast_greedy_rows, (unsigned long long) q4lp_tel.gpu_masked_rows,\n"
                "                             (unsigned long long) q_forbid_top1, (unsigned long long) q_mthr_hits,\n"
                "                             q4lp_extra_allow.size(), (double) req_lang_mthr, (double) req_lang_margin);\n"
                "            }\n"
                "            if (yielded_at >= 0) std::printf(\"YIELDED %d %lld\\n\", yielded_slot, (long long) yielded_at);",
            ),
        ]),
        # 5. terminal/serve/server.py: REAL request admission in Service.prepare() + typed VisibleStreamGuard in Service.run()!
        "terminal/serve/server.py": ("", [
            (
                "from serve import logit_bias as bias_api  # noqa: E402",
                "from serve import logit_bias as bias_api  # noqa: E402\n"
                "from qwen4_lang_policy import resolve_language_plan, VisibleStreamGuard, append_routing_telemetry  # noqa: E402\n\n"
                "def _q4lp_operator_enabled() -> bool:\n"
                "    p = os.environ.get(\"STRATA_LANG_POLICY_STATE\")\n"
                "    if not p:\n"
                "        return False\n"
                "    try:\n"
                "        return Path(p).read_text(encoding=\"ascii\").strip() in (\"auto\", \"on\")\n"
                "    except (OSError, UnicodeError):\n"
                "        return False\n\n"
                "def _q4lp_admit_and_guard(req, messages, *, operator_enabled, engine_certified, registered_tools=frozenset(), tools_present=False):\n"
                "    plan = resolve_language_plan(\n"
                "        req, messages, operator_enabled=operator_enabled, engine_certified=engine_certified,\n"
                "        tools_present=tools_present, default_profile=os.environ.get(\"STRATA_DEFAULT_PROFILE\"),\n"
                "    )\n"
                "    _glits = tuple(dict.fromkeys(list(plan.preserve_literals) + [ch for lit in plan.preserve_literals for ch in lit if ord(ch) > 127]))\n"
                "    guard = VisibleStreamGuard(plan.profile, allowed_literals=_glits, literal_max_occurrences=(32,) * len(_glits), registered_tools=registered_tools, allow_thinking=plan.allow_thinking) if plan.profile else None\n"
                "    return plan, guard",
            ),
            (
                '        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))',
                '        if sampling.get("_strata_lang_profile") and not sampling.get("strata_img_keys") and not sampling.get("strata_hy4_images"):\n'
                '            keys += f" lang_profile={sampling[\'_strata_lang_profile\']}"\n'
                '            mthr = sampling.get("_strata_lang_mthr")\n'
                '            if isinstance(mthr, (int, float)) and mthr > 0:\n'
                '                keys += f" lang_mthr={mthr:.2f}"\n'
                '            margin = sampling.get("_strata_lang_margin")\n'
                '            if isinstance(margin, (int, float)) and margin >= 0:\n'
                '                keys += f" lang_margin={margin:.2f}"\n'
                '            allow = sampling.get("_strata_lang_allow")\n'
                '            if isinstance(allow, str) and allow:\n'
                '                keys += f" lang_allow={allow}"\n'
                '        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))',
            ),
            (
                "        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.",
                "        if isinstance(req, dict):\n"
                "            _t_names = []\n"
                "            for _t in (tools or []):\n"
                "                if isinstance(_t, dict):\n"
                "                    if isinstance(_t.get(\"name\"), str): _t_names.append(_t[\"name\"])\n"
                "                    elif isinstance(_t.get(\"function\"), dict) and isinstance(_t[\"function\"].get(\"name\"), str): _t_names.append(_t[\"function\"][\"name\"])\n"
                "            _reg_tools = frozenset(_t_names)\n"
                "            _eng_ok = isinstance(self.engine, StrataEngine) and not getattr(self.engine, \"batch\", 0) and not getattr(self.engine, \"split_engine\", False)\n"
                "            _qplan, _qguard = _q4lp_admit_and_guard(req, messages, operator_enabled=_q4lp_operator_enabled(), engine_certified=_eng_ok, registered_tools=_reg_tools, tools_present=bool(tools))\n"
                "            append_routing_telemetry(_qplan, tools_present=bool(tools), n_tools=len(tools or []), n_messages=len(messages))\n"
                "            req[\"_strata_lang_header\"] = _qplan.header_value\n"
                "            if _qplan.profile:\n"
                "                req[\"_strata_lang_profile\"] = _qplan.profile\n"
                "                req[\"_strata_lang_mthr\"] = float(os.environ.get(\"STRATA_Q4LP_MTHR\", \"2.0\") if (_qplan.profile == \"ko\" and _qplan.use_mthr) else \"0.0\")\n"
                "                req[\"_strata_lang_margin\"] = float(os.environ.get(\"STRATA_Q4LP_MARGIN\", \"0.5\"))\n"
                "                req[\"_strata_lang_guard\"] = _qguard\n"
                "                _allow_ids = set()\n"
                "                _tok_obj = getattr(self, \"tok\", None)\n"
                "                if _tok_obj is not None and hasattr(_tok_obj, \"encode\"):\n"
                "                    _ctrl_toks = []\n"
                "                    if _qplan.allow_thinking or thinking_enabled(kwargs):\n"
                "                        _ctrl_toks.extend((\"<think>\", \"</think>\"))\n"
                "                    if tools:\n"
                "                        _ctrl_toks.extend((\"<tool_call>\", \"</tool_call>\"))\n"
                "                    for _ct in _ctrl_toks:\n"
                "                        try:\n"
                "                            _cids = _tok_obj.encode(_ct, parse_special=True)\n"
                "                            if len(_cids) == 1: _allow_ids.add(int(_cids[0]))\n"
                "                        except Exception:\n"
                "                            pass\n"
                "                    for _lit in _qplan.preserve_literals:\n"
                "                        if len(_allow_ids) >= 60: break\n"
                "                        try:\n"
                "                            _lids = _tok_obj.encode(_lit, parse_special=False)\n"
                "                            if len(_lids) == 1:\n"
                "                                _allow_ids.add(int(_lids[0]))\n"
                "                            else:\n"
                "                                for _tid in _lids:\n"
                "                                    if len(_allow_ids) >= 60: break\n"
                "                                    try:\n"
                "                                        _piece = _tok_obj.decode([_tid])\n"
                "                                        if \"\\ufffd\" not in _piece and any(ord(c) > 127 for c in _piece):\n"
                "                                            _allow_ids.add(int(_tid))\n"
                "                                    except Exception:\n"
                "                                        pass\n"
                "                            for _ch in _lit:\n"
                "                                if ord(_ch) > 127 and len(_allow_ids) < 60:\n"
                "                                    _cids = _tok_obj.encode(_ch, parse_special=False)\n"
                "                                    if len(_cids) == 1: _allow_ids.add(int(_cids[0]))\n"
                "                        except Exception:\n"
                "                            pass\n"
                "                if _allow_ids:\n"
                "                    req[\"_strata_lang_allow\"] = \",\".join(str(i) for i in sorted(_allow_ids))\n"
                "                if _qplan.directive and (_qplan.mode == \"sealed\" or os.environ.get(\"STRATA_Q4LP_INJECT_DIRECTIVE\") == \"1\"):\n"
                "                    if messages and isinstance(messages[0], dict) and messages[0].get(\"role\") == \"system\" and isinstance(messages[0].get(\"content\"), str):\n"
                "                        messages = [{**messages[0], \"content\": _qplan.directive + \"\\n\" + messages[0][\"content\"]}, *messages[1:]]\n"
                "                    else:\n"
                "                        messages = [{\"role\": \"system\", \"content\": _qplan.directive}, *messages]\n"
                "        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.",
            ),
            (
                "            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)",
                "            _qguard = sampling.get(\"_strata_lang_guard\") if isinstance(sampling, dict) else None\n"
                "            for _qk, _qp in self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):\n"
                "                if _qguard is not None:\n"
                "                    if _qk == \"event\" and getattr(_qp, \"kind\", None) == \"content\" and getattr(_qp, \"text\", None):\n"
                "                        _qguard.feed(_qp.text)\n"
                "                    elif _qk == \"done\":\n"
                "                        _qguard.finish()\n"
                "                yield _qk, _qp",
            ),
            (
                "        def end_headers(self):\n"
                "            # HTTP/1.0 without keep-alive:",
                '        def end_headers(self):\n'
                '            lp_hdr = getattr(self, "_strata_lang_policy_header", None)\n'
                '            if lp_hdr is not None:\n'
                '                self.send_header("X-Strata-Lang-Policy", lp_hdr)\n'
                '                self._strata_lang_policy_header = None\n'
                '            # HTTP/1.0 without keep-alive:',
            ),
            (
                '            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))',
                '            self._strata_lang_policy_header = req.get("_strata_lang_header")\n'
                '            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))',
            ),
            (
                '            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))',
                '            self._strata_lang_policy_header = req.get("_strata_lang_header")\n'
                '            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))',
            ),
            (
                '            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))',
                '            self._strata_lang_policy_header = req.get("_strata_lang_header")\n'
                '            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))',
            ),
        ]),
    }

    # Append per-device Zero-PCIe L2-resident root bitset cache + MTHR + auto-reset sentinel guard at end of sampler.cu
    sampler_cu_append = """
struct Q4lpDevCache {
    uint32_t* d_roots = nullptr;
    uint32_t* d_scratch = nullptr;
    uint32_t* d_tbits = nullptr;
    int* d_stats = nullptr;                    // [4 * 16]: nf, hv, max_v, max_f (auto-reset on GPU!)
    unsigned long long* d_telemetry = nullptr; // [2]: forbid_top1_blocked, mthr_triggered
    uint32_t* h_pin_scratch = nullptr;
    int cap_words32 = 0;
    uint64_t cached_policy_key = 0;
    bool stats_ready = false;
};

static thread_local Q4lpDevCache g_q4lp_cache[8];

bool q4lp_mask_head_logits_gpu(
    float* head_logits, int n_tokens, int n_vocab, int bit_words_u32,
    uint64_t policy_cache_key, const uint32_t* host_root_masks_u32, int root_count,
    const uint32_t* host_target_bits_u32, const int* row_slots,
    const uint32_t* host_custom_masks_u32, int n_custom_rows,
    float mthr_delta, float mthr_margin, void* stream)
{
    if (!head_logits || !policy_cache_key || !host_root_masks_u32 || !row_slots ||
        n_tokens <= 0 || n_tokens > 16 || n_vocab <= 0 || bit_words_u32 <= 0 ||
        root_count <= 0 || root_count > 4 || n_custom_rows < 0 || n_custom_rows > 16)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
    Q4lpDevCache& c = g_q4lp_cache[dev];
    auto cs = (cudaStream_t) stream;

    if (c.cap_words32 < bit_words_u32) {
        if (c.d_roots) cudaFree(c.d_roots);
        if (c.d_scratch) cudaFree(c.d_scratch);
        if (c.d_tbits) cudaFree(c.d_tbits);
        if (c.d_stats) cudaFree(c.d_stats);
        if (c.d_telemetry) cudaFree(c.d_telemetry);
        if (c.h_pin_scratch) cudaFreeHost(c.h_pin_scratch);
        c = Q4lpDevCache{};
        const size_t row_bytes = (size_t) bit_words_u32 * sizeof(uint32_t);
        if (cudaMalloc((void**) &c.d_roots, 4 * row_bytes) != cudaSuccess ||
            cudaMalloc((void**) &c.d_scratch, 16 * row_bytes) != cudaSuccess ||
            cudaMalloc((void**) &c.d_tbits, row_bytes) != cudaSuccess ||
            cudaMalloc((void**) &c.d_stats, 64 * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**) &c.d_telemetry, 2 * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemsetAsync(c.d_telemetry, 0, 2 * sizeof(unsigned long long), cs) != cudaSuccess ||
            cudaHostAlloc((void**) &c.h_pin_scratch, 16 * row_bytes, cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        c.cap_words32 = bit_words_u32;
    }

    // Upload L2-resident root bitsets (<=124 KiB) + target script bits (31 KiB) ONCE per (policy, extra_allow) key!
    if (c.cached_policy_key != policy_cache_key) {
        const size_t row_bytes = (size_t) bit_words_u32 * sizeof(uint32_t);
        if (cudaMemcpyAsync(c.d_roots, host_root_masks_u32, (size_t) root_count * row_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess)
            return false;
        if (host_target_bits_u32) {
            if (cudaMemcpyAsync(c.d_tbits, host_target_bits_u32, row_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess)
                return false;
        }
        c.cached_policy_key = policy_cache_key;
    }

    // Initialize d_stats ONCE; subsequent steps auto-reset inside q4lp_sentinel_guard_and_reset_kernel (0 PCIe)!
    if (!c.stats_ready) {
        static const int h_init[64] = {
            0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
            0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),
            (int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu),(int)(0xff800000u ^ 0x7fffffffu)
        };
        if (cudaMemcpyAsync(c.d_stats, h_init, sizeof(h_init), cudaMemcpyHostToDevice, cs) != cudaSuccess)
            return false;
        c.stats_ready = true;
    }

    // Copy ONLY rare custom rows (<1% of decode steps: mid-UTF-8 scalar or final 3 tokens) via pinned async staging!
    if (n_custom_rows > 0) {
        if (!host_custom_masks_u32) return false;
        const size_t bytes = (size_t) n_custom_rows * (size_t) bit_words_u32 * sizeof(uint32_t);
        std::memcpy(c.h_pin_scratch, host_custom_masks_u32, bytes);
        if (cudaMemcpyAsync(c.d_scratch, c.h_pin_scratch, bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            c.stats_ready = false;
            return false;
        }
    }

    q4lp_gpu::Q4lpRowSlots slots{};
    for (int t = 0; t < n_tokens; ++t) slots.slot[t] = row_slots[t];

    const dim3 grid(61, (unsigned) n_tokens);
    q4lp_gpu::q4lp_mask_and_stats_indexed_kernel<<<grid, 256, 0, cs>>>(
        head_logits, n_vocab, bit_words_u32, c.d_roots, c.d_scratch, slots,
        c.d_stats, c.d_stats + 16, c.d_stats + 32, c.d_stats + 48);
    if (mthr_delta > 0.0f && host_target_bits_u32) {
        q4lp_gpu::q4lp_mthr_boost_indexed_kernel<<<dim3(32, (unsigned) n_tokens), 256, 0, cs>>>(
            head_logits, n_vocab, bit_words_u32, c.d_roots, c.d_scratch, slots,
            c.d_tbits, c.d_stats + 32, c.d_stats + 48, mthr_delta, mthr_margin);
    }
    if (cudaGetLastError() != cudaSuccess) { c.stats_ready = false; return false; }
    return true;
}

bool q4lp_sentinel_guard_and_reset_gpu(int* out, int n_tokens, float mthr_delta, float mthr_margin, void* stream)
{
    if (!out || n_tokens <= 0 || n_tokens > 16) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
    Q4lpDevCache& c = g_q4lp_cache[dev];
    if (!c.d_stats) return false;
    auto cs = (cudaStream_t) stream;
    q4lp_gpu::q4lp_sentinel_guard_and_reset_kernel<<<1, 32, 0, cs>>>(
        out, n_tokens, c.d_stats, c.d_stats + 16, c.d_stats + 32, c.d_stats + 48,
        mthr_delta, mthr_margin, c.d_telemetry);
    if (cudaGetLastError() != cudaSuccess) { c.stats_ready = false; return false; }
    return true;
}

void q4lp_read_and_reset_gpu_telemetry(uint64_t* forbid_top1_blocked, uint64_t* mthr_triggered)
{
    uint64_t tot_forbid = 0, tot_mthr = 0;
    int orig_dev = -1;
    (void) cudaGetDevice(&orig_dev);
    for (int d = 0; d < 8; ++d) {
        if (!g_q4lp_cache[d].d_telemetry) continue;
        if (cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        unsigned long long h[2] = {0, 0};
        if (cudaMemcpy(h, g_q4lp_cache[d].d_telemetry, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess) {
            tot_forbid += (uint64_t) h[0];
            tot_mthr += (uint64_t) h[1];
            (void) cudaMemset(g_q4lp_cache[d].d_telemetry, 0, sizeof(h));
        } else {
            (void) cudaGetLastError();
        }
    }
    if (orig_dev >= 0) (void) cudaSetDevice(orig_dev);
    if (forbid_top1_blocked) *forbid_top1_blocked = tot_forbid;
    if (mthr_triggered) *mthr_triggered = tot_mthr;
}
"""

    if server_only_text is not None:
        _, spairs = specs["terminal/serve/server.py"]
        patched_srv = _sub1(server_only_text, spairs, "terminal/serve/server.py")
        ast.parse(patched_srv, filename="terminal/serve/server.py")
        return {"terminal/serve/server.py": patched_srv}

    out = {rel: prefix + _sub1((strata_root / rel).read_text(encoding="utf-8"), pairs, rel) for rel, (prefix, pairs) in specs.items()}
    out["engine/src/program/generate.cpp"] = _patch_generate_ver_run(out["engine/src/program/generate.cpp"])
    scu = out["engine/src/kernels/cuda/sampler.cu"]
    ns_end = "}  // namespace strata::kernels"
    if scu.count(ns_end) != 1:
        ns_end = "} // namespace strata::kernels"
    if scu.count(ns_end) != 1:
        raise ValueError("sampler.cu: could not locate unique namespace strata::kernels closing brace")
    out["engine/src/kernels/cuda/sampler.cu"] = scu.replace(ns_end, sampler_cu_append + "\n" + ns_end, 1)
    ast.parse(out["terminal/serve/server.py"], filename="terminal/serve/server.py")
    return out
