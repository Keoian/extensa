// Rank-based top-k for the DFlash2 draft candidates (topk_logprobs). Included by dflash2_ops.cu inside its anonymous
// namespace, after topk_better / block_best_256 / warp_sum and the kTopk* constants.
//
// Same bytes as topk_chunk_kernel + topk_merge_kernel: the max / sum-exp / logsumexp code is copied verbatim (same
// reductions in the same order), and the selected list is the same one. The old kernels take row_k times the next
// entry in the total order (value desc, id asc) with a block-wide argmax (2 barriers + 10 shuffles per pick); here
// the top row_k of that order are found by rank:
//   each thread's best entry -> bitonic sort of the 256 thread-bests -> the row_k-th of them is a lower bound
//   (row_k distinct entries are >= it, so every entry of the true top row_k is >= it) -> the <= 8 x row_k entries
//   >= the bound (only the row_k threads whose best is >= it hold any) are ranked against each other (rank = number
//   of better ones) and written at their rank.
// Ids are distinct within a chunk (i0 + i; the supplement list is kept distinct by supp_bitset_) and across chunks,
// so the ranks are distinct. Entries the old loops never take are excluded the same way (value <= -FLT_MAX/2, NaN,
// +inf; merge: id < 0 or id >= vocab), and ranks with no entry get the old fill values.

constexpr uint32_t kTopkRankCap = 8u * kTopkMaxK;

__device__ __forceinline__ bool topk_sel_valid(float v) {
    // The old loops skip v <= -FLT_MAX/2; NaN and +inf never pass topk_after(v, id, FLT_MAX, -1).
    return v > -FLT_MAX * 0.5f && v <= FLT_MAX;
}

// Top row_k (row_k <= 64) of s_val[0..n) (n <= 2048, ids from id_of(i)), 256 threads. s_fv / s_fi: kTopkRankCap
// scratch pairs. Calls put(rank, v, id) once per selected entry; returns the number selected (all threads).
template <typename IdOf, typename Put>
__device__ __forceinline__ uint32_t topk_rank_select_256(const float* s_val,
                                                         IdOf id_of,
                                                         uint32_t n,
                                                         uint32_t row_k,
                                                         float* s_fv,
                                                         int32_t* s_fi,
                                                         uint32_t* s_cn,
                                                         uint32_t tid,
                                                         Put put) {
    if (tid == 0u) *s_cn = 0u;
    float sv = -FLT_MAX;  // sentinel (-FLT_MAX, INT_MAX): below every selectable entry
    int32_t si = 0x7fffffff;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = s_val[i];
        if (!topk_sel_valid(v)) continue;
        const int32_t idx = id_of(i);
        if (topk_better(v, idx, sv, si)) { sv = v; si = idx; }
    }
    // Bitonic sort of the thread-bests, best first: shuffles below distance 32, shared memory (2 buffers) above.
    float (*s_bv)[256] = reinterpret_cast<float (*)[256]>(s_fv);
    int32_t (*s_bi)[256] = reinterpret_cast<int32_t (*)[256]>(s_fi);
    uint32_t buf = 0u;
#pragma unroll
    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
#pragma unroll
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            float pv;
            int32_t pi;
            if (j < 32u) {
                pv = __shfl_xor_sync(0xffffffffu, sv, j, 32);
                pi = __shfl_xor_sync(0xffffffffu, si, j, 32);
            } else {
                s_bv[buf][tid] = sv;
                s_bi[buf][tid] = si;
                __syncthreads();
                pv = s_bv[buf][tid ^ j];
                pi = s_bi[buf][tid ^ j];
                buf ^= 1u;
            }
            const bool want_better = (((tid & j) == 0u) == ((tid & k) == 0u));
            const bool take = want_better ? topk_better(pv, pi, sv, si) : topk_better(sv, si, pv, pi);
            if (take) { sv = pv; si = pi; }
        }
    }
    s_bv[buf][tid] = sv;
    s_bi[buf][tid] = si;
    __syncthreads();
    const float bnd_v = s_bv[buf][row_k - 1u];
    const int32_t bnd_i = s_bi[buf][row_k - 1u];
    const bool bnd_none = !topk_sel_valid(bnd_v);  // fewer than row_k thread-bests: take every selectable entry
    __syncthreads();                               // the candidate list reuses the exchange buffers
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = s_val[i];
        if (!topk_sel_valid(v)) continue;
        const int32_t idx = id_of(i);
        if (bnd_none || !topk_better(bnd_v, bnd_i, v, idx)) {
            const uint32_t slot = atomicAdd(s_cn, 1u);
            if (slot < kTopkRankCap) {
                s_fv[slot] = v;
                s_fi[slot] = idx;
            }
        }
    }
    __syncthreads();
    const uint32_t cn = min(*s_cn, kTopkRankCap);
    for (uint32_t c = tid; c < cn; c += 256u) {
        const float v = s_fv[c];
        const int32_t idx = s_fi[c];
        uint32_t rank = 0u;
        for (uint32_t o = 0u; o < cn; ++o) {
            if (topk_better(s_fv[o], s_fi[o], v, idx)) ++rank;
        }
        if (rank < row_k) put(rank, v, idx);
    }
    return min(cn, row_k);
}

__global__ void topk_chunk_rank_kernel(const float* __restrict__ logits,
                                       uint32_t vocab,
                                       uint32_t total_vocab,
                                       const float* __restrict__ sp_logits,
                                       uint32_t sp_id_base,
                                       uint32_t sp_count,
                                       const int32_t* __restrict__ sp_ids,
                                       const uint32_t* __restrict__ sp_count_dev,
                                       uint32_t top_k,
                                       uint32_t row0_top_k,
                                       uint32_t n_lo_chunks,
                                       uint32_t n_chunks,
                                       float* __restrict__ scratch) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_k = (row == 0u && row0_top_k > top_k) ? row0_top_k : top_k;
    const bool is_sp = (sp_logits != nullptr && chunk == n_lo_chunks);
    const uint32_t i0 = is_sp ? sp_id_base : (chunk * kTopkChunk);
    ::extensa::pdl_wait();
    const uint32_t n = is_sp
        ? ((sp_count_dev != nullptr) ? min(sp_count, *sp_count_dev) : sp_count)
        : ((i0 + kTopkChunk <= vocab) ? kTopkChunk : (vocab - i0));
    const float* src = is_sp
        ? (sp_logits + static_cast<size_t>(row) * sp_count)
        : (logits + static_cast<size_t>(row) * vocab + i0);

    float* part = scratch + (static_cast<size_t>(row) * n_chunks + chunk) * kTopkPartStride;
    if (n == 0u) {
        if (tid == 0u) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
            for (uint32_t k = 0; k < row_k; ++k) {
                reinterpret_cast<int32_t*>(part)[2u + k] = -1;
                part[2u + kTopkMaxK + k] = -FLT_MAX;
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    __shared__ float s_x[kTopkChunk];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_fv[kTopkRankCap];
    __shared__ int32_t s_fi[kTopkRankCap];
    __shared__ uint32_t s_cn;

    // max and sum: verbatim from topk_chunk_kernel
    float mx = -FLT_MAX;
    for (uint32_t i = tid; i < n; i += 256u) {
        bool valid = true;
        if (is_sp && sp_ids != nullptr) {
            const int32_t sid = sp_ids[i];
            valid = (sid >= static_cast<int32_t>(vocab) && static_cast<uint32_t>(sid) < total_vocab);
        }
        const float v = valid ? src[i] : -FLT_MAX;
        s_x[i] = v;
        if (valid) mx = fmaxf(mx, v);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    if (mx > -FLT_MAX * 0.5f) {
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v > -FLT_MAX * 0.5f) sum += expf(v - mx);
        }
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[0] = mx;
        part[1] = tot;
    }

    const bool sp_map = is_sp && sp_ids != nullptr;
    const uint32_t n_sel = topk_rank_select_256(
        s_x, [&](uint32_t i) -> int32_t { return sp_map ? sp_ids[i] : static_cast<int32_t>(i0 + i); },
        n, row_k, s_fv, s_fi, &s_cn, tid,
        [&](uint32_t r, float v, int32_t id) {
            reinterpret_cast<int32_t*>(part)[2u + r] = id;
            part[2u + kTopkMaxK + r] = v;
        });
    for (uint32_t k = n_sel + tid; k < row_k; k += 256u) {  // the old loop's fill: id -1, value -FLT_MAX
        reinterpret_cast<int32_t*>(part)[2u + k] = -1;
        part[2u + kTopkMaxK + k] = -FLT_MAX;
    }
    ::extensa::pdl_trigger();
}

// Merge: n_chunks x row_k <= kTopkChunk candidates (else the old merge kernel runs).
__global__ void topk_merge_rank_kernel(uint32_t vocab,
                                       uint32_t top_k,
                                       uint32_t row0_top_k,
                                       uint32_t n_chunks,
                                       const float* __restrict__ scratch,
                                       int32_t* __restrict__ out_ids,
                                       float* __restrict__ out_lp,
                                       float* __restrict__ out_lse) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_k = (row == 0u && row0_top_k > top_k) ? row0_top_k : top_k;
    const uint32_t out_stride = (row0_top_k > top_k) ? row0_top_k : top_k;
    const float* parts = scratch + static_cast<size_t>(row) * n_chunks * kTopkPartStride;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_lse;
    __shared__ float s_cv[kTopkChunk];
    __shared__ int32_t s_ci[kTopkChunk];
    __shared__ float s_fv[kTopkRankCap];
    __shared__ int32_t s_fi[kTopkRankCap];
    __shared__ uint32_t s_cn;

    ::extensa::pdl_wait();
    // logsumexp: verbatim from topk_merge_kernel
    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        mx = fmaxf(mx, parts[static_cast<size_t>(c) * kTopkPartStride]);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        const float cmx = parts[static_cast<size_t>(c) * kTopkPartStride];
        const float csum = parts[static_cast<size_t>(c) * kTopkPartStride + 1u];
        if (csum > 0.0f) sum += csum * expf(cmx - mx);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        s_lse = mx + logf(tot);
        if (out_lse != nullptr) out_lse[row] = s_lse;
    }

    const uint32_t total = n_chunks * row_k;
    for (uint32_t idx = tid; idx < total; idx += 256u) {
        const uint32_t c = idx / row_k;
        const uint32_t k = idx - c * row_k;
        const float* part = parts + static_cast<size_t>(c) * kTopkPartStride;
        const int32_t id = reinterpret_cast<const int32_t*>(part)[2u + k];
        const float v = part[2u + kTopkMaxK + k];
        s_cv[idx] = (id >= 0 && static_cast<uint32_t>(id) < vocab) ? v : -FLT_MAX;  // old merge skips these ids
        s_ci[idx] = id;
    }
    __syncthreads();
    const float lse = s_lse;
    const uint32_t n_sel = topk_rank_select_256(
        s_cv, [&](uint32_t i) -> int32_t { return s_ci[i]; }, total, row_k, s_fv, s_fi, &s_cn, tid,
        [&](uint32_t r, float v, int32_t id) {
            out_ids[static_cast<size_t>(row) * out_stride + r] = id;
            out_lp[static_cast<size_t>(row) * out_stride + r] = v - lse;
        });
    for (uint32_t j = n_sel + tid; j < row_k; j += 256u) {  // the old loop's fill: bi 0x7fffffff, bv -FLT_MAX
        out_ids[static_cast<size_t>(row) * out_stride + j] = 0x7fffffff;
        out_lp[static_cast<size_t>(row) * out_stride + j] = -FLT_MAX - lse;
    }
    ::extensa::pdl_trigger();
}
