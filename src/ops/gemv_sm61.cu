#include "gemv_common.cuh"

#include <type_traits>

namespace extensa::ops {

using namespace detail;

namespace {

// ---------------------------------------------------------------------------
// sm_61 INT8 scratch slab: sized for B=8 x cols=10240 (160 KiB).
//   [0   ..  96 KiB): x_q8    (8 * 10240 = 80 KiB)
//   [96  .. 128 KiB): x_sum16 (8 * 640  int32 = 20 KiB)
//   [128 .. 160 KiB): x_sc32  (8 * 320  f32  = 10 KiB)
// Eagerly allocated at BlasContext::init (never inside CUDA graph capture) and
// reset before cudaDeviceReset (--idle-sleep) via reset_sm61_q8_scratch_state().
// ---------------------------------------------------------------------------
static constexpr uint32_t kSm61Q8MaxCols = 10240u;
static uint8_t* g_sm61_q8_scratch_base = nullptr;

// EXTENSA_EXACT_CHECK=1 (diagnostic, off by default): replaced kernels also run their old form into a shadow buffer
// from a small device pool allocated at init (never inside graph capture), and a compare kernel counts differing
// 32-bit words; debug_cmp_report() reads the totals (synchronous; call outside capture).
static uint8_t* g_dbg_pool = nullptr;
static size_t g_dbg_pool_used = 0u;
static constexpr size_t kDbgPoolBytes = 4ull << 20;
static unsigned long long* g_dbg_cnt = nullptr;  // [0] words compared, [1] differing words

__global__ void dbg_cmp_words_kernel(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, uint32_t n,
                                     unsigned long long* __restrict__ cnt) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool in = (i < n);
    const bool d = in && (a[i] != b[i]);
    const uint32_t n_in = __popc(__ballot_sync(0xffffffffu, in));
    const uint32_t n_d = __popc(__ballot_sync(0xffffffffu, d));
    if ((threadIdx.x & 31u) == 0u) {
        if (n_in) atomicAdd(&cnt[0], static_cast<unsigned long long>(n_in));
        if (n_d) atomicAdd(&cnt[1], static_cast<unsigned long long>(n_d));
    }
}

static bool exact_check_on() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_EXACT_CHECK");
        return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
    }();
    return on;
}

// Pre-quantized activations: a producer kernel already wrote x's per-32 int8 bytes + scales (natural order) into the
// scratch (ops::q8_per32_warp_store, same arithmetic as quantize_mixed_q8_per32_sm61_kernel), and the next sm_61
// NVFP4 GEMV of the same x (pointer, rows, cols) skips its quantize launch. Any other scratch user clears the note.
static const float* g_preq_x = nullptr;
static uint32_t g_preq_rows = 0u;
static uint32_t g_preq_cols = 0u;
static uint32_t g_preq_fmt = 0u;  // 0: natural order (NVFP4 GEMVs), 1: Q6 dp4a order + per-16 sums (Q6 GEMVs)

static bool take_prequant(const float* x, uint32_t rows, uint32_t cols, uint32_t fmt = 0u) {
    const bool hit = (x != nullptr && x == g_preq_x && rows == g_preq_rows && cols == g_preq_cols && fmt == g_preq_fmt);
    g_preq_x = nullptr;
    return hit;
}

static bool sm61_q8_scratch(uint8_t*& x_q8, int32_t*& x_sum16, float*& x_sc32, std::string& err) {
    g_preq_x = nullptr;
    if (g_sm61_q8_scratch_base == nullptr && !ensure_sm61_q8_scratch(err)) return false;
    x_q8 = g_sm61_q8_scratch_base;
    x_sum16 = reinterpret_cast<int32_t*>(g_sm61_q8_scratch_base + (96ull << 10));
    x_sc32 = reinterpret_cast<float*>(g_sm61_q8_scratch_base + (128ull << 10));
    return true;
}

// ---------------------------------------------------------------------------
// sm_61 B2: grouped NVFP4 MoE & draft GEMV via __dp4a on int8-unpacked E2M1.
// Every E2M1 magnitude is a half-integer, so int8 code = 2x value in
// {0,1,2,3,4,6,8,12} (two's-complement sign); the 0.5 folds into the scale
// and both dot sides are signed -> ZERO-bias __dp4a.
// ---------------------------------------------------------------------------

// 8 packed NVFP4 nibbles (uint32; nibble k = weight k) -> 2 int8 dp4a words in
// natural column order. Dual __byte_perm LUT (pos/neg pools) + PRMT sign-mask
// select; 7 ops / 8 weights. Bit 3 of each selector nibble sign-extends in
// __byte_perm, hence the 0x7777 masks.
__device__ __forceinline__ void fp4x8_to_i8x2(uint32_t w, int (&out)[2]) {
    const uint32_t mag = w & 0x77777777u;
    const uint32_t sel = (w >> 3) & 0x11111111u;
    const uint32_t pos0 = __byte_perm(0x03020100u, 0x0C080604u, mag & 0xFFFFu);
    const uint32_t neg0 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag & 0xFFFFu);
    const uint32_t m0 = __byte_perm(0x0000FF00u, 0u, sel & 0xFFFFu);
    out[0] = static_cast<int>((pos0 & ~m0) | (neg0 & m0));
    const uint32_t pos1 = __byte_perm(0x03020100u, 0x0C080604u, mag >> 16);
    const uint32_t neg1 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag >> 16);
    const uint32_t m1 = __byte_perm(0x0000FF00u, 0u, sel >> 16);
    out[1] = static_cast<int>((pos1 & ~m1) | (neg1 & m1));
}

// 16 packed NVFP4 nibbles (uint2 row bytes; byte j = weights 2j/2j+1) -> 4 int8 dp4a words.
__device__ __forceinline__ void fp4x16_to_i8x4(uint2 u, int (&w4)[4]) {
    int a[2], b[2];
    fp4x8_to_i8x2(u.x, a);
    fp4x8_to_i8x2(u.y, b);
    w4[0] = a[0];
    w4[1] = a[1];
    w4[2] = b[0];
    w4[3] = b[1];
}

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: all 16 nibble codes, 8 lanes each.
__global__ void fp4_i8_lut_check_kernel(int32_t* out_dev) {
    const uint32_t c = threadIdx.x;
    int a[2];
    fp4x8_to_i8x2(c * 0x11111111u, a);
    out_dev[c * 2u] = a[0];
    out_dev[c * 2u + 1u] = a[1];
}

// Per-layer x quantization for the B2 path: natural byte order (byte k = col k), per-32 amax scale.
__global__ void quantize_mixed_q8_per32_sm61_kernel(const float* __restrict__ x,
                                                    uint8_t* __restrict__ x_q8,
                                                    float* __restrict__ x_sc,
                                                    uint32_t cols) {
    const uint32_t g = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t e = g * 32u + t;
    const float v = x[static_cast<size_t>(b) * cols + e];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[static_cast<size_t>(b) * cols + e] = static_cast<uint8_t>(q);
    if (t == 0u) x_sc[static_cast<size_t>(b) * (cols >> 5) + g] = nz ? (am / 127.0f) : 1.0f;
}

// The GEMV's x quantize: skipped when pre-quantized; in EXTENSA_EXACT_CHECK mode the skipped quantize runs into a
// shadow buffer and its bytes and scales are compared with the producer's.
static void sm61_quantize_x(bool preq, const float* x, uint8_t* xq8, float* xsc32, uint32_t cols, uint32_t rows,
                            cudaStream_t cs) {
    if (!preq) {
        quantize_mixed_q8_per32_sm61_kernel<<<dim3(cols >> 5, rows), 32u, 0, cs>>>(x, xq8, xsc32, cols);
        return;
    }
    if (!exact_check_on() || g_dbg_cnt == nullptr) return;
    static uint8_t* sh = nullptr;
    if (sh == nullptr) sh = static_cast<uint8_t*>(debug_pool_alloc(96u << 10));
    if (sh == nullptr) return;
    float* sh_sc = reinterpret_cast<float*>(sh + (80u << 10));
    quantize_mixed_q8_per32_sm61_kernel<<<dim3(cols >> 5, rows), 32u, 0, cs>>>(x, sh, sh_sc, cols);
    debug_cmp_words(sh, xq8, rows * cols / 4u, cs);
    debug_cmp_words(sh_sc, xsc32, rows * (cols >> 5), cs);
}

// quantize_mixed_q8_per32_sm61_kernel + zeroing of the grouped MoE output (same grid covers batch x cols).
// Replaces the cudaMemsetAsync in nvfp4_experts_batch_grouped_q8: on a GTX 1070 under WDDM a memset node
// followed by a kernel costs ~40 us even inside a CUDA graph (memset 5 us, kernel 5 us, pair 47 us).
__global__ void quantize_mixed_q8_per32_zero_sm61_kernel(const float* __restrict__ x,
                                                         uint8_t* __restrict__ x_q8,
                                                         float* __restrict__ x_sc,
                                                         uint32_t cols,
                                                         float* __restrict__ zero_out) {
    const uint32_t g = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t e = g * 32u + t;
    const float v = x[static_cast<size_t>(b) * cols + e];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[static_cast<size_t>(b) * cols + e] = static_cast<uint8_t>(q);
    if (t == 0u) x_sc[static_cast<size_t>(b) * (cols >> 5) + g] = nz ? (am / 127.0f) : 1.0f;
    zero_out[static_cast<size_t>(b) * cols + e] = 0.0f;
}

// EXTENSA_MOE_ZERO_FUSE=0 restores the cudaMemsetAsync of the grouped MoE output.
static bool moe_zero_fuse_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_MOE_ZERO_FUSE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// sm_61 dp4a batched NVFP4 GEMV (4 warps = 4 rows/CTA) for DFlash2 / Inkling2 draft linears.
template <int B>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_batch_dp4a_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_gscales,
                                  const float* __restrict__ w_row_scales,
                                  const uint8_t* __restrict__ x_q8,
                                  const float* __restrict__ x_sc32,
                                  float* __restrict__ y,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint8_t* w_row = w_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* s_row = w_gscales + static_cast<size_t>(row) * ng;
    const float rsc_h = 0.5f * w_row_scales[row];  // 0.5 = the E2M1 code x2 fold

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;

    for (uint32_t g = lane; g < ng; g += 32u) {
        const uint2 u = reinterpret_cast<const uint2*>(w_row)[g];
        int w4[4];
        fp4x16_to_i8x4(u, w4);
        const float wsc = rsc_h * ue4m3_to_f32_fast(s_row[g] & 0x7Fu);
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
            int32_t d = __dp4a(w4[0], static_cast<int>(xw.x), 0);
            d = __dp4a(w4[1], static_cast<int>(xw.y), d);
            d = __dp4a(w4[2], static_cast<int>(xw.z), d);
            d = __dp4a(w4[3], static_cast<int>(xw.w), d);
            acc[b] = fmaf(static_cast<float>(d), wsc * xsc, acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
    }
}

// sm_61 dp4a fused NVFP4 Gate+Up+SwiGLU (4 warps = 4 rows/CTA).
template <int B>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_gate_up_swiglu_dp4a_kernel(const uint8_t* __restrict__ g_data,
                                           const uint8_t* __restrict__ g_gscales,
                                           const float* __restrict__ g_row_scales,
                                           const uint8_t* __restrict__ u_data,
                                           const uint8_t* __restrict__ u_gscales,
                                           const float* __restrict__ u_row_scales,
                                           const uint8_t* __restrict__ x_q8,
                                           const float* __restrict__ x_sc32,
                                           float* __restrict__ out,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint8_t* g_row = g_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* gs_row = g_gscales + static_cast<size_t>(row) * ng;
    const uint8_t* u_row = u_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* us_row = u_gscales + static_cast<size_t>(row) * ng;
    const float grsc_h = 0.5f * g_row_scales[row];
    const float ursc_h = 0.5f * u_row_scales[row];

    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        g_acc[b] = 0.f;
        u_acc[b] = 0.f;
    }

    for (uint32_t g = lane; g < ng; g += 32u) {
        const uint2 gu = reinterpret_cast<const uint2*>(g_row)[g];
        const uint2 uu = reinterpret_cast<const uint2*>(u_row)[g];
        int gw4[4], uw4[4];
        fp4x16_to_i8x4(gu, gw4);
        fp4x16_to_i8x4(uu, uw4);
        const float gsc = grsc_h * ue4m3_to_f32_fast(gs_row[g] & 0x7Fu);
        const float usc = ursc_h * ue4m3_to_f32_fast(us_row[g] & 0x7Fu);
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
            int32_t dg = __dp4a(gw4[0], static_cast<int>(xw.x), 0);
            dg = __dp4a(gw4[1], static_cast<int>(xw.y), dg);
            dg = __dp4a(gw4[2], static_cast<int>(xw.z), dg);
            dg = __dp4a(gw4[3], static_cast<int>(xw.w), dg);
            g_acc[b] = fmaf(static_cast<float>(dg), gsc * xsc, g_acc[b]);
            int32_t du = __dp4a(uw4[0], static_cast<int>(xw.x), 0);
            du = __dp4a(uw4[1], static_cast<int>(xw.y), du);
            du = __dp4a(uw4[2], static_cast<int>(xw.z), du);
            du = __dp4a(uw4[3], static_cast<int>(xw.w), du);
            u_acc[b] = fmaf(static_cast<float>(du), usc * xsc, u_acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float gv = warp_sum(g_acc[b]);
        const float uv = warp_sum(u_acc[b]);
        if (lane == 0u) {
            out[static_cast<size_t>(b) * rows + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// EXTENSA_MOE_PF_HALVE=0 restores per-(row, token) warp_sum epilogues in the prefill (batch > 8) grouped kernels.
static bool moe_pf_halve_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_MOE_PF_HALVE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}
template <int N> struct HalvingLog2 { static constexpr int v = 1 + HalvingLog2<N / 2>::v; };
template <> struct HalvingLog2<1> { static constexpr int v = 0; };

// Sums N per-lane partials across the warp at once by recursive halving: N/2 + N/4 + .. + 1 shuffles plus
// 5 - log2(N) for the last value, instead of 5 per value. Each step adds the same two partials as warp_sum's
// xor butterfly (offsets 16, 8, 4, 2, 1; a + b == b + a), so every sum is bit-identical to warp_sum(v[k]).
// Lane l ends with the sum for index halving_idx<N>(l); the 32 / N lanes l ^ (0 .. 32/N-1) hold the same value.
template <int N>
__device__ __forceinline__ float halving_sum(float (&v)[N], uint32_t lane) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "N must be a power of two <= 32");
    constexpr int L = HalvingLog2<N>::v;
#pragma unroll
    for (int st = 0; st < L; ++st) {
        const int h = N >> (st + 1);
        const int off = 16 >> st;
        const bool up = (lane & static_cast<uint32_t>(off)) != 0u;
#pragma unroll
        for (int k = 0; k < N / 2; ++k) {
            if (k < h) {
                const float send = up ? v[k] : v[k + h];
                const float keep = up ? v[k + h] : v[k];
                v[k] = keep + __shfl_xor_sync(0xffffffffu, send, off, 32);
            }
        }
    }
    float s = v[0];
#pragma unroll
    for (int st = L; st < 5; ++st) s += __shfl_xor_sync(0xffffffffu, s, 16 >> st, 32);
    return s;
}
template <int N>
__device__ __forceinline__ uint32_t halving_idx(uint32_t lane) {
    constexpr int L = HalvingLog2<N>::v;
    uint32_t idx = 0;
#pragma unroll
    for (int st = 0; st < L; ++st) {
        if (lane & (16u >> st)) idx += static_cast<uint32_t>(N >> (st + 1));
    }
    return idx;
}

template <int N> struct Pow2Ceil { static constexpr int v = (N <= 1) ? 1 : 2 * Pow2Ceil<(N + 1) / 2>::v; };
template <> struct Pow2Ceil<1> { static constexpr int v = 1; };

// EXTENSA_NVFP4_ROWS=0 restores one row per warp in the sm_61 batched NVFP4 GEMVs (A/B switch; outputs identical).
static bool nvfp4_rows_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_NVFP4_ROWS");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// R rows per warp version of gemv_nvfp4_sm61_batch_dp4a_kernel (4 warps per CTA): the x words and scales are
// loaded once for R rows instead of once per row (DFlash2 B=8: the 1-row kernel re-reads 8 x cols bytes of x per
// row and is bound by that L2 traffic, ~2-4x its weight-byte floor). Every row keeps the 1-row kernel's per-lane
// fmaf chain (g = lane, lane + 32, ..; same operands, same order) and the R x B sums are reduced by recursive
// halving (halving_sum: the same pairs as warp_sum), so each output is bit-identical to the 1-row kernel's.
template <int B, int R>
__device__ __forceinline__ void nvfp4_rows_dp4a_warp(const uint8_t* __restrict__ w_data,
                                                     const uint8_t* __restrict__ w_gscales,
                                                     const float* __restrict__ w_row_scales,
                                                     const uint8_t* __restrict__ x_q8,
                                                     const float* __restrict__ x_sc32,
                                                     float* __restrict__ y,
                                                     uint32_t rows,
                                                     uint32_t cols,
                                                     uint32_t row0,
                                                     uint32_t lane) {
    constexpr int N = Pow2Ceil<R * B>::v;
    static_assert(N <= 32, "R * B must fit one warp");
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint2* w_row[R];
    const uint8_t* s_row[R];
    float rsc_h[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const uint32_t r = (row0 + rr < rows) ? (row0 + rr) : (rows - 1u);
        w_row[rr] = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(r) * (cols >> 1));
        s_row[rr] = w_gscales + static_cast<size_t>(r) * ng;
        rsc_h[rr] = 0.5f * w_row_scales[r];  // 0.5 = the E2M1 code x2 fold
    }
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) acc[i] = 0.f;

    for (uint32_t g = lane; g < ng; g += 32u) {
        int w4[R][4];
        float wsc[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            fp4x16_to_i8x4(w_row[rr][g], w4[rr]);
            wsc[rr] = rsc_h[rr] * ue4m3_to_f32_fast(s_row[rr][g] & 0x7Fu);
        }
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                int32_t d = __dp4a(w4[rr][0], static_cast<int>(xw.x), 0);
                d = __dp4a(w4[rr][1], static_cast<int>(xw.y), d);
                d = __dp4a(w4[rr][2], static_cast<int>(xw.z), d);
                d = __dp4a(w4[rr][3], static_cast<int>(xw.w), d);
                acc[rr * B + b] = fmaf(static_cast<float>(d), wsc[rr] * xsc, acc[rr * B + b]);
            }
        }
    }
    const float sum = halving_sum<N>(acc, lane);
    const uint32_t idx = halving_idx<N>(lane);
    if ((lane & static_cast<uint32_t>(32 / N - 1)) == 0u && idx < static_cast<uint32_t>(R * B)) {
        const uint32_t rr = idx / static_cast<uint32_t>(B);
        const uint32_t b = idx - rr * static_cast<uint32_t>(B);
        if (row0 + rr < rows) y[static_cast<size_t>(b) * rows + row0 + rr] = sum;
    }
}

template <int B, int R>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_rows_batch_dp4a_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ w_gscales,
                                       const float* __restrict__ w_row_scales,
                                       const uint8_t* __restrict__ x_q8,
                                       const float* __restrict__ x_sc32,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * static_cast<uint32_t>(R);
    if (row0 >= rows) return;
    nvfp4_rows_dp4a_warp<B, R>(w_data, w_gscales, w_row_scales, x_q8, x_sc32, y, rows, cols, row0, lane);
}

// Several NVFP4 matrices of the same x (same cols) in one launch: CTA ranges [start[m], start[m + 1]) belong to
// matrix m; each warp runs the same per-row code as gemv_nvfp4_sm61_rows_batch_dp4a_kernel (bit-identical outputs).
struct Nvfp4MultiArgs {
    const uint8_t* data[6];
    const uint8_t* gscales[6];
    const float* rscales[6];
    float* y[6];
    uint32_t rows[6];
    uint32_t start[7];
    uint32_t n;
};

template <int B, int R>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_multi_rows_batch_dp4a_kernel(Nvfp4MultiArgs a,
                                             const uint8_t* __restrict__ x_q8,
                                             const float* __restrict__ x_sc32,
                                             uint32_t cols) {
    uint32_t m = 0u;
#pragma unroll
    for (uint32_t k = 1u; k < 6u; ++k) {
        if (k < a.n && blockIdx.x >= a.start[k]) m = k;
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rows = a.rows[m];
    const uint32_t row0 = ((blockIdx.x - a.start[m]) * 4u + warp) * static_cast<uint32_t>(R);
    if (row0 >= rows) return;
    nvfp4_rows_dp4a_warp<B, R>(a.data[m], a.gscales[m], a.rscales[m], x_q8, x_sc32, a.y[m], rows, cols, row0, lane);
}

// R rows per warp version of gemv_nvfp4_sm61_gate_up_swiglu_dp4a_kernel; same per-row chains, halving sums and
// SwiGLU expression, so outputs are bit-identical to it.
template <int B, int R>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_rows_gate_up_swiglu_dp4a_kernel(const uint8_t* __restrict__ g_data,
                                                const uint8_t* __restrict__ g_gscales,
                                                const float* __restrict__ g_row_scales,
                                                const uint8_t* __restrict__ u_data,
                                                const uint8_t* __restrict__ u_gscales,
                                                const float* __restrict__ u_row_scales,
                                                const uint8_t* __restrict__ x_q8,
                                                const float* __restrict__ x_sc32,
                                                float* __restrict__ out,
                                                uint32_t rows,
                                                uint32_t cols) {
    constexpr int N = Pow2Ceil<R * B>::v;
    static_assert(N <= 32, "R * B must fit one warp");
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * 4u + warp) * static_cast<uint32_t>(R);
    if (row0 >= rows) return;
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint2* g_row[R];
    const uint2* u_row[R];
    const uint8_t* gs_row[R];
    const uint8_t* us_row[R];
    float grsc_h[R], ursc_h[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const uint32_t r = (row0 + rr < rows) ? (row0 + rr) : (rows - 1u);
        g_row[rr] = reinterpret_cast<const uint2*>(g_data + static_cast<size_t>(r) * (cols >> 1));
        u_row[rr] = reinterpret_cast<const uint2*>(u_data + static_cast<size_t>(r) * (cols >> 1));
        gs_row[rr] = g_gscales + static_cast<size_t>(r) * ng;
        us_row[rr] = u_gscales + static_cast<size_t>(r) * ng;
        grsc_h[rr] = 0.5f * g_row_scales[r];
        ursc_h[rr] = 0.5f * u_row_scales[r];
    }
    float g_acc[N], u_acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g = lane; g < ng; g += 32u) {
        int gw4[R][4], uw4[R][4];
        float gsc[R], usc[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            fp4x16_to_i8x4(g_row[rr][g], gw4[rr]);
            fp4x16_to_i8x4(u_row[rr][g], uw4[rr]);
            gsc[rr] = grsc_h[rr] * ue4m3_to_f32_fast(gs_row[rr][g] & 0x7Fu);
            usc[rr] = ursc_h[rr] * ue4m3_to_f32_fast(us_row[rr][g] & 0x7Fu);
        }
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                int32_t dg = __dp4a(gw4[rr][0], static_cast<int>(xw.x), 0);
                dg = __dp4a(gw4[rr][1], static_cast<int>(xw.y), dg);
                dg = __dp4a(gw4[rr][2], static_cast<int>(xw.z), dg);
                dg = __dp4a(gw4[rr][3], static_cast<int>(xw.w), dg);
                g_acc[rr * B + b] = fmaf(static_cast<float>(dg), gsc[rr] * xsc, g_acc[rr * B + b]);
                int32_t du = __dp4a(uw4[rr][0], static_cast<int>(xw.x), 0);
                du = __dp4a(uw4[rr][1], static_cast<int>(xw.y), du);
                du = __dp4a(uw4[rr][2], static_cast<int>(xw.z), du);
                du = __dp4a(uw4[rr][3], static_cast<int>(xw.w), du);
                u_acc[rr * B + b] = fmaf(static_cast<float>(du), usc[rr] * xsc, u_acc[rr * B + b]);
            }
        }
    }
    const float gv = halving_sum<N>(g_acc, lane);
    const float uv = halving_sum<N>(u_acc, lane);
    const uint32_t idx = halving_idx<N>(lane);
    if ((lane & static_cast<uint32_t>(32 / N - 1)) == 0u && idx < static_cast<uint32_t>(R * B)) {
        const uint32_t rr = idx / static_cast<uint32_t>(B);
        const uint32_t b = idx - rr * static_cast<uint32_t>(B);
        if (row0 + rr < rows) out[static_cast<size_t>(b) * rows + row0 + rr] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

// sm_61 B2 grouped Gate+Up+SwiGLU: 16 inter rows/CTA (= one per-16 quantize group), 8 warps x 2 rows,
// TC_MAX-token sub-batches, fused per-16 q8 quantization of the SwiGLU output for the down kernel.
// ShiftLoad=true replaces the runtime div/mod in the cooperative smem-load loops with shift/mask
// (valid only when every g-tile is full, i.e. hidden % 512 == 0; host-guarded in the dispatch below).
// Both paths load the exact same values -> bit-identical outputs.
// Halve=true (TC_MAX == 16, prefill) reduces the warp's 2 x 16 gate and 2 x 16 up partial sums by recursive
// halving (halving_sum: same pairs as warp_sum, so bit-identical) and lets 32 lanes apply SwiGLU in parallel,
// instead of 64 serial warp_sums + a lane-0 epilogue (62 shuffles instead of 320 per sub-batch).
template <bool HasSoftcap, uint32_t TC_MAX, bool ShiftLoad, bool Halve = false>
__global__ void __launch_bounds__(256, 2)
nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                          const uint32_t* __restrict__ unique_off,
                                          const uint32_t* __restrict__ unique_cnt,
                                          const uint32_t* __restrict__ pair_tok,
                                          const uint8_t* __restrict__ x_q8,
                                          const float* __restrict__ x_sc,
                                          uint8_t* __restrict__ inter_q8,
                                          float* __restrict__ inter_sc,
                                          uint32_t hidden_size,
                                          uint32_t inter_size,
                                          uint64_t gate_data_off,
                                          uint64_t gate_scale_off,
                                          uint64_t up_data_off,
                                          uint64_t up_scale_off,
                                          uint64_t meta_off,
                                          const uint32_t* __restrict__ num_unique_dev,
                                          float gate_softcap = 0.0f,
                                          float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const bool ok = (row1 < inter_size);  // inter_size % 16 == 0

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2h = 0.5f * meta->gate_weight_scale2;  // 0.5 = the E2M1 code x2 fold
    const float u_sc2h = 0.5f * meta->up_weight_scale2;
    const uint8_t* g0_row = ok ? (slot + gate_data_off + static_cast<size_t>(row0) * row_bytes) : nullptr;
    const uint8_t* g1_row = ok ? (slot + gate_data_off + static_cast<size_t>(row1) * row_bytes) : nullptr;
    const uint8_t* u0_row = ok ? (slot + up_data_off + static_cast<size_t>(row0) * row_bytes) : nullptr;
    const uint8_t* u1_row = ok ? (slot + up_data_off + static_cast<size_t>(row1) * row_bytes) : nullptr;
    const uint8_t* gs0_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* gs1_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;
    const uint8_t* us0_row = ok ? (slot + up_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* us1_row = ok ? (slot + up_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[TC_MAX];
    alignas(16) __shared__ uint8_t s_xq8[TC_MAX][512];
    __shared__ float s_xsc[TC_MAX][16];
    __shared__ float s_sw[TC_MAX][16];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float g_acc[2][TC_MAX];
        float u_acc[2][TC_MAX];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int t = 0; t < static_cast<int>(TC_MAX); ++t) {
                g_acc[r][t] = 0.f;
                u_acc[r][t] = 0.f;
            }
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t total_v4 = tc * g_tile;
            for (uint32_t idx = tid; idx < total_v4; idx += 256u) {
                uint32_t t, q4;
                if constexpr (ShiftLoad) { t = idx >> 5; q4 = idx & 31u; }        // g_tile == 32
                else { t = idx / g_tile; q4 = idx - t * g_tile; }
                reinterpret_cast<uint4*>(s_xq8[t])[q4] =
                    reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(s_tok[t]) * hidden_size + g0 * 16u)[q4];
            }
            const uint32_t total_sc = tc * (g_tile >> 1);
            for (uint32_t idx = tid; idx < total_sc; idx += 256u) {
                uint32_t t, gs;
                if constexpr (ShiftLoad) { t = idx >> 4; gs = idx & 15u; }        // g_tile >> 1 == 16
                else { t = idx / (g_tile >> 1); gs = idx - t * (g_tile >> 1); }
                s_xsc[t][gs] = x_sc[static_cast<size_t>(s_tok[t]) * (hidden_size >> 5) + (g0 >> 1) + gs];
            }
            __syncthreads();

            if (ok && lane < g_tile) {
                const uint32_t kg = g0 + lane;
                int wg0[4], wg1[4], wu0[4], wu1[4];
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(g0_row)[kg], wg0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(g1_row)[kg], wg1);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(u0_row)[kg], wu0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(u1_row)[kg], wu1);
                const float gsc0 = ue4m3_to_f32_fast(gs0_row[kg] & 0x7Fu) * g_sc2h;
                const float gsc1 = ue4m3_to_f32_fast(gs1_row[kg] & 0x7Fu) * g_sc2h;
                const float usc0 = ue4m3_to_f32_fast(us0_row[kg] & 0x7Fu) * u_sc2h;
                const float usc1 = ue4m3_to_f32_fast(us1_row[kg] & 0x7Fu) * u_sc2h;
                for (uint32_t t = 0; t < tc; ++t) {
                    const uint4 xw = reinterpret_cast<const uint4*>(s_xq8[t])[lane];
                    const float xsc = s_xsc[t][lane >> 1];
                    int32_t dg0 = __dp4a(wg0[0], static_cast<int>(xw.x), 0);
                    dg0 = __dp4a(wg0[1], static_cast<int>(xw.y), dg0);
                    dg0 = __dp4a(wg0[2], static_cast<int>(xw.z), dg0);
                    dg0 = __dp4a(wg0[3], static_cast<int>(xw.w), dg0);
                    int32_t du0 = __dp4a(wu0[0], static_cast<int>(xw.x), 0);
                    du0 = __dp4a(wu0[1], static_cast<int>(xw.y), du0);
                    du0 = __dp4a(wu0[2], static_cast<int>(xw.z), du0);
                    du0 = __dp4a(wu0[3], static_cast<int>(xw.w), du0);
                    int32_t dg1 = __dp4a(wg1[0], static_cast<int>(xw.x), 0);
                    dg1 = __dp4a(wg1[1], static_cast<int>(xw.y), dg1);
                    dg1 = __dp4a(wg1[2], static_cast<int>(xw.z), dg1);
                    dg1 = __dp4a(wg1[3], static_cast<int>(xw.w), dg1);
                    int32_t du1 = __dp4a(wu1[0], static_cast<int>(xw.x), 0);
                    du1 = __dp4a(wu1[1], static_cast<int>(xw.y), du1);
                    du1 = __dp4a(wu1[2], static_cast<int>(xw.z), du1);
                    du1 = __dp4a(wu1[3], static_cast<int>(xw.w), du1);
                    g_acc[0][t] = fmaf(static_cast<float>(dg0), gsc0 * xsc, g_acc[0][t]);
                    u_acc[0][t] = fmaf(static_cast<float>(du0), usc0 * xsc, u_acc[0][t]);
                    g_acc[1][t] = fmaf(static_cast<float>(dg1), gsc1 * xsc, g_acc[1][t]);
                    u_acc[1][t] = fmaf(static_cast<float>(du1), usc1 * xsc, u_acc[1][t]);
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if constexpr (Halve) {
            static_assert(TC_MAX == 16u, "Halve needs 2 x 16 partials per warp");
            if (ok) {
                float hg[32], hu[32];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        hg[r * 16 + t] = g_acc[r][t];
                        hu[r * 16 + t] = u_acc[r][t];
                    }
                }
                const float gv = halving_sum<32>(hg, lane);
                const float uv = halving_sum<32>(hu, lane);
                const uint32_t hi = halving_idx<32>(lane);
                const uint32_t r = hi >> 4, t = hi & 15u;
                if (t < tc) {
                    const float val = HasSoftcap
                        ? gated_swiglu_act(gv, uv, gate_softcap, up_softcap)
                        : (gv / (1.0f + expf(-gv))) * uv;
                    s_sw[t][warp * 2u + r] = val;
                }
            }
        } else if (ok) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                for (uint32_t t = 0; t < tc; ++t) {
                    const float gv = warp_sum(g_acc[r][t]);
                    const float uv = warp_sum(u_acc[r][t]);
                    if (lane == 0u) {
                        const float val = HasSoftcap
                            ? gated_swiglu_act(gv, uv, gate_softcap, up_softcap)
                            : (gv / (1.0f + expf(-gv))) * uv;
                        s_sw[t][warp * 2u + r] = val;
                    }
                }
            }
        }
        __syncthreads();

        // Fused per-16 q8 quantize of THIS CTA's 16 rows (blockIdx.x = inter group) for all tc tokens.
        for (uint32_t t = warp; t < tc; t += 8u) {
            float am = 0.f;
            if (lane < 16u) am = fabsf(s_sw[t][lane]);
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 16));
            const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
            const float inv = nz ? (127.0f / am) : 0.0f;
            if (lane < 16u) {
                int q = __float2int_rn(s_sw[t][lane] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                inter_q8[static_cast<size_t>(off + t0 + t) * inter_size + blockIdx.x * 16u + lane] =
                    static_cast<uint8_t>(q);
            }
            if (lane == 0u) {
                inter_sc[static_cast<size_t>(off + t0 + t) * (inter_size >> 4) + blockIdx.x] =
                    nz ? (am / 127.0f) : 1.0f;
            }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// EXTENSA_MOE_DET: deterministic MoE down accumulation. With det != nullptr each weighted partial is rounded to a
// 2^-36 fixed-point int64 and added with an integer atomic (exact and order-independent), and moe_det_flush() adds
// the sum to the float output afterwards. det == nullptr keeps the float atomicAdd (order-dependent rounding).
__device__ __forceinline__ void moe_down_acc(float* out, unsigned long long* det, size_t idx, float v) {
    if (det != nullptr) {
        atomicAdd(det + idx, static_cast<unsigned long long>(__float2ll_rn(v * 68719476736.0f)));
    } else {
        atomicAdd(out + idx, v);
    }
}

__global__ void moe_det_flush_kernel(unsigned long long* __restrict__ acc, float* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long v = static_cast<long long>(acc[i]);
    acc[i] = 0ull;
    out[i] += static_cast<float>(static_cast<double>(v) * (1.0 / 68719476736.0));
}

// sm_61 B2 grouped Down + weighted atomic accumulate: 16 hidden rows/CTA, inter q8 staged per tile.
// ShiftLoad = shift/mask smem loads (needs every g-tile full: inter % 512 == 0, host-guarded);
// MinBlocks lets the prefill <32>-token instantiation use __launch_bounds__(256,1) (measured on a GTX 1070: 32 tok +
// lb1 = +29% on down at the 16K wave shape; decode keeps lb2). Bit-identical math order either way.
// Halve=true (TC_MAX == 32, prefill): both rows' 32 token sums by recursive halving (bit-identical to warp_sum),
// then each lane scales and atomically adds the sum it holds (64 atomics in 2 instructions instead of 64 serial).
template <bool ShiftLoad, uint32_t TC_MAX, uint32_t MinBlocks, bool Halve = false>
__global__ void __launch_bounds__(256, MinBlocks)
nvfp4_grouped_down_q8_dp4a_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint8_t* __restrict__ inter_q8,
                                       const float* __restrict__ inter_sc,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev,
                                       unsigned long long* __restrict__ det = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint8_t* w0_row = slot + down_data_off + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* s0_row = slot + down_scale_off + static_cast<size_t>(row0) * num_groups;
    const uint8_t* w1_row = slot + down_data_off + static_cast<size_t>(row1) * row_bytes;
    const uint8_t* s1_row = slot + down_scale_off + static_cast<size_t>(row1) * num_groups;

    __shared__ uint32_t s_tok[TC_MAX];
    __shared__ float s_w[TC_MAX];
    alignas(16) __shared__ uint8_t s_iq8[TC_MAX][512];
    __shared__ float s_isc[TC_MAX][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float acc0[TC_MAX];
        float acc1[TC_MAX];
#pragma unroll
        for (int t = 0; t < static_cast<int>(TC_MAX); ++t) {
            acc0[t] = 0.f;
            acc1[t] = 0.f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t total_v4 = tc * g_tile;
            for (uint32_t idx = tid; idx < total_v4; idx += 256u) {
                uint32_t t, q4;
                if constexpr (ShiftLoad) { t = idx >> 5; q4 = idx & 31u; }        // g_tile == 32
                else { t = idx / g_tile; q4 = idx - t * g_tile; }
                reinterpret_cast<uint4*>(s_iq8[t])[q4] =
                    reinterpret_cast<const uint4*>(inter_q8 + static_cast<size_t>(off + t0 + t) * inter_size + g0 * 16u)[q4];
            }
            const uint32_t total_sc = tc * g_tile;
            for (uint32_t idx = tid; idx < total_sc; idx += 256u) {
                uint32_t t, gs;
                if constexpr (ShiftLoad) { t = idx >> 5; gs = idx & 31u; }        // g_tile == 32
                else { t = idx / g_tile; gs = idx - t * g_tile; }
                s_isc[t][gs] = inter_sc[static_cast<size_t>(off + t0 + t) * num_groups + g0 + gs];
            }
            __syncthreads();

            if (lane < g_tile) {
                const uint32_t kg = g0 + lane;
                int wd0[4], wd1[4];
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(w0_row)[kg], wd0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(w1_row)[kg], wd1);
                const float dsc0 = ue4m3_to_f32_fast(s0_row[kg] & 0x7Fu) * 0.5f;
                const float dsc1 = ue4m3_to_f32_fast(s1_row[kg] & 0x7Fu) * 0.5f;
                for (uint32_t t = 0; t < tc; ++t) {
                    const uint4 xw = reinterpret_cast<const uint4*>(s_iq8[t])[lane];
                    const float isc = s_isc[t][lane];
                    int32_t d0 = __dp4a(wd0[0], static_cast<int>(xw.x), 0);
                    d0 = __dp4a(wd0[1], static_cast<int>(xw.y), d0);
                    d0 = __dp4a(wd0[2], static_cast<int>(xw.z), d0);
                    d0 = __dp4a(wd0[3], static_cast<int>(xw.w), d0);
                    int32_t d1 = __dp4a(wd1[0], static_cast<int>(xw.x), 0);
                    d1 = __dp4a(wd1[1], static_cast<int>(xw.y), d1);
                    d1 = __dp4a(wd1[2], static_cast<int>(xw.z), d1);
                    d1 = __dp4a(wd1[3], static_cast<int>(xw.w), d1);
                    acc0[t] = fmaf(static_cast<float>(d0), dsc0 * isc, acc0[t]);
                    acc1[t] = fmaf(static_cast<float>(d1), dsc1 * isc, acc1[t]);
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if constexpr (Halve) {
            static_assert(TC_MAX == 32u, "Halve needs 32 partials per row");
            const float s0 = halving_sum<32>(acc0, lane);
            const float s1 = halving_sum<32>(acc1, lane);
            const uint32_t t = halving_idx<32>(lane);
            if (t < tc) {
                moe_down_acc(out, det, static_cast<size_t>(s_tok[t]) * hidden_size + row0, s0 * s_w[t]);
                moe_down_acc(out, det, static_cast<size_t>(s_tok[t]) * hidden_size + row1, s1 * s_w[t]);
            }
        } else {
            // Unrolled over TC_MAX with a guard instead of `t < tc`, so acc0/acc1 stay in registers. With the
            // runtime-bounded loop, the EXTENSA_MOE_DET branch made ptxas move both arrays to a 256-byte local stack in
            // the <true, 32, 1> instantiation (verify windows 9-16; V=16 rounds 85 -> 178 ms at 1K, DET on or off).
            // Same per-lane order of the sums and atomics.
#pragma unroll
            for (uint32_t t = 0; t < TC_MAX; ++t) {
                if (t < tc) {
                    const float red0 = warp_sum(acc0[t]) * s_w[t];
                    const float red1 = warp_sum(acc1[t]) * s_w[t];
                    if (lane == 0u) {
                        moe_down_acc(out, det, static_cast<size_t>(s_tok[t]) * hidden_size + row0, red0);
                        moe_down_acc(out, det, static_cast<size_t>(s_tok[t]) * hidden_size + row1, red1);
                    }
                }
            }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// EXTENSA_MOE_PF=0 restores the original grouped kernels for batch <= 8.
static bool moe_pf_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_MOE_PF");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// EXTENSA_MOE_DN_HALVE=0 restores one warp_sum per (row, token) in the batch <= 8 down kernel below.
static bool moe_dn_halve_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_MOE_DN_HALVE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}
// Verify-window (batch <= 8) variants of the two grouped kernels above. Same per-(row, token) arithmetic
// (same lane -> 16-column group split, same dp4a chains, same fmaf accumulation order over the g-tiles, same
// warp_sum, same SwiGLU / per-16 quantize / weighted atomicAdd), so every inter_q8/inter_sc byte and every
// atomicAdd operand is bit-identical. What changes is latency hiding: the original kernels issue each tile's
// weight loads only after a __syncthreads + activation staging round trip (and the down kernel moves only
// 8 KB per CTA), so at verify shapes they ran at ~125 GB/s (gate_up) and ~60-80 GB/s (down) on a GTX 1070.
// Here every weight and scale a lane needs is loaded into registers first, all activations are staged once,
// and the down CTA covers RPW rows per warp; fewer registers (TC_MAX, MinBlocks) raise occupancy.
template <bool HasSoftcap, uint32_t NT, uint32_t TC_MAX, uint32_t MinBlocks>
__global__ void __launch_bounds__(256, MinBlocks)
nvfp4_grouped_gate_up_q8_pf_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_q8,
                                        const float* __restrict__ x_sc,
                                        uint8_t* __restrict__ inter_q8,
                                        float* __restrict__ inter_sc,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        const uint32_t* __restrict__ num_unique_dev,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    constexpr uint32_t kHidden = NT * 512u;
    constexpr uint32_t kGroups = kHidden >> 4;
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const bool ok = (row1 < inter_size);

    const uint8_t* slot = unique_slots[u_idx];
    constexpr uint32_t row_bytes = kHidden >> 1;
    uint2 wg0[NT], wg1[NT], wu0[NT], wu1[NT];
    uint8_t bg0[NT], bg1[NT], bu0[NT], bu1[NT];
    if (ok) {
        const uint2* g0_row = reinterpret_cast<const uint2*>(slot + gate_data_off + static_cast<size_t>(row0) * row_bytes);
        const uint2* g1_row = reinterpret_cast<const uint2*>(slot + gate_data_off + static_cast<size_t>(row1) * row_bytes);
        const uint2* u0_row = reinterpret_cast<const uint2*>(slot + up_data_off + static_cast<size_t>(row0) * row_bytes);
        const uint2* u1_row = reinterpret_cast<const uint2*>(slot + up_data_off + static_cast<size_t>(row1) * row_bytes);
        const uint8_t* gs0_row = slot + gate_scale_off + static_cast<size_t>(row0) * kGroups;
        const uint8_t* gs1_row = slot + gate_scale_off + static_cast<size_t>(row1) * kGroups;
        const uint8_t* us0_row = slot + up_scale_off + static_cast<size_t>(row0) * kGroups;
        const uint8_t* us1_row = slot + up_scale_off + static_cast<size_t>(row1) * kGroups;
#pragma unroll
        for (uint32_t i = 0; i < NT; ++i) {
            const uint32_t kg = i * 32u + lane;
            wg0[i] = g0_row[kg];
            wg1[i] = g1_row[kg];
            wu0[i] = u0_row[kg];
            wu1[i] = u1_row[kg];
            bg0[i] = gs0_row[kg];
            bg1[i] = gs1_row[kg];
            bu0[i] = us0_row[kg];
            bu1[i] = us1_row[kg];
        }
    }
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2h = 0.5f * meta->gate_weight_scale2;
    const float u_sc2h = 0.5f * meta->up_weight_scale2;

    __shared__ uint32_t s_tok[TC_MAX];
    alignas(16) __shared__ uint8_t s_xq8[TC_MAX][kHidden];
    __shared__ float s_xsc[TC_MAX][kHidden >> 5];
    __shared__ float s_sw[TC_MAX][16];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();
        for (uint32_t idx = tid; idx < tc * (kHidden >> 4); idx += 256u) {
            const uint32_t t = idx / (kHidden >> 4);
            const uint32_t q4 = idx - t * (kHidden >> 4);
            reinterpret_cast<uint4*>(s_xq8[t])[q4] =
                reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(s_tok[t]) * kHidden)[q4];
        }
        for (uint32_t idx = tid; idx < tc * (kHidden >> 5); idx += 256u) {
            const uint32_t t = idx / (kHidden >> 5);
            const uint32_t gs = idx - t * (kHidden >> 5);
            s_xsc[t][gs] = x_sc[static_cast<size_t>(s_tok[t]) * (kHidden >> 5) + gs];
        }
        __syncthreads();

        float g_acc[2][TC_MAX];
        float u_acc[2][TC_MAX];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int t = 0; t < static_cast<int>(TC_MAX); ++t) {
                g_acc[r][t] = 0.f;
                u_acc[r][t] = 0.f;
            }
        }
        if (ok) {
#pragma unroll
            for (uint32_t i = 0; i < NT; ++i) {
                int iwg0[4], iwg1[4], iwu0[4], iwu1[4];
                fp4x16_to_i8x4(wg0[i], iwg0);
                fp4x16_to_i8x4(wg1[i], iwg1);
                fp4x16_to_i8x4(wu0[i], iwu0);
                fp4x16_to_i8x4(wu1[i], iwu1);
                const float gsc0 = ue4m3_to_f32_fast(bg0[i] & 0x7Fu) * g_sc2h;
                const float gsc1 = ue4m3_to_f32_fast(bg1[i] & 0x7Fu) * g_sc2h;
                const float usc0 = ue4m3_to_f32_fast(bu0[i] & 0x7Fu) * u_sc2h;
                const float usc1 = ue4m3_to_f32_fast(bu1[i] & 0x7Fu) * u_sc2h;
#pragma unroll
                for (uint32_t t = 0; t < TC_MAX; ++t) {
                    if (t < tc) {
                        const uint4 xw = reinterpret_cast<const uint4*>(s_xq8[t])[i * 32u + lane];
                        const float xsc = s_xsc[t][i * 16u + (lane >> 1)];
                        int32_t dg0 = __dp4a(iwg0[0], static_cast<int>(xw.x), 0);
                        dg0 = __dp4a(iwg0[1], static_cast<int>(xw.y), dg0);
                        dg0 = __dp4a(iwg0[2], static_cast<int>(xw.z), dg0);
                        dg0 = __dp4a(iwg0[3], static_cast<int>(xw.w), dg0);
                        int32_t du0 = __dp4a(iwu0[0], static_cast<int>(xw.x), 0);
                        du0 = __dp4a(iwu0[1], static_cast<int>(xw.y), du0);
                        du0 = __dp4a(iwu0[2], static_cast<int>(xw.z), du0);
                        du0 = __dp4a(iwu0[3], static_cast<int>(xw.w), du0);
                        int32_t dg1 = __dp4a(iwg1[0], static_cast<int>(xw.x), 0);
                        dg1 = __dp4a(iwg1[1], static_cast<int>(xw.y), dg1);
                        dg1 = __dp4a(iwg1[2], static_cast<int>(xw.z), dg1);
                        dg1 = __dp4a(iwg1[3], static_cast<int>(xw.w), dg1);
                        int32_t du1 = __dp4a(iwu1[0], static_cast<int>(xw.x), 0);
                        du1 = __dp4a(iwu1[1], static_cast<int>(xw.y), du1);
                        du1 = __dp4a(iwu1[2], static_cast<int>(xw.z), du1);
                        du1 = __dp4a(iwu1[3], static_cast<int>(xw.w), du1);
                        g_acc[0][t] = fmaf(static_cast<float>(dg0), gsc0 * xsc, g_acc[0][t]);
                        u_acc[0][t] = fmaf(static_cast<float>(du0), usc0 * xsc, u_acc[0][t]);
                        g_acc[1][t] = fmaf(static_cast<float>(dg1), gsc1 * xsc, g_acc[1][t]);
                        u_acc[1][t] = fmaf(static_cast<float>(du1), usc1 * xsc, u_acc[1][t]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (uint32_t t = 0; t < TC_MAX; ++t) {
                    if (t < tc) {
                        const float gv = warp_sum(g_acc[r][t]);
                        const float uv = warp_sum(u_acc[r][t]);
                        if (lane == 0u) {
                            const float val = HasSoftcap
                                ? gated_swiglu_act(gv, uv, gate_softcap, up_softcap)
                                : (gv / (1.0f + expf(-gv))) * uv;
                            s_sw[t][warp * 2u + r] = val;
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t t = warp; t < tc; t += 8u) {
            float am = 0.f;
            if (lane < 16u) am = fabsf(s_sw[t][lane]);
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 16));
            const bool nz = (am > 1e-30f);
            const float inv = nz ? (127.0f / am) : 0.0f;
            if (lane < 16u) {
                int q = __float2int_rn(s_sw[t][lane] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                inter_q8[static_cast<size_t>(off + t0 + t) * inter_size + blockIdx.x * 16u + lane] =
                    static_cast<uint8_t>(q);
            }
            if (lane == 0u) {
                inter_sc[static_cast<size_t>(off + t0 + t) * (inter_size >> 4) + blockIdx.x] =
                    nz ? (am / 127.0f) : 1.0f;
            }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// Down for inter_size == 512 (one 32-group tile, lane = group): RPW rows per warp, weights in registers first.
// Halve: the RPW x TC_MAX row sums of a warp are reduced together by halving_sum (bit-identical; 9 shuffles instead of
// 40 for 8 sums) and 32 / (RPW x TC_MAX) lanes issue their atomicAdds in one instruction.
template <uint32_t RPW, uint32_t TC_MAX, uint32_t MinBlocks, bool Halve = false>
__global__ void __launch_bounds__(256, MinBlocks)
nvfp4_grouped_down_q8_pf_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const float* __restrict__ pair_w,
                                     const uint8_t* __restrict__ inter_q8,
                                     const float* __restrict__ inter_sc,
                                     float* __restrict__ out,
                                     uint32_t hidden_size,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev,
                                     unsigned long long* __restrict__ det = nullptr) {
    constexpr uint32_t kInter = 512u;
    constexpr uint32_t kGroups = kInter >> 4;  // 32 = one tile, lane = group
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rbase = blockIdx.x * (8u * RPW) + warp * RPW;
    const uint8_t* slot = unique_slots[u_idx];
    uint2 wr[RPW];
    uint8_t sr[RPW];
#pragma unroll
    for (uint32_t j = 0; j < RPW; ++j) {
        const uint32_t row = rbase + j;
        wr[j] = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * (kInter >> 1))[lane];
        sr[j] = (slot + down_scale_off + static_cast<size_t>(row) * kGroups)[lane];
    }
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    __shared__ uint32_t s_tok[TC_MAX];
    __shared__ float s_w[TC_MAX];
    alignas(16) __shared__ uint8_t s_iq8[TC_MAX][kInter];
    __shared__ float s_isc[TC_MAX][kGroups];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        for (uint32_t idx = tid; idx < tc * (kInter >> 4); idx += 256u) {
            const uint32_t t = idx >> 5;
            const uint32_t q4 = idx & 31u;
            reinterpret_cast<uint4*>(s_iq8[t])[q4] =
                reinterpret_cast<const uint4*>(inter_q8 + static_cast<size_t>(off + t0 + t) * kInter)[q4];
        }
        for (uint32_t idx = tid; idx < tc * kGroups; idx += 256u) {
            const uint32_t t = idx >> 5;
            const uint32_t gs = idx & 31u;
            s_isc[t][gs] = inter_sc[static_cast<size_t>(off + t0 + t) * kGroups + gs];
        }
        __syncthreads();

        if constexpr (Halve) {
            constexpr int NV = static_cast<int>(RPW * TC_MAX);
            float hv[NV];
#pragma unroll
            for (uint32_t j = 0; j < RPW; ++j) {
                int wd[4];
                fp4x16_to_i8x4(wr[j], wd);
                const float dsc = ue4m3_to_f32_fast(sr[j] & 0x7Fu) * 0.5f;
#pragma unroll
                for (uint32_t t = 0; t < TC_MAX; ++t) {
                    hv[t * RPW + j] = 0.f;
                    if (t < tc) {
                        const uint4 xw = reinterpret_cast<const uint4*>(s_iq8[t])[lane];
                        const float isc = s_isc[t][lane];
                        int32_t d = __dp4a(wd[0], static_cast<int>(xw.x), 0);
                        d = __dp4a(wd[1], static_cast<int>(xw.y), d);
                        d = __dp4a(wd[2], static_cast<int>(xw.z), d);
                        d = __dp4a(wd[3], static_cast<int>(xw.w), d);
                        hv[t * RPW + j] = fmaf(static_cast<float>(d), dsc * isc, 0.f);
                    }
                }
            }
            const float sv = halving_sum<NV>(hv, lane);
            const uint32_t k = halving_idx<NV>(lane);
            const uint32_t kt = k / RPW;
            if ((lane & (32u / NV - 1u)) == 0u && kt < tc) {
                moe_down_acc(out, det, static_cast<size_t>(s_tok[kt]) * hidden_size + rbase + (k % RPW), sv * s_w[kt]);
            }
        } else {
#pragma unroll
        for (uint32_t j = 0; j < RPW; ++j) {
            int wd[4];
            fp4x16_to_i8x4(wr[j], wd);
            const float dsc = ue4m3_to_f32_fast(sr[j] & 0x7Fu) * 0.5f;
            float acc[TC_MAX];
#pragma unroll
            for (uint32_t t = 0; t < TC_MAX; ++t) {
                acc[t] = 0.f;
                if (t < tc) {
                    const uint4 xw = reinterpret_cast<const uint4*>(s_iq8[t])[lane];
                    const float isc = s_isc[t][lane];
                    int32_t d = __dp4a(wd[0], static_cast<int>(xw.x), 0);
                    d = __dp4a(wd[1], static_cast<int>(xw.y), d);
                    d = __dp4a(wd[2], static_cast<int>(xw.z), d);
                    d = __dp4a(wd[3], static_cast<int>(xw.w), d);
                    acc[t] = fmaf(static_cast<float>(d), dsc * isc, acc[t]);
                }
            }
#pragma unroll
            for (uint32_t t = 0; t < TC_MAX; ++t) {
                if (t < tc) {
                    const float red = warp_sum(acc[t]) * s_w[t];
                    if (lane == 0u) moe_down_acc(out, det, static_cast<size_t>(s_tok[t]) * hidden_size + rbase + j, red);
                }
            }
        }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// sm_61 conflict-free shared-memory FP32-staged grouped NVFP4 Gate + Up + SwiGLU kernel (FP16 input fallback).
template <bool HasSoftcap>
__global__ void __launch_bounds__(256, 4)
nvfp4_grouped_gate_up_f16_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                      const uint32_t* __restrict__ unique_off,
                                      const uint32_t* __restrict__ unique_cnt,
                                      const uint32_t* __restrict__ pair_tok,
                                      const uint16_t* __restrict__ x_f16,
                                      uint16_t* __restrict__ inter_f16,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t meta_off,
                                      const uint32_t* __restrict__ num_unique_dev,
                                      float gate_softcap,
                                      float up_softcap) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < inter_size);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint8_t* g_w_row = ok ? (slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes) : nullptr;
    const uint8_t* g_s_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row) * num_groups) : nullptr;
    const uint8_t* u_w_row = ok ? (slot + up_data_off + static_cast<size_t>(row) * row_data_bytes) : nullptr;
    const uint8_t* u_s_row = ok ? (slot + up_scale_off + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_x[8][16][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float g_acc[8];
        float u_acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            g_acc[t] = 0.0f;
            u_acc[t] = 0.0f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = tc * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(s_tok[t]) * hidden_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx / half_per_tok;
                    const uint32_t rem = idx - t * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(s_tok[t]) * hidden_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
            __syncthreads();

            if (ok && lane < g_tile) {
                const uint32_t kg = g0 + lane;
                {
                    const uint2 u = reinterpret_cast<const uint2*>(g_w_row)[kg];
                    const float gsc = ue4m3_to_f32_fast(g_s_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        g_acc[t] = fmaf(gsc, dot, g_acc[t]);
                    }
                }
                {
                    const uint2 u = reinterpret_cast<const uint2*>(u_w_row)[kg];
                    const float usc = ue4m3_to_f32_fast(u_s_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        u_acc[t] = fmaf(usc, dot, u_acc[t]);
                    }
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if (ok) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float gv = warp_sum(g_acc[t]) * g_sc2;
                const float uv = warp_sum(u_acc[t]) * u_sc2;
                if (lane == 0u) {
                    const uint16_t r = HasSoftcap
                        ? f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap))
                        : f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                    inter_f16[static_cast<size_t>(off + t0 + t) * inter_size + row] = r;
                }
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// sm_61 conflict-free shared-memory FP32-staged grouped NVFP4 Down + Atomic Accumulate.
__global__ void __launch_bounds__(256, 4)
nvfp4_grouped_down_accum_f16_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                         const uint32_t* __restrict__ unique_off,
                                         const uint32_t* __restrict__ unique_cnt,
                                         const uint32_t* __restrict__ pair_tok,
                                         const float* __restrict__ pair_w,
                                         const uint16_t* __restrict__ inter_f16,
                                         float* __restrict__ out,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off,
                                         const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const bool ok0 = (row0 < hidden_size);
    const bool ok1 = (row1 < hidden_size);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint8_t* w0_row = ok0 ? (slot + down_data_off + static_cast<size_t>(row0) * row_data_bytes) : nullptr;
    const uint8_t* s0_row = ok0 ? (slot + down_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* w1_row = ok1 ? (slot + down_data_off + static_cast<size_t>(row1) * row_data_bytes) : nullptr;
    const uint8_t* s1_row = ok1 ? (slot + down_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];
    __shared__ float s_x[8][16][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float acc0[8];
        float acc1[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = tc * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        inter_f16 + static_cast<size_t>(off + t0 + t) * inter_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx / half_per_tok;
                    const uint32_t rem = idx - t * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        inter_f16 + static_cast<size_t>(off + t0 + t) * inter_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
            __syncthreads();

            if (lane < g_tile) {
                const uint32_t kg = g0 + lane;
                if (ok0) {
                    const uint2 u = reinterpret_cast<const uint2*>(w0_row)[kg];
                    const float gsc = ue4m3_to_f32_fast(s0_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        acc0[t] = fmaf(gsc, dot, acc0[t]);
                    }
                }
                if (ok1) {
                    const uint2 u = reinterpret_cast<const uint2*>(w1_row)[kg];
                    const float gsc = ue4m3_to_f32_fast(s1_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        acc1[t] = fmaf(gsc, dot, acc1[t]);
                    }
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if (ok0) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float red = warp_sum(acc0[t]) * s_w[t];
                if (lane == 0u) atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row0], red);
            }
        }
        if (ok1) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float red = warp_sum(acc1[t]) * s_w[t];
                if (lane == 0u) atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row1], red);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// sm_61 pure-FP32 HC down/up (FP8) & Shared Expert (FP8 and Block-32 MXFP8)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128)
hc_down_fp8_sm61_kernel(const uint8_t* __restrict__ w_data,
                        const float* __restrict__ row_scales,
                        const float* __restrict__ xn,
                        float* __restrict__ partial,
                        uint32_t batch,
                        const uint16_t* __restrict__ block_inject_bf16,
                        float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNvec = kCols >> 4;  // 512

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x >= kRows) {
        const uint32_t r = blockIdx.x - kRows;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r) * kCols);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t v = tid; v < kNvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 f4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 f5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 f6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 f7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols) + v * 4u;
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float d = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, f1.y * x0.w)));
            d = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, d))));
            d = fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w, d))));
            d = fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, fmaf(f7.y, x3.w, d))));
            acc[b] += d;
        }
    }
    __shared__ float s_red[4][8];
    for (uint32_t b = 0; b < batch; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < batch) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * row_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

__global__ void __launch_bounds__(128)
hc_up_mix_fp8_sm61_kernel(const uint8_t* __restrict__ up_data,
                          const float* __restrict__ up_scales,
                          const float* __restrict__ partial,
                          const float* __restrict__ xn,
                          float* __restrict__ mixed,
                          uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;       // 0..3 = HC stream
    const uint32_t lane = tid & 31u;
    const uint32_t sub_row = lane >> 4;   // 0 or 1
    const uint32_t sub_lane = lane & 15u; // 0..15 -> 16 FP8 weights per thread = 256 cols

    __shared__ float s_lo[8][256];
    const uint32_t total_f4 = (batch * kLo) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(partial);
    float4* dst4 = reinterpret_cast<float4*>(s_lo);
    for (uint32_t idx = tid; idx < total_f4; idx += 128u) {
        dst4[idx] = src4[idx];
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t d_tile = blockIdx.x * 16u;
    for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
        const uint32_t loc_d = rr + sub_row;
        const uint32_t d = d_tile + loc_d;
        const uint32_t r = warp * kHidden + d;
        const uint4 wb = reinterpret_cast<const uint4*>(up_data + static_cast<size_t>(r) * kLo)[sub_lane];
        const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 f4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 f5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 f6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 f7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
        const float rsc = up_scales[r];
        const uint32_t k_off = sub_lane * 16u;
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(&s_lo[b][k_off]);
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, f1.y * x0.w)));
            dot = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, dot))));
            dot = fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w, dot))));
            dot = fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, fmaf(f7.y, x3.w, dot))));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off, 16);
            }
            if (sub_lane == 0u) {
                const float gate = dot * rsc;
                const float sig = 1.0f / (1.0f + expf(-gate));
                const size_t xbase = (static_cast<size_t>(b) * kHc + warp) * kHidden;
                s_mix[warp][loc_d][b] = xn[xbase + d] * sig;
            }
        }
    }
    __syncthreads();

    const uint32_t total_out = batch * 16u;
    if (tid < total_out) {
        const uint32_t b = tid >> 4;
        const uint32_t loc_d = tid & 15u;
        mixed[static_cast<size_t>(b) * kHidden + d_tile + loc_d] =
            0.25f * (s_mix[0][loc_d][b] + s_mix[1][loc_d][b] + s_mix[2][loc_d][b] + s_mix[3][loc_d][b]);
    }
}

// Same math as hc_up_mix_fp8_sm61_kernel (per (row, token): same 16-lane column split, same fmaf chain, same
// xor-butterfly, same sigmoid/mix), but with a compile-time batch (unrolled, independent per-token chains) and the
// partial activations staged at a 20-float stride per 16-column lane slice, so the 16 lanes' float4 reads hit
// distinct banks (the 16-float stride was an 8-way bank conflict); a lane then keeps its 16 x B activations in
// registers for all 8 row pairs, and the next row pair's weights are loaded before this one is computed.
// Bit-identical outputs (bench: B=2..8 18-30 us vs 33-101 us on a GTX 1070).
template <int B>
__global__ void __launch_bounds__(128)
hc_up_mix_fp8_sm61_b_kernel(const uint8_t* __restrict__ up_data,
                            const float* __restrict__ up_scales,
                            const float* __restrict__ partial,
                            const float* __restrict__ xn,
                            float* __restrict__ mixed,
                            uint8_t* __restrict__ q8pkt) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kPad = 20u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_row = lane >> 4;
    const uint32_t sub_lane = lane & 15u;

    __shared__ __align__(16) float s_lo[B][16u * kPad];
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(B) * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        s_lo[b][(k >> 4) * kPad + (k & 15u)] = partial[idx];
    }
    __syncthreads();

    float4 xr[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float4* x4 = reinterpret_cast<const float4*>(&s_lo[b][sub_lane * kPad]);
        xr[b][0] = x4[0];
        xr[b][1] = x4[1];
        xr[b][2] = x4[2];
        xr[b][3] = x4[3];
    }

    __shared__ float s_mix[4][16][8];
    const uint32_t d_tile = blockIdx.x * 16u;
    const uint4* wrow = reinterpret_cast<const uint4*>(up_data + static_cast<size_t>(warp * kHidden + d_tile + sub_row) * kLo) + sub_lane;
    const float* srow = up_scales + warp * kHidden + d_tile + sub_row;
    uint4 wnext = wrow[0];
    float snext = srow[0];
#pragma unroll 1
    for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
        const uint32_t loc_d = rr + sub_row;
        const uint32_t d = d_tile + loc_d;
        const uint4 wb = wnext;
        const float rsc = snext;
        if (rr + 2u < 16u) {
            wnext = wrow[(rr + 2u) * (kLo / 16u)];
            snext = srow[rr + 2u];
        }
        const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 f4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 f5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 f6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 f7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
        float dots[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4 x0 = xr[b][0], x1 = xr[b][1], x2 = xr[b][2], x3 = xr[b][3];
            float dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, f1.y * x0.w)));
            dot = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, dot))));
            dot = fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w, dot))));
            dot = fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, fmaf(f7.y, x3.w, dot))));
            dots[b] = dot;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
            for (int b = 0; b < B; ++b) dots[b] += __shfl_xor_sync(0xffffffffu, dots[b], off, 16);
        }
        if (sub_lane == 0u) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float gate = dots[b] * rsc;
                const float sig = 1.0f / (1.0f + expf(-gate));
                const size_t xbase = (static_cast<size_t>(b) * kHc + warp) * kHidden;
                s_mix[warp][loc_d][b] = xn[xbase + d] * sig;
            }
        }
    }
    __syncthreads();

    constexpr uint32_t kAct = static_cast<uint32_t>(B) * 16u;
    if (q8pkt == nullptr) {
        if (tid < kAct) {
            const uint32_t b = tid >> 4;
            const uint32_t loc_d = tid & 15u;
            mixed[static_cast<size_t>(b) * kHidden + d_tile + loc_d] =
                0.25f * (s_mix[0][loc_d][b] + s_mix[1][loc_d][b] + s_mix[2][loc_d][b] + s_mix[3][loc_d][b]);
        }
        return;
    }
    // EXTENSA_Q8PKT_FOLD: also write the CPU-expert activation packet (interleaved Q8_16, the
    // quantize_f32_to_q8_16_interleaved_kernel layout and arithmetic) for this CTA's 16 columns = group blockIdx.x.
    // Whole warps run the shuffles (a half-warp = one token's group); the dummy half-warp of odd B writes nothing.
    if (tid < ((kAct + 31u) & ~31u)) {
        const uint32_t b = tid >> 4;
        const uint32_t loc_d = tid & 15u;
        const bool act = tid < kAct;
        float v = 0.0f;
        if (act) {
            v = 0.25f * (s_mix[0][loc_d][b] + s_mix[1][loc_d][b] + s_mix[2][loc_d][b] + s_mix[3][loc_d][b]);
            mixed[static_cast<size_t>(b) * kHidden + d_tile + loc_d] = v;
        }
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
        }
        const bool nz = (amax > 1e-30f);
        const float sc = nz ? (amax / 127.0f) : 0.0f;
        const float inv = nz ? (127.0f / amax) : 0.0f;
        const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
        const int32_t q = __float2int_rn(scaled);
        int32_t sum_q = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
        }
        if (act) {
            constexpr uint32_t ng = kHidden >> 4;  // 128 groups; this CTA is group g
            const uint32_t g = blockIdx.x;
            const size_t even_bytes = static_cast<size_t>(B) * ng * 8u;
            int8_t* q_even = reinterpret_cast<int8_t*>(q8pkt);
            int8_t* q_odd = reinterpret_cast<int8_t*>(q8pkt + even_bytes);
            int32_t* bias12 = reinterpret_cast<int32_t*>(q8pkt + 2u * even_bytes);
            float* scales = reinterpret_cast<float*>(q8pkt + 2u * even_bytes + static_cast<size_t>(B) * ng * 4u);
            const size_t bg = static_cast<size_t>(b) * ng + g;
            if ((loc_d & 1u) == 0u) {
                q_even[bg * 8u + (loc_d >> 1)] = static_cast<int8_t>(q);
            } else {
                q_odd[bg * 8u + (loc_d >> 1)] = static_cast<int8_t>(q);
            }
            if (loc_d == 0u) {
                const uint32_t base = g & ~7u;
                const uint32_t slot = (base + 8u > ng) ? g : (base | ((g & 3u) << 1) | ((g >> 2) & 1u));
                const size_t bs = static_cast<size_t>(b) * ng + slot;
                bias12[bs] = sum_q * 12;
                scales[bs] = sc * 0.5f;
            }
        }
    }
}

// EXTENSA_HC_UPMIX_B=0 restores the runtime-batch hc_up_mix kernel.
static bool hc_upmix_b_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_HC_UPMIX_B");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// q8pkt != nullptr: also write the interleaved Q8_16 packet of `mixed` (returns false when this path cannot, i.e.
// the runtime-batch kernel is selected; the caller then quantizes as before).
static bool launch_hc_up_mix_sm61(const uint8_t* up_data, const float* up_scales, const float* partial,
                                  const float* xn, float* mixed, uint32_t batch, cudaStream_t cs,
                                  uint8_t* q8pkt = nullptr) {
    if (!hc_upmix_b_enabled() || batch == 0u || batch > 8u) {
        hc_up_mix_fp8_sm61_kernel<<<128u, 128u, 0, cs>>>(up_data, up_scales, partial, xn, mixed, batch);
        return false;
    }
    switch (batch) {
#define SM61_UPMIX(n) case n: hc_up_mix_fp8_sm61_b_kernel<n><<<128u, 128u, 0, cs>>>(up_data, up_scales, partial, xn, mixed, q8pkt); break;
        SM61_UPMIX(1) SM61_UPMIX(2) SM61_UPMIX(3) SM61_UPMIX(4) SM61_UPMIX(5) SM61_UPMIX(6) SM61_UPMIX(7) SM61_UPMIX(8)
#undef SM61_UPMIX
        default: break;
    }
    return q8pkt != nullptr;
}

template <int B>
__global__ void __launch_bounds__(256, (B <= 2) ? 4 : ((B <= 4) ? 2 : 1))
shared_gate_up_swiglu_gate_fp8_sm61_kernel(const uint8_t* __restrict__ gate_w,
                                           const float* __restrict__ gate_sc,
                                           const uint8_t* __restrict__ up_w,
                                           const float* __restrict__ up_sc,
                                           const uint16_t* __restrict__ exp_gate_bf16,
                                           const float* __restrict__ x_f32,
                                           uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ inter_f32,
                                           float* __restrict__ gate_scalar,
                                           uint32_t inter_size,
                                           uint32_t hidden_size,
                                           uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_g[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_g[b][warp] = ws;
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(B)) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < inter_size);
    const uint4* gw_vec = ok ? reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint4* uw_vec = ok ? reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint32_t num_groups = hidden_size >> 4;

    __shared__ float s_x[8][16][32];
    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = static_cast<uint32_t>(B) * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            {
                const uint4 wb = gw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = g_acc[b];
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    g_acc[b] = d;
                }
            }
            {
                const uint4 wb = uw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = u_acc[b];
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    u_acc[b] = d;
                }
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float gsc = gate_sc[row];
        const float usc = up_sc[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[b]) * gsc;
            const float uv = warp_sum(u_acc[b]) * usc;
            if (lane == 0u) {
                const float val = (gv / (1.0f + expf(-gv))) * uv;
                if (inter_f32 != nullptr) {
                    inter_f32[static_cast<size_t>(b) * inter_size + row] = val;
                } else {
                    inter_f16[static_cast<size_t>(b) * inter_size + row] = f32_to_f16_clamped(val);
                }
            }
        }
    }
}

template <bool InputIsF32>
__global__ void __launch_bounds__(256, 4)
gemv_fp8_staged_sm61_kernel(const uint8_t* __restrict__ w_data,
                            const float* __restrict__ row_scales,
                            const float* __restrict__ x_f32,
                            const uint16_t* __restrict__ x_f16,
                            float* __restrict__ y,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint4* w_vec = ok ? reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols) : nullptr;
    const uint32_t num_groups = cols >> 4;

    __shared__ float s_x[8][16][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        if constexpr (InputIsF32) {
            const uint32_t n_f4 = batch * (g_tile << 2);
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx >> 7;
                    const uint32_t rem = idx & 127u;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            } else {
                const uint32_t f4_per_tok = g_tile << 2;
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx / f4_per_tok;
                    const uint32_t rem = idx - b * f4_per_tok;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            }
        } else {
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = batch * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx / half_per_tok;
                    const uint32_t rem = idx - b * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint4 wb = w_vec[g0 + lane];
            const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
            const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
            const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
            const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
            const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
            const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
            const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
            const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
            const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
            for (uint32_t b = 0; b < batch; ++b) {
                float d = acc[b];
#pragma unroll
                for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                acc[b] = d;
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float sc = row_scales[row];
        for (uint32_t b = 0; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * sc;
        }
    }
}

// sm_61 pure-FP32 fused Block-32 MXFP8 Shared Expert Gate + Up + SwiGLU (+ BF16 shared_expert_gate tail block).
template <int B>
__global__ void __launch_bounds__(256, (B <= 2) ? 4 : ((B <= 4) ? 2 : 1))
shared_gate_up_swiglu_gate_mxfp8_sm61_kernel(const uint8_t* __restrict__ gate_w,
                                             const uint8_t* __restrict__ gate_sc,
                                             const uint8_t* __restrict__ up_w,
                                             const uint8_t* __restrict__ up_sc,
                                             const uint16_t* __restrict__ exp_gate_bf16,
                                             const float* __restrict__ x_f32,
                                             uint16_t* __restrict__ inter_f16,
                                             float* __restrict__ inter_f32,
                                             float* __restrict__ gate_scalar,
                                             uint32_t inter_size,
                                             uint32_t hidden_size,
                                             uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_g[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_g[b][warp] = ws;
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(B)) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < inter_size);
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t n_kblk = hidden_size >> 5;
    const uint4* gw_vec = ok ? reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint4* uw_vec = ok ? reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint8_t* gs_row = ok ? (gate_sc + static_cast<size_t>(row) * n_kblk) : nullptr;
    const uint8_t* us_row = ok ? (up_sc + static_cast<size_t>(row) * n_kblk) : nullptr;

    __shared__ float s_x[8][16][32];
    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = static_cast<uint32_t>(B) * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            const uint32_t kblk = kg >> 1;
            {
                const float sc = ue8m0_to_f32(gs_row[kblk]);
                const uint4 wb = gw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    g_acc[b] = fmaf(d, sc, g_acc[b]);
                }
            }
            {
                const float sc = ue8m0_to_f32(us_row[kblk]);
                const uint4 wb = uw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    u_acc[b] = fmaf(d, sc, u_acc[b]);
                }
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[b]);
            const float uv = warp_sum(u_acc[b]);
            if (lane == 0u) {
                const float val = (gv / (1.0f + expf(-gv))) * uv;
                if (inter_f32 != nullptr) {
                    inter_f32[static_cast<size_t>(b) * inter_size + row] = val;
                } else {
                    inter_f16[static_cast<size_t>(b) * inter_size + row] = f32_to_f16_clamped(val);
                }
            }
        }
    }
}

template <bool InputIsF32>
__global__ void __launch_bounds__(256, 4)
gemv_mxfp8_staged_sm61_kernel(const uint8_t* __restrict__ w_data,
                              const uint8_t* __restrict__ w_scales,
                              const float* __restrict__ x_f32,
                              const uint16_t* __restrict__ x_f16,
                              float* __restrict__ y,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint32_t num_groups = cols >> 4;
    const uint32_t n_kblk = cols >> 5;
    const uint4* w_vec = ok ? reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols) : nullptr;
    const uint8_t* s_row = ok ? (w_scales + static_cast<size_t>(row) * n_kblk) : nullptr;

    __shared__ float s_x[8][16][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        if constexpr (InputIsF32) {
            const uint32_t n_f4 = batch * (g_tile << 2);
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx >> 7;
                    const uint32_t rem = idx & 127u;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            } else {
                const uint32_t f4_per_tok = g_tile << 2;
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx / f4_per_tok;
                    const uint32_t rem = idx - b * f4_per_tok;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            }
        } else {
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = batch * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx / half_per_tok;
                    const uint32_t rem = idx - b * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            const float sc = ue8m0_to_f32(s_row[kg >> 1]);
            const uint4 wb = w_vec[kg];
            const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
            const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
            const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
            const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
            const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
            const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
            const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
            const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
            const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
            for (uint32_t b = 0; b < batch; ++b) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                acc[b] = fmaf(d, sc, acc[b]);
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        for (uint32_t b = 0; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
        }
    }
}

// sm_61 shared expert for verify windows (EXTENSA_SHX=0 restores the kernels above).
// The old gate_up kernel runs 8 rows per 256-thread block, with launch bounds that allow 1-4 blocks per SM, and
// each warp waits for its weights after every x tile is staged (barrier, load, compute): 60-130 GB/s. Here the
// weights and x of tile t+1 are loaded into registers while tile t is computed, and the block shape depends on
// the batch. The down kernel computes 4 rows per warp, so each staged x value read from shared memory feeds
// 4 rows, and its weights are loaded before x is staged.
// Per (row, token) arithmetic is unchanged: lane l owns groups l + 32 t, d = fma chain over the 16 columns of a
// group from 0, acc = fmaf(d, scale, acc) over t, the same warp_sum butterfly and the same SwiGLU expression.
// The expert-gate tail block emulates the old 256-thread block (8 virtual warps) for the same summation order.
template <int B, int R, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB)
shared_gate_up_swiglu_gate_mxfp8_pf_sm61_kernel(const uint8_t* __restrict__ gate_w,
                                                const uint8_t* __restrict__ gate_sc,
                                                const uint8_t* __restrict__ up_w,
                                                const uint8_t* __restrict__ up_sc,
                                                const uint16_t* __restrict__ exp_gate_bf16,
                                                const float* __restrict__ x_f32,
                                                float* __restrict__ inter_f32,
                                                float* __restrict__ gate_scalar,
                                                uint32_t inter_size,
                                                uint32_t hidden_size,
                                                uint32_t n_gu_blocks) {
    constexpr int NT = NW * 32;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (blockIdx.x == n_gu_blocks) {
        __shared__ float s_g[B][8];
        for (uint32_t vw = warp; vw < 8u; vw += NW) {
            const uint32_t vt = vw * 32u + lane;
            float acc[B];
#pragma unroll
            for (int i = 0; i < B; ++i) acc[i] = 0.f;
            for (uint32_t k = vt * 4u; k < hidden_size; k += 256u * 4u) {
                const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
                const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
                const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_g[b][vw] = ws;
            }
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(B)) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }
    const uint32_t row0 = (blockIdx.x * NW + warp) * R;
    const uint32_t n_kblk = hidden_size >> 5;
    const uint32_t T = hidden_size >> 9;  // tiles of 32 groups x 16 columns
    __shared__ float s_x[B][16][32];
    constexpr int XPT = (B * 128 + NT - 1) / NT;
    float4 xr[XPT];
    uint4 wg[R], wu[R], ng[R], nu[R];
    float sg[R], su[R], nsg[R], nsu[R];
    auto load_w = [&](uint32_t t, uint4 (&g)[R], uint4 (&u)[R], float (&gs)[R], float (&us)[R]) {
        const uint32_t kg = t * 32u + lane;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = row0 + r;
            g[r] = reinterpret_cast<const uint4*>(gate_w + row * hidden_size)[kg];
            u[r] = reinterpret_cast<const uint4*>(up_w + row * hidden_size)[kg];
            gs[r] = ue8m0_to_f32(gate_sc[row * n_kblk + (kg >> 1)]);
            us[r] = ue8m0_to_f32(up_sc[row * n_kblk + (kg >> 1)]);
        }
    };
    auto load_x = [&](uint32_t t) {
#pragma unroll
        for (int i = 0; i < XPT; ++i) {
            const uint32_t idx = tid + i * NT;
            if (idx < B * 128u) {
                const uint32_t b = idx >> 7, rem = idx & 127u, g_loc = rem >> 2, j0 = (rem & 3u) << 2;
                xr[i] = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (t * 32u + g_loc) * 16u + j0);
            }
        }
    };
    auto store_x = [&]() {
#pragma unroll
        for (int i = 0; i < XPT; ++i) {
            const uint32_t idx = tid + i * NT;
            if (idx < B * 128u) {
                const uint32_t b = idx >> 7, rem = idx & 127u, g_loc = rem >> 2, j0 = (rem & 3u) << 2;
                s_x[b][j0 + 0u][g_loc] = xr[i].x;
                s_x[b][j0 + 1u][g_loc] = xr[i].y;
                s_x[b][j0 + 2u][g_loc] = xr[i].z;
                s_x[b][j0 + 3u][g_loc] = xr[i].w;
            }
        }
    };
    float g_acc[R][B], u_acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            g_acc[r][b] = 0.f;
            u_acc[r][b] = 0.f;
        }
    load_w(0u, wg, wu, sg, su);
    load_x(0u);
    store_x();
    __syncthreads();
    for (uint32_t t = 0; t < T; ++t) {
        const bool more = (t + 1u < T);
        if (more) {
            load_w(t + 1u, ng, nu, nsg, nsu);
            load_x(t + 1u);
        }
        float dg[R][B], du[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b) {
                dg[r][b] = 0.f;
                du[r][b] = 0.f;
            }
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            float2 pg[R], pu[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t wgw = (jp < 2) ? wg[r].x : (jp < 4) ? wg[r].y : (jp < 6) ? wg[r].z : wg[r].w;
                const uint32_t wuw = (jp < 2) ? wu[r].x : (jp < 4) ? wu[r].y : (jp < 6) ? wu[r].z : wu[r].w;
                pg[r] = fp8x2_to_f32x2(static_cast<uint16_t>((jp & 1) ? (wgw >> 16) : (wgw & 0xFFFFu)));
                pu[r] = fp8x2_to_f32x2(static_cast<uint16_t>((jp & 1) ? (wuw >> 16) : (wuw & 0xFFFFu)));
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float x0 = s_x[b][2 * jp][lane], x1 = s_x[b][2 * jp + 1][lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    dg[r][b] = fmaf(pg[r].y, x1, fmaf(pg[r].x, x0, dg[r][b]));
                    du[r][b] = fmaf(pu[r].y, x1, fmaf(pu[r].x, x0, du[r][b]));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b) {
                g_acc[r][b] = fmaf(dg[r][b], sg[r], g_acc[r][b]);
                u_acc[r][b] = fmaf(du[r][b], su[r], u_acc[r][b]);
            }
        if (more) {
            __syncthreads();
            store_x();
#pragma unroll
            for (int r = 0; r < R; ++r) {
                wg[r] = ng[r];
                wu[r] = nu[r];
                sg[r] = nsg[r];
                su[r] = nsu[r];
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[r][b]);
            const float uv = warp_sum(u_acc[r][b]);
            if (lane == 0u) inter_f32[static_cast<size_t>(b) * inter_size + row0 + r] = (gv / (1.0f + expf(-gv))) * uv;
        }
}

// Shared expert down for cols == 512 (one tile: lane == group), R rows per warp, f32 input.
template <int B, int R, int NW>
__global__ void __launch_bounds__(NW * 32)
gemv_mxfp8_512_rows_pf_sm61_kernel(const uint8_t* __restrict__ w_data,
                                   const uint8_t* __restrict__ w_scales,
                                   const float* __restrict__ x_f32,
                                   float* __restrict__ y,
                                   uint32_t rows) {
    constexpr int NT = NW * 32;
    constexpr uint32_t cols = 512u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * NW + warp) * R;
    __shared__ float s_x[B][16][32];
    uint4 w[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = row0 + r;
        w[r] = reinterpret_cast<const uint4*>(w_data + row * cols)[lane];
        sc[r] = ue8m0_to_f32(w_scales[row * (cols >> 5) + (lane >> 1)]);
    }
    for (uint32_t idx = tid; idx < B * 128u; idx += NT) {
        const uint32_t b = idx >> 7, rem = idx & 127u, g_loc = rem >> 2, j0 = (rem & 3u) << 2;
        const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * cols + g_loc * 16u + j0);
        s_x[b][j0 + 0u][g_loc] = xv.x;
        s_x[b][j0 + 1u][g_loc] = xv.y;
        s_x[b][j0 + 2u][g_loc] = xv.z;
        s_x[b][j0 + 3u][g_loc] = xv.w;
    }
    __syncthreads();
    float d[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) d[r][b] = 0.f;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
        float2 p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t ww = (jp < 2) ? w[r].x : (jp < 4) ? w[r].y : (jp < 6) ? w[r].z : w[r].w;
            p[r] = fp8x2_to_f32x2(static_cast<uint16_t>((jp & 1) ? (ww >> 16) : (ww & 0xFFFFu)));
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float x0 = s_x[b][2 * jp][lane], x1 = s_x[b][2 * jp + 1][lane];
#pragma unroll
            for (int r = 0; r < R; ++r) d[r][b] = fmaf(p[r].y, x1, fmaf(p[r].x, x0, d[r][b]));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float s = warp_sum(fmaf(d[r][b], sc[r], 0.0f));
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row0 + r] = s;
        }
}

// Same down product with a runtime token loop (B >= 4): the unrolled B x R kernel above is large, and on sm_61
// its instructions are refetched after the weight stream evicts them from L2, which cost more than the loop.
template <int R, int NW>
__global__ void __launch_bounds__(NW * 32)
gemv_mxfp8_512_rows_loop_sm61_kernel(const uint8_t* __restrict__ w_data,
                                     const uint8_t* __restrict__ w_scales,
                                     const float* __restrict__ x_f32,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t batch) {
    constexpr int NT = NW * 32;
    constexpr uint32_t cols = 512u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * NW + warp) * R;
    __shared__ float s_x[8][16][32];
    uint4 w[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = row0 + r;
        w[r] = reinterpret_cast<const uint4*>(w_data + row * cols)[lane];
        sc[r] = ue8m0_to_f32(w_scales[row * (cols >> 5) + (lane >> 1)]);
    }
    for (uint32_t idx = tid; idx < batch * 128u; idx += NT) {
        const uint32_t b = idx >> 7, rem = idx & 127u, g_loc = rem >> 2, j0 = (rem & 3u) << 2;
        const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * cols + g_loc * 16u + j0);
        s_x[b][j0 + 0u][g_loc] = xv.x;
        s_x[b][j0 + 1u][g_loc] = xv.y;
        s_x[b][j0 + 2u][g_loc] = xv.z;
        s_x[b][j0 + 3u][g_loc] = xv.w;
    }
    float wv[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t ws[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 a = fp8x2_to_f32x2(static_cast<uint16_t>(ws[q] & 0xFFFFu));
            const float2 c = fp8x2_to_f32x2(static_cast<uint16_t>(ws[q] >> 16));
            wv[r][4 * q + 0] = a.x;
            wv[r][4 * q + 1] = a.y;
            wv[r][4 * q + 2] = c.x;
            wv[r][4 * q + 3] = c.y;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (uint32_t b = 0; b < batch; ++b) {
        float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) d[r] = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float xv = s_x[b][j][lane];
#pragma unroll
            for (int r = 0; r < R; ++r) d[r] = fmaf(wv[r][j], xv, d[r]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sum = warp_sum(fmaf(d[r], sc[r], 0.0f));
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row0 + r] = sum;
        }
    }
}

// EXTENSA_SHX=0 restores the old sm_61 shared expert kernels (A/B switch; outputs are identical).
static bool shx_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_SHX");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// Block shapes from a GTX 1070 kernel bench (weights rotated through DRAM, instruction caches flushed before
// each call as in the engine): gate_up <R1, NW4, 6 blocks/SM> up to B3, <R1, NW8, 3> at B4-6, <R1, NW8, 2> at
// B7-8; down 4 rows per warp, unrolled (4 warps at B1, 8 at B2-3), runtime token loop from B4.
template <int B>
static void launch_shared_expert_mxfp8_pf_sm61(const MxFp8Matrix& gate_w, const MxFp8Matrix& up_w, const MxFp8Matrix& down_w,
                                               const uint16_t* exp_gate_bf16, const float* x, float* inter_f32,
                                               float* out, float* gate_scalar, cudaStream_t cs) {
    constexpr int GNW = (B <= 3) ? 4 : 8;
    constexpr int GMB = (B <= 3) ? 6 : ((B <= 6) ? 3 : 2);
    const uint32_t n_gu = gate_w.rows / static_cast<uint32_t>(GNW);
    shared_gate_up_swiglu_gate_mxfp8_pf_sm61_kernel<B, 1, GNW, GMB><<<n_gu + 1u, GNW * 32, 0, cs>>>(
        gate_w.data, gate_w.scales, up_w.data, up_w.scales, exp_gate_bf16, x, inter_f32, gate_scalar,
        gate_w.rows, gate_w.cols, n_gu);
    if constexpr (B <= 3) {
        constexpr int DNW = (B == 1) ? 4 : 8;
        gemv_mxfp8_512_rows_pf_sm61_kernel<B, 4, DNW><<<down_w.rows / (4u * DNW), DNW * 32, 0, cs>>>(
            down_w.data, down_w.scales, inter_f32, out, down_w.rows);
    } else {
        gemv_mxfp8_512_rows_loop_sm61_kernel<4, 8><<<down_w.rows / 32u, 256, 0, cs>>>(
            down_w.data, down_w.scales, inter_f32, out, down_w.rows, static_cast<uint32_t>(B));
    }
}

// =============================================================================
// sm_61 Pure-FP32 & __dp4a Sector-Coalesced Batched NVFP4 & Q6Block1024 Kernels
// =============================================================================

__device__ __forceinline__ void q6_unpack16_to_f32(uint2 lo_w, uint32_t hi_w, float (&q)[16]) {
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        q[j * 2u + 0u] = static_cast<float>(static_cast<int>(((lo_w.x >> (j * 4u)) & 0xFu) | (((hi_w >> (j * 2u)) & 3u) << 4)) - 32);
        q[j * 2u + 1u] = static_cast<float>(static_cast<int>(((lo_w.x >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (16u + j * 2u)) & 3u) << 4)) - 32);
    }
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        q[8u + j * 2u + 0u] = static_cast<float>(static_cast<int>(((lo_w.y >> (j * 4u)) & 0xFu) | (((hi_w >> (8u + j * 2u)) & 3u) << 4)) - 32);
        q[8u + j * 2u + 1u] = static_cast<float>(static_cast<int>(((lo_w.y >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (24u + j * 2u)) & 3u) << 4)) - 32);
    }
}

__device__ __forceinline__ void q6_block1024_warp_accum_batch(const Q6Block1024Pod* __restrict__ bp,
                                                              const float4* __restrict__ x4,
                                                              uint32_t x_stride_f4,
                                                              uint32_t blk,
                                                              uint32_t batch,
                                                              uint32_t lane,
                                                              float (&acc)[8]) {
    const uint32_t p = lane >> 2;  // 0..7
    const uint32_t c = lane & 3u;  // 0..3
    const uint2 hi01 = bp->hi_pair[lane];
    const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
    const float gs0 = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
    const float gs1 = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);

    float q[16];
    const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
    q6_unpack16_to_f32(bp->lo[p * 8u + c], hi01.x, q);
    for (uint32_t b = 0u; b < batch; ++b) {
        const float4* xp = x4 + static_cast<size_t>(b) * x_stride_f4 + xb0;
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float d = fmaf(q[0], x0.x, fmaf(q[1], x0.y, fmaf(q[2], x0.z, q[3] * x0.w)));
        d = fmaf(q[4], x1.x, fmaf(q[5], x1.y, fmaf(q[6], x1.z, fmaf(q[7], x1.w, d))));
        d = fmaf(q[8], x2.x, fmaf(q[9], x2.y, fmaf(q[10], x2.z, fmaf(q[11], x2.w, d))));
        d = fmaf(q[12], x3.x, fmaf(q[13], x3.y, fmaf(q[14], x3.z, fmaf(q[15], x3.w, d))));
        acc[b] = fmaf(d, gs0, acc[b]);
    }

    const uint32_t xb1 = xb0 + 16u;
    q6_unpack16_to_f32(bp->lo[p * 8u + 4u + c], hi01.y, q);
    for (uint32_t b = 0u; b < batch; ++b) {
        const float4* xp = x4 + static_cast<size_t>(b) * x_stride_f4 + xb1;
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float d = fmaf(q[0], x0.x, fmaf(q[1], x0.y, fmaf(q[2], x0.z, q[3] * x0.w)));
        d = fmaf(q[4], x1.x, fmaf(q[5], x1.y, fmaf(q[6], x1.z, fmaf(q[7], x1.w, d))));
        d = fmaf(q[8], x2.x, fmaf(q[9], x2.y, fmaf(q[10], x2.z, fmaf(q[11], x2.w, d))));
        d = fmaf(q[12], x3.x, fmaf(q[13], x3.y, fmaf(q[14], x3.z, fmaf(q[15], x3.w, d))));
        acc[b] = fmaf(d, gs1, acc[b]);
    }
}

// Quantize x[B, cols] to int8 with per-32 amax scales + per-16 int sums pre-multiplied by
// 32 (the u6-32 bias fold); bytes permuted into Q6 dp4a word order.
__global__ void quantize_x_q8_sm61_kernel(const float* __restrict__ x,
                                          uint8_t* __restrict__ x_q8,
                                          int32_t* __restrict__ x_sum16,
                                          float* __restrict__ x_sc32,
                                          uint32_t cols) {
    const uint32_t g = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t e = g * 32u + t;
    const float v = x[static_cast<size_t>(b) * cols + e];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const uint32_t j = e & 7u;
    const uint32_t word = ((e & 8u) >> 3) * 2u + ((j & 2u) >> 1);
    const uint32_t byte = ((j & 1u) << 1) | ((j >> 2) & 1u);
    x_q8[static_cast<size_t>(b) * cols + (e & ~15u) + word * 4u + byte] = static_cast<uint8_t>(q);
    int s16 = q;
    s16 += __shfl_down_sync(0xffffffffu, s16, 1);
    s16 += __shfl_down_sync(0xffffffffu, s16, 2);
    s16 += __shfl_down_sync(0xffffffffu, s16, 4);
    s16 += __shfl_down_sync(0xffffffffu, s16, 8);
    if ((t & 15u) == 0u) x_sum16[static_cast<size_t>(b) * (cols >> 4) + (e >> 4)] = s16 << 5;
    if (t == 0u) x_sc32[static_cast<size_t>(b) * (cols >> 5) + g] = nz ? (am / 127.0f) : 1.0f;
}

template <int B>
__device__ __forceinline__ void q6_block1024_dp4a_batch(const Q6Block1024Pod* __restrict__ bp,
                                                       uint32_t kg_blk,
                                                       uint32_t lane,
                                                       const uint4* __restrict__ xq_base,
                                                       const int32_t* __restrict__ xsum16_base,
                                                       const float* __restrict__ xsc32_base,
                                                       uint32_t n16,
                                                       uint32_t nsc,
                                                       uint32_t batch,
                                                       float (&acc)[B]) {
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t k0 = p * 8u + c;
    const uint2 hp = bp->hi_pair[lane];
    const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
    const float gs0 = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
    const float gs1 = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);
    auto run_half = [&](uint32_t k, uint32_t hi, float gs) {
        const uint2 lo = bp->lo[k];
        const uint32_t hi_y = hi >> 8;
        const int w02x = static_cast<int>((lo.x & 0x0F0F0F0Fu) | ((hi & 0x00030003u) << 4) | ((hi & 0x00300030u) << 8));
        const int w13x = static_cast<int>(((lo.x >> 4) & 0x0F0F0F0Fu) | ((hi & 0x000C000Cu) << 2) | ((hi & 0x00C000C0u) << 6));
        const int w02y = static_cast<int>((lo.y & 0x0F0F0F0Fu) | ((hi_y & 0x00030003u) << 4) | ((hi_y & 0x00300030u) << 8));
        const int w13y = static_cast<int>(((lo.y >> 4) & 0x0F0F0F0Fu) | ((hi_y & 0x000C000Cu) << 2) | ((hi_y & 0x00C000C0u) << 6));
        const uint32_t kg = kg_blk + k;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (b >= static_cast<int>(batch)) break;
            const uint4 xw = xq_base[static_cast<size_t>(b) * n16 + kg];
            int32_t d = __dp4a(w02x, static_cast<int>(xw.x), 0);
            d = __dp4a(w13x, static_cast<int>(xw.y), d);
            d = __dp4a(w02y, static_cast<int>(xw.z), d);
            d = __dp4a(w13y, static_cast<int>(xw.w), d);
            const int32_t b32 = xsum16_base[static_cast<size_t>(b) * n16 + kg];
            const float xsc = xsc32_base[static_cast<size_t>(b) * nsc + (kg >> 1)];
            acc[b] = fmaf(static_cast<float>(d - b32), gs * xsc, acc[b]);
        }
    };
    run_half(k0, hp.x, gs0);
    run_half(k0 + 4u, hp.y, gs1);
}

// R-row form of q6_block1024_dp4a_batch: bps[r] is row r's block. Each activation word is loaded once per
// (half, token) and reused for all R rows; every acc[r][b] gets exactly the dp4a/fmaf sequence that
// q6_block1024_dp4a_batch gives it, in the same order (bit-identical per row).
template <int B, int R>
__device__ __forceinline__ void q6_block1024_dp4a_batch_rows(const Q6Block1024Pod* const (&bps)[R],
                                                            uint32_t kg_blk,
                                                            uint32_t lane,
                                                            const uint4* __restrict__ xq_base,
                                                            const int32_t* __restrict__ xsum16_base,
                                                            const float* __restrict__ xsc32_base,
                                                            uint32_t n16,
                                                            uint32_t nsc,
                                                            uint32_t batch,
                                                            float (&acc)[R][B]) {
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t k0 = p * 8u + c;
    uint2 hp[R];
    float gs_h[2][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        hp[r] = bps[r]->hi_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bps[r]->gs)[p];
        gs_h[0][r] = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
        gs_h[1][r] = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);
    }
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t k = k0 + 4u * h;
        int w02x[R], w13x[R], w02y[R], w13y[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 lo = bps[r]->lo[k];
            const uint32_t hi = (h == 0u) ? hp[r].x : hp[r].y;
            const uint32_t hi_y = hi >> 8;
            w02x[r] = static_cast<int>((lo.x & 0x0F0F0F0Fu) | ((hi & 0x00030003u) << 4) | ((hi & 0x00300030u) << 8));
            w13x[r] = static_cast<int>(((lo.x >> 4) & 0x0F0F0F0Fu) | ((hi & 0x000C000Cu) << 2) | ((hi & 0x00C000C0u) << 6));
            w02y[r] = static_cast<int>((lo.y & 0x0F0F0F0Fu) | ((hi_y & 0x00030003u) << 4) | ((hi_y & 0x00300030u) << 8));
            w13y[r] = static_cast<int>(((lo.y >> 4) & 0x0F0F0F0Fu) | ((hi_y & 0x000C000Cu) << 2) | ((hi_y & 0x00C000C0u) << 6));
        }
        const uint32_t kg = kg_blk + k;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (b >= static_cast<int>(batch)) break;
            const uint4 xw = xq_base[static_cast<size_t>(b) * n16 + kg];
            const int32_t b32 = xsum16_base[static_cast<size_t>(b) * n16 + kg];
            const float xsc = xsc32_base[static_cast<size_t>(b) * nsc + (kg >> 1)];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int32_t d = __dp4a(w02x[r], static_cast<int>(xw.x), 0);
                d = __dp4a(w13x[r], static_cast<int>(xw.y), d);
                d = __dp4a(w02y[r], static_cast<int>(xw.z), d);
                d = __dp4a(w13y[r], static_cast<int>(xw.w), d);
                acc[r][b] = fmaf(static_cast<float>(d - b32), gs_h[h][r] * xsc, acc[r][b]);
            }
        }
    }
}

template <int B>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_warp_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const uint8_t* __restrict__ x_q8,
                                    const int32_t* __restrict__ x_sum16,
                                    const float* __restrict__ x_sc32,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    const float sc = r_scales[row];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]) * sc;
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
    }
}

// Same math as gemv_q6_sm61_warp_batch_dp4a_kernel, but each warp owns R consecutive rows and loads each
// activation word (x_q8 / x_sum16 / x_sc32) once per (half, token) for all R rows. The one-row kernel
// re-reads every token's activations per row; at B >= 5 that traffic, not the weights, sets its speed (GTX 1070:
// 8192x2048 at B=4 -> 5 went 120 -> 159 us, the step-time jump between verify windows 4 and 5). Every (row, token)
// accumulator sees the same dp4a/fmaf sequence in the same order, so the output is bit-identical.
template <int B, int R, bool Halve = false>
__device__ __forceinline__ void q6_rows_batch_dp4a_body(const uint8_t* __restrict__ blocks,
                                                        const float* __restrict__ r_scales,
                                                        const uint8_t* __restrict__ x_q8,
                                                        const int32_t* __restrict__ x_sum16,
                                                        const float* __restrict__ x_sc32,
                                                        float* __restrict__ y,
                                                        uint32_t rows,
                                                        uint32_t cols,
                                                        uint32_t bid) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (bid * 4u + warp) * static_cast<uint32_t>(R);
    if (row0 >= rows) return;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    const Q6Block1024Pod* row_blks[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t rr = (row0 + static_cast<uint32_t>(r) < rows) ? (row0 + static_cast<uint32_t>(r)) : row0;
        row_blks[r] = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(rr) * nblk * 800ull);
    }
    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    }

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Block1024Pod* bps[R];
#pragma unroll
        for (int r = 0; r < R; ++r) bps[r] = row_blks[r] + blk;
        q6_block1024_dp4a_batch_rows<B, R>(bps, blk * 64u, lane, xq_base, x_sum16, x_sc32, n16, nsc,
                                           static_cast<uint32_t>(B), acc);
    }
    if constexpr (Halve && R * B <= 32) {
        // All R x B sums at once by recursive halving (the same pairs as warp_sum: bit-identical sums), then the
        // same "* row scale" as below; lane l writes the sum it ends with (EXTENSA_Q6_HALVE=0: per-sum warp_sum).
        constexpr int N = Pow2Ceil<R * B>::v;
        float v[N];
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = (i < R * B) ? acc[i / B][i % B] : 0.f;
        const float sum = halving_sum<N>(v, lane);
        const uint32_t idx = halving_idx<N>(lane);
        if ((lane & static_cast<uint32_t>(32 / N - 1)) == 0u && idx < static_cast<uint32_t>(R * B)) {
            const uint32_t r = idx / static_cast<uint32_t>(B);
            const uint32_t b = idx - r * static_cast<uint32_t>(B);
            const uint32_t row = row0 + r;
            if (row < rows) y[static_cast<size_t>(b) * rows + row] = sum * r_scales[row];
        }
    } else {
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = row0 + static_cast<uint32_t>(r);
        if (row >= rows) break;
        const float sc = r_scales[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[r][b]) * sc;
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
        }
    }
    }
}

template <int B, int R, bool Halve = false>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_rows_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const uint8_t* __restrict__ x_q8,
                                    const int32_t* __restrict__ x_sum16,
                                    const float* __restrict__ x_sc32,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    q6_rows_batch_dp4a_body<B, R, Halve>(blocks, r_scales, x_q8, x_sum16, x_sc32, y, rows, cols, blockIdx.x);
}

// MoE router GEMV + top-8 + device route plan in one launch (EXTENSA_ROUTER_FUSE, sm_61, router 256 x cols Q6).
// 32 CTAs x 8 warps run the router rows exactly as gemv_q6_sm61_rows_batch_dp4a_kernel<B, 1> (one row per warp,
// same body); the last CTA to finish (threadfence + counter) then runs a copy of moe_router_top8_and_plan_batch_kernel
// (dflash2_ops.cu, 1 CTA x 256 threads) on the logits, reading them from L2. One launch instead of two per layer.
__device__ unsigned int g_router_fuse_done = 0u;

__device__ __forceinline__ uint64_t rf_f32_id_order_key(float v, uint32_t id) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float rf_order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t rf_order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

struct RouterPlanArgs {
    int32_t* ids;
    float* weights;
    const int32_t* layer_expert_to_slot;
    const uint8_t* cache_base;
    uint64_t slot_bytes;
    const uint8_t** out_unique_slots;
    uint32_t* out_unique_off;
    uint32_t* out_unique_cnt;
    uint32_t* out_pair_tok;
    float* out_pair_w;
    uint32_t* out_num_unique_hits;
    uint32_t* packed_mirror;
    uint32_t batch;
    bool pack_weights_after_ids;
};

template <int B, bool Halve>
__global__ void __launch_bounds__(256)
router_q6_top8_plan_sm61_kernel(const uint8_t* __restrict__ blocks,
                                const float* __restrict__ r_scales,
                                const uint8_t* __restrict__ x_q8,
                                const int32_t* __restrict__ x_sum16,
                                const float* __restrict__ x_sc32,
                                float* __restrict__ logits,
                                uint32_t cols,
                                const RouterPlanArgs a) {
    // 8 warps = rows 8 * blockIdx.x + warp: the 4-warp kernel's block index 2 * blockIdx.x (+1 for warps 4..7).
    q6_rows_batch_dp4a_body<B, 1, Halve>(blocks, r_scales, x_q8, x_sum16, x_sc32, logits, 256u, cols, blockIdx.x * 2u);
    __shared__ uint32_t s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) s_last = (atomicAdd(&g_router_fuse_done, 1u) == gridDim.x - 1u) ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;
    if (threadIdx.x == 0u) g_router_fuse_done = 0u;  // next launch (same stream, after this one)
    __threadfence();

    // ---- copy of moe_router_top8_and_plan_batch_kernel (logits read through L2) ----
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t batch = a.batch;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    if (tid == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = a.layer_expert_to_slot[tid];

    for (uint32_t b = warp; b < batch; b += 8u) {
        const float* lr = logits + static_cast<size_t>(b) * 256u;
        int32_t* id_out = a.ids + static_cast<size_t>(b) * 8u;
        float* w_out = a.weights + static_cast<size_t>(b) * 8u;
        uint64_t keys[8];
        uint64_t lane_best = 0ull;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = __ldcg(lr + lane + i * 32u);
            if (isnan(v)) v = -FLT_MAX;
            keys[i] = rf_f32_id_order_key(v, lane + i * 32u);
            if (keys[i] > lane_best) lane_best = keys[i];
        }

        float sel_logit = -FLT_MAX;
        for (uint32_t rank = 0u; rank < 8u; ++rank) {
            uint64_t best_k = lane_best;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                if (ok > best_k) best_k = ok;
            }
            const int32_t best_id = rf_order_key_to_id(best_k);
            const float best_v = rf_order_key_to_f32(best_k);
            if ((best_id & 31) == static_cast<int32_t>(lane)) {
                const uint32_t best_slot = static_cast<uint32_t>(best_id >> 5);
                lane_best = 0ull;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i == best_slot) keys[i] = 0ull;
                    if (keys[i] > lane_best) lane_best = keys[i];
                }
                id_out[rank] = best_id;
                s_ids[b * 8u + rank] = best_id;
            }
            if (rank == lane) sel_logit = best_v;
        }
        const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
        float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
        float sel_sum = sel_w;
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
        sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
        if (lane < 8u) {
            const float wn = sel_w / sel_sum;
            w_out[lane] = wn;
            if (a.pack_weights_after_ids && batch <= 8u) {
                reinterpret_cast<float*>(a.ids + static_cast<size_t>(batch) * 8u)[b * 8u + lane] = wn;
            }
            s_w[b * 8u + lane] = wn;
        }
    }
    __syncthreads();

    if (a.packed_mirror != nullptr && tid < batch * 16u) {
        const uint32_t i = (tid < batch * 8u) ? tid : (tid - batch * 8u);
        a.packed_mirror[tid] = (tid < batch * 8u) ? static_cast<uint32_t>(s_ids[i]) : __float_as_uint(s_w[i]);
    }

    const uint32_t total_pairs = batch * 8u;
    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            a.out_unique_slots[u] = a.cache_base + static_cast<uint64_t>(slot) * a.slot_bytes;
            a.out_unique_off[u] = base;
            a.out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(tid)) {
                    a.out_pair_tok[base] = i >> 3;
                    a.out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        *a.out_num_unique_hits = s_num_u;
    }
}

// Up to 4 Q6 matrices that read the same activations (GDN qkv + z, QSA q + k + v + indexer) in one launch:
// blocks [start[m], start[m + 1]) run matrix m with the same per-block code as the kernel above.
struct Q6MultiRowsArgs {
    const uint8_t* blocks[4];
    const float* scales[4];
    float* y[4];
    uint32_t rows[4];
    uint32_t start[4];
    uint32_t n;
};

template <int B, bool Halve = false>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_multi_rows_batch_dp4a_kernel(const Q6MultiRowsArgs a,
                                          const uint8_t* __restrict__ x_q8,
                                          const int32_t* __restrict__ x_sum16,
                                          const float* __restrict__ x_sc32,
                                          uint32_t cols) {
    const uint32_t bx = blockIdx.x;
    const uint32_t m = (a.n > 3u && bx >= a.start[3]) ? 3u
                     : (a.n > 2u && bx >= a.start[2]) ? 2u
                     : (a.n > 1u && bx >= a.start[1]) ? 1u : 0u;
    q6_rows_batch_dp4a_body<B, 4, Halve>(a.blocks[m], a.scales[m], x_q8, x_sum16, x_sc32, a.y[m], a.rows[m], cols,
                                  bx - a.start[m]);
}

// EXTENSA_HC_DOWN_RPB2=0 restores 4 HC rows per block in the sm_61 HC down kernel.
static bool hc_down_rpb2_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_HC_DOWN_RPB2");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// EXTENSA_Q6_HALVE=0 restores per-sum warp_sum epilogues in the sm_61 Q6 rows kernels (A/B switch; outputs identical).
static bool q6_halve_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_Q6_HALVE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// EXTENSA_Q6_ROWS4=0 restores the one-row-per-warp sm_61 batch kernel (A/B switch; outputs are identical).
static bool q6_rows4_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_Q6_ROWS4");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

template <int NW, int B>
__global__ void __launch_bounds__(NW * 32u)
gemv_q6_sm61_splitk_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const uint8_t* __restrict__ x_q8,
                                      const int32_t* __restrict__ x_sum16,
                                      const float* __restrict__ x_sc32,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = warp; blk < nblk; blk += NW) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    __shared__ float s_red[NW][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = sum;
    }
    __syncthreads();
    if (tid < static_cast<uint32_t>(B)) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < static_cast<uint32_t>(NW); ++w) tot += s_red[w][tid];
        y[static_cast<size_t>(tid) * rows + row] = tot * r_scales[row];
    }
}

template <int B>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_gather_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const int32_t* __restrict__ row_ids,
                                      const uint32_t* __restrict__ n_rows_dev,
                                      const uint8_t* __restrict__ x_q8,
                                      const int32_t* __restrict__ x_sum16,
                                      const float* __restrict__ x_sc32,
                                      float* __restrict__ y,
                                      uint32_t max_rows,
                                      uint32_t total_rows,
                                      uint32_t cols) {
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= n_rows) return;
    const int32_t id = row_ids[r];
    const uint32_t r_s = (id >= 0 && static_cast<uint32_t>(id) < total_rows) ? static_cast<uint32_t>(id) : 0u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r_s) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    const float sc = r_scales[r_s];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]) * sc;
        if (lane == 0u) y[static_cast<size_t>(b) * max_rows + r] = sum;
    }
}

template <int B, bool Rows4 = false>
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_dp4a_sm61_kernel(const uint8_t* __restrict__ blocks,
                                              const float* __restrict__ r_scales,
                                              const uint8_t* __restrict__ x_q8,
                                              const int32_t* __restrict__ x_sum16,
                                              const float* __restrict__ x_sc32,
                                              uint64_t* __restrict__ cta_best,
                                              uint32_t rows,
                                              uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    uint64_t w_best[B];
#pragma unroll
    for (int b = 0; b < B; ++b) w_best[b] = 0ull;
    const uint32_t row_base = blockIdx.x * 16u + warp * 4u;
    if constexpr (Rows4) {
        // The warp's 4 rows in one pass (x loaded once per 4 rows); same per-row sums and keys as below.
        if (row_base < rows) {
            const Q6Block1024Pod* row_blks[4];
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t r = (row_base + rr < rows) ? (row_base + rr) : row_base;
                row_blks[rr] = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r) * nblk * 800ull);
            }
            float acc[4][B];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
#pragma unroll
                for (int i = 0; i < B; ++i) acc[rr][i] = 0.f;
            }
            for (uint32_t blk = 0u; blk < nblk; ++blk) {
                const Q6Block1024Pod* bps[4];
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) bps[rr] = row_blks[rr] + blk;
                q6_block1024_dp4a_batch_rows<B, 4>(bps, blk * 64u, lane, xq_base, x_sum16, x_sc32, n16, nsc,
                                                   static_cast<uint32_t>(B), acc);
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t r = row_base + rr;
                if (r >= rows) break;
                const float sc = r_scales[r];
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const float sum = warp_sum(acc[rr][b]) * sc;
                    if (lane == 0u) {
                        const uint64_t key = q6_lmhead_order_key(sum, r);
                        if (key > w_best[b]) w_best[b] = key;
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t r = row_base + rr;
        if (r >= rows) break;
        const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
            blocks + static_cast<size_t>(r) * nblk * 800ull);
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                       xq_base, x_sum16, x_sc32, n16, nsc,
                                       static_cast<uint32_t>(B), acc);
        }
        const float sc = r_scales[r];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[b]) * sc;
            if (lane == 0u) {
                const uint64_t key = q6_lmhead_order_key(sum, r);
                if (key > w_best[b]) w_best[b] = key;
            }
        }
    }
    }

    __shared__ uint64_t s_best[4][B];
    if (lane == 0u) {
#pragma unroll
        for (int b = 0; b < B; ++b) s_best[warp][b] = w_best[b];
    }
    __syncthreads();
    if (tid < static_cast<uint32_t>(B)) {
        uint64_t best = s_best[0][tid];
        if (s_best[1][tid] > best) best = s_best[1][tid];
        if (s_best[2][tid] > best) best = s_best[2][tid];
        if (s_best[3][tid] > best) best = s_best[3][tid];
        cta_best[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
    }
}

// HC down extra CTA for block_inject row r in the order of qwen4_moe's hc_block_inject_bf16_batch_kernel (thread t:
// one fmaf chain over d = t, t + 128, ...; warp_sum; warp 0 then sums the 4 warp sums as warp_sum(lane < 4 ? s : 0)),
// so the MLP-path inject can run here instead of as its own launch with the same bits.
template <int B>
__device__ __forceinline__ void hc_inject_std_order_sm61(const uint16_t* __restrict__ wr,
                                                         const float* __restrict__ xn,
                                                         float* __restrict__ inject_out,
                                                         uint32_t r,
                                                         uint32_t batch,
                                                         uint32_t tid) {
    constexpr uint32_t kCols = 8192u;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;
    for (uint32_t d = tid; d < kCols; d += 128u) {
        const float w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wr + d));
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (static_cast<uint32_t>(b) < batch) acc[b] = fmaf(w, xn[static_cast<size_t>(b) * kCols + d], acc[b]);
        }
    }
    __shared__ float s_std[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        if (static_cast<uint32_t>(b) < batch) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_std[b][warp] = ws;
        }
    }
    __syncthreads();
    if (warp == 0u) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (static_cast<uint32_t>(b) < batch) {
                const float tot = warp_sum((lane < 4u) ? s_std[b][lane] : 0.0f);
                if (lane == 0u) inject_out[static_cast<size_t>(b) * 4u + r] = tot;
            }
        }
    }
}

// RPB = HC rows per block. RPB > 1 loads each activation word once for RPB rows; every row keeps the same warp
// split (warp w: Q6 blocks w and w + 4), the same per-warp dp4a/fmaf order and the same 4-warp reduction (bit-identical).
template <int B, int RPB = 1>
__global__ void __launch_bounds__(128)
hc_down_q6_dp4a_sm61_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            const uint8_t* __restrict__ x_q8,
                            const int32_t* __restrict__ x_sum16,
                            const float* __restrict__ x_sc32,
                            float* __restrict__ partial,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out,
                            uint32_t inject_std = 0u) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    constexpr uint32_t kRowBlocks = kRows / static_cast<uint32_t>(RPB);
    static_assert(kRows % static_cast<uint32_t>(RPB) == 0u);

    if (blockIdx.x >= kRowBlocks) {
        const uint32_t r = blockIdx.x - kRowBlocks;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        if (inject_std != 0u) {
            hc_inject_std_order_sm61<B>(wr, xn, inject_out, r, static_cast<uint32_t>(B), tid);
            return;
        }
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_inj[B][4];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_inj[b][warp] = ws;
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(B)) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    if constexpr (RPB > 1) {
        const uint32_t r0 = blockIdx.x * static_cast<uint32_t>(RPB);
        const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);
        float acc[RPB][B];
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int i = 0; i < B; ++i) acc[rr][i] = 0.f;
        }
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t blk = warp + half * 4u;
            const Q6Block1024Pod* bps[RPB];
#pragma unroll
            for (int rr = 0; rr < RPB; ++rr) {
                bps[rr] = reinterpret_cast<const Q6Block1024Pod*>(
                              blocks + static_cast<size_t>(r0 + static_cast<uint32_t>(rr)) * kNblk * 800ull) + blk;
            }
            q6_block1024_dp4a_batch_rows<B, RPB>(bps, blk * 64u, lane, xq_base, x_sum16, x_sc32, kCols >> 4, kCols >> 5,
                                                 static_cast<uint32_t>(B), acc);
        }
        __shared__ float s_red_r[RPB][4][B];
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float ws = warp_sum(acc[rr][b]);
                if (lane == 0u) s_red_r[rr][warp][b] = ws;
            }
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(B * RPB)) {
            const uint32_t rr = tid / static_cast<uint32_t>(B);
            const uint32_t b = tid % static_cast<uint32_t>(B);
            const uint32_t r = r0 + rr;
            const float v = (s_red_r[rr][0][b] + s_red_r[rr][1][b] + s_red_r[rr][2][b] + s_red_r[rr][3][b]) * r_scales[r] * 0.25f;
            partial[static_cast<size_t>(b) * kRows + r] = v / (1.0f + expf(-v));
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r) * kNblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);
    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t blk = warp + half * 4u;
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, kCols >> 4, kCols >> 5,
                                   static_cast<uint32_t>(B), acc);
    }

    __shared__ float s_red[4][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < static_cast<uint32_t>(B)) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * r_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

__global__ void __launch_bounds__(256, 4)
gemv_nvfp4_sm61_batch_kernel(const uint8_t* __restrict__ w_data,
                             const uint8_t* __restrict__ g_scales,
                             const float* __restrict__ r_scales,
                             const float* __restrict__ x,
                             float* __restrict__ y,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint2* w_row = ok ? reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* s_row = ok ? (g_scales + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ float s_x[8][16][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = batch * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            const uint2 u = w_row[kg];
            const float gsc = ue4m3_to_f32_fast(s_row[kg] & 0x7Fu);
            const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
            const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
            const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
            const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
            const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
            const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
            const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
            const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
            const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
            for (uint32_t b = 0; b < batch; ++b) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                acc[b] = fmaf(gsc, dot, acc[b]);
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float rsc = r_scales[row];
        for (uint32_t b = 0; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * rsc;
        }
    }
}

template <int B>
__global__ void __launch_bounds__(256, (B <= 2) ? 4 : ((B <= 4) ? 2 : 1))
gemv_nvfp4_sm61_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                      const uint8_t* __restrict__ g_gscales,
                                      const float* __restrict__ g_rscales,
                                      const uint8_t* __restrict__ u_data,
                                      const uint8_t* __restrict__ u_gscales,
                                      const float* __restrict__ u_rscales,
                                      const float* __restrict__ x,
                                      float* __restrict__ out,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint2* gw_row = ok ? reinterpret_cast<const uint2*>(g_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* gs_row = ok ? (g_gscales + static_cast<size_t>(row) * num_groups) : nullptr;
    const uint2* uw_row = ok ? reinterpret_cast<const uint2*>(u_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* us_row = ok ? (u_gscales + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ float s_x[8][16][32];
    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = static_cast<uint32_t>(B) * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            {
                const uint2 u = gw_row[kg];
                const float gsc = ue4m3_to_f32_fast(gs_row[kg] & 0x7Fu);
                const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                    g_acc[b] = fmaf(gsc, dot, g_acc[b]);
                }
            }
            {
                const uint2 u = uw_row[kg];
                const float usc = ue4m3_to_f32_fast(us_row[kg] & 0x7Fu);
                const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                    u_acc[b] = fmaf(usc, dot, u_acc[b]);
                }
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float gsc = g_rscales[row];
        const float usc = u_rscales[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[b]) * gsc;
            const float uv = warp_sum(u_acc[b]) * usc;
            if (lane == 0u) out[static_cast<size_t>(b) * rows + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

__global__ void __launch_bounds__(128)
gemv_q6_sm61_warp_batch_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    const float sc = r_scales[row];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * sc;
    }
}

template <uint32_t NW>
__global__ void __launch_bounds__(NW * 32u)
gemv_q6_sm61_splitk_batch_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = warp; blk < nblk; blk += NW) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    __shared__ float s_red[NW][8];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = sum;
    }
    __syncthreads();
    if (tid < batch) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < NW; ++w) tot += s_red[w][tid];
        y[static_cast<size_t>(tid) * rows + row] = tot * r_scales[row];
    }
}

__global__ void __launch_bounds__(128)
gemv_q6_sm61_gather_batch_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const int32_t* __restrict__ row_ids,
                                 const uint32_t* __restrict__ n_rows_dev,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 uint32_t batch,
                                 uint32_t max_rows,
                                 uint32_t total_rows,
                                 uint32_t cols) {
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= n_rows) return;

    const int32_t id = row_ids[r];
    const uint32_t r_s = (id >= 0 && static_cast<uint32_t>(id) < total_rows) ? static_cast<uint32_t>(id) : 0u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r_s) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    const float sc = r_scales[r_s];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * max_rows + r] = sum * sc;
    }
}

__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_sm61_kernel(const uint8_t* __restrict__ blocks,
                                         const float* __restrict__ r_scales,
                                         const float* __restrict__ x,
                                         uint64_t* __restrict__ cta_best,
                                         uint32_t batch,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    uint64_t w_best[8] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
    const uint32_t row_base = blockIdx.x * 16u + warp * 4u;
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t r = row_base + rr;
        if (r >= rows) break;
        const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
            blocks + static_cast<size_t>(r) * nblk * 800ull);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
        }
        const float sc = r_scales[r];
        for (uint32_t b = 0u; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) {
                const uint64_t k = q6_lmhead_order_key(sum * sc, r);
                if (k > w_best[b]) w_best[b] = k;
            }
        }
    }

    __shared__ uint64_t s_best[4][8];
    if (lane == 0u) {
        for (uint32_t b = 0u; b < batch; ++b) s_best[warp][b] = w_best[b];
    }
    __syncthreads();
    if (tid < batch) {
        uint64_t best = s_best[0][tid];
        if (s_best[1][tid] > best) best = s_best[1][tid];
        if (s_best[2][tid] > best) best = s_best[2][tid];
        if (s_best[3][tid] > best) best = s_best[3][tid];
        cta_best[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
    }
}

template <bool Rows4 = false>
__global__ void __launch_bounds__(128, 4)
gemv_q6_lmhead_topk_persistent_sm61_kernel(const uint8_t* __restrict__ blocks,
                                           const float* __restrict__ r_scales,
                                           const uint8_t* __restrict__ x_q8,
                                           const int32_t* __restrict__ x_sum16,
                                           const float* __restrict__ x_sc32,
                                           uint64_t* __restrict__ cta_topk,
                                           uint32_t batch,
                                           uint32_t top_k,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    __shared__ float s_vals[16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        if constexpr (Rows4) {
            // The warp's 4 rows in one pass (x loaded once per 4 rows); same s_vals as the per-row loop below.
            const uint32_t rbase = row0 + warp * 4u;
            if (rbase < rows) {
                const Q6Block1024Pod* row_blks[4];
#pragma unroll
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    const uint32_t r = (rbase + rr < rows) ? (rbase + rr) : rbase;
                    row_blks[rr] = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r) * nblk * 800ull);
                }
                float acc[4][8];
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[rr][i] = 0.f;
                }
                for (uint32_t blk = 0u; blk < nblk; ++blk) {
                    const Q6Block1024Pod* bps[4];
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) bps[rr] = row_blks[rr] + blk;
                    q6_block1024_dp4a_batch_rows<8, 4>(bps, blk * 64u, lane, xq_base, x_sum16, x_sc32, n16, nsc,
                                                       batch, acc);
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    if (rbase + rr >= rows) break;
                    const float sc = r_scales[rbase + rr];
                    for (uint32_t b = 0u; b < batch; ++b) {
                        const float sum = warp_sum(acc[rr][b]);
                        if (lane == 0u) s_vals[warp * 4u + rr][b] = sum * sc;
                    }
                }
            }
        } else
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t loc_r = warp * 4u + rr;
            const uint32_t r = row0 + loc_r;
            if (r < rows) {
                const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + static_cast<size_t>(r) * nblk * 800ull);
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (uint32_t blk = 0u; blk < nblk; ++blk) {
                    q6_block1024_dp4a_batch<8>(row_blks + blk, blk * 64u, lane,
                                               xq_base, x_sum16, x_sc32, n16, nsc, batch, acc);
                }
                const float sc = r_scales[r];
                for (uint32_t b = 0u; b < batch; ++b) {
                    const float sum = warp_sum(acc[b]);
                    if (lane == 0u) s_vals[loc_r][b] = sum * sc;
                }
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t r0 = row0 + g;
            const uint32_t r1 = row0 + g + 8u;
            const bool r0_ok = (r0 < rows);
            const bool r1_ok = (r1 < rows);
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    k00 = q6_lmhead_order_key(s_vals[g][col0], r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    k01 = q6_lmhead_order_key(s_vals[g][col1], r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    k10 = q6_lmhead_order_key(s_vals[g + 8u][col0], r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    k11 = q6_lmhead_order_key(s_vals[g + 8u][col1], r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128)
hc_down_q6_sm61_kernel(const uint8_t* __restrict__ blocks,
                       const float* __restrict__ r_scales,
                       const float* __restrict__ xn,
                       float* __restrict__ partial,
                       uint32_t batch,
                       const uint16_t* __restrict__ block_inject_bf16,
                       float* __restrict__ inject_out,
                       uint32_t inject_std = 0u) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x >= kRows) {
        const uint32_t r = blockIdx.x - kRows;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        if (inject_std != 0u) {
            hc_inject_std_order_sm61<8>(wr, xn, inject_out, r, batch, tid);
            return;
        }
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r) * kNblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(xn);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q6_block1024_warp_accum_batch(row_blks + warp, x4, kCols >> 2, warp, batch, lane, acc);
    q6_block1024_warp_accum_batch(row_blks + warp + 4u, x4, kCols >> 2, warp + 4u, batch, lane, acc);

    __shared__ float s_red[4][8];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < batch) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * r_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public sm_61 APIs (declared in include/extensa/ops/gemv.hpp)
// ---------------------------------------------------------------------------

bool sm61_q8_prequant_target(uint32_t rows, uint32_t cols, uint8_t*& x_q8, float*& x_sc, std::string& err) {
    x_q8 = nullptr;
    x_sc = nullptr;
    if (!detail::sm61_device() || rows == 0u || rows > 8u || (cols & 63u) != 0u || cols > kSm61Q8MaxCols) return false;
    int32_t* xsum16 = nullptr;
    return sm61_q8_scratch(x_q8, xsum16, x_sc, err);
}

void sm61_q8_prequant_mark(const float* x, uint32_t rows, uint32_t cols, uint32_t fmt) {
    g_preq_x = x;
    g_preq_rows = rows;
    g_preq_cols = cols;
    g_preq_fmt = fmt;
}

bool sm61_q8q6_prequant_target(uint32_t rows, uint32_t cols, uint8_t*& x_q8, int32_t*& x_sum16, float*& x_sc,
                               std::string& err) {
    x_q8 = nullptr;
    x_sum16 = nullptr;
    x_sc = nullptr;
    if (!detail::sm61_device() || rows == 0u || rows > 8u || (cols & 1023u) != 0u || cols > kSm61Q8MaxCols) return false;
    return sm61_q8_scratch(x_q8, x_sum16, x_sc, err);
}

bool debug_exact_check_enabled() { return exact_check_on() && g_dbg_pool != nullptr; }

void* debug_pool_alloc(size_t bytes) {
    if (g_dbg_pool == nullptr) return nullptr;
    const size_t b = (bytes + 255u) & ~static_cast<size_t>(255u);
    if (g_dbg_pool_used + b > kDbgPoolBytes) return nullptr;
    void* p = g_dbg_pool + g_dbg_pool_used;
    g_dbg_pool_used += b;
    return p;
}

void debug_cmp_words(const void* a, const void* b, uint32_t n_words, void* stream) {
    if (g_dbg_cnt == nullptr || n_words == 0u) return;
    dbg_cmp_words_kernel<<<(n_words + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), n_words, g_dbg_cnt);
}

bool debug_cmp_report(unsigned long long& words, unsigned long long& diffs) {
    words = diffs = 0ull;
    if (g_dbg_cnt == nullptr) return false;
    unsigned long long h[2]{};
    if (cudaMemcpy(h, g_dbg_cnt, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    words = h[0];
    diffs = h[1];
    return true;
}

namespace detail {
static bool q6_small_rows1_enabled();
}  // namespace detail

bool router_q6_top8_plan_sm61(const Q6Matrix& w,
                              const float* x_dev,
                              float* logits_dev,
                              uint32_t batch,
                              int32_t* ids_dev,
                              float* weights_dev,
                              const int32_t* layer_expert_to_slot_dev,
                              const uint8_t* cache_base,
                              uint64_t slot_bytes,
                              const uint8_t** out_unique_slots_dev,
                              uint32_t* out_unique_off_dev,
                              uint32_t* out_unique_cnt_dev,
                              uint32_t* out_pair_tok_dev,
                              float* out_pair_w_dev,
                              uint32_t* out_num_unique_hits_dev,
                              bool pack_weights_after_ids,
                              void* packed_mirror_dev,
                              void* stream,
                              std::string& err,
                              bool& handled) {
    handled = false;
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_ROUTER_FUSE");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    // Same dispatch conditions as gemv_q6_batch_sm61's one-row-per-warp router path.
    if (!on || !detail::sm61_device() || w.blocks == nullptr || w.rows != 256u || batch < 2u || batch > 8u ||
        (w.cols & 1023u) != 0u || w.cols > kSm61Q8MaxCols || (w.cols >> 10) < 1u || !q6_rows4_enabled() ||
        !q6_small_rows1_enabled()) {
        return true;
    }
    if (packed_mirror_dev != nullptr && !pack_weights_after_ids) return true;
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    if (!sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) return true;
    handled = true;
    auto cs = static_cast<cudaStream_t>(stream);
    quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, batch), 32u, 0, cs>>>(x_dev, xq8, xsum16, xsc32, w.cols);
    RouterPlanArgs a{};
    a.ids = ids_dev;
    a.weights = weights_dev;
    a.layer_expert_to_slot = layer_expert_to_slot_dev;
    a.cache_base = cache_base;
    a.slot_bytes = slot_bytes;
    a.out_unique_slots = out_unique_slots_dev;
    a.out_unique_off = out_unique_off_dev;
    a.out_unique_cnt = out_unique_cnt_dev;
    a.out_pair_tok = out_pair_tok_dev;
    a.out_pair_w = out_pair_w_dev;
    a.out_num_unique_hits = out_num_unique_hits_dev;
    a.packed_mirror = static_cast<uint32_t*>(packed_mirror_dev);
    a.batch = batch;
    a.pack_weights_after_ids = pack_weights_after_ids;
    const bool halve = q6_halve_enabled();
    auto run = [&](auto Bc) {
        constexpr int BT = decltype(Bc)::value;
        if (halve) {
            router_q6_top8_plan_sm61_kernel<BT, true><<<32u, 256u, 0, cs>>>(w.blocks, w.row_scales, xq8, xsum16, xsc32,
                                                                            logits_dev, w.cols, a);
        } else {
            router_q6_top8_plan_sm61_kernel<BT, false><<<32u, 256u, 0, cs>>>(w.blocks, w.row_scales, xq8, xsum16, xsc32,
                                                                             logits_dev, w.cols, a);
        }
    };
    switch (batch) {
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        default: run(std::integral_constant<int, 8>{}); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("router_q6_top8_plan_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool ensure_sm61_q8_scratch(std::string& err) {
    if (!detail::sm61_device()) return true;
    if (g_sm61_q8_scratch_base != nullptr) return true;
    const cudaError_t ce = cudaMalloc(&g_sm61_q8_scratch_base, 160ull * 1024ull);
    if (ce != cudaSuccess) {
        g_sm61_q8_scratch_base = nullptr;
        err = std::string("sm61 q8 scratch alloc: ") + cudaGetErrorString(ce);
        return false;
    }
    if (exact_check_on() && g_dbg_pool == nullptr) {
        if (cudaMalloc(&g_dbg_pool, kDbgPoolBytes) == cudaSuccess &&
            cudaMalloc(&g_dbg_cnt, 2 * sizeof(unsigned long long)) == cudaSuccess) {
            (void) cudaMemset(g_dbg_cnt, 0, 2 * sizeof(unsigned long long));
            std::fprintf(stderr, "[extensa] EXTENSA_EXACT_CHECK=1: old-vs-new compare of replaced kernels is on\n");
        } else {
            g_dbg_pool = nullptr;
            g_dbg_cnt = nullptr;
        }
    }
    return true;
}

void reset_sm61_q8_scratch_state(bool free_device_mem) {
    if (free_device_mem && g_sm61_q8_scratch_base != nullptr) {
        (void) cudaFree(g_sm61_q8_scratch_base);
    }
    g_sm61_q8_scratch_base = nullptr;
}

bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    int32_t* d = nullptr;
    if (cudaMalloc(&d, 32 * sizeof(int32_t)) != cudaSuccess) {
        err = "fp4_i8_lut_sm61_check: device alloc failed";
        return false;
    }
    fp4_i8_lut_check_kernel<<<1, 16u, 0, cs>>>(d);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(host_out32, d, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d);
    if (e != cudaSuccess) {
        err = std::string("fp4_i8_lut_sm61_check: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
                                    float* out_dev,
                                    uint32_t batch,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    void* stream,
                                    std::string& err,
                                    bool zero_out,
                                    bool x_q8_ready,
                                    const uint32_t* num_unique_dev,
                                    float gate_softcap,
                                    float up_softcap,
                                    unsigned long long* det_acc) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    // Zero the output inside the quantize kernel when it runs (same batch x hidden grid), else memset.
    const bool fuse_zero = zero_out && !x_q8_ready && num_unique != 0 && batch != 0 && (hidden_size & 31u) == 0 &&
                           out_dev != x_dev && moe_zero_fuse_enabled();
    if (zero_out && !fuse_zero) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_q8 memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped_q8 requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    if (fuse_zero) {
        quantize_mixed_q8_per32_zero_sm61_kernel<<<dim3(hidden_size >> 5, batch), 32u, 0, cs>>>(
            x_dev, x_q8_scratch, x_sc_scratch, hidden_size, out_dev);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("quantize_mixed_q8_per32_zero_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
    } else if (!x_q8_ready) {
        quantize_mixed_q8_per32_sm61_kernel<<<dim3(hidden_size >> 5, batch), 32u, 0, cs>>>(
            x_dev, x_q8_scratch, x_sc_scratch, hidden_size);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("quantize_mixed_q8_per32_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (batch <= 8u && hidden_size == 2048u && inter_size == 512u && moe_pf_enabled()) {
        // Verify/decode shapes: register-prefetch kernels (bit-identical per (row, token), see the kernels).
        // Bench (GTX 1070, CUDA graph, realistic verify routing): gate_up W2/4/8 91/146/220 -> 73/109/185 us,
        // down 77/124/233 -> 46/70/117 us.
        if (has_softcap) {
            nvfp4_grouped_gate_up_q8_pf_sm61_kernel<true, 4u, 2u, 2u><<<dim3(inter_size / 16u, num_unique), 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, x_q8_scratch, x_sc_scratch,
                inter_q8, inter_sc, inter_size, gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                num_unique_dev, gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_q8_pf_sm61_kernel<false, 4u, 2u, 2u><<<dim3(inter_size / 16u, num_unique), 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, x_q8_scratch, x_sc_scratch,
                inter_q8, inter_sc, inter_size, gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                num_unique_dev, gate_softcap, up_softcap);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up_q8_pf_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        // Halving reduction: cold bench B1/4/8 34/75/122 -> 27/57/89 us, bit-identical.
        if (moe_dn_halve_enabled()) {
            nvfp4_grouped_down_q8_pf_sm61_kernel<8u, 1u, 4u, true><<<dim3(hidden_size / 64u, num_unique), 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev, inter_q8, inter_sc, out_dev,
                hidden_size, down_data_off, down_scale_off, meta_off, num_unique_dev, det_acc);
        } else {
            nvfp4_grouped_down_q8_pf_sm61_kernel<8u, 1u, 4u><<<dim3(hidden_size / 64u, num_unique), 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev, inter_q8, inter_sc, out_dev,
                hidden_size, down_data_off, down_scale_off, meta_off, num_unique_dev, det_acc);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_q8_pf_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    const dim3 grid_gu(inter_size / 16u, num_unique);
    // Decode (batch <= 8): TC_MAX=8 halves acc registers (higher occupancy); prefill keeps 16.
    // ShiftLoad=true when hidden % 512 == 0 (every gate_up g-tile is a full 32 groups):
    // shift/mask instead of runtime div/mod in the smem-load loops; bit-identical, +12% (GTX 1070 kernel bench).
    const bool gu_shift = (hidden_size % 512u) == 0u;
    // Prefill only: verify windows (batch 9..16, 1-4 tokens per expert) run the halving kernels ~10% slower
    // (GTX 1070 bench: gate_up x0.90 at 1-4 tokens per expert, break-even ~5, x1.2 from 64), so they keep the old ones.
    const bool pf_halve = batch >= 64u && moe_pf_halve_enabled();
#define SM61_LAUNCH_GATE_UP_H(SOFT, TC, SL, H)                                                       \
    nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel<SOFT, TC, SL, H><<<grid_gu, 256u, 0, cs>>>(            \
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,                               \
        x_q8_scratch, x_sc_scratch, inter_q8, inter_sc, hidden_size, inter_size,                     \
        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,           \
        gate_softcap, up_softcap)
#define SM61_LAUNCH_GATE_UP(SOFT, TC, SL)                                                            \
    do { if (TC == 16u && pf_halve) { SM61_LAUNCH_GATE_UP_H(SOFT, 16u, SL, true); }                    \
         else { SM61_LAUNCH_GATE_UP_H(SOFT, TC, SL, false); } } while (0)
    if (gu_shift) {
        if (has_softcap) {
            if (batch <= 8u) { SM61_LAUNCH_GATE_UP(true, 8u, true); }
            else { SM61_LAUNCH_GATE_UP(true, 16u, true); }
        } else {
            if (batch <= 8u) { SM61_LAUNCH_GATE_UP(false, 8u, true); }
            else { SM61_LAUNCH_GATE_UP(false, 16u, true); }
        }
    } else {
        if (has_softcap) {
            if (batch <= 8u) { SM61_LAUNCH_GATE_UP(true, 8u, false); }
            else { SM61_LAUNCH_GATE_UP(true, 16u, false); }
        } else {
            if (batch <= 8u) { SM61_LAUNCH_GATE_UP(false, 8u, false); }
            else { SM61_LAUNCH_GATE_UP(false, 16u, false); }
        }
    }
#undef SM61_LAUNCH_GATE_UP
#undef SM61_LAUNCH_GATE_UP_H
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_gate_up_q8_dp4a_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d(hidden_size / 16u, num_unique);
    // batch > 8 is the prefill regime (see the gate_up comment): 32-token sub-batches with
    // __launch_bounds__(256,1) (+29% on down at the 16K wave shape, GTX 1070 kernel bench) when inter % 512 == 0
    // enables the shift/mask loads; decode (batch <= 8) and odd shapes keep the original kernels.
    const bool dn_shift = (inter_size % 512u) == 0u;
#define SM61_LAUNCH_DOWN(SL, TC, MB)                                                                \
    nvfp4_grouped_down_q8_dp4a_sm61_kernel<SL, TC, MB><<<grid_d, 256u, 0, cs>>>(                    \
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,                 \
        inter_q8, inter_sc, out_dev, hidden_size, inter_size,                                       \
        down_data_off, down_scale_off, meta_off, num_unique_dev, det_acc)
    if (batch <= 8u) {
        // Decode down TC_MAX 8->2. Real 16K decode shape is num_unique~11, cnt 1-4 (avg ~2.5,
        // logged with a temporary shape trace); TC=8 over-allocates acc regs/smem for 1-4 tokens. A
        // standalone kernel bench on a GTX 1070 showed TC=2 beats TC=8 at EVERY shape (down -4..-17%,
        // bit-identical out=0) and is the robust winner; per-token math order unchanged.
        if (dn_shift) { SM61_LAUNCH_DOWN(true, 2u, 2); }
        else { SM61_LAUNCH_DOWN(false, 2u, 2); }
    } else if (dn_shift && pf_halve) {
        nvfp4_grouped_down_q8_dp4a_sm61_kernel<true, 32u, 1u, true><<<grid_d, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_q8, inter_sc, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev, det_acc);
    } else if (dn_shift) {
        SM61_LAUNCH_DOWN(true, 32u, 1);
    } else {
        SM61_LAUNCH_DOWN(false, 16u, 2);
    }
#undef SM61_LAUNCH_DOWN
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_down_q8_dp4a_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool moe_det_flush(unsigned long long* acc, float* out, uint32_t n, void* stream, std::string& err) {
    if (n == 0u) return true;
    moe_det_flush_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(acc, out, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("moe_det_flush launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Internal detail:: sm_61 dispatch implementations
// ---------------------------------------------------------------------------
namespace detail {

bool sm61_device() {
    static const bool is_sm61 = [] {
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            return false;
        }
        return p.major < 7;
    }();
    return is_sm61;
}

bool hc_read_fused_fp8_batch_sm61(const Fp8Matrix& down,
                                  const Fp8Matrix& up,
                                  const float* xn_dev,
                                  float* partial_dev,
                                  float* mixed_dev,
                                  uint32_t batch,
                                  cudaStream_t cs,
                                  std::string& err,
                                  const uint16_t* block_inject_bf16,
                                  float* inject_out_dev) {
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 260u : 256u;
    hc_down_fp8_sm61_kernel<<<grid_down, 128u, 0, cs>>>(
        down.data, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_fp8_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    launch_hc_up_mix_sm61(up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch, cs);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_mix_fp8_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool shared_expert_fused_fp8_batch_sm61(const Fp8Matrix& gate_w,
                                        const Fp8Matrix& up_w,
                                        const Fp8Matrix& down_w,
                                        const uint16_t* expert_gate_bf16,
                                        const float* x_dev,
                                        uint16_t* x_f16_dev,
                                        uint16_t* inter_f16_dev,
                                        float* out_dev,
                                        float* gate_scalar_dev,
                                        uint32_t batch,
                                        cudaStream_t cs,
                                        std::string& err) {
    const uint32_t total_x = batch * gate_w.cols;
    const uint32_t n_gu_blocks = (gate_w.rows + 7u) / 8u;
    const uint32_t n_dn_blocks = (down_w.rows + 7u) / 8u;
    const bool use_f32_inter = (2u * gate_w.rows <= gate_w.cols);
    auto launch_gu = [&](auto Bc, float* f32_out) {
        constexpr int BT = decltype(Bc)::value;
        shared_gate_up_swiglu_gate_fp8_sm61_kernel<BT><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
            gate_w.data, gate_w.row_scales, up_w.data, up_w.row_scales, expert_gate_bf16,
            x_dev, inter_f16_dev, f32_out, gate_scalar_dev, gate_w.rows, gate_w.cols, n_gu_blocks);
    };
    if (use_f32_inter) {
        auto* inter_f32 = reinterpret_cast<float*>(x_f16_dev);
        switch (batch) {
            case 1: launch_gu(std::integral_constant<int, 1>{}, inter_f32); break;
            case 2: launch_gu(std::integral_constant<int, 2>{}, inter_f32); break;
            case 3: launch_gu(std::integral_constant<int, 3>{}, inter_f32); break;
            case 4: launch_gu(std::integral_constant<int, 4>{}, inter_f32); break;
            case 5: launch_gu(std::integral_constant<int, 5>{}, inter_f32); break;
            case 6: launch_gu(std::integral_constant<int, 6>{}, inter_f32); break;
            case 7: launch_gu(std::integral_constant<int, 7>{}, inter_f32); break;
            default: launch_gu(std::integral_constant<int, 8>{}, inter_f32); break;
        }
        gemv_fp8_staged_sm61_kernel<true><<<n_dn_blocks, 256u, 0, cs>>>(
            down_w.data, down_w.row_scales, inter_f32, nullptr, out_dev, batch, down_w.rows, down_w.cols);
        launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
    } else {
        launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
        switch (batch) {
            case 1: launch_gu(std::integral_constant<int, 1>{}, static_cast<float*>(nullptr)); break;
            case 2: launch_gu(std::integral_constant<int, 2>{}, static_cast<float*>(nullptr)); break;
            case 3: launch_gu(std::integral_constant<int, 3>{}, static_cast<float*>(nullptr)); break;
            case 4: launch_gu(std::integral_constant<int, 4>{}, static_cast<float*>(nullptr)); break;
            case 5: launch_gu(std::integral_constant<int, 5>{}, static_cast<float*>(nullptr)); break;
            case 6: launch_gu(std::integral_constant<int, 6>{}, static_cast<float*>(nullptr)); break;
            case 7: launch_gu(std::integral_constant<int, 7>{}, static_cast<float*>(nullptr)); break;
            default: launch_gu(std::integral_constant<int, 8>{}, static_cast<float*>(nullptr)); break;
        }
        gemv_fp8_staged_sm61_kernel<false><<<n_dn_blocks, 256u, 0, cs>>>(
            down_w.data, down_w.row_scales, nullptr, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("shared_expert_fused_fp8_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool shared_expert_fused_mxfp8_batch_sm61(const MxFp8Matrix& gate_w,
                                          const MxFp8Matrix& up_w,
                                          const MxFp8Matrix& down_w,
                                          const uint16_t* expert_gate_bf16,
                                          const float* x_dev,
                                          uint16_t* x_f16_dev,
                                          uint16_t* inter_f16_dev,
                                          float* out_dev,
                                          float* gate_scalar_dev,
                                          uint32_t batch,
                                          cudaStream_t cs,
                                          std::string& err) {
    const uint32_t n_gu_blocks = (gate_w.rows + 7u) / 8u;
    const uint32_t n_dn_blocks = (down_w.rows + 7u) / 8u;
    const bool use_f32_inter = (2u * gate_w.rows <= gate_w.cols);
    // Verify windows only: B=1 decode keeps the old kernels (no measured gain there).
    const bool use_pf = shx_enabled() && (gate_w.cols % 512u) == 0u && (gate_w.rows % 8u) == 0u &&
                        down_w.cols == 512u && (down_w.rows % 32u) == 0u;
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        uint16_t* xf16_b = x_f16_dev + static_cast<size_t>(off) * gate_w.cols;
        uint16_t* if16_b = inter_f16_dev + static_cast<size_t>(off) * gate_w.rows;
        float* ob = out_dev + static_cast<size_t>(off) * down_w.rows;
        float* gb = gate_scalar_dev + off;
        const uint32_t slice_x = b * gate_w.cols;

        auto launch_gu = [&](auto Bc, float* f32_out) {
            constexpr int BT = decltype(Bc)::value;
            shared_gate_up_swiglu_gate_mxfp8_sm61_kernel<BT><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
                gate_w.data, gate_w.scales, up_w.data, up_w.scales, expert_gate_bf16,
                xb, if16_b, f32_out, gb, gate_w.rows, gate_w.cols, n_gu_blocks);
        };
        if (use_f32_inter && use_pf && b >= 2u) {
            auto* inter_f32 = reinterpret_cast<float*>(xf16_b);
            switch (b) {
                case 2: launch_shared_expert_mxfp8_pf_sm61<2>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                case 3: launch_shared_expert_mxfp8_pf_sm61<3>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                case 4: launch_shared_expert_mxfp8_pf_sm61<4>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                case 5: launch_shared_expert_mxfp8_pf_sm61<5>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                case 6: launch_shared_expert_mxfp8_pf_sm61<6>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                case 7: launch_shared_expert_mxfp8_pf_sm61<7>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
                default: launch_shared_expert_mxfp8_pf_sm61<8>(gate_w, up_w, down_w, expert_gate_bf16, xb, inter_f32, ob, gb, cs); break;
            }
            launch_f32_to_f16_vec(xb, xf16_b, slice_x, cs);
        } else if (use_f32_inter) {
            auto* inter_f32 = reinterpret_cast<float*>(xf16_b);
            switch (b) {
                case 1: launch_gu(std::integral_constant<int, 1>{}, inter_f32); break;
                case 2: launch_gu(std::integral_constant<int, 2>{}, inter_f32); break;
                case 3: launch_gu(std::integral_constant<int, 3>{}, inter_f32); break;
                case 4: launch_gu(std::integral_constant<int, 4>{}, inter_f32); break;
                case 5: launch_gu(std::integral_constant<int, 5>{}, inter_f32); break;
                case 6: launch_gu(std::integral_constant<int, 6>{}, inter_f32); break;
                case 7: launch_gu(std::integral_constant<int, 7>{}, inter_f32); break;
                default: launch_gu(std::integral_constant<int, 8>{}, inter_f32); break;
            }
            gemv_mxfp8_staged_sm61_kernel<true><<<n_dn_blocks, 256u, 0, cs>>>(
                down_w.data, down_w.scales, inter_f32, nullptr, ob, b, down_w.rows, down_w.cols);
            launch_f32_to_f16_vec(xb, xf16_b, slice_x, cs);
        } else {
            launch_f32_to_f16_vec(xb, xf16_b, slice_x, cs);
            switch (b) {
                case 1: launch_gu(std::integral_constant<int, 1>{}, static_cast<float*>(nullptr)); break;
                case 2: launch_gu(std::integral_constant<int, 2>{}, static_cast<float*>(nullptr)); break;
                case 3: launch_gu(std::integral_constant<int, 3>{}, static_cast<float*>(nullptr)); break;
                case 4: launch_gu(std::integral_constant<int, 4>{}, static_cast<float*>(nullptr)); break;
                case 5: launch_gu(std::integral_constant<int, 5>{}, static_cast<float*>(nullptr)); break;
                case 6: launch_gu(std::integral_constant<int, 6>{}, static_cast<float*>(nullptr)); break;
                case 7: launch_gu(std::integral_constant<int, 7>{}, static_cast<float*>(nullptr)); break;
                default: launch_gu(std::integral_constant<int, 8>{}, static_cast<float*>(nullptr)); break;
            }
            gemv_mxfp8_staged_sm61_kernel<false><<<n_dn_blocks, 256u, 0, cs>>>(
                down_w.data, down_w.scales, nullptr, if16_b, ob, b, down_w.rows, down_w.cols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("shared_expert_fused_mxfp8_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nvfp4_experts_batch_grouped_f16_sm61(const uint8_t* const* unique_slots_dev,
                                          const uint32_t* unique_off_dev,
                                          const uint32_t* unique_cnt_dev,
                                          uint32_t num_unique,
                                          const uint32_t* pair_tok_dev,
                                          const float* pair_w_dev,
                                          const float* x_dev,
                                          float* inter_dev,
                                          float* out_dev,
                                          uint32_t batch,
                                          uint32_t hidden_size,
                                          uint32_t inter_size,
                                          uint64_t gate_data_off,
                                          uint64_t gate_scale_off,
                                          uint64_t up_data_off,
                                          uint64_t up_scale_off,
                                          uint64_t down_data_off,
                                          uint64_t down_scale_off,
                                          uint64_t meta_off,
                                          cudaStream_t cs,
                                          std::string& err,
                                          uint16_t* x_f16_dev,
                                          bool x_f16_ready,
                                          const uint32_t* num_unique_dev,
                                          bool has_softcap,
                                          float gate_softcap,
                                          float up_softcap) {
    if (!x_f16_ready) {
        const uint32_t total_x = batch * hidden_size;
        launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
    }
    auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
    const dim3 grid_gu_61((inter_size + 7u) / 8u, num_unique);
    const dim3 grid_d_61((hidden_size + 15u) / 16u, num_unique);
    if (has_softcap) {
        nvfp4_grouped_gate_up_f16_sm61_kernel<true><<<grid_gu_61, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_f16_dev, inter_f16, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
            gate_softcap, up_softcap);
    } else {
        nvfp4_grouped_gate_up_f16_sm61_kernel<false><<<grid_gu_61, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_f16_dev, inter_f16, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
            0.0f, 0.0f);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_gate_up_f16_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    nvfp4_grouped_down_accum_f16_sm61_kernel<<<grid_d_61, 256u, 0, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
        inter_f16, out_dev, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off, num_unique_dev);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_down_accum_f16_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Rows per warp for the sm_61 batched NVFP4 GEMVs (1 = the 1-row kernels). EXTENSA_NVFP4_ROWS=0 forces 1;
// EXTENSA_NVFP4_ROWS_R=1/2/4 forces a value (bench/A-B only).
static uint32_t nvfp4_rows_pick(uint32_t rows, uint32_t batch, bool gate_up) {
    if (!nvfp4_rows_enabled() || batch < 2u) return 1u;
    static const int forced = [] {
        const char* env = std::getenv("EXTENSA_NVFP4_ROWS_R");
        return (env != nullptr && env[0] != '\0') ? std::atoi(env) : 0;
    }();
    if (forced == 1 || forced == 2 || forced == 4) return static_cast<uint32_t>(forced);
    // GTX 1070 cold bench (DFlash2 shapes 256..6144 x 2048..10240): R = 4 fastest except at the batches below.
    if (rows < 256u) return 1u;
    if (gate_up) return (batch == 3u || batch == 5u || batch == 6u) ? 4u : 2u;
    return (batch == 2u || batch == 6u) ? 2u : 4u;
}

template <int B>
static void launch_nvfp4_rows_sm61(uint32_t R, const Nvfp4Matrix& w, const uint8_t* xq8, const float* xsc32, float* yb,
                                   cudaStream_t cs) {
    if (R == 4u) {
        gemv_nvfp4_sm61_rows_batch_dp4a_kernel<B, 4><<<(w.rows + 15u) / 16u, 128u, 0, cs>>>(
            w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols);
    } else if (R == 2u) {
        gemv_nvfp4_sm61_rows_batch_dp4a_kernel<B, 2><<<(w.rows + 7u) / 8u, 128u, 0, cs>>>(
            w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols);
    } else {
        gemv_nvfp4_sm61_batch_dp4a_kernel<B><<<(w.rows + 3u) / 4u, 128u, 0, cs>>>(
            w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols);
    }
}

template <int B>
static void launch_nvfp4_gate_up_rows_sm61(uint32_t R, const Nvfp4Matrix& gw, const Nvfp4Matrix& uw, const uint8_t* xq8,
                                           const float* xsc32, float* ob, cudaStream_t cs) {
    if (R == 4u) {
        gemv_nvfp4_sm61_rows_gate_up_swiglu_dp4a_kernel<B, 4><<<(gw.rows + 15u) / 16u, 128u, 0, cs>>>(
            gw.data, gw.group_scales, gw.row_scales, uw.data, uw.group_scales, uw.row_scales,
            xq8, xsc32, ob, gw.rows, gw.cols);
    } else if (R == 2u) {
        gemv_nvfp4_sm61_rows_gate_up_swiglu_dp4a_kernel<B, 2><<<(gw.rows + 7u) / 8u, 128u, 0, cs>>>(
            gw.data, gw.group_scales, gw.row_scales, uw.data, uw.group_scales, uw.row_scales,
            xq8, xsc32, ob, gw.rows, gw.cols);
    } else {
        gemv_nvfp4_sm61_gate_up_swiglu_dp4a_kernel<B><<<(gw.rows + 3u) / 4u, 128u, 0, cs>>>(
            gw.data, gw.group_scales, gw.row_scales, uw.data, uw.group_scales, uw.row_scales,
            xq8, xsc32, ob, gw.rows, gw.cols);
    }
}

bool gemv_nvfp4_batch_sm61(const Nvfp4Matrix& w,
                           const float* x_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        const bool preq = take_prequant(xb, b, w.cols);
        if ((w.cols & 31u) == 0u && w.cols <= kSm61Q8MaxCols &&
            sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            sm61_quantize_x(preq, xb, xq8, xsc32, w.cols, b, cs);
            const uint32_t grid = (w.rows + 3u) / 4u;
            const uint32_t R = nvfp4_rows_pick(w.rows, b, false);
            switch (b) {
                case 1: gemv_nvfp4_sm61_batch_dp4a_kernel<1><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 2: launch_nvfp4_rows_sm61<2>(R, w, xq8, xsc32, yb, cs); break;
                case 3: launch_nvfp4_rows_sm61<3>(R, w, xq8, xsc32, yb, cs); break;
                case 4: launch_nvfp4_rows_sm61<4>(R, w, xq8, xsc32, yb, cs); break;
                case 5: launch_nvfp4_rows_sm61<5>(R, w, xq8, xsc32, yb, cs); break;
                case 6: launch_nvfp4_rows_sm61<6>(R, w, xq8, xsc32, yb, cs); break;
                case 7: launch_nvfp4_rows_sm61<7>(R, w, xq8, xsc32, yb, cs); break;
                default: launch_nvfp4_rows_sm61<8>(R, w, xq8, xsc32, yb, cs); break;
            }
        } else if (b == 1u) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else {
            const uint32_t grid = (w.rows + 7u) / 8u;
            gemv_nvfp4_sm61_batch_kernel<<<grid, 256u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Up to 6 NVFP4 matrices of the same activations (2 <= batch <= 8, rows >= 256 each): x is quantized once and all
// matrices run in one launch of the R-rows-per-warp kernel (bit-identical to gemv_nvfp4_batch_sm61 per matrix).
// Sets handled = false (and does nothing) when the shapes, the batch or the switches do not allow it.
// EXTENSA_NVFP4_MULTI=0 disables it.
bool gemv_nvfp4_multi_batch_sm61(const Nvfp4Matrix* const* ws,
                                 float* const* ys,
                                 uint32_t n,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* stream,
                                 std::string& err,
                                 bool& handled) {
    handled = false;
    static const bool multi_on = [] {
        const char* env = std::getenv("EXTENSA_NVFP4_MULTI");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    if (!multi_on || n == 0u || n > 6u || batch < 2u || batch > 8u) return true;
    const uint32_t cols = ws[0]->cols;
    if ((cols & 63u) != 0u || cols > kSm61Q8MaxCols) return true;
    uint32_t min_rows = ws[0]->rows;
    for (uint32_t m = 0; m < n; ++m) {
        if (ws[m]->cols != cols || ws[m]->data == nullptr) return true;
        if (ws[m]->rows < min_rows) min_rows = ws[m]->rows;
    }
    const uint32_t R = nvfp4_rows_pick(min_rows, batch, false);
    if (R == 1u) return true;
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    const bool preq_note = (x_dev == g_preq_x && batch == g_preq_rows && cols == g_preq_cols && g_preq_fmt == 0u);
    if (!sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) return true;
    const bool preq = preq_note;
    auto cs = static_cast<cudaStream_t>(stream);
    Nvfp4MultiArgs a{};
    const uint32_t rows_per_cta = 4u * R;
    uint32_t grid = 0u;
    for (uint32_t m = 0; m < n; ++m) {
        a.data[m] = ws[m]->data;
        a.gscales[m] = ws[m]->group_scales;
        a.rscales[m] = ws[m]->row_scales;
        a.y[m] = ys[m];
        a.rows[m] = ws[m]->rows;
        a.start[m] = grid;
        grid += (ws[m]->rows + rows_per_cta - 1u) / rows_per_cta;
    }
    a.start[n] = grid;
    a.n = n;
    handled = true;
    sm61_quantize_x(preq, x_dev, xq8, xsc32, cols, batch, cs);
    auto run = [&](auto Bc) {
        constexpr int BT = decltype(Bc)::value;
        if (R == 4u) {
            gemv_nvfp4_sm61_multi_rows_batch_dp4a_kernel<BT, 4><<<grid, 128u, 0, cs>>>(a, xq8, xsc32, cols);
        } else {
            gemv_nvfp4_sm61_multi_rows_batch_dp4a_kernel<BT, 2><<<grid, 128u, 0, cs>>>(a, xq8, xsc32, cols);
        }
    };
    switch (batch) {
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        default: run(std::integral_constant<int, 8>{}); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4_multi_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch_sm61(const Nvfp4Matrix& gate_w,
                                          const Nvfp4Matrix& up_w,
                                          const float* x_dev,
                                          float* out_dev,
                                          uint32_t batch,
                                          cudaStream_t cs,
                                          std::string& err) {
    const uint32_t grid_f32 = (gate_w.rows + 7u) / 8u;
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        const bool preq = take_prequant(xb, b, gate_w.cols);
        if ((gate_w.cols & 31u) == 0u && gate_w.cols <= kSm61Q8MaxCols &&
            sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            sm61_quantize_x(preq, xb, xq8, xsc32, gate_w.cols, b, cs);
            const uint32_t R = nvfp4_rows_pick(gate_w.rows, b, true);
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                launch_nvfp4_gate_up_rows_sm61<BT>(BT >= 2 ? R : 1u, gate_w, up_w, xq8, xsc32, ob, cs);
            };
            switch (b) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else {
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                gemv_nvfp4_sm61_gate_up_swiglu_kernel<BT><<<grid_f32, 256u, 0, cs>>>(
                    gate_w.data, gate_w.group_scales, gate_w.row_scales,
                    up_w.data, up_w.group_scales, up_w.row_scales,
                    xb, ob, gate_w.rows, gate_w.cols);
            };
            switch (b) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4_gate_up_swiglu_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// EXTENSA_Q6_SMALL_R1=0 keeps 4 rows per warp for Q6 matrices of <= 512 rows (A/B switch; outputs are identical).
static bool q6_small_rows1_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_Q6_SMALL_R1");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

bool gemv_q6_batch_sm61(const Q6Matrix& w,
                        const float* x_dev,
                        float* y_dev,
                        uint32_t batch,
                        void* stream,
                        std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1u) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else {
            uint8_t* xq8 = nullptr;
            int32_t* xsum16 = nullptr;
            float* xsc32 = nullptr;
            std::string scratch_err;
            // A producer (EXTENSA_GDN_Q8_FUSE: the GDN norm-gate kernel) may already have written x's Q6-GEMV int8 form.
            const bool preq = (off == 0u && b == batch) && take_prequant(xb, b, w.cols, 1u);
            if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
                if (!preq) {
                    quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(xb, xq8, xsum16, xsc32, w.cols);
                } else if (exact_check_on() && g_dbg_cnt != nullptr) {
                    // EXTENSA_EXACT_CHECK=1: the skipped quantize into a shadow buffer, compared with the producer's bytes.
                    static uint8_t* sh = nullptr;
                    if (sh == nullptr) sh = static_cast<uint8_t*>(debug_pool_alloc(160u << 10));
                    if (sh != nullptr) {
                        int32_t* sh_s16 = reinterpret_cast<int32_t*>(sh + (96u << 10));
                        float* sh_sc = reinterpret_cast<float*>(sh + (128u << 10));
                        quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(xb, sh, sh_s16, sh_sc, w.cols);
                        debug_cmp_words(sh, xq8, b * w.cols / 4u, cs);
                        debug_cmp_words(sh_s16, xsum16, b * (w.cols >> 4), cs);
                        debug_cmp_words(sh_sc, xsc32, b * (w.cols >> 5), cs);
                    }
                }
                const cudaError_t qe = cudaGetLastError();
                if (qe != cudaSuccess) {
                    err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                    return false;
                }
                auto run_b = [&](auto Bc) {
                    constexpr int BT = decltype(Bc)::value;
                    const uint32_t nblk = w.cols >> 10;
                    if (w.rows <= 64u && nblk >= 4u) {
                        gemv_q6_sm61_splitk_batch_dp4a_kernel<4, BT><<<w.rows, 128u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    } else if (w.rows <= 64u && nblk >= 2u) {
                        gemv_q6_sm61_splitk_batch_dp4a_kernel<2, BT><<<w.rows, 64u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    } else if (q6_rows4_enabled() && w.rows <= 512u && q6_small_rows1_enabled()) {
                        // Small matrices (MoE router, 256 rows): one row per warp runs 64 blocks instead of 16
                        // on 15 SMs (GTX 1070 bench: router 11-21 -> 8-14 us at B=2..8; 2 rows per warp was
                        // in between). Same per-row arithmetic as the 4-row kernel.
                        const uint32_t grid = (w.rows + 3u) / 4u;
                        if (q6_halve_enabled()) {
                            gemv_q6_sm61_rows_batch_dp4a_kernel<BT, 1, true><<<grid, 128u, 0, cs>>>(
                                w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                        } else {
                            gemv_q6_sm61_rows_batch_dp4a_kernel<BT, 1><<<grid, 128u, 0, cs>>>(
                                w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                        }
                    } else if (q6_rows4_enabled()) {
                        const uint32_t grid = (w.rows + 15u) / 16u;
                        if (q6_halve_enabled()) {
                            gemv_q6_sm61_rows_batch_dp4a_kernel<BT, 4, true><<<grid, 128u, 0, cs>>>(
                                w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                        } else {
                            gemv_q6_sm61_rows_batch_dp4a_kernel<BT, 4><<<grid, 128u, 0, cs>>>(
                                w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                        }
                    } else {
                        const uint32_t grid = (w.rows + 3u) / 4u;
                        gemv_q6_sm61_warp_batch_dp4a_kernel<BT><<<grid, 128u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    }
                };
                switch (b) {
                    case 2: run_b(std::integral_constant<int, 2>{}); break;
                    case 3: run_b(std::integral_constant<int, 3>{}); break;
                    case 4: run_b(std::integral_constant<int, 4>{}); break;
                    case 5: run_b(std::integral_constant<int, 5>{}); break;
                    case 6: run_b(std::integral_constant<int, 6>{}); break;
                    case 7: run_b(std::integral_constant<int, 7>{}); break;
                    default: run_b(std::integral_constant<int, 8>{}); break;
                }
            } else {
                const uint32_t nblk = w.cols >> 10;
                if (w.rows <= 64u && nblk >= 4u) {
                    gemv_q6_sm61_splitk_batch_kernel<4u><<<w.rows, 128u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                } else if (w.rows <= 64u && nblk >= 2u) {
                    gemv_q6_sm61_splitk_batch_kernel<2u><<<w.rows, 64u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                } else {
                    const uint32_t grid = (w.rows + 3u) / 4u;
                    gemv_q6_sm61_warp_batch_kernel<<<grid, 128u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                }
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// EXTENSA_Q6_MULTI=0 restores one quantize + one GEMV launch per matrix (A/B switch; outputs are identical).
static bool q6_multi_enabled() {
    static const bool on = [] {
        const char* env = std::getenv("EXTENSA_Q6_MULTI");
        return !(env != nullptr && env[0] != '\0' && std::atoi(env) == 0);
    }();
    return on;
}

// Several Q6 projections of the same activations (verify windows, 2 <= batch <= 8): the activations are
// quantized once (the per-matrix path quantized the same x once per matrix) and all matrices run in one launch
// of the 4-rows-per-warp kernel that gemv_q6_batch_sm61 uses for them. On a GTX 1070 each extra kernel costs
// a few microseconds of launch gap and ramp/tail even inside a CUDA graph. Sets handled = false (and does
// nothing) when the shapes or the batch are not ones this path covers.
bool gemv_q6_multi_batch_sm61(const Q6Matrix* const* ws,
                              float* const* ys,
                              uint32_t n,
                              const float* x_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              bool& handled) {
    handled = false;
    if (!q6_multi_enabled() || !q6_rows4_enabled() || n == 0u || n > 4u || batch < 2u || batch > 8u) return true;
    const uint32_t cols = ws[0]->cols;
    if ((cols & 1023u) != 0u || cols > kSm61Q8MaxCols) return true;
    for (uint32_t m = 0; m < n; ++m) {
        const Q6Matrix& w = *ws[m];
        if (w.bf16_ref != nullptr || w.is_nvfp4() || w.cols != cols || w.rows <= 64u) return true;
    }
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    if (!sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    Q6MultiRowsArgs a{};
    uint32_t grid = 0u;
    for (uint32_t m = 0; m < n; ++m) {
        a.blocks[m] = ws[m]->blocks;
        a.scales[m] = ws[m]->row_scales;
        a.y[m] = ys[m];
        a.rows[m] = ws[m]->rows;
        a.start[m] = grid;
        grid += (ws[m]->rows + 15u) / 16u;
    }
    a.n = n;
    handled = true;
    quantize_x_q8_sm61_kernel<<<dim3(cols >> 5, batch), 32u, 0, cs>>>(x_dev, xq8, xsum16, xsc32, cols);
    switch (batch) {
        case 2: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<2, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<2><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        case 3: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<3, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<3><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        case 4: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<4, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<4><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        case 5: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<5, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<5><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        case 6: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<6, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<6><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        case 7: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<7, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<7><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
        default: if (q6_halve_enabled()) gemv_q6_sm61_multi_rows_batch_dp4a_kernel<8, true><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 else gemv_q6_sm61_multi_rows_batch_dp4a_kernel<8><<<grid, 128u, 0, cs>>>(a, xq8, xsum16, xsc32, cols);
                 break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_multi_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_gather_batch_sm61(const Q6Matrix& w,
                               const int32_t* row_ids_dev,
                               const uint32_t* n_rows_dev,
                               uint32_t max_rows,
                               const float* x_dev,
                               float* y_dev,
                               uint32_t batch,
                               cudaStream_t cs,
                               std::string& err) {
    const uint32_t grid = (max_rows + 3u) / 4u;
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(xb, xq8, xsum16, xsc32, w.cols);
            const cudaError_t qe = cudaGetLastError();
            if (qe != cudaSuccess) {
                err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                return false;
            }
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                gemv_q6_sm61_gather_batch_dp4a_kernel<BT><<<grid, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, row_ids_dev, n_rows_dev,
                    xq8, xsum16, xsc32, yb, max_rows, w.rows, w.cols);
            };
            switch (b) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else {
            gemv_q6_sm61_gather_batch_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_gather_batch_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_lmhead_argmax_tile16_sm61(const Q6Matrix& w,
                                       const float* x_dev,
                                       uint32_t batch,
                                       uint64_t* cta_best,
                                       uint32_t num_ctas,
                                       cudaStream_t cs,
                                       std::string& err) {
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
        quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, batch), 32u, 0, cs>>>(
            x_dev, xq8, xsum16, xsc32, w.cols);
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
            return false;
        }
        auto run_b = [&](auto Bc) {
            constexpr int BT = decltype(Bc)::value;
            if (BT >= 2 && q6_rows4_enabled()) {
                gemv_q6_lmhead_argmax_tile16_dp4a_sm61_kernel<BT, true><<<num_ctas, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_best, w.rows, w.cols);
            } else {
                gemv_q6_lmhead_argmax_tile16_dp4a_sm61_kernel<BT, false><<<num_ctas, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_best, w.rows, w.cols);
            }
        };
        switch (batch) {
            case 1: run_b(std::integral_constant<int, 1>{}); break;
            case 2: run_b(std::integral_constant<int, 2>{}); break;
            case 3: run_b(std::integral_constant<int, 3>{}); break;
            case 4: run_b(std::integral_constant<int, 4>{}); break;
            case 5: run_b(std::integral_constant<int, 5>{}); break;
            case 6: run_b(std::integral_constant<int, 6>{}); break;
            case 7: run_b(std::integral_constant<int, 7>{}); break;
            default: run_b(std::integral_constant<int, 8>{}); break;
        }
    } else {
        gemv_q6_lmhead_argmax_tile16_sm61_kernel<<<num_ctas, 128u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_argmax_tile16_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_lmhead_topk_persistent_sm61(const Q6Matrix& w,
                                         const float* x_dev,
                                         uint64_t* cta_topk,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         uint32_t num_ctas,
                                         cudaStream_t cs,
                                         std::string& err) {
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
        quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, batch), 32u, 0, cs>>>(
            x_dev, xq8, xsum16, xsc32, w.cols);
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
            return false;
        }
        if (q6_rows4_enabled()) {
            gemv_q6_lmhead_topk_persistent_sm61_kernel<true><<<num_ctas, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_topk, batch, top_k, w.rows, w.cols);
        } else {
            gemv_q6_lmhead_topk_persistent_sm61_kernel<false><<<num_ctas, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_topk, batch, top_k, w.rows, w.cols);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_topk_persistent_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    err = scratch_err.empty() ? "gemv_q6_lmhead_topk_batch: q8 scratch unavailable" : scratch_err;
    return false;
}

bool hc_read_fused_q6_fp8_batch_sm61(const Q6Matrix& down,
                                     const Fp8Matrix& up,
                                     const float* xn_dev,
                                     float* partial_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err,
                                     const uint16_t* block_inject_bf16,
                                     float* inject_out_dev,
                                     bool inject_std_order,
                                     uint8_t* q8pkt16_dev,
                                     bool* q8pkt16_written) {
    if (q8pkt16_written != nullptr) *q8pkt16_written = false;
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 260u : 256u;
    const uint32_t inj_std = inject_std_order ? 1u : 0u;
    uint8_t* xq8 = nullptr;
    int32_t* xsum16 = nullptr;
    float* xsc32 = nullptr;
    std::string scratch_err;
    const bool preq = take_prequant(xn_dev, batch, down.cols, 1u);
    if (sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
        if (!preq) {
            quantize_x_q8_sm61_kernel<<<dim3(down.cols >> 5, batch), 32u, 0, cs>>>(
                xn_dev, xq8, xsum16, xsc32, down.cols);
        } else if (exact_check_on() && g_dbg_cnt != nullptr) {
            // EXTENSA_EXACT_CHECK=1: the skipped quantize into a shadow buffer, compared with the producer's bytes.
            static uint8_t* sh = nullptr;
            if (sh == nullptr) sh = static_cast<uint8_t*>(debug_pool_alloc(160u << 10));
            if (sh != nullptr) {
                int32_t* sh_s16 = reinterpret_cast<int32_t*>(sh + (96u << 10));
                float* sh_sc = reinterpret_cast<float*>(sh + (128u << 10));
                quantize_x_q8_sm61_kernel<<<dim3(down.cols >> 5, batch), 32u, 0, cs>>>(xn_dev, sh, sh_s16, sh_sc,
                                                                                       down.cols);
                debug_cmp_words(sh, xq8, batch * down.cols / 4u, cs);
                debug_cmp_words(sh_s16, xsum16, batch * (down.cols >> 4), cs);
                debug_cmp_words(sh_sc, xsc32, batch * (down.cols >> 5), cs);
            }
        }
        const cudaError_t qe = cudaGetLastError();
        if (qe != cudaSuccess) {
            err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
            return false;
        }
        auto run_b = [&](auto Bc) {
            constexpr int BT = decltype(Bc)::value;
            if (BT >= 2 && q6_rows4_enabled() && hc_down_rpb2_enabled()) {
                // 2 rows per block: 128 + inject CTAs instead of 64 on 15 SMs (cold bench B=2..8: 17-33 -> 13-27 us);
                // per-row arithmetic is identical for every RPB (see the kernel comment).
                hc_down_q6_dp4a_sm61_kernel<BT, 2><<<128u + (grid_down - 256u), 128u, 0, cs>>>(
                    down.blocks, down.row_scales, xn_dev, xq8, xsum16, xsc32,
                    partial_dev, block_inject_bf16, inject_out_dev, inj_std);
            } else if (BT >= 2 && q6_rows4_enabled()) {
                hc_down_q6_dp4a_sm61_kernel<BT, 4><<<64u + (grid_down - 256u), 128u, 0, cs>>>(
                    down.blocks, down.row_scales, xn_dev, xq8, xsum16, xsc32,
                    partial_dev, block_inject_bf16, inject_out_dev, inj_std);
            } else {
                hc_down_q6_dp4a_sm61_kernel<BT><<<grid_down, 128u, 0, cs>>>(
                    down.blocks, down.row_scales, xn_dev, xq8, xsum16, xsc32,
                    partial_dev, block_inject_bf16, inject_out_dev, inj_std);
            }
        };
        switch (batch) {
            case 1: run_b(std::integral_constant<int, 1>{}); break;
            case 2: run_b(std::integral_constant<int, 2>{}); break;
            case 3: run_b(std::integral_constant<int, 3>{}); break;
            case 4: run_b(std::integral_constant<int, 4>{}); break;
            case 5: run_b(std::integral_constant<int, 5>{}); break;
            case 6: run_b(std::integral_constant<int, 6>{}); break;
            case 7: run_b(std::integral_constant<int, 7>{}); break;
            default: run_b(std::integral_constant<int, 8>{}); break;
        }
    } else {
        hc_down_q6_sm61_kernel<<<grid_down, 128u, 0, cs>>>(
            down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev, inj_std);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_q6_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    const bool q8w = launch_hc_up_mix_sm61(up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch, cs, q8pkt16_dev);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_mix_fp8_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    if (q8pkt16_written != nullptr) *q8pkt16_written = q8w;
    return true;
}

}  // namespace detail
}  // namespace extensa::ops
