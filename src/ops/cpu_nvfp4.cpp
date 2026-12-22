#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/core/win_compat.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace extensa::ops {
namespace {

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
    uint32_t scale_flags;        // ExpertMeta::pad[0]: kExpertScaleFlagsMagic | {FastGate,Up,Down,PackedSc6,Outlier}
    uint32_t sc6_bases;          // ExpertMeta::pad[1]: gate_base | (up_base<<8) | (down_base<<16) | kExpertSc6BasesTag
    uint64_t outlier_scales_ptr; // ExpertMeta::pad[2..3]: contiguous raw 8-bit [gate,up,down] scales when outlier
};

EXTENSA_FORCEINLINE bool expert_has_fast_scales(const ExpertMetaPod* meta, uint32_t mask, bool enabled) {
    return enabled &&
           ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & mask) == mask);
}

EXTENSA_FORCEINLINE bool expert_is_sc6_packed(const ExpertMetaPod* meta) {
    return ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & kExpertScalePackedSc6) != 0u);
}

EXTENSA_FORCEINLINE bool expert_is_sc6_outlier(const ExpertMetaPod* meta) {
    return ((meta->scale_flags & kExpertScaleFlagsMagicMask) == kExpertScaleFlagsMagic) &&
           ((meta->scale_flags & kExpertScaleOutlierCpuOnly) != 0u) &&
           (meta->outlier_scales_ptr != 0ull);
}

struct ResolvedExpertScales {
    const uint8_t* gate_base_ptr{nullptr};
    const uint8_t* up_base_ptr{nullptr};
    const uint8_t* down_base_ptr{nullptr};
    uint32_t gu_row_stride{0};
    uint32_t dn_row_stride{0};
    uint8_t gate_base_u8{0};
    uint8_t up_base_u8{0};
    uint8_t down_base_u8{0};
    bool is_sc6{false};
};

EXTENSA_FORCEINLINE ResolvedExpertScales resolve_expert_scales(const uint8_t* slot,
                                                               const ExpertMetaPod* meta,
                                                               uint64_t gate_scale_off,
                                                               uint64_t up_scale_off,
                                                               uint64_t down_scale_off,
                                                               uint32_t ng_in,
                                                               uint32_t inter_size,
                                                               uint32_t ng_dn) {
    ResolvedExpertScales r{};
    if (expert_is_sc6_outlier(meta)) {
        const auto* raw = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(meta->outlier_scales_ptr));
        const uint64_t gu_bytes = static_cast<uint64_t>(inter_size) * ng_in;
        r.gate_base_ptr = raw;
        r.up_base_ptr = raw + gu_bytes;
        r.down_base_ptr = raw + 2ull * gu_bytes;
        r.gu_row_stride = ng_in;
        r.dn_row_stride = ng_dn;
        r.is_sc6 = false;
    } else if (expert_is_sc6_packed(meta)) {
        r.gate_base_ptr = slot + gate_scale_off;
        r.up_base_ptr = slot + up_scale_off;
        r.down_base_ptr = slot + down_scale_off;
        r.gu_row_stride = (ng_in * 3u) >> 2;
        r.dn_row_stride = (ng_dn * 3u) >> 2;
        r.gate_base_u8 = static_cast<uint8_t>(meta->sc6_bases & 0xFFu);
        r.up_base_u8 = static_cast<uint8_t>((meta->sc6_bases >> 8) & 0xFFu);
        r.down_base_u8 = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
        r.is_sc6 = true;
    } else {
        r.gate_base_ptr = slot + gate_scale_off;
        r.up_base_ptr = slot + up_scale_off;
        r.down_base_ptr = slot + down_scale_off;
        r.gu_row_stride = ng_in;
        r.dn_row_stride = ng_dn;
        r.is_sc6 = false;
    }
    return r;
}

template <typename Fn>
EXTENSA_FORCEINLINE void dispatch_fast_sc6(bool fast, bool sc6, Fn&& fn) {
    if (sc6) {
        if (fast) fn(std::true_type{}, std::true_type{});
        else      fn(std::false_type{}, std::true_type{});
    } else {
        if (fast) fn(std::true_type{}, std::false_type{});
        else      fn(std::false_type{}, std::false_type{});
    }
}

EXTENSA_FORCEINLINE const uint8_t* resolve_row_u8_scales(const uint8_t* base_ptr,
                                                         uint32_t row,
                                                         uint32_t row_stride,
                                                         uint32_t num_groups,
                                                         bool is_sc6,
                                                         uint8_t base_u8,
                                                         uint8_t* scratch_u8) {
    const uint8_t* p = base_ptr + static_cast<size_t>(row) * row_stride;
    if (!is_sc6) return p;
    sc6_unpack_scales(p, num_groups, base_u8, scratch_u8);
    return scratch_u8;
}

// Exact FP8-E4M3 -> FP32 table (used only for rare tail groups when num_groups % 8 != 0).
struct Fp8E4M3Lut {
    float v[256]{};
    Fp8E4M3Lut() {
        for (int i = 0; i < 256; ++i) {
            const int sign = (i >> 7) & 1;
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;
            } else {
                val = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            v[i] = sign ? -val : val;
        }
    }
};

inline const float* fp8_lut() {
    static const Fp8E4M3Lut lut;
    return lut.v;
}

#ifndef _WIN32
// Parse Linux sysfs CPU list file (e.g. "0-5" or "0,2-5,8") into vector of CPU IDs.
void parse_cpu_list_file(const char* path, std::vector<uint32_t>& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return;
    std::string line;
    std::getline(ifs, line);
    std::vector<uint32_t> parsed = parse_cpu_list_string(line);
    out.insert(out.end(), parsed.begin(), parsed.end());
}
#endif

// Stage 5A: Branchless 8-wide AVX2 UE4M3 -> FP32 scale decode (0 LUT loads, 100% bit-exact for all 128 UE4M3 codes!)
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_from_m128i(__m128i raw8) {
    const __m256i u = _mm256_and_si256(_mm256_cvtepu8_epi32(raw8), _mm256_set1_epi32(0x7F));
    const __m256i norm_bits = _mm256_add_epi32(_mm256_slli_epi32(u, 20), _mm256_set1_epi32(120 << 23));
    const __m256 norm = _mm256_castsi256_ps(norm_bits);
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(u), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), u);
    __m256 res = _mm256_blendv_ps(norm, sub, _mm256_castsi256_ps(is_sub));
    const __m256i is_nan = _mm256_cmpeq_epi32(u, _mm256_set1_epi32(127));
    return _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), res);
}

EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    return decode_ue4m3_x8_from_m128i(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

// Interleaved lane order [0, 4, 1, 5, 2, 6, 3, 7] matching zero-Port-5 dot8_*_interleaved!
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i inter = _mm_unpacklo_epi8(raw8, _mm_srli_si128(raw8, 4));
    return decode_ue4m3_x8_from_m128i(inter);
}

// Phase 12C: 16-wide F16C UE4M3 -> FP16 -> FP32 scale decode (2 rows at once, 256/256 bit-exact incl. subnormals & NaN!).
// Cuts per-row scale decode cost by ~45% on Skymont E-cores (+17% E-core DRAM throughput) & Lion Cove P-cores.
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                           const uint8_t* EXTENSA_RESTRICT p1,
                                                           __m256& out0,
                                                           __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0));
    const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i i1 = _mm_unpacklo_epi8(r1, _mm_srli_si128(r1, 4));
    const __m128i raw16 = _mm_unpacklo_epi64(i0, i1);
    const __m256i u16 = _mm256_and_si256(_mm256_cvtepu8_epi16(raw16), _mm256_set1_epi16(0x007F));
    __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(u16, 7), _mm256_set1_epi16(0x2000));
    const __m256i is_sub = _mm256_cmpgt_epi16(_mm256_set1_epi16(8), u16);
    const __m256i kSubHiLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i sub_h = _mm256_slli_epi16(_mm256_shuffle_epi8(kSubHiLut, u16), 8);
    h16 = _mm256_blendv_epi8(h16, sub_h, is_sub);
    h16 = _mm256_andnot_si256(_mm256_cmpeq_epi16(u16, _mm256_set1_epi16(127)), h16);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    out0 = decode_ue4m3_x8_interleaved_avx2(p0);
    out1 = decode_ue4m3_x8_interleaved_avx2(p1);
#endif
}

// Load-verified 100% bit-exact 3-instruction F16C UE4M3 -> FP32 scale decode for scale tensors
// verified to lie strictly in [0x08..0x7E] (99.987% of Qwen4-35B routed experts!).
// Skips 7 SIMD ops (and 0x7F, cmpgt, pshufb, slli, blendv, cmpeq, andnot) per 16 scales.
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                                const uint8_t* EXTENSA_RESTRICT p1,
                                                                __m256& out0,
                                                                __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0));
    const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i i1 = _mm_unpacklo_epi8(r1, _mm_srli_si128(r1, 4));
    const __m128i raw16 = _mm_unpacklo_epi64(i0, i1);
    const __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(raw16), 7),
                                         _mm256_set1_epi16(0x2000));
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    out0 = decode_ue4m3_x8_interleaved_avx2(p0);
    out1 = decode_ue4m3_x8_interleaved_avx2(p1);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i i0 = _mm_unpacklo_epi8(r0, _mm_srli_si128(r0, 4));
    const __m128i h8 = _mm_add_epi16(_mm_slli_epi16(_mm_cvtepu8_epi16(i0), 7),
                                     _mm_set1_epi16(0x2000));
    return _mm256_cvtph_ps(h8);
#else
    return decode_ue4m3_x8_interleaved_avx2(p);
#endif
}

// Safe 6-byte (48-bit) load for 8 SC6 scales (zero overread even at exact end-of-buffer).
EXTENSA_FORCEINLINE __m128i load_sc6_6bytes(const uint8_t* EXTENSA_RESTRICT p) {
    uint32_t lo = 0;
    uint16_t hi = 0;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 2);
    const uint64_t w48 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return _mm_cvtsi64_si128(static_cast<long long>(w48));
}

// Bit-exact scalar SC6 scale load for arbitrary group index `g`.
EXTENSA_FORCEINLINE uint8_t load_sc6_scalar(const uint8_t* EXTENSA_RESTRICT s_row, uint32_t g, uint8_t base_u8) {
    const uint8_t* p = s_row + (g >> 2) * 3u;
    const uint32_t w24 = static_cast<uint32_t>(p[0])
                       | (static_cast<uint32_t>(p[1]) << 8)
                       | (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<uint8_t>(((w24 >> ((g & 3u) * 6u)) & 0x3Fu) + base_u8);
}

// Unpack 16 SC6 6-bit offsets (6 bytes per row -> 2 x 8 uint16_t lanes) directly into interleaved
// lane order [0, 4, 1, 5, 2, 6, 3, 7] per 128-bit lane in 3 SIMD ops (vpshufb + vpmullw + vpsrlw 10).
EXTENSA_FORCEINLINE __m256i unpack_sc6_x16_interleaved_v6(__m128i b6_0, __m128i b6_1) {
    const __m256i b6 = _mm256_inserti128_si256(_mm256_castsi128_si256(b6_0), b6_1, 1);
    const __m256i kShuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1,  3, 4,  0, 1,  3, 4,  1, 2,  4, 5,  2, -1,  5, -1));
    const __m256i kMult = _mm256_broadcastsi128_si256(_mm_setr_epi16(
        0x0400, 0x0400, 0x0010, 0x0010, 0x0040, 0x0040, 0x0100, 0x0100));
    const __m256i pairs = _mm256_shuffle_epi8(b6, kShuf);
    return _mm256_srli_epi16(_mm256_mullo_epi16(pairs, kMult), 10);
}

EXTENSA_FORCEINLINE __m128i unpack_sc6_x8_interleaved_v6(__m128i b6) {
    const __m128i kShuf = _mm_setr_epi8(
        0, 1,  3, 4,  0, 1,  3, 4,  1, 2,  4, 5,  2, -1,  5, -1);
    const __m128i kMult = _mm_setr_epi16(
        0x0400, 0x0400, 0x0010, 0x0010, 0x0040, 0x0040, 0x0100, 0x0100);
    const __m128i pairs = _mm_shuffle_epi8(b6, kShuf);
    return _mm_srli_epi16(_mm_mullo_epi16(pairs, kMult), 10);
}

EXTENSA_FORCEINLINE void decode_sc6_x16_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                         const uint8_t* EXTENSA_RESTRICT p1,
                                                         uint8_t base0,
                                                         uint8_t base1,
                                                         __m256& out0,
                                                         __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256i v6 = unpack_sc6_x16_interleaved_v6(load_sc6_6bytes(p0), load_sc6_6bytes(p1));
    const __m256i vbase = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(base0))),
        _mm_set1_epi16(static_cast<short>(base1)), 1);
    const __m256i u16 = _mm256_and_si256(_mm256_add_epi16(v6, vbase), _mm256_set1_epi16(0x007F));
    __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(u16, 7), _mm256_set1_epi16(0x2000));
    const __m256i is_sub = _mm256_cmpgt_epi16(_mm256_set1_epi16(8), u16);
    const __m256i kSubHiLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i sub_h = _mm256_slli_epi16(_mm256_shuffle_epi8(kSubHiLut, u16), 8);
    h16 = _mm256_blendv_epi8(h16, sub_h, is_sub);
    h16 = _mm256_andnot_si256(_mm256_cmpeq_epi16(u16, _mm256_set1_epi16(127)), h16);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    uint8_t u0[8], u1[8];
    sc6_unpack_scales(p0, 8u, base0, u0);
    sc6_unpack_scales(p1, 8u, base1, u1);
    out0 = decode_ue4m3_x8_interleaved_avx2(u0);
    out1 = decode_ue4m3_x8_interleaved_avx2(u1);
#endif
}

EXTENSA_FORCEINLINE void decode_sc6_x16_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p0,
                                                              const uint8_t* EXTENSA_RESTRICT p1,
                                                              uint8_t base0,
                                                              uint8_t base1,
                                                              __m256& out0,
                                                              __m256& out1) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256i v6 = unpack_sc6_x16_interleaved_v6(load_sc6_6bytes(p0), load_sc6_6bytes(p1));
    // Fuse base_u8 into FP16 exponent bias: ((v6 + base) << 7) + 0x2000 = (v6 << 7) + ((base << 7) + 0x2000)!
    const short bias0 = static_cast<short>((static_cast<uint16_t>(base0) << 7) + 0x2000u);
    const short bias1 = static_cast<short>((static_cast<uint16_t>(base1) << 7) + 0x2000u);
    const __m256i vbias = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi16(bias0)),
        _mm_set1_epi16(bias1), 1);
    const __m256i h16 = _mm256_add_epi16(_mm256_slli_epi16(v6, 7), vbias);
    out0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h16));
    out1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h16, 1));
#else
    decode_sc6_x16_interleaved_avx2(p0, p1, base0, base1, out0, out1);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_sc6_x8_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p, uint8_t base_u8) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i v6 = unpack_sc6_x8_interleaved_v6(load_sc6_6bytes(p));
    const __m128i u16 = _mm_and_si128(_mm_add_epi16(v6, _mm_set1_epi16(static_cast<short>(base_u8))), _mm_set1_epi16(0x007F));
    __m128i h8 = _mm_add_epi16(_mm_slli_epi16(u16, 7), _mm_set1_epi16(0x2000));
    const __m128i is_sub = _mm_cmpgt_epi16(_mm_set1_epi16(8), u16);
    const __m128i kSubHiLut = _mm_setr_epi8(
        0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23,
        0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i sub_h = _mm_slli_epi16(_mm_shuffle_epi8(kSubHiLut, u16), 8);
    h8 = _mm_blendv_epi8(h8, sub_h, is_sub);
    h8 = _mm_andnot_si128(_mm_cmpeq_epi16(u16, _mm_set1_epi16(127)), h8);
    return _mm256_cvtph_ps(h8);
#else
    uint8_t u0[8];
    sc6_unpack_scales(p, 8u, base_u8, u0);
    return decode_ue4m3_x8_interleaved_avx2(u0);
#endif
}

EXTENSA_FORCEINLINE __m256 decode_sc6_x8_interleaved_fast_avx2(const uint8_t* EXTENSA_RESTRICT p, uint8_t base_u8) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i v6 = unpack_sc6_x8_interleaved_v6(load_sc6_6bytes(p));
    const short bias = static_cast<short>((static_cast<uint16_t>(base_u8) << 7) + 0x2000u);
    const __m128i h8 = _mm_add_epi16(_mm_slli_epi16(v6, 7), _mm_set1_epi16(bias));
    return _mm256_cvtph_ps(h8);
#else
    return decode_sc6_x8_interleaved_avx2(p, base_u8);
#endif
}

template <bool FastScales, bool Sc6 = false>
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_t(const uint8_t* EXTENSA_RESTRICT s_row,
                                                         uint32_t g,
                                                         uint8_t base_u8 = 0u) {
    if constexpr (Sc6) {
        const uint8_t* p = s_row + (g >> 2) * 3u;
        if constexpr (FastScales) {
            return decode_sc6_x8_interleaved_fast_avx2(p, base_u8);
        } else {
            return decode_sc6_x8_interleaved_avx2(p, base_u8);
        }
    } else {
        (void) base_u8;
        if constexpr (FastScales) {
            return decode_ue4m3_x8_interleaved_fast_avx2(s_row + g);
        } else {
            return decode_ue4m3_x8_interleaved_avx2(s_row + g);
        }
    }
}

template <bool FastScales, bool Sc6 = false>
EXTENSA_FORCEINLINE void decode_ue4m3_x16_interleaved_t(const uint8_t* EXTENSA_RESTRICT s0,
                                                        const uint8_t* EXTENSA_RESTRICT s1,
                                                        uint32_t g,
                                                        __m256& out0,
                                                        __m256& out1,
                                                        uint8_t base0 = 0u,
                                                        uint8_t base1 = 0u) {
    if constexpr (Sc6) {
        const uint32_t off = (g >> 2) * 3u;
        if constexpr (FastScales) {
            decode_sc6_x16_interleaved_fast_avx2(s0 + off, s1 + off, base0, base1, out0, out1);
        } else {
            decode_sc6_x16_interleaved_avx2(s0 + off, s1 + off, base0, base1, out0, out1);
        }
    } else {
        (void) base0;
        (void) base1;
        if constexpr (FastScales) {
            decode_ue4m3_x16_interleaved_fast_avx2(s0 + g, s1 + g, out0, out1);
        } else {
            decode_ue4m3_x16_interleaved_avx2(s0 + g, s1 + g, out0, out1);
        }
    }
}

// Phase 12C: Unified zero-Port-5 interleaved 8-group dot (AVX-VNNI AND pure AVX2!).
// Eliminates vphaddd (3 uops) + vpermq (cross-lane shuffle) in BOTH VNNI and non-VNNI builds.
EXTENSA_FORCEINLINE __m256i dot8_v2_interleaved(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8_perm) {
#ifdef __AVXVNNI__
    __m256i s0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0_ev, xe0);
    s0 = _mm256_dpbusd_epi32(s0, u0_od, xo0);
    __m256i s1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1_ev, xe1);
    s1 = _mm256_dpbusd_epi32(s1, u1_od, xo1);
#else
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i s0 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u0_ev, xe0), _mm256_maddubs_epi16(u0_od, xo0)), kOnes16);
    const __m256i s1 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u1_ev, xe1), _mm256_maddubs_epi16(u1_od, xo1)), kOnes16);
#endif
    const __m256i p0 = _mm256_add_epi32(s0, _mm256_srli_epi64(s0, 32));
    const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi64(s1, 32), s1);
    const __m256i dots8 = _mm256_blend_epi32(p0, p1, 0xAA);
    return _mm256_sub_epi32(dots8, bias8_perm);
}

#ifndef __AVXVNNI__
// Non-VNNI AVX2 zero-Port-5 8-group dot (legacy alias for V1 path).
EXTENSA_FORCEINLINE __m256i dot8_avx2_interleaved(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8_perm) {
    return dot8_v2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, bias8_perm);
}
#endif

// Always-interleaved group slot for Phase 12C V2 (both AVX-VNNI and pure AVX2).
EXTENSA_FORCEINLINE uint32_t group_slot_interleaved(uint32_t g, uint32_t total_groups) {
    const uint32_t base = g & ~7u;
    if (base + 8u > total_groups) return g;
    return base | ((g & 3u) << 1) | ((g >> 2) & 1u);
}

// Stage 5A: Fast 8-wide AVX2 SiLU(x) = x / (1 + exp(-x)) using degree-5 minimax exp2f (max err < 1e-6, ~20x faster than libm!)
EXTENSA_FORCEINLINE __m256 fast_silu_x8_avx2(__m256 x) {
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    const __m256 clamped = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), neg_x));
    const __m256 t = _mm256_mul_ps(clamped, _mm256_set1_ps(1.4426950408889634f));  // log2(e)
    const __m256 k_f = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, k_f);  // in [-0.5, 0.5]
    // Minimax polynomial for 2^f on [-0.5, 0.5]
    __m256 p = _mm256_set1_ps(1.89428209e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.61812911e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.55041087e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40226507e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93147181e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    const __m256 exp_neg_x = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), exp_neg_x));
}

inline float apply_gated_swiglu_scalar(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + std::exp(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (std::tanh(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (std::tanh(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

// Storage slot for the interleaved [0,4,1,5,2,6,3,7] lane order of dot8_avx2_interleaved:
// quantizers store bias12/scales at this slot so every hot dot loop drops BOTH
// _mm256_permutevar8x32_* (Port-5 saved 2x per 8-group step). Partial (<8) tail blocks
// stay linear so scalar tails keep reading them in order. Identity under AVX-VNNI.
static inline uint32_t avx2_group_slot(uint32_t g, uint32_t total_groups) {
#ifdef __AVXVNNI__
    (void) total_groups;
    return g;
#else
    const uint32_t base = g & ~7u;
    if (base + 8u > total_groups) return g;
    return base | ((g & 3u) << 1) | ((g >> 2) & 1u);
#endif
}

// Inline single-group (16-element) q8_16 quantization: used both for x_batch and fused inline inside Stage 56!
EXTENSA_FORCEINLINE void quantize_one_group_q8_16(const float* EXTENSA_RESTRICT xg,
                                                                    int8_t* EXTENSA_RESTRICT q_even,
                                                                    int8_t* EXTENSA_RESTRICT q_odd,
                                                                    int32_t& bias12_out,
                                                                    float& scale_out) {
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    const __m256 v0 = _mm256_loadu_ps(xg);
    const __m256 v1 = _mm256_loadu_ps(xg + 8u);
    const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
    const float amax = _mm_cvtss_f32(a128);
    const bool nz = (amax > 1e-30f);
    const float sc = nz ? (amax / 127.0f) : 0.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    scale_out = sc * 0.5f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
    const __m256i sum8 = _mm256_add_epi32(i0, i1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    bias12_out = _mm_cvtsi128_si32(s4) * 12;

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i packed = _mm_packs_epi16(p0, p1);
    const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even), split);
    _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd), _mm_castsi128_ps(split));
}

EXTENSA_FORCEINLINE void quantize_one_group_bf16_q8_16(const uint16_t* EXTENSA_RESTRICT xb,
                                                       int8_t* EXTENSA_RESTRICT q_even,
                                                       int8_t* EXTENSA_RESTRICT q_odd,
                                                       int32_t& bias12_out,
                                                       float& scale_out) {
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 8u));
    const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
    const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
    const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
    const float amax = _mm_cvtss_f32(a128);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    scale_out = sc * 0.5f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
    const __m256i sum8 = _mm256_add_epi32(i0, i1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    bias12_out = _mm_cvtsi128_si32(s4) * 12;

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i packed = _mm_packs_epi16(p0, p1);
    const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even), split);
    _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd), _mm_castsi128_ps(split));
}

void quantize_split_bf16_q8_16(const uint16_t* EXTENSA_RESTRICT x,
                               uint32_t n,
                               int8_t* EXTENSA_RESTRICT q_even,
                               int8_t* EXTENSA_RESTRICT q_odd,
                               int32_t* EXTENSA_RESTRICT bias12,
                               float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = avx2_group_slot(g, ng);
        quantize_one_group_bf16_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

EXTENSA_FORCEINLINE uint16_t f32_to_f16_scalar_rn(float v) {
    v = std::clamp(v, -65504.0f, 65504.0f);
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    // Add (not OR) the rounded mantissa: a carry out of the mantissa must bump the exponent.
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10) + ((mant + 0x1000u) >> 13)));
}

EXTENSA_FORCEINLINE void store_f32_to_f16_slice(const float* EXTENSA_RESTRICT src,
                                                uint16_t* EXTENSA_RESTRICT dst,
                                                uint32_t n) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m256 kLo = _mm256_set1_ps(-65504.0f);
    const __m256 kHi = _mm256_set1_ps(65504.0f);
    uint32_t i = 0u;
    for (; i + 7u < n; i += 8u) {
        const __m256 v = _mm256_min_ps(kHi, _mm256_max_ps(kLo, _mm256_loadu_ps(src + i)));
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_f16_scalar_rn(src[i]);
#else
    for (uint32_t i = 0u; i < n; ++i) dst[i] = f32_to_f16_scalar_rn(src[i]);
#endif
}

void quantize_split_q8_16(const float* EXTENSA_RESTRICT x,
                          uint32_t n,
                          int8_t* EXTENSA_RESTRICT q_even,
                          int8_t* EXTENSA_RESTRICT q_odd,
                          int32_t* EXTENSA_RESTRICT bias12,
                          float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = avx2_group_slot(g, ng);
        quantize_one_group_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

// Stage 5A: 256-bit 8-group Bias-12 Unsigned-LUT AVX-VNNI dot (1 full 64B cache line / 128 weights per call!)
EXTENSA_FORCEINLINE __m256i dot8_vnni_u8(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8) {
#ifdef __AVXVNNI__
    __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0_ev, xe0);
    a0 = _mm256_dpbusd_epi32(a0, u0_od, xo0);
    __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1_ev, xe1);
    a1 = _mm256_dpbusd_epi32(a1, u1_od, xo1);
    const __m256i h = _mm256_hadd_epi32(a0, a1);
    const __m256i dots8 = _mm256_permute4x64_epi64(h, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm256_sub_epi32(dots8, bias8);
#else
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i s0 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u0_ev, xe0), _mm256_maddubs_epi16(u0_od, xo0)), kOnes16);
    const __m256i s1 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u1_ev, xe1), _mm256_maddubs_epi16(u1_od, xo1)), kOnes16);
    const __m256i h = _mm256_hadd_epi32(s0, s1);
    const __m256i dots8 = _mm256_permute4x64_epi64(h, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm256_sub_epi32(dots8, bias8);
#endif
}

EXTENSA_FORCEINLINE float hsum_m128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

EXTENSA_FORCEINLINE float hsum_m256(__m256 v) {
    return hsum_m128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

// 4-way vectorized horizontal sum of 4 __m256 accumulators -> __m128 {hsum(a0), hsum(a1), hsum(a2), hsum(a3)}.
EXTENSA_FORCEINLINE __m128 hsum4_m256(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 s01 = _mm256_hadd_ps(a0, a1);
    const __m256 s23 = _mm256_hadd_ps(a2, a3);
    const __m256 s = _mm256_hadd_ps(s01, s23);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

void quantize_split_bf16_q8_16_interleaved(const uint16_t* EXTENSA_RESTRICT x,
                                           uint32_t n,
                                           int8_t* EXTENSA_RESTRICT q_even,
                                           int8_t* EXTENSA_RESTRICT q_odd,
                                           int32_t* EXTENSA_RESTRICT bias12,
                                           float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = group_slot_interleaved(g, ng);
        quantize_one_group_bf16_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

void quantize_split_q8_16_interleaved(const float* EXTENSA_RESTRICT x,
                                      uint32_t n,
                                      int8_t* EXTENSA_RESTRICT q_even,
                                      int8_t* EXTENSA_RESTRICT q_odd,
                                      int32_t* EXTENSA_RESTRICT bias12,
                                      float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = group_slot_interleaved(g, ng);
        quantize_one_group_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

// Phase 12C V2 1-Row interleaved dot (handles arbitrary num_groups and linear tail when num_groups % 8 != 0)
template <bool FastScales = false, bool Sc6 = false>
inline float nvfp4_row_dot_v2_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                   const uint8_t* EXTENSA_RESTRICT w_scales,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   uint8_t base_u8 = 0u,
                                   uint32_t scale_g_off = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 acc8 = _mm256_setzero_ps();
    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F));
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256i d8 = dot8_v2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_interleaved_t<FastScales, Sc6>(w_scales, scale_g_off + g, base_u8);
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
        acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc8);
    }
    float total = hsum_m256(acc8);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    const float* f8 = fp8_lut();
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        const uint8_t sc_byte = Sc6 ? load_sc6_scalar(w_scales, scale_g_off + g, base_u8) : w_scales[scale_g_off + g];
        total += static_cast<float>(dot) * (f8[sc_byte] * x_scales[g]);
    }
    return total;
}

// Phase 12C V2 4-Row ILP dot: 16-wide F16C scale decode + zero-Port-5 interleaved dot + software prefetch + hsum4!
template <bool FastScales = false, bool Sc6 = false>
inline void nvfp4_row_dot4_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                   const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                   const uint8_t* EXTENSA_RESTRICT w2, const uint8_t* EXTENSA_RESTRICT s2,
                                   const uint8_t* EXTENSA_RESTRICT w3, const uint8_t* EXTENSA_RESTRICT s3,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   float out[4],
                                   uint8_t base0 = 0u,
                                   uint8_t base1 = 0u,
                                   uint8_t base2 = 0u,
                                   uint8_t base3 = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);

        __m256 wsc0, wsc1, wsc2, wsc3;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, wsc0, wsc1, base0, base1);
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, wsc2, wsc3, base2, base3);

#define DOT8_V2_STEP(W, WSC, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_v2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps((WSC), xsc), (ACC)); \
    } while (0)
        DOT8_V2_STEP(w0, wsc0, a0);
        DOT8_V2_STEP(w1, wsc1, a1);
        DOT8_V2_STEP(w2, wsc2, a2);
        DOT8_V2_STEP(w3, wsc3, a3);
#undef DOT8_V2_STEP
    }
    _mm_storeu_ps(out, hsum4_m256(a0, a1, a2, a3));
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        out[0] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w0 + g * 8u, s0, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base0, g);
        out[1] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w1 + g * 8u, s1, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base1, g);
        out[2] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w2 + g * 8u, s2, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base2, g);
        out[3] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w3 + g * 8u, s3, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem, base3, g);
    }
}

// Phase 12C V2 2-Row x K-Token microkernel (K in {1,2,3,4}) with 16-wide F16C scale decode + interleaved dot!
template <uint32_t K, bool FastScales = false, bool Sc6 = false>
inline void nvfp4_row_dot2_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                     const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                     const int8_t* EXTENSA_RESTRICT x_even_base,
                                     const int8_t* EXTENSA_RESTRICT x_odd_base,
                                     const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                     const float* EXTENSA_RESTRICT x_scales_base,
                                     const uint32_t* EXTENSA_RESTRICT tok_ids,
                                     uint32_t num_groups,
                                     float* EXTENSA_RESTRICT out0,
                                     float* EXTENSA_RESTRICT out1,
                                     uint8_t base0 = 0u,
                                     uint8_t base1 = 0u) {
    static_assert(K >= 1u && K <= 4u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        __m256 wsc0, wsc1;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, wsc0, wsc1, base0, base1);

        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }

        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u + 32u));
        const __m256i u1a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F));
        const __m256i u1a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F));
        const __m256i u1b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F));
        const __m256i u1b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w0 + g * 8u, s0, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base0, g);
            out1[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w1 + g * 8u, s1, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base1, g);
        }
    }
}

// Wave 1 1-Pass 1-Row x K-Token (K in {5,6,7,8}) V2 microkernel (kept for A/B comparison against K=4+3).
template <uint32_t K, bool FastScales = false, bool Sc6 = false>
inline void nvfp4_row_dot1_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0,
                                     const uint8_t* EXTENSA_RESTRICT s0,
                                     const int8_t* EXTENSA_RESTRICT x_even_base,
                                     const int8_t* EXTENSA_RESTRICT x_odd_base,
                                     const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                     const float* EXTENSA_RESTRICT x_scales_base,
                                     const uint32_t* EXTENSA_RESTRICT tok_ids,
                                     uint32_t num_groups,
                                     float* EXTENSA_RESTRICT out0,
                                     uint8_t base0 = 0u) {
    static_assert(K >= 5u && K <= 8u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        if (g + 24u < num_groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (g + 24u) * 8u), _MM_HINT_T0);
        }
        const __m256 wsc0 = decode_ue4m3_x8_interleaved_t<FastScales, Sc6>(s0, g, base0);
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(w0 + g * 8u, s0, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                              xb_p[k] + g, xs_p[k] + g, rem, base0, g);
        }
    }
}

// Single-row EXTENSA_FORCEINLINE 1-pass K in {5,6,7,8} core:
// Keeps kMask0F as memory operand & kLut256 live ONLY during nibble unpack so ALL 4 unpacked weight regs + wsc +
// K accumulators + 3 VNNI scratch regs fit inside 16 YMM registers (ZERO YMM stack spills on K=5,6,7,8!).
template <uint32_t K, bool FastScales, bool Sc6>
EXTENSA_FORCEINLINE void nvfp4_row_dot1_k43_single_v2_avx2(
    const uint8_t* EXTENSA_RESTRICT w_row,
    const uint8_t* EXTENSA_RESTRICT w_next,
    const uint8_t* EXTENSA_RESTRICT s_row,
    uint8_t base_u8,
    const int8_t* const* EXTENSA_RESTRICT xe_p,
    const int8_t* const* EXTENSA_RESTRICT xo_p,
    const int32_t* const* EXTENSA_RESTRICT xb_p,
    const float* const* EXTENSA_RESTRICT xs_p,
    uint32_t num_groups,
    float* EXTENSA_RESTRICT out_row) {
    static_assert(K >= 5u && K <= 8u);
    alignas(32) static const int8_t kLutData[32] = {
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
    alignas(32) static const int8_t kMask0FData[32] = {
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15};

    __m256 acc[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) acc[k] = _mm256_setzero_ps();

    const uint32_t ng_vec = num_groups & ~7u;
    for (uint32_t g = 0; g < ng_vec; g += 8u) {
        if (g + 24u < ng_vec) {
            _mm_prefetch(reinterpret_cast<const char*>(w_row + (g + 24u) * 8u), _MM_HINT_T0);
        } else if (w_next != nullptr) {
            _mm_prefetch(reinterpret_cast<const char*>(w_next + (g + 24u - ng_vec) * 8u), _MM_HINT_T0);
        }
        const __m256 wsc = decode_ue4m3_x8_interleaved_t<FastScales, Sc6>(s_row, g, base_u8);
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + g * 8u + 32u));
        const __m256i kMask = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask0FData));
        const __m256i kLut = _mm256_load_si256(reinterpret_cast<const __m256i*>(kLutData));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0a, kMask));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0b, kMask));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask));

        // Tile 1: k = 0..3, immediately followed by Tile 2: k = 4..K-1 on the exact same live YMM weight regs.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out_row[k] = hsum_m256(acc[k]);
    }
    if (ng_vec < num_groups) {
        const uint32_t rem = num_groups - ng_vec;
        for (uint32_t k = 0; k < K; ++k) {
            out_row[k] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(
                w_row + ng_vec * 8u, s_row, xe_p[k] + ng_vec * 8u, xo_p[k] + ng_vec * 8u,
                xb_p[k] + ng_vec, xs_p[k] + ng_vec, rem, base_u8, ng_vec);
        }
    }
}

// Wave 2 Register-Tiled K = 4 + (K - 4) 1-Pass AVX2 Microkernel (EXTENSA_CPU_K43_MICRO=1, K in {5,6,7,8}):
// 1) Computes K token pointers ONCE for BOTH rows (eliminates Wave 1's 2x 35-op pointer setup!).
// 2) Runs w0 (prefetching w1) then w1 in 1 pass over DDR5 with 0 scratch buffers, 0 lambda calls, 0 YMM spills!
// 3) 100% bit-exact (0.00e+00 diff) vs 2-pass and Wave 1 K=5..8!
template <uint32_t K, bool FastScales = false, bool Sc6 = false>
inline void nvfp4_row_dot2_k43_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                       const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                       const int8_t* EXTENSA_RESTRICT x_even_base,
                                       const int8_t* EXTENSA_RESTRICT x_odd_base,
                                       const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                       const float* EXTENSA_RESTRICT x_scales_base,
                                       const uint32_t* EXTENSA_RESTRICT tok_ids,
                                       uint32_t num_groups,
                                       float* EXTENSA_RESTRICT out0,
                                       float* EXTENSA_RESTRICT out1,
                                       uint8_t base0 = 0u,
                                       uint8_t base1 = 0u) {
    static_assert(K >= 5u && K <= 8u);
    const uint32_t x_stride_b = num_groups * 8u;
    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
    }

    nvfp4_row_dot1_k43_single_v2_avx2<K, FastScales, Sc6>(
        w0, w1, s0, base0, xe_p, xo_p, xb_p, xs_p, num_groups, out0);
    nvfp4_row_dot1_k43_single_v2_avx2<K, FastScales, Sc6>(
        w1, nullptr, s1, base1, xe_p, xo_p, xb_p, xs_p, num_groups, out1);
}

template <bool FastScales = false, bool Sc6 = false>
inline void nvfp4_row_dot2_multi_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                         const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                         const int8_t* EXTENSA_RESTRICT x_even_base,
                                         const int8_t* EXTENSA_RESTRICT x_odd_base,
                                         const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                         const float* EXTENSA_RESTRICT x_scales_base,
                                         const uint32_t* EXTENSA_RESTRICT tok_ids,
                                         uint32_t cnt,
                                         uint32_t num_groups,
                                         float* EXTENSA_RESTRICT out0,
                                         float* EXTENSA_RESTRICT out1,
                                         bool allow_onepass_k58 = true,
                                         bool allow_k43 = true,
                                         uint8_t base0 = 0u,
                                         uint8_t base1 = 0u) {
    uint32_t k = 0;
    if (allow_k43 && cnt >= 5u) {
        while (k + 8u <= cnt) {
            nvfp4_row_dot2_k43_v2_avx2<8u, FastScales, Sc6>(
                w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
            k += 8u;
        }
        const uint32_t rem = cnt - k;
        if (rem == 7u) {
            nvfp4_row_dot2_k43_v2_avx2<7u, FastScales, Sc6>(
                w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
            return;
        }
        if (rem == 6u) {
            nvfp4_row_dot2_k43_v2_avx2<6u, FastScales, Sc6>(
                w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
            return;
        }
        if (rem == 5u) {
            nvfp4_row_dot2_k43_v2_avx2<5u, FastScales, Sc6>(
                w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
            return;
        }
    } else if (allow_onepass_k58 && cnt >= 5u) {
        while (k + 8u <= cnt) {
            nvfp4_row_dot1_k_v2_avx2<8u, FastScales, Sc6>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<8u, FastScales, Sc6>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            k += 8u;
        }
        const uint32_t rem = cnt - k;
        if (rem == 7u) {
            nvfp4_row_dot1_k_v2_avx2<7u, FastScales, Sc6>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<7u, FastScales, Sc6>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
        if (rem == 6u) {
            nvfp4_row_dot1_k_v2_avx2<6u, FastScales, Sc6>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<6u, FastScales, Sc6>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
        if (rem == 5u) {
            nvfp4_row_dot1_k_v2_avx2<5u, FastScales, Sc6>(w0, s0, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out0 + k, base0);
            nvfp4_row_dot1_k_v2_avx2<5u, FastScales, Sc6>(w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                          tok_ids + k, num_groups, out1 + k, base1);
            return;
        }
    }
    while (k + 4u <= cnt) {
        nvfp4_row_dot2_k_v2_avx2<4u, FastScales, Sc6>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_row_dot2_k_v2_avx2<3u, FastScales, Sc6>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 2u) {
        nvfp4_row_dot2_k_v2_avx2<2u, FastScales, Sc6>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 1u) {
        nvfp4_row_dot2_k_v2_avx2<1u, FastScales, Sc6>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                      tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    }
}

// Phase 12C specialized Stage 6 down_proj for inter_size == 512 (ng == 32, 256B/row, 4 rows = 1 KB contiguous):
// Hoists constants across [r0, r1), fully unrolls g = 0,8,16,24, prefetches 8 rows ahead, uses hsum4 + FMADD!
template <bool FastScales = false, bool Sc6 = false>
inline void down_range_cnt1_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie,
                                    const int8_t* EXTENSA_RESTRICT io,
                                    const int32_t* EXTENSA_RESTRICT ib,
                                    const float* EXTENSA_RESTRICT is,
                                    float* EXTENSA_RESTRICT dst,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float w,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const __m128 vw = _mm_set1_ps(w);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    for (; row + 3u < r1; row += 4u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* w2 = w1 + kRowBytes;
        const uint8_t* w3 = w2 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        const uint8_t* s2 = s1 + kScStride;
        const uint8_t* s3 = s2 + kScStride;
        if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 384u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 640u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 768u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 896u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride + 64u), _MM_HINT_T0);
        }
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(),
               a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib + g));
            const __m256 xsc = _mm256_loadu_ps(is + g);
            __m256 ws0, ws1, ws2, ws3;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, ws2, ws3, base_u8, base_u8);
#define DOWN1_STEP(W, WS, A) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            const __m256i d8 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b8); \
            (A) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps((WS), xsc), (A)); \
        } while (0)
            DOWN1_STEP(w0, ws0, a0);
            DOWN1_STEP(w1, ws1, a1);
            DOWN1_STEP(w2, ws2, a2);
            DOWN1_STEP(w3, ws3, a3);
#undef DOWN1_STEP
        }
        const uint32_t dr = row - out_row_off;
        const __m128 sums = hsum4_m256(a0, a1, a2, a3);
        _mm_storeu_ps(dst + dr, _mm_fmadd_ps(sums, vw, _mm_loadu_ps(dst + dr)));
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        dst[row - out_row_off] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie, io, ib, is, kNg, base_u8) * w;
    }
}

// Phase 12C specialized Stage 6 down_proj for cnt == 2, inter_size == 512 (4 rows x 2 tokens = 8 YMM accs, zero spills!).
template <bool FastScales = false, bool Sc6 = false>
inline void down_range_cnt2_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie0,
                                    const int8_t* EXTENSA_RESTRICT io0,
                                    const int32_t* EXTENSA_RESTRICT ib0,
                                    const float* EXTENSA_RESTRICT is0,
                                    const int8_t* EXTENSA_RESTRICT ie1,
                                    const int8_t* EXTENSA_RESTRICT io1,
                                    const int32_t* EXTENSA_RESTRICT ib1,
                                    const float* EXTENSA_RESTRICT is1,
                                    float* EXTENSA_RESTRICT dst0,
                                    float* EXTENSA_RESTRICT dst1,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float wt0,
                                    float wt1,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const __m128 vw0 = _mm_set1_ps(wt0);
    const __m128 vw1 = _mm_set1_ps(wt1);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    for (; row + 3u < r1; row += 4u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* w2 = w1 + kRowBytes;
        const uint8_t* w3 = w2 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        const uint8_t* s2 = s1 + kScStride;
        const uint8_t* s3 = s2 + kScStride;
        if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 512u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 768u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
        }
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            __m256 ws0, ws1, ws2, ws3;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s2, s3, g, ws2, ws3, base_u8, base_u8);
#define DOWN2_STEP(W, WS, A0, A1) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u + 32u)); \
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib0 + g)); \
                const __m256 xs0 = _mm256_loadu_ps(is0 + g); \
                const __m256i d0 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b0); \
                (A0) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps((WS), xs0), (A0)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u + 32u)); \
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib1 + g)); \
                const __m256 xs1 = _mm256_loadu_ps(is1 + g); \
                const __m256i d1 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b1); \
                (A1) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps((WS), xs1), (A1)); \
            } \
        } while (0)
            DOWN2_STEP(w0, ws0, a00, a10);
            DOWN2_STEP(w1, ws1, a01, a11);
            DOWN2_STEP(w2, ws2, a02, a12);
            DOWN2_STEP(w3, ws3, a03, a13);
#undef DOWN2_STEP
        }
        const uint32_t dr = row - out_row_off;
        _mm_storeu_ps(dst0 + dr, _mm_fmadd_ps(hsum4_m256(a00, a01, a02, a03), vw0, _mm_loadu_ps(dst0 + dr)));
        _mm_storeu_ps(dst1 + dr, _mm_fmadd_ps(hsum4_m256(a10, a11, a12, a13), vw1, _mm_loadu_ps(dst1 + dr)));
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint32_t dr = row - out_row_off;
        dst0[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie0, io0, ib0, is0, kNg, base_u8) * wt0;
        dst1[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie1, io1, ib1, is1, kNg, base_u8) * wt1;
    }
}

// Specialized Stage 6 down_proj for cnt == 3, inter_size == 512 (heaviest CPU verify multiplicity when
// decode_pcie_min_cnt_ == 4!): 2 rows x 3 tokens = 6 YMM accumulators (zero spills!), unrolled ng==32,
// 16-wide F16C scale decode, 8-row software prefetch, vectorized hsum4 + scalar-safe aliased accum!
template <bool FastScales = false, bool Sc6 = false>
inline void down_range_cnt3_ng32_v2(const uint8_t* EXTENSA_RESTRICT d_base,
                                    const uint8_t* EXTENSA_RESTRICT s_base,
                                    const int8_t* EXTENSA_RESTRICT ie0,
                                    const int8_t* EXTENSA_RESTRICT io0,
                                    const int32_t* EXTENSA_RESTRICT ib0,
                                    const float* EXTENSA_RESTRICT is0,
                                    const int8_t* EXTENSA_RESTRICT ie1,
                                    const int8_t* EXTENSA_RESTRICT io1,
                                    const int32_t* EXTENSA_RESTRICT ib1,
                                    const float* EXTENSA_RESTRICT is1,
                                    const int8_t* EXTENSA_RESTRICT ie2,
                                    const int8_t* EXTENSA_RESTRICT io2,
                                    const int32_t* EXTENSA_RESTRICT ib2,
                                    const float* EXTENSA_RESTRICT is2,
                                    float* EXTENSA_RESTRICT dst0,
                                    float* EXTENSA_RESTRICT dst1,
                                    float* EXTENSA_RESTRICT dst2,
                                    uint32_t r0,
                                    uint32_t r1,
                                    float wt0,
                                    float wt1,
                                    float wt2,
                                    uint32_t out_row_off = 0u,
                                    uint8_t base_u8 = 0u) {
    const __m256i kLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    constexpr uint32_t kRowBytes = 256u;
    constexpr uint32_t kNg = 32u;
    constexpr uint32_t kScStride = Sc6 ? 24u : 32u;

    uint32_t row = r0;
    for (; row + 1u < r1; row += 2u) {
        const uint8_t* w0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* w1 = w0 + kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint8_t* s1 = s0 + kScStride;
        if (row + 8u < r1) {
            const uint8_t* pf = w0 + 8u * kRowBytes;
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 256u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + 384u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(s0 + 8u * kScStride), _MM_HINT_T0);
        }
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps(), a20 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t g = 0u; g < 32u; g += 8u) {
            __m256 ws0, ws1;
            decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(s0, s1, g, ws0, ws1, base_u8, base_u8);
#define DOWN3_STEP(W, WS, A0, A1, A2) do { \
            const __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
            const __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
            const __m256i u0e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r0v, kMask0F)); \
            const __m256i u0o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r0v, 4), kMask0F)); \
            const __m256i u1e = _mm256_shuffle_epi8(kLut, _mm256_and_si256(r1v, kMask0F)); \
            const __m256i u1o = _mm256_shuffle_epi8(kLut, _mm256_and_si256(_mm256_srli_epi16(r1v, 4), kMask0F)); \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie0 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io0 + g * 8u + 32u)); \
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib0 + g)); \
                const __m256 xs0 = _mm256_loadu_ps(is0 + g); \
                const __m256i d0 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b0); \
                (A0) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps((WS), xs0), (A0)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie1 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io1 + g * 8u + 32u)); \
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib1 + g)); \
                const __m256 xs1 = _mm256_loadu_ps(is1 + g); \
                const __m256i d1 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b1); \
                (A1) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps((WS), xs1), (A1)); \
            } \
            { \
                const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie2 + g * 8u)); \
                const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io2 + g * 8u)); \
                const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ie2 + g * 8u + 32u)); \
                const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(io2 + g * 8u + 32u)); \
                const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib2 + g)); \
                const __m256 xs2 = _mm256_loadu_ps(is2 + g); \
                const __m256i d2 = dot8_v2_interleaved(u0e, u0o, u1e, u1o, xe0, xo0, xe1, xo1, b2); \
                (A2) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_mul_ps((WS), xs2), (A2)); \
            } \
        } while (0)
            DOWN3_STEP(w0, ws0, a00, a10, a20);
            DOWN3_STEP(w1, ws1, a01, a11, a21);
#undef DOWN3_STEP
        }
        const uint32_t dr = row - out_row_off;
        dst0[dr] += hsum_m256(a00) * wt0;
        dst0[dr + 1u] += hsum_m256(a01) * wt0;
        dst1[dr] += hsum_m256(a10) * wt1;
        dst1[dr + 1u] += hsum_m256(a11) * wt1;
        dst2[dr] += hsum_m256(a20) * wt2;
        dst2[dr + 1u] += hsum_m256(a21) * wt2;
    }
    for (; row < r1; ++row) {
        const uint8_t* d0 = d_base + static_cast<size_t>(row) * kRowBytes;
        const uint8_t* s0 = s_base + static_cast<size_t>(row) * kScStride;
        const uint32_t dr = row - out_row_off;
        dst0[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie0, io0, ib0, is0, kNg, base_u8) * wt0;
        dst1[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie1, io1, ib1, is1, kNg, base_u8) * wt1;
        dst2[dr] += nvfp4_row_dot_v2_avx2<FastScales, Sc6>(d0, s0, ie2, io2, ib2, is2, kNg, base_u8) * wt2;
    }
}

// 1-Row 8-group 256-bit AVX-VNNI dot product (with clean tail for num_groups % 8 != 0)
inline float nvfp4_row_dot_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                const uint8_t* EXTENSA_RESTRICT w_scales,
                                const int8_t* EXTENSA_RESTRICT x_even,
                                const int8_t* EXTENSA_RESTRICT x_odd,
                                const int32_t* EXTENSA_RESTRICT x_bias12,
                                const float* EXTENSA_RESTRICT x_scales,
                                uint32_t num_groups) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 acc8 = _mm256_setzero_ps();
    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F));
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
#ifdef __AVXVNNI__
        const __m256i d8 = dot8_vnni_u8(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_avx2(w_scales + g);
#else
        const __m256i d8 = dot8_avx2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_interleaved_avx2(w_scales + g);
#endif
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
        acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc8);
    }
    float total = hsum_m256(acc8);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    const float* f8 = fp8_lut();
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        total += static_cast<float>(dot) * (f8[w_scales[g]] * x_scales[g]);
    }
    return total;
}

// 4-Row ILP 8-group 256-bit AVX-VNNI dot: loads x ONCE across 4 weight rows (zero spills, 256-bit FMA, branchless UE4M3!)
inline void nvfp4_row_dot4_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                const uint8_t* EXTENSA_RESTRICT w2, const uint8_t* EXTENSA_RESTRICT s2,
                                const uint8_t* EXTENSA_RESTRICT w3, const uint8_t* EXTENSA_RESTRICT s3,
                                const int8_t* EXTENSA_RESTRICT x_even,
                                const int8_t* EXTENSA_RESTRICT x_odd,
                                const int32_t* EXTENSA_RESTRICT x_bias12,
                                const float* EXTENSA_RESTRICT x_scales,
                                uint32_t num_groups,
                                float out[4]) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);

#ifdef __AVXVNNI__
#define DOT8_STEP(W, S, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_vnni_u8(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        const __m256 wsc = decode_ue4m3_x8_avx2((S) + g); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), (ACC)); \
    } while (0)
#else
#define DOT8_STEP(W, S, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_avx2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        const __m256 wsc = decode_ue4m3_x8_interleaved_avx2((S) + g); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), (ACC)); \
    } while (0)
#endif
        DOT8_STEP(w0, s0, a0);
        DOT8_STEP(w1, s1, a1);
        DOT8_STEP(w2, s2, a2);
        DOT8_STEP(w3, s3, a3);
#undef DOT8_STEP
    }
    out[0] = hsum_m256(a0);
    out[1] = hsum_m256(a1);
    out[2] = hsum_m256(a2);
    out[3] = hsum_m256(a3);
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        out[0] += nvfp4_row_dot_avx2(w0 + g * 8u, s0 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[1] += nvfp4_row_dot_avx2(w1 + g * 8u, s1 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[2] += nvfp4_row_dot_avx2(w2 + g * 8u, s2 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[3] += nvfp4_row_dot_avx2(w3 + g * 8u, s3 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
    }
}

// Stage 5A: Templated Zero-Spill 2-Row x K-Token (K in {1,2,3,4}) 8-group 256-bit AVX-VNNI microkernel!
// Holds all 2*K <= 8 YMM accumulators strictly in registers (zero stack spills!), unpacks weights ONCE per K tokens!
template <uint32_t K>
inline void nvfp4_row_dot2_k_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                  const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                  const int8_t* EXTENSA_RESTRICT x_even_base,
                                  const int8_t* EXTENSA_RESTRICT x_odd_base,
                                  const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                  const float* EXTENSA_RESTRICT x_scales_base,
                                  const uint32_t* EXTENSA_RESTRICT tok_ids,
                                  uint32_t num_groups,
                                  float* EXTENSA_RESTRICT out0,
                                  float* EXTENSA_RESTRICT out1) {
    static_assert(K >= 1u && K <= 4u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        // Unpack row 0 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#ifdef __AVXVNNI__
        const __m256 wsc0 = decode_ue4m3_x8_avx2(s0 + g);
#else
        const __m256 wsc0 = decode_ue4m3_x8_interleaved_avx2(s0 + g);
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
#ifdef __AVXVNNI__
            const __m256i d8 = dot8_vnni_u8(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i d8 = dot8_avx2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }

        // Unpack row 1 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens (x hot in L1!)
        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u + 32u));
        const __m256i u1a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F));
        const __m256i u1a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F));
        const __m256i u1b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F));
        const __m256i u1b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F));
#ifdef __AVXVNNI__
        const __m256 wsc1 = decode_ue4m3_x8_avx2(s1 + g);
#else
        const __m256 wsc1 = decode_ue4m3_x8_interleaved_avx2(s1 + g);
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
#ifdef __AVXVNNI__
            const __m256i d8 = dot8_vnni_u8(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i d8 = dot8_avx2_interleaved(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_avx2(w0 + g * 8u, s0 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
            out1[k] += nvfp4_row_dot_avx2(w1 + g * 8u, s1 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
        }
    }
}

// Dispatch wrapper for arbitrary cnt >= 1 using zero-spill K in {1,2,3,4} tiles!
inline void nvfp4_row_dot2_multi_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                      const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                      const int8_t* EXTENSA_RESTRICT x_even_base,
                                      const int8_t* EXTENSA_RESTRICT x_odd_base,
                                      const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                      const float* EXTENSA_RESTRICT x_scales_base,
                                      const uint32_t* EXTENSA_RESTRICT tok_ids,
                                      uint32_t cnt,
                                      uint32_t num_groups,
                                      float* EXTENSA_RESTRICT out0,
                                      float* EXTENSA_RESTRICT out1) {
    uint32_t k = 0;
    while (k + 4u <= cnt) {
        nvfp4_row_dot2_k_avx2<4u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_row_dot2_k_avx2<3u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 2u) {
        nvfp4_row_dot2_k_avx2<2u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 1u) {
        nvfp4_row_dot2_k_avx2<1u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    }
}

// Pre-unpack one NVFP4 weight row's 8-group AVX2 chunks into L1-resident unsigned LUT + UE4M3 scales
// so multi-token prefill tiles (cnt > 4) pay nibble shuffle & scale decode ONCE instead of per-4-tokens!
inline void unpack_nvfp4_row_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                  const uint8_t* EXTENSA_RESTRICT w_scales,
                                  uint32_t num_groups,
                                  uint8_t* EXTENSA_RESTRICT u_ev,
                                  uint8_t* EXTENSA_RESTRICT u_od,
                                  float* EXTENSA_RESTRICT wsc) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    for (uint32_t g = 0; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u_ev + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u_od + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u_ev + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u_od + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)));
#ifdef __AVXVNNI__
        _mm256_store_ps(wsc + g, decode_ue4m3_x8_avx2(w_scales + g));
#else
        _mm256_store_ps(wsc + g, decode_ue4m3_x8_interleaved_avx2(w_scales + g));
#endif
    }
}

template <uint32_t K>
inline void nvfp4_preunpacked_dot2_k_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                          const uint8_t* EXTENSA_RESTRICT u0_od,
                                          const float* EXTENSA_RESTRICT wsc0,
                                          const uint8_t* EXTENSA_RESTRICT u1_ev,
                                          const uint8_t* EXTENSA_RESTRICT u1_od,
                                          const float* EXTENSA_RESTRICT wsc1,
                                          const uint8_t* EXTENSA_RESTRICT w0_raw,
                                          const uint8_t* EXTENSA_RESTRICT s0_raw,
                                          const uint8_t* EXTENSA_RESTRICT w1_raw,
                                          const uint8_t* EXTENSA_RESTRICT s1_raw,
                                          const int8_t* EXTENSA_RESTRICT x_even_base,
                                          const int8_t* EXTENSA_RESTRICT x_odd_base,
                                          const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                          const float* EXTENSA_RESTRICT x_scales_base,
                                          const uint32_t* EXTENSA_RESTRICT tok_ids,
                                          uint32_t num_groups,
                                          float* EXTENSA_RESTRICT out0,
                                          float* EXTENSA_RESTRICT out1) {
    static_assert(K >= 1u && K <= 4u);
    const uint32_t x_stride_b = num_groups * 8u;
    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i u0a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u));
        const __m256i u0a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u));
        const __m256i u0b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u + 32u));
        const __m256i u0b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u + 32u));
        const __m256 ws0 = _mm256_load_ps(wsc0 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
#ifdef __AVXVNNI__
            const __m256i d8 = dot8_vnni_u8(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i d8 = dot8_avx2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws0, xsc), a0[k]);
        }

        const __m256i u1a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u));
        const __m256i u1a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u));
        const __m256i u1b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u + 32u));
        const __m256i u1b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u + 32u));
        const __m256 ws1 = _mm256_load_ps(wsc1 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
#ifdef __AVXVNNI__
            const __m256i d8 = dot8_vnni_u8(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i d8 = dot8_avx2_interleaved(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_avx2(w0_raw + g * 8u, s0_raw + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
            out1[k] += nvfp4_row_dot_avx2(w1_raw + g * 8u, s1_raw + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
        }
    }
}

inline void nvfp4_preunpacked_dot2_multi_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                              const uint8_t* EXTENSA_RESTRICT u0_od,
                                              const float* EXTENSA_RESTRICT wsc0,
                                              const uint8_t* EXTENSA_RESTRICT u1_ev,
                                              const uint8_t* EXTENSA_RESTRICT u1_od,
                                              const float* EXTENSA_RESTRICT wsc1,
                                              const uint8_t* EXTENSA_RESTRICT w0_raw,
                                              const uint8_t* EXTENSA_RESTRICT s0_raw,
                                              const uint8_t* EXTENSA_RESTRICT w1_raw,
                                              const uint8_t* EXTENSA_RESTRICT s1_raw,
                                              const int8_t* EXTENSA_RESTRICT x_even_base,
                                              const int8_t* EXTENSA_RESTRICT x_odd_base,
                                              const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                              const float* EXTENSA_RESTRICT x_scales_base,
                                              const uint32_t* EXTENSA_RESTRICT tok_ids,
                                              uint32_t cnt,
                                              uint32_t num_groups,
                                              float* EXTENSA_RESTRICT out0,
                                              float* EXTENSA_RESTRICT out1) {
    uint32_t k = 0;
    while (k + 4u <= cnt) {
        nvfp4_preunpacked_dot2_k_avx2<4u>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                          w0_raw, s0_raw, w1_raw, s1_raw,
                                          x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                          tok_ids + k, num_groups, out0 + k, out1 + k);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_preunpacked_dot2_k_avx2<3u>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                          w0_raw, s0_raw, w1_raw, s1_raw,
                                          x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                          tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 2u) {
        nvfp4_preunpacked_dot2_k_avx2<2u>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                          w0_raw, s0_raw, w1_raw, s1_raw,
                                          x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                          tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 1u) {
        nvfp4_preunpacked_dot2_k_avx2<1u>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                          w0_raw, s0_raw, w1_raw, s1_raw,
                                          x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                          tok_ids + k, num_groups, out0 + k, out1 + k);
    }
}

// Stage 57 V2 pre-unpack (2 rows at once with 16-wide F16C / fast scale decode + zero-Port-5 interleaved dot!)
template <bool FastScales = false, bool Sc6 = false>
inline void unpack_nvfp4_row2_v2_avx2(const uint8_t* EXTENSA_RESTRICT w0_data,
                                      const uint8_t* EXTENSA_RESTRICT w0_scales,
                                      const uint8_t* EXTENSA_RESTRICT w1_data,
                                      const uint8_t* EXTENSA_RESTRICT w1_scales,
                                      uint32_t num_groups,
                                      uint8_t* EXTENSA_RESTRICT u0_ev,
                                      uint8_t* EXTENSA_RESTRICT u0_od,
                                      float* EXTENSA_RESTRICT wsc0,
                                      uint8_t* EXTENSA_RESTRICT u1_ev,
                                      uint8_t* EXTENSA_RESTRICT u1_od,
                                      float* EXTENSA_RESTRICT wsc1,
                                      uint8_t base0 = 0u,
                                      uint8_t base1 = 0u) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    for (uint32_t g = 0; g + 7u < num_groups; g += 8u) {
        __m256 ws0, ws1;
        decode_ue4m3_x16_interleaved_t<FastScales, Sc6>(w0_scales, w1_scales, g, ws0, ws1, base0, base1);
        _mm256_store_ps(wsc0 + g, ws0);
        _mm256_store_ps(wsc1 + g, ws1);

        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_data + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_data + g * 8u + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_ev + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_od + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_ev + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u0_od + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F)));

        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_data + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_data + g * 8u + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_ev + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_od + g * 8u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_ev + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(u1_od + g * 8u + 32u),
                           _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F)));
    }
}

template <uint32_t K, bool Sc6 = false>
inline void nvfp4_preunpacked_dot2_k_v2_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                             const uint8_t* EXTENSA_RESTRICT u0_od,
                                             const float* EXTENSA_RESTRICT wsc0,
                                             const uint8_t* EXTENSA_RESTRICT u1_ev,
                                             const uint8_t* EXTENSA_RESTRICT u1_od,
                                             const float* EXTENSA_RESTRICT wsc1,
                                             const uint8_t* EXTENSA_RESTRICT w0_raw,
                                             const uint8_t* EXTENSA_RESTRICT s0_raw,
                                             const uint8_t* EXTENSA_RESTRICT w1_raw,
                                             const uint8_t* EXTENSA_RESTRICT s1_raw,
                                             const int8_t* EXTENSA_RESTRICT x_even_base,
                                             const int8_t* EXTENSA_RESTRICT x_odd_base,
                                             const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                             const float* EXTENSA_RESTRICT x_scales_base,
                                             const uint32_t* EXTENSA_RESTRICT tok_ids,
                                             uint32_t num_groups,
                                             float* EXTENSA_RESTRICT out0,
                                             float* EXTENSA_RESTRICT out1,
                                             uint8_t base0 = 0u,
                                             uint8_t base1 = 0u) {
    static_assert(K >= 1u && K <= 4u);
    const uint32_t x_stride_b = num_groups * 8u;
    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i u0a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u));
        const __m256i u0a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u));
        const __m256i u0b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_ev + g * 8u + 32u));
        const __m256i u0b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u0_od + g * 8u + 32u));
        const __m256 ws0 = _mm256_load_ps(wsc0 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws0, xsc), a0[k]);
        }

        const __m256i u1a_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u));
        const __m256i u1a_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u));
        const __m256i u1b_ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_ev + g * 8u + 32u));
        const __m256i u1b_od = _mm256_load_si256(reinterpret_cast<const __m256i*>(u1_od + g * 8u + 32u));
        const __m256 ws1 = _mm256_load_ps(wsc1 + g);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_v2_interleaved(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(ws1, xsc), a1[k]);
        }
    }
    if constexpr (K == 4u) {
        _mm_storeu_ps(out0, hsum4_m256(a0[0], a0[1], a0[2], a0[3]));
        _mm_storeu_ps(out1, hsum4_m256(a1[0], a1[1], a1[2], a1[3]));
    } else {
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] = hsum_m256(a0[k]);
            out1[k] = hsum_m256(a1[k]);
        }
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_v2_avx2<false, Sc6>(w0_raw + g * 8u, s0_raw, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                         xb_p[k] + g, xs_p[k] + g, rem, base0, g);
            out1[k] += nvfp4_row_dot_v2_avx2<false, Sc6>(w1_raw + g * 8u, s1_raw, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                                         xb_p[k] + g, xs_p[k] + g, rem, base1, g);
        }
    }
}

template <bool Sc6 = false>
inline void nvfp4_preunpacked_dot2_multi_v2_avx2(const uint8_t* EXTENSA_RESTRICT u0_ev,
                                                 const uint8_t* EXTENSA_RESTRICT u0_od,
                                                 const float* EXTENSA_RESTRICT wsc0,
                                                 const uint8_t* EXTENSA_RESTRICT u1_ev,
                                                 const uint8_t* EXTENSA_RESTRICT u1_od,
                                                 const float* EXTENSA_RESTRICT wsc1,
                                                 const uint8_t* EXTENSA_RESTRICT w0_raw,
                                                 const uint8_t* EXTENSA_RESTRICT s0_raw,
                                                 const uint8_t* EXTENSA_RESTRICT w1_raw,
                                                 const uint8_t* EXTENSA_RESTRICT s1_raw,
                                                 const int8_t* EXTENSA_RESTRICT x_even_base,
                                                 const int8_t* EXTENSA_RESTRICT x_odd_base,
                                                 const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                                 const float* EXTENSA_RESTRICT x_scales_base,
                                                 const uint32_t* EXTENSA_RESTRICT tok_ids,
                                                 uint32_t cnt,
                                                 uint32_t num_groups,
                                                 float* EXTENSA_RESTRICT out0,
                                                 float* EXTENSA_RESTRICT out1,
                                                 uint8_t base0 = 0u,
                                                 uint8_t base1 = 0u) {
    uint32_t k = 0;
    while (k + 4u <= cnt) {
        nvfp4_preunpacked_dot2_k_v2_avx2<4u, Sc6>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<3u, Sc6>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 2u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<2u, Sc6>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    } else if (rem == 1u) {
        nvfp4_preunpacked_dot2_k_v2_avx2<1u, Sc6>(u0_ev, u0_od, wsc0, u1_ev, u1_od, wsc1,
                                                  w0_raw, s0_raw, w1_raw, s1_raw,
                                                  x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                                  tok_ids + k, num_groups, out0 + k, out1 + k, base0, base1);
    }
}

// Fused Gate + Up 8-group 256-bit AVX-VNNI dot (1 token, loads x ONCE for gate + up!)
inline void nvfp4_gate_up_dot_avx2(const uint8_t* EXTENSA_RESTRICT g_data,
                                   const uint8_t* EXTENSA_RESTRICT g_scales,
                                   const uint8_t* EXTENSA_RESTRICT u_data,
                                   const uint8_t* EXTENSA_RESTRICT u_scales,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   float& out_g,
                                   float& out_u) {
    const uint32_t tok0 = 0u;
    nvfp4_row_dot2_k_avx2<1u>(g_data, g_scales, u_data, u_scales,
                              x_even, x_odd, x_bias12, x_scales,
                              &tok0, num_groups, &out_g, &out_u);
}

void pin_thread_to_cpu(uint32_t cpu_idx) {
    extensa::compat::pin_thread_to_cpu(cpu_idx);
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
inline void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t& eax, uint32_t& ebx, uint32_t& ecx, uint32_t& edx) {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<uint32_t>(regs[0]);
    ebx = static_cast<uint32_t>(regs[1]);
    ecx = static_cast<uint32_t>(regs[2]);
    edx = static_cast<uint32_t>(regs[3]);
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    eax = a;
    ebx = b;
    ecx = c;
    edx = d;
#endif
}

inline uint32_t cpuid_max_leaf() {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    return static_cast<uint32_t>(regs[0]);
#else
    return static_cast<uint32_t>(__get_cpuid_max(0, nullptr));
#endif
}

inline uint64_t read_tsc_fast() {
    return __rdtsc();
}

#if defined(_MSC_VER) && _MSC_VER >= 1922
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>* addr, uint64_t seen, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) == seen) {
        // State 1 = C0.1 (fast ~1.5 us wake on cache-line store with low power draw & zero C0.2 tail jitter)
        (void) _umwait(1u, deadline_tsc);
    }
}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>* addr, uint32_t expected, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) < expected) {
        (void) _umwait(1u, deadline_tsc);
    }
}
inline void waitpkg_tpause_c02(uint64_t deadline_tsc) {
    // State 0 = C0.2 (deeper power savings for single-thread Core 0 CUDA polling; drops Core 0 by ~20-26 C!)
    (void) _tpause(0u, deadline_tsc);
}
#define EXTENSA_HAS_WAITPKG_INTRIN 1
#elif (defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9)
__attribute__((target("waitpkg")))
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>* addr, uint64_t seen, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) == seen) {
        // State 1 = C0.1 (fast ~1.5 us wake on cache-line store with low power draw & zero C0.2 tail jitter)
        (void) _umwait(1u, deadline_tsc);
    }
}
__attribute__((target("waitpkg")))
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>* addr, uint32_t expected, uint64_t deadline_tsc) {
    _umonitor(const_cast<void*>(static_cast<const void*>(addr)));
    if (addr->load(std::memory_order_acquire) < expected) {
        (void) _umwait(1u, deadline_tsc);
    }
}
__attribute__((target("waitpkg")))
inline void waitpkg_tpause_c02(uint64_t deadline_tsc) {
    // State 0 = C0.2 (deeper power savings for single-thread Core 0 CUDA polling; drops Core 0 by ~20-26 C!)
    (void) _tpause(0u, deadline_tsc);
}
#define EXTENSA_HAS_WAITPKG_INTRIN 1
#else
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>*, uint64_t, uint64_t) {
    _mm_pause();
}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>*, uint32_t, uint64_t) {
    _mm_pause();
}
inline void waitpkg_tpause_c02(uint64_t) {
    _mm_pause();
}
#define EXTENSA_HAS_WAITPKG_INTRIN 0
#endif

uint64_t query_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        const uint32_t max_leaf = cpuid_max_leaf();
        if (max_leaf >= 0x15u) {
            uint32_t denom = 0, num = 0, crystal_hz = 0, edx = 0;
            query_cpuid(0x15u, 0u, denom, num, crystal_hz, edx);
            if (denom > 0u && num > 0u && crystal_hz > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal_hz) * static_cast<uint64_t>(num)) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) {
                    return std::max<uint64_t>(500ull, hz / 1000000ull);
                }
            }
        }
        if (max_leaf >= 0x16u) {
            uint32_t base_mhz = 0, max_mhz = 0, bus_mhz = 0, edx = 0;
            query_cpuid(0x16u, 0u, base_mhz, max_mhz, bus_mhz, edx);
            const uint32_t mhz = base_mhz & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) {
                return static_cast<uint64_t>(mhz);
            }
        }
        // Portable fallback (e.g. AMD Zen where CPUID leaf 0x15/0x16 are 0): quick 2 ms calibration once per process.
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = read_tsc_fast();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t c1 = read_tsc_fast();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us > 100.0 && c1 > c0) {
            return std::clamp<uint64_t>(static_cast<uint64_t>((c1 - c0) / us), 500ull, 10000ull);
        }
        return 3000ull;
    }();
    return cached;
}
#else
inline uint64_t read_tsc_fast() { return 0; }
inline void waitpkg_umwait_epoch(const std::atomic<uint64_t>*, uint64_t, uint64_t) {}
inline void waitpkg_umwait_u32_lt(const std::atomic<uint32_t>*, uint32_t, uint64_t) {}
inline void waitpkg_tpause_c02(uint64_t) {}
inline uint64_t query_tsc_per_us() { return 3000ull; }
#define EXTENSA_HAS_WAITPKG_INTRIN 0
#endif

// Cached low-power CUDA wait toggle (-1 = uninitialized, 0 = disabled, 1 = enabled),
// hybrid P-core spin toggle, and P-core busy-spin window (EXTENSA_PCORE_SPIN_US, default 35 us).
// Refreshed in CpuNvfp4Pool::init() so env overrides in tests take effect immediately.
std::atomic<int> g_low_power_cuda_wait{-1};
std::atomic<int> g_hybrid_cuda_wait{-1};
std::atomic<uint32_t> g_pcore_spin_us{35u};

uint32_t read_pcore_spin_us_env() {
    if (const char* env_ps = std::getenv("EXTENSA_PCORE_SPIN_US"); env_ps && env_ps[0] != '\0') {
        const int v = std::atoi(env_ps);
        if (v >= 0 && v <= 20000) return static_cast<uint32_t>(v);
    }
    return 35u;
}

#ifndef _WIN32
bool cpu_has_l3_cache(uint32_t cpu_id) {
    const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cache/index3/size";
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    return static_cast<bool>(std::getline(ifs, line)) && !line.empty();
}
#endif

}  // namespace

bool ue4m3_scales_all_normal(const uint8_t* scales, size_t nbytes) {
    if (scales == nullptr || nbytes == 0u) return true;
    size_t i = 0u;
    const __m256i kEight = _mm256_set1_epi8(8);
    const __m256i kNan = _mm256_set1_epi8(0x7F);
    __m256i any_bad = _mm256_setzero_si256();
    for (; i + 31u < nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + i));
        // Signed comparison: (8 > v) is true for ALL bytes in [0x00..0x07] AND [0x80..0xFF]!
        // Combined with (v == 0x7F), catches every byte outside [0x08..0x7E] in 2 SIMD ops/32B!
        const __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi8(kEight, v), _mm256_cmpeq_epi8(v, kNan));
        any_bad = _mm256_or_si256(any_bad, bad);
    }
    if (!_mm256_testz_si256(any_bad, any_bad)) return false;
    for (; i < nbytes; ++i) {
        const uint8_t b = scales[i];
        if (b < 0x08u || b > 0x7Eu) return false;
    }
    return true;
}

Sc6ScanResult sc6_scan_scales(const uint8_t* scales, size_t nbytes) {
    Sc6ScanResult res{};
    if (scales == nullptr || nbytes == 0u) {
        res.fits_sc6 = true;
        res.all_normal = true;
        return res;
    }
    size_t i = 0u;
    __m256i vmin = _mm256_set1_epi8(static_cast<char>(0xFFu));
    __m256i vmax = _mm256_setzero_si256();
    for (; i + 31u < nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + i));
        vmin = _mm256_min_epu8(vmin, v);
        vmax = _mm256_max_epu8(vmax, v);
    }
    alignas(32) uint8_t mn_arr[32], mx_arr[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(mn_arr), vmin);
    _mm256_store_si256(reinterpret_cast<__m256i*>(mx_arr), vmax);
    uint8_t mn = 0xFFu;
    uint8_t mx = 0x00u;
    if (i > 0u) {
        for (int k = 0; k < 32; ++k) {
            if (mn_arr[k] < mn) mn = mn_arr[k];
            if (mx_arr[k] > mx) mx = mx_arr[k];
        }
    }
    for (; i < nbytes; ++i) {
        if (scales[i] < mn) mn = scales[i];
        if (scales[i] > mx) mx = scales[i];
    }
    res.min_val = mn;
    res.max_val = mx;
    res.fits_sc6 = (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn)) <= 63u;
    res.all_normal = (mn >= 0x08u && mx <= 0x7Eu);
    return res;
}

void sc6_pack_scales(const uint8_t* src_u8, size_t n_scales, uint8_t base_u8, uint8_t* dst_sc6) {
    if (src_u8 == nullptr || dst_sc6 == nullptr || n_scales == 0u) return;
    size_t i = 0u;
    size_t o = 0u;
    for (; i + 3u < n_scales; i += 4u, o += 3u) {
        const uint32_t v0 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 0u] - base_u8)) & 0x3Fu;
        const uint32_t v1 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 1u] - base_u8)) & 0x3Fu;
        const uint32_t v2 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 2u] - base_u8)) & 0x3Fu;
        const uint32_t v3 = static_cast<uint32_t>(static_cast<uint8_t>(src_u8[i + 3u] - base_u8)) & 0x3Fu;
        const uint32_t w24 = v0 | (v1 << 6) | (v2 << 12) | (v3 << 18);
        dst_sc6[o + 0u] = static_cast<uint8_t>(w24 & 0xFFu);
        dst_sc6[o + 1u] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
        dst_sc6[o + 2u] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
    }
}

void sc6_unpack_scales(const uint8_t* src_sc6, size_t n_scales, uint8_t base_u8, uint8_t* dst_u8) {
    if (src_sc6 == nullptr || dst_u8 == nullptr || n_scales == 0u) return;
    size_t i = 0u;
    size_t o = 0u;
    for (; o + 3u < n_scales; i += 3u, o += 4u) {
        const uint32_t w24 = static_cast<uint32_t>(src_sc6[i + 0u])
                           | (static_cast<uint32_t>(src_sc6[i + 1u]) << 8)
                           | (static_cast<uint32_t>(src_sc6[i + 2u]) << 16);
        dst_u8[o + 0u] = static_cast<uint8_t>((w24 & 0x3Fu) + base_u8);
        dst_u8[o + 1u] = static_cast<uint8_t>(((w24 >> 6) & 0x3Fu) + base_u8);
        dst_u8[o + 2u] = static_cast<uint8_t>(((w24 >> 12) & 0x3Fu) + base_u8);
        dst_u8[o + 3u] = static_cast<uint8_t>(((w24 >> 18) & 0x3Fu) + base_u8);
    }
}

bool pack_expert_slot_sc6(uint8_t* sc6_slot,
                          const uint8_t* gate_scales_u8,
                          uint64_t gate_scale_u8_bytes,
                          uint64_t sc6_gate_scale_off,
                          const uint8_t* up_scales_u8,
                          uint64_t up_scale_u8_bytes,
                          uint64_t sc6_up_scale_off,
                          const uint8_t* down_scales_u8,
                          uint64_t down_scale_u8_bytes,
                          uint64_t sc6_down_scale_off,
                          uint64_t sc6_meta_off) {
    if ((gate_scale_u8_bytes & 3ull) != 0ull || (up_scale_u8_bytes & 3ull) != 0ull ||
        (down_scale_u8_bytes & 3ull) != 0ull) {
        return false;
    }
    const Sc6ScanResult sg = sc6_scan_scales(gate_scales_u8, static_cast<size_t>(gate_scale_u8_bytes));
    const Sc6ScanResult su = sc6_scan_scales(up_scales_u8, static_cast<size_t>(up_scale_u8_bytes));
    const Sc6ScanResult sd = sc6_scan_scales(down_scales_u8, static_cast<size_t>(down_scale_u8_bytes));
    if (!sg.fits_sc6 || !su.fits_sc6 || !sd.fits_sc6) {
        return false;
    }
    sc6_pack_scales(gate_scales_u8, static_cast<size_t>(gate_scale_u8_bytes), sg.min_val, sc6_slot + sc6_gate_scale_off);
    sc6_pack_scales(up_scales_u8, static_cast<size_t>(up_scale_u8_bytes), su.min_val, sc6_slot + sc6_up_scale_off);
    sc6_pack_scales(down_scales_u8, static_cast<size_t>(down_scale_u8_bytes), sd.min_val, sc6_slot + sc6_down_scale_off);
    auto* meta = reinterpret_cast<ExpertMetaPod*>(sc6_slot + sc6_meta_off);
    uint32_t flags = kExpertScaleFlagsMagic | kExpertScalePackedSc6;
    if (sg.all_normal) flags |= kExpertScaleFastGate;
    if (su.all_normal) flags |= kExpertScaleFastUp;
    if (sd.all_normal) flags |= kExpertScaleFastDown;
    meta->scale_flags = flags;
    meta->sc6_bases = static_cast<uint32_t>(sg.min_val)
                    | (static_cast<uint32_t>(su.min_val) << 8)
                    | (static_cast<uint32_t>(sd.min_val) << 16)
                    | kExpertSc6BasesTag;
    meta->outlier_scales_ptr = 0ull;
    return true;
}

void stamp_expert_sc6_outlier(uint8_t* sc6_slot,
                              uint64_t sc6_meta_off,
                              const uint8_t* outlier_scales_u8_contiguous,
                              uint64_t gate_scale_u8_bytes,
                              uint64_t up_scale_u8_bytes,
                              uint64_t down_scale_u8_bytes) {
    auto* meta = reinterpret_cast<ExpertMetaPod*>(sc6_slot + sc6_meta_off);
    uint32_t flags = kExpertScaleFlagsMagic | kExpertScaleOutlierCpuOnly;
    if (outlier_scales_u8_contiguous != nullptr) {
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous, static_cast<size_t>(gate_scale_u8_bytes))) {
            flags |= kExpertScaleFastGate;
        }
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous + gate_scale_u8_bytes,
                                    static_cast<size_t>(up_scale_u8_bytes))) {
            flags |= kExpertScaleFastUp;
        }
        if (ue4m3_scales_all_normal(outlier_scales_u8_contiguous + gate_scale_u8_bytes + up_scale_u8_bytes,
                                    static_cast<size_t>(down_scale_u8_bytes))) {
            flags |= kExpertScaleFastDown;
        }
    }
    meta->scale_flags = flags;
    meta->sc6_bases = 0u;
    meta->outlier_scales_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(outlier_scales_u8_contiguous));
}

uint32_t stamp_expert_scale_flags(uint8_t* host_slot,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off) {
    uint32_t flags = kExpertScaleFlagsMagic;
    if (ue4m3_scales_all_normal(host_slot + gate_scale_off, static_cast<size_t>(gate_scale_bytes))) {
        flags |= kExpertScaleFastGate;
    }
    if (ue4m3_scales_all_normal(host_slot + up_scale_off, static_cast<size_t>(up_scale_bytes))) {
        flags |= kExpertScaleFastUp;
    }
    if (ue4m3_scales_all_normal(host_slot + down_scale_off, static_cast<size_t>(down_scale_bytes))) {
        flags |= kExpertScaleFastDown;
    }
    auto* meta = reinterpret_cast<ExpertMetaPod*>(host_slot + meta_off);
    meta->scale_flags = flags;
    return flags;
}

void stamp_all_expert_scale_flags(uint8_t* host_base,
                                  uint64_t slot_stride,
                                  uint32_t num_experts,
                                  uint64_t gate_scale_off,
                                  uint64_t gate_scale_bytes,
                                  uint64_t up_scale_off,
                                  uint64_t up_scale_bytes,
                                  uint64_t down_scale_off,
                                  uint64_t down_scale_bytes,
                                  uint64_t meta_off,
                                  uint32_t num_threads,
                                  uint32_t* out_fast_tensors) {
    if (host_base == nullptr || num_experts == 0u) {
        if (out_fast_tensors) *out_fast_tensors = 0u;
        return;
    }
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t nt = (num_threads > 0u)
                            ? std::clamp(num_threads, 1u, std::min(hw, num_experts))
                            : std::min<uint32_t>({10u, hw, num_experts});
    std::atomic<uint32_t> fast_count{0u};
    auto worker = [&](uint32_t t0, uint32_t t1) {
        uint32_t local_fast = 0u;
        for (uint32_t e = t0; e < t1; ++e) {
            const uint32_t fl = stamp_expert_scale_flags(
                host_base + static_cast<uint64_t>(e) * slot_stride,
                gate_scale_off, gate_scale_bytes,
                up_scale_off, up_scale_bytes,
                down_scale_off, down_scale_bytes,
                meta_off);
            local_fast += ((fl & kExpertScaleFastGate) ? 1u : 0u) +
                          ((fl & kExpertScaleFastUp) ? 1u : 0u) +
                          ((fl & kExpertScaleFastDown) ? 1u : 0u);
        }
        fast_count.fetch_add(local_fast, std::memory_order_relaxed);
    };
    if (nt <= 1u || num_experts < 64u) {
        worker(0u, num_experts);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(nt - 1u);
        for (uint32_t ti = 1u; ti < nt; ++ti) {
            const uint32_t e0 = (num_experts * ti) / nt;
            const uint32_t e1 = (num_experts * (ti + 1u)) / nt;
            ts.emplace_back(worker, e0, e1);
        }
        worker(0u, num_experts / nt);
        for (auto& t : ts) t.join();
    }
    if (out_fast_tensors) *out_fast_tensors = fast_count.load(std::memory_order_relaxed);
}

bool cpu_supports_waitpkg() {
    static const bool supported = []() -> bool {
#if EXTENSA_HAS_WAITPKG_INTRIN
        if (cpuid_max_leaf() < 7u) return false;
        uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
        query_cpuid(7u, 0u, eax, ebx, ecx, edx);
        return (ecx & (1u << 5)) != 0u;
#else
        return false;
#endif
    }();
    return supported;
}

CpuSpinMode parse_cpu_spin_mode(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return CpuSpinMode::Auto;
    std::string s(env_val);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "legacy") return CpuSpinMode::Legacy;
    if (s == "tpause" || s == "umwait" || s == "waitpkg") return CpuSpinMode::Tpause;
    if (s == "short") return CpuSpinMode::Short;
    if (s == "hybrid") return CpuSpinMode::Hybrid;
    return CpuSpinMode::Auto;
}

bool cpu_low_power_cuda_wait_enabled() {
    int v = g_low_power_cuda_wait.load(std::memory_order_relaxed);
    if (v < 0) {
        const CpuSpinMode m = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
        v = (m != CpuSpinMode::Legacy && cpu_supports_waitpkg()) ? 1 : 0;
        g_low_power_cuda_wait.store(v, std::memory_order_relaxed);
        g_hybrid_cuda_wait.store((m == CpuSpinMode::Auto || m == CpuSpinMode::Hybrid) ? 1 : 0,
                                 std::memory_order_relaxed);
        g_pcore_spin_us.store(read_pcore_spin_us_env(), std::memory_order_relaxed);
    }
    return v != 0;
}

void cpu_low_power_cuda_wait_step(uint32_t poll_iter) {
    const uint64_t tpu = query_tsc_per_us();
    int hyb = g_hybrid_cuda_wait.load(std::memory_order_relaxed);
    if (hyb < 0) {
        const CpuSpinMode m = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
        hyb = (m == CpuSpinMode::Auto || m == CpuSpinMode::Hybrid) ? 1 : 0;
        g_hybrid_cuda_wait.store(hyb, std::memory_order_relaxed);
        g_pcore_spin_us.store(read_pcore_spin_us_env(), std::memory_order_relaxed);
    }
    if (hyb != 0) {
        // Hybrid P-core short-spin: keep Core 0 P-core boosted across tight inter-layer CUDA waits
        // for EXTENSA_PCORE_SPIN_US (default 35 us) before entering TPAUSE C0.2 on longer waits.
        thread_local uint64_t t_wait_start_tsc = 0ull;
        const uint64_t now = read_tsc_fast();
        if (poll_iter == 0u) t_wait_start_tsc = now;
        const uint64_t spin_us = static_cast<uint64_t>(g_pcore_spin_us.load(std::memory_order_relaxed));
        if (spin_us > 0ull && (now - t_wait_start_tsc) < spin_us * tpu) {
            _mm_pause();
            return;
        }
    } else if (poll_iter < 32u) {
        // Legacy pure-Tpause mode: short hot poll (~10-15 us) for almost-complete GPU events
        _mm_pause();
        return;
    }
    // WaitPkg TPAUSE C0.2: 4 us steps for inter-layer GPU waits (~200 us, ~2 us avg wake),
    // 10 us steps for multi-ms draft/lm_head waits, 25 us steps for >5 ms prefill waits.
    const uint64_t step_us = (poll_iter < 100u) ? 4ull : ((poll_iter < 600u) ? 10ull : 25ull);
    waitpkg_tpause_c02(read_tsc_fast() + step_us * tpu);
}

std::vector<uint32_t> parse_cpu_list_string(const std::string& text) {
    constexpr uint32_t kMaxCpuId = 4096u;
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() &&
               (text[i] == ',' || text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
            ++i;
        }
        if (i >= text.size()) break;
        size_t j = i;
        while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
        if (j == i) break;
        uint32_t a = 0u;
        const auto res_a = std::from_chars(text.data() + i, text.data() + j, a);
        const bool a_ok = (res_a.ec == std::errc() && a <= kMaxCpuId);
        if (j < text.size() && text[j] == '-') {
            const size_t k = j + 1;
            size_t m = k;
            while (m < text.size() && text[m] >= '0' && text[m] <= '9') ++m;
            if (m > k) {
                uint32_t b = 0u;
                const auto res_b = std::from_chars(text.data() + k, text.data() + m, b);
                if (a_ok && res_b.ec == std::errc() && b >= a && b <= kMaxCpuId) {
                    for (uint32_t c = a; c <= b; ++c) out.push_back(c);
                } else if (a_ok) {
                    out.push_back(a);
                }
                i = m;
                continue;
            }
        }
        if (a_ok) {
            out.push_back(a);
        }
        i = j;
    }
    return out;
}

std::vector<uint32_t> select_one_per_physical_core(const std::vector<uint32_t>& candidates,
                                                   const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    uint32_t max_id = 0;
    for (uint32_t c : candidates) max_id = std::max(max_id, c);
    for (const auto& sibs : siblings_by_cpu) {
        for (uint32_t s : sibs) max_id = std::max(max_id, s);
    }

    std::vector<uint8_t> claimed(static_cast<size_t>(max_id) + 1u, 0u);
    std::vector<uint32_t> selected;
    selected.reserve(candidates.size());

    for (uint32_t c : candidates) {
        if (claimed[c]) continue;
        selected.push_back(c);
        claimed[c] = 1u;
        if (c < siblings_by_cpu.size()) {
            for (uint32_t sib : siblings_by_cpu[c]) {
                claimed[sib] = 1u;
            }
        }
    }
    return selected;
}

CpuTopologyPlan build_cpu_topology_plan(uint32_t hw,
                                        const std::vector<uint32_t>& p_cores,
                                        const std::vector<uint32_t>& e_cores,
                                        const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    hw = std::max<uint32_t>(1u, hw);
    CpuTopologyPlan plan;

    std::vector<uint32_t> candidates;
    if (!p_cores.empty()) {
        candidates.reserve(p_cores.size() + e_cores.size());
        candidates.insert(candidates.end(), p_cores.begin(), p_cores.end());
        candidates.insert(candidates.end(), e_cores.begin(), e_cores.end());
    } else {
        candidates.reserve(hw);
        for (uint32_t c = 0; c < hw; ++c) candidates.push_back(c);
    }

    plan.physical_cpus = select_one_per_physical_core(candidates, siblings_by_cpu);
    if (!p_cores.empty() && !e_cores.empty()) {
        plan.p_core_count = static_cast<uint32_t>(select_one_per_physical_core(p_cores, siblings_by_cpu).size());
    } else {
        plan.p_core_count = 0u;
    }
    if (plan.physical_cpus.empty()) {
        for (uint32_t c = 0; c < hw; ++c) plan.physical_cpus.push_back(c);
    }

    uint32_t max_id = hw - 1u;
    for (uint32_t c : plan.physical_cpus) max_id = std::max(max_id, c);
    for (uint32_t c : candidates) max_id = std::max(max_id, c);

    std::vector<uint8_t> added(static_cast<size_t>(max_id) + 1u, 0u);
    plan.all_cpus.reserve(std::max<size_t>(hw, plan.physical_cpus.size()));
    auto push_unique = [&](uint32_t c) {
        if (c < added.size() && !added[c]) {
            added[c] = 1u;
            plan.all_cpus.push_back(c);
        }
    };
    for (uint32_t c : plan.physical_cpus) push_unique(c);
    for (uint32_t c : candidates) push_unique(c);
    for (uint32_t c = 0; c < hw; ++c) push_unique(c);

    constexpr uint32_t kMaxDefaultThreads = 16u;
    const uint32_t phys = static_cast<uint32_t>(plan.physical_cpus.size());
    if (phys >= hw && hw >= 4u) {
        // Non-SMT, non-hybrid (or sysfs topology unavailable): leave 1 core for OS/CUDA headroom.
        plan.default_threads = std::min<uint32_t>(phys - 1u, kMaxDefaultThreads);
    } else {
        // Intel hybrid (LP-E cores provide headroom) or SMT (idle siblings provide headroom): 1 worker per physical core.
        plan.default_threads = std::clamp(phys, 1u, kMaxDefaultThreads);
    }
    // Arrow Lake / Intel hybrid active default: P + min(4, E/2) (e.g. 6P+4E = 10T on Core Ultra 7 255H),
    // avoiding 2nd E-core cluster ring/DDR5 contention while keeping full P+E pool ready for online auto-probe.
    const uint32_t e_phys = (plan.p_core_count > 0u && phys > plan.p_core_count)
                                ? (phys - plan.p_core_count)
                                : 0u;
    if (plan.p_core_count > 0u && e_phys >= 4u) {
        plan.hybrid_default_active = std::min<uint32_t>(
            plan.default_threads,
            plan.p_core_count + std::min<uint32_t>(4u, e_phys / 2u));
    } else {
        plan.hybrid_default_active = plan.default_threads;
    }
    return plan;
}

CpuTopologyPlan discover_cpu_topology() {
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    std::vector<uint32_t> p_cores, e_cores;
    std::vector<std::vector<uint32_t>> siblings_by_cpu;
#ifdef _WIN32
    extensa::compat::query_windows_cpu_topology(hw, p_cores, e_cores, siblings_by_cpu);
#else
    parse_cpu_list_file("/sys/devices/cpu_core/cpus", p_cores);
    parse_cpu_list_file("/sys/devices/cpu_atom/cpus", e_cores);

    // Exclude LP-E cores lacking L3 cache from e_cores (e.g. Arrow Lake SoC-tile LP-E 14-15 have no L3
    // and cause 6.4x barrier stalls if ever listed in cpu_atom/cpus).
    if (!p_cores.empty() && !e_cores.empty()) {
        bool p_has_l3 = false;
        for (uint32_t c : p_cores) {
            if (cpu_has_l3_cache(c)) {
                p_has_l3 = true;
                break;
            }
        }
        if (p_has_l3) {
            std::vector<uint32_t> e_with_l3;
            e_with_l3.reserve(e_cores.size());
            for (uint32_t c : e_cores) {
                if (cpu_has_l3_cache(c)) e_with_l3.push_back(c);
            }
            if (!e_with_l3.empty()) {
                e_cores = std::move(e_with_l3);
            }
        }
    }

    uint32_t max_cpu = hw;
    for (uint32_t c : p_cores) max_cpu = std::max(max_cpu, c + 1u);
    for (uint32_t c : e_cores) max_cpu = std::max(max_cpu, c + 1u);

    siblings_by_cpu.resize(max_cpu);
    for (uint32_t c = 0; c < max_cpu; ++c) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        parse_cpu_list_file(path.c_str(), siblings_by_cpu[c]);
    }
#endif
    return build_cpu_topology_plan(hw, p_cores, e_cores, siblings_by_cpu);
}

CpuNvfp4Pool::~CpuNvfp4Pool() { shutdown(); }

void CpuNvfp4Pool::init(uint32_t num_threads) {
    shutdown();
    const CpuTopologyPlan topo = discover_cpu_topology();
    const uint32_t hw = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.all_cpus.size()));
    worker_cpus_ = topo.all_cpus;
    explicit_threads_ = (num_threads != 0u);
    num_threads_ = explicit_threads_ ? std::clamp(num_threads, 1u, hw) : topo.default_threads;
    num_pcores_ = (topo.p_core_count > 0u && topo.p_core_count < num_threads_) ? topo.p_core_count : 0u;
    spin_mode_ = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
    pcore_spin_us_ = read_pcore_spin_us_env();
    use_hybrid_spin_ = (spin_mode_ == CpuSpinMode::Auto || spin_mode_ == CpuSpinMode::Hybrid);
    use_waitpkg_ = cpu_supports_waitpkg() &&
                   (spin_mode_ == CpuSpinMode::Auto || spin_mode_ == CpuSpinMode::Hybrid ||
                    spin_mode_ == CpuSpinMode::Tpause);
    g_low_power_cuda_wait.store((spin_mode_ != CpuSpinMode::Legacy && cpu_supports_waitpkg()) ? 1 : 0,
                                std::memory_order_relaxed);
    g_hybrid_cuda_wait.store(use_hybrid_spin_ ? 1 : 0, std::memory_order_relaxed);
    g_pcore_spin_us.store(pcore_spin_us_, std::memory_order_relaxed);
    {
        const char* env_v2 = std::getenv("EXTENSA_CPU_MOE_V2");
        moe_v2_ = !(env_v2 != nullptr && env_v2[0] == '0' && env_v2[1] == '\0');
    }
    {
        const char* env_fs = std::getenv("EXTENSA_CPU_FAST_SCALES");
        fast_scales_ = !(env_fs != nullptr && env_fs[0] == '0' && env_fs[1] == '\0');
    }
    {
        const char* env_m3 = std::getenv("EXTENSA_CPU_MICRO_V3");
        micro_v3_ = !(env_m3 != nullptr && env_m3[0] == '0' && env_m3[1] == '\0');
    }
    {
        const char* env_rb = std::getenv("EXTENSA_CPU_POOL_ROBUST");
        robust_mode_ = (env_rb != nullptr && env_rb[0] != '\0') ? static_cast<uint32_t>(std::atoi(env_rb)) : 1u;
    }
    {
        const char* env_k43 = std::getenv("EXTENSA_CPU_K43_MICRO");
        k43_micro_ = (env_k43 != nullptr && env_k43[0] != '\0' && std::atoi(env_k43) != 0);
    }
    bool hybrid_auto_env = true;
    if (const char* env_ha = std::getenv("EXTENSA_CPU_HYBRID_AUTO"); env_ha != nullptr && env_ha[0] != '\0') {
        hybrid_auto_env = (std::atoi(env_ha) != 0);
    }
    hybrid_auto_eligible_ = !explicit_threads_ && hybrid_auto_env &&
                            (num_pcores_ > 0u) &&
                            (topo.hybrid_default_active > num_pcores_) &&
                            (topo.hybrid_default_active < num_threads_);
    hybrid_low_threads_ = hybrid_auto_eligible_ ? topo.hybrid_default_active : num_threads_;
    hybrid_high_threads_ = num_threads_;
    hybrid_chosen_threads_ = hybrid_low_threads_;
    hybrid_probe_phase_ = 0u;
    hybrid_probe_step_ = 0u;
    hybrid_low_ms_ = 0.0;
    hybrid_low_gb_ = 0.0;
    hybrid_high_ms_ = 0.0;
    hybrid_high_gb_ = 0.0;
    active_threads_ = hybrid_chosen_threads_;
    last_dispatched_active_ = active_threads_;
    active_threads_atomic_.store(active_threads_, std::memory_order_release);

    tsc_per_us_ = query_tsc_per_us();
    s5_start_.assign(num_threads_, 0u);
    s5_end_.assign(num_threads_, 0u);
    s6_start_.assign(num_threads_, 0u);
    s6_end_.assign(num_threads_, 0u);
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    inter_f32_.assign(static_cast<size_t>(kMaxGroupedPairs) * 2048u, 0.0f);
    inter_q8_even_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_q8_odd_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_bias12_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0);
    inter_scales_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0.0f);

    // Pin calling thread (worker 0) to first fast P-core and spawn workers pinned to discovered P+E topology.
    init_thread_id_ = std::this_thread::get_id();
    if (worker_cpus_.size() >= num_threads_ && hw >= 4u) {
#ifndef _WIN32
        has_saved_affinity_ = (sched_getaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_) == 0);
        pin_thread_to_cpu(worker_cpus_[0]);
#else
        if (worker_cpus_[0] < 64u) {
            const DWORD_PTR prev = ::SetThreadAffinityMask(::GetCurrentThread(),
                                                           static_cast<DWORD_PTR>(1ULL << worker_cpus_[0]));
            if (prev != 0) {
                saved_win_affinity_ = static_cast<uintptr_t>(prev);
                has_saved_affinity_ = true;
            }
        } else {
            pin_thread_to_cpu(worker_cpus_[0]);
        }
#endif
    }
    workers_.reserve(num_threads_ - 1);
    for (uint32_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back(&CpuNvfp4Pool::worker_loop, this, tid);
    }
}

void CpuNvfp4Pool::shutdown() {
    if (async_pending_) (void) finish_async();
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    num_threads_ = 0;
    active_threads_ = 0;
    last_dispatched_active_ = 0;
    active_threads_atomic_.store(0u, std::memory_order_release);
    if (has_saved_affinity_ && std::this_thread::get_id() == init_thread_id_) {
#ifndef _WIN32
        (void) sched_setaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_);
#else
        if (saved_win_affinity_ != 0) {
            (void) ::SetThreadAffinityMask(::GetCurrentThread(), static_cast<DWORD_PTR>(saved_win_affinity_));
        }
#endif
        has_saved_affinity_ = false;
    }
}

// EXTENSA_POOL_TRACE=1: per dispatch, worker start lag and finish spread (TSC), summarized to stderr every 4096 calls.
struct PoolTrace {
    bool on{false};
    uint64_t t_disp{0};
    uint64_t t_start[32]{};
    uint64_t t_end[32]{};
    std::vector<float> lag_us, main_us, wait_us;
    std::vector<uint8_t> slow_tid;
    double m_sum[2]{}; double m_slow[2]{}; uint64_t m_n[2]{}; uint64_t m_nslow[2]{};
    FILE* f{nullptr};  // EXTENSA_POOL_TRACE_FILE=<path>: one line per stage-58 call (diagnostic, off by default)
    PoolTrace() {
        const char* e = std::getenv("EXTENSA_POOL_TRACE"); on = (e && e[0] == '1');
        if (const char* p = std::getenv("EXTENSA_POOL_TRACE_FILE"); p && p[0]) { f = std::fopen(p, "w"); on = (f != nullptr); }
    }
};
static PoolTrace g_pool_trace;

bool CpuNvfp4Pool::try_join_epoch(uint64_t ep) {
    // Legacy dispatches leave join_state_ open with a stale epoch tag: every worker runs (old behaviour).
    uint64_t s = join_state_.load(std::memory_order_acquire);
    while (true) {
        if ((s & kJoinRobust) == 0ull) return true;
        if ((s >> 32) != (ep & 0xFFFFFFFFull) || (s & kJoinClosed) != 0ull) return false;
        if (join_state_.compare_exchange_weak(s, s + 1ull, std::memory_order_acq_rel, std::memory_order_acquire)) return true;
    }
}

void CpuNvfp4Pool::worker_loop(uint32_t tid) {
    if (tid < worker_cpus_.size() && std::thread::hardware_concurrency() >= 4u) {
        pin_thread_to_cpu(worker_cpus_[tid]);
    }
    uint64_t seen = 0;
    const CpuSpinMode mode = spin_mode_;
    const bool use_waitpkg = use_waitpkg_;
    const bool use_hybrid_spin = use_hybrid_spin_;
    const bool is_pcore_worker = (num_pcores_ == 0u) || (tid < num_pcores_);
    const uint64_t pcore_spin_us = static_cast<uint64_t>(pcore_spin_us_);
    const uint64_t tpu = tsc_per_us_;
    while (true) {
        // Parked E-core workers (tid >= active_threads_, e.g. threads 10..13 in 6P+4E mode) sleep at 0% CPU
        // without bumping sleeping_ so active-path dispatches pay zero mutex/futex overhead.
        if (tid >= active_threads_atomic_.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(cv_mu_);
                cv_.wait(lk, [&]() {
                    if (stop_.load(std::memory_order_seq_cst)) return true;
                    return tid < active_threads_atomic_.load(std::memory_order_acquire) &&
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
            }
            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (tid >= active_threads_atomic_.load(std::memory_order_acquire) || cur == seen) {
                continue;
            }
            seen = cur;
            if (!try_join_epoch(cur)) continue;
            run_stage_slice(tid, cur_job_);
            done_count_.fetch_add(1, std::memory_order_release);
            continue;
        }

        // Worker wait policy (EXTENSA_CPU_SPIN_MODE=auto|hybrid|legacy|tpause|waitpkg|short):
        // - auto/hybrid (default): P-core workers busy-spin (_mm_pause) for EXTENSA_PCORE_SPIN_US (default 35 us)
        //   to keep P-cores boosted across active decode inter-layer gaps before transitioning to UMWAIT C0.1 ->
        //   futex sleep between turns; E-core workers spin briefly (15 us) then enter UMWAIT C0.1 -> futex.
        // - tpause/waitpkg: original 25 us hot spin then 15 ms UMWAIT C0.1 -> futex.
        // - short: 700 us hot spin then futex.
        // - legacy: original 400,000-iter _mm_pause() spin then futex.
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            if (mode == CpuSpinMode::Legacy) {
                for (int spin = 0; spin < 400000; ++spin) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            } else if (use_hybrid_spin) {
                const uint64_t hot_us = is_pcore_worker
                                            ? (use_waitpkg ? pcore_spin_us : std::max<uint64_t>(pcore_spin_us, 700ull))
                                            : (use_waitpkg ? 15ull : 700ull);
                if (hot_us > 0ull) {
                    const uint64_t hot_deadline = read_tsc_fast() + hot_us * tpu;
                    while (read_tsc_fast() < hot_deadline) {
                        _mm_pause();
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                    }
                }
                if (cur == seen && use_waitpkg) {
                    const uint64_t wait_deadline = read_tsc_fast() + 15000ull * tpu;
                    while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_acquire)) break;
                        const uint64_t now = read_tsc_fast();
                        if (now >= wait_deadline) break;
                        waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
                    }
                }
            } else if (use_waitpkg) {
                const uint64_t hot_deadline = read_tsc_fast() + 25ull * tpu;
                while (read_tsc_fast() < hot_deadline) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
                if (cur == seen) {
                    const uint64_t wait_deadline = read_tsc_fast() + 15000ull * tpu;
                    while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_acquire)) break;
                        const uint64_t now = read_tsc_fast();
                        if (now >= wait_deadline) break;
                        waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
                    }
                }
            } else {
                // Short spin (~700 us) matching tight inter-layer decode gaps, then OS sleep across draft/lm_head.
                const uint64_t hot_deadline = read_tsc_fast() + 700ull * tpu;
                while (read_tsc_fast() < hot_deadline) {
                    _mm_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
        }
        if (cur == seen && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       epoch_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        if (tid >= active_threads_atomic_.load(std::memory_order_acquire)) {
            continue;
        }

        if (!try_join_epoch(cur)) continue;
        if (g_pool_trace.on && tid < 32u) g_pool_trace.t_start[tid] = read_tsc_fast();
        run_stage_slice(tid, cur_job_);
        if (g_pool_trace.on && tid < 32u) g_pool_trace.t_end[tid] = read_tsc_fast();
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuNvfp4Pool::dispatch_stage(int stage, uint32_t active_t) {
    if (async_pending_) (void) finish_async();
    cur_job_.done_flag = nullptr;
    const uint32_t eff_t = (active_t == 0u) ? active_threads_ : std::clamp(active_t, 1u, num_threads_);
    if (eff_t <= 1u) {
        cur_job_.stage = stage;
        cur_job_.active_threads = eff_t;
        next_work_.store((stage == 58) ? s5_dyn_start_ : 0u, std::memory_order_relaxed);
        next_xq_.store(0, std::memory_order_relaxed);
        xq_done_.store(0, std::memory_order_relaxed);
        phase5_done_.store(0, std::memory_order_relaxed);
        next_work6_.store((stage == 58) ? s6_dyn_start_ : 0u, std::memory_order_relaxed);
        run_stage_slice(0, cur_job_);
        return;
    }
    const bool robust = dispatch_begin(stage, eff_t);
    dispatch_end(stage, eff_t, robust);
}

bool CpuNvfp4Pool::dispatch_begin(int stage, uint32_t eff_t) {
    cur_job_.stage = stage;
    cur_job_.active_threads = eff_t;
    next_work_.store((stage == 58) ? s5_dyn_start_ : 0u, std::memory_order_relaxed);
    next_xq_.store(0, std::memory_order_relaxed);
    xq_done_.store(0, std::memory_order_relaxed);
    phase5_done_.store(0, std::memory_order_relaxed);
    next_work6_.store((stage == 58) ? s6_dyn_start_ : 0u, std::memory_order_relaxed);
    s6_rows_done_.store(0u, std::memory_order_relaxed);
    const bool robust = (stage == 58) && use_pipelined_s56_ && robust_mode_ != 0u && eff_t <= kMaxClaimThreads &&
                        (robust_mode_ != 2u || ((robust_calls_++ & 1ull) == 0ull));
    cur_robust_ = robust;
    if (robust) {
        // Static ranges stay as planned, but each must be claimed before it is run: a range whose owner has not
        // arrived when the others run out of work is taken over. Results do not depend on which thread computes a
        // range (each output element is produced by one chunk with the same arithmetic).
        if (robust_mode_ == 3u) {  // all-dynamic variant (first version), for comparison
            next_work_.store(0u, std::memory_order_relaxed);
            next_work6_.store(0u, std::memory_order_relaxed);
            for (uint32_t t = 0; t < eff_t; ++t) {
                s5_start_[t] = 0u; s5_end_[t] = 0u; s6_start_[t] = 0u; s6_end_[t] = 0u;
            }
        }
        for (uint32_t t = 0; t < eff_t && t < kMaxClaimThreads; ++t) {
            s5_claim_[t].val.store(0u, std::memory_order_relaxed);
            s6_claim_[t].val.store(0u, std::memory_order_relaxed);
        }
        join_state_.store((((epoch_.load(std::memory_order_relaxed) + 1ull) & 0xFFFFFFFFull) << 32) | kJoinRobust,
                          std::memory_order_release);
    } else {
        join_state_.store(0ull, std::memory_order_release);
    }
    const bool need_wake_parked = (eff_t > last_dispatched_active_);
    last_dispatched_active_ = eff_t;
    active_threads_atomic_.store(eff_t, std::memory_order_release);

    done_count_.store(0, std::memory_order_relaxed);
    if (g_pool_trace.on) g_pool_trace.t_disp = read_tsc_fast();
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (need_wake_parked || sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }
    return robust;
}

void CpuNvfp4Pool::dispatch_end(int stage, uint32_t eff_t, bool robust) {
    run_stage_slice(0, cur_job_);
    const uint64_t pt_main_end = g_pool_trace.on ? read_tsc_fast() : 0ull;

    // Robust: the caller's slice returns only after every chunk was claimed; close the epoch and wait only for the
    // workers that joined (they hold the claimed chunks). Late workers see the closed epoch and skip.
    const uint32_t expected = robust
        ? static_cast<uint32_t>(join_state_.fetch_or(kJoinClosed, std::memory_order_acq_rel) & kJoinCountMask)
        : eff_t - 1u;
    if (use_waitpkg_) {
        const uint64_t tpu = tsc_per_us_;
        if (use_hybrid_spin_ && pcore_spin_us_ > 0u) {
            const uint64_t spin_deadline = read_tsc_fast() + static_cast<uint64_t>(pcore_spin_us_) * tpu;
            while (done_count_.load(std::memory_order_acquire) < expected && read_tsc_fast() < spin_deadline) {
                _mm_pause();
            }
        }
        while (done_count_.load(std::memory_order_acquire) < expected) {
            waitpkg_umwait_u32_lt(&done_count_, expected, read_tsc_fast() + 500ull * tpu);
        }
    } else {
        while (done_count_.load(std::memory_order_acquire) < expected) {
            _mm_pause();
        }
    }
    if (g_pool_trace.on && stage == 58) {
        auto& pt = g_pool_trace;
        const double inv = 1.0 / static_cast<double>(tsc_per_us_);
        uint64_t mx = 0; uint8_t slow = 0;
        for (uint32_t t = 1; t < eff_t && t < 32u; ++t) { const uint64_t l = pt.t_start[t] - pt.t_disp; if (l > mx) { mx = l; slow = static_cast<uint8_t>(t); } }
        const uint64_t done = read_tsc_fast();
        {
            const int mi = robust ? 1 : 0; const double tot = (done - pt.t_disp) * inv;
            pt.m_sum[mi] += tot; ++pt.m_n[mi]; if (tot > 1000.0) { pt.m_slow[mi] += tot; ++pt.m_nslow[mi]; }
        }
        if (pt.f) {
            const uint32_t nu = cur_job_.num_experts;
            const uint32_t pairs = nu ? cur_job_.unique_off[nu - 1u] + cur_job_.unique_cnt[nu - 1u] : 0u;
            std::fprintf(pt.f, "C %u %u %u %d %.1f %.1f |", nu, pairs, cur_job_.batch_toks, robust ? 1 : 0,
                         (done - pt.t_disp) * inv, (pt_main_end - pt.t_disp) * inv);
            for (uint32_t t = 1; t < eff_t && t < 32u; ++t)
                std::fprintf(pt.f, " %.1f-%.1f", (pt.t_start[t] - pt.t_disp) * inv, (pt.t_end[t] - pt.t_disp) * inv);
            std::fputc('\n', pt.f);
            for (uint32_t t = 1; t < eff_t && t < 32u; ++t) pt.t_start[t] = pt.t_end[t] = pt.t_disp;
        }
        if ((done - pt.t_disp) * inv > 2000.0) {
            std::fprintf(stderr, "[pool-slow] total %.0f us main %.0f us |", (done - pt.t_disp) * inv, (pt_main_end - pt.t_disp) * inv);
            for (uint32_t t = 1; t < eff_t && t < 32u; ++t) std::fprintf(stderr, " t%u %.0f-%.0f", t, (pt.t_start[t] - pt.t_disp) * inv, (pt.t_end[t] - pt.t_disp) * inv);
            std::fprintf(stderr, "\n");
        }
        pt.lag_us.push_back(static_cast<float>(mx * inv));
        pt.main_us.push_back(static_cast<float>((pt_main_end - pt.t_disp) * inv));
        pt.wait_us.push_back(static_cast<float>((done - pt_main_end) * inv));
        pt.slow_tid.push_back(slow);
        if (pt.lag_us.size() >= 4096u) {
            auto pct = [](std::vector<float> v, double q) { std::sort(v.begin(), v.end()); return v[static_cast<size_t>(q * (v.size() - 1))]; };
            uint32_t cnt[32]{}; for (uint8_t t : pt.slow_tid) ++cnt[t];
            std::fprintf(stderr, "[pool-trace] n=%zu start-lag p50/p90/p99 %.1f/%.1f/%.1f us | main slice p50 %.1f | main wait-after p50/p90/p99 %.1f/%.1f/%.1f us | slowest tid counts",
                         pt.lag_us.size(), pct(pt.lag_us, 0.5), pct(pt.lag_us, 0.9), pct(pt.lag_us, 0.99), pct(pt.main_us, 0.5),
                         pct(pt.wait_us, 0.5), pct(pt.wait_us, 0.9), pct(pt.wait_us, 0.99));
            for (uint32_t t = 1; t < eff_t && t < 32u; ++t) std::fprintf(stderr, " %u:%u", t, cnt[t]);
            std::fprintf(stderr, " | legacy n=%llu mean %.1f us slow>1ms n=%llu sum %.0f us | robust n=%llu mean %.1f us slow n=%llu sum %.0f us\n",
                         (unsigned long long) pt.m_n[0], pt.m_n[0] ? pt.m_sum[0] / pt.m_n[0] : 0.0, (unsigned long long) pt.m_nslow[0], pt.m_slow[0],
                         (unsigned long long) pt.m_n[1], pt.m_n[1] ? pt.m_sum[1] / pt.m_n[1] : 0.0, (unsigned long long) pt.m_nslow[1], pt.m_slow[1]);
            pt.lag_us.clear(); pt.main_us.clear(); pt.wait_us.clear(); pt.slow_tid.clear();
        }
    }
}

void CpuNvfp4Pool::plan_v2_partitions(uint32_t num_unique, uint32_t hidden_size, uint32_t inter_size, uint32_t active_t) {
    const uint32_t inter_groups = inter_size >> 4;
    const uint32_t total_chunks5 = num_unique * inter_groups;
    const bool is_hybrid = (num_pcores_ > 0u && num_pcores_ < active_t);
    auto core_weight = [&](uint32_t t) -> uint32_t {
        if (!is_hybrid) return 1u;
        return (t < num_pcores_) ? 17u : 10u;
    };
    uint32_t wsum = 0u;
    for (uint32_t t = 0; t < active_t; ++t) wsum += core_weight(t);

    if (active_t <= 1u) {
        s5_start_[0] = 0u;
        s5_end_[0] = total_chunks5;
        s5_dyn_start_ = total_chunks5;
        s6_start_[0] = 0u;
        s6_end_[0] = hidden_size;
        s6_dyn_start_ = hidden_size;
        return;
    }

    // Small-num_unique (1..2) P-first guided steal: give P-cores contiguous initial chunks (zero atomic
    // contention!) and give E-cores ZERO static chunks so slow E-cores never trap P-cores waiting on
    // exp_s5_done_[0] < inter_groups; E-cores steal dynamically from s5_dyn_start_ and yield final tail!
    if (micro_v3_ && num_unique <= 2u && is_hybrid) {
        const uint32_t p_chunks = (total_chunks5 * 50u) / 100u;
        uint32_t pos = 0u;
        for (uint32_t t = 0; t < active_t; ++t) {
            if (t < num_pcores_) {
                s5_start_[t] = pos;
                pos = (p_chunks * (t + 1u)) / num_pcores_;
                s5_end_[t] = pos;
            } else {
                s5_start_[t] = 0u;
                s5_end_[t] = 0u;
            }
        }
        s5_dyn_start_ = pos;
    } else {
        const uint32_t static_c5 = (total_chunks5 * 78u) / 100u;
        uint32_t acc = 0u;
        uint32_t pos = 0u;
        for (uint32_t t = 0; t < active_t; ++t) {
            s5_start_[t] = pos;
            acc += core_weight(t);
            pos = (static_c5 * acc) / wsum;
            s5_end_[t] = pos;
        }
        s5_dyn_start_ = pos;
    }

    // Stage 6: 16-row (64B-aligned output) blocks
    const uint32_t total_b6 = hidden_size / 16u;
    const uint32_t static_b6 = (total_b6 >= 16u) ? ((total_b6 * 78u) / 100u) : 0u;
    uint32_t acc = 0u;
    uint32_t pos = 0u;
    for (uint32_t t = 0; t < active_t; ++t) {
        s6_start_[t] = pos * 16u;
        acc += core_weight(t);
        pos = (static_b6 * acc) / wsum;
        s6_end_[t] = pos * 16u;
    }
    s6_dyn_start_ = pos * 16u;
}

uint32_t CpuNvfp4Pool::select_hybrid_active_threads(uint32_t num_unique, bool& out_measure) {
    out_measure = false;
    if (!hybrid_auto_eligible_ || num_unique < 3u) {
        return active_threads_;
    }
    constexpr uint32_t kWarmupCalls = 12u;
    constexpr uint32_t kProbeCalls = 16u;  // 8 low (6P+4E) + 8 high (6P+8E), interleaved 2-by-2
    constexpr uint32_t kReprobeInterval = 2000u;

    if (hybrid_probe_phase_ == 0u) {
        if (++hybrid_probe_step_ >= kWarmupCalls) {
            hybrid_probe_phase_ = 1u;
            hybrid_probe_step_ = 0u;
            hybrid_low_ms_ = 0.0;
            hybrid_low_gb_ = 0.0;
            hybrid_high_ms_ = 0.0;
            hybrid_high_gb_ = 0.0;
        }
        return hybrid_chosen_threads_;
    }
    if (hybrid_probe_phase_ == 1u) {
        out_measure = true;
        // Interleave 2-by-2 (L,L,H,H,L,L,H,H,...) to cancel thermal/prompt drift while amortizing E-core wake.
        const bool use_high = ((hybrid_probe_step_ >> 1) & 1u) != 0u;
        return use_high ? hybrid_high_threads_ : hybrid_low_threads_;
    }
    // Steady phase: re-probe periodically to adapt to thermal throttle or workload shifts.
    if (++hybrid_probe_step_ >= kReprobeInterval) {
        hybrid_probe_phase_ = 1u;
        hybrid_probe_step_ = 0u;
        hybrid_low_ms_ = 0.0;
        hybrid_low_gb_ = 0.0;
        hybrid_high_ms_ = 0.0;
        hybrid_high_gb_ = 0.0;
        out_measure = true;
        return hybrid_low_threads_;
    }
    (void) kProbeCalls;
    return hybrid_chosen_threads_;
}

void CpuNvfp4Pool::record_hybrid_probe_sample(uint32_t used_threads, double dt_ms, double bytes_gb) {
    if (hybrid_probe_phase_ != 1u || !(dt_ms > 0.0) || !(bytes_gb > 0.0)) return;
    if (used_threads == hybrid_high_threads_) {
        hybrid_high_ms_ += dt_ms;
        hybrid_high_gb_ += bytes_gb;
    } else {
        hybrid_low_ms_ += dt_ms;
        hybrid_low_gb_ += bytes_gb;
    }
    constexpr uint32_t kProbeCalls = 16u;
    if (++hybrid_probe_step_ >= kProbeCalls) {
        // Keep 6P+4E (low) unless 6P+8E (high) wins ms/GB by > 2%!
        uint32_t winner = hybrid_low_threads_;
        if (hybrid_low_gb_ > 0.0 && hybrid_high_gb_ > 0.0) {
            const double low_ms_per_gb = hybrid_low_ms_ / hybrid_low_gb_;
            const double high_ms_per_gb = hybrid_high_ms_ / hybrid_high_gb_;
            if (high_ms_per_gb < low_ms_per_gb * 0.98) {
                winner = hybrid_high_threads_;
            }
        }
        hybrid_chosen_threads_ = winner;
        active_threads_ = winner;
        hybrid_probe_phase_ = 2u;
        hybrid_probe_step_ = 0u;
    }
}

void CpuNvfp4Pool::run_stage_slice(uint32_t tid, const Job& job) {
    if (job.stage == 1) {
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;
        ResolvedExpertScales sc_arr[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const uint8_t* slot = job.host_slots[k];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            sc_arr[k] = resolve_expert_scales(slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                                              num_groups, job.inter_size, inter_groups);
        }
        uint8_t gs_tmp[kMaxGroups], us_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            for (uint32_t flat = r0; flat < r1; ++flat) {
                const uint32_t k = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint8_t* slot = job.host_slots[k];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales& sc = sc_arr[k];
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp);
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp);
                float gv = 0.0f, uv = 0.0f;
                nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                       x_q8_even_, x_q8_odd_, x_bias12_, x_scales_, num_groups, gv, uv);
                gv *= meta->gate_weight_scale2;
                uv *= meta->up_weight_scale2;
                inter_f32_[k * job.inter_size + row] =
                    (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                        ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                        : ((gv / (1.0f + std::exp(-gv))) * uv);
            }
        }
    } else if (job.stage == 2) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t ng_in = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        constexpr uint32_t kChunk = 64u;

        float ws[kMaxExperts];
        ResolvedExpertScales sc_arr[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const uint8_t* slot = job.host_slots[k];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            ws[k] = meta->down_weight_scale2 * job.weights[k];
            sc_arr[k] = resolve_expert_scales(slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                                              ng_in, job.inter_size, num_groups);
        }
        uint8_t ds_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < job.num_experts; ++k) {
                    const uint8_t* slot = job.host_slots[k];
                    const ResolvedExpertScales& sc = sc_arr[k];
                    const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                    const uint8_t* d_scale = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups,
                                                                   sc.is_sc6, sc.down_base_u8, ds_tmp);
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + k * num_groups * 8u,
                        inter_q8_odd_.data() + k * num_groups * 8u,
                        inter_bias12_.data() + k * num_groups,
                        inter_scales_.data() + k * num_groups,
                        num_groups);
                    acc += dv * ws[k];
                }
                job.out_f32[row] = acc;
            }
        }
    } else if (job.stage == 3) {
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const ResolvedExpertScales sc = resolve_expert_scales(
            slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
            num_groups, job.inter_size, inter_groups);
        constexpr uint32_t kChunk = 16u;
        uint8_t gs_tmp[kMaxGroups], us_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.inter_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.inter_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp);
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, row, sc.gu_row_stride, num_groups,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp);
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    float gv = 0.0f, uv = 0.0f;
                    nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                           x_q8_even_ + b * num_groups * 8u,
                                           x_q8_odd_ + b * num_groups * 8u,
                                           x_bias12_ + b * num_groups,
                                           x_scales_ + b * num_groups,
                                           num_groups, gv, uv);
                    gv *= meta->gate_weight_scale2;
                    uv *= meta->up_weight_scale2;
                    inter_f32_[b * job.inter_size + row] =
                        (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                            ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                            : ((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
        }
    } else if (job.stage == 4) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t ng_in = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const ResolvedExpertScales sc = resolve_expert_scales(
            slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
            ng_in, job.inter_size, num_groups);
        const float ds2 = meta->down_weight_scale2;
        constexpr uint32_t kChunk = 64u;
        uint8_t ds_tmp[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* d_scale = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups,
                                                               sc.is_sc6, sc.down_base_u8, ds_tmp);
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + b * num_groups * 8u,
                        inter_q8_odd_.data() + b * num_groups * 8u,
                        inter_bias12_.data() + b * num_groups,
                        inter_scales_.data() + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
    } else if (job.stage == 56) {
        // Stage 5A: Single-Barrier Fused x_quant + Stage 5 (Gate+Up+AVX2-SiLU+Inline 16-row q8_16 quant!) -> Stage 6 (Down+Accum)!
        // Parallelizes x_batch quantization across all threads (~0.025 ms vs 0.17 ms serial), cuts 80->40 barriers/round!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        if (job.x_batch_f32 != nullptr) {
            while (true) {
                const uint32_t b = next_xq_.fetch_add(1u, std::memory_order_relaxed);
                if (b >= job.batch_toks) break;
                quantize_split_q8_16(job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                     x_q8_even_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                     x_q8_odd_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                     x_bias12_ + static_cast<size_t>(b) * num_groups_in,
                                     x_scales_ + static_cast<size_t>(b) * num_groups_in);
                xq_done_.fetch_add(1u, std::memory_order_acq_rel);
            }
            while (xq_done_.load(std::memory_order_acquire) < job.batch_toks) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;  // 512 / 16 = 32 groups per expert
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;
        uint8_t gs_tmp0[kMaxGroups], gs_tmp1[kMaxGroups], us_tmp0[kMaxGroups], us_tmp1[kMaxGroups];

        while (true) {
            const uint32_t chunk_id = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (chunk_id >= total_chunks5) break;

            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const ResolvedExpertScales sc = resolve_expert_scales(
                slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                num_groups_in, job.inter_size, inter_groups);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = x_q8_even_ + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = x_q8_odd_ + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = x_bias12_ + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = x_scales_ + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                    const uint32_t r = r0 + dr;
                    const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* gs0 = resolve_row_u8_scales(sc.gate_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp0);
                    const uint8_t* gs1 = resolve_row_u8_scales(sc.gate_base_ptr, r + 1u, sc.gu_row_stride, num_groups_in,
                                                               sc.is_sc6, sc.gate_base_u8, gs_tmp1);
                    const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* us0 = resolve_row_u8_scales(sc.up_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp0);
                    const uint8_t* us1 = resolve_row_u8_scales(sc.up_base_ptr, r + 1u, sc.gu_row_stride, num_groups_in,
                                                               sc.is_sc6, sc.up_base_u8, us_tmp1);
                    if (dr + 2u < 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                    }
                    float out4[4];
                    nvfp4_row_dot4_avx2(g0, gs0, u0, us0,
                                        g0 + row_bytes_in, gs1,
                                        u0 + row_bytes_in, us1,
                                        xe, xo, xb, xs, num_groups_in, out4);
                    g16[dr] = out4[0];
                    u16[dr] = out4[1];
                    g16[dr + 1u] = out4[2];
                    u16[dr + 1u] = out4[3];
                }
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc, job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                const size_t p_s = static_cast<size_t>(off) * inter_groups + avx2_group_slot(g_idx, inter_groups);
                quantize_one_group_q8_16(sw16,
                                         inter_q8_even_.data() + p_g * 8u,
                                         inter_q8_odd_.data() + p_g * 8u,
                                         inter_bias12_[p_s],
                                         inter_scales_[p_s]);
            } else {
                alignas(32) float g16[kMaxBatchTok][16];
                alignas(32) float u16[kMaxBatchTok][16];
                for (uint32_t dr = 0; dr < 16u; ++dr) {
                    const uint32_t r = r0 + dr;
                    const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.gate_base_u8, gs_tmp0);
                    const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.up_base_u8, us_tmp0);
                    if (dr + 1u < 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                    }
                    float gv[kMaxBatchTok], uv[kMaxBatchTok];
                    nvfp4_row_dot2_multi_avx2(g_data, g_scale, u_data, u_scale,
                                              x_q8_even_, x_q8_odd_, x_bias12_, x_scales_,
                                              job.pair_tok + off, cnt, num_groups_in, gv, uv);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        g16[k][dr] = gv[k];
                        u16[k][dr] = uv[k];
                    }
                }
                alignas(32) float sw16[16];
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                        const float gsc = meta->gate_weight_scale2;
                        const float usc = meta->up_weight_scale2;
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc, job.gate_softcap, job.up_softcap);
                        }
                    } else {
                        const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                        const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                        const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                        const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                        _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                        _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                    }
                    const size_t p_g = static_cast<size_t>(off + k) * inter_groups + g_idx;
                    const size_t p_s = static_cast<size_t>(off + k) * inter_groups + avx2_group_slot(g_idx, inter_groups);
                    quantize_one_group_q8_16(sw16,
                                             inter_q8_even_.data() + p_g * 8u,
                                             inter_q8_odd_.data() + p_g * 8u,
                                             inter_bias12_[p_s],
                                             inter_scales_[p_s]);
                }
            }
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
        }

        // Wait briefly for all Phase-5 chunks (no OS wakeup, pure L1-cached atomic acquire!)
        while (phase5_done_.load(std::memory_order_acquire) < total_chunks5) {
            _mm_pause();
        }

        // Phase B (Stage 6): Deterministic u=0..num_experts-1 Down + Weighted Accumulate!
        // Hybrid/wide pools: kChunk6=16 gives 128 chunks, eliminating E-core straggler tails.
        // Small homogeneous pools: 64-row chunks keep DDR row buffers and prefetchers warm per expert.
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;
        const uint32_t kChunk6 = (job.active_threads <= 6u) ? 64u : 16u;
        uint8_t ds_tmp0[kMaxGroups], ds_tmp1[kMaxGroups], ds_tmp2[kMaxGroups], ds_tmp3[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work6_.fetch_add(kChunk6, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk6, job.hidden_size);
            for (uint32_t b = 0; b < job.batch_toks; ++b) {
                std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0, (r1 - r0) * sizeof(float));
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales sc = resolve_expert_scales(
                    slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                    num_groups_in, job.inter_size, num_groups_down);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                    const int8_t* ie = inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    uint32_t row = r0;
                    for (; row + 3u < r1; row += 4u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp0);
                        const uint8_t* s1 = resolve_row_u8_scales(sc.down_base_ptr, row + 1u, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp1);
                        const uint8_t* s2 = resolve_row_u8_scales(sc.down_base_ptr, row + 2u, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp2);
                        const uint8_t* s3 = resolve_row_u8_scales(sc.down_base_ptr, row + 3u, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp3);
                        if (row + 4u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_avx2(d0, s0,
                                            d0 + row_bytes_down, s1,
                                            d0 + 2u * row_bytes_down, s2,
                                            d0 + 3u * row_bytes_down, s3,
                                            ie, io, ib, is, num_groups_down, out4);
                        dst[row + 0u] += out4[0] * w;
                        dst[row + 1u] += out4[1] * w;
                        dst[row + 2u] += out4[2] * w;
                        dst[row + 3u] += out4[3] * w;
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp0);
                        dst[row] += nvfp4_row_dot_avx2(d0, s0, ie, io, ib, is, num_groups_down) * w;
                    }
                } else {
                    uint32_t pair_indices[kMaxBatchTok];
                    for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;
                    uint32_t row = r0;
                    for (; row + 1u < r1; row += 2u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp0);
                        const uint8_t* s1 = resolve_row_u8_scales(sc.down_base_ptr, row + 1u, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp1);
                        if (row + 2u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_bytes_down), _MM_HINT_T0);
                        }
                        float v0[kMaxBatchTok], v1[kMaxBatchTok];
                        nvfp4_row_dot2_multi_avx2(d0, s0, d0 + row_bytes_down, s1,
                                                  inter_q8_even_.data(), inter_q8_odd_.data(),
                                                  inter_bias12_.data(), inter_scales_.data(),
                                                  pair_indices, cnt, num_groups_down, v0, v1);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t tok = job.pair_tok[off + k];
                            const float w = ds2 * job.pair_w[off + k];
                            float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                            dst[row] += v0[k] * w;
                            dst[row + 1u] += v1[k] * w;
                        }
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                  sc.is_sc6, sc.down_base_u8, ds_tmp0);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t p = off + k;
                            const uint32_t tok = job.pair_tok[p];
                            const float dv = nvfp4_row_dot_avx2(
                                d0, s0,
                                inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u,
                                inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u,
                                inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down,
                                inter_scales_.data() + static_cast<size_t>(p) * num_groups_down,
                                num_groups_down);
                            job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] +=
                                dv * (ds2 * job.pair_w[p]);
                        }
                    }
                }
            }
        }
    } else if (job.stage == 57) {
        // Large-batch hybrid prefill MoE: arbitrary batch & cnt (up to 16K+), dynamic q8_16 buffers,
        // V2 zero-Port-5 interleaved dot + 16-wide F16C / load-verified fast scale decode + pre-unpacked rows for cnt > 4!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        const bool use_v2_pf = moe_v2_;
        const bool allow_onepass_k58 = micro_v3_;
        const bool allow_k43 = k43_micro_;
        int8_t* xe_base = pf_x_q8_even_.data();
        int8_t* xo_base = pf_x_q8_odd_.data();
        int32_t* xb_base = pf_x_bias12_.data();
        float* xs_base = pf_x_scales_.data();

        if (job.x_batch_f32 != nullptr || job.x_batch_bf16 != nullptr) {
            constexpr uint32_t kXqChunk = 8u;
            while (true) {
                const uint32_t b0 = next_xq_.fetch_add(kXqChunk, std::memory_order_relaxed);
                if (b0 >= job.batch_toks) break;
                const uint32_t b1 = std::min(b0 + kXqChunk, job.batch_toks);
                for (uint32_t b = b0; b < b1; ++b) {
                    if (job.x_batch_f32 != nullptr) {
                        if (use_v2_pf) {
                            quantize_split_q8_16_interleaved(
                                job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xb_base + static_cast<size_t>(b) * num_groups_in,
                                xs_base + static_cast<size_t>(b) * num_groups_in);
                        } else {
                            quantize_split_q8_16(
                                job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xb_base + static_cast<size_t>(b) * num_groups_in,
                                xs_base + static_cast<size_t>(b) * num_groups_in);
                        }
                    } else {
                        if (use_v2_pf) {
                            quantize_split_bf16_q8_16_interleaved(
                                job.x_batch_bf16 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xb_base + static_cast<size_t>(b) * num_groups_in,
                                xs_base + static_cast<size_t>(b) * num_groups_in);
                        } else {
                            quantize_split_bf16_q8_16(
                                job.x_batch_bf16 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                xe_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xo_base + static_cast<size_t>(b) * num_groups_in * 8u,
                                xb_base + static_cast<size_t>(b) * num_groups_in,
                                xs_base + static_cast<size_t>(b) * num_groups_in);
                        }
                    }
                }
                xq_done_.fetch_add(b1 - b0, std::memory_order_acq_rel);
            }
            while (xq_done_.load(std::memory_order_acquire) < job.batch_toks) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;
        constexpr uint32_t kTokTile = 64u;
        const bool can_preunpack_in = (num_groups_in <= kMaxGroups);

        uint8_t gs_tmp0[kMaxGroups], gs_tmp1[kMaxGroups], us_tmp0[kMaxGroups], us_tmp1[kMaxGroups];

        while (true) {
            const uint32_t chunk_id = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (chunk_id >= total_chunks5) break;

            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const ResolvedExpertScales sc = resolve_expert_scales(
                slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                num_groups_in, job.inter_size, inter_groups);
            const bool fast_gu = use_v2_pf &&
                expert_has_fast_scales(meta, kExpertScaleFastGate | kExpertScaleFastUp, fast_scales_);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);
            const uint32_t inter_slot = use_v2_pf ? group_slot_interleaved(g_idx, inter_groups)
                                                  : avx2_group_slot(g_idx, inter_groups);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = xe_base + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = xo_base + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = xb_base + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = xs_base + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                if (use_v2_pf) {
                    dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        constexpr bool kFast = FastTag.value;
                        constexpr bool kSc6 = Sc6Tag.value;
                        for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                            const uint32_t r = r0 + dr;
                            const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* gs0 = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                            const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* us0 = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                            if (dr + 2u < 16u) {
                                _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                            }
                            float out4[4];
                            nvfp4_row_dot4_v2_avx2<kFast, kSc6>(
                                g0, gs0, u0, us0,
                                g0 + row_bytes_in, gs0 + sc.gu_row_stride,
                                u0 + row_bytes_in, us0 + sc.gu_row_stride,
                                xe, xo, xb, xs, num_groups_in, out4,
                                sc.gate_base_u8, sc.up_base_u8, sc.gate_base_u8, sc.up_base_u8);
                            g16[dr] = out4[0];
                            u16[dr] = out4[1];
                            g16[dr + 1u] = out4[2];
                            u16[dr + 1u] = out4[3];
                        }
                    });
                } else {
                    for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* gs0 = resolve_row_u8_scales(sc.gate_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.gate_base_u8, gs_tmp0);
                        const uint8_t* gs1 = resolve_row_u8_scales(sc.gate_base_ptr, r + 1u, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.gate_base_u8, gs_tmp1);
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* us0 = resolve_row_u8_scales(sc.up_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.up_base_u8, us_tmp0);
                        const uint8_t* us1 = resolve_row_u8_scales(sc.up_base_ptr, r + 1u, sc.gu_row_stride, num_groups_in,
                                                                   sc.is_sc6, sc.up_base_u8, us_tmp1);
                        if (dr + 2u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_avx2(g0, gs0, u0, us0,
                                            g0 + row_bytes_in, gs1,
                                            u0 + row_bytes_in, us1,
                                            xe, xo, xb, xs, num_groups_in, out4);
                        g16[dr] = out4[0];
                        u16[dr] = out4[1];
                        g16[dr + 1u] = out4[2];
                        u16[dr + 1u] = out4[3];
                    }
                }
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc, job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                quantize_one_group_q8_16(sw16,
                                         pf_inter_q8_even_.data() + p_g * 8u,
                                         pf_inter_q8_odd_.data() + p_g * 8u,
                                         pf_inter_bias12_[p_g - g_idx + inter_slot],
                                         pf_inter_scales_[p_g - g_idx + inter_slot]);
            } else {
                alignas(32) float g16[kTokTile][16];
                alignas(32) float u16[kTokTile][16];
                alignas(32) uint8_t ug_ev[kMaxGroups * 8];
                alignas(32) uint8_t ug_od[kMaxGroups * 8];
                alignas(32) float ug_sc[kMaxGroups];
                alignas(32) uint8_t uu_ev[kMaxGroups * 8];
                alignas(32) uint8_t uu_od[kMaxGroups * 8];
                alignas(32) float uu_sc[kMaxGroups];

                for (uint32_t k0 = 0; k0 < cnt; k0 += kTokTile) {
                    const uint32_t tc = std::min<uint32_t>(kTokTile, cnt - k0);
                    const bool preunpack = can_preunpack_in && (tc > 4u);
                    if (use_v2_pf) {
                        dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            for (uint32_t dr = 0; dr < 16u; ++dr) {
                                const uint32_t r = r0 + dr;
                                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                                const uint8_t* g_scale = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                                const uint8_t* u_scale = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                                if (dr + 1u < 16u) {
                                    _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                                }
                                float gv[kTokTile], uv[kTokTile];
                                if (preunpack) {
                                    unpack_nvfp4_row2_v2_avx2<kFast, kSc6>(
                                        g_data, g_scale, u_data, u_scale, num_groups_in,
                                        ug_ev, ug_od, ug_sc, uu_ev, uu_od, uu_sc,
                                        sc.gate_base_u8, sc.up_base_u8);
                                    nvfp4_preunpacked_dot2_multi_v2_avx2<kSc6>(
                                        ug_ev, ug_od, ug_sc, uu_ev, uu_od, uu_sc,
                                        g_data, g_scale, u_data, u_scale,
                                        xe_base, xo_base, xb_base, xs_base,
                                        job.pair_tok + off + k0, tc, num_groups_in, gv, uv,
                                        sc.gate_base_u8, sc.up_base_u8);
                                } else {
                                    nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6>(
                                        g_data, g_scale, u_data, u_scale,
                                        xe_base, xo_base, xb_base, xs_base,
                                        job.pair_tok + off + k0, tc, num_groups_in,
                                        gv, uv, allow_onepass_k58, allow_k43,
                                        sc.gate_base_u8, sc.up_base_u8);
                                }
                                for (uint32_t k = 0; k < tc; ++k) {
                                    g16[k][dr] = gv[k];
                                    u16[k][dr] = uv[k];
                                }
                            }
                        });
                    } else {
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            const uint32_t r = r0 + dr;
                            const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* g_scale = resolve_row_u8_scales(sc.gate_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                           sc.is_sc6, sc.gate_base_u8, gs_tmp0);
                            const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                            const uint8_t* u_scale = resolve_row_u8_scales(sc.up_base_ptr, r, sc.gu_row_stride, num_groups_in,
                                                                           sc.is_sc6, sc.up_base_u8, us_tmp0);
                            if (dr + 1u < 16u) {
                                _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                            }
                            float gv[kTokTile], uv[kTokTile];
                            if (preunpack) {
                                unpack_nvfp4_row_avx2(g_data, g_scale, num_groups_in, ug_ev, ug_od, ug_sc);
                                unpack_nvfp4_row_avx2(u_data, u_scale, num_groups_in, uu_ev, uu_od, uu_sc);
                                nvfp4_preunpacked_dot2_multi_avx2(ug_ev, ug_od, ug_sc, uu_ev, uu_od, uu_sc,
                                                                  g_data, g_scale, u_data, u_scale,
                                                                  xe_base, xo_base, xb_base, xs_base,
                                                                  job.pair_tok + off + k0, tc, num_groups_in, gv, uv);
                            } else {
                                nvfp4_row_dot2_multi_avx2(g_data, g_scale, u_data, u_scale,
                                                          xe_base, xo_base, xb_base, xs_base,
                                                          job.pair_tok + off + k0, tc, num_groups_in, gv, uv);
                            }
                            for (uint32_t k = 0; k < tc; ++k) {
                                g16[k][dr] = gv[k];
                                u16[k][dr] = uv[k];
                            }
                        }
                    }
                    alignas(32) float sw16[16];
                    for (uint32_t k = 0; k < tc; ++k) {
                        if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                            const float gsc = meta->gate_weight_scale2;
                            const float usc = meta->up_weight_scale2;
                            for (uint32_t dr = 0; dr < 16u; ++dr) {
                                sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc,
                                                                     job.gate_softcap, job.up_softcap);
                            }
                        } else {
                            const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                            const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                            const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                            const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                            _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                            _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                        }
                        const size_t p_g = static_cast<size_t>(off + k0 + k) * inter_groups + g_idx;
                        quantize_one_group_q8_16(sw16,
                                                 pf_inter_q8_even_.data() + p_g * 8u,
                                                 pf_inter_q8_odd_.data() + p_g * 8u,
                                                 pf_inter_bias12_[p_g - g_idx + inter_slot],
                                                 pf_inter_scales_[p_g - g_idx + inter_slot]);
                    }
                }
            }
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
        }

        while (phase5_done_.load(std::memory_order_acquire) < total_chunks5) {
            _mm_pause();
        }

        // Phase B: Cache-line-aligned (16 floats = 64B) deterministic Down + Weighted Accumulate!
        // When writing FP16 outputs, accumulates into a compact L2-resident [batch, 16] slice buffer (<= 538 KB at 8K!)
        // to eliminate scattered DRAM write misses, then streams out compact 32B F16C stores!
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;
        const bool can_preunpack_down = (num_groups_down <= kMaxGroups);
        constexpr uint32_t kChunk6 = 16u;
        const bool use_slice_acc = (job.out_f16 != nullptr);
        std::vector<float> slice_acc;
        if (use_slice_acc) {
            slice_acc.resize(static_cast<size_t>(job.batch_toks) * kChunk6);
        }

        alignas(32) uint8_t ud0_ev[kMaxGroups * 8];
        alignas(32) uint8_t ud0_od[kMaxGroups * 8];
        alignas(32) float ud0_sc[kMaxGroups];
        alignas(32) uint8_t ud1_ev[kMaxGroups * 8];
        alignas(32) uint8_t ud1_od[kMaxGroups * 8];
        alignas(32) float ud1_sc[kMaxGroups];
        uint8_t ds_tmp0[kMaxGroups], ds_tmp1[kMaxGroups], ds_tmp2[kMaxGroups], ds_tmp3[kMaxGroups];

        while (true) {
            const uint32_t r0 = next_work6_.fetch_add(kChunk6, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk6, job.hidden_size);
            float* out_base = use_slice_acc ? slice_acc.data() : job.out_f32;
            const size_t out_stride = use_slice_acc ? static_cast<size_t>(kChunk6) : static_cast<size_t>(job.hidden_size);
            const uint32_t out_row_off = use_slice_acc ? r0 : 0u;
            if (use_slice_acc) {
                std::memset(slice_acc.data(), 0, static_cast<size_t>(job.batch_toks) * kChunk6 * sizeof(float));
            } else {
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0,
                                (r1 - r0) * sizeof(float));
                }
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales sc = resolve_expert_scales(
                    slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                    num_groups_in, job.inter_size, num_groups_down);
                const bool fast_d = use_v2_pf &&
                    expert_has_fast_scales(meta, kExpertScaleFastDown, fast_scales_);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = out_base + static_cast<size_t>(tok) * out_stride;
                    const int8_t* ie = pf_inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = pf_inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = pf_inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = pf_inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    if (use_v2_pf && num_groups_down == 32u) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            down_range_cnt1_ng32_v2<FastTag.value, Sc6Tag.value>(
                                slot + job.down_data_off, sc.down_base_ptr,
                                ie, io, ib, is, dst, r0, r1, w, out_row_off, sc.down_base_u8);
                        });
                    } else if (use_v2_pf) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            uint32_t row = r0;
                            for (; row + 3u < r1; row += 4u) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                if (row + 4u < r1) {
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                                }
                                float out4[4];
                                nvfp4_row_dot4_v2_avx2<kFast, kSc6>(
                                    d0, s0,
                                    d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                    d0 + 2u * row_bytes_down, s0 + 2u * sc.dn_row_stride,
                                    d0 + 3u * row_bytes_down, s0 + 3u * sc.dn_row_stride,
                                    ie, io, ib, is, num_groups_down, out4,
                                    sc.down_base_u8, sc.down_base_u8, sc.down_base_u8, sc.down_base_u8);
                                const uint32_t dr = row - out_row_off;
                                dst[dr + 0u] += out4[0] * w;
                                dst[dr + 1u] += out4[1] * w;
                                dst[dr + 2u] += out4[2] * w;
                                dst[dr + 3u] += out4[3] * w;
                            }
                            for (; row < r1; ++row) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6>(
                                    d0, s0, ie, io, ib, is, num_groups_down, sc.down_base_u8);
                                dst[row - out_row_off] += dv * w;
                            }
                        });
                    } else {
                        uint32_t row = r0;
                        for (; row + 3u < r1; row += 4u) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp0);
                            const uint8_t* s1 = resolve_row_u8_scales(sc.down_base_ptr, row + 1u, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp1);
                            const uint8_t* s2 = resolve_row_u8_scales(sc.down_base_ptr, row + 2u, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp2);
                            const uint8_t* s3 = resolve_row_u8_scales(sc.down_base_ptr, row + 3u, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp3);
                            if (row + 4u < r1) {
                                _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                            }
                            float out4[4];
                            nvfp4_row_dot4_avx2(d0, s0,
                                                d0 + row_bytes_down, s1,
                                                d0 + 2u * row_bytes_down, s2,
                                                d0 + 3u * row_bytes_down, s3,
                                                ie, io, ib, is, num_groups_down, out4);
                            const uint32_t dr = row - out_row_off;
                            dst[dr + 0u] += out4[0] * w;
                            dst[dr + 1u] += out4[1] * w;
                            dst[dr + 2u] += out4[2] * w;
                            dst[dr + 3u] += out4[3] * w;
                        }
                        for (; row < r1; ++row) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp0);
                            dst[row - out_row_off] += nvfp4_row_dot_avx2(d0, s0, ie, io, ib, is, num_groups_down) * w;
                        }
                    }
                } else if (use_v2_pf && cnt == 2u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt2_ng32_v2<FastTag.value, Sc6Tag.value>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            out_base + static_cast<size_t>(tok0) * out_stride,
                            out_base + static_cast<size_t>(tok1) * out_stride,
                            r0, r1, w0, w1, out_row_off, sc.down_base_u8);
                    });
                } else if (use_v2_pf && micro_v3_ && cnt == 3u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const uint32_t tok2 = job.pair_tok[off + 2u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    const float w2 = ds2 * job.pair_w[off + 2u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt3_ng32_v2<FastTag.value, Sc6Tag.value>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            pf_inter_q8_even_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            pf_inter_q8_odd_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            pf_inter_bias12_.data() + static_cast<size_t>(off + 2u) * 32u,
                            pf_inter_scales_.data() + static_cast<size_t>(off + 2u) * 32u,
                            out_base + static_cast<size_t>(tok0) * out_stride,
                            out_base + static_cast<size_t>(tok1) * out_stride,
                            out_base + static_cast<size_t>(tok2) * out_stride,
                            r0, r1, w0, w1, w2, out_row_off, sc.down_base_u8);
                    });
                } else {
                    const bool preunpack = can_preunpack_down && (cnt > 4u);
                    if (use_v2_pf) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            uint32_t row = r0;
                            for (; row + 1u < r1; row += 2u) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const uint8_t* d1 = d0 + row_bytes_down;
                                const uint8_t* s1 = s0 + sc.dn_row_stride;
                                if (row + 2u < r1) {
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_bytes_down), _MM_HINT_T0);
                                }
                                if (preunpack) {
                                    unpack_nvfp4_row2_v2_avx2<kFast, kSc6>(
                                        d0, s0, d1, s1, num_groups_down,
                                        ud0_ev, ud0_od, ud0_sc, ud1_ev, ud1_od, ud1_sc,
                                        sc.down_base_u8, sc.down_base_u8);
                                }
                                const uint32_t dr = row - out_row_off;
                                for (uint32_t k0 = 0; k0 < cnt; k0 += kTokTile) {
                                    const uint32_t tc = std::min<uint32_t>(kTokTile, cnt - k0);
                                    uint32_t pair_indices[kTokTile];
                                    for (uint32_t k = 0; k < tc; ++k) pair_indices[k] = off + k0 + k;
                                    float v0[kTokTile], v1[kTokTile];
                                    if (preunpack) {
                                        nvfp4_preunpacked_dot2_multi_v2_avx2<kSc6>(
                                            ud0_ev, ud0_od, ud0_sc, ud1_ev, ud1_od, ud1_sc,
                                            d0, s0, d1, s1,
                                            pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                            pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                            pair_indices, tc, num_groups_down, v0, v1,
                                            sc.down_base_u8, sc.down_base_u8);
                                    } else {
                                        nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6>(
                                            d0, s0, d1, s1,
                                            pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                            pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                            pair_indices, tc, num_groups_down, v0, v1,
                                            allow_onepass_k58, allow_k43,
                                            sc.down_base_u8, sc.down_base_u8);
                                    }
                                    for (uint32_t k = 0; k < tc; ++k) {
                                        const uint32_t p = off + k0 + k;
                                        const uint32_t tok = job.pair_tok[p];
                                        const float w = ds2 * job.pair_w[p];
                                        float* dst = out_base + static_cast<size_t>(tok) * out_stride;
                                        dst[dr] += v0[k] * w;
                                        dst[dr + 1u] += v1[k] * w;
                                    }
                                }
                            }
                            for (; row < r1; ++row) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const uint32_t dr = row - out_row_off;
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    const uint32_t p = off + k;
                                    const uint32_t tok = job.pair_tok[p];
                                    const int8_t* ie_p = pf_inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                    const int8_t* io_p = pf_inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                    const int32_t* ib_p = pf_inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down;
                                    const float* is_p = pf_inter_scales_.data() + static_cast<size_t>(p) * num_groups_down;
                                    const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6>(
                                        d0, s0, ie_p, io_p, ib_p, is_p, num_groups_down, sc.down_base_u8);
                                    out_base[static_cast<size_t>(tok) * out_stride + dr] +=
                                        dv * (ds2 * job.pair_w[p]);
                                }
                            }
                        });
                    } else {
                        uint32_t row = r0;
                        for (; row + 1u < r1; row += 2u) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp0);
                            const uint8_t* d1 = d0 + row_bytes_down;
                            const uint8_t* s1 = resolve_row_u8_scales(sc.down_base_ptr, row + 1u, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp1);
                            if (row + 2u < r1) {
                                _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_bytes_down), _MM_HINT_T0);
                            }
                            if (preunpack) {
                                unpack_nvfp4_row_avx2(d0, s0, num_groups_down, ud0_ev, ud0_od, ud0_sc);
                                unpack_nvfp4_row_avx2(d1, s1, num_groups_down, ud1_ev, ud1_od, ud1_sc);
                            }
                            const uint32_t dr = row - out_row_off;
                            for (uint32_t k0 = 0; k0 < cnt; k0 += kTokTile) {
                                const uint32_t tc = std::min<uint32_t>(kTokTile, cnt - k0);
                                uint32_t pair_indices[kTokTile];
                                for (uint32_t k = 0; k < tc; ++k) pair_indices[k] = off + k0 + k;
                                float v0[kTokTile], v1[kTokTile];
                                if (preunpack) {
                                    nvfp4_preunpacked_dot2_multi_avx2(ud0_ev, ud0_od, ud0_sc, ud1_ev, ud1_od, ud1_sc,
                                                                      d0, s0, d1, s1,
                                                                      pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                                                      pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                                                      pair_indices, tc, num_groups_down, v0, v1);
                                } else {
                                    nvfp4_row_dot2_multi_avx2(d0, s0, d1, s1,
                                                              pf_inter_q8_even_.data(), pf_inter_q8_odd_.data(),
                                                              pf_inter_bias12_.data(), pf_inter_scales_.data(),
                                                              pair_indices, tc, num_groups_down, v0, v1);
                                }
                                for (uint32_t k = 0; k < tc; ++k) {
                                    const uint32_t p = off + k0 + k;
                                    const uint32_t tok = job.pair_tok[p];
                                    const float w = ds2 * job.pair_w[p];
                                    float* dst = out_base + static_cast<size_t>(tok) * out_stride;
                                    dst[dr] += v0[k] * w;
                                    dst[dr + 1u] += v1[k] * w;
                                }
                            }
                        }
                        for (; row < r1; ++row) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = resolve_row_u8_scales(sc.down_base_ptr, row, sc.dn_row_stride, num_groups_down,
                                                                      sc.is_sc6, sc.down_base_u8, ds_tmp0);
                            const uint32_t dr = row - out_row_off;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t p = off + k;
                                const uint32_t tok = job.pair_tok[p];
                                const int8_t* ie_p = pf_inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int8_t* io_p = pf_inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int32_t* ib_p = pf_inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float* is_p = pf_inter_scales_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float dv = nvfp4_row_dot_avx2(d0, s0, ie_p, io_p, ib_p, is_p, num_groups_down);
                                out_base[static_cast<size_t>(tok) * out_stride + dr] +=
                                    dv * (ds2 * job.pair_w[p]);
                            }
                        }
                    }
                }
            }
            if (use_slice_acc) {
                const uint32_t rw = r1 - r0;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    store_f32_to_f16_slice(slice_acc.data() + static_cast<size_t>(b) * kChunk6,
                                           job.out_f16 + static_cast<size_t>(b) * job.hidden_size + r0, rw);
                }
            }
        }
    } else if (job.stage == 58) {
        // Phase 12C V2 + Wave 1 Decode Grouped Misses (EXTENSA_CPU_MOE_V2=1):
        //  1) Active-token-only P-first x_quant (zero unused tokens, zero atomic contention)
        //  2) Unified zero-Port-5 interleaved VNNI/AVX2 dot + 16-wide F16C / load-verified 3-instr fast scales
        //  3) P-weighted static + dynamic steal tail (100% guided fine steal for num_unique <= 2)
        //  4) Per-expert pipelined Stage 5 -> Stage 6 with Basalt prefetch_until_ready
        //  5) Specialized unrolled Stage 6 down_proj for ng==32 cnt in {1,2,3} + 1-pass K=5..8!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        const uint32_t active_t = job.active_threads;
        const bool allow_onepass_k58 = micro_v3_;
        const bool allow_k43 = k43_micro_;
        const bool has_prequant_x = (job.x_q8_even != nullptr && job.x_q8_odd != nullptr &&
                                     job.x_bias12 != nullptr && job.x_scales != nullptr);
        const int8_t* x_even_ptr = has_prequant_x ? job.x_q8_even : x_q8_even_;
        const int8_t* x_odd_ptr = has_prequant_x ? job.x_q8_odd : x_q8_odd_;
        const int32_t* x_bias_ptr = has_prequant_x ? job.x_bias12 : x_bias12_;
        const float* x_scales_ptr = has_prequant_x ? job.x_scales : x_scales_;
        if (!has_prequant_x && job.x_batch_f32 != nullptr && n_active_toks_ > 0u) {
            const bool dyn_xq = cur_robust_;
            for (uint32_t idx = dyn_xq ? next_xq_.fetch_add(1u, std::memory_order_relaxed) : tid; idx < n_active_toks_;
                 idx = dyn_xq ? next_xq_.fetch_add(1u, std::memory_order_relaxed) : idx + active_t) {
                const uint32_t b = active_toks_[idx];
                quantize_split_q8_16_interleaved(job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size,
                                                 job.hidden_size,
                                                 x_q8_even_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                                 x_q8_odd_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                                 x_bias12_ + static_cast<size_t>(b) * num_groups_in,
                                                 x_scales_ + static_cast<size_t>(b) * num_groups_in);
                xq_done_.fetch_add(1u, std::memory_order_release);
            }
            while (xq_done_.load(std::memory_order_acquire) < n_active_toks_) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;
        const bool is_ecore = (num_pcores_ > 0u && tid >= num_pcores_);

        auto exec_s5_chunk = [&](uint32_t chunk_id) -> uint32_t {
            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const ResolvedExpertScales sc = resolve_expert_scales(
                slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                num_groups_in, job.inter_size, inter_groups);
            const bool fast_gu =
                expert_has_fast_scales(meta, kExpertScaleFastGate | kExpertScaleFastUp, fast_scales_);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = x_even_ptr + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = x_odd_ptr + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = x_bias_ptr + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = x_scales_ptr + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                    constexpr bool kFast = FastTag.value;
                    constexpr bool kSc6 = Sc6Tag.value;
                    for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* gs0 = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* us0 = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        if (dr + 2u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(gs0 + 2u * sc.gu_row_stride), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(us0 + 2u * sc.gu_row_stride), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_v2_avx2<kFast, kSc6>(
                            g0, gs0, u0, us0,
                            g0 + row_bytes_in, gs0 + sc.gu_row_stride,
                            u0 + row_bytes_in, us0 + sc.gu_row_stride,
                            xe, xo, xb, xs, num_groups_in, out4,
                            sc.gate_base_u8, sc.up_base_u8, sc.gate_base_u8, sc.up_base_u8);
                        g16[dr] = out4[0];
                        u16[dr] = out4[1];
                        g16[dr + 1u] = out4[2];
                        u16[dr + 1u] = out4[3];
                    }
                });
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc,
                                                             job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                const size_t p_s = static_cast<size_t>(off) * inter_groups + group_slot_interleaved(g_idx, inter_groups);
                quantize_one_group_q8_16(sw16,
                                         inter_q8_even_.data() + p_g * 8u,
                                         inter_q8_odd_.data() + p_g * 8u,
                                         inter_bias12_[p_s],
                                         inter_scales_[p_s]);
            } else {
                alignas(32) float g16[kMaxBatchTok][16];
                alignas(32) float u16[kMaxBatchTok][16];
                dispatch_fast_sc6(fast_gu, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                    constexpr bool kFast = FastTag.value;
                    constexpr bool kSc6 = Sc6Tag.value;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        const uint32_t r = r0 + dr;
                        const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* g_scale = sc.gate_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                        const uint8_t* u_scale = sc.up_base_ptr + static_cast<size_t>(r) * sc.gu_row_stride;
                        if (dr + 1u < 16u) {
                            _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                        }
                        float gv[kMaxBatchTok], uv[kMaxBatchTok];
                        nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6>(
                            g_data, g_scale, u_data, u_scale,
                            x_even_ptr, x_odd_ptr, x_bias_ptr, x_scales_ptr,
                            job.pair_tok + off, cnt, num_groups_in,
                            gv, uv, allow_onepass_k58, allow_k43,
                            sc.gate_base_u8, sc.up_base_u8);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            g16[k][dr] = gv[k];
                            u16[k][dr] = uv[k];
                        }
                    }
                });
                alignas(32) float sw16[16];
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                        const float gsc = meta->gate_weight_scale2;
                        const float usc = meta->up_weight_scale2;
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc,
                                                                 job.gate_softcap, job.up_softcap);
                        }
                    } else {
                        const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                        const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                        const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                        const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                        _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                        _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                    }
                    const size_t p_g = static_cast<size_t>(off + k) * inter_groups + g_idx;
                    const size_t p_s = static_cast<size_t>(off + k) * inter_groups + group_slot_interleaved(g_idx, inter_groups);
                    quantize_one_group_q8_16(sw16,
                                             inter_q8_even_.data() + p_g * 8u,
                                             inter_q8_odd_.data() + p_g * 8u,
                                             inter_bias12_[p_s],
                                             inter_scales_[p_s]);
                }
            }
            return u;
        };

        // Stage 5 static contiguous range (batch per-expert atomic increments to minimize cache-line bounces!)
        // Robust dispatch: a range is claimed before it is run, so the owner runs it if it arrives in time and
        // otherwise a thread that has run out of work takes it over (below).
        const bool robust = cur_robust_;
        auto run_s5_range = [&](uint32_t s5_b, uint32_t s5_e) {
            uint32_t pending_u = UINT32_MAX;
            uint32_t pending_cnt = 0u;
            for (uint32_t cid = s5_b; cid < s5_e; ++cid) {
                const uint32_t u = exec_s5_chunk(cid);
                if (use_pipelined_s56_) {
                    if (u == pending_u) {
                        ++pending_cnt;
                    } else {
                        if (pending_cnt > 0u) {
                            exp_s5_done_[pending_u].val.fetch_add(pending_cnt, std::memory_order_release);
                        }
                        pending_u = u;
                        pending_cnt = 1u;
                    }
                }
            }
            if (use_pipelined_s56_ && pending_cnt > 0u) {
                exp_s5_done_[pending_u].val.fetch_add(pending_cnt, std::memory_order_release);
            }
        };
        auto claim = [](PaddedAtomicU32& f) {
            uint32_t z = 0u;
            return f.val.load(std::memory_order_relaxed) == 0u &&
                   f.val.compare_exchange_strong(z, 1u, std::memory_order_acq_rel);
        };
        if (!robust || (tid < kMaxClaimThreads && claim(s5_claim_[tid]))) {
            run_s5_range(s5_start_[tid], s5_end_[tid]);
        }

        // Stage 5 dynamic steal tail (E-cores yield final <=4 chunks to P-cores to eliminate straggler tail!)
        const uint32_t ecore_tail_guard = (micro_v3_ && job.num_experts <= 2u && num_pcores_ > 0u)
                                              ? std::min<uint32_t>(num_pcores_, 4u)
                                              : 4u;
        while (true) {
            if (is_ecore && total_chunks5 > 8u &&
                next_work_.load(std::memory_order_relaxed) + ecore_tail_guard >= total_chunks5) {
                break;
            }
            const uint32_t cid = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (cid >= total_chunks5) break;
            const uint32_t u = exec_s5_chunk(cid);
            if (use_pipelined_s56_) {
                exp_s5_done_[u].val.fetch_add(1u, std::memory_order_release);
            }
        }

        if (robust) {
            for (uint32_t t = 0; t < active_t && t < kMaxClaimThreads; ++t) {
                if (t != tid && s5_end_[t] > s5_start_[t] && claim(s5_claim_[t])) run_s5_range(s5_start_[t], s5_end_[t]);
            }
        }

        if (!use_pipelined_s56_) {
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
            while (phase5_done_.load(std::memory_order_acquire) < active_t) {
                _mm_pause();
            }
        }

        // Stage 6: Deterministic u = 0..num_experts-1 Down + Weighted Accumulate!
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;

        auto exec_s6_range = [&](uint32_t r0, uint32_t r1) {
            for (uint32_t b = 0; b < job.batch_toks; ++b) {
                std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0,
                            (r1 - r0) * sizeof(float));
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const ResolvedExpertScales sc = resolve_expert_scales(
                    slot, meta, job.gate_scale_off, job.up_scale_off, job.down_scale_off,
                    num_groups_in, job.inter_size, num_groups_down);
                if (use_pipelined_s56_) {
                    // Basalt prefetch_until_ready: warm upcoming down_proj rows into L1/L2 while waiting
                    // for Stage 5 completion instead of idle spinning!
                    uint32_t pf_row = r0;
                    const uint32_t pf_end = std::min(r0 + 8u, r1);
                    while (exp_s5_done_[u].val.load(std::memory_order_acquire) < inter_groups) {
                        if (micro_v3_ && pf_row < pf_end) {
                            const uint8_t* dpf = slot + job.down_data_off + static_cast<size_t>(pf_row) * row_bytes_down;
                            const uint8_t* spf = sc.down_base_ptr + static_cast<size_t>(pf_row) * sc.dn_row_stride;
                            _mm_prefetch(reinterpret_cast<const char*>(dpf), _MM_HINT_T0);
                            if (row_bytes_down >= 128u) {
                                _mm_prefetch(reinterpret_cast<const char*>(dpf + 128u), _MM_HINT_T0);
                            }
                            _mm_prefetch(reinterpret_cast<const char*>(spf), _MM_HINT_T0);
                            ++pf_row;
                        } else {
                            _mm_pause();
                        }
                    }
                }
                const bool fast_d = expert_has_fast_scales(meta, kExpertScaleFastDown, fast_scales_);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                    const int8_t* ie = inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    if (num_groups_down == 32u) {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            down_range_cnt1_ng32_v2<FastTag.value, Sc6Tag.value>(
                                slot + job.down_data_off, sc.down_base_ptr,
                                ie, io, ib, is, dst, r0, r1, w, 0u, sc.down_base_u8);
                        });
                    } else {
                        dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                            constexpr bool kFast = FastTag.value;
                            constexpr bool kSc6 = Sc6Tag.value;
                            uint32_t row = r0;
                            for (; row + 3u < r1; row += 4u) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                if (row + 4u < r1) {
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                                }
                                float out4[4];
                                nvfp4_row_dot4_v2_avx2<kFast, kSc6>(
                                    d0, s0,
                                    d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                    d0 + 2u * row_bytes_down, s0 + 2u * sc.dn_row_stride,
                                    d0 + 3u * row_bytes_down, s0 + 3u * sc.dn_row_stride,
                                    ie, io, ib, is, num_groups_down, out4,
                                    sc.down_base_u8, sc.down_base_u8, sc.down_base_u8, sc.down_base_u8);
                                dst[row + 0u] += out4[0] * w;
                                dst[row + 1u] += out4[1] * w;
                                dst[row + 2u] += out4[2] * w;
                                dst[row + 3u] += out4[3] * w;
                            }
                            for (; row < r1; ++row) {
                                const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                                const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6>(
                                    d0, s0, ie, io, ib, is, num_groups_down, sc.down_base_u8);
                                dst[row] += dv * w;
                            }
                        });
                    }
                } else if (cnt == 2u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt2_ng32_v2<FastTag.value, Sc6Tag.value>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            job.out_f32 + static_cast<size_t>(tok0) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok1) * job.hidden_size,
                            r0, r1, w0, w1, 0u, sc.down_base_u8);
                    });
                } else if (micro_v3_ && cnt == 3u && num_groups_down == 32u) {
                    const uint32_t tok0 = job.pair_tok[off];
                    const uint32_t tok1 = job.pair_tok[off + 1u];
                    const uint32_t tok2 = job.pair_tok[off + 2u];
                    const float w0 = ds2 * job.pair_w[off];
                    const float w1 = ds2 * job.pair_w[off + 1u];
                    const float w2 = ds2 * job.pair_w[off + 2u];
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        down_range_cnt3_ng32_v2<FastTag.value, Sc6Tag.value>(
                            slot + job.down_data_off, sc.down_base_ptr,
                            inter_q8_even_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 1u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 1u) * 32u,
                            inter_q8_even_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            inter_q8_odd_.data() + static_cast<size_t>(off + 2u) * 32u * 8u,
                            inter_bias12_.data() + static_cast<size_t>(off + 2u) * 32u,
                            inter_scales_.data() + static_cast<size_t>(off + 2u) * 32u,
                            job.out_f32 + static_cast<size_t>(tok0) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok1) * job.hidden_size,
                            job.out_f32 + static_cast<size_t>(tok2) * job.hidden_size,
                            r0, r1, w0, w1, w2, 0u, sc.down_base_u8);
                    });
                } else {
                    uint32_t pair_indices[kMaxBatchTok];
                    for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;
                    dispatch_fast_sc6(fast_d, sc.is_sc6, [&](auto FastTag, auto Sc6Tag) {
                        constexpr bool kFast = FastTag.value;
                        constexpr bool kSc6 = Sc6Tag.value;
                        uint32_t row = r0;
                        for (; row + 1u < r1; row += 2u) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            if (row + 6u < r1) {
                                const uint8_t* pf = d0 + 6u * row_bytes_down;
                                _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + 128u), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + row_bytes_down), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pf + row_bytes_down + 128u), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(s0 + 6u * sc.dn_row_stride), _MM_HINT_T0);
                            }
                            float v0[kMaxBatchTok], v1[kMaxBatchTok];
                            nvfp4_row_dot2_multi_v2_avx2<kFast, kSc6>(
                                d0, s0, d0 + row_bytes_down, s0 + sc.dn_row_stride,
                                inter_q8_even_.data(), inter_q8_odd_.data(),
                                inter_bias12_.data(), inter_scales_.data(),
                                pair_indices, cnt, num_groups_down, v0, v1,
                                allow_onepass_k58, allow_k43,
                                sc.down_base_u8, sc.down_base_u8);
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t tok = job.pair_tok[off + k];
                                const float w = ds2 * job.pair_w[off + k];
                                float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                                dst[row] += v0[k] * w;
                                dst[row + 1u] += v1[k] * w;
                            }
                        }
                        for (; row < r1; ++row) {
                            const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                            const uint8_t* s0 = sc.down_base_ptr + static_cast<size_t>(row) * sc.dn_row_stride;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                const uint32_t p = off + k;
                                const uint32_t tok = job.pair_tok[p];
                                const int8_t* ie_p = inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int8_t* io_p = inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u;
                                const int32_t* ib_p = inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float* is_p = inter_scales_.data() + static_cast<size_t>(p) * num_groups_down;
                                const float dv = nvfp4_row_dot_v2_avx2<kFast, kSc6>(
                                    d0, s0, ie_p, io_p, ib_p, is_p, num_groups_down, sc.down_base_u8);
                                job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] +=
                                    dv * (ds2 * job.pair_w[p]);
                            }
                        }
                    });
                }
            }
            if (job.out_f16 != nullptr) {
                const uint32_t rw = r1 - r0;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    store_f32_to_f16_slice(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0,
                                           job.out_f16 + static_cast<size_t>(b) * job.hidden_size + r0,
                                           rw);
                }
            }
            if (job.done_flag != nullptr) {
                // Async job: the thread that completes the last output row publishes the result (the GPU waits on it).
                if (s6_rows_done_.fetch_add(r1 - r0, std::memory_order_acq_rel) + (r1 - r0) == job.hidden_size) {
                    async_t1_tsc_.store(read_tsc_fast(), std::memory_order_relaxed);
                    _mm_sfence();
                    *job.done_flag = job.done_seq;
                    _mm_sfence();
                }
            }
        };

        // Stage 6 static contiguous band + 16-row dynamic steal tail (with P-only final-tail guard)
        if (s6_end_[tid] > s6_start_[tid] && (!robust || (tid < kMaxClaimThreads && claim(s6_claim_[tid])))) {
            exec_s6_range(s6_start_[tid], s6_end_[tid]);
        }
        while (true) {
            if (is_ecore && job.hidden_size >= 256u &&
                next_work6_.load(std::memory_order_relaxed) + 64u >= job.hidden_size) {
                break;
            }
            const uint32_t r0 = next_work6_.fetch_add(16u, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            exec_s6_range(r0, std::min(r0 + 16u, job.hidden_size));
        }
        if (robust) {
            for (uint32_t t = 0; t < active_t && t < kMaxClaimThreads; ++t) {
                if (t != tid && s6_end_[t] > s6_start_[t] && claim(s6_claim_[t])) exec_s6_range(s6_start_[t], s6_end_[t]);
            }
        }
    }
}

void CpuNvfp4Pool::run_grouped_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      const float* x_batch,
                                      float* out_batch,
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
                                      CpuStageProfile* prof,
                                      float gate_softcap,
                                      float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    // 1. Setup fused job (x_batch quantized in parallel by all workers at entry of Stage 56!)
    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = x_batch;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.x_q8_even = nullptr;
    cur_job_.x_q8_odd = nullptr;
    cur_job_.x_bias12 = nullptr;
    cur_job_.x_scales = nullptr;
    cur_job_.out_f32 = out_batch;
    cur_job_.out_f16 = nullptr;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    // 2. Single-barrier fused x_quant + Stage 5 (Gate+Up+SiLU+inline q8_16 quant) -> Stage 6 (Down+Accum)!
    if (!moe_v2_) {
        dispatch_stage(56);
    } else {
        // Build active-token list so x_quant skips tokens with zero CPU misses.
        n_active_toks_ = 0u;
        if (batch <= 64u) {
            uint64_t mask = 0ull;
            for (uint32_t u = 0; u < num_unique; ++u) {
                const uint32_t off = unique_off[u];
                const uint32_t cnt = unique_cnt[u];
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t tok = pair_tok[off + k];
                    if (tok < batch) {
                        const uint64_t bit = 1ull << tok;
                        if ((mask & bit) == 0ull) {
                            mask |= bit;
                            active_toks_[n_active_toks_++] = tok;
                        }
                    }
                }
            }
        } else {
            for (uint32_t b = 0; b < std::min<uint32_t>(batch, 64u); ++b) {
                active_toks_[n_active_toks_++] = b;
            }
        }

        // Per-expert Stage 5->6 pipelining (eliminates global Stage-5 barrier tail when num_unique <= 32).
        use_pipelined_s56_ = (num_unique <= kMaxPipelinedExperts);
        if (use_pipelined_s56_) {
            for (uint32_t u = 0; u < num_unique; ++u) {
                exp_s5_done_[u].val.store(0u, std::memory_order_relaxed);
            }
        }

        bool measure_probe = false;
        const uint32_t eff_t = select_hybrid_active_threads(num_unique, measure_probe);
        plan_v2_partitions(num_unique, hidden_size, inter_size, eff_t);
        const auto tp0 = measure_probe ? Clock::now() : Clock::time_point{};
        dispatch_stage(58, eff_t);
        if (measure_probe) {
            const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
            const double bytes_gb =
                static_cast<double>(num_unique) *
                (static_cast<double>(hidden_size) * static_cast<double>(inter_size) * (27.0 / 16.0)) * 1e-9;
            record_hybrid_probe_sample(eff_t, dt_ms, bytes_gb);
        }
    }

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

bool CpuNvfp4Pool::start_grouped_misses_q8_f16_async(const uint8_t* const* unique_slots,
                                                     const uint32_t* unique_off,
                                                     const uint32_t* unique_cnt,
                                                     uint32_t num_unique,
                                                     const uint32_t* pair_tok,
                                                     const float* pair_w,
                                                     const int8_t* x_q8_even,
                                                     const int8_t* x_q8_odd,
                                                     const int32_t* x_bias12,
                                                     const float* x_scales,
                                                     float* out_batch_f32,
                                                     uint16_t* out_batch_f16,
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
                                                     volatile uint32_t* done_flag,
                                                     uint32_t done_seq) {
    if (async_pending_) (void) finish_async();
    if (num_unique == 0 || batch == 0 || done_flag == nullptr || out_batch_f16 == nullptr) return false;
    if (num_threads_ == 0) init(0);
    if (num_unique > kMaxPipelinedExperts || hybrid_auto_eligible_ || (robust_mode_ != 1u && robust_mode_ != 3u)) return false;
    const uint32_t pairs = unique_off[num_unique - 1u] + unique_cnt[num_unique - 1u];
    if (pairs > 512u) return false;
    const uint32_t eff_t = active_threads_;
    if (eff_t < 2u || eff_t > kMaxClaimThreads || (hidden_size & 15u) != 0u) return false;

    std::memcpy(async_slots_, unique_slots, num_unique * sizeof(async_slots_[0]));
    std::memcpy(async_off_, unique_off, num_unique * sizeof(uint32_t));
    std::memcpy(async_cnt_, unique_cnt, num_unique * sizeof(uint32_t));
    std::memcpy(async_tok_, pair_tok, pairs * sizeof(uint32_t));
    std::memcpy(async_w_, pair_w, pairs * sizeof(float));
    cur_job_.host_slots = async_slots_;
    cur_job_.unique_off = async_off_;
    cur_job_.unique_cnt = async_cnt_;
    cur_job_.pair_tok = async_tok_;
    cur_job_.pair_w = async_w_;
    cur_job_.x_batch_f32 = nullptr;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.x_q8_even = x_q8_even;
    cur_job_.x_q8_odd = x_q8_odd;
    cur_job_.x_bias12 = x_bias12;
    cur_job_.x_scales = x_scales;
    cur_job_.out_f32 = out_batch_f32;
    cur_job_.out_f16 = out_batch_f16;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = 0.0f;
    cur_job_.up_softcap = 0.0f;
    cur_job_.done_flag = done_flag;
    cur_job_.done_seq = done_seq;

    n_active_toks_ = 0u;
    use_pipelined_s56_ = true;
    for (uint32_t u = 0; u < num_unique; ++u) exp_s5_done_[u].val.store(0u, std::memory_order_relaxed);
    // The caller joins late, so its static ranges are empty: plan for the workers and shift by one. Range bounds stay
    // on 16-row / whole-chunk units, so every output element is computed by the same arithmetic as before.
    plan_v2_partitions(num_unique, hidden_size, inter_size, eff_t - 1u);
    for (uint32_t t = eff_t - 1u; t >= 1u; --t) {
        s5_start_[t] = s5_start_[t - 1u]; s5_end_[t] = s5_end_[t - 1u];
        s6_start_[t] = s6_start_[t - 1u]; s6_end_[t] = s6_end_[t - 1u];
    }
    s5_start_[0] = s5_end_[0] = 0u;
    s6_start_[0] = s6_end_[0] = 0u;
    async_t0_tsc_ = read_tsc_fast();
    async_t1_tsc_.store(0u, std::memory_order_relaxed);
    const bool robust = dispatch_begin(58, eff_t);
    if (!robust) {  // not reachable with the checks above; run it synchronously (the flag is still published)
        dispatch_end(58, eff_t, false);
        cur_job_.done_flag = nullptr;
        return true;
    }
    async_eff_t_ = eff_t;
    async_pending_ = true;
    return true;
}

double CpuNvfp4Pool::finish_async() {
    if (!async_pending_) return 0.0;
    async_pending_ = false;
    dispatch_end(58, async_eff_t_, true);
    cur_job_.done_flag = nullptr;
    const uint64_t t1 = async_t1_tsc_.load(std::memory_order_relaxed);
    return (t1 > async_t0_tsc_) ? static_cast<double>(t1 - async_t0_tsc_) / (static_cast<double>(tsc_per_us_) * 1000.0) : 0.0;
}

void CpuNvfp4Pool::run_grouped_misses_q8_f16(const uint8_t* const* unique_slots,
                                             const uint32_t* unique_off,
                                             const uint32_t* unique_cnt,
                                             uint32_t num_unique,
                                             const uint32_t* pair_tok,
                                             const float* pair_w,
                                             const int8_t* x_q8_even,
                                             const int8_t* x_q8_odd,
                                             const int32_t* x_bias12,
                                             const float* x_scales,
                                             float* out_batch_f32,
                                             uint16_t* out_batch_f16,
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
                                             CpuStageProfile* prof,
                                             float gate_softcap,
                                             float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = nullptr;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.x_q8_even = x_q8_even;
    cur_job_.x_q8_odd = x_q8_odd;
    cur_job_.x_bias12 = x_bias12;
    cur_job_.x_scales = x_scales;
    cur_job_.out_f32 = out_batch_f32;
    cur_job_.out_f16 = out_batch_f16;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    n_active_toks_ = 0u;
    use_pipelined_s56_ = (num_unique <= kMaxPipelinedExperts);
    if (use_pipelined_s56_) {
        for (uint32_t u = 0; u < num_unique; ++u) {
            exp_s5_done_[u].val.store(0u, std::memory_order_relaxed);
        }
    }

    bool measure_probe = false;
    const uint32_t eff_t = select_hybrid_active_threads(num_unique, measure_probe);
    plan_v2_partitions(num_unique, hidden_size, inter_size, eff_t);
    const auto tp0 = measure_probe ? Clock::now() : Clock::time_point{};
    dispatch_stage(58, eff_t);
    if (measure_probe) {
        const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        const double bytes_gb =
            static_cast<double>(num_unique) *
            (static_cast<double>(hidden_size) * static_cast<double>(inter_size) * (27.0 / 16.0)) * 1e-9;
        record_hybrid_probe_sample(eff_t, dt_ms, bytes_gb);
    }

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void quantize_split_q8_16_interleaved_ref(const float* x,
                                          uint32_t n,
                                          int8_t* q_even,
                                          int8_t* q_odd,
                                          int32_t* bias12,
                                          float* scales) {
    quantize_split_q8_16_interleaved(x, n, q_even, q_odd, bias12, scales);
}

void CpuNvfp4Pool::run_prefill_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      uint32_t total_pairs,
                                      const float* x_batch,
                                      float* out_batch,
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
                                      CpuStageProfile* prof,
                                      float gate_softcap,
                                      float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (batch == 0 || hidden_size == 0) return;
    if (num_unique == 0 || total_pairs == 0) {
        std::memset(out_batch, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    const size_t x_groups = static_cast<size_t>(batch) * (hidden_size >> 4);
    const size_t x_bytes = x_groups * 8u;
    if (pf_x_q8_even_.size() < x_bytes) {
        pf_x_q8_even_.resize(x_bytes);
        pf_x_q8_odd_.resize(x_bytes);
        pf_x_bias12_.resize(x_groups);
        pf_x_scales_.resize(x_groups);
    }

    const size_t inter_groups = static_cast<size_t>(total_pairs) * (inter_size >> 4);
    const size_t inter_bytes = inter_groups * 8u;
    if (pf_inter_q8_even_.size() < inter_bytes) {
        pf_inter_q8_even_.resize(inter_bytes);
        pf_inter_q8_odd_.resize(inter_bytes);
        pf_inter_bias12_.resize(inter_groups);
        pf_inter_scales_.resize(inter_groups);
    }

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = x_batch;
    cur_job_.x_batch_bf16 = nullptr;
    cur_job_.out_f32 = out_batch;
    cur_job_.out_f16 = nullptr;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(57);

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_prefill_misses_bf16_f16(const uint8_t* const* unique_slots,
                                               const uint32_t* unique_off,
                                               const uint32_t* unique_cnt,
                                               uint32_t num_unique,
                                               const uint32_t* pair_tok,
                                               const float* pair_w,
                                               uint32_t total_pairs,
                                               const uint16_t* x_batch_bf16,
                                               uint16_t* out_batch_f16,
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
                                               CpuStageProfile* prof,
                                               float gate_softcap,
                                               float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (batch == 0 || hidden_size == 0) return;
    if (num_unique == 0 || total_pairs == 0) {
        std::memset(out_batch_f16, 0, static_cast<size_t>(batch) * hidden_size * sizeof(uint16_t));
        return;
    }
    if (num_threads_ == 0) init(0);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    const size_t x_groups = static_cast<size_t>(batch) * (hidden_size >> 4);
    const size_t x_bytes = x_groups * 8u;
    if (pf_x_q8_even_.size() < x_bytes) {
        pf_x_q8_even_.resize(x_bytes);
        pf_x_q8_odd_.resize(x_bytes);
        pf_x_bias12_.resize(x_groups);
        pf_x_scales_.resize(x_groups);
    }

    const size_t inter_groups = static_cast<size_t>(total_pairs) * (inter_size >> 4);
    const size_t inter_bytes = inter_groups * 8u;
    if (pf_inter_q8_even_.size() < inter_bytes) {
        pf_inter_q8_even_.resize(inter_bytes);
        pf_inter_q8_odd_.resize(inter_bytes);
        pf_inter_bias12_.resize(inter_groups);
        pf_inter_scales_.resize(inter_groups);
    }

    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = nullptr;
    cur_job_.x_batch_bf16 = x_batch_bf16;
    cur_job_.out_f32 = nullptr;
    cur_job_.out_f16 = out_batch_f16;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(57);

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_single_expert_batched(const uint8_t* host_slot,
                                             const float* const* x_ptrs,
                                             const float* weights,
                                             float* const* out_ptrs,
                                             uint32_t n_tok,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t down_data_off,
                                             uint64_t down_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap,
                                             float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (n_tok == 0) return;
    if (num_threads_ == 0) init(10);

    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(x_ptrs[b], hidden_size,
                             x_q8_even_ + b * x_groups * 8u,
                             x_q8_odd_ + b * x_groups * 8u,
                             x_bias12_ + b * x_groups,
                             x_scales_ + b * x_groups);
    }

    cur_job_.single_slot = host_slot;
    cur_job_.weights = weights;
    cur_job_.batch_out_ptrs = out_ptrs;
    cur_job_.batch_toks = n_tok;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(3);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(inter_f32_.data() + b * inter_size, inter_size,
                             inter_q8_even_.data() + b * inter_groups * 8u,
                             inter_q8_odd_.data() + b * inter_groups * 8u,
                             inter_bias12_.data() + b * inter_groups,
                             inter_scales_.data() + b * inter_groups);
    }

    dispatch_stage(4);
}

void CpuNvfp4Pool::run_experts(const uint8_t* const* host_slots,
                               const float* weights,
                               uint32_t num_experts,
                               const float* x_f32,
                               float* out_f32,
                               uint32_t hidden_size,
                               uint32_t inter_size,
                               uint64_t gate_data_off,
                               uint64_t gate_scale_off,
                               uint64_t up_data_off,
                               uint64_t up_scale_off,
                               uint64_t down_data_off,
                               uint64_t down_scale_off,
                               uint64_t meta_off,
                               float gate_softcap,
                               float up_softcap) {
    if (async_pending_) (void) finish_async();
    if (num_experts == 0) {
        std::memset(out_f32, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(8);

    quantize_split_q8_16(x_f32, hidden_size, x_q8_even_, x_q8_odd_, x_bias12_, x_scales_);

    cur_job_.host_slots = host_slots;
    cur_job_.weights = weights;
    cur_job_.out_f32 = out_f32;
    cur_job_.num_experts = num_experts;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(1);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t k = 0; k < num_experts; ++k) {
        quantize_split_q8_16(inter_f32_.data() + k * inter_size, inter_size,
                             inter_q8_even_.data() + k * inter_groups * 8u,
                             inter_q8_odd_.data() + k * inter_groups * 8u,
                             inter_bias12_.data() + k * inter_groups,
                             inter_scales_.data() + k * inter_groups);
    }

    dispatch_stage(2);
}

}  // namespace extensa::ops
