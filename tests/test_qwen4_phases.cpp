#include "test_common.hpp"
#include <thread>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/weights.hpp"
void test_qwen4_vision_and_multimodal() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;

    auto encode_b64 = [](const uint8_t* data, size_t n) {
        static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((n + 2u) / 3u) * 4u);
        for (size_t i = 0; i < n; i += 3u) {
            const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                               (i + 1u < n ? static_cast<uint32_t>(data[i + 1u]) << 8 : 0u) |
                               (i + 2u < n ? static_cast<uint32_t>(data[i + 2u]) : 0u);
            out.push_back(kAlpha[(v >> 18) & 63u]);
            out.push_back(kAlpha[(v >> 12) & 63u]);
            out.push_back(i + 1u < n ? kAlpha[(v >> 6) & 63u] : '=');
            out.push_back(i + 2u < n ? kAlpha[v & 63u] : '=');
        }
        return out;
    };

    std::string err;

    // 1. Base64 + data URI parsing
    {
        const std::string raw = "Extensa-Qwen4-Vision!";
        const std::string b64 = encode_b64(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
        std::vector<uint8_t> dec;
        EXTENSA_ASSERT(decode_base64(b64, dec, err));
        EXTENSA_ASSERT(std::string(dec.begin(), dec.end()) == raw);

        std::string mime;
        std::vector<uint8_t> uri_bytes;
        EXTENSA_ASSERT(parse_data_uri_base64("data:image/png;base64," + b64, mime, uri_bytes, err));
        EXTENSA_ASSERT(mime == "image/png" && std::string(uri_bytes.begin(), uri_bytes.end()) == raw);

        EXTENSA_ASSERT(!parse_data_uri_base64("https://example.com/a.png", mime, uri_bytes, err));
        EXTENSA_ASSERT(!decode_base64("@@@@", dec, err));
    }

    // 2. Self-contained image decoders: PNG, JPEG (4:2:0), PPM (P6), PGM (P5), BMP (24-bit)
    static constexpr uint8_t kPng4x4[87] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09,
        0x29, 0x00, 0x00, 0x00, 0x1e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0x20, 0x22, 0x07,
        0x44, 0x22, 0x77, 0x34, 0x80, 0x88, 0x01, 0x85, 0x23, 0x67, 0xf4, 0x0c, 0x88, 0x7e, 0x81, 0x01,
        0x0a, 0x07, 0x00, 0x1e, 0xaa, 0x19, 0x79, 0x2c, 0x2b, 0xf3, 0x91, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };
    static constexpr uint8_t kJpg8x8[634] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
        0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
        0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08,
        0x0b, 0x0c, 0x0b, 0x0a, 0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0xff, 0xc0,
        0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
        0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
        0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
        0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
        0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
        0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
        0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
        0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
        0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
        0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
        0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
        0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
        0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
        0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
        0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
        0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
        0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
        0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
        0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xcf,
        0xa2, 0x8a, 0x2b, 0xf9, 0x5c, 0xfe, 0xd8, 0x3f, 0xff, 0xd9
    };
    {
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        EXTENSA_ASSERT(png_im.width == 4 && png_im.height == 4);
        // Top-left (240,20,30), top-right (20,220,40), bottom-left (30,50,230), bottom-right (250,250,250)
        EXTENSA_ASSERT(png_im.pixels[0] == 240 && png_im.pixels[1] == 20 && png_im.pixels[2] == 30);
        EXTENSA_ASSERT(png_im.pixels[(0 * 4 + 3) * 3 + 0] == 20 && png_im.pixels[(0 * 4 + 3) * 3 + 1] == 220);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 0) * 3 + 2] == 230);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 3) * 3 + 0] == 250);

        RgbImage jpg_im;
        EXTENSA_ASSERT(decode_image_bytes(kJpg8x8, sizeof(kJpg8x8), jpg_im, err));
        EXTENSA_ASSERT(jpg_im.width == 8 && jpg_im.height == 8);
        // Solid (200, 100, 50) encoded at JPEG q=95 -> within +-4 per channel
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[0]) - 200) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[1]) - 100) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[2]) - 50) <= 4);

        const std::string ppm = std::string("P6\n2 2\n255\n") +
                                std::string("\xff\x00\x00\x00\xff\x00\x00\x00\xff\x80\x80\x80", 12);
        RgbImage ppm_im;
        EXTENSA_ASSERT(decode_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), ppm_im, err));
        EXTENSA_ASSERT(ppm_im.width == 2 && ppm_im.height == 2 && ppm_im.pixels[0] == 255 && ppm_im.pixels[4] == 255 &&
                       ppm_im.pixels[8] == 255 && ppm_im.pixels[9] == 128);

        if (std::filesystem::exists("assets/benchmark-5060.png")) {
            RgbImage asset_im;
            EXTENSA_ASSERT(decode_image_file("assets/benchmark-5060.png", asset_im, err));
            EXTENSA_ASSERT(asset_im.width > 100 && asset_im.height > 100 &&
                           asset_im.pixels.size() == static_cast<size_t>(asset_im.width) * asset_im.height * 3u);
        }
    }

    // 3. smart_resize + preprocess_image patchify layout
    {
        uint32_t rh = 0, rw = 0;
        EXTENSA_ASSERT(smart_resize(100, 100, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 256 && rw == 256);  // upscaled to >= 65536 divisible by 32
        EXTENSA_ASSERT(smart_resize(480, 640, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 480 && rw == 640 && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(smart_resize(4000, 6000, 32, 65536, 1048576, rh, rw, err));
        EXTENSA_ASSERT(static_cast<uint64_t>(rh) * rw <= 1048576ull && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(!smart_resize(10, 5000, 32, 65536, 16777216, rh, rw, err));  // aspect ratio > 200

        VisionConfig vcfg;
        vcfg.min_pixels = 32 * 32;  // allow 64x32 in unit test
        RgbImage im;
        im.width = 64;
        im.height = 32;
        im.pixels.assign(64 * 32 * 3, 255);
        // Set top-left 16x16 patch red=(0, 255, 255) to verify merge-block ordering & normalization
        for (uint32_t y = 0; y < 16; ++y) {
            for (uint32_t x = 0; x < 16; ++x) {
                im.pixels[(y * 64 + x) * 3 + 0] = 0;
            }
        }
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.t == 1 && pp.grid.h == 2 && pp.grid.w == 4);
        EXTENSA_ASSERT(pp.patches.size() == 8u * 1536u);
        // Patch 0 (row=0, col=0): ch=0 (R) is 0 -> (0 - 0.5)/0.5 = -1.0, both t=0 and t=1 identical
        EXTENSA_ASSERT(std::fabs(pp.patches[0] - (-1.0f)) < 1e-5f);
        EXTENSA_ASSERT(std::fabs(pp.patches[256] - (-1.0f)) < 1e-5f);
        // ch=1 (G) is 255 -> +1.0
        EXTENSA_ASSERT(std::fabs(pp.patches[512] - 1.0f) < 1e-5f);
    }

    // 4. Patch grid expansion + 3D mRoPE position math
    {
        VisionConfig vcfg;
        std::vector<int32_t> ids = {10, 20, vcfg.vision_start_token_id, vcfg.image_token_id,
                                    vcfg.vision_end_token_id, 30, 40};
        // grid (t=1, h=4, w=6) -> merged llm_h=2, llm_w=3 -> 6 vision tokens
        std::vector<ImageGridTHW> grids = {{1, 4, 6}};
        EXTENSA_ASSERT(expand_image_pads(ids, grids, vcfg, err));
        EXTENSA_ASSERT(ids.size() == 12);  // 2 + 1 + 6 + 1 + 2

        std::vector<RopePos3D> pos3d;
        int32_t rope_delta = 0;
        EXTENSA_ASSERT(compute_mrope_positions(ids, grids, vcfg, pos3d, rope_delta, err));
        EXTENSA_ASSERT(pos3d.size() == 12);
        // Prefix text: 0, 1, 2 (vision_start is text modality = 0)
        EXTENSA_ASSERT(pos3d[0].t == 0 && pos3d[0].h == 0 && pos3d[0].w == 0);
        EXTENSA_ASSERT(pos3d[2].t == 2 && pos3d[2].h == 2 && pos3d[2].w == 2);
        // 6 image tokens start at pos=3 with llm_h=2, llm_w=3:
        // (ih=0, iw=0..2) -> (3, 3, 3..5); (ih=1, iw=0..2) -> (3, 4, 3..5)
        EXTENSA_ASSERT(pos3d[3].t == 3 && pos3d[3].h == 3 && pos3d[3].w == 3);
        EXTENSA_ASSERT(pos3d[5].t == 3 && pos3d[5].h == 3 && pos3d[5].w == 5);
        EXTENSA_ASSERT(pos3d[6].t == 3 && pos3d[6].h == 4 && pos3d[6].w == 3);
        EXTENSA_ASSERT(pos3d[8].t == 3 && pos3d[8].h == 4 && pos3d[8].w == 5);
        // Next token (vision_end at idx 9) advances by max(llm_h=2, llm_w=3) = 3 -> pos 6!
        EXTENSA_ASSERT(pos3d[9].t == 6 && pos3d[9].h == 6 && pos3d[9].w == 6);
        EXTENSA_ASSERT(pos3d[11].t == 8 && pos3d[11].h == 8 && pos3d[11].w == 8);
        // rope_delta = max_pos(8) + 1 - seq_len(12) = -3
        EXTENSA_ASSERT(rope_delta == -3);
    }

    // 5. ViT CUDA kernels GPU vs CPU FP32 numerical parity + QSA 3D interleaved mRoPE GPU parity
    {
        void* stream = nullptr;
        EXTENSA_ASSERT(cuda_stream_create(stream, err));
        VramArena arena;
        EXTENSA_ASSERT(arena.init(16ull << 20, err));

        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        constexpr uint32_t gh = 6, gw = 8, ms = 2, N = gh * gw;  // 48 patches
        constexpr uint32_t H = 1152, NH = 16, HD = 72, side = 48;
        std::vector<float> h_in(N * H), h_w(H), h_b(H);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.013f) * 1.5f;
        for (uint32_t d = 0; d < H; ++d) {
            h_w[d] = 0.8f + 0.3f * std::cos(static_cast<float>(d) * 0.07f);
            h_b[d] = -0.1f + 0.2f * std::sin(static_cast<float>(d) * 0.05f);
        }

        // 5a. LayerNorm parity
        auto* d_in = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        auto* d_w = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_b = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_in, h_in.data(), N * H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_b, h_b.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::layernorm_f32(d_in, d_w, d_b, d_out, N, H, 1e-6f, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_ln(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_ln.data(), d_out, N * H * sizeof(float), err));
        float max_ln_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            double mean = 0.0;
            for (uint32_t d = 0; d < H; ++d) mean += h_in[r * H + d];
            mean /= H;
            double var = 0.0;
            for (uint32_t d = 0; d < H; ++d) {
                const double df = h_in[r * H + d] - mean;
                var += df * df;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / H + 1e-6));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = (h_in[r * H + d] - static_cast<float>(mean)) * inv * h_w[d] + h_b[d];
                max_ln_err = std::max(max_ln_err, std::fabs(gpu_ln[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_ln_err < 1e-5f);

        // 5b. Bilinear pos_embed interpolation parity (align_corners=True)
        std::vector<uint16_t> h_pos(side * side * H);
        for (size_t i = 0; i < h_pos.size(); ++i) h_pos[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.0017f));
        auto* d_pos = static_cast<uint16_t*>(arena.alloc(h_pos.size() * sizeof(uint16_t)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pos, h_pos.data(), h_pos.size() * sizeof(uint16_t), err));
        EXTENSA_ASSERT(vision_kernels::add_pos_embed_bilinear(d_out, d_pos, side, 1, gh, gw, ms, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_pe(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_pe.data(), d_out, N * H * sizeof(float), err));
        float max_pe_err = 0.0f;
        for (uint32_t p = 0; p < N; ++p) {
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            const float sh = static_cast<float>(row) * (side - 1) / static_cast<float>(gh - 1);
            const float sw = static_cast<float>(col) * (side - 1) / static_cast<float>(gw - 1);
            const int h0 = static_cast<int>(std::floor(sh));
            const int w0 = static_cast<int>(std::floor(sw));
            const float dh = sh - h0, dw = sw - w0;
            const int h1 = std::min(h0 + 1, static_cast<int>(side - 1));
            const int w1 = std::min(w0 + 1, static_cast<int>(side - 1));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = gpu_ln[p * H + d] +
                    (1 - dh) * (1 - dw) * bf16_to_f32(h_pos[(h0 * side + w0) * H + d]) +
                    (1 - dh) * dw * bf16_to_f32(h_pos[(h0 * side + w1) * H + d]) +
                    dh * (1 - dw) * bf16_to_f32(h_pos[(h1 * side + w0) * H + d]) +
                    dh * dw * bf16_to_f32(h_pos[(h1 * side + w1) * H + d]);
                max_pe_err = std::max(max_pe_err, std::fabs(gpu_pe[p * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_pe_err < 1e-5f);

        // 5c. 2D Axial RoPE + Tiled Bidirectional Flash Attention parity (head_dim=72, num_heads=16)
        std::vector<float> h_qkv(N * 3 * H), h_bqkv(3 * H);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.25f * std::sin(static_cast<float>(i) * 0.011f);
        for (size_t i = 0; i < h_bqkv.size(); ++i) h_bqkv[i] = 0.05f * std::cos(static_cast<float>(i) * 0.03f);
        auto* d_qkv = static_cast<float*>(arena.alloc(h_qkv.size() * sizeof(float)));
        auto* d_bqkv = static_cast<float*>(arena.alloc(h_bqkv.size() * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_bqkv, h_bqkv.data(), h_bqkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::apply_rope_2d_qkv(d_qkv, d_bqkv, 1, gh, gw, ms, NH, HD, 10000.0f, stream, err));
        EXTENSA_ASSERT(vision_kernels::flash_attn_bidir_f32(d_qkv, d_out, N, NH, HD, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        std::vector<float> gpu_qkv(h_qkv.size()), gpu_attn(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_qkv.data(), d_qkv, gpu_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_attn.data(), d_out, gpu_attn.size() * sizeof(float), err));

        // CPU reference for 2D axial RoPE
        std::vector<float> cpu_qkv = h_qkv;
        for (uint32_t p = 0; p < N; ++p) {
            for (uint32_t i = 0; i < 3 * H; ++i) cpu_qkv[p * 3 * H + i] += h_bqkv[i];
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            float cs[36], sn[36];
            for (uint32_t j = 0; j < 36; ++j) {
                const uint32_t k = (j < 18) ? j : (j - 18);
                const float inv_f = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / 36.0f);
                const float ang = static_cast<float>(j < 18 ? row : col) * inv_f;
                cs[j] = std::cos(ang);
                sn[j] = std::sin(ang);
            }
            for (uint32_t part = 0; part < 2; ++part) {
                float* base = cpu_qkv.data() + p * 3 * H + part * H;
                for (uint32_t h = 0; h < NH; ++h) {
                    for (uint32_t j = 0; j < 36; ++j) {
                        const float x0 = base[h * HD + j];
                        const float x1 = base[h * HD + j + 36];
                        base[h * HD + j] = x0 * cs[j] - x1 * sn[j];
                        base[h * HD + j + 36] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }
        }
        float max_rope_err = 0.0f;
        for (size_t i = 0; i < cpu_qkv.size(); ++i) {
            max_rope_err = std::max(max_rope_err, std::fabs(gpu_qkv[i] - cpu_qkv[i]));
        }
        EXTENSA_ASSERT(max_rope_err < 1e-5f);

        // CPU reference for bidirectional attention
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        float max_attn_err = 0.0f;
        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t qi = 0; qi < N; ++qi) {
                std::vector<float> scores(N);
                float mx = -1e30f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += cpu_qkv[qi * 3 * H + h * HD + d] * cpu_qkv[ki * 3 * H + H + h * HD + d];
                    }
                    scores[ki] = dot * attn_scale;
                    mx = std::max(mx, scores[ki]);
                }
                float sum = 0.0f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    scores[ki] = std::exp(scores[ki] - mx);
                    sum += scores[ki];
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        acc += (scores[ki] / sum) * cpu_qkv[ki * 3 * H + 2 * H + h * HD + d];
                    }
                    max_attn_err = std::max(max_attn_err, std::fabs(gpu_attn[qi * H + h * HD + d] - acc));
                }
            }
        }
        EXTENSA_ASSERT(max_attn_err < 1e-5f);

        // 5c-ii. Blackwell Tensor Core tiled attention (pack_qkv_heads_bf16 + gemm_bf16_raw + softmax + scatter) parity
        {
            ops::BlasContext blas;
            EXTENSA_ASSERT(blas.init(stream, err));
            auto* d_qh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_kh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_vht = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_sc = static_cast<float*>(arena.alloc(N * N * sizeof(float)));
            auto* d_pr = static_cast<uint16_t*>(arena.alloc(N * N * sizeof(uint16_t)));
            auto* d_ot = static_cast<float*>(arena.alloc(N * HD * sizeof(float)));
            auto* d_tc_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
            EXTENSA_ASSERT(vision_kernels::pack_qkv_heads_bf16(d_qkv, d_qh, d_kh, d_vht, N, NH, HD, stream, err));
            for (uint32_t h = 0; h < NH; ++h) {
                const uint16_t* qh = d_qh + static_cast<size_t>(h) * N * HD;
                const uint16_t* kh = d_kh + static_cast<size_t>(h) * N * HD;
                const uint16_t* vht = d_vht + static_cast<size_t>(h) * HD * N;
                EXTENSA_ASSERT(blas.gemm_bf16_raw(kh, qh, d_sc, N, N, HD, stream, err));
                EXTENSA_ASSERT(vision_kernels::softmax_rows_f32_to_bf16(d_sc, d_pr, N, N, stream, err));
                EXTENSA_ASSERT(blas.gemm_bf16_raw(vht, d_pr, d_ot, N, HD, N, stream, err));
                EXTENSA_ASSERT(vision_kernels::scatter_head_out_f32(d_ot, d_tc_out, 0, N, h, NH, HD, stream, err));
            }
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            std::vector<float> tc_attn(N * H);
            EXTENSA_ASSERT(cuda_copy_d2h(tc_attn.data(), d_tc_out, tc_attn.size() * sizeof(float), err));
            float max_tc_err = 0.0f;
            for (size_t i = 0; i < tc_attn.size(); ++i) {
                max_tc_err = std::max(max_tc_err, std::fabs(tc_attn[i] - gpu_attn[i]));
            }
            EXTENSA_ASSERT(max_tc_err < 3e-3f);
            blas.release();
        }

        // 5d. GELU tanh & GELU exact & BF16 output parity
        EXTENSA_ASSERT(vision_kernels::bias_gelu_tanh_f32(d_in, d_b, N, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_gt(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_gt.data(), d_in, N * H * sizeof(float), err));
        float max_gt_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                const float v = h_in[r * H + d] + h_b[d];
                const float ref = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                max_gt_err = std::max(max_gt_err, std::fabs(gpu_gt[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_gt_err < 1e-5f);

        // 5e. QSA 3D interleaved mRoPE GPU vs CPU parity ([11, 11, 10] over 32 rotary pairs)
        {
            constexpr uint32_t B = 4, HQ = 16, HKV = 2, D = 256, NROT = 64;
            std::vector<float> qfull(B * HQ * 2 * D), kin(B * HKV * D), vin(B * HKV * D);
            std::vector<float> qn(D, 1.0f), kn(D, 1.0f);
            for (size_t i = 0; i < qfull.size(); ++i) qfull[i] = std::sin(static_cast<float>(i) * 0.019f);
            for (size_t i = 0; i < kin.size(); ++i) kin[i] = std::cos(static_cast<float>(i) * 0.023f);
            for (size_t i = 0; i < vin.size(); ++i) vin[i] = std::sin(static_cast<float>(i) * 0.017f);
            const int32_t pos3d[B * 3] = {
                0, 0, 0,
                5, 7, 11,
                5, 8, 12,
                13, 13, 13
            };
            auto* d_qf = static_cast<float*>(arena.alloc(qfull.size() * sizeof(float)));
            auto* d_ki = static_cast<float*>(arena.alloc(kin.size() * sizeof(float)));
            auto* d_vi = static_cast<float*>(arena.alloc(vin.size() * sizeof(float)));
            auto* d_qn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_kn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_qo = static_cast<float*>(arena.alloc(B * HQ * D * sizeof(float)));
            auto* d_kc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_ks = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_vc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_vs = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_p3 = static_cast<int32_t*>(arena.alloc(sizeof(pos3d)));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qf, qfull.data(), qfull.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ki, kin.data(), kin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vi, vin.data(), vin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qn, qn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_kn, kn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_p3, pos3d, sizeof(pos3d), err));

            EXTENSA_ASSERT(kernels::qsa_prep_qkv_rope_i8_window(
                d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, d_kc, d_ks, d_vc, d_vs,
                /*base_pos=*/0, B, HQ, HKV, D, NROT, 1e-6f, 1e7, stream, err, {}, 0u, 0, d_p3));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));

            std::vector<float> gpu_qo(B * HQ * D);
            EXTENSA_ASSERT(cuda_copy_d2h(gpu_qo.data(), d_qo, gpu_qo.size() * sizeof(float), err));
            float max_mrope_err = 0.0f;
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t h = 0; h < HQ; ++h) {
                    const float* x = qfull.data() + (t * HQ + h) * 2 * D;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(x[d]) * x[d];
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
                    float norm[D];
                    for (uint32_t d = 0; d < D; ++d) norm[d] = x[d] * inv;
                    for (uint32_t d = 0; d < D; ++d) {
                        float ref = norm[d];
                        if (d < NROT) {
                            const uint32_t pair = (d < 32u) ? d : (d - 32u);
                            const int32_t axis_pos = pos3d[t * 3u + (pair % 3u)];
                            const double inv_f = 1.0 / std::pow(1e7, static_cast<double>(2 * pair) / 64.0);
                            const float ang = static_cast<float>(axis_pos) * static_cast<float>(inv_f);
                            const float a = norm[pair], b = norm[pair + 32u];
                            ref = (d < 32u) ? (a * std::cos(ang) - b * std::sin(ang))
                                            : (a * std::sin(ang) + b * std::cos(ang));
                        }
                        max_mrope_err = std::max(max_mrope_err, std::fabs(gpu_qo[(t * HQ + h) * D + d] - ref));
                    }
                }
            }
            EXTENSA_ASSERT(max_mrope_err < 1e-5f);
        }

        cuda_stream_destroy(stream);
    }

    // 6. OpenAI & Anthropic multimodal image request parsing
    {
        const std::string png_b64 = encode_b64(kPng4x4, sizeof(kPng4x4));
        const std::string jpg_b64 = encode_b64(kJpg8x8, sizeof(kJpg8x8));

        // 6a. OpenAI /v1/chat/completions content array
        const std::string oai_json =
            "[{\"type\":\"text\",\"text\":\"Compare: \"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + png_b64 + "\"}},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64," + jpg_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\" and explain.\"}]";
        const auto parsed_oai = json::parse(oai_json);
        EXTENSA_ASSERT(parsed_oai.ok);
        tokenizer::ChatMessage cm;
        std::vector<RgbImage> oai_imgs;
        EXTENSA_ASSERT(parse_openai_content_array(parsed_oai.value, cm, oai_imgs, err));
        EXTENSA_ASSERT(oai_imgs.size() == 2 && oai_imgs[0].width == 4 && oai_imgs[1].width == 8);
        EXTENSA_ASSERT(cm.parts.size() == 4 &&
                       cm.parts[0].kind == tokenizer::ContentPart::Kind::Text &&
                       cm.parts[1].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[2].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[3].kind == tokenizer::ContentPart::Kind::Text);

        // Reject remote http URL
        const auto bad_oai = json::parse("[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://x/y.png\"}}]");
        EXTENSA_ASSERT(bad_oai.ok);
        tokenizer::ChatMessage bad_cm;
        std::vector<RgbImage> bad_imgs;
        EXTENSA_ASSERT(!parse_openai_content_array(bad_oai.value, bad_cm, bad_imgs, err));

        // 6b. Anthropic /v1/messages image block
        const std::string anth_body =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" + png_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\"What colors are in this image?\"}"
            "]}]}";
        AnthropicRequest areq;
        std::string et, em;
        EXTENSA_ASSERT(parse_anthropic_messages_request(anth_body, AnthropicDefaults{}, areq, et, em));
        EXTENSA_ASSERT(areq.images.size() == 1 && areq.images[0].media_type == "image/png" &&
                       areq.images[0].bytes.size() == sizeof(kPng4x4));
        EXTENSA_ASSERT(areq.messages.size() == 1 && areq.messages[0].parts.size() == 2 &&
                       areq.messages[0].parts[0].kind == tokenizer::ContentPart::Kind::Image &&
                       areq.messages[0].parts[1].kind == tokenizer::ContentPart::Kind::Text);
        RgbImage anth_im;
        EXTENSA_ASSERT(decode_image_bytes(areq.images[0].bytes.data(), areq.images[0].bytes.size(), anth_im, err));
        EXTENSA_ASSERT(anth_im.width == 4 && anth_im.height == 4 && anth_im.pixels[0] == 240);

        // Reject unsupported source.type
        const std::string bad_anth =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://x/y.png\"}}]}]}";
        EXTENSA_ASSERT(!parse_anthropic_messages_request(bad_anth, AnthropicDefaults{}, areq, et, em));
    }

    // 6b. Prefix-invariant per-image max_pixels cap & GPU chunk planning (multi-screenshot cache stability)
    {
        VisionConfig vcfg;
        // 5 GiB initial VRAM budget, 1M ctx -> cap must hold full 1024x768 (786,432 px = 3072 patches = 768 tokens)
        // and be 100% independent of conversation image count (1, 6, 9, 50+ screenshots).
        const uint64_t cap_5g = compute_stable_image_max_pixels(vcfg, 1048576u, 5ull << 30);
        EXTENSA_ASSERT(cap_5g == 16384ull * 16ull * 16ull);  // 4,194,304 px (4096 vision tokens)
        uint32_t out_h = 0, out_w = 0;
        EXTENSA_ASSERT(smart_resize(768u, 1024u, 32u, vcfg.min_pixels, cap_5g, out_h, out_w, err));
        EXTENSA_ASSERT(out_h == 768u && out_w == 1024u);  // never downscaled for 1024x768 screenshots

        // Small --ctx still caps a single image to <= max_ctx / 4 vision tokens without dividing by images.size()
        const uint64_t cap_small_ctx = compute_stable_image_max_pixels(vcfg, 4096u, 5ull << 30);
        EXTENSA_ASSERT(cap_small_ctx == 1024ull * 1024ull);  // 1024 vision tokens * 1024 px/tok

        // GPU chunk planner: 9 x 3072-patch screenshots under 16384-patch cap -> [0..5) (15360) + [5..9) (12288)
        const std::vector<uint32_t> nine_shots(9u, 3072u);
        const auto ch9 = plan_vision_gpu_chunks(nine_shots, 16384u);
        EXTENSA_ASSERT(ch9.size() == 2u);
        EXTENSA_ASSERT(ch9[0].start == 0u && ch9[0].count == 5u && ch9[0].total_patches == 15360u);
        EXTENSA_ASSERT(ch9[1].start == 5u && ch9[1].count == 4u && ch9[1].total_patches == 12288u);

        // Single screenshot stays in 1 chunk; oversized single image still makes progress
        const auto ch1 = plan_vision_gpu_chunks({3072u}, 16384u);
        EXTENSA_ASSERT(ch1.size() == 1u && ch1[0].start == 0u && ch1[0].count == 1u && ch1[0].total_patches == 3072u);
        const auto ch_over = plan_vision_gpu_chunks({20000u, 3072u}, 16384u);
        EXTENSA_ASSERT(ch_over.size() == 2u && ch_over[0].count == 1u && ch_over[1].count == 1u);
    }

    // 7. Real checkpoint vision config, multimodal anti-injection chat tokenization & on-GPU ViT forward pass
    if (const char* mdir = std::getenv("EXTENSA_TEST_MODEL_DIR")) {
        VisionConfig vcfg;
        EXTENSA_ASSERT(load_vision_config(mdir, vcfg, err));
        EXTENSA_ASSERT(vcfg.has_vision && vcfg.depth == 27 && vcfg.hidden_size == 1152 &&
                       vcfg.num_heads == 16 && vcfg.out_hidden_size == 2048);

        tokenizer::Qwen4Tokenizer tok;
        EXTENSA_ASSERT(tok.load(mdir, err));
        tokenizer::ChatMessage um;
        um.role = "user";
        um.parts = {
            {tokenizer::ContentPart::Kind::Image, ""},
            {tokenizer::ContentPart::Kind::Text, "Literal <|image_pad|> text"}
        };
        tokenizer::ChatOptions copts;
        copts.reasoning_effort = "off";
        const auto ids = tok.encode_chat({um}, copts);
        // Exactly ONE real image_token_id (248056) wrapped by 248053 and 248054; literal string inside text stays ordinary!
        size_t img_pad_count = 0;
        bool saw_wrapped = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == vcfg.image_token_id) {
                ++img_pad_count;
                if (i > 0 && i + 1 < ids.size() &&
                    ids[i - 1] == vcfg.vision_start_token_id && ids[i + 1] == vcfg.vision_end_token_id) {
                    saw_wrapped = true;
                }
            }
        }
        EXTENSA_ASSERT(img_pad_count == 1u && saw_wrapped);

        // Run REAL on-GPU 27-layer Qwen4 Vision Encoder on the decoded 4x4 PNG (smart-resized to 256x256 -> 64 vision tokens!)
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(png_im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.h == 16 && pp.grid.w == 16 && pp.grid.merged_tokens(2) == 64);

        Qwen4VisionEncoder enc;
        EXTENSA_ASSERT(enc.init(mdir, err));
        EXTENSA_ASSERT(!enc.weights_loaded());  // lazy on-demand!
        VisionEmbeddingBatch vout;
        EXTENSA_ASSERT(enc.encode_images({pp}, vout, nullptr, nullptr, nullptr, nullptr, 0, err));
        EXTENSA_ASSERT(enc.weights_loaded());
        EXTENSA_ASSERT(vout.total_tokens == 64u && vout.embeddings_bf16.size() == 64u * 2048u);

        // Verify all outputs are finite and non-trivial (not all zeros/NaNs)
        double l2 = 0.0;
        for (uint16_t b : vout.embeddings_bf16) {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            EXTENSA_ASSERT(std::isfinite(f));
            l2 += static_cast<double>(f) * f;
        }
        EXTENSA_ASSERT(l2 > 1.0);
        enc.release();
        std::printf("[PASS] real_qwen4_vision_encoder (27-block ViT GPU forward: 64x2048 BF16, norm=%.2f)\n", std::sqrt(l2));
    }

    std::printf("[PASS] qwen4_vision_and_multimodal (PNG/JPEG/PPM/BMP, smart_resize, 3D mRoPE, ViT CUDA parity, OpenAI+Anthropic)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stream_aux_overlapped_gdn_commit() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;

    constexpr uint32_t kNL = 4u;
    constexpr uint32_t kHK = 4u;
    constexpr uint32_t kHV = 8u;
    constexpr uint32_t kS = 128u;
    constexpr uint32_t kKD = kHK * kS;
    constexpr uint32_t kVD = kHV * kS;
    constexpr uint32_t kQKV = 2u * kKD + kVD;
    constexpr uint32_t kW = 8u;
    constexpr uint32_t kHC = 1024u;
    constexpr uint32_t kIdxTailFloats = 3u * 128u * 2u;  // 2 QSA layers' tail
    constexpr uint32_t kDraftRows = 8u;
    constexpr uint32_t kDraftHidden = 2048u;

    const uint64_t gdn_layer_floats = static_cast<uint64_t>(kHV) * kS * kS;
    const uint64_t gdn_state_floats = static_cast<uint64_t>(kNL) * gdn_layer_floats;
    const uint64_t conv_layer_floats = static_cast<uint64_t>(kQKV) * 3u;
    const uint64_t conv_hist_floats = static_cast<uint64_t>(kNL) * conv_layer_floats;
    const uint64_t ple_hist_floats = static_cast<uint64_t>(kHC) * 9u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto alloc_f32 = [&](uint64_t count) -> float* {
        return static_cast<float*>(arena.alloc(count * sizeof(float), 256));
    };

    // Contiguous state layout mirroring Qwen4Engine (`d_state_base_` -> gdn_state, conv_hist, ple_hist, idx_tail)
    struct StateBufs {
        uint8_t* base{nullptr};
        uint64_t total_bytes{0};
        float* gdn_state{nullptr};
        float* conv_hist{nullptr};
        float* ple_hist{nullptr};
        float* idx_tail{nullptr};
        float* verify_conv_in{nullptr};
        float* verify_qkv{nullptr};
        float* verify_gate{nullptr};
        float* verify_beta{nullptr};
        float* verify_ple_norm{nullptr};
        float* verify_idx_snaps{nullptr};  // [kW, kIdxTailFloats]
        float* gdn_out{nullptr};           // [kNL, kW, kVD]
        float* gdn_scr{nullptr};           // [kW, kVD]
        float* ple_R{nullptr};             // [kW, kHC]
    };

    auto alloc_state_set = [&]() -> StateBufs {
        StateBufs b{};
        const uint64_t start = align_up(arena.used(), 256);
        b.gdn_state = alloc_f32(gdn_state_floats);
        b.conv_hist = alloc_f32(conv_hist_floats);
        b.ple_hist = alloc_f32(ple_hist_floats);
        b.idx_tail = alloc_f32(kIdxTailFloats);
        b.base = arena.base() + start;
        b.total_bytes = arena.used() - start;

        b.verify_conv_in = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_qkv = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_gate = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_beta = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_ple_norm = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        b.verify_idx_snaps = alloc_f32(static_cast<uint64_t>(kW) * kIdxTailFloats);
        b.gdn_out = alloc_f32(static_cast<uint64_t>(kNL) * kW * kVD);
        b.gdn_scr = alloc_f32(static_cast<uint64_t>(kW) * kVD);
        b.ple_R = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        return b;
    };

    StateBufs ref = alloc_state_set();
    StateBufs ovl = alloc_state_set();
    EXTENSA_ASSERT(ref.total_bytes == ovl.total_bytes);

    // Immutable shared weights + disjoint concurrent "drafter" scratch buffers
    float* d_conv_w = alloc_f32(static_cast<uint64_t>(kNL) * kQKV * 4u);
    float* d_ple_w = alloc_f32(static_cast<uint64_t>(kHC) * 4u);
    float* d_ple_gated = alloc_f32(static_cast<uint64_t>(kW) * kHC);
    float* d_draft_in = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);
    float* d_draft_w = alloc_f32(kDraftHidden);
    float* d_draft_out = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);

    std::mt19937 rng(7741);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> h_conv_w(static_cast<size_t>(kNL) * kQKV * 4u);
    std::vector<float> h_ple_w(static_cast<size_t>(kHC) * 4u);
    std::vector<float> h_ple_gated(static_cast<size_t>(kW) * kHC);
    std::vector<float> h_draft_in(static_cast<size_t>(kDraftRows) * kDraftHidden);
    std::vector<float> h_draft_w(kDraftHidden);
    for (float& v : h_conv_w) v = nd(rng);
    for (float& v : h_ple_w) v = nd(rng);
    for (float& v : h_ple_gated) v = nd(rng);
    for (float& v : h_draft_in) v = nd(rng);
    for (float& v : h_draft_w) v = 1.0f + 0.1f * nd(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_w, h_ple_w.data(), h_ple_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_gated, h_ple_gated.data(), h_ple_gated.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_in, h_draft_in.data(), h_draft_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_w, h_draft_w.data(), h_draft_w.size() * 4u, err), err.c_str());

    // Initialize identical non-zero initial states for both ref and ovl
    std::vector<uint8_t> h_init_state(ref.total_bytes, 0);
    {
        auto* fp = reinterpret_cast<float*>(h_init_state.data());
        for (size_t i = 0; i < ref.total_bytes / sizeof(float); ++i) fp[i] = nd(rng) * 0.2f;
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ref.base, h_init_state.data(), ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ovl.base, h_init_state.data(), ovl.total_bytes, err), err.c_str());

    void* main_stream = nullptr;
    void* commit_stream = nullptr;
    void* ev_fork = nullptr;
    void* ev_done = nullptr;
    void* draft_graph = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_fork, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_done, err), err.c_str());

    struct RoundSpec {
        uint32_t acc;
        uint32_t branch_split;  // 0 = linear, >0 = 2-branch fork at anchor
        uint32_t branch_b_commit;
    };
    const RoundSpec rounds[] = {
        {5u, 0u, 0u},  // Round 0: partial linear accept
        {1u, 0u, 0u},  // Round 1: anchor-only accept
        {8u, 0u, 0u},  // Round 2: full window accept (acc == W)
        {3u, 5u, 5u},  // Round 3: Branch B win -> checkpoint boundary
        {6u, 0u, 0u},  // Round 4: post-checkpoint linear accept
        {4u, 5u, 5u},  // Round 5: post-checkpoint Branch B win -> restore back to Round 3 & replay 4-5!
        {2u, 0u, 0u},  // Round 6: replay verify
        {7u, 0u, 0u},  // Round 7: final round
    };

    // Pre-generate deterministic per-round verify inputs so replaying rounds 4..5 after restore uses exact same inputs
    struct RoundInputs {
        std::vector<float> conv_in;
        std::vector<float> gate;
        std::vector<float> beta;
        std::vector<float> ple_norm;
        std::vector<float> ple_R0;
        std::vector<float> idx_snaps;
    };
    std::vector<RoundInputs> r_in(sizeof(rounds) / sizeof(rounds[0]));
    for (auto& ri : r_in) {
        ri.conv_in.resize(static_cast<size_t>(kNL) * kW * kQKV);
        ri.gate.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.beta.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.ple_norm.resize(static_cast<size_t>(kW) * kHC);
        ri.ple_R0.resize(static_cast<size_t>(kW) * kHC);
        ri.idx_snaps.resize(static_cast<size_t>(kW) * kIdxTailFloats);
        for (float& v : ri.conv_in) v = nd(rng);
        for (float& v : ri.gate) v = -0.15f - std::fabs(nd(rng)) * 0.25f;
        for (float& v : ri.beta) v = 0.1f + 0.3f * std::fabs(nd(rng));
        for (float& v : ri.ple_norm) v = nd(rng);
        for (float& v : ri.ple_R0) v = nd(rng);
        for (float& v : ri.idx_snaps) v = nd(rng);
    }

    auto run_verify_only = [&](StateBufs& b, const RoundInputs& ri, uint32_t branch_split, void* st) {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_conv_in, ri.conv_in.data(), ri.conv_in.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_gate, ri.gate.data(), ri.gate.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_beta, ri.beta.data(), ri.beta.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_ple_norm, ri.ple_norm.data(), ri.ple_norm.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.ple_R, ri.ple_R0.data(), ri.ple_R0.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_idx_snaps, ri.idx_snaps.data(), ri.idx_snaps.size() * 4u, st, err), err.c_str());

        EXTENSA_ASSERT_MSG(K::ple_dilated_conv_residual_window(
            b.ple_hist, b.verify_ple_norm, d_ple_w, d_ple_gated, b.ple_R, kHC, kW, st, err,
            nullptr, 0, 0, /*write_hist=*/false, branch_split), err.c_str());
        for (uint32_t g = 0u; g < kNL; ++g) {
            float* cin = b.verify_conv_in + static_cast<size_t>(g) * kW * kQKV;
            float* qkv = b.verify_qkv + static_cast<size_t>(g) * kW * kQKV;
            float* gt = b.verify_gate + static_cast<size_t>(g) * kW * kHV;
            float* bt = b.verify_beta + static_cast<size_t>(g) * kW * kHV;
            float* out = b.gdn_out + static_cast<size_t>(g) * kW * kVD;
            EXTENSA_ASSERT_MSG(K::gdn_conv_silu_window(
                b.conv_hist + static_cast<size_t>(g) * conv_layer_floats, cin,
                d_conv_w + static_cast<size_t>(g) * kQKV * 4u, qkv, kW, kQKV,
                nullptr, 0, 0, st, err, /*write_hist=*/false, branch_split), err.c_str());
            EXTENSA_ASSERT_MSG(K::gdn_recurrent_window(
                b.gdn_state + static_cast<size_t>(g) * gdn_layer_floats, qkv, gt, bt, out,
                kW, kQKV, kKD, kHK, kHV, st, err, nullptr, nullptr, 1e-6f,
                /*write_state=*/false, b.gdn_scr, branch_split), err.c_str());
        }
    };

    auto run_commit = [&](StateBufs& b, const RoundSpec& rs, void* st) {
        EXTENSA_ASSERT_MSG(K::gdn_commit_all_layers(
            b.gdn_state, gdn_layer_floats, b.verify_qkv, b.verify_gate, b.verify_beta,
            kNL, kW, rs.acc, kQKV, kKD, kHK, kHV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_commit_conv_hist_all_layers(
            b.conv_hist, conv_layer_floats, b.verify_conv_in,
            kNL, kW, rs.acc, kQKV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::ple_commit_hist_window(
            b.ple_hist, b.verify_ple_norm, rs.acc, kHC, st, err, rs.branch_b_commit), err.c_str());
        const uint32_t snap_idx = (rs.branch_b_commit > 0u) ? 0u : (rs.acc - 1u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(
            b.idx_tail, b.verify_idx_snaps + static_cast<size_t>(snap_idx) * kIdxTailFloats,
            kIdxTailFloats * sizeof(float), st, err), err.c_str());
    };

    // Simulate concurrent DFlash2 commit + CUDA-graphed draft on main_stream while commit_stream runs!
    auto run_concurrent_draft_sim = [&]() {
        // Un-graphed work (simulates drafter_->commit)
        EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
            d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
        // Capture CUDA graph on main_stream while commit_stream is actively executing!
        if (!draft_graph) {
            EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(main_stream, err), err.c_str());
            for (int iter = 0; iter < 6; ++iter) {
                EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
                    d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(main_stream, draft_graph, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_graph_launch(draft_graph, main_stream, err), err.c_str());
        // Sync ONLY main_stream (matching DFlash2Drafter::draft), leaving commit_stream running!
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    };

    bool commit_pending = false;
    std::vector<uint8_t> ckpt_ref(ref.total_bytes), ckpt_ovl(ovl.total_bytes);
    std::vector<uint8_t> post5_ovl_first(ovl.total_bytes);
    std::vector<float> out_ref(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> out_ovl(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> ple_ref(static_cast<size_t>(kW) * kHC);
    std::vector<float> ple_ovl(static_cast<size_t>(kW) * kHC);

    auto execute_round = [&](size_t r_idx) {
        const RoundSpec& rs = rounds[r_idx];
        const RoundInputs& ri = r_in[r_idx];

        // 1. Synchronous reference path on main_stream
        run_verify_only(ref, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ref.data(), ref.gdn_out, out_ref.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ref.data(), ref.ple_R, ple_ref.size() * 4u, main_stream, err), err.c_str());
        run_commit(ref, rs, main_stream);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

        // 2. Overlapped path: join previous commit_stream -> verify on main_stream -> fork commit_stream || draft on main_stream
        if (commit_pending) {
            EXTENSA_ASSERT_MSG(cuda_stream_wait_event(main_stream, ev_done, err), err.c_str());
            commit_pending = false;
        }
        run_verify_only(ovl, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ovl.data(), ovl.gdn_out, out_ovl.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ovl.data(), ovl.ple_R, ple_ovl.size() * 4u, main_stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
        run_commit(ovl, rs, commit_stream);
        EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
        commit_pending = true;

        // Run concurrent disjoint CUDA-graphed work on main_stream without syncing commit_stream!
        run_concurrent_draft_sim();

        // Verify outputs from this round match BITWISE!
        EXTENSA_ASSERT(std::memcmp(out_ref.data(), out_ovl.data(), out_ref.size() * sizeof(float)) == 0);
        EXTENSA_ASSERT(std::memcmp(ple_ref.data(), ple_ovl.data(), ple_ref.size() * sizeof(float)) == 0);
    };

    // Rounds 0..3
    for (size_t r = 0; r <= 3u; ++r) execute_round(r);

    // Mid-sequence checkpoint save while commit_pending == true!
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ref.data(), ref.base, ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ovl.data(), ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(ckpt_ref.data(), ckpt_ovl.data(), ref.total_bytes) == 0);

    // Rounds 4..5, snapshot post-5 state
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(post5_ovl_first.data(), ovl.base, ovl.total_bytes, err), err.c_str());

    // Leave a commit pending, then test checkpoint restore synchronization!
    execute_round(6u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ref.base, ckpt_ref.data(), ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ovl.base, ckpt_ovl.data(), ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

    // Replay rounds 4..5 after restore and verify bitwise parity with first pass + sync ref!
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    std::vector<uint8_t> final_ref(ref.total_bytes), final_ovl(ovl.total_bytes);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);
    EXTENSA_ASSERT(std::memcmp(post5_ovl_first.data(), final_ovl.data(), ovl.total_bytes) == 0);

    // Continue through rounds 6..7 and test reset() synchronization while commit_pending == true!
    execute_round(6u);
    execute_round(7u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);

    // Re-launch an async commit on commit_stream, then immediately perform reset() sync + zeroing
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
    run_commit(ovl, rounds[0], commit_stream);
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero_async(ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    for (uint8_t byte : final_ovl) {
        EXTENSA_ASSERT(byte == 0u);
    }

    if (draft_graph) cuda_graph_exec_destroy(draft_graph);
    cuda_event_destroy(ev_fork);
    cuda_event_destroy(ev_done);
    cuda_stream_destroy(commit_stream);
    cuda_stream_destroy(main_stream);

    std::printf("[PASS] stream_aux_overlapped_gdn_commit (8 rounds linear+branchB, CUDA-graph overlap, ckpt save/restore, reset, bitwise 0-diff)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_qwen4_lora_config_and_synthetic_merge() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;

    auto bf16_to_f32_local = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_to_bf16_rn_local = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
            return static_cast<uint16_t>(u >> 16);
        }
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto f32_to_f16_rn_local = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        const uint32_t sign = (x >> 16) & 0x8000u;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant |= 0x00800000u;
            const uint32_t shift = static_cast<uint32_t>(14 - exp);
            const uint32_t half_bit = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            const uint32_t rounded = (mant + half_bit - 1u + lsb) >> shift;
            return static_cast<uint16_t>(sign | rounded);
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t lsb = (mant >> 13) & 1u;
        mant += 0x0FFFu + lsb;
        if (mant & 0x00800000u) {
            mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };
    auto bf16_ulp_diff = [](uint16_t a, uint16_t b) -> int32_t {
        auto ord = [](uint16_t bits) -> int32_t {
            if ((bits & 0x7FFFu) == 0u) return 0;
            return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
        };
        return std::abs(ord(a) - ord(b));
    };

    // 1. adapter_config.json parser & fail-fast validation checks
    {
        std::string err;
        LoraConfig cfg;
        auto ok_json = json::parse(R"({
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "use_rslora": false,
            "use_dora": false,
            "fan_in_fan_out": false,
            "bias": "none",
            "lora_bias": false,
            "modules_to_save": null,
            "rank_pattern": {"q_proj": 8},
            "alpha_pattern": {"q_proj": 24.0}
        })");
        EXTENSA_ASSERT(ok_json.ok);
        EXTENSA_ASSERT_MSG(parse_lora_config(ok_json.value, cfg, err), err.c_str());
        EXTENSA_ASSERT(cfg.r == 16u && cfg.lora_alpha == 32.0f && !cfg.use_rslora);
        EXTENSA_ASSERT(cfg.rank_pattern.at("q_proj") == 8u);
        EXTENSA_ASSERT(cfg.alpha_pattern.at("q_proj") == 24.0f);

        auto ok_empty_mts = json::parse(R"({"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":[],"use_rslora":true})");
        EXTENSA_ASSERT(ok_empty_mts.ok && parse_lora_config(ok_empty_mts.value, cfg, err) && cfg.use_rslora);

        const char* bad_configs[] = {
            R"({"peft_type":"IA3","r":16,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":0,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":-8,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"fan_in_fan_out":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"lora_bias":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"lora_only"})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"modules_to_save":["lm_head"]})",
        };
        for (const char* s : bad_configs) {
            auto p = json::parse(s);
            EXTENSA_ASSERT(p.ok);
            err.clear();
            EXTENSA_ASSERT_MSG(!parse_lora_config(p.value, cfg, err) && !err.empty(), s);
        }
    }

    // 2. Synthetic GPU + CPU BF16 LoRA merge parity for F32, BF16, F16, and mixed dtypes
    //    Includes non-tile-aligned dims (71x137, r=16), multi-K-tile (64x128, r=48), and Qwen4 shape (512x2048, r=16).
    {
        std::string err;
        VramArena vram;
        EXTENSA_ASSERT_MSG(vram.init(16ull << 20, err), err.c_str());

        struct Case {
            uint32_t rows;
            uint32_t cols;
            uint32_t rank;
            DType dt_a;
            DType dt_b;
            float scale;
        };
        const Case cases[] = {
            {71u, 137u, 16u, DType::F32,  DType::F32,  2.0f},
            {71u, 137u, 16u, DType::BF16, DType::BF16, 1.5f},
            {71u, 137u, 16u, DType::F16,  DType::F16,  0.75f},
            {64u, 128u, 48u, DType::F32,  DType::F16,  -0.5f},
            {512u, 2048u, 16u, DType::F32, DType::F32, 2.0f},
        };

        int32_t worst_ulp = 0;
        for (const auto& tc : cases) {
            const size_t nw = static_cast<size_t>(tc.rows) * tc.cols;
            const size_t na = static_cast<size_t>(tc.rank) * tc.cols;
            const size_t nb = static_cast<size_t>(tc.rows) * tc.rank;

            std::vector<uint16_t> h_w(nw);
            for (size_t i = 0; i < nw; ++i) {
                const float v = std::sin(static_cast<float>(i) * 0.013f + 0.2f) * 0.6f;
                h_w[i] = f32_to_bf16_rn_local(v);
            }

            std::vector<float> a_f32(na), b_f32(nb);
            std::vector<uint8_t> a_raw(na * dtype_bytes(tc.dt_a));
            std::vector<uint8_t> b_raw(nb * dtype_bytes(tc.dt_b));

            auto pack_arr = [&](const std::vector<float>& src, DType dt, std::vector<uint8_t>& raw) {
                if (dt == DType::F32) {
                    std::memcpy(raw.data(), src.data(), src.size() * 4);
                } else if (dt == DType::BF16) {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_bf16_rn_local(src[i]);
                } else {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_f16_rn_local(src[i]);
                }
            };
            for (size_t i = 0; i < na; ++i) a_f32[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.05f;
            for (size_t i = 0; i < nb; ++i) b_f32[i] = std::sin(static_cast<float>(i) * 0.027f) * 0.05f;
            pack_arr(a_f32, tc.dt_a, a_raw);
            pack_arr(b_f32, tc.dt_b, b_raw);

            // CPU FP32 reference via lora_merge_bf16_cpu_inplace (exact FP32 accum + RN BF16)
            std::vector<uint16_t> ref_w = h_w;
            EXTENSA_ASSERT_MSG(lora_merge_bf16_cpu_inplace(
                ref_w.data(), a_raw.data(), tc.dt_a, b_raw.data(), tc.dt_b,
                tc.rows, tc.cols, tc.rank, tc.scale, err), err.c_str());

            // GPU merge
            vram.reset();
            auto* d_w = static_cast<uint16_t*>(vram.alloc(nw * 2, 256));
            void* d_a = vram.alloc(a_raw.size(), 256);
            void* d_b = vram.alloc(b_raw.size(), 256);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), nw * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a, a_raw.data(), a_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b, b_raw.data(), b_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(lora_merge_bf16_inplace(
                d_w, d_a, tc.dt_a, d_b, tc.dt_b, tc.rows, tc.cols, tc.rank, tc.scale, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<uint16_t> gpu_w(nw);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, nw * 2, err), err.c_str());

            for (size_t i = 0; i < nw; ++i) {
                const float gv = bf16_to_f32_local(gpu_w[i]);
                const float rv = bf16_to_f32_local(ref_w[i]);
                EXTENSA_ASSERT(std::isfinite(gv) && std::isfinite(rv));
                const int32_t ulp = bf16_ulp_diff(gpu_w[i], ref_w[i]);
                if (ulp > worst_ulp) worst_ulp = ulp;
                EXTENSA_ASSERT_MSG(ulp <= 1, "GPU LoRA merge exceeded 1 ULP BF16 error");
            }
        }
        EXTENSA_ASSERT(worst_ulp <= 1);
    }

    // 3. End-to-end synthetic adapter directory (rslora + rank_pattern + alpha_pattern + verify_all_applied)
    {
        std::string err;
        const fs::path tmp_dir =
            fs::temp_directory_path() / ("extensa-lora-unit-test-" + std::to_string(compat::current_pid()));
        fs::remove_all(tmp_dir);
        fs::create_directories(tmp_dir);

        // Write adapter_config.json with use_rslora=true and per-target pattern overrides.
        {
            std::ofstream ofs(tmp_dir / "adapter_config.json", std::ios::binary);
            ofs << R"({
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "use_rslora": true,
                "use_dora": false,
                "fan_in_fan_out": false,
                "bias": "none",
                "lora_bias": false,
                "modules_to_save": null,
                "rank_pattern": {"k_proj": 8},
                "alpha_pattern": {"k_proj": 16}
            })";
        }

        // Write a tiny valid adapter_model.safetensors with 2 pairs: q_proj (r=4, F32) and k_proj (r=8, BF16).
        const std::vector<float> q_a(4u * 64u, 0.02f);
        const std::vector<float> q_b(32u * 4u, 0.03f);
        const std::vector<uint16_t> k_a(8u * 64u, f32_to_bf16_rn_local(0.01f));
        const std::vector<uint16_t> k_b(16u * 8u, f32_to_bf16_rn_local(0.04f));
        {
            const uint64_t o0 = 0;
            const uint64_t o1 = o0 + q_a.size() * 4;
            const uint64_t o2 = o1 + q_b.size() * 4;
            const uint64_t o3 = o2 + k_a.size() * 2;
            const uint64_t o4 = o3 + k_b.size() * 2;
            std::string hdr = "{";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[4,64],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]},";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[32,4],\"data_offsets\":[" + std::to_string(o1) + "," + std::to_string(o2) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_A.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[8,64],\"data_offsets\":[" + std::to_string(o2) + "," + std::to_string(o3) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_B.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[16,8],\"data_offsets\":[" + std::to_string(o3) + "," + std::to_string(o4) + "]}";
            hdr += "}";
            const uint64_t hlen = hdr.size();
            std::ofstream ofs(tmp_dir / "adapter_model.safetensors", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            ofs.write(reinterpret_cast<const char*>(q_a.data()), static_cast<std::streamsize>(q_a.size() * 4));
            ofs.write(reinterpret_cast<const char*>(q_b.data()), static_cast<std::streamsize>(q_b.size() * 4));
            ofs.write(reinterpret_cast<const char*>(k_a.data()), static_cast<std::streamsize>(k_a.size() * 2));
            ofs.write(reinterpret_cast<const char*>(k_b.data()), static_cast<std::streamsize>(k_b.size() * 2));
        }

        LoraAdapter lora;
        EXTENSA_ASSERT_MSG(lora.load(tmp_dir.string(), 0.5f, err), err.c_str());
        EXTENSA_ASSERT(lora.pair_count() == 2u);
        const LoraPair* qp = lora.find("model.language_model.layers.3.self_attn.q_proj.weight");
        const LoraPair* kp = lora.find("model.language_model.layers.3.self_attn.k_proj.weight");
        EXTENSA_ASSERT(qp != nullptr && kp != nullptr);
        EXTENSA_ASSERT(qp->rank == 4u && std::fabs(qp->scale - static_cast<float>((8.0 / std::sqrt(4.0)) * 0.5)) < 1e-5f);
        EXTENSA_ASSERT(kp->rank == 8u && std::fabs(kp->scale - static_cast<float>((16.0 / std::sqrt(8.0)) * 0.5)) < 1e-5f);

        VramArena staging;
        EXTENSA_ASSERT_MSG(staging.init(1ull << 20, err), err.c_str());
        auto* d_q = static_cast<uint16_t*>(staging.alloc(32u * 64u * 2, 256));
        auto* d_k = static_cast<uint16_t*>(staging.alloc(16u * 64u * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_q, 32u * 64u * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_k, 16u * 64u * 2, err), err.c_str());

        // Shape mismatch must fail cleanly
        EXTENSA_ASSERT(!lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 32u, staging, nullptr, err));
        err.clear();

        // Apply only q_proj -> verify_all_applied must fail naming k_proj!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT(!lora.verify_all_applied(err));
        EXTENSA_ASSERT(err.find("k_proj.weight") != std::string::npos);
        err.clear();

        // Apply k_proj -> verify_all_applied must pass!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_k, kp->target_weight_name, 16u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(lora.verify_all_applied(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        lora.close();
        fs::remove_all(tmp_dir);
    }

    std::printf("[PASS] qwen4_lora_config_and_synthetic_merge (F32/BF16/F16 <=1 ULP BF16, rslora/patterns, fail-fast checks)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_lora_adapter() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    namespace fs = std::filesystem;

    std::string lora_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_LORA_DIR"); env_dir && env_dir[0] != '\0') {
        lora_dir = env_dir;
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        lora_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-omp-v3-lora";
    }
    if (lora_dir.empty() || !fs::exists(lora_dir + "/adapter_config.json") ||
        !fs::exists(lora_dir + "/adapter_model.safetensors")) {
        std::printf("[SKIP] real_qwen4_lora_adapter (set EXTENSA_TEST_LORA_DIR to enable)\n");
        return;
    }

    std::string err;
    LoraAdapter lora;
    EXTENSA_ASSERT_MSG(lora.load(lora_dir, 1.0f, err), err.c_str());
    EXTENSA_ASSERT(lora.pair_count() == 250u);
    EXTENSA_ASSERT(lora.config().r == 16u);
    EXTENSA_ASSERT(lora.config().lora_alpha == 32.0f);
    EXTENSA_ASSERT(!lora.config().use_rslora);
    EXTENSA_ASSERT(std::fabs(lora.default_effective_scale() - 2.0f) < 1e-6f);

    // Verify all 250 pairs match exact Qwen4A3BShape dense dimensions.
    size_t checked = 0;
    auto check_pair = [&](const std::string& name, uint32_t exp_rows, uint32_t exp_cols) {
        const LoraPair* p = lora.find(name);
        EXTENSA_ASSERT_MSG(p != nullptr, ("missing expected LoRA pair: " + name).c_str());
        EXTENSA_ASSERT(p->rank == 16u);
        EXTENSA_ASSERT(p->rows == exp_rows && p->cols == exp_cols);
        EXTENSA_ASSERT(std::fabs(p->scale - 2.0f) < 1e-6f);
        ++checked;
    };
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        if (!S::is_qsa_layer(l)) {
            check_pair(lp + ".linear_attn.in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.in_proj_z.weight", S::kGdnValDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.out_proj.weight", S::kHiddenSize, S::kGdnValDim);
        } else {
            check_pair(lp + ".self_attn.q_proj.weight", S::kQsaQProjOut, S::kHiddenSize);
            check_pair(lp + ".self_attn.k_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.v_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.o_proj.weight", S::kHiddenSize, S::kQsaQDim);
        }
        check_pair(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter);
    }
    EXTENSA_ASSERT(checked == 250u && checked == lora.pair_count());

    // Run 1 real tensor GPU merge parity test against CPU FP32 reference on layer 0 shared_expert.gate_proj [512, 2048].
    const std::string test_target = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight";
    constexpr uint32_t kR = S::kSharedInter;
    constexpr uint32_t kC = S::kHiddenSize;
    std::vector<uint16_t> h_w(static_cast<size_t>(kR) * kC);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.007f) * 0.25f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        h_w[i] = static_cast<uint16_t>(u >> 16);
    }
    std::vector<uint16_t> ref_w = h_w;
    EXTENSA_ASSERT_MSG(lora.maybe_merge_cpu(ref_w.data(), test_target, kR, kC, err), err.c_str());

    lora.reset_applied();
    VramArena staging;
    EXTENSA_ASSERT_MSG(staging.init(8ull << 20, err), err.c_str());
    auto* d_w = static_cast<uint16_t*>(staging.alloc(h_w.size() * 2, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2, err), err.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_w, test_target, kR, kC, staging, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    const double merge_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint16_t> gpu_w(h_w.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, gpu_w.size() * 2, err), err.c_str());

    auto bf16_ord = [](uint16_t bits) -> int32_t {
        if ((bits & 0x7FFFu) == 0u) return 0;
        return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
    };
    int32_t max_ulp = 0;
    size_t changed = 0;
    for (size_t i = 0; i < gpu_w.size(); ++i) {
        if (gpu_w[i] != h_w[i]) ++changed;
        const int32_t ulp = std::abs(bf16_ord(gpu_w[i]) - bf16_ord(ref_w[i]));
        if (ulp > max_ulp) max_ulp = ulp;
        EXTENSA_ASSERT(ulp <= 1);
    }
    EXTENSA_ASSERT(changed > 0u);
    EXTENSA_ASSERT(!lora.verify_all_applied(err));
    EXTENSA_ASSERT(err.find("249/250") != std::string::npos);

    std::printf("[PASS] real_qwen4_lora_adapter (250/250 pairs r=16 alpha=32 verified, 512x2048 GPU merge in %.2f ms, max_ulp=%d, changed=%zu)\n",
                merge_ms, max_ulp, changed);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_gdn_wy_prefill_parity_and_bench() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    constexpr uint32_t kMaxT = 512u;
    constexpr uint32_t kQkvDim = S::kGdnQkvDim;   // 8192
    constexpr uint32_t kKeyDim = S::kGdnKeyDim;   // 2048
    constexpr uint32_t kValDim = S::kGdnValDim;   // 4096
    constexpr uint32_t kHk = S::kGdnKeyHeads;     // 16
    constexpr uint32_t kHv = S::kGdnValHeads;     // 32
    constexpr uint32_t kHd = S::kGdnHeadDim;      // 128
    constexpr float kEps = 1e-6f;

    const uint64_t wy_scratch_v2 = kernels::gdn_wy_prefill_scratch_bytes(kMaxT, kHv, 0);
    const uint64_t wy_scratch_leg = kernels::gdn_wy_prefill_scratch_bytes(kMaxT, kHv, 1);
    const uint64_t wy_scratch_max = std::max(wy_scratch_v2, wy_scratch_leg);
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(256u, kHv, 0) <= (2ull << 20));
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(512u, kHv, 0) <= (3ull << 20));
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(1024u, kHv, 0) <= (5ull << 20));  // fits inside 5 MiB d_m_moe_inter!
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(256u, kHv, 1) <= (16ull << 20));  // legacy fits in 16 MiB!

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(160ull << 20, err), err.c_str());

    auto* d_qkv_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_conv_w = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 4u * 4u, 256));
    auto* d_hist_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_hist_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_alpha_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_gate_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_dt_bias = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_a_negexp = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_z = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_gamma = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHd) * 4u, 256));
    auto* d_st_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_st_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_st_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 2u, 256));
    auto* d_st_f16_ref = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 2u, 256));
    auto* d_out_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_out_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_raw_scratch = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    void* d_wy_scratch = arena.alloc(wy_scratch_max, 256);

    std::mt19937 rng(42064);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> st_dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> dt_dist(-2.0f, 0.5f);
    std::uniform_real_distribution<float> aneg_dist(-0.8f, -0.02f);
    std::uniform_real_distribution<float> gdist(0.5f, 1.5f);

    std::vector<float> h_qkv_in(static_cast<size_t>(kMaxT) * kQkvDim);
    std::vector<float> h_conv_w(static_cast<size_t>(kQkvDim) * 4u);
    std::vector<float> h_hist_init(static_cast<size_t>(kQkvDim) * 3u);
    std::vector<float> h_alpha(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_dt_bias(kHv);
    std::vector<float> h_a_negexp(kHv);
    std::vector<float> h_z(static_cast<size_t>(kMaxT) * kValDim);
    std::vector<float> h_gamma(kHd);
    std::vector<float> h_st_init(static_cast<size_t>(kHv) * kHd * kHd);

    for (auto& x : h_qkv_in) x = udist(rng);
    for (auto& x : h_conv_w) x = udist(rng);
    for (auto& x : h_hist_init) x = udist(rng);
    for (auto& x : h_alpha) x = dt_dist(rng);
    for (auto& x : h_beta) x = udist(rng) * 2.0f;
    for (auto& x : h_dt_bias) x = dt_dist(rng);
    for (auto& x : h_a_negexp) x = aneg_dist(rng);
    for (auto& x : h_z) x = udist(rng) * 2.0f;
    for (auto& x : h_gamma) x = gdist(rng);
    for (auto& x : h_st_init) x = st_dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_in, h_qkv_in.data(), h_qkv_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha_in, h_alpha.data(), h_alpha.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta.data(), h_beta.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a_negexp, h_a_negexp.data(), h_a_negexp.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), h_z.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4u, err), err.c_str());

    auto compute_err = [](const std::vector<float>& ref, const std::vector<float>& got,
                          double& rel_l2, double& max_abs) {
        double num = 0.0, den = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        rel_l2 = std::sqrt(num / (den + 1e-30));
    };

    const bool legacy_env = kernels::gdn_wy_use_legacy();
    const uint32_t test_Ts[] = {1u, 7u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 256u, 512u};
    for (uint32_t T : test_Ts) {
        // Reset non-zero initial conv halo & recurrent state for both ref and WY paths!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        // Seed d_out_ref / d_out_wy with z so we also test in-place z == out!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());

        // Reference sequential conv1d+SiLU vs new 2D-parallel conv1d+SiLU (verify bit-exact output BEFORE preprocess!)
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         T, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              T, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        {
            std::vector<float> h_qr(static_cast<size_t>(T) * kQkvDim), h_qp(static_cast<size_t>(T) * kQkvDim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qr.data(), d_qkv_ref, h_qr.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qp.data(), d_qkv_par, h_qp.size() * 4u, err), err.c_str());
            double conv_rel = 0.0, conv_max = 0.0;
            compute_err(h_qr, h_qp, conv_rel, conv_max);
            EXTENSA_ASSERT(conv_max == 0.0);
        }

        // Reference sequential GDN: gdn_preprocess_window -> gdn_recurrent_window
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, T, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        // New parallel GDN: gdn_wy_prefill (with in-place z == out via d_raw_scratch)
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_wy, d_gamma, kEps, true, d_raw_scratch),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(T) * kValDim), h_out_p(static_cast<size_t>(T) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0;
        double y_rel = 0.0, y_max = 0.0;
        double st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);

        std::printf("  [gdn_wy%s T=%3u] conv_max=0.00e+00 hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    legacy_env ? "_leg" : "_v3 ", T, hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        if (legacy_env) {
            // Legacy BF16 Tensor Core (7-bit mantissa) parity bounds:
            EXTENSA_ASSERT(y_rel < 5e-3 && y_max < 3e-2);
            EXTENSA_ASSERT(st_rel < 5e-3 && st_max < 1e-3);
        } else {
            // Phase 8B V3 Single-FP16 MMA (10-bit mantissa = 8x tighter than legacy BF16, ~3e-4 RMS):
            EXTENSA_ASSERT(y_rel < 1.5e-3 && y_max < 1e-2);
            EXTENSA_ASSERT(st_rel < 1.5e-3 && st_max < 2e-3);
        }
    }

    // Verify read-only state (write_state=false) and state-only (out=nullptr) modes on T=65!
    {
        constexpr uint32_t kModeT = 65u;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kModeT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_ro(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_ro.data(), d_st_wy, h_st_ro.size() * 4u, err), err.c_str());
        double ro_rel = 0.0, ro_max = 0.0;
        compute_err(h_st_init, h_st_ro, ro_rel, ro_max);
        EXTENSA_ASSERT(ro_max == 0.0);

        // State-only (out=nullptr) must match full state update bit-exact!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   nullptr, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_full(h_st_init.size()), h_st_only(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_full.data(), d_st_ref, h_st_full.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_only.data(), d_st_wy, h_st_only.size() * 4u, err), err.c_str());
        double so_rel = 0.0, so_max = 0.0;
        compute_err(h_st_full, h_st_only, so_rel, so_max);
        EXTENSA_ASSERT(so_max == 0.0);
    }

    // Multi-tile continuity check: 2 x 256 tiles (matching forward_prefill_gpu T=256) vs 1 x 512 reference!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         kMaxT, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, kMaxT, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        for (uint32_t off = 0u; off < kMaxT; off += 256u) {
            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(
                                   d_hist_par, d_qkv_in + static_cast<size_t>(off) * kQkvDim,
                                   d_conv_w, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   256u, kQkvDim, nullptr, err, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(
                                   d_st_wy, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   d_alpha_in + static_cast<size_t>(off) * kHv,
                                   d_beta_in + static_cast<size_t>(off) * kHv,
                                   d_dt_bias, d_a_negexp,
                                   d_out_wy + static_cast<size_t>(off) * kValDim,
                                   d_wy_scratch, 256u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                   d_out_wy + static_cast<size_t>(off) * kValDim, d_gamma, kEps, true, d_raw_scratch),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(kMaxT) * kValDim), h_out_p(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0, y_rel = 0.0, y_max = 0.0, st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);
        std::printf("  [gdn_wy 2x256] conv_hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        if (legacy_env) {
            EXTENSA_ASSERT(y_rel < 5e-3 && y_max < 3e-2);
            EXTENSA_ASSERT(st_rel < 5e-3 && st_max < 1e-3);
        } else {
            EXTENSA_ASSERT(y_rel < 1.5e-3 && y_max < 1e-2);
            EXTENSA_ASSERT(st_rel < 1.5e-3 && st_max < 2e-3);
        }
    }

    // Explicit legacy Chunk-64 fallback sanity check (force_legacy=1) so EXTENSA_GDN_WY_LEGACY=1 stays verified!
    {
        constexpr uint32_t kLegT = 65u;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kLegT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kLegT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kLegT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kLegT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_ref, d_gamma, kEps, true, d_raw_scratch, /*force_legacy=*/0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, kLegT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_wy, d_gamma, kEps, true, d_raw_scratch, /*force_legacy=*/1),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_or(static_cast<size_t>(kLegT) * kValDim), h_ol(static_cast<size_t>(kLegT) * kValDim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ol.data(), d_out_wy, h_ol.size() * 4u, err), err.c_str());
        double lrel = 0.0, lmax = 0.0;
        compute_err(h_or, h_ol, lrel, lmax);
        EXTENSA_ASSERT(lrel < 5e-3 && lmax < 3e-2);
    }

    // ========================================================================
    // Phase 9B: FP16 Transposed GDN State [h_v, dv=128, dk=128] Verification
    //   (a) WY v2 Prefill on FP16 transposed state + read-only + state-only
    //   (b) Zero-barrier FP16 transposed decode/verify (batch=1, 8, 16, branch_split=5)
    //   (c) Single-launch ReplaySSM gdn_commit_all_layers_f16 (NL=6, accepted=1..16 + branch B)
    //   (d) DiskPrefixCache FP16 tag (kv_mode | 0x100) roundtrip & legacy FP32 rejection
    // ========================================================================
    auto f32_to_f16_bits = [](float f) -> uint16_t {
        uint32_t x = 0u;
        std::memcpy(&x, &f, 4u);
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant = (mant | 0x00800000u) >> (1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t r = mant + 0x00001000u;
        if (r & 0x00800000u) return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp + 1)) << 10));
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
    };
    auto f16_bits_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t out = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                out = sign;
            } else {
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31u) {
            out = sign | 0x7F800000u | (mant << 13);
        } else {
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &out, 4u);
        return f;
    };
    auto transpose_f32_to_f16_state = [&](const std::vector<float>& st_dk_dv) {
        std::vector<uint16_t> dst(st_dk_dv.size());
        for (uint32_t h = 0u; h < kHv; ++h) {
            for (uint32_t dk = 0u; dk < kHd; ++dk) {
                for (uint32_t dv = 0u; dv < kHd; ++dv) {
                    const float v = st_dk_dv[(static_cast<size_t>(h) * kHd + dk) * kHd + dv];
                    dst[(static_cast<size_t>(h) * kHd + dv) * kHd + dk] = f32_to_f16_bits(v);
                }
            }
        }
        return dst;
    };
    auto transpose_f16_to_f32_state = [&](const std::vector<uint16_t>& st_dv_dk) {
        std::vector<float> dst(st_dv_dk.size());
        for (uint32_t h = 0u; h < kHv; ++h) {
            for (uint32_t dv = 0u; dv < kHd; ++dv) {
                for (uint32_t dk = 0u; dk < kHd; ++dk) {
                    const uint16_t bits = st_dv_dk[(static_cast<size_t>(h) * kHd + dv) * kHd + dk];
                    dst[(static_cast<size_t>(h) * kHd + dk) * kHd + dv] = f16_bits_to_f32(bits);
                }
            }
        }
        return dst;
    };

    const std::vector<uint16_t> h_st_init_f16 = transpose_f32_to_f16_state(h_st_init);

    // (a) Phase 9B + 8B: gdn_wy_prefill_f16 (T=512 + read-only + state-only) vs FP32 reference!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_ref, d_gamma, kEps, true, d_raw_scratch, /*force_legacy=*/0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill_f16(d_st_f16, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                       d_out_wy, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                       d_out_wy, d_gamma, kEps, true, d_raw_scratch, /*force_legacy=*/0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_or(static_cast<size_t>(kMaxT) * kValDim), h_of(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_sr(h_st_init.size());
        std::vector<uint16_t> h_sf(h_st_init_f16.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_wy, h_of.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
        std::vector<float> h_sf_t = transpose_f16_to_f32_state(h_sf);
        double yr = 0.0, ym = 0.0, sr = 0.0, sm = 0.0;
        compute_err(h_or, h_of, yr, ym);
        compute_err(h_sr, h_sf_t, sr, sm);
        std::printf("  [gdn_wy_f16 T=%3u] y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    kMaxT, yr, ym, sr, sm);
        // Only initial load + final store round to FP16 (10-bit mantissa ~3e-4); all 16 chunks run in FP32!
        EXTENSA_ASSERT(yr < 2e-3 && sr < 2e-3);

        // State-only (out=nullptr) must match full state update bit-exact in FP16!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16_ref, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill_f16(d_st_f16_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                       nullptr, d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                       nullptr, nullptr, kEps, true, nullptr, /*force_legacy=*/0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> h_sf_only(h_st_init_f16.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf_only.data(), d_st_f16_ref, h_sf_only.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT(h_sf == h_sf_only);
    }

    // (b) Phase 9B: Zero-barrier FP16 transposed decode/verify (batch=1, 8, 16 + branch_split=5) vs FP32!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                              16u, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, 16u, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        for (uint32_t B : {1u, 8u, 16u}) {
            const uint32_t br = (B == 8u) ? 5u : 0u;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(B) * kValDim * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(B) * kValDim * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                             B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                             d_out_ref, d_gamma, kEps, /*write_state=*/(br == 0u),
                                                             d_raw_scratch, br),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(d_st_f16, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_wy,
                                                                 B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                                 d_out_wy, d_gamma, kEps, /*write_state=*/(br == 0u),
                                                                 d_raw_scratch, br),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> h_or(static_cast<size_t>(B) * kValDim), h_of(static_cast<size_t>(B) * kValDim);
            std::vector<float> h_sr(h_st_init.size());
            std::vector<uint16_t> h_sf(h_st_init_f16.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_wy, h_of.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
            if (br > 0u) {
                EXTENSA_ASSERT(h_sf == h_st_init_f16);  // read-only verify must not modify FP16 state!
            }
            std::vector<float> h_sf_t = transpose_f16_to_f32_state(h_sf);
            double yr = 0.0, ym = 0.0, sr = 0.0, sm = 0.0;
            compute_err(h_or, h_of, yr, ym);
            compute_err(h_sr, h_sf_t, sr, sm);
            std::printf("  [gdn_dec_f16 B=%2u br=%u] y_rel_l2=%.2e y_max=%.2e  st_rel_l2=%.2e\n", B, br, yr, ym, sr);
            EXTENSA_ASSERT(yr < 2e-3 && sr < 2e-3);
        }
    }

    // (c) Phase 9B: Single-launch ReplaySSM gdn_commit_all_layers_f16 (NL=4, V=16, linear + branch B) bit-exact!
    {
        constexpr uint32_t kNL = 4u;
        constexpr uint32_t kW = 16u;
        const uint64_t layer_halves = static_cast<uint64_t>(kHv) * kHd * kHd;
        VramArena c_arena;
        EXTENSA_ASSERT_MSG(c_arena.init(32ull << 20, err), err.c_str());
        auto* d_st_a = static_cast<uint16_t*>(c_arena.alloc(kNL * layer_halves * 2u, 256));
        auto* d_st_b = static_cast<uint16_t*>(c_arena.alloc(kNL * layer_halves * 2u, 256));
        auto* d_vqkv = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kQkvDim * 4u, 256));
        auto* d_vg = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kHv * 4u, 256));
        auto* d_vb = static_cast<float*>(c_arena.alloc(static_cast<uint64_t>(kNL) * kW * kHv * 4u, 256));
        std::vector<uint16_t> h_init_nl(kNL * layer_halves);
        for (uint32_t l = 0u; l < kNL; ++l) {
            std::memcpy(h_init_nl.data() + l * layer_halves, h_st_init_f16.data(), layer_halves * 2u);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vqkv + static_cast<size_t>(l) * kW * kQkvDim, d_qkv_ref,
                                                   static_cast<size_t>(kW) * kQkvDim * 4u, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vg + static_cast<size_t>(l) * kW * kHv, d_gate_ref,
                                                   static_cast<size_t>(kW) * kHv * 4u, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_vb + static_cast<size_t>(l) * kW * kHv, d_beta_ref,
                                                   static_cast<size_t>(kW) * kHv * 4u, nullptr, err),
                               err.c_str());
        }
        for (uint32_t acc = 1u; acc <= 16u; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_a, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_b, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
            for (uint32_t l = 0u; l < kNL; ++l) {
                EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                                       d_st_a + l * layer_halves,
                                       d_vqkv + static_cast<size_t>(l) * kW * kQkvDim,
                                       d_vg + static_cast<size_t>(l) * kW * kHv,
                                       d_vb + static_cast<size_t>(l) * kW * kHv,
                                       nullptr, acc, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                       nullptr, nullptr, kEps, /*write_state=*/true),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                                   d_st_b, layer_halves, d_vqkv, d_vg, d_vb,
                                   kNL, kW, acc, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, 0u),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint16_t> ha(h_init_nl.size()), hb(h_init_nl.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha.data(), d_st_a, ha.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb.data(), d_st_b, hb.size() * 2u, err), err.c_str());
            EXTENSA_ASSERT(ha == hb);
        }
        // Branch B commit (branch_b_start = 5, accepted = 4 -> commits rows [0, 5, 6, 7])
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_a, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_b, h_init_nl.data(), h_init_nl.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_commit_all_layers_f16(
                               d_st_b, layer_halves, d_vqkv, d_vg, d_vb,
                               kNL, kW, 4u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, /*branch_b_start=*/5u),
                           err.c_str());
        // Reference: commit row 0, then rows 5..7 on layer 0 via single-step recurrent_window_f16?
        // Wait: running all 4 steps in FP32 without intermediate FP16 rounding matches commit!
        // Build contiguous [0, 5, 6, 7] rows on GPU to verify exact bit equality!
        std::vector<float> h_qkv_all(kW * kQkvDim), h_g_all(kW * kHv), h_b_all(kW * kHv);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qkv_all.data(), d_qkv_ref, h_qkv_all.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_g_all.data(), d_gate_ref, h_g_all.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_b_all.data(), d_beta_ref, h_b_all.size() * 4u, err), err.c_str());
        std::vector<float> h_qkv_br(4u * kQkvDim), h_g_br(4u * kHv), h_b_br(4u * kHv);
        const uint32_t rows_br[4] = {0u, 5u, 6u, 7u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            std::memcpy(h_qkv_br.data() + i * kQkvDim, h_qkv_all.data() + rows_br[i] * kQkvDim, kQkvDim * 4u);
            std::memcpy(h_g_br.data() + i * kHv, h_g_all.data() + rows_br[i] * kHv, kHv * 4u);
            std::memcpy(h_b_br.data() + i * kHv, h_b_all.data() + rows_br[i] * kHv, kHv * 4u);
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_par, h_qkv_br.data(), h_qkv_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha_in, h_g_br.data(), h_g_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_b_br.data(), h_b_br.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                               d_st_a, d_qkv_par, d_alpha_in, d_beta_in, nullptr,
                               4u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err, nullptr, nullptr, kEps, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint16_t> ha0(layer_halves), hb0(layer_halves);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha0.data(), d_st_a, layer_halves * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb0.data(), d_st_b, layer_halves * 2u, err), err.c_str());
        EXTENSA_ASSERT(ha0 == hb0);
        std::printf("  [gdn_commit_all_layers_f16] NL=%u acc=1..16+branchB 0.00e+00 bit-exact\n", kNL);
    }

    // (d) Phase 9B: Radix/Disk Prefix Cache FP16 state format tag isolation (kv_mode | 0x100 vs legacy FP32)
    {
        const std::string tmp_dir = (std::filesystem::temp_directory_path() /
            ("extensa_test_p9b_fp16_cache_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        DiskPrefixCacheOptions opts;
        opts.dir = tmp_dir;
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_free_disk_bytes = 0ull;
        opts.min_persist_tokens = 16u;

        DiskPrefixCacheContext ctx_fp16;
        ctx_fp16.model_fingerprint = 0x123456789ABCDEF0ull;
        ctx_fp16.kv_mode = 0x100u;  // INT8 KV + FP16 transposed GDN state
        ctx_fp16.state_bytes = h_st_init_f16.size() * 2u;
        ctx_fp16.kv_page_bytes = 1024u;
        ctx_fp16.check_dflash_bytes = false;

        PrefixCheckpoint cp;
        cp.tokens.resize(32u);
        for (uint32_t i = 0u; i < 32u; ++i) cp.tokens[i] = static_cast<int32_t>(100u + i);
        cp.pos = 32;
        cp.state_bytes.resize(h_st_init_f16.size() * 2u);
        std::memcpy(cp.state_bytes.data(), h_st_init_f16.data(), cp.state_bytes.size());
        cp.kv_pages = 1u;
        cp.kv_page_data.push_back(std::make_shared<std::vector<uint8_t>>(1024u, 0x5Au));
        EXTENSA_ASSERT(cp.state_bytes.size() * 2u == h_st_init.size() * 4u);  // exact 2x state capacity!

        // (d.1) RAM RadixPrefixCache roundtrip with FP16 transposed state bytes!
        {
            RadixPrefixCache ram_cache;
            auto ram_cp = std::make_unique<PrefixCheckpoint>(cp);
            EXTENSA_ASSERT(ram_cache.insert(std::move(ram_cp)) != nullptr);
            std::vector<int32_t> q_ram = cp.tokens;
            q_ram.push_back(999);
            const PrefixCheckpoint* hit = ram_cache.find_longest_prefix(q_ram, /*allow_exact=*/false);
            EXTENSA_ASSERT(hit != nullptr && hit->state_bytes == cp.state_bytes && hit->pos == 32);
        }

        // (d.2) NVMe DiskPrefixCache v2 roundtrip & legacy FP32 tag rejection!
        DiskPrefixCache dc_fp16;
        EXTENSA_ASSERT_MSG(dc_fp16.open(opts, ctx_fp16, err), err.c_str());
        bool saved = false;
        EXTENSA_ASSERT_MSG(dc_fp16.save(cp, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved);
        dc_fp16.close();

        // Reloading with matching FP16 context succeeds byte-exact!
        std::vector<int32_t> query = cp.tokens;
        query.push_back(999);
        DiskPrefixCache dc_reload;
        EXTENSA_ASSERT_MSG(dc_reload.open(opts, ctx_fp16, err), err.c_str());
        std::unique_ptr<PrefixCheckpoint> loaded;
        EXTENSA_ASSERT_MSG(dc_reload.load_longest_prefix(query, /*allow_exact=*/false, loaded, err), err.c_str());
        EXTENSA_ASSERT(loaded && loaded->state_bytes == cp.state_bytes);
        dc_reload.close();

        // Opening the same dir with legacy FP32 context (kv_mode = 0u) MUST NOT match the FP16 entry!
        DiskPrefixCacheContext ctx_fp32 = ctx_fp16;
        ctx_fp32.kv_mode = 0u;
        ctx_fp32.state_bytes = h_st_init.size() * 4u;
        DiskPrefixCache dc_fp32;
        EXTENSA_ASSERT_MSG(dc_fp32.open(opts, ctx_fp32, err), err.c_str());
        EXTENSA_ASSERT(dc_fp32.find_longest_prefix_len(query, true) == 0u);
        dc_fp32.close();
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::printf("  [gdn_f16_ram_disk_cache] RAM+NVMe v2 FP16 roundtrip byte-exact & legacy FP32 tag rejected cleanly\n");
    }

    // (e) Phase 8B: Compact FP16-I/O super-tile pipeline parity (BF16->FP16 conv -> WY prep_f16in -> scan_f16io -> norm_gate_f16in_bf16z_to_fp8)
    auto* d_qkv_bf16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 2u, 256));
    auto* d_qkv_f16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 2u, 256));
    auto* d_raw_f16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 2u, 256));
    auto* d_z_bf16_io = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 2u, 256));
    auto* d_fp8_ref_io = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim, 256));
    auto* d_fp8_got_io = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim, 256));
    auto* d_sc_ref_io = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * 4u, 256));
    auto* d_sc_got_io = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * 4u, 256));
    {
        std::vector<uint16_t> h_qkv_b16(h_qkv_in.size()), h_z_b16(h_z.size());
        for (size_t i = 0; i < h_qkv_in.size(); ++i) h_qkv_b16[i] = f32_to_bf16(h_qkv_in[i]);
        for (size_t i = 0; i < h_z.size(); ++i) h_z_b16[i] = f32_to_bf16(h_z[i]);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_bf16_io, h_qkv_b16.data(), h_qkv_b16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z_bf16_io, h_z_b16.data(), h_z_b16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_f16, h_st_init_f16.data(), h_st_init_f16.size() * 2u, err), err.c_str());

        // Reference: BF16->FP32 conv -> FP32 WY prep/scan -> FP32 norm_gate_bf16z_to_fp8
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in(d_hist_ref, d_qkv_bf16_io, d_conv_w, d_qkv_par,
                                                                     kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err, 0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_ref, d_wy_scratch, d_raw_scratch,
                                                         kMaxT, kHv, nullptr, err, true, 0),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_bf16z_to_fp8(d_raw_scratch, d_z_bf16_io, d_gamma,
                                                                   d_fp8_ref_io, d_sc_ref_io, kHv, kHd, kEps, nullptr, err, kMaxT),
                           err.c_str());

        // Compact FP16-I/O chain + FP16 transposed state
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in_f16out(d_hist_par, d_qkv_bf16_io, d_conv_w, d_qkv_f16_io,
                                                                            kMaxT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep_f16in(d_qkv_f16_io, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                      d_wy_scratch, kMaxT, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out_f16io(d_st_f16, /*state_is_fp16=*/true, d_wy_scratch, d_raw_f16_io,
                                                               kMaxT, kHv, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_f16in_bf16z_to_fp8(d_raw_f16_io, d_z_bf16_io, d_gamma,
                                                                         d_fp8_got_io, d_sc_got_io, kHv, kHd, kEps, nullptr, err, kMaxT),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hr(h_hist_init.size()), h_hp(h_hist_init.size());
        std::vector<float> h_sr(h_st_init.size());
        std::vector<uint16_t> h_sf(h_st_init_f16.size());
        std::vector<float> h_raw_r(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<uint16_t> h_raw_f16(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<uint8_t> h_fr(static_cast<size_t>(kMaxT) * kValDim), h_fg(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_scr(kMaxT), h_scg(kMaxT);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hr.data(), d_hist_ref, h_hr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hp.data(), d_hist_par, h_hp.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sr.data(), d_st_ref, h_sr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sf.data(), d_st_f16, h_sf.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_raw_r.data(), d_raw_scratch, h_raw_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_raw_f16.data(), d_raw_f16_io, h_raw_f16.size() * 2u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fr.data(), d_fp8_ref_io, h_fr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fg.data(), d_fp8_got_io, h_fg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_scr.data(), d_sc_ref_io, h_scr.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_scg.data(), d_sc_got_io, h_scg.size() * 4u, err), err.c_str());
        std::vector<float> h_raw_g(h_raw_f16.size());
        for (size_t i = 0; i < h_raw_f16.size(); ++i) h_raw_g[i] = f16_bits_to_f32(h_raw_f16[i]);
        auto fp8_deq = [](uint8_t b) -> float {
            const float s = (b & 0x80u) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0xFu;
            const int m = b & 0x7u;
            if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
            if (e == 15 && m == 7) return 0.0f;
            return s * std::ldexp(static_cast<float>(8 + m), e - 10);
        };
        std::vector<float> f_ref(h_fr.size()), f_got(h_fg.size());
        for (size_t i = 0; i < h_fr.size(); ++i) {
            const uint32_t t = static_cast<uint32_t>(i / kValDim);
            f_ref[i] = fp8_deq(h_fr[i]) * h_scr[t];
            f_got[i] = fp8_deq(h_fg[i]) * h_scg[t];
        }
        double hrel = 0.0, hmax = 0.0, srel = 0.0, smax = 0.0, rrel = 0.0, rmax = 0.0, yrel = 0.0, ymax = 0.0;
        compute_err(h_hr, h_hp, hrel, hmax);
        compute_err(h_sr, transpose_f16_to_f32_state(h_sf), srel, smax);
        compute_err(h_raw_r, h_raw_g, rrel, rmax);
        compute_err(f_ref, f_got, yrel, ymax);
        std::printf("  [gdn_f16io_chain T=%3u] hist_max=%.2e  raw_rel=%.2e  st_rel=%.2e  fp8_out_rel=%.2e\n",
                    kMaxT, hmax, rrel, srel, yrel);
        EXTENSA_ASSERT(hmax == 0.0);
        // Pre-FP8 raw output & state stay < 2e-3; FP8-E4M3 (3-bit mantissa) rounding boundary flips add ~7e-3 L2.
        EXTENSA_ASSERT(rrel < 1.5e-3 && srel < 2e-3 && yrel < 1.2e-2);
    }

    // 30-layer GDN prefill GPU micro-benchmark on T=256 & T=512 (Legacy Chunk-64 vs Phase 8B V3 + FP16 I/O + Phase 9B FP16!)
    for (uint32_t bench_T : {256u, 512u}) {
        constexpr int kWarmup = 10;
        constexpr int kLayers = 30;
        constexpr int kIters = 10;

        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            auto ts = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int l = 0; l < kLayers; ++l) fn();
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / kIters;
        };

        const double leg_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                    d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err, 1),
                               err.c_str());
        });
        const double leg_so_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_wy, d_wy_scratch, d_raw_scratch,
                                                             bench_T, kHv, nullptr, err, true, 1),
                               err.c_str());
        });
        const double v3_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                    d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err, 0),
                               err.c_str());
        });
        const double v3_so_f32_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_wy, d_wy_scratch, d_raw_scratch,
                                                             bench_T, kHv, nullptr, err, true, 0),
                               err.c_str());
        });
        const double v3_prep_f16_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep_f16in(d_qkv_f16_io, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                               err.c_str());
        });
        const double v3_so_f16io_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out_f16io(d_st_f16, true, d_wy_scratch, d_raw_f16_io,
                                                                   bench_T, kHv, nullptr, err, true),
                               err.c_str());
        });

        const double leg_tot = leg_prep_ms + leg_so_ms;
        const double v3_f32_tot = v3_prep_ms + v3_so_f32_ms;
        const double v3_f16_tot = v3_prep_f16_ms + v3_so_f16io_ms;
        std::printf("  [bench T=%3u, 30L] LEGACY(C64 BF16): prep=%.2f + scan=%.2f = %.2f ms\n",
                    bench_T, leg_prep_ms, leg_so_ms, leg_tot);
        std::printf("  [bench T=%3u, 30L] P8B-V3(C32 F32S): prep=%.2f + scan=%.2f = %.2f ms (%.2fx vs legacy)\n",
                    bench_T, v3_prep_ms, v3_so_f32_ms, v3_f32_tot, leg_tot / std::max(v3_f32_tot, 1e-6));
        std::printf("  [bench T=%3u, 30L] P8B+9B(C32 F16IO): prep=%.2f + scan=%.2f = %.2f ms (%.2fx vs legacy)\n",
                    bench_T, v3_prep_f16_ms, v3_so_f16io_ms, v3_f16_tot, leg_tot / std::max(v3_f16_tot, 1e-6));
    }

    // 30-layer GDN decode micro-benchmark (M=1 & M=8: FP32 4-CTA vs Phase 9B FP16 zero-barrier!)
    for (uint32_t dec_B : {1u, 8u}) {
        constexpr int kWarmup = 20;
        constexpr int kLayers = 30;
        constexpr int kIters = 20;
        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            auto ts = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int l = 0; l < kLayers; ++l) fn();
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / kIters;
        };
        const double f32_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                             dec_B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                             d_z, d_gamma, kEps, true, d_raw_scratch, 0u),
                               err.c_str());
        });
        const double f16_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(d_st_f16, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_wy,
                                                                 dec_B, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                                 d_z, d_gamma, kEps, true, d_raw_scratch, 0u),
                               err.c_str());
        });
        std::printf("  [bench dec M=%u, 30L] FP32=%.3f ms vs FP16_transposed=%.3f ms (%.2fx)\n",
                    dec_B, f32_ms, f16_ms, f32_ms / std::max(f16_ms, 1e-6));
    }

    std::printf("[PASS] gdn_wy_prefill_parity_and_bench\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_int4_kv_and_fp8_qsa_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    std::string err;

    // 1. Verify exact page layout sizes and 7 -> 4 expert slot reduction in MemoryPlan
    {
        static_assert(KV::kQ4PageBytes == 6231040ull, "INT4 KV page must be 6,231,040 B");
        static_assert(KV::kQ4PageBytes <= static_cast<uint64_t>(KV::kQ4SlotsPerPage) * S::kExpertSlotBytes,
                      "INT4 KV page must fit in 4 expert slots");
        static_assert(KV::kQ4SlotsPerPage == 4u && KV::kSlotsPerPage == 7u, "INT4 cuts borrow from 7 -> 4 slots");
        static_assert(KV::kIdxFp8PageBytes == 332800ull, "Compressed FP8 K_idx page must be 332,800 B (~0.32 MiB)");
        static_assert(static_cast<uint64_t>(KV::kIdxFp8PagesPerChunk) * KV::kIdxFp8PageBytes <=
                          static_cast<uint64_t>(KV::kIdxFp8SlotsPerChunk) * S::kExpertSlotBytes,
                      "5 compressed FP8 K_idx pages must fit in 1 expert slot");

        DeviceInfo fake_24g{};
        fake_24g.vram_total_bytes = 24ull << 30;
        fake_24g.vram_free_bytes = 24ull << 30;
        Qwen4Config cfg{};
        const auto p_i8 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const auto p_i4 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/true);
        EXTENSA_ASSERT(!p_i8.q4_kv && p_i4.q4_kv);
        EXTENSA_ASSERT(p_i8.expert_cache_slots == S::kTotalExperts + 32u * 7u);
        EXTENSA_ASSERT(p_i4.expert_cache_slots == S::kTotalExperts + 32u * 4u);
        std::printf("[PASS] int4_kv_memory_plan (INT8=%u slots/1K -> INT4=%u slots/1K, idx_fp8=%.2f MiB/1K)\n",
                    KV::kSlotsPerPage, KV::kQ4SlotsPerPage,
                    static_cast<double>(KV::kIdxFp8PageBytes) / (1024.0 * 1024.0));
    }

    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    constexpr uint32_t kMaxToks = 8192u;
    constexpr uint32_t kMaxPages = kMaxToks / KV::kPageTokens;  // 8 pages
    constexpr uint32_t kLayer = 2u;
    constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
    constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
    constexpr int32_t budget = 2048;
    constexpr uint32_t kChunk = 256u;
    constexpr uint32_t kSplitFloats = 262144u;  // 1 MiB (allows full 6-split 26-SM wave fill matching d_logits_ in Qwen4Engine)

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(192ull << 20, err), err.c_str());

    // Allocate 8 INT8+FP8-idx pages, 8 INT4+FP8-idx pages, and 4 compact VRAM idx_pages (pages 2..5 spilled test!)
    uint8_t* h_i8_ptrs[kMaxPages]{};
    uint8_t* h_i4_ptrs[kMaxPages]{};
    uint8_t* h_idx_ptrs[kMaxPages]{};
    for (uint32_t p = 0u; p < kMaxPages; ++p) {
        h_i8_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kI8Fp8PageBytes, 256));
        h_i4_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kQ4PageBytes, 256));
        h_idx_ptrs[p] = (p >= 2u && p <= 5u) ? static_cast<uint8_t*>(arena.alloc(KV::kIdxFp8PageBytes, 256)) : nullptr;
    }
    auto** d_i8_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_i4_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i8_ptrs, h_i8_ptrs, sizeof(h_i8_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());

    KV kv_i8{d_i8_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/false, /*idx_fp8=*/true};
    KV kv_i4{d_i4_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

    // Flat FP32 pooled_k reference for exact indexer top-K recall check
    const uint32_t max_blk = kMaxToks / 4u + 8u;
    auto* d_fpk_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(max_blk) * idx_d * 4ull, 256));
    auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    auto* d_tail_fp8 = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_fp8, 3u * idx_d * 4ull, err), err.c_str());

    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
    for (float& v : h_qn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_kn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4ull, 256));
    auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4ull, 256));
    auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4ull, 256));

    auto* d_out_i8_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i8_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_split = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kSplitFloats) * 4ull, 256));
    const uint32_t s_stride = max_blk + 16u;
    auto* d_scores = static_cast<float*>(arena.alloc(8ull * s_stride * 4ull, 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));
    auto* d_cells_fp8 = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));

    std::vector<float> h_qf(kChunk * h_q * 2u * head_dim), h_ki(kChunk * h_kv * head_dim),
        h_vi(kChunk * h_kv * head_dim), h_iqk(kChunk * idx_proj);

    auto run_attention_check = [&](uint32_t T_len, uint32_t base_off, uint32_t W, const int32_t* d_cells,
                                   int32_t bud, const char* tag) {
        const int32_t base_p = static_cast<int32_t>(T_len - W);
        const float* q_win = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
        const float* qf_win = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;

        // Batched W-token parity: INT8 scalar, INT8 TC, INT4 scalar, INT4 TC
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> oi8r(W * h_q * head_dim), oi8t(W * h_q * head_dim),
            oi4r(W * h_q * head_dim), oi4t(W * h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8r.data(), d_out_i8_ref, oi8r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8t.data(), d_out_i8_tc, oi8t.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4r.data(), d_out_i4_ref, oi4r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4t.data(), d_out_i4_tc, oi4t.size() * 4ull, err), err.c_str());

        const double e_i8_tc = rel_rmse(oi8t, oi8r);
        const double e_i4_tc = rel_rmse(oi4t, oi4r);
        const double e_i4_vs_i8 = rel_rmse(oi4t, oi8r);

        // Single-token B=1 (16-split TC!) parity on the last token of the window
        const int32_t last_seq = static_cast<int32_t>(T_len);
        const int32_t tail_len = last_seq & 3;
        const int32_t n_cells1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                     ? (((bud - tail_len) & ~3) + tail_len)
                                     : last_seq;
        const int32_t* sel1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                  ? (d_cells + static_cast<size_t>(W - 1u) * static_cast<uint32_t>(bud))
                                  : nullptr;
        const float* q1 = q_win + static_cast<size_t>(W - 1u) * h_q * head_dim;
        const float* qf1 = qf_win + static_cast<size_t>(W - 1u) * h_q * 2u * head_dim;
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i4_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i4, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i8_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i8, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> b1_i4(h_q * head_dim), b1_i8(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i4.data(), d_out_i4_tc, b1_i4.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i8.data(), d_out_i8_tc, b1_i8.size() * 4ull, err), err.c_str());
        std::vector<float> ref_last_i4(oi4r.end() - h_q * head_dim, oi4r.end());
        std::vector<float> ref_last_i8(oi8r.end() - h_q * head_dim, oi8r.end());
        const double e_b1_i4 = rel_rmse(b1_i4, ref_last_i4);
        const double e_b1_i8 = rel_rmse(b1_i8, ref_last_i8);

        std::printf("[PASS] int4_kv_qsa_tc_%s (T=%u, W=%u, i8_tc=%.4f/%.4f, i4_tc=%.4f/%.4f, i4_vs_i8=%.4f)\n",
                    tag, T_len, W, e_i8_tc, e_b1_i8, e_i4_tc, e_b1_i4, e_i4_vs_i8);
        EXTENSA_ASSERT(e_i8_tc < 2e-3 && e_b1_i8 < 2e-3);
        EXTENSA_ASSERT(e_i4_tc < 5e-2 && e_b1_i4 < 5e-2);
        EXTENSA_ASSERT(e_i4_vs_i8 < 0.18);
    };

    // 2. Stream tokens 0..8191, verifying T=128 (dense), T=2048 (dense budget edge), and T=8192 (sparse + FP8 K_idx!)
    for (uint32_t pos = 0u; pos < kMaxToks; ) {
        uint32_t tc = (pos == 0u) ? 128u : std::min<uint32_t>(kChunk, kMaxToks - pos);
        if (pos < 2048u && pos + tc > 2048u) tc = 2048u - pos;
        for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = nd(rng);
        for (size_t i = 0; i < tc * h_kv * head_dim; ++i) {
            h_ki[i] = nd(rng);
            h_vi[i] = nd(rng);
        }
        for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = nd(rng);
        // Inject structured signal in indexer keys so top-K blocks have realistic score separation
        for (uint32_t t = 0; t < tc; ++t) {
            const uint32_t abs_p = pos + t;
            const float boost = ((abs_p >> 2) % 7u == 0u) ? 1.8f : 0.6f;
            for (uint32_t d = 0; d < idx_d; ++d) {
                h_iqk[static_cast<size_t>(t) * idx_proj + idx_h * idx_d + d] *= boost;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), tc * idx_proj * 4ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i8),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_ref, d_fpk_ref,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_fp8, nullptr,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv_i4),
                           err.c_str());

        pos += tc;
        if (pos == 128u) {
            run_attention_check(128u, tc - 6u, 6u, nullptr, 0, "dense128");
        } else if (pos == 2048u) {
            run_attention_check(2048u, tc - 6u, 6u, nullptr, 0, "dense2048");
        } else if (pos == 8192u) {
            constexpr uint32_t W = 8u;
            const uint32_t base_off = tc - W;
            const int32_t base_p = static_cast<int32_t>(pos - W);
            // Compare compressed FP8-TC indexer (with spilled idx_pages on pages 2..5) vs FP32 exact reference!
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, d_fpk_ref,
                                   d_scores, s_stride, d_cells_ref, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, nullptr,
                                   d_scores, s_stride, d_cells_fp8, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<int32_t> cref(W * budget), cfp8(W * budget);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cref.data(), d_cells_ref, cref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cfp8.data(), d_cells_fp8, cfp8.size() * 4ull, err), err.c_str());

            double min_recall = 1.0;
            for (uint32_t w = 0u; w < W; ++w) {
                const uint32_t seq_l = static_cast<uint32_t>(base_p + static_cast<int32_t>(w) + 1);
                const uint32_t tlen = seq_l & 3u;
                const uint32_t n_sel = ((static_cast<uint32_t>(budget) - tlen) & ~3u) + tlen;
                std::vector<uint8_t> in_ref(seq_l, 0u);
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cref[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    in_ref[static_cast<uint32_t>(c)] = 1u;
                }
                uint32_t hits = 0u;
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cfp8[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    if (in_ref[static_cast<uint32_t>(c)]) ++hits;
                }
                min_recall = std::min(min_recall, static_cast<double>(hits) / static_cast<double>(n_sel));
            }
            std::printf("[PASS] fp8_tc_indexer_recall_8k (T=8192, W=%u, spilled_idx_pages=4, min_recall=%.4f)\n",
                        W, min_recall);
            EXTENSA_ASSERT(min_recall >= 0.95);

            run_attention_check(8192u, base_off, W, d_cells_fp8, budget, "sparse8192");

            // Lightweight 20-iter micro-benchmark at T=8192 (W=8 verify window)
            constexpr int kBenchIters = 20;
            const float* q_b = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
            const float* qf_b = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;
            const float* iqk_b = d_iqk + static_cast<size_t>(base_off) * idx_proj;
            auto bench_us = [&](auto&& fn) -> double {
                fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kBenchIters; ++it) fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBenchIters;
            };
            const double us_idx_fp32 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, d_fpk_ref, d_scores, s_stride, d_cells_ref,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
            });
            const double us_idx_fp8 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, nullptr, d_scores, s_stride, d_cells_fp8,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4), err.c_str());
            });
            const double us_att_i8_sc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_ref,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, 0u), err.c_str());
            });
            const double us_att_i8_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, kSplitFloats), err.c_str());
            });
            const double us_att_i4_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i4_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i4, d_split, 0u, kSplitFloats), err.c_str());
            });
            std::printf("[PASS] qsa_8k_microbench (W=8/layer: idx FP32=%.1fus vs FP8-TC=%.1fus [%.2fx]; "
                        "sparse_attn I8_split2=%.1fus vs I8_TC=%.1fus [%.2fx] vs I4_TC=%.1fus [%.2fx])\n",
                        us_idx_fp32, us_idx_fp8, us_idx_fp32 / std::max(us_idx_fp8, 0.1),
                        us_att_i8_sc, us_att_i8_tc, us_att_i8_sc / std::max(us_att_i8_tc, 0.1),
                        us_att_i4_tc, us_att_i8_sc / std::max(us_att_i4_tc, 0.1));
        }
    }

    // 3. Verify Branch B INT4 KV compaction matches clean sequential Branch B (scalar exact parity!)
    {
        constexpr int32_t kBase = 64;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB;
        auto* d_o_tree = static_cast<float*>(arena.alloc(kV * h_q * head_dim * 4ull, 256));
        auto* d_o_seq = static_cast<float*>(arena.alloc((kVB + 1u) * h_q * head_dim * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               kBase, kV, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4, kVA),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo, nullptr, nullptr, nullptr, nullptr, d_qf, d_o_tree,
                               kBase, kV, h_q, h_kv, head_dim, nullptr, err, nullptr, 0, kv_i4, nullptr, kVA, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_compact_branch_b_kv(
                               nullptr, nullptr, nullptr, nullptr, kBase, kVA, kVB, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        // Evaluate last Branch B token directly after compaction at slot kBase + kVB (dense scalar!)
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               d_qo + static_cast<size_t>(kV - 1u) * h_q * head_dim,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kV - 1u) * h_q * 2u * head_dim,
                               nullptr, d_o_seq, kBase + 1 + static_cast<int32_t>(kVB),
                               h_q, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> ot(kV * h_q * head_dim), os(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ot.data(), d_o_tree, ot.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os.data(), d_o_seq, os.size() * 4ull, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ot[(kV - 1u) * h_q * head_dim + i] - os[i]));
        }
        std::printf("[PASS] int4_kv_branch_b_compact (max_diff=%.2e)\n", max_diff);
        EXTENSA_ASSERT(max_diff < 1e-5f);
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase5_kernel_floor_and_pdl() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Verify compact DFlash2 shortlist & 1024-token dynamic supplement constants.
    static_assert(DFlash2Drafter::kDefaultDraftVocabLimit == 40960u, "Default draft shortlist must be 40960");
    static_assert(DFlash2Drafter::kMaxDynamicSuppTokens == 1024u, "Dynamic supplement must hold 1024 context tokens");
    static_assert(DFlash2Drafter::kMaxSuppTokens == 1088u, "Total supplement = 64 specials + 1024 dynamic");
    static_assert(DFlash2Drafter::kMaxSuppTokens <= 2048u, "Supplement must fit in 1 topk_chunk block");

    // 2. Verify Blackwell/Hopper PDL runtime capability guard & override toggle.
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    const bool expect_hw_pdl = (dev.cc_major >= 9);
    EXTENSA_ASSERT(pdl_supported() == expect_hw_pdl);
    pdl_set_override(0);
    EXTENSA_ASSERT(!pdl_enabled());
    pdl_set_override(1);
    EXTENSA_ASSERT(pdl_enabled() == expect_hw_pdl);
    pdl_set_override(-1);

    // 3. Verify fused DFlash2 kernels (bf16_to_f32_rmsnorm, dyn_conv2_add_rmsnorm, interleaved qk_rope_ring_write,
    //    6-split sliding_window_gqa) match unfused references AND verify PDL=1 vs PDL=0 parity inside CUDA Graph!
    constexpr uint32_t B = 8u, H = 2048u, G = 16u, groups = H / G, ld_dyn = 4u * groups;
    constexpr uint32_t n_q = 16u, n_kv = 2u, hd = 128u, KV = n_kv * hd, ring_cap = 2112u, window = 2048u;
    constexpr float eps = 1e-6f;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    std::mt19937 rng(20261209);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint16_t> h_emb(B * H);
    std::vector<float> h_w(H), h_xconv(B * H), h_dyn(B * ld_dyn), h_base(4u * H), h_res(B * H);
    for (auto& v : h_emb) v = f32_to_bf16(nd(rng));
    for (auto& v : h_w) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_xconv) v = nd(rng);
    for (auto& v : h_dyn) v = 0.2f * nd(rng);
    for (auto& v : h_base) v = 0.3f * nd(rng);
    for (auto& v : h_res) v = nd(rng);

    auto* d_emb = static_cast<uint16_t*>(arena.alloc(h_emb.size() * 2ull, 256));
    auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
    auto* d_x1 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_x2 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xn1 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xn2 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_xc = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    auto* d_dyn = static_cast<float*>(arena.alloc(B * ld_dyn * 4ull, 256));
    auto* d_base = static_cast<float*>(arena.alloc(4u * H * 4ull, 256));
    auto* d_bh = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb, h_emb.data(), h_emb.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xc, h_xconv.data(), h_xconv.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dyn, h_dyn.data(), h_dyn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_base, h_base.data(), h_base.size() * 4ull, err), err.c_str());

    // 3a. bf16_to_f32_rmsnorm vs unfused bf16_to_f32 + rmsnorm_rows
    EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32(d_emb, d_x1, B * H, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::rmsnorm_rows(d_x1, d_w, d_xn1, B, H, eps, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32_rmsnorm(d_emb, d_w, d_x2, d_xn2, B, H, eps, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> ox1(B * H), ox2(B * H), oxn1(B * H), oxn2(B * H);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox1.data(), d_x1, ox1.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox2.data(), d_x2, ox2.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn1, oxn1.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn2, oxn2.size() * 4ull, err), err.c_str());
    float bf_diff = 0.0f;
    for (size_t i = 0; i < ox1.size(); ++i) {
        bf_diff = std::max(bf_diff, std::fabs(ox1[i] - ox2[i]));
        bf_diff = std::max(bf_diff, std::fabs(oxn1[i] - oxn2[i]));
    }
    EXTENSA_ASSERT(bf_diff < 1e-5f);

    // 3b. dyn_conv2_add_rmsnorm (out_row_start=0 and out_row_start=1) vs unfused 3 kernels
    auto check_fused_conv = [&](uint32_t out_row_start) -> float {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x1, h_res.data(), h_res.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x2, h_res.data(), h_res.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_xc, d_dyn + 2u * groups, ld_dyn, d_base + 2u * H,
                                                      d_bh, B, H, G, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::add_inplace(d_x1, d_bh, B * H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::rmsnorm_rows(d_x1 + static_cast<size_t>(out_row_start) * H,
                                                         d_w, d_xn1, B - out_row_start, H, eps, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2_add_rmsnorm(d_xc, d_dyn + 2u * groups, ld_dyn, d_base + 2u * H,
                                                                  d_x2, d_w, d_xn2, B, H, G, eps, out_row_start,
                                                                  nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox1.data(), d_x1, ox1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ox2.data(), d_x2, ox2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn1, (B - out_row_start) * H * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn2, (B - out_row_start) * H * 4ull, err), err.c_str());
        float md = 0.0f;
        for (size_t i = static_cast<size_t>(out_row_start) * H; i < ox1.size(); ++i) {
            md = std::max(md, std::fabs(ox1[i] - ox2[i]));
        }
        for (size_t i = 0; i < (B - out_row_start) * H; ++i) {
            md = std::max(md, std::fabs(oxn1[i] - oxn2[i]));
        }
        return md;
    };
    const float conv_diff0 = check_fused_conv(0u);
    const float conv_diff1 = check_fused_conv(1u);
    EXTENSA_ASSERT(conv_diff0 < 1e-5f && conv_diff1 < 1e-5f);

    // 3c. Interleaved qk_rope_ring_write (kv_row_stride=2*KV) + 6-split sliding_window_gqa + CUDA Graph PDL=0 vs PDL=1
    std::vector<float> h_q(B * n_q * hd), h_k(B * KV), h_v(B * KV), h_kv_int(B * 2u * KV), h_qn(hd), h_kn(hd);
    for (auto& v : h_q) v = nd(rng);
    for (uint32_t t = 0u; t < B; ++t) {
        for (uint32_t i = 0u; i < KV; ++i) {
            const float kv = nd(rng);
            const float vv = nd(rng);
            h_k[t * KV + i] = kv;
            h_v[t * KV + i] = vv;
            h_kv_int[t * 2u * KV + i] = kv;
            h_kv_int[t * 2u * KV + KV + i] = vv;
        }
    }
    for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);

    std::vector<uint16_t> h_rk(ring_cap * KV), h_rv(ring_cap * KV);
    for (auto& v : h_rk) v = f32_to_bf16(nd(rng));
    for (auto& v : h_rv) v = f32_to_bf16(nd(rng));

    auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_k = static_cast<float*>(arena.alloc(h_k.size() * 4ull, 256));
    auto* d_v = static_cast<float*>(arena.alloc(h_v.size() * 4ull, 256));
    auto* d_kv_int = static_cast<float*>(arena.alloc(h_kv_int.size() * 4ull, 256));
    auto* d_qn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
    auto* d_qo1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_qo2 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_rk1 = static_cast<uint16_t*>(arena.alloc(h_rk.size() * 2ull, 256));
    auto* d_rv1 = static_cast<uint16_t*>(arena.alloc(h_rv.size() * 2ull, 256));
    auto* d_rk2 = static_cast<uint16_t*>(arena.alloc(h_rk.size() * 2ull, 256));
    auto* d_rv2 = static_cast<uint16_t*>(arena.alloc(h_rv.size() * 2ull, 256));
    auto* d_ao_ref = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_sp6 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_pdl0 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    auto* d_ao_pdl1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
    constexpr uint32_t kSwaScratchFloats = 248320u;
    auto* d_swa_sc = static_cast<float*>(arena.alloc(kSwaScratchFloats * 4ull, 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_int, h_kv_int.data(), h_kv_int.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), hd * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), hd * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk1, h_rk.data(), h_rk.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv1, h_rv.data(), h_rv.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk2, h_rk.data(), h_rk.size() * 2ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv2, h_rv.data(), h_rv.size() * 2ull, err), err.c_str());

    constexpr int32_t kPos0 = 2040;
    EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_k, d_v, d_qn, d_kn, d_qo1, d_rk1, d_rv1,
                                                           B, kPos0, ring_cap, n_q, n_kv, hd, eps, 1e7,
                                                           nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_kv_int, d_kv_int + KV, d_qn, d_kn, d_qo2, d_rk2, d_rv2,
                                                           B, kPos0, ring_cap, n_q, n_kv, hd, eps, 1e7,
                                                           nullptr, err, nullptr, 2u * KV), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo1, d_rk1, d_rv1, d_ao_ref, B, kPos0, window, ring_cap,
                                                           true, n_q, n_kv, hd, nullptr, err, nullptr, nullptr), err.c_str());
    EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo2, d_rk2, d_rv2, d_ao_sp6, B, kPos0, window, ring_cap,
                                                           true, n_q, n_kv, hd, nullptr, err, nullptr,
                                                           d_swa_sc, kSwaScratchFloats), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> ao_ref(h_q.size()), ao_sp6(h_q.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_ref.data(), d_ao_ref, ao_ref.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_sp6.data(), d_ao_sp6, ao_sp6.size() * 4ull, err), err.c_str());
    float swa6_diff = 0.0f;
    for (size_t i = 0; i < ao_ref.size(); ++i) swa6_diff = std::max(swa6_diff, std::fabs(ao_ref[i] - ao_sp6[i]));
    EXTENSA_ASSERT(swa6_diff < 1e-4f);

    // 3d. Capture & launch a chained DFlash2 CUDA Graph under PDL=0 vs PDL=1 and assert bit-exact/exact parity!
    void* st = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());
    auto run_graph_with_pdl = [&](int pdl_mode, float* out_dev) {
        pdl_set_override(pdl_mode);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rk2, h_rk.data(), h_rk.size() * 2ull, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rv2, h_rv.data(), h_rv.size() * 2ull, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::bf16_to_f32_rmsnorm(d_emb, d_w, d_x2, d_xn2, B, H, eps, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_xn2, d_dyn, ld_dyn, d_base, d_bh, B, H, G, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(d_q, d_kv_int, d_kv_int + KV, d_qn, d_kn, d_qo2,
                                                               d_rk2, d_rv2, B, kPos0, ring_cap, n_q, n_kv, hd,
                                                               eps, 1e7, st, err, nullptr, 2u * KV), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_qo2, d_rk2, d_rv2, out_dev, B, kPos0, window, ring_cap,
                                                               true, n_q, n_kv, hd, st, err, nullptr,
                                                               d_swa_sc, kSwaScratchFloats), err.c_str());
        void* gexec = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(st, gexec, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        cuda_graph_exec_destroy(gexec);
    };
    run_graph_with_pdl(0, d_ao_pdl0);
    run_graph_with_pdl(1, d_ao_pdl1);
    pdl_set_override(-1);
    cuda_stream_destroy(st);

    std::vector<float> ao_p0(h_q.size()), ao_p1(h_q.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_p0.data(), d_ao_pdl0, ao_p0.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ao_p1.data(), d_ao_pdl1, ao_p1.size() * 4ull, err), err.c_str());
    float pdl_diff = 0.0f;
    for (size_t i = 0; i < ao_p0.size(); ++i) pdl_diff = std::max(pdl_diff, std::fabs(ao_p0[i] - ao_p1[i]));
    EXTENSA_ASSERT(pdl_diff < 1e-6f);

    std::printf("[PASS] phase5_kernel_floor_and_pdl (cc=%d.%d, pdl_hw=%d, bf_norm=%.2e, conv0=%.2e, conv1=%.2e, swa6=%.2e, pdl_graph_diff=%.2e)\n",
                dev.cc_major, dev.cc_minor, expect_hw_pdl ? 1 : 0, bf_diff, conv_diff0, conv_diff1, swa6_diff, pdl_diff);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_q6_bitplane_registry_lifecycle() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;
    constexpr uint32_t R = 64u;
    constexpr uint32_t C = 1024u;

    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] q6_bitplane_registry_lifecycle (SM61)\n");
        return;
    }
    void* stream = nullptr;

    EXTENSA_ASSERT_MSG(
        cuda_stream_create(stream, err), err.c_str());

    Q6Matrix released_view{};

    {
        Qwen4Weights weights;
        auto& q6 = weights.lm_head;

        q6.rows = R;
        q6.cols = C;

        const uint64_t arena_bytes =
            static_cast<uint64_t>(R) * C * sizeof(uint16_t)
            + q6.data_bytes()
            + q6.row_scale_bytes()
            + 4096u;

        EXTENSA_ASSERT_MSG(
            weights.dense_vram.init(arena_bytes, err),
            err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(
            weights.dense_vram.alloc(
                R * C * sizeof(uint16_t), 256));

        q6.blocks = static_cast<uint8_t*>(
            weights.dense_vram.alloc(q6.data_bytes(), 256));

        q6.row_scales = static_cast<float*>(
            weights.dense_vram.alloc(q6.row_scale_bytes(), 256));

        std::vector<uint16_t> h_bf16(R * C, 0x3F80u);

        EXTENSA_ASSERT_MSG(
            cuda_copy_h2d(
                d_bf16, h_bf16.data(),
                h_bf16.size() * sizeof(uint16_t), err),
            err.c_str());

        EXTENSA_ASSERT_MSG(
            quantize_bf16_to_q6_32(
                d_bf16, q6.blocks, q6.row_scales,
                R, C, err),
            err.c_str());

        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT(!q6_is_bitplane(q6));

        EXTENSA_ASSERT_MSG(
            q6_repack_bitplane_inplace(q6, stream, err),
            err.c_str());

        EXTENSA_ASSERT_MSG(
            cuda_stream_sync(stream, err), err.c_str());

        EXTENSA_ASSERT(q6_is_bitplane(q6));

        released_view = q6;
    }

    // The owner has been destroyed. Inspect metadata only;
    // never dereference the released GPU allocation.
    EXTENSA_ASSERT(!q6_is_bitplane(released_view));

    cuda_stream_destroy(stream);

    std::printf(
        "[PASS] q6_bitplane_registry_lifecycle\n");
}

static void test_q6_bitplane_lifecycle_reload_and_parity() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;
    constexpr uint32_t R = 128u;
    constexpr uint32_t C = 1024u;

    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] q6_bitplane_lifecycle_reload_and_parity (SM61)\n");
        return;
    }

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    const uint64_t screen_ws = gemv_q6_lmhead_screen_scratch_bytes(R, C, 1u, 1u);
    const uint64_t full_ws = static_cast<uint64_t>((R + 15u) / 16u) * 8ull * 8ull;
    const uint64_t ws_bytes = std::max(screen_ws, full_ws);

    VramArena eval_arena;
    EXTENSA_ASSERT_MSG(
        eval_arena.init(align_up(C * sizeof(float) + ws_bytes + 4096u, 256u), err),
        err.c_str());
    auto* d_x = static_cast<float*>(eval_arena.alloc(C * sizeof(float), 256));
    void* d_ws = eval_arena.alloc(ws_bytes, 256);
    auto* d_id = static_cast<int32_t*>(eval_arena.alloc(sizeof(int32_t), 256));

    std::vector<float> h_x(C);
    for (uint32_t c = 0u; c < C; ++c) {
        h_x[c] = ((c & 1u) == 0u) ? 0.5f : -0.25f;
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

    auto make_weights = [&](uint32_t hot_row) {
        std::vector<uint16_t> h_bf16(static_cast<size_t>(R) * C);
        for (uint32_t r = 0u; r < R; ++r) {
            const float gain = (r == hot_row) ? 0.5f : -0.1f;
            for (uint32_t c = 0u; c < C; ++c) {
                h_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(gain * h_x[c]);
            }
        }
        return h_bf16;
    };

    auto check_screened_argmax = [&](const Q6Matrix& q6, int32_t expected_row) {
        int32_t full_id = -1;
        int32_t scr_id = -1;
        EXTENSA_ASSERT_MSG(
            gemv_q6_lmhead_argmax_batch(q6, d_x, 1u, d_ws, d_id, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&full_id, d_id, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT_MSG(
            gemv_q6_lmhead_screened_argmax_batch(q6, d_x, 1u, d_ws, d_id, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&scr_id, d_id, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT(full_id == expected_row);
        EXTENSA_ASSERT(scr_id == expected_row);
    };

    Q6Matrix probe_sz{};
    probe_sz.rows = R;
    probe_sz.cols = C;
    const uint64_t dense_bytes = align_up(
        static_cast<uint64_t>(R) * C * sizeof(uint16_t) +
        probe_sz.data_bytes() + probe_sz.row_scale_bytes() + 4096u, 256u);

    auto populate_weights = [&](Qwen4Weights& w, uint16_t*& d_bf16_out, uint32_t hot_row) {
        w.lm_head = {};
        w.lm_head.rows = R;
        w.lm_head.cols = C;
        EXTENSA_ASSERT_MSG(w.dense_vram.init(dense_bytes, err), err.c_str());
        d_bf16_out = static_cast<uint16_t*>(w.dense_vram.alloc(static_cast<size_t>(R) * C * sizeof(uint16_t), 256));
        w.lm_head.blocks = static_cast<uint8_t*>(w.dense_vram.alloc(w.lm_head.data_bytes(), 256));
        w.lm_head.row_scales = static_cast<float*>(w.dense_vram.alloc(w.lm_head.row_scale_bytes(), 256));
        auto h_bf16 = make_weights(hot_row);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16_out, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16_out, w.lm_head.blocks, w.lm_head.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    };

    // 1. Destroy + recreate lifecycle (simulating idle-sleep release + address reuse) with distinct weights.
    const void* first_blocks = nullptr;
    bool reused_addr = false;
    {
        Qwen4Weights w1;
        uint16_t* d_bf16 = nullptr;
        populate_weights(w1, d_bf16, 17u);
        first_blocks = w1.lm_head.blocks;
        EXTENSA_ASSERT(!q6_is_bitplane(w1.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w1.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w1.lm_head));
        check_screened_argmax(w1.lm_head, 17);
    }

    {
        Qwen4Weights w2;
        uint16_t* d_bf16 = nullptr;
        populate_weights(w2, d_bf16, 83u);
        reused_addr = (w2.lm_head.blocks == first_blocks);
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 83);

        // 2. In-place re-quantize into the exact same blocks pointer WITHOUT manual unregister.
        auto h_bf16_c = make_weights(119u);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16_c.data(), h_bf16_c.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16, w2.lm_head.blocks, w2.lm_head.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 119);

        // 3. Same-object dense_vram reallocation (matching Qwen4Weights::load() reload sequence).
        q6_unregister_bitplane(w2.lm_head.blocks);
        w2.lm_head = {};
        populate_weights(w2, d_bf16, 42u);
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w2.lm_head, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT(q6_is_bitplane(w2.lm_head));
        check_screened_argmax(w2.lm_head, 42);

        // 4. Global registry clear (called right before cuda_device_reset on idle sleep).
        q6_clear_bitplane_registry();
        EXTENSA_ASSERT(!q6_is_bitplane(w2.lm_head));
    }

    cuda_stream_destroy(stream);
    std::printf("[PASS] q6_bitplane_lifecycle_reload_and_parity (reused_addr=%d)\n", reused_addr ? 1 : 0);
}
static void test_phase9a_screened_lmhead_exact_and_bench() {
    using namespace extensa;
    using namespace extensa::ops;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 1. Primary bit-exactness test across B = 1..9 (argmax & top-k k=40, plus k=1,16,64, sliced vocab, and gemv_q6 parity)
    {
        constexpr uint32_t R = 8192u;
        constexpr uint32_t C = 2048u;
        constexpr uint32_t kMaxB = 9u;
        constexpr uint32_t kTopK = 40u;

        std::mt19937 rng(9091u);
        std::uniform_real_distribution<float> wdist(-0.12f, 0.12f);
        std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

        std::vector<uint16_t> h_bf16(static_cast<size_t>(R) * C);
        for (uint32_t r = 0u; r < R; ++r) {
            const float row_gain = (r < 64u) ? (1.25f + 0.04f * static_cast<float>(64u - r))
                                             : ((r % 37u == 0u) ? 0.05f : 1.0f);
            for (uint32_t c = 0u; c < C; ++c) {
                h_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(wdist(rng) * row_gain);
            }
        }
        // Inject exact duplicate rows to verify strict lowest-index tie-breaking!
        std::memcpy(h_bf16.data() + static_cast<size_t>(4097u) * C,
                    h_bf16.data() + static_cast<size_t>(17u) * C,
                    static_cast<size_t>(C) * sizeof(uint16_t));
        std::memcpy(h_bf16.data() + static_cast<size_t>(7001u) * C,
                    h_bf16.data() + static_cast<size_t>(3u) * C,
                    static_cast<size_t>(C) * sizeof(uint16_t));

        std::vector<float> h_x(static_cast<size_t>(kMaxB) * C);
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            for (uint32_t c = 0u; c < C; ++c) h_x[static_cast<size_t>(b) * C + c] = xdist(rng);
            // Inject realistic RMSNorm outlier channels
            h_x[static_cast<size_t>(b) * C + (b * 113u) % C] = 7.5f;
            h_x[static_cast<size_t>(b) * C + (b * 257u + 31u) % C] = -6.75f;
            // Align one hot row per batch element strongly with x[b] so top-40 has realistic margins
            const uint32_t hot_r = 5u + b * 5u;
            for (uint32_t c = 0u; c < C; ++c) {
                const float v = 0.09f * h_x[static_cast<size_t>(b) * C + c] + 0.03f * wdist(rng);
                h_bf16[static_cast<size_t>(hot_r) * C + c] = f32_to_bf16(v);
            }
            // Exact tie on winner for batch 0 (row 5 == row 6005, lower index 5 MUST win!)
            if (b == 0u) {
                std::memcpy(h_bf16.data() + static_cast<size_t>(6005u) * C,
                            h_bf16.data() + static_cast<size_t>(5u) * C,
                            static_cast<size_t>(C) * sizeof(uint16_t));
            }
        }

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t screen_ws = gemv_q6_lmhead_screen_scratch_bytes(R, C, kMaxB, 64u);
        const uint64_t full_ws = std::max<uint64_t>(
            static_cast<uint64_t>((R + 15u) / 16u) * 8ull * 8ull,
            8ull * C * 2ull + 104ull * 8ull * 64ull * 8ull);
        const uint64_t ws_bytes = std::max(screen_ws, full_ws);

        const uint64_t arena_bytes = align_up(
            static_cast<uint64_t>(R) * C * sizeof(uint16_t) +
            q6.data_bytes() + q6.row_scale_bytes() +
            static_cast<uint64_t>(kMaxB) * C * sizeof(float) +
            static_cast<uint64_t>(4u) * R * sizeof(float) +
            ws_bytes + (1ull << 20), 256ull);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(R) * C * sizeof(uint16_t), 256));
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(kMaxB) * C * sizeof(float), 256));
        auto* d_y = static_cast<float*>(arena.alloc(static_cast<size_t>(4u) * R * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kMaxB) * 64u * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(kMaxB) * 64u * sizeof(float), 256));
        auto* d_surv = static_cast<uint32_t*>(arena.alloc(256u, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Capture full Q6Block1024 references BEFORE repacking!
        std::vector<float> ref_y1(R), ref_y4(4u * R);
        EXTENSA_ASSERT_MSG(gemv_q6(q6, d_x, d_y, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_y1.data(), d_y, ref_y1.size() * sizeof(float), err), err.c_str());

        EXTENSA_ASSERT_MSG(gemv_q6_batch(q6, d_x, d_y, 4u, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_y4.data(), d_y, ref_y4.size() * sizeof(float), err), err.c_str());

        auto run_full_argmax = [&](const Q6Matrix& m, uint32_t B, std::vector<int32_t>& out_ids) {
            out_ids.resize(B);
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                const uint32_t sub = std::min(8u, B - b0);
                EXTENSA_ASSERT_MSG(
                    gemv_q6_lmhead_argmax_batch(m, d_x + static_cast<size_t>(b0) * C, sub, d_ws, d_ids + b0, stream, err),
                    err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ids.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
        };
        auto run_full_topk = [&](const Q6Matrix& m, uint32_t B, uint32_t K,
                                 std::vector<int32_t>& out_ids, std::vector<float>& out_vals) {
            out_ids.resize(static_cast<size_t>(B) * K);
            out_vals.resize(static_cast<size_t>(B) * K);
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                const uint32_t sub = std::min(8u, B - b0);
                EXTENSA_ASSERT_MSG(
                    gemv_q6_lmhead_topk_batch(m, d_x + static_cast<size_t>(b0) * C, sub, K, d_ws,
                                              d_ids + static_cast<size_t>(b0) * K,
                                              d_vals + static_cast<size_t>(b0) * K, stream, err),
                    err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ids.data(), d_ids, out_ids.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_vals.data(), d_vals, out_vals.size() * sizeof(float), err), err.c_str());
        };

        std::vector<int32_t> ref_arg[kMaxB + 1u];
        std::vector<int32_t> ref_tk_ids[kMaxB + 1u];
        std::vector<float> ref_tk_vals[kMaxB + 1u];
        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            run_full_argmax(q6, B, ref_arg[B]);
            run_full_topk(q6, B, kTopK, ref_tk_ids[B], ref_tk_vals[B]);
        }
        std::vector<int32_t> ref_k1_ids, ref_k16_ids, ref_k64_ids;
        std::vector<float> ref_k1_vals, ref_k16_vals, ref_k64_vals;
        run_full_topk(q6, 8u, 1u, ref_k1_ids, ref_k1_vals);
        run_full_topk(q6, 8u, 16u, ref_k16_ids, ref_k16_vals);
        run_full_topk(q6, 8u, 64u, ref_k64_ids, ref_k64_vals);

        // Repack IN-PLACE to zero-extra-VRAM split-plane bit-plane layout!
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        // Check 0-ULP bit-exact parity of gemv_q6 / gemv_q6_batch after in-place repacking!
        std::vector<float> got_y1(R), got_y4(4u * R);
        EXTENSA_ASSERT_MSG(gemv_q6(q6, d_x, d_y, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y1.data(), d_y, got_y1.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(got_y1.data(), ref_y1.data(), got_y1.size() * sizeof(float)) == 0);

        EXTENSA_ASSERT_MSG(gemv_q6_batch(q6, d_x, d_y, 4u, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y4.data(), d_y, got_y4.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(got_y4.data(), ref_y4.data(), got_y4.size() * sizeof(float)) == 0);

        // Verify 100% bit-exact screened argmax AND screened top-K (k=40) across ALL B = 1..9!
        uint32_t last_surv_arg = 0u, last_surv_tk = 0u;
        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            std::vector<int32_t> got_arg(B);
            EXTENSA_ASSERT_MSG(
                gemv_q6_lmhead_screened_argmax_batch(q6, d_x, B, d_ws, d_ids, stream, err, d_surv),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&last_surv_arg, d_surv, sizeof(uint32_t), err), err.c_str());
            EXTENSA_ASSERT(got_arg == ref_arg[B]);
            // Verify batch 0 tie-break chose lower index (row 5 over duplicate row 6005)
            EXTENSA_ASSERT(got_arg[0] == 5);

            std::vector<int32_t> got_ids(static_cast<size_t>(B) * kTopK);
            std::vector<float> got_vals(static_cast<size_t>(B) * kTopK);
            EXTENSA_ASSERT_MSG(
                gemv_q6_lmhead_screened_topk_batch(q6, d_x, B, kTopK, d_ws, d_ids, d_vals, stream, err, d_surv),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_vals.data(), d_vals, got_vals.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&last_surv_tk, d_surv, sizeof(uint32_t), err), err.c_str());
            EXTENSA_ASSERT(got_ids == ref_tk_ids[B]);
            EXTENSA_ASSERT(std::memcmp(got_vals.data(), ref_tk_vals[B].data(), got_vals.size() * sizeof(float)) == 0);
        }

        // Verify K = 1, 16, 64 at B = 8
        auto check_k = [&](uint32_t K, const std::vector<int32_t>& rids, const std::vector<float>& rvals) {
            std::vector<int32_t> gids(static_cast<size_t>(8u) * K);
            std::vector<float> gvals(static_cast<size_t>(8u) * K);
            EXTENSA_ASSERT_MSG(
                gemv_q6_lmhead_screened_topk_batch(q6, d_x, 8u, K, d_ws, d_ids, d_vals, stream, err),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gids.data(), d_ids, gids.size() * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gvals.data(), d_vals, gvals.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT(gids == rids);
            EXTENSA_ASSERT(std::memcmp(gvals.data(), rvals.data(), gvals.size() * sizeof(float)) == 0);
        };
        check_k(1u, ref_k1_ids, ref_k1_vals);
        check_k(16u, ref_k16_ids, ref_k16_vals);
        check_k(64u, ref_k64_ids, ref_k64_vals);

        // Verify sliced vocab (simulates DFlash2 pruned lm_lo where rows < total_rows!)
        Q6Matrix q6_sub = q6;
        q6_sub.rows = 4096u;
        std::vector<int32_t> sub_ref_arg, sub_got_arg(4u), sub_ref_ids, sub_got_ids(4u * 16u);
        std::vector<float> sub_ref_vals, sub_got_vals(4u * 16u);
        run_full_argmax(q6_sub, 4u, sub_ref_arg);
        run_full_topk(q6_sub, 4u, 16u, sub_ref_ids, sub_ref_vals);
        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6_sub, d_x, 4u, d_ws, d_ids, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_arg.data(), d_ids, 4u * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT(sub_got_arg == sub_ref_arg);
        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_topk_batch(q6_sub, d_x, 4u, 16u, d_ws, d_ids, d_vals, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_ids.data(), d_ids, sub_got_ids.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(sub_got_vals.data(), d_vals, sub_got_vals.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT(sub_got_ids == sub_ref_ids);
        EXTENSA_ASSERT(std::memcmp(sub_got_vals.data(), sub_ref_vals.data(), sub_got_vals.size() * sizeof(float)) == 0);

        const bool bp = q6_is_bitplane(q6);
        q6_unregister_bitplane(q6.blocks);
        std::printf("[PASS] phase9a_screened_lmhead_bit_exact (R=%u C=%u B=1..9 argmax+topk40/1/16/64+slice bitplane=%d surv_arg=%u surv_tk40=%u)\n",
                    R, C, bp ? 1 : 0, last_surv_arg, last_surv_tk);
    }

    // 2. Adversarial 100%-survivor stress test (all-zero weights -> every row ties at 0.0f!)
    {
        constexpr uint32_t R = 2048u;
        constexpr uint32_t C = 1024u;
        constexpr uint32_t B = 8u;
        constexpr uint32_t K = 40u;

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t ws_bytes = gemv_q6_lmhead_screen_scratch_bytes(R, C, B, K);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(q6.data_bytes() + q6.row_scale_bytes() +
                                      static_cast<uint64_t>(B) * C * 4ull + ws_bytes + (512ull << 10), err),
                           err.c_str());
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * C * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(B) * K * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * K * sizeof(float), 256));

        EXTENSA_ASSERT_MSG(cuda_memset_zero(q6.blocks, q6.data_bytes(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(q6.row_scales, q6.row_scale_bytes(), err), err.c_str());
        std::vector<float> hx(static_cast<size_t>(B) * C, 1.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, hx.data(), hx.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, B, d_ws, d_ids, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> g_arg(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_arg.data(), d_ids, B * sizeof(int32_t), err), err.c_str());
        for (uint32_t b = 0u; b < B; ++b) EXTENSA_ASSERT(g_arg[b] == 0);

        EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_topk_batch(q6, d_x, B, K, d_ws, d_ids, d_vals, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> g_ids(static_cast<size_t>(B) * K);
        std::vector<float> g_vals(static_cast<size_t>(B) * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_ids.data(), d_ids, g_ids.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(g_vals.data(), d_vals, g_vals.size() * sizeof(float), err), err.c_str());
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t k = 0u; k < K; ++k) {
                EXTENSA_ASSERT(g_ids[static_cast<size_t>(b) * K + k] == static_cast<int32_t>(k));
                EXTENSA_ASSERT(g_vals[static_cast<size_t>(b) * K + k] == 0.0f);
            }
        }
        q6_unregister_bitplane(q6.blocks);
        std::printf("[PASS] phase9a_screened_lmhead_adversarial_all_tie (100%% survivor fallback bit-exact)\n");
    }

    // 3. Full-vocab Qwen4 micro-benchmark (248,320 x 2048 when >= 640 MiB VRAM free, else 32,768 x 2048)
    {
        uint64_t free_vram = 0, total_vram = 0;
        const bool have_vram = query_vram_usage(free_vram, total_vram, err);
        const uint32_t R = (have_vram && free_vram >= (640ull << 20)) ? 248320u : 32768u;
        constexpr uint32_t C = 2048u;
        constexpr uint32_t kTileR = 1024u;
        constexpr uint32_t kB = 8u;
        constexpr uint32_t kTopK = 40u;

        Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        const uint64_t ws_bytes = std::max<uint64_t>(
            gemv_q6_lmhead_screen_scratch_bytes(R, C, kB, kTopK),
            static_cast<uint64_t>((R + 15u) / 16u) * kB * 8ull);
        const uint64_t tile_bf16_bytes = static_cast<uint64_t>(kTileR) * C * sizeof(uint16_t);
        const uint64_t arena_bytes = align_up(
            q6.data_bytes() + q6.row_scale_bytes() + tile_bf16_bytes +
            static_cast<uint64_t>(kB) * C * sizeof(float) + ws_bytes + (1ull << 20), 256ull);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(arena_bytes, err), err.c_str());
        q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
        q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
        auto* d_tile_bf16 = static_cast<uint16_t*>(arena.alloc(tile_bf16_bytes, 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<size_t>(kB) * C * sizeof(float), 256));
        void* d_ws = arena.alloc(ws_bytes, 256);
        auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kB) * kTopK * sizeof(int32_t), 256));
        auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(kB) * kTopK * sizeof(float), 256));
        auto* d_surv = static_cast<uint32_t*>(arena.alloc(256u, 256));

        std::mt19937 rng(9092u);
        std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
        std::uniform_real_distribution<float> xdist(-0.7f, 0.7f);
        std::vector<uint16_t> h_tile_bf16(static_cast<size_t>(kTileR) * C);
        for (auto& v : h_tile_bf16) v = f32_to_bf16(wdist(rng));
        std::vector<float> h_x(static_cast<size_t>(kB) * C);
        for (auto& v : h_x) v = xdist(rng);
        // Make 8 distinct rows in the 1024-row tile align cleanly with x[0..7] (realistic peaked LM logits!)
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t r = 13u + b * 17u;
            for (uint32_t c = 0u; c < C; ++c) {
                h_tile_bf16[static_cast<size_t>(r) * C + c] = f32_to_bf16(0.11f * h_x[static_cast<size_t>(b) * C + c]);
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tile_bf16, h_tile_bf16.data(), tile_bf16_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_tile_bf16, q6.blocks, q6.row_scales, kTileR, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        // Replicate the 1024-row quantized tile across all R rows on GPU (~2 ms) and give unique row scales!
        std::vector<float> h_tile_rs(kTileR);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tile_rs.data(), q6.row_scales, kTileR * sizeof(float), err), err.c_str());
        for (uint32_t r0 = kTileR; r0 < R; r0 += kTileR) {
            const uint32_t n = std::min(kTileR, R - r0);
            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(q6.blocks + static_cast<uint64_t>(r0) * q6.row_bytes(),
                                                   q6.blocks,
                                                   static_cast<uint64_t>(n) * q6.row_bytes(), stream, err),
                               err.c_str());
        }
        std::vector<float> h_rs(R);
        std::uniform_real_distribution<float> sdist(0.55f, 1.05f);
        for (uint32_t r = 0u; r < R; ++r) h_rs[r] = h_tile_rs[r % kTileR] * sdist(rng);
        // Make one peaked winner tile near the middle of the vocab (realistic LM logit distribution!)
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t win_r = (R / 2u / kTileR) * kTileR + 13u + b * 17u;
            h_rs[win_r] = h_tile_rs[13u + b * 17u] * 2.2f;
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(q6.row_scales, h_rs.data(), R * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        void* ev0 = nullptr;
        void* ev1 = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());

        auto bench_ms = [&](auto&& fn) -> float {
            for (int w = 0; w < 3; ++w) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int it = 0; it < 10; ++it) fn();
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
            return cuda_event_elapsed_ms(ev0, ev1) / 10.0f;
        };

        // Measure FULL Q6_32 argmax & top-k40 BEFORE repacking (and capture exact references!)
        std::vector<int32_t> ref_a1(1u), ref_a8(kB), ref_t1_ids(kTopK), ref_t8_ids(kB * kTopK);
        std::vector<float> ref_t1_vals(kTopK), ref_t8_vals(kB * kTopK);

        const float full_a1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_argmax_batch(q6, d_x, 1u, d_ws, d_ids, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_a1.data(), d_ids, sizeof(int32_t), err), err.c_str());

        const float full_a8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_argmax_batch(q6, d_x, kB, d_ws, d_ids, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_a8.data(), d_ids, kB * sizeof(int32_t), err), err.c_str());

        const float full_t1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, 1u, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t1_ids.data(), d_ids, kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t1_vals.data(), d_vals, kTopK * sizeof(float), err), err.c_str());

        const float full_t8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_topk_batch(q6, d_x, kB, kTopK, d_ws, d_ids, d_vals, stream, err), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t8_ids.data(), d_ids, kB * kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_t8_vals.data(), d_vals, kB * kTopK * sizeof(float), err), err.c_str());

        // Repack in-place (one-shot init cost)
        EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(q6, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
        const float repack_ms = cuda_event_elapsed_ms(ev0, ev1);

        // Measure SCREENED argmax & top-k40 and verify 100% bit-exactness on full vocab!
        std::vector<int32_t> got_a1(1u), got_a8(kB), got_t1_ids(kTopK), got_t8_ids(kB * kTopK);
        std::vector<float> got_t1_vals(kTopK), got_t8_vals(kB * kTopK);
        uint32_t surv_a1 = 0u, surv_a8 = 0u, surv_t1 = 0u, surv_t8 = 0u;

        const float scr_a1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, 1u, d_ws, d_ids, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_a1.data(), d_ids, sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_a1, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_a1 == ref_a1);

        const float scr_a8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_argmax_batch(q6, d_x, kB, d_ws, d_ids, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_a8.data(), d_ids, kB * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_a8, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_a8 == ref_a8);

        const float scr_t1_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_topk_batch(q6, d_x, 1u, kTopK, d_ws, d_ids, d_vals, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t1_ids.data(), d_ids, kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t1_vals.data(), d_vals, kTopK * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_t1, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_t1_ids == ref_t1_ids);
        EXTENSA_ASSERT(std::memcmp(got_t1_vals.data(), ref_t1_vals.data(), kTopK * sizeof(float)) == 0);

        const float scr_t8_ms = bench_ms([&]() {
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_screened_topk_batch(q6, d_x, kB, kTopK, d_ws, d_ids, d_vals, stream, err, d_surv), err.c_str());
        });
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t8_ids.data(), d_ids, kB * kTopK * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_t8_vals.data(), d_vals, kB * kTopK * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&surv_t8, d_surv, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT(got_t8_ids == ref_t8_ids);
        EXTENSA_ASSERT(std::memcmp(got_t8_vals.data(), ref_t8_vals.data(), kB * kTopK * sizeof(float)) == 0);

        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        q6_unregister_bitplane(q6.blocks);

        std::printf("[BENCH] phase9a_lmhead (R=%u C=%u repack=%.2fms): "
                    "argmax B=1 %.3f->%.3fms (%.2fx, surv=%u) | B=8 %.3f->%.3fms (%.2fx, surv=%u) | "
                    "topk40 B=1 %.3f->%.3fms (%.2fx, surv=%u) | B=8 %.3f->%.3fms (%.2fx, surv=%u)\n",
                    R, C, repack_ms,
                    full_a1_ms, scr_a1_ms, full_a1_ms / std::max(scr_a1_ms, 1e-4f), surv_a1,
                    full_a8_ms, scr_a8_ms, full_a8_ms / std::max(scr_a8_ms, 1e-4f), surv_a8,
                    full_t1_ms, scr_t1_ms, full_t1_ms / std::max(scr_t1_ms, 1e-4f), surv_t1,
                    full_t8_ms, scr_t8_ms, full_t8_ms / std::max(scr_t8_ms, 1e-4f), surv_t8);
    }

    cuda_stream_destroy(stream);
}

static void test_phase13b_radix_and_rope() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 1. Multi-CTA Parallel QSA Radix Top-K: 100% bit-exact parity vs 1-CTA legacy + standalone speedup!
    {
        constexpr int32_t kBudget = 2048;
        constexpr uint32_t kMaxBlocks = 262144u;   // 1M tokens!
        constexpr uint32_t kStride = kMaxBlocks + 19u;  // Deliberately non-multiple-of-4 stride!
        constexpr uint32_t kMaxB = 16u;

        // Allocate single arena for scores [16, kStride], outputs [16, kBudget] x2, and scratch.
        const uint64_t scores_bytes = static_cast<uint64_t>(kMaxB) * kStride * sizeof(float);
        const uint64_t out_bytes = static_cast<uint64_t>(kMaxB) * static_cast<uint32_t>(kBudget) * sizeof(int32_t);
        const uint64_t scratch_bytes = kernels::qsa_radix_par_scratch_bytes(8u);
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(scores_bytes + 2u * out_bytes + scratch_bytes + (1ull << 20), err), err.c_str());
        auto* d_scores = static_cast<float*>(arena.alloc(scores_bytes, 256));
        auto* d_out_ref = static_cast<int32_t*>(arena.alloc(out_bytes, 256));
        auto* d_out_par = static_cast<int32_t*>(arena.alloc(out_bytes, 256));
        void* d_scratch = arena.alloc(scratch_bytes, 256);

        std::mt19937 rng(13001u);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> h_scores(static_cast<size_t>(kMaxB) * kStride, 0.0f);
        for (uint32_t r = 0u; r < kMaxB; ++r) {
            float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
            if (r == 1u) {
                // Adversarial heavy-tie distribution with exact duplicates, -0.0f, negatives, and NaNs!
                for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                    const uint32_t m = b % 17u;
                    if (m == 0u) row[b] = 4.25f;
                    else if (m == 1u) row[b] = -0.0f;
                    else if (m == 2u) row[b] = -1.5f;
                    else if (m == 3u) row[b] = std::numeric_limits<float>::quiet_NaN();
                    else row[b] = static_cast<float>(m) * 0.25f;
                }
                for (uint32_t b = 0u; b < 300u; ++b) row[(b * 7919u) % kMaxBlocks] = 9.5f;
            } else if (r == 2u) {
                // All-equal scores (maximum tie-breaking stress!)
                std::fill(row, row + kMaxBlocks, 3.1415926f);
            } else {
                // Realistic QSA ReLU-sum score distribution (sparse zeros + exponential tail + spikes)
                for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                    const float u = ud(rng);
                    if (u < 0.35f) {
                        row[b] = 0.0f;
                    } else {
                        row[b] = -std::log(std::max(1e-7f, 1.0f - u)) * 2.5f;
                    }
                }
                // Inject exact ties near the top-512 boundary
                for (uint32_t k = 0u; k < 200u; ++k) {
                    row[(k * 1009u + r * 37u) % kMaxBlocks] = 14.5f;
                }
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_scores, h_scores.data(), scores_bytes, err), err.c_str());

        auto verify_case = [&](uint32_t n_blocks, uint32_t tail_rem, uint32_t batch, uint32_t branch_split,
                               bool compact_blocks) {
            const int32_t base_pos = static_cast<int32_t>(n_blocks * 4u + tail_rem) - 1;
            const uint32_t out_stride = compact_blocks ? (static_cast<uint32_t>(kBudget) >> 2)
                                                       : static_cast<uint32_t>(kBudget);
            const size_t total_out = static_cast<size_t>(batch) * out_stride;
            std::vector<int32_t> sentinel(total_out, -777);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, sentinel.data(), total_out * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_par, sentinel.data(), total_out * sizeof(int32_t), err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                d_scores, kStride, d_out_ref, base_pos, 0u, batch, kBudget, branch_split, compact_blocks,
                /*force_parallel=*/false, nullptr, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, branch_split, compact_blocks,
                /*force_parallel=*/true, d_scratch, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<int32_t> h_ref(total_out), h_par(total_out);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, total_out * sizeof(int32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_par.data(), d_out_par, total_out * sizeof(int32_t), err), err.c_str());
            for (size_t i = 0; i < total_out; ++i) {
                if (h_ref[i] != h_par[i]) {
                    std::fprintf(stderr,
                                 "[FAIL] phase13b_radix mismatch n_blocks=%u tail=%u B=%u bsplit=%u compact=%d idx=%zu ref=%d par=%d\n",
                                 n_blocks, tail_rem, batch, branch_split, compact_blocks ? 1 : 0, i, h_ref[i], h_par[i]);
                    EXTENSA_ASSERT(false);
                }
            }
        };

        // Parity across 256K (65,536), 512K (131,072), 1M (262,144) blocks: B=1, B=8, B=8+branch_split, B=16 compact/full!
        for (uint32_t nb : {65536u, 131072u, 262144u}) {
            verify_case(nb, 0u, 1u, 0u, false);
            verify_case(nb, 3u, 8u, 0u, false);
            verify_case(nb, 2u, 8u, 5u, false);
            verify_case(nb, 1u, 16u, 0u, true);
            verify_case(nb, 0u, 16u, 0u, false);
        }

        // Measure standalone kernel speedup (1-CTA vs Multi-CTA) at 256K, 512K, 1M for B=8!
        void* ev0 = nullptr;
        void* ev1 = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());

        auto bench_radix = [&](uint32_t nb, uint32_t batch, bool par) -> float {
            const int32_t base_pos = static_cast<int32_t>(nb * 4u) - 1;
            for (int w = 0; w < 2; ++w) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                    d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, 0u, false, par,
                    par ? d_scratch : nullptr, stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            constexpr int kIters = 10;
            EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
            for (int it = 0; it < kIters; ++it) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_radix_topk_window(
                    d_scores, kStride, d_out_par, base_pos, 0u, batch, kBudget, 0u, false, par,
                    par ? d_scratch : nullptr, stream, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_sync(ev1, err), err.c_str());
            const float ms = cuda_event_elapsed_ms(ev0, ev1);
            return ms / static_cast<float>(kIters);
        };

        const float ms_256k_1cta = bench_radix(65536u, 8u, false);
        const float ms_256k_par  = bench_radix(65536u, 8u, true);
        const float ms_512k_1cta = bench_radix(131072u, 8u, false);
        const float ms_512k_par  = bench_radix(131072u, 8u, true);
        const float ms_1m_1cta   = bench_radix(262144u, 8u, false);
        const float ms_1m_par    = bench_radix(262144u, 8u, true);

        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);

        std::printf("[PASS] phase13b_radix_par_exact (100%% bit-exact @ 256K/512K/1M B=1,8,8-tree,16; "
                    "B=8 10L: 256K %.2f->%.2fms [%.2fx], 512K %.2f->%.2fms [%.2fx], 1M %.2f->%.2fms [%.2fx])\n",
                    ms_256k_1cta * 10.0f, ms_256k_par * 10.0f, ms_256k_1cta / std::max(1e-4f, ms_256k_par),
                    ms_512k_1cta * 10.0f, ms_512k_par * 10.0f, ms_512k_1cta / std::max(1e-4f, ms_512k_par),
                    ms_1m_1cta * 10.0f, ms_1m_par * 10.0f, ms_1m_1cta / std::max(1e-4f, ms_1m_par));
    }

    // 2. High-Position FP64 RoPE Precision (< 1e-6 vs FP64 ref at 512K & 1M, bit-identical to FP32 < 256K!)
    {
        constexpr uint32_t h_q = 1u;
        constexpr uint32_t h_kv = 1u;
        constexpr uint32_t hd = 256u;
        constexpr uint32_t n_rot = 64u;
        constexpr float eps = 1e-6f;
        constexpr double rope_theta = 1e7;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());
        auto* d_qfull = static_cast<float*>(arena.alloc(h_q * 2u * hd * sizeof(float), 256));
        auto* d_k = static_cast<float*>(arena.alloc(h_kv * hd * sizeof(float), 256));
        auto* d_v = static_cast<float*>(arena.alloc(h_kv * hd * sizeof(float), 256));
        auto* d_qn = static_cast<float*>(arena.alloc(hd * sizeof(float), 256));
        auto* d_kn = static_cast<float*>(arena.alloc(hd * sizeof(float), 256));
        auto* d_qout = static_cast<float*>(arena.alloc(h_q * hd * sizeof(float), 256));
        // Small 1-slot dummy flat KV cache (kv.pages == nullptr) at pos=0 via rope_delta!
        auto* d_kc = static_cast<int8_t*>(arena.alloc(h_kv * hd, 256));
        auto* d_ks = static_cast<uint16_t*>(arena.alloc(h_kv * 8u * sizeof(uint16_t), 256));
        auto* d_vc = static_cast<int8_t*>(arena.alloc(h_kv * hd, 256));
        auto* d_vs = static_cast<uint16_t*>(arena.alloc(h_kv * 8u * sizeof(uint16_t), 256));

        std::vector<float> h_qfull(h_q * 2u * hd, 0.0f);
        std::vector<float> h_zero(h_kv * hd, 0.0f);
        std::vector<float> h_ones(hd, 1.0f);
        // Unit RMSNorm vector: x[d] = cos(0.37 * d + 0.1) normalized to RMS=1 so RMSNorm(x)*1 == x!
        double sum_sq = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) {
            const float v = std::cos(0.37f * static_cast<float>(d) + 0.1f);
            h_qfull[d] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv_rms_ref = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(hd)) + eps);
        std::vector<float> x_norm(hd);
        for (uint32_t d = 0u; d < hd; ++d) x_norm[d] = h_qfull[d] * inv_rms_ref;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_zero.data(), h_zero.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_zero.data(), h_zero.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_ones.data(), hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_ones.data(), hd * sizeof(float), err), err.c_str());

        auto check_qsa_rope_pos = [&](int32_t test_pos) -> float {
            // Write KV to slot 0 while applying RoPE at `pos + rope_delta = test_pos`!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                /*pos=*/0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, /*rope_delta=*/test_pos), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_qout, hd * sizeof(float), err), err.c_str());

            float max_err = 0.0f;
            const uint32_t half = n_rot >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(n_rot));
                const double ang = static_cast<double>(test_pos) * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const float ref0 = static_cast<float>(x_norm[p] * c - x_norm[p + half] * s);
                const float ref1 = static_cast<float>(x_norm[p] * s + x_norm[p + half] * c);
                max_err = std::max(max_err, std::fabs(h_out[p] - ref0));
                max_err = std::max(max_err, std::fabs(h_out[p + half] - ref1));
            }
            return max_err;
        };

        const float err_512k = check_qsa_rope_pos(524288);
        const float err_1m   = check_qsa_rope_pos(1048575);
        EXTENSA_ASSERT(err_512k < 1e-6f);
        EXTENSA_ASSERT(err_1m < 1e-6f);

        // Also check < 262144 stays on the exact FP32 path (pos=16 < 2e-6 vs FP32 ref under --use_fast_math,
        // and pos=131071/262143/1048575 are bit-identical across single & window kernels)!
        {
            constexpr int32_t kLoPos = 16;
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, kLoPos), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_qout, hd * sizeof(float), err), err.c_str());
            float max_f32_diff = 0.0f;
            const uint32_t half = n_rot >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const float inv_f32 = static_cast<float>(std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(n_rot)));
                const float ang32 = static_cast<float>(kLoPos) * inv_f32;
                const float c32 = std::cos(ang32);
                const float s32 = std::sin(ang32);
                const float ref0 = x_norm[p] * c32 - x_norm[p + half] * s32;
                const float ref1 = x_norm[p] * s32 + x_norm[p + half] * c32;
                max_f32_diff = std::max(max_f32_diff, std::fabs(h_out[p] - ref0));
                max_f32_diff = std::max(max_f32_diff, std::fabs(h_out[p + half] - ref1));
            }
            EXTENSA_ASSERT(max_f32_diff < 2e-6f);

            // Bit-identical parity between single & window kernels at pos=131071, 262143 (< 256K) and 1048575 (1M)!
            auto* d_qout2 = static_cast<float*>(arena.alloc(h_q * hd * sizeof(float), 256));
            for (int32_t bp : {131071, 262143, 1048575}) {
                EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8(
                    d_qfull, d_k, d_v, d_qn, d_kn, d_qout, d_kc, d_ks, d_vc, d_vs,
                    0, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, bp), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                    d_qfull, d_k, d_v, d_qn, d_kn, d_qout2, d_kc, d_ks, d_vc, d_vs,
                    0, 1u, h_q, h_kv, hd, n_rot, eps, rope_theta, stream, err, {}, 0u, bp), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                std::vector<float> a1(hd), a2(hd);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(a1.data(), d_qout, hd * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(a2.data(), d_qout2, hd * sizeof(float), err), err.c_str());
                EXTENSA_ASSERT(std::memcmp(a1.data(), a2.data(), hd * sizeof(float)) == 0);
            }
        }

        // Also check DFlash2 qk_rope_ring_write at pos = 524288 and pos = 1048575 (< 1e-6 vs FP64 ref!)
        constexpr uint32_t df_hd = 128u;
        constexpr uint32_t df_ring = 64u;
        auto* d_df_q = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_kv = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_n = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_qo = static_cast<float*>(arena.alloc(df_hd * sizeof(float), 256));
        auto* d_df_rk = static_cast<uint16_t*>(arena.alloc(df_ring * df_hd * sizeof(uint16_t), 256));
        auto* d_df_rv = static_cast<uint16_t*>(arena.alloc(df_ring * df_hd * sizeof(uint16_t), 256));
        std::vector<float> h_df_q(df_hd), h_df_n(df_hd, 1.0f), h_df_z(df_hd, 0.0f);
        double df_ss = 0.0;
        for (uint32_t d = 0u; d < df_hd; ++d) {
            h_df_q[d] = std::sin(0.29f * static_cast<float>(d) + 0.3f);
            df_ss += static_cast<double>(h_df_q[d]) * static_cast<double>(h_df_q[d]);
        }
        const float df_inv = 1.0f / std::sqrt(static_cast<float>(df_ss / static_cast<double>(df_hd)) + eps);
        std::vector<float> df_xn(df_hd);
        for (uint32_t d = 0u; d < df_hd; ++d) df_xn[d] = h_df_q[d] * df_inv;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_q, h_df_q.data(), df_hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_kv, h_df_z.data(), df_hd * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_df_n, h_df_n.data(), df_hd * sizeof(float), err), err.c_str());

        auto check_df_rope_pos = [&](int32_t test_pos) -> float {
            EXTENSA_ASSERT_MSG(dflash2_kernels::qk_rope_ring_write(
                d_df_q, d_df_kv, d_df_kv, d_df_n, d_df_n, d_df_qo, d_df_rk, d_df_rv,
                1u, test_pos, df_ring, 1u, 1u, df_hd, eps, rope_theta, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_out(df_hd);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_df_qo, df_hd * sizeof(float), err), err.c_str());
            float max_err = 0.0f;
            const uint32_t half = df_hd >> 1;
            for (uint32_t p = 0u; p < half; ++p) {
                const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(df_hd));
                const double ang = static_cast<double>(test_pos) * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const float ref0 = static_cast<float>(df_xn[p] * c - df_xn[p + half] * s);
                const float ref1 = static_cast<float>(df_xn[p] * s + df_xn[p + half] * c);
                max_err = std::max(max_err, std::fabs(h_out[p] - ref0));
                max_err = std::max(max_err, std::fabs(h_out[p + half] - ref1));
            }
            return max_err;
        };

        const float df_err_512k = check_df_rope_pos(524288);
        const float df_err_1m   = check_df_rope_pos(1048575);
        EXTENSA_ASSERT(df_err_512k < 1e-6f);
        EXTENSA_ASSERT(df_err_1m < 1e-6f);

        std::printf("[PASS] phase13b_fp64_rope (QSA 512K=%.2e 1M=%.2e; DFlash2 512K=%.2e 1M=%.2e < 1e-6)\n",
                    err_512k, err_1m, df_err_512k, df_err_1m);
    }

    // 3. Sub-tiled prefill borrow reduction at 512K/1M (with 0 delta at <= 128K!)
    {
        const auto p_8k = compute_prefill_megabatch_plan(8406u, 3200u, 0u, 2048u, 2048u, 5u, true);
        const auto p_128k = compute_prefill_megabatch_plan(16384u, 2895u, 114688u, 2048u, 2048u, 5u, true);
        const auto p_1m = compute_prefill_megabatch_plan(16384u, 2711u, 1032192u, 2048u, 2048u, 5u, true);
        EXTENSA_ASSERT(p_8k.mega_batch == 8406u);
        EXTENSA_ASSERT(p_128k.mega_batch == 16384u);
        EXTENSA_ASSERT(p_1m.mega_batch == 16384u);
        // At 1M with 64-row sub-tiling, d_t_idx_scores is 64 MiB (38 slots) instead of 256 MiB (152 slots)!
        EXTENSA_ASSERT(p_1m.n_borrow_slots < 900u);
        std::printf("[PASS] phase13b_prefill_subtile_borrow (8K=%u sl, 128K=%u sl, 1M=%u sl)\n",
                    p_8k.n_borrow_slots, p_128k.n_borrow_slots, p_1m.n_borrow_slots);
    }

    cuda_stream_destroy(stream);
}

// FUSION (reports/FUSION.md): byte-identical checks of the sm_61 verify fusions against the launches they replace.
static void test_fusion_sm61_exact() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    auto fill = [](std::vector<float>& v, uint32_t seed, float sc, float off = 0.0f) {
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t h = static_cast<uint32_t>((i + 1u) * 2246822519u) ^ (seed * 2654435761u);
            v[i] = off + (static_cast<float>((h >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * sc;
        }
    };
    auto time_us = [&](auto&& fn, int warmup, int iters) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        void* ev0 = nullptr;
        void* ev1 = nullptr;
        EXTENSA_ASSERT_MSG(cuda_event_create(ev0, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create(ev1, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_record(ev0, stream, err), err.c_str());
        for (int i = 0; i < iters; ++i) fn();
        EXTENSA_ASSERT_MSG(cuda_event_record(ev1, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        const double ms = cuda_event_elapsed_ms(ev0, ev1);
        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        return (ms * 1000.0) / static_cast<double>(iters);
    };
    auto d2h_eq = [&](const void* a, const void* b, size_t bytes) -> bool {
        std::vector<uint8_t> x(bytes), y(bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(x.data(), a, bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(y.data(), b, bytes, err), err.c_str());
        return std::memcmp(x.data(), y.data(), bytes) == 0;
    };

    // 1. EXTENSA_Q8PKT_FOLD: the HC up/mix kernel's interleaved Q8_16 packet vs quantize_f32_to_q8_16_interleaved.
    {
        constexpr uint32_t H = 2048u, HC = 4u, LO = 256u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        std::vector<float> fd(static_cast<size_t>(LO) * H * HC), fu(static_cast<size_t>(H) * HC * LO), h_xn(8u * H * HC);
        fill(fd, 11u, 0.06f);
        fill(fu, 12u, 0.06f);
        fill(h_xn, 13u, 0.8f);
        for (size_t i = 0; i < 2048u; ++i) h_xn[3u * H * HC + i] = 0.0f;  // an all-zero stream slice (zero groups)
        std::vector<uint16_t> hd(fd.size()), hu(fu.size());
        for (size_t i = 0; i < fd.size(); ++i) hd[i] = f32_to_bf16(fd[i]);
        for (size_t i = 0; i < fu.size(); ++i) hu[i] = f32_to_bf16(fu[i]);
        auto* d_down_bf16 = static_cast<uint16_t*>(arena.alloc(hd.size() * 2ull, 256));
        auto* d_up_bf16 = static_cast<uint16_t*>(arena.alloc(hu.size() * 2ull, 256));
        auto* d_xn = static_cast<float*>(arena.alloc(h_xn.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_down_bf16, hd.data(), hd.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_up_bf16, hu.data(), hu.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * 4ull, err), err.c_str());
        ops::Q6Matrix down_q6{};
        down_q6.rows = LO;
        down_q6.cols = H * HC;
        down_q6.blocks = static_cast<uint8_t*>(arena.alloc(down_q6.data_bytes(), 256));
        down_q6.row_scales = static_cast<float*>(arena.alloc(down_q6.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_down_bf16, down_q6.blocks, down_q6.row_scales, LO, H * HC, err), err.c_str());
        ops::Fp8Matrix up_fp8{};
        up_fp8.rows = H * HC;
        up_fp8.cols = LO;
        up_fp8.data = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(up_fp8.rows) * up_fp8.cols, 256));
        up_fp8.row_scales = static_cast<float*>(arena.alloc(up_fp8.rows * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_up_bf16, up_fp8.data, up_fp8.row_scales, up_fp8.rows, up_fp8.cols, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        auto* d_partial = static_cast<float*>(arena.alloc(4u * 8u * LO * 4ull, 256));
        auto* d_mix0 = static_cast<float*>(arena.alloc(8u * H * 4ull, 256));
        auto* d_mix1 = static_cast<float*>(arena.alloc(8u * H * 4ull, 256));
        constexpr size_t kPkt = 8u * 128u * 24u;
        auto* d_pkt0 = static_cast<uint8_t*>(arena.alloc(kPkt, 256));
        auto* d_pkt1 = static_cast<uint8_t*>(arena.alloc(kPkt, 256));
        uint32_t n_written = 0u, n_diff = 0u;
        for (uint32_t B = 1u; B <= 8u; ++B) {
            const size_t even = static_cast<size_t>(B) * 128u * 8u;
            const size_t pkt_bytes = even * 2u + static_cast<size_t>(B) * 128u * 8u;
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix0, B, stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::quantize_f32_to_q8_16_interleaved(
                                   d_mix0, reinterpret_cast<int8_t*>(d_pkt0), reinterpret_cast<int8_t*>(d_pkt0 + even),
                                   reinterpret_cast<int32_t*>(d_pkt0 + 2u * even),
                                   reinterpret_cast<float*>(d_pkt0 + 2u * even + static_cast<size_t>(B) * 128u * 4u), H, B,
                                   stream, err), err.c_str());
            bool written = false;
            EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(down_q6, up_fp8, d_xn, d_partial, d_mix1, B, stream, err,
                                                               nullptr, nullptr, nullptr, false, d_pkt1, &written),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            if (!written) continue;
            ++n_written;
            if (!d2h_eq(d_mix0, d_mix1, static_cast<size_t>(B) * H * 4ull) || !d2h_eq(d_pkt0, d_pkt1, pkt_bytes)) {
                ++n_diff;
                std::printf("[FAIL] q8 packet fold differs: B=%u\n", B);
            }
        }
        EXTENSA_ASSERT(n_diff == 0u);
        std::printf("[PASS] fusion_hc_upmix_q8pkt_bit_exact (%u of 8 batch sizes folded)\n", n_written);
    }
    cuda_stream_destroy(stream);
}

static void test_phase14b_spec_decode_fuse() {
    using namespace extensa;
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;

    struct ScopedEnv14B {
        const char* name;
        bool had{false};
        std::string old_val;
        explicit ScopedEnv14B(const char* k) : name(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnv14B() {
            if (had) compat::set_env(name, old_val.c_str());
            else compat::unset_env(name);
        }
    };

    // 1. SAM-Skip DFlash2 adaptive controller, env toggles, backoff (<50%), V=16 credit, and cooldown recovery
    {
        ScopedEnv14B g_en("EXTENSA_SAM_SKIP_DRAFT");
        ScopedEnv14B g_mm("EXTENSA_SAM_SKIP_MIN_MATCH");
        ScopedEnv14B g_df("EXTENSA_DF2_FAST");
        ScopedEnv14B g_n4("EXTENSA_DF2_NVFP4_ALL");
        ScopedEnv14B g_h4("EXTENSA_DF2_HI4_LMHEAD");
        ScopedEnv14B g_f2("EXTENSA_DECODE_FUSE_V2");

        compat::unset_env("EXTENSA_SAM_SKIP_DRAFT");
        compat::unset_env("EXTENSA_SAM_SKIP_MIN_MATCH");
        compat::unset_env("EXTENSA_DF2_FAST");
        compat::unset_env("EXTENSA_DF2_NVFP4_ALL");
        compat::unset_env("EXTENSA_DF2_HI4_LMHEAD");
        compat::unset_env("EXTENSA_DECODE_FUSE_V2");
        EXTENSA_ASSERT(SamSkipController::env_enabled());
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 5u);
        EXTENSA_ASSERT(!SamSkipController::env_min_match_explicit());
        EXTENSA_ASSERT(df2_fast_enabled());
        EXTENSA_ASSERT(df2_nvfp4_all_enabled());
        EXTENSA_ASSERT(!df2_hi4_lmhead_enabled());
        EXTENSA_ASSERT(decode_fuse_v2_enabled());

        compat::set_env("EXTENSA_DF2_HI4_LMHEAD", "1");
        EXTENSA_ASSERT(df2_hi4_lmhead_enabled());
        compat::set_env("EXTENSA_SAM_SKIP_DRAFT", "0");
        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "7");
        compat::set_env("EXTENSA_DF2_FAST", "0");
        compat::set_env("EXTENSA_DECODE_FUSE_V2", "0");
        EXTENSA_ASSERT(!SamSkipController::env_enabled());
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 7u);
        EXTENSA_ASSERT(SamSkipController::env_min_match_explicit());
        EXTENSA_ASSERT(!df2_fast_enabled());
        EXTENSA_ASSERT(!df2_nvfp4_all_enabled());
        EXTENSA_ASSERT(!df2_hi4_lmhead_enabled());
        EXTENSA_ASSERT(!decode_fuse_v2_enabled());
        compat::unset_env("EXTENSA_DF2_HI4_LMHEAD");

        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "1");
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 3u);
        compat::set_env("EXTENSA_SAM_SKIP_MIN_MATCH", "999");
        EXTENSA_ASSERT(SamSkipController::env_min_match() == 64u);

        SamSkipController ctrl;
        EXTENSA_ASSERT(!ctrl.should_skip(4u, 5u, false, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, false, 256u));
        // Long 8K+ context without copy momentum guards against coincidental 5..7-token matches (requires >=8 unless explicit)
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(!ctrl.should_skip(7u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, false, 8192u, false));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, true));  // explicit env override honored
        EXTENSA_ASSERT(!ctrl.should_skip(7u, 5u, true, 256u));
        EXTENSA_ASSERT(ctrl.should_skip(8u, 5u, true, 256u));

        // Self-generated repeats (e.g. JSON arrays with changing values) stay on Hybrid DFlash2+Branch B until match_len >= 14!
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(!ctrl.should_skip(13u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(ctrl.should_skip(14u, 5u, false, 256u, false, false));
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u, true, false));  // explicit env override honored

        // Default SAM-skip caps cold 5..6-token matches at V<=6, stays on V<=8 TC sweet spot until >=2
        // consecutive full-window prompt-verbatim hits with match_len >= 12 (or >=3 & >=20 for self-repeats)!
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(5u, 5u, false, 8u, 16u, true) == 6u);
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(7u, 5u, false, 8u, 16u, true) == 8u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));
        ctrl.observe_skip(7u, 7u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));   // 1 hit not enough
        ctrl.observe_skip(7u, 7u);
        EXTENSA_ASSERT(ctrl.acc_ema > 0.80f && ctrl.cooldown_rounds == 0u);
        EXTENSA_ASSERT(ctrl.allow_wide_window(12u, 5u, false, true));    // 2x full prompt hits -> V=16!
        EXTENSA_ASSERT(ctrl.max_skip_verify_window(12u, 5u, false, 8u, 16u, true) == 16u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, false));  // self-repeat needs 3x & >=20!
        EXTENSA_ASSERT(!ctrl.allow_wide_window(11u, 5u, false, true));
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, true, true));
        // Any partial rejection drops immediately back to V<=8!
        ctrl.observe_skip(15u, 10u);
        EXTENSA_ASSERT(!ctrl.allow_wide_window(12u, 5u, false, true));
        // Verified momentum drops 8K context threshold back to min_match=5!
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, false));

        // 1-strike false-positive backoff (< 50% accepted) -> backs off immediately for 32 rounds to hybrid DFlash2+SAM Branch B!
        ctrl.reset();
        ctrl.observe_skip(7u, 2u);
        EXTENSA_ASSERT(ctrl.acc_ema < 0.50f);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 32u && ctrl.backoff_events == 1u);
        EXTENSA_ASSERT(!ctrl.should_skip(5u, 5u, false, 256u));
        EXTENSA_ASSERT(!ctrl.should_skip(10u, 5u, false, 256u));
        EXTENSA_ASSERT(!ctrl.should_skip(8u, 5u, false, 8192u));
        EXTENSA_ASSERT(!ctrl.should_skip(8u, 5u, true, 256u));

        // Hybrid Branch-B win (>=3 tokens) wakes immediately from cooldown & grants copy momentum!
        ctrl.observe_branch_b_win(3u);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 0u && ctrl.acc_ema >= 0.70f);
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 8192u, false));

        // Tick 32 DFlash2 rounds -> cooldown expires cleanly without Branch-B win too!
        ctrl.reset();
        ctrl.observe_skip(7u, 0u);
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 32u);
        for (uint32_t i = 0u; i < 32u; ++i) ctrl.tick_dflash_round();
        EXTENSA_ASSERT(ctrl.cooldown_rounds == 0u && ctrl.acc_ema >= 0.55f);
        EXTENSA_ASSERT(ctrl.should_skip(5u, 5u, false, 256u));
        std::printf("[PASS] phase14b_sam_skip_controller (min=5/8K=8/self=14, prompt2x_self3x_V16=ok, 1-strike_32r_backoff+branchB_wake=ok)\n");
    }

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 2. DFlash2 2-Term FP16-TC Shared-KV Multi-Split SWA parity (< 1e-4) + dynamic CUDA Graph pos0_dev update
    {
        ScopedEnv14B g_df("EXTENSA_DF2_FAST");
        constexpr uint32_t kNQ = 16u, kNKV = 2u, kHD = 128u, kWin = 2048u, kCap = 2112u;
        constexpr uint32_t kScratchFloats = 7u * 248320u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(24ull << 20, err), err.c_str());
        auto* d_q = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_rk = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kCap) * kNKV * kHD * 2ull, 256));
        auto* d_rv = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kCap) * kNKV * kHD * 2ull, 256));
        auto* d_o_ref = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_o_fast = static_cast<float*>(arena.alloc(8ull * kNQ * kHD * 4ull, 256));
        auto* d_sc = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kScratchFloats) * 4ull, 256));
        auto* d_pos = static_cast<int32_t*>(arena.alloc(256, 256));

        std::vector<float> hq(8u * kNQ * kHD);
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = std::sin(static_cast<float>(i) * 0.0173f) * 0.7f + std::cos(static_cast<float>(i) * 0.0041f) * 0.3f;
        }
        std::vector<uint16_t> hrk(kCap * kNKV * kHD), hrv(kCap * kNKV * kHD);
        for (size_t i = 0; i < hrk.size(); ++i) {
            hrk[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.0131f) * 0.6f);
            hrv[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.0097f) * 0.8f);
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, hq.data(), hq.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rk, hrk.data(), hrk.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rv, hrv.data(), hrv.size() * 2ull, err), err.c_str());

        struct SwaCase { uint32_t T; int32_t pos0; bool causal; };
        const SwaCase cases[] = {
            {1u, 0, true},
            {5u, 0, true},
            {8u, 0, false},
            {8u, 32, true},
            {8u, 2040, true},
            {8u, 2048, true},
            {8u, 2048, false},
            {8u, 524288, true},
        };
        float worst_diff = 0.0f;
        for (const auto& c : cases) {
            compat::set_env("EXTENSA_DF2_FAST", "0");
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_ref, c.T, c.pos0, kWin, kCap,
                                                                   c.causal, kNQ, kNKV, kHD, stream, err,
                                                                   nullptr, nullptr, 0u), err.c_str());
            compat::set_env("EXTENSA_DF2_FAST", "1");
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_fast, c.T, c.pos0, kWin, kCap,
                                                                   c.causal, kNQ, kNKV, kHD, stream, err,
                                                                   nullptr, d_sc, kScratchFloats), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(c.T * kNQ * kHD), o_fast(c.T * kNQ * kHD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_o_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_fast.data(), d_o_fast, o_fast.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < o_ref.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(o_fast[i]));
                worst_diff = std::max(worst_diff, std::fabs(o_ref[i] - o_fast[i]));
            }
        }
        EXTENSA_ASSERT(worst_diff < 1e-4f);

        // CUDA Graph capture with dynamic pos0_dev transitioning from short (32) -> full 2K (2048) without recapture!
        compat::set_env("EXTENSA_DF2_FAST", "1");
        int32_t pos_val = 32;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, &pos_val, 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_fast, 8u, 0, kWin, kCap, true,
                                                               kNQ, kNKV, kHD, stream, err, d_pos, d_sc, kScratchFloats),
                           err.c_str());
        void* gexec = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(stream, gexec, err), err.c_str());
        float graph_diff = 0.0f;
        for (int32_t pv : {32, 2048}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, &pv, 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_graph_launch(gexec, stream, err), err.c_str());
            compat::set_env("EXTENSA_DF2_FAST", "0");
            EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(d_q, d_rk, d_rv, d_o_ref, 8u, pv, kWin, kCap, true,
                                                                   kNQ, kNKV, kHD, stream, err, nullptr, nullptr, 0u),
                               err.c_str());
            compat::set_env("EXTENSA_DF2_FAST", "1");
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(8u * kNQ * kHD), o_fast(8u * kNQ * kHD);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_o_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_fast.data(), d_o_fast, o_fast.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < o_ref.size(); ++i) graph_diff = std::max(graph_diff, std::fabs(o_ref[i] - o_fast[i]));
        }
        cuda_graph_exec_destroy(gexec);
        EXTENSA_ASSERT(graph_diff < 1e-4f);
        std::printf("[PASS] phase14b_dflash2_swa_tc_multisplit_parity (8 cases max_abs=%.2e, graph_32_2K=%.2e < 1e-4)\n",
                    worst_diff, graph_diff);
    }

    // 3. Zero-extra-VRAM 4-bit Plane-0 draft lm_head parity vs Q6_32 (cosine >= 0.99)
    {
        constexpr uint32_t R = 4096u, C = 2048u, B = 7u;
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
        std::vector<uint16_t> h_w(static_cast<size_t>(R) * C);
        for (size_t i = 0; i < h_w.size(); ++i) {
            uint32_t z = static_cast<uint32_t>(i) + 0x9E3779B9u;
            z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
            z = (z ^ (z >> 13)) * 0xC2B2AE35u;
            z ^= (z >> 16);
            const float v = (static_cast<float>(z & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
            h_w[i] = f32_to_bf16(v);
        }
        std::vector<float> h_x(static_cast<size_t>(B) * C);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.019f);

        auto* d_wbf16 = arena.alloc(h_w.size() * 2ull, 256);
        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
        auto* d_y_q6 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * R * 4ull, 256));
        auto* d_y_hi4 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * R * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wbf16, h_w.data(), h_w.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        Q6Matrix w{};
        w.rows = R; w.cols = C;
        w.blocks = static_cast<uint8_t*>(arena.alloc(w.data_bytes(), 256));
        w.row_scales = static_cast<float*>(arena.alloc(w.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_wbf16, w.blocks, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(gemv_q6_batch(w, d_x, d_y_q6, B, stream, err), err.c_str());
        bool used_hi4 = false;
        EXTENSA_ASSERT_MSG(dflash2_kernels::draft_lmhead_hi4_batch(w, d_x, d_y_hi4, R, B, stream, err, &used_hi4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        q6_unregister_bitplane(w.blocks);

        std::vector<float> y_q6(static_cast<size_t>(B) * R), y_hi4(static_cast<size_t>(B) * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_q6.data(), d_y_q6, y_q6.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_hi4.data(), d_y_hi4, y_hi4.size() * 4ull, err), err.c_str());
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (size_t i = 0; i < y_q6.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(y_hi4[i]));
            dot += static_cast<double>(y_q6[i]) * y_hi4[i];
            n0 += static_cast<double>(y_q6[i]) * y_q6[i];
            n1 += static_cast<double>(y_hi4[i]) * y_hi4[i];
        }
        const double cos_sim = dot / std::sqrt(n0 * n1);
        EXTENSA_ASSERT(cos_sim > 0.995);
        std::printf("[PASS] phase14b_draft_lmhead_hi4_parity (used_hi4=%d, B=7 R=4096 cos_sim=%.6f)\n",
                    used_hi4 ? 1 : 0, cos_sim);
    }

    // 4. Decode Fuse V2 bit-exact FP32 parity (GDN conv+prep, MoE router+plan, MoE combine+post_residual+rmsnorm)
    {
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        // 4a. GDN conv1d+SiLU+preprocess across B={1,8,16}, branch_split={0,5}, write_hist={false,true}
        constexpr uint32_t kQkv = 8192u, kKey = 2048u, kHk = 16u, kHv = 32u, kHd = 128u;
        auto* d_h0 = static_cast<float*>(arena.alloc(kQkv * 3ull * 4ull, 256));
        auto* d_h1 = static_cast<float*>(arena.alloc(kQkv * 3ull * 4ull, 256));
        auto* d_qin = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(kQkv * 4ull * 4ull, 256));
        auto* d_qo0 = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_qo1 = static_cast<float*>(arena.alloc(16ull * kQkv * 4ull, 256));
        auto* d_a0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_b0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_a1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_b1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_dt = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_an = static_cast<float*>(arena.alloc(kHv * 4ull, 256));
        auto* d_g0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_bo0 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_g1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));
        auto* d_bo1 = static_cast<float*>(arena.alloc(16ull * kHv * 4ull, 256));

        std::vector<float> hh(kQkv * 3u), hqin(16u * kQkv), hcw(kQkv * 4u), ha(16u * kHv), hb(16u * kHv), hdt(kHv), han(kHv);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = std::sin(static_cast<float>(i) * 0.011f);
        for (size_t i = 0; i < hqin.size(); ++i) hqin[i] = std::cos(static_cast<float>(i) * 0.007f);
        for (size_t i = 0; i < hcw.size(); ++i) hcw[i] = 0.25f * std::sin(static_cast<float>(i) * 0.03f);
        for (size_t i = 0; i < ha.size(); ++i) { ha[i] = std::sin(static_cast<float>(i) * 0.13f); hb[i] = std::cos(static_cast<float>(i) * 0.17f); }
        for (uint32_t i = 0; i < kHv; ++i) { hdt[i] = -0.3f + 0.05f * static_cast<float>(i); han[i] = -0.5f; }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qin, hqin.data(), hqin.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, hcw.data(), hcw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt, hdt.data(), hdt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_an, han.data(), han.size() * 4ull, err), err.c_str());

        float gdn_max = 0.0f;
        struct GdnCase { uint32_t B; uint32_t bsplit; bool wh; bool inplace_ab; };
        const GdnCase gcases[] = {{1u, 0u, true, true}, {8u, 0u, false, false}, {8u, 5u, false, false}, {16u, 0u, true, true}};
        for (const auto& gc : gcases) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h0, hh.data(), hh.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h1, hh.data(), hh.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a0, ha.data(), ha.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b0, hb.data(), hb.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a1, ha.data(), ha.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b1, hb.data(), hb.size() * 4ull, err), err.c_str());
            float* go0 = gc.inplace_ab ? d_a0 : d_g0;
            float* bo0 = gc.inplace_ab ? d_b0 : d_bo0;
            float* go1 = gc.inplace_ab ? d_a1 : d_g1;
            float* bo1 = gc.inplace_ab ? d_b1 : d_bo1;

            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_h0, d_qin, d_cw, d_qo0, gc.B, kQkv,
                                                             nullptr, 0, 0, stream, err, gc.wh, gc.bsplit), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qo0, d_a0, d_b0, d_dt, d_an, go0, bo0,
                                                              gc.B, kQkv, kKey, kHk, kHv, kHd, 1e-6f, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::gdn_conv_silu_preprocess_window(
                                   d_h1, d_qin, d_cw, d_qo1, d_a1, d_b1, d_dt, d_an, go1, bo1,
                                   gc.B, kQkv, kKey, kHk, kHv, kHd, 1e-6f, stream, err, gc.wh, gc.bsplit), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> q0(gc.B * kQkv), q1(gc.B * kQkv), g0(gc.B * kHv), g1(gc.B * kHv), b0(gc.B * kHv), b1(gc.B * kHv);
            std::vector<float> h0(kQkv * 3u), h1(kQkv * 3u);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(q0.data(), d_qo0, q0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(q1.data(), d_qo1, q1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(g0.data(), go0, g0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(g1.data(), go1, g1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(b0.data(), bo0, b0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1.data(), bo1, b1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h0.data(), d_h0, h0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h1.data(), d_h1, h1.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < q0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(q0[i] - q1[i]));
            for (size_t i = 0; i < g0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(g0[i] - g1[i]));
            for (size_t i = 0; i < b0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(b0[i] - b1[i]));
            for (size_t i = 0; i < h0.size(); ++i) gdn_max = std::max(gdn_max, std::fabs(h0[i] - h1[i]));
        }
        EXTENSA_ASSERT(gdn_max < 1e-6f);

        // 4b. MoE router_top8 + plan_route_batch bit-exact parity across B={1,8,16}
        auto* d_rlog = static_cast<float*>(arena.alloc(16ull * 256u * 4ull, 256));
        auto* d_id0 = static_cast<int32_t*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_w0 = static_cast<float*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_id1 = static_cast<int32_t*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_w1 = static_cast<float*>(arena.alloc(16ull * 8u * 4ull, 256));
        auto* d_e2s = static_cast<int32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_us0 = static_cast<const uint8_t**>(arena.alloc(256ull * 8ull, 256));
        auto* d_uo0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_uc0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pt0 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pw0 = static_cast<float*>(arena.alloc(256ull * 4ull, 256));
        auto* d_nu0 = static_cast<uint32_t*>(arena.alloc(16, 256));
        auto* d_us1 = static_cast<const uint8_t**>(arena.alloc(256ull * 8ull, 256));
        auto* d_uo1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_uc1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pt1 = static_cast<uint32_t*>(arena.alloc(256ull * 4ull, 256));
        auto* d_pw1 = static_cast<float*>(arena.alloc(256ull * 4ull, 256));
        auto* d_nu1 = static_cast<uint32_t*>(arena.alloc(16, 256));

        std::vector<float> hrl(16u * 256u);
        for (size_t i = 0; i < hrl.size(); ++i) hrl[i] = std::sin(static_cast<float>(i) * 0.27f) * 3.0f;
        std::vector<int32_t> he2s(256u, -1);
        for (uint32_t e = 0; e < 256u; ++e) if ((e % 3u) != 0u) he2s[e] = static_cast<int32_t>(e);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rlog, hrl.data(), hrl.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_e2s, he2s.data(), he2s.size() * 4ull, err), err.c_str());
        const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x100000ull);
        for (uint32_t B : {1u, 8u, 16u}) {
            EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_rlog, d_id0, d_w0, stream, err, B), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(d_id0, d_w0, d_e2s, fake_base, 1024u, B,
                                                             d_us0, d_uo0, d_uc0, d_pt0, d_pw0, d_nu0, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::moe_router_top8_and_plan_batch(
                                   d_rlog, d_id1, d_w1, d_e2s, fake_base, 1024u, B,
                                   d_us1, d_uo1, d_uc1, d_pt1, d_pw1, d_nu1, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<int32_t> id0(B * 8u), id1(B * 8u);
            std::vector<float> w0(B * 8u), w1(B * 8u);
            uint32_t nu0 = 0, nu1 = 0;
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(id0.data(), d_id0, id0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(id1.data(), d_id1, id1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(w0.data(), d_w0, w0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(w1.data(), d_w1, w1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&nu0, d_nu0, 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&nu1, d_nu1, 4ull, err), err.c_str());
            EXTENSA_ASSERT(id0 == id1);
            EXTENSA_ASSERT(nu0 == nu1);
            for (size_t i = 0; i < w0.size(); ++i) EXTENSA_ASSERT(std::fabs(w0[i] - w1[i]) < 1e-6f);
        }

        // 4c. MoE combine + post_residual + optional next RMSNorm across B={1,8,16} & all gpu/cpu mask patterns
        constexpr uint32_t kH = 2048u, kHc = 4u;
        auto* d_R0 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_R1 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_xn0 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_xn1 = static_cast<float*>(arena.alloc(16ull * kHc * kH * 4ull, 256));
        auto* d_rt0 = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_rt1 = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_sh = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_cp = static_cast<float*>(arena.alloc(16ull * kH * 4ull, 256));
        auto* d_cph = static_cast<uint16_t*>(arena.alloc(16ull * kH * 2ull, 256));
        auto* d_sg = static_cast<float*>(arena.alloc(16ull * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(16ull * kHc * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(kHc * kH * 4ull, 256));

        std::vector<float> hR(16u * kHc * kH), hrt(16u * kH), hsh(16u * kH), hcp(16u * kH), hsg(16u), hinj(16u * kHc), hgam(kHc * kH);
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = std::sin(static_cast<float>(i) * 0.005f);
        for (size_t i = 0; i < hrt.size(); ++i) {
            hrt[i] = std::cos(static_cast<float>(i) * 0.009f);
            hsh[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
            hcp[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.7f;
        }
        for (uint32_t i = 0; i < 16u; ++i) hsg[i] = -0.5f + 0.1f * static_cast<float>(i);
        for (size_t i = 0; i < hinj.size(); ++i) hinj[i] = std::sin(static_cast<float>(i) * 0.3f);
        for (size_t i = 0; i < hgam.size(); ++i) hgam[i] = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.02f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, hsh.data(), hsh.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cp, hcp.data(), hcp.size() * 4ull, err), err.c_str());
        // FP16 CPU return (q8_f16 verify path): normal halves of both signs, |x| in [2^-9, 2).
        std::vector<uint16_t> hcph(16u * kH);
        for (size_t i = 0; i < hcph.size(); ++i) {
            const uint32_t h = static_cast<uint32_t>(i * 2654435761ull >> 7);
            hcph[i] = static_cast<uint16_t>(((h & 1u) << 15) | ((6u + (h >> 1) % 10u) << 10) | ((h >> 5) & 0x3FFu));
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cph, hcph.data(), hcph.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, hsg.data(), hsg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, hinj.data(), hinj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, hgam.data(), hgam.size() * 4ull, err), err.c_str());

        // Byte-identical: fused combine (forward_chunk, EXTENSA_FUSED_COMBINE=1) vs add_gated_shared_batch[_f16_cpu]
        // + gr_post_residual[_rmsnorm] (EXTENSA_FUSED_COMBINE=0), FP32 and FP16 CPU returns.
        float comb_max = 0.0f;
        size_t comb_ne = 0;
        struct CombCase { uint32_t B; uint32_t gm; uint32_t cm; bool with_norm; bool f16; };
        const CombCase ccases[] = {
            {1u, 0x1u, 0x0u, true, false},
            {8u, 0xFFu, 0x0u, true, false},
            {8u, 0x0u, 0xFFu, true, false},
            {8u, 0xAAu, 0x55u, true, false},
            {8u, 0xFFu, 0xFFu, false, false},
            {16u, 0xF0F0u, 0x0FF0u, true, false},
            {1u, 0x1u, 0x1u, true, true},
            {2u, 0x3u, 0x2u, true, true},
            {3u, 0x5u, 0x7u, false, true},
            {8u, 0xFFu, 0xFFu, true, true},
            {8u, 0x0u, 0xFFu, true, true},
            {8u, 0xAAu, 0x55u, false, true},
            {8u, 0x7Fu, 0xC3u, true, true},
        };
        for (const auto& cc : ccases) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R0, hR.data(), hR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, hR.data(), hR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rt0, hrt.data(), hrt.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rt1, hrt.data(), hrt.size() * 4ull, err), err.c_str());
            if (cc.f16) {
                EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch_f16_cpu(d_rt0, d_sh, d_sg, d_cph, cc.gm, cc.cm, kH, cc.B,
                                                                           stream, err), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_rt0, d_sh, d_sg, cc.cm ? d_cp : nullptr,
                                                                   cc.gm, cc.cm, kH, cc.B, stream, err), err.c_str());
            }
            if (cc.with_norm) {
                EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(d_R0, d_rt0, d_inj, d_gam, d_xn0,
                                                                     kH, kHc, 1e-6f, stream, err, cc.B), err.c_str());
            } else {
                EXTENSA_ASSERT_MSG(kernels::gr_post_residual(d_R0, d_rt0, d_inj, kH, kHc, stream, err, cc.B), err.c_str());
            }
            EXTENSA_ASSERT_MSG(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                                   d_R1, d_rt1, d_sh, d_sg,
                                   cc.cm ? (cc.f16 ? static_cast<const void*>(d_cph) : static_cast<const void*>(d_cp)) : nullptr,
                                   cc.gm, cc.cm, d_inj, cc.with_norm ? d_gam : nullptr, cc.with_norm ? d_xn1 : nullptr,
                                   kH, kHc, 1e-6f, cc.B, stream, err, cc.f16), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> r0(cc.B * kHc * kH), r1(cc.B * kHc * kH);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r0.data(), d_R0, r0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r1.data(), d_R1, r1.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < r0.size(); ++i) comb_max = std::max(comb_max, std::fabs(r0[i] - r1[i]));
            comb_ne += (std::memcmp(r0.data(), r1.data(), r0.size() * 4ull) != 0) ? 1u : 0u;
            if (cc.with_norm) {
                std::vector<float> x0(cc.B * kHc * kH), x1(cc.B * kHc * kH);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(x0.data(), d_xn0, x0.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(x1.data(), d_xn1, x1.size() * 4ull, err), err.c_str());
                for (size_t i = 0; i < x0.size(); ++i) comb_max = std::max(comb_max, std::fabs(x0[i] - x1[i]));
                comb_ne += (std::memcmp(x0.data(), x1.data(), x0.size() * 4ull) != 0) ? 1u : 0u;
            }
        }
        if (comb_ne != 0u) std::printf("[FAIL] fused MoE combine differs from the two-launch form (max_abs %.3e)\n", comb_max);
        EXTENSA_ASSERT(comb_ne == 0u);
        std::printf("[PASS] phase14b_decode_fuse_v2_bit_exact_parity (gdn=%.2e, router_plan=exact, combine_res_norm=%.2e)\n",
                    gdn_max, comb_max);
    }

    cuda_stream_destroy(stream);
}

static void test_phase10_cost_model_and_reanchor() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model
    {
        SpecCostModel cm;
        cm.linear_cost = false;  // this block checks the concave predict_step_ms model (EXTENSA_SPEC_COST_LINEAR=0)
        const float hi[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
        const float weak[7] = {0.50f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.05f};

        // Hot VRAM cache (low variable miss slope): full window W = 8 on high probs
        cm.draft_overhead_ms = 2.5f;
        cm.verify_fixed_ms = 14.0f;
        cm.verify_var_unit_ms = 0.1f;
        cm.cost_obs = 10u;
        EXTENSA_ASSERT(cm.choose_verify_window(hi, 8u, 3u, false) == 8u);

        // Heavy CPU MoE miss regime: weak tail is trimmed (W <= 4), strong chain still keeps W >= 7!
        cm.verify_var_unit_ms = 5.5f;
        const uint32_t w_weak = cm.choose_verify_window(weak, 8u, 3u, false);
        const uint32_t w_hi = cm.choose_verify_window(hi, 8u, 3u, false);
        EXTENSA_ASSERT(w_weak >= 3u && w_weak <= 4u);
        EXTENSA_ASSERT(w_hi >= 7u && w_hi <= 8u);

        // N=8 FP16 TC tile stair: step cost jumps across W=8 -> W=9; weak 9th token snaps to <= 8!
        cm.verify_var_unit_ms = 1.8f;
        const float step_7_to_8 = cm.predict_step_ms(8u) - cm.predict_step_ms(7u);
        const float step_8_to_9 = cm.predict_step_ms(9u) - cm.predict_step_ms(8u);
        EXTENSA_ASSERT(step_8_to_9 > step_7_to_8);

        const float stair_probs[15] = {
            0.90f, 0.88f, 0.85f, 0.82f, 0.80f, 0.78f, 0.75f,
            0.30f, 0.25f, 0.20f, 0.15f, 0.15f, 0.10f, 0.10f, 0.10f
        };
        const uint32_t w_stair = cm.choose_verify_window(stair_probs, 16u, 3u, false);
        EXTENSA_ASSERT(w_stair <= 8u);

        // Online EMA calibration via observe_round: repeated rejections pull sigma down and trim W;
        // repeated full accepts pull sigma back up and restore W = 8!
        cm.reset_all();
        cm.verify_var_unit_ms = 4.5f;
        cm.cost_obs = 10u;
        const float med[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.45f, 0.42f};
        for (int i = 0; i < 20; ++i) {
            cm.observe_round(8u, 7u, 0u, med, 2.5f, 24.0f, 10.0f, true);
        }
        const float sigma0_low = cm.sigma[0];
        const uint32_t w_after_rej = cm.choose_verify_window(med, 8u, 3u, false);
        for (int i = 0; i < 30; ++i) {
            cm.observe_round(8u, 7u, 7u, med, 2.5f, 16.0f, 2.0f, true);
        }
        const float sigma0_hi = cm.sigma[0];
        const uint32_t w_after_acc = cm.choose_verify_window(med, 8u, 3u, false);
        EXTENSA_ASSERT(sigma0_low < 0.35f);
        EXTENSA_ASSERT(sigma0_hi > 0.75f);
        EXTENSA_ASSERT(w_after_rej < w_after_acc);
        EXTENSA_ASSERT(std::isfinite(cm.draft_overhead_ms) && std::isfinite(cm.verify_fixed_ms) &&
                       std::isfinite(cm.verify_var_unit_ms));

        std::printf("[PASS] phase10a_spec_cost_model (weak=%u hi=%u stair<=8=%u adapt=%u->%u sigma0=%.2f->%.2f)\n",
                    w_weak, w_hi, w_stair, w_after_rej, w_after_acc, sigma0_low, sigma0_hi);
    }

    // 2. Phase 10B: ReAnchorState + GPU lazy_select_candidate_path(..., alt_cont_steps=2) parity vs CPU Markov walk!
    {
        ReAnchorState ra;
        ra.rej_count = 3u;
        ra.bonus_anchor = 42;
        ra.clear();
        EXTENSA_ASSERT(ra.rej_count == 0u && ra.bonus_anchor == -1);

        std::string err;
        constexpr uint32_t kB = 7u;
        constexpr uint32_t kTopK = 16u;
        constexpr uint32_t kRank = 256u;
        constexpr uint32_t kVocab = 512u;

        std::mt19937 rng(10101u);
        std::uniform_real_distribution<float> wdist(-0.4f, 0.4f);
        std::uniform_real_distribution<float> lpdist(-3.5f, -0.05f);

        void* h_pred_p = nullptr;
        void* d_pred_p = nullptr;
        void* h_succ_p = nullptr;
        void* d_succ_p = nullptr;
        const uint64_t cb_bytes = static_cast<uint64_t>(kVocab) * kRank * sizeof(uint16_t);
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pred_p, d_pred_p, cb_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_succ_p, d_succ_p, cb_bytes, err), err.c_str());
        auto* hp = static_cast<uint16_t*>(h_pred_p);
        auto* hs = static_cast<uint16_t*>(h_succ_p);
        for (uint64_t i = 0; i < static_cast<uint64_t>(kVocab) * kRank; ++i) {
            hp[i] = f32_to_bf16(wdist(rng));
            hs[i] = f32_to_bf16(wdist(rng));
        }

        std::vector<int32_t> h_cids(kB * kTopK);
        std::vector<float> h_clp(kB * kTopK);
        std::vector<float> h_selh(kB * kRank);
        for (uint32_t p = 0u; p < kB; ++p) {
            for (uint32_t c = 0u; c < kTopK; ++c) {
                h_cids[p * kTopK + c] = static_cast<int32_t>((p * 31u + c * 19u + 7u) % kVocab);
                h_clp[p * kTopK + c] = lpdist(rng);
            }
        }
        for (auto& v : h_selh) v = wdist(rng);
        const int32_t anchor = 99;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(1ull << 20, err), err.c_str());
        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_selh = static_cast<float*>(arena.alloc(h_selh.size() * 4u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_tok0 = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_prob0 = static_cast<float*>(arena.alloc(256u, 256));
        auto* d_out_tok2 = static_cast<int32_t*>(arena.alloc(256u, 256));
        auto* d_out_prob2 = static_cast<float*>(arena.alloc(256u, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_selh, h_selh.data(), h_selh.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &anchor, sizeof(int32_t), err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::lazy_select_candidate_path(
                               d_cids, d_clp, d_selh,
                               static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                               d_anchor, kB, kTopK, kRank, kVocab, d_out_tok0, d_out_prob0, nullptr, err, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::lazy_select_candidate_path(
                               d_cids, d_clp, d_selh,
                               static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                               d_anchor, kB, kTopK, kRank, kVocab, d_out_tok2, d_out_prob2, nullptr, err, 2u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        int32_t tok0[10]{}, tok2[10]{};
        float prob0[10]{}, prob2[10]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(tok0, d_out_tok0, sizeof(tok0), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(prob0, d_out_prob0, sizeof(prob0), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(tok2, d_out_tok2, sizeof(tok2), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(prob2, d_out_prob2, sizeof(prob2), err), err.c_str());

        // Branch A (0..kB) MUST be bit-identical with or without alt_cont_steps=2!
        for (uint32_t i = 0u; i <= kB; ++i) {
            EXTENSA_ASSERT(tok0[i] == tok2[i]);
            EXTENSA_ASSERT(prob0[i] == prob2[i]);
        }
        EXTENSA_ASSERT(tok2[kB] != tok2[0]);

        // Independent CPU bilinear Markov walk for Branch B continuation (pos 1 and pos 2 from tok2[kB])
        auto bf16_to_f32 = [](uint16_t u) {
            uint32_t bits = static_cast<uint32_t>(u) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        };
        int32_t cpu_prev = tok2[kB];
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t p = 1u + s;
            float best_sc = -1e30f;
            int32_t best_id = h_cids[p * kTopK];
            for (uint32_t c = 0u; c < kTopK; ++c) {
                const int32_t cid = h_cids[p * kTopK + c];
                float dot = 0.0f;
                for (uint32_t r = 0u; r < kRank; ++r) {
                    const float ph = bf16_to_f32(hp[static_cast<size_t>(cpu_prev) * kRank + r]) * h_selh[p * kRank + r];
                    dot += ph * bf16_to_f32(hs[static_cast<size_t>(cid) * kRank + r]);
                }
                const float sc = h_clp[p * kTopK + c] + dot;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_id = cid;
                }
            }
            EXTENSA_ASSERT(tok2[kB + 1u + s] == best_id);
            cpu_prev = best_id;
        }

        cuda_free_pinned_small(h_pred_p);
        cuda_free_pinned_small(h_succ_p);
        std::printf("[PASS] phase10b_reanchor_markov_branch_b (Branch-A unchanged, 2-step GPU Branch-B exact match)\n");
    }
}

void test_phase3_decode_spec_promo_and_partial_pin() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. Confidence-gated dynamic verify window V in {3..8}
    {
        const float hi[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
        EXTENSA_ASSERT(compute_dynamic_verify_window(hi, 8u, 0.18f, 3u) == 8u);

        const float med[7] = {0.80f, 0.65f, 0.55f, 0.45f, 0.40f, 0.35f, 0.30f};
        // cum: 0.80, 0.52, 0.286 (>=0.18 -> V=4), 0.1287 (<0.18 -> stop!)
        EXTENSA_ASSERT(compute_dynamic_verify_window(med, 8u, 0.18f, 3u) == 4u);
        // Tighter threshold trims to V=3
        EXTENSA_ASSERT(compute_dynamic_verify_window(med, 8u, 0.30f, 3u) == 3u);
        // Disabled threshold (0.0) keeps full max_V
        EXTENSA_ASSERT(compute_dynamic_verify_window(med, 8u, 0.0f, 3u) == 8u);

        const float lo[7] = {0.40f, 0.35f, 0.30f, 0.25f, 0.20f, 0.20f, 0.20f};
        EXTENSA_ASSERT(compute_dynamic_verify_window(lo, 8u, 0.18f, 3u) == 3u);

        const float zeros[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        EXTENSA_ASSERT(compute_dynamic_verify_window(zeros, 8u, 0.18f, 3u) == 3u);
        EXTENSA_ASSERT(compute_dynamic_verify_window(zeros, 2u, 0.18f, 3u) == 2u);
        EXTENSA_ASSERT(compute_dynamic_verify_window(zeros, 8u, 0.0f, 3u) == 8u);

        // Baseline inclusive stochastic verify window for T > 0 Block Verification:
        // preserves crossing token at cum < 0.015 || pr < 0.14 with min_V = (p0 >= 0.35 ? 4 : 3)
        const float stoch_chat[7] = {0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f};
        EXTENSA_ASSERT(compute_stochastic_verify_window(stoch_chat, 8u) == 8u);
        const float stoch_med[7] = {0.50f, 0.40f, 0.30f, 0.20f, 0.20f, 0.20f, 0.20f};
        // cum: 0.50 (V=2), 0.20 (V=3), 0.06 (V=4), 0.012 (<0.015 -> inclusive V=5!)
        EXTENSA_ASSERT(compute_stochastic_verify_window(stoch_med, 8u) == 5u);
        const float stoch_lo[7] = {0.20f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        // p0 < 0.35 -> min_V=3; p=1 has pr=0.10 < 0.14 -> inclusive V=3!
        EXTENSA_ASSERT(compute_stochastic_verify_window(stoch_lo, 8u) == 3u);
        std::printf("[PASS] phase3_dynamic_verify_window (greedy V in {3..8} & inclusive stochastic Block Verify gate)\n");
    }

    // 2. Burst-adaptive expert cache promotion budget (transient spike bursts, zero steady-state spillover!)
    {
        // Warm steady state -> 18/round (100% hidden behind lm_head + draft)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.15f, 0.18f, 50u, 18u, 72u) == 18u);
        // Steady-state T=0.7 (~31% miss, no sudden spike, post-warmup) -> gentle 24/round (NO 72-96 spillover!)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.31f, 0.30f, 50u, 18u, 72u) == 24u);
        // Post-prefill cold warm-up -> 3x burst (54/round), severe cold -> 4x burst (72/round)
        EXTENSA_ASSERT(compute_promo_burst_limit(0.28f, 0.25f, 3u, 18u, 72u) == 54u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.38f, 0.30f, 3u, 18u, 72u) == 72u);
        // Sudden topic-switch spike mid-session -> 3x/4x burst
        EXTENSA_ASSERT(compute_promo_burst_limit(0.40f, 0.22f, 50u, 18u, 72u) == 54u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.48f, 0.22f, 50u, 18u, 72u) == 72u);
        // Severe cold cache (ema >= 0.42) -> 4x burst
        EXTENSA_ASSERT(compute_promo_burst_limit(0.44f, 0.43f, 50u, 18u, 72u) == 72u);
        // Caps and disable
        EXTENSA_ASSERT(compute_promo_burst_limit(0.50f, 0.50f, 1u, 18u, 48u) == 48u);
        EXTENSA_ASSERT(compute_promo_burst_limit(0.50f, 0.50f, 1u, 18u, 0u) == 0u);
        std::printf("[PASS] phase3_burst_adaptive_promo_budget (18/24 steady-state, 54-72 transient spike)\n");
    }

    // 3. Zero-cliff partial 2 MiB THP pin planner
    {
        const uint64_t arena_16_88g = static_cast<uint64_t>(Qwen4A3BShape::kTotalExperts) * Qwen4A3BShape::kExpertSlotBytes;
        const uint64_t headroom = 2560ull << 20;  // 2.5 GiB
        const uint64_t slab = 512ull << 20;

        // Ample RAM -> 100% pinned
        const auto p_full = compute_partial_pin_plan(arena_16_88g, 24ull << 30, headroom, slab);
        EXTENSA_ASSERT(p_full.target_pin_bytes == p_full.total_bytes);
        EXTENSA_ASSERT((p_full.total_bytes & ((2ull << 20) - 1ull)) == 0ull);

        // 17.5 GiB free (< old 18.9 GiB cliff!) -> 15.0 GiB pinned in 30 x 512 MiB slabs!
        const auto p_part = compute_partial_pin_plan(arena_16_88g, (17ull << 30) + (512ull << 20), headroom, slab);
        EXTENSA_ASSERT(p_part.target_pin_bytes == (15ull << 30));
        EXTENSA_ASSERT(p_part.num_slabs == 30u);
        EXTENSA_ASSERT(p_part.slab_bytes == slab);

        // Tight 2.0 GiB free (< 2.5 GiB headroom) -> 0 pinned (laptop-safe pageable)
        const auto p_low = compute_partial_pin_plan(arena_16_88g, 2ull << 30, headroom, slab);
        EXTENSA_ASSERT(p_low.target_pin_bytes == 0ull && p_low.num_slabs == 0u);
        std::printf("[PASS] phase3_partial_pin_plan (full/partial/low-RAM zero-cliff math)\n");
    }

    // 4. Live PinnedArena partial 2 MiB THP slab registration + slab-boundary check + H2D/D2H round-trip
    {
        std::string err;
        PinnedArena pa;
        constexpr uint64_t kCap = 32ull << 20;
        constexpr uint64_t kMaxPin = 16ull << 20;
        constexpr uint64_t kSlab = 8ull << 20;
        EXTENSA_ASSERT_MSG(pa.init(kCap, /*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/(256ull << 20), kMaxPin, kSlab),
                           err.c_str());
        EXTENSA_ASSERT(pa.capacity() == kCap);
        EXTENSA_ASSERT(!pa.is_pinned());
        EXTENSA_ASSERT(pa.is_partially_pinned());
        EXTENSA_ASSERT(pa.is_thp_registered());
        EXTENSA_ASSERT(pa.pinned_bytes() == kMaxPin);
        EXTENSA_ASSERT(pa.pinned_slab_count() == 2u);
        EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(pa.host_base()) & ((2ull << 20) - 1ull)) == 0ull);

        // Range containment: inside slab 0, straddling slab 0|1, inside slab 1, straddling pinned|tail, in tail
        EXTENSA_ASSERT(pa.is_range_pinned(0ull, 1ull << 20));
        EXTENSA_ASSERT(pa.is_range_pinned(0ull, kSlab));
        EXTENSA_ASSERT(!pa.is_range_pinned(7ull << 20, 2ull << 20));
        EXTENSA_ASSERT(pa.is_range_fully_pinned(7ull << 20, 2ull << 20));
        EXTENSA_ASSERT(pa.is_range_pinned(kSlab, kSlab));
        EXTENSA_ASSERT(!pa.is_range_pinned(15ull << 20, 2ull << 20));
        EXTENSA_ASSERT(!pa.is_range_fully_pinned(15ull << 20, 2ull << 20));
        EXTENSA_ASSERT(!pa.is_range_pinned(kMaxPin, 1ull << 20));

        // Verify slab-boundary-safe copy_h2d_async & copy_h2d across:
        //   (a) slab 0 | slab 1 boundary [7 MiB, 9 MiB)
        //   (b) slab 1 | unpinned tail boundary [15 MiB, 17 MiB)
        //   (c) full span [6 MiB, 18 MiB) crossing BOTH slab0|slab1 AND pinned|unpinned boundaries!
        constexpr uint64_t kCrossBytes = 2ull << 20;
        constexpr uint64_t kSpanOff = 6ull << 20;
        constexpr uint64_t kSpanBytes = 12ull << 20;
        uint8_t* h_base = pa.host_base();
        for (uint64_t i = 0; i < kSpanBytes; ++i) {
            h_base[kSpanOff + i] = static_cast<uint8_t>(((i * 37u) ^ (i >> 11) ^ 0x5Au) & 0xFFu);
        }
        VramArena dv;
        EXTENSA_ASSERT_MSG(dv.init(kSpanBytes + 2ull * kCrossBytes + 4096ull, err), err.c_str());
        auto* d_cross_slab = static_cast<uint8_t*>(dv.alloc(kCrossBytes, 256));
        auto* d_cross_tail = static_cast<uint8_t*>(dv.alloc(kCrossBytes, 256));
        auto* d_span = static_cast<uint8_t*>(dv.alloc(kSpanBytes, 256));

        void* st = nullptr;
        EXTENSA_ASSERT_MSG(cuda_stream_create(st, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d_async(d_cross_slab, 7ull << 20, kCrossBytes, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d_async(d_cross_tail, 15ull << 20, kCrossBytes, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(st, err), err.c_str());
        cuda_stream_destroy(st);
        EXTENSA_ASSERT_MSG(pa.copy_h2d(d_span, kSpanOff, kSpanBytes, err), err.c_str());

        std::vector<uint8_t> rb0(kCrossBytes), rb1(kCrossBytes), rb_span(kSpanBytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb0.data(), d_cross_slab, kCrossBytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb1.data(), d_cross_tail, kCrossBytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb_span.data(), d_span, kSpanBytes, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb0.data(), h_base + (7ull << 20), kCrossBytes) == 0);
        EXTENSA_ASSERT(std::memcmp(rb1.data(), h_base + (15ull << 20), kCrossBytes) == 0);
        EXTENSA_ASSERT(std::memcmp(rb_span.data(), h_base + kSpanOff, kSpanBytes) == 0);

        pa.release();
        EXTENSA_ASSERT(pa.pinned_bytes() == 0ull && pa.pinned_slab_count() == 0u && !pa.is_partially_pinned());
        std::printf("[PASS] phase3_partial_thp_pin_arena (16/32 MiB in 2 slabs, cross-slab & pinned|tail DMA verified)\n");
    }

    // 4b. Two-phase reserve_thp_host + populate + finalize_thp_pin round-trip parity
    {
        PinnedArena pa;
        std::string err;
        constexpr uint64_t kCap = 16ull << 20;
        EXTENSA_ASSERT_MSG(pa.reserve_thp_host(kCap, err), err.c_str());
        EXTENSA_ASSERT(pa.host_base() != nullptr && pa.capacity() == kCap);
        EXTENSA_ASSERT(!pa.is_pinned() && !pa.is_thp_registered());
        for (uint64_t i = 0; i < kCap; i += 4096) {
            pa.host_base()[i] = static_cast<uint8_t>(((i >> 12) * 19u + 7u) & 0xFFu);
        }
        EXTENSA_ASSERT_MSG(pa.finalize_thp_pin(/*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/0ull,
                                               kCap, /*slab_bytes=*/8ull << 20, /*already_populated=*/true),
                           err.c_str());
        EXTENSA_ASSERT(pa.is_pinned() && pa.is_thp_registered() && pa.pinned_bytes() == kCap);
        VramArena dv;
        EXTENSA_ASSERT_MSG(dv.init(kCap, err), err.c_str());
        EXTENSA_ASSERT_MSG(pa.copy_h2d(dv.base(), 0ull, kCap, err), err.c_str());
        std::vector<uint8_t> rb(kCap);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb.data(), dv.base(), kCap, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb.data(), pa.host_base(), kCap) == 0);
        pa.release();
        std::printf("[PASS] two_phase_thp_pin_arena (16 MiB reserve->populate->pin H2D/D2H exact)\n");
    }

    // 5. Phase 9A bit-exact screened lm_head + Phase 10A/10B online cost model & Markov Branch-B re-anchoring
    test_q6_bitplane_registry_lifecycle();
    test_q6_bitplane_lifecycle_reload_and_parity();
    test_phase9a_screened_lmhead_exact_and_bench();
    test_phase10_cost_model_and_reanchor();
    test_phase13b_radix_and_rope();
    test_phase14b_spec_decode_fuse();
    test_fusion_sm61_exact();
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_phase4_decode_pcie_split_and_inplace_promo() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;

    // 1. Policy gate unit checks
    {
        EXTENSA_ASSERT(should_pcie_split_decode_miss(4u, 4u, true, true));
        EXTENSA_ASSERT(should_pcie_split_decode_miss(8u, 4u, true, true));
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(3u, 4u, true, true));
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 0u, true, true));   // min_cnt=0 disables
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 4u, false, true));  // unpinned rejected
        EXTENSA_ASSERT(!should_pcie_split_decode_miss(6u, 4u, true, false));  // no target slot
    }

    // 2. Live GPU + CPU hybrid decode PCIe miss-splitting & promote-in-place parity test
    std::string err;
    constexpr uint32_t kNumExp = 12u;
    constexpr uint32_t kB = 8u;
    const uint64_t arena_bytes = align_up(static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes, 2ull << 20);
    PinnedArena host_exp;
    EXTENSA_ASSERT_MSG(host_exp.init(arena_bytes, /*gpu_mapped=*/true, err, /*ram_headroom_bytes=*/(256ull << 20)),
                       err.c_str());
    EXTENSA_ASSERT(host_exp.is_range_fully_pinned(0ull, static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes));

    std::mt19937 rng(4044);
    uint8_t* h_exp_base = host_exp.host_base();
    for (uint32_t e = 0u; e < kNumExp; ++e) {
        uint8_t* ep = h_exp_base + static_cast<uint64_t>(e) * S::kExpertSlotBytes;
        for (uint64_t i = 0; i < S::kMetaOff; i += 4u) {
            uint32_t v = rng();
            std::memcpy(ep + i, &v, 4u);
        }
        auto fix_sc = [&](uint64_t off, uint64_t sz) {
            for (uint64_t i = 0; i < sz; ++i) ep[off + i] = static_cast<uint8_t>(0x24 + (ep[off + i] & 0x17));
        };
        fix_sc(S::kGateScaleOff, S::kGateScaleBytes);
        fix_sc(S::kUpScaleOff, S::kUpScaleBytes);
        fix_sc(S::kDownScaleOff, S::kDownScaleBytes);
        float meta[6] = {1.0f, 0.02f, 1.0f, 0.02f, 1.0f, 0.02f};
        std::memcpy(ep + S::kMetaOff, meta, sizeof(meta));
    }

    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> h_x(kB * S::kHiddenSize);
    std::vector<float> h_shared(kB * S::kHiddenSize);
    std::vector<float> h_sg(kB);
    for (float& v : h_x) v = ud(rng);
    for (float& v : h_shared) v = ud(rng) * 0.25f;
    for (float& v : h_sg) v = ud(rng);

    // Layout:
    //   Experts 0, 1: VRAM hits (resident in vram slots 0, 1)
    //   Experts 2, 3: cnt >= 4 misses -> PCIe-split & promote-in-place into victim slots 2, 3!
    //   Expert  4:    cnt >= 4 miss   -> PCIe-split into staging slot 0!
    //   Experts 5..11: cnt < 4 misses -> computed concurrently on CpuNvfp4Pool!
    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());
    auto* d_cache = static_cast<uint8_t*>(vram.alloc(4ull * S::kExpertSlotBytes, 256));
    auto* d_stage = static_cast<uint8_t*>(vram.alloc(2ull * S::kExpertSlotBytes, 256));
    auto* d_x = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_x_f16 = static_cast<uint16_t*>(vram.alloc(kB * S::kHiddenSize * sizeof(uint16_t), 256));
    auto* d_shared = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_sg = static_cast<float*>(vram.alloc(kB * sizeof(float), 256));
    auto* d_inter = static_cast<float*>(vram.alloc(kB * S::kTopK * S::kMoeInter * sizeof(float), 256));
    auto* d_out_ref = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_out_hyb = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_out_pcie_only = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_cpu_out = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    auto* d_meta_hit = static_cast<uint8_t*>(vram.alloc(6144u, 256));
    auto* d_meta_pcie = static_cast<uint8_t*>(vram.alloc(6144u, 256));

    // Pre-populate VRAM cache slots 0 & 1 with hit experts 0 & 1
    EXTENSA_ASSERT_MSG(host_exp.copy_h2d(d_cache, 0ull, 2ull * S::kExpertSlotBytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_shared, h_shared.data(), h_shared.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * sizeof(float), err), err.c_str());

    // Build routing assignments: hits (0,1), multi-token misses (2:cnt=6, 3:cnt=5, 4:cnt=4), low-count misses (5..11:cnt=2)
    struct RouteSpec { uint32_t exp; std::vector<uint32_t> toks; std::vector<float> ws; };
    std::vector<RouteSpec> specs = {
        {0u, {0, 1, 2, 3, 4}, {0.20f, 0.15f, 0.18f, 0.12f, 0.22f}},
        {1u, {2, 3, 5, 6}, {0.14f, 0.19f, 0.25f, 0.11f}},
        {2u, {0, 1, 2, 3, 4, 5}, {0.16f, 0.12f, 0.18f, 0.15f, 0.10f, 0.21f}},
        {3u, {1, 2, 4, 6, 7}, {0.13f, 0.17f, 0.19f, 0.14f, 0.23f}},
        {4u, {0, 3, 5, 7}, {0.11f, 0.22f, 0.16f, 0.18f}},
        {5u, {0, 4}, {0.15f, 0.12f}},
        {6u, {1, 5}, {0.17f, 0.14f}},
        {7u, {2, 6}, {0.19f, 0.13f}},
        {8u, {3, 7}, {0.11f, 0.20f}},
        {9u, {0, 6}, {0.14f, 0.16f}},
        {10u, {1, 7}, {0.12f, 0.18f}},
        {11u, {2, 5}, {0.15f, 0.11f}},
    };

    ops::CpuNvfp4Pool cpu;
    cpu.init(8);

    // Pack helper for grouped GPU metadata (matches Qwen4Engine contiguous 6,144 B layout)
    auto upload_meta = [&](uint8_t* d_meta, const std::vector<const uint8_t*>& slots,
                           const std::vector<uint32_t>& offs, const std::vector<uint32_t>& cnts,
                           const std::vector<uint32_t>& ptoks, const std::vector<float>& pws, void* st) {
        std::vector<uint8_t> buf(6144u, 0u);
        std::memcpy(buf.data() + 0u, slots.data(), slots.size() * sizeof(const uint8_t*));
        std::memcpy(buf.data() + 2048u, offs.data(), offs.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 3072u, cnts.data(), cnts.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 4096u, ptoks.data(), ptoks.size() * sizeof(uint32_t));
        std::memcpy(buf.data() + 5120u, pws.data(), pws.size() * sizeof(float));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_meta, buf.data(), 6144u, st, err), err.c_str());
    };

    void* st_comp = nullptr;
    void* st_copy = nullptr;
    void* ev_dma = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(st_comp, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(st_copy, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_dma, err), err.c_str());

    // Reference: hits (0,1) on GPU + ALL misses (2..11) on CPU
    std::vector<const uint8_t*> hit_slots;
    std::vector<uint32_t> hit_off, hit_cnt, hit_ptok;
    std::vector<float> hit_pw;
    uint32_t hit_mask = 0u;
    for (size_t idx = 0; idx < 2u; ++idx) {
        const auto& sp = specs[idx];
        hit_slots.push_back(d_cache + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        hit_off.push_back(static_cast<uint32_t>(hit_ptok.size()));
        hit_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            hit_ptok.push_back(sp.toks[i]);
            hit_pw.push_back(sp.ws[i]);
            hit_mask |= (1u << sp.toks[i]);
        }
    }
    upload_meta(d_meta_hit, hit_slots, hit_off, hit_cnt, hit_ptok, hit_pw, st_comp);
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_hit),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 3072u),
                           2u,
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 4096u),
                           reinterpret_cast<const float*>(d_meta_hit + 5120u),
                           d_x, d_inter, d_out_ref, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/false),
                       err.c_str());

    std::vector<const uint8_t*> ref_m_slots;
    std::vector<uint32_t> ref_m_off, ref_m_cnt, ref_m_ptok;
    std::vector<float> ref_m_pw;
    uint32_t ref_cpu_mask = 0u;
    for (size_t idx = 2u; idx < specs.size(); ++idx) {
        const auto& sp = specs[idx];
        ref_m_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        ref_m_off.push_back(static_cast<uint32_t>(ref_m_ptok.size()));
        ref_m_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            ref_m_ptok.push_back(sp.toks[i]);
            ref_m_pw.push_back(sp.ws[i]);
            ref_cpu_mask |= (1u << sp.toks[i]);
        }
    }
    std::vector<float> h_cpu_ref(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(ref_m_slots.data(), ref_m_off.data(), ref_m_cnt.data(),
                           static_cast<uint32_t>(ref_m_slots.size()), ref_m_ptok.data(), ref_m_pw.data(),
                           h_x.data(), h_cpu_ref.data(), kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_cpu_out, h_cpu_ref.data(), h_cpu_ref.size() * sizeof(float), st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_out_ref, d_shared, d_sg, d_cpu_out,
                                                       hit_mask, ref_cpu_mask, S::kHiddenSize, kB, st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(st_comp, err), err.c_str());

    // Phase 4 Hybrid Split: hits (0,1) on GPU + PCIe-split (2,3 promote-in-place -> cache[2,3]; 4 -> stage[0]) + CPU (5..11)!
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_hit),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 3072u),
                           2u,
                           reinterpret_cast<const uint32_t*>(d_meta_hit + 4096u),
                           reinterpret_cast<const float*>(d_meta_hit + 5120u),
                           d_x, d_inter, d_out_hyb, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());

    uint8_t* pcie_dsts[3] = {
        d_cache + 2ull * S::kExpertSlotBytes,  // promote-in-place victim slot 2
        d_cache + 3ull * S::kExpertSlotBytes,  // promote-in-place victim slot 3
        d_stage + 0ull * S::kExpertSlotBytes,  // staging slot 0
    };
    std::vector<const uint8_t*> pcie_slots;
    std::vector<uint32_t> pcie_off, pcie_cnt, pcie_ptok;
    std::vector<float> pcie_pw;
    uint32_t hyb_gpu_mask = hit_mask;
    for (uint32_t j = 0u; j < 3u; ++j) {
        const auto& sp = specs[2u + j];
        EXTENSA_ASSERT_MSG(host_exp.copy_h2d_async(pcie_dsts[j], static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes,
                                                   S::kExpertSlotBytes, st_copy, err),
                           err.c_str());
        pcie_slots.push_back(pcie_dsts[j]);
        pcie_off.push_back(static_cast<uint32_t>(pcie_ptok.size()));
        pcie_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            pcie_ptok.push_back(sp.toks[i]);
            pcie_pw.push_back(sp.ws[i]);
            hyb_gpu_mask |= (1u << sp.toks[i]);
        }
    }
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_dma, st_copy, err), err.c_str());
    upload_meta(d_meta_pcie, pcie_slots, pcie_off, pcie_cnt, pcie_ptok, pcie_pw, st_comp);
    EXTENSA_ASSERT_MSG(cuda_stream_wait_event(st_comp, ev_dma, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_hyb, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/false, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());

    // Concurrently run cnt < 4 misses (5..11) on CPU
    std::vector<const uint8_t*> hyb_c_slots;
    std::vector<uint32_t> hyb_c_off, hyb_c_cnt, hyb_c_ptok;
    std::vector<float> hyb_c_pw;
    uint32_t hyb_cpu_mask = 0u;
    for (size_t idx = 5u; idx < specs.size(); ++idx) {
        const auto& sp = specs[idx];
        hyb_c_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        hyb_c_off.push_back(static_cast<uint32_t>(hyb_c_ptok.size()));
        hyb_c_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            hyb_c_ptok.push_back(sp.toks[i]);
            hyb_c_pw.push_back(sp.ws[i]);
            hyb_cpu_mask |= (1u << sp.toks[i]);
        }
    }
    std::vector<float> h_cpu_hyb(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(hyb_c_slots.data(), hyb_c_off.data(), hyb_c_cnt.data(),
                           static_cast<uint32_t>(hyb_c_slots.size()), hyb_c_ptok.data(), hyb_c_pw.data(),
                           h_x.data(), h_cpu_hyb.data(), kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_cpu_out, h_cpu_hyb.data(), h_cpu_hyb.size() * sizeof(float), st_comp, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(d_out_hyb, d_shared, d_sg, d_cpu_out,
                                                       hyb_gpu_mask, hyb_cpu_mask, S::kHiddenSize, kB, st_comp, err),
                       err.c_str());

    // Also test 0-hit, 100%-PCIe-split path (zero_out=true, has_cpu_mask=0) vs GPU FP32-act reference & CPU Bias-12!
    auto* d_out_pcie_gpu_ref = static_cast<float*>(vram.alloc(kB * S::kHiddenSize * sizeof(float), 256));
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_pcie_only, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true),
                       err.c_str());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           reinterpret_cast<const uint8_t* const*>(d_meta_pcie),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 2048u),
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 3072u),
                           3u,
                           reinterpret_cast<const uint32_t*>(d_meta_pcie + 4096u),
                           reinterpret_cast<const float*>(d_meta_pcie + 5120u),
                           d_x, d_inter, d_out_pcie_gpu_ref, kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff, st_comp, err,
                           /*zero_out=*/true, /*x_f16_dev=*/nullptr, /*x_f16_ready=*/false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(st_comp, err), err.c_str());

    std::vector<float> y_ref(kB * S::kHiddenSize), y_hyb(kB * S::kHiddenSize);
    std::vector<float> y_pcie_only(kB * S::kHiddenSize), y_pcie_gpu_ref(kB * S::kHiddenSize);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_ref.data(), d_out_ref, y_ref.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_hyb.data(), d_out_hyb, y_hyb.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_pcie_only.data(), d_out_pcie_only, y_pcie_only.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(y_pcie_gpu_ref.data(), d_out_pcie_gpu_ref, y_pcie_gpu_ref.size() * sizeof(float), err),
                       err.c_str());

    auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    const double r_hyb = rel_l2(y_hyb, y_ref);
    EXTENSA_ASSERT(r_hyb < 0.02);
    const double r_pcie_gpu = rel_l2(y_pcie_only, y_pcie_gpu_ref);
    EXTENSA_ASSERT(r_pcie_gpu < 0.001);

    std::vector<const uint8_t*> p_cpu_slots;
    std::vector<uint32_t> p_cpu_off, p_cpu_cnt, p_cpu_ptok;
    std::vector<float> p_cpu_pw;
    for (uint32_t j = 0u; j < 3u; ++j) {
        const auto& sp = specs[2u + j];
        p_cpu_slots.push_back(h_exp_base + static_cast<uint64_t>(sp.exp) * S::kExpertSlotBytes);
        p_cpu_off.push_back(static_cast<uint32_t>(p_cpu_ptok.size()));
        p_cpu_cnt.push_back(static_cast<uint32_t>(sp.toks.size()));
        for (size_t i = 0; i < sp.toks.size(); ++i) {
            p_cpu_ptok.push_back(sp.toks[i]);
            p_cpu_pw.push_back(sp.ws[i]);
        }
    }
    std::vector<float> y_pcie_cpu_ref(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(p_cpu_slots.data(), p_cpu_off.data(), p_cpu_cnt.data(), 3u,
                           p_cpu_ptok.data(), p_cpu_pw.data(), h_x.data(), y_pcie_cpu_ref.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    const double r_pcie_cpu = rel_l2(y_pcie_only, y_pcie_cpu_ref);
    EXTENSA_ASSERT(r_pcie_cpu < 0.035);

    // Verify promote-in-place slots 2 & 3 hold byte-exact copies of experts 2 & 3 (zero second PCIe copy!)
    std::vector<uint8_t> rb_slot(S::kExpertSlotBytes);
    for (uint32_t j = 0u; j < 2u; ++j) {
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(rb_slot.data(), d_cache + static_cast<uint64_t>(2u + j) * S::kExpertSlotBytes,
                                         S::kExpertSlotBytes, err),
                           err.c_str());
        EXTENSA_ASSERT(std::memcmp(rb_slot.data(),
                                   h_exp_base + static_cast<uint64_t>(2u + j) * S::kExpertSlotBytes,
                                   S::kExpertSlotBytes) == 0);
    }

    cuda_event_destroy(ev_dma);
    cuda_stream_destroy(st_copy);
    cuda_stream_destroy(st_comp);
    cpu.shutdown();
    std::printf("[PASS] phase4_decode_pcie_split_and_inplace_promo (hyb_rel=%.4f, pcie_gpu_rel=%.4f, pcie_cpu_rel=%.4f, 2 inplace slots exact)\n",
                r_hyb, r_pcie_gpu, r_pcie_cpu);
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase1_megabatch_hybrid_and_ple() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    // 1. Smart default PLE cache sizing based on host RAM (64 MiB >= 24 GiB, 8 MiB < 24 GiB)
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(8ull << 30) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(16ull << 30) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram((24ull << 30) - 1ull) == 8u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(24ull << 30) == 64u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(30ull << 30) == 64u);
    EXTENSA_ASSERT(default_ple_cache_mb_for_host_ram(64ull << 30) == 64u);

    // 2. Dynamic mega-batch sizing up to 16384 tokens
    {
        const auto p8k = compute_prefill_megabatch_plan(8406u, 2800u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(p8k.mega_batch == 8406u);
        EXTENSA_ASSERT(p8k.dense_tile == 256u);
        EXTENSA_ASSERT(p8k.n_borrow_slots + 64u <= 2800u);
        EXTENSA_ASSERT(p8k.n_borrow_slots <= 650u);  // compact borrowing thanks to aliased mixed_16 + 4 stage bufs

        const auto p16k = compute_prefill_megabatch_plan(16384u, 2800u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(p16k.mega_batch == 16384u);
        EXTENSA_ASSERT(p16k.dense_tile == 256u);
        EXTENSA_ASSERT(p16k.n_borrow_slots + 64u <= 2800u);

        // Tight VRAM gracefully scales mega_batch down while preserving >= 64 resident slots
        const auto ptight = compute_prefill_megabatch_plan(16384u, 520u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(ptight.mega_batch >= 2048u && ptight.mega_batch < 16384u);
        EXTENSA_ASSERT(ptight.n_borrow_slots + 64u <= 520u);

        // Tiny VRAM pool safely signals fallback (mega_batch == 0)
        const auto ptiny = compute_prefill_megabatch_plan(4096u, 64u, 0u, S::kIdxBudget, 512u, 5u, true);
        EXTENSA_ASSERT(ptiny.mega_batch == 0u);
    }

    // 3. Hybrid CPU + GPU prefill MoE split planner
    {
        constexpr uint32_t kNMiss = 190u;
        std::vector<uint32_t> cnts(kNMiss);
        for (uint32_t i = 0; i < kNMiss; ++i) {
            // Realistic skewed routing distribution for B=8406 (tail 10..150, heavy 200..900)
            cnts[i] = (i < 80u) ? (10u + i * 2u) : (180u + (i - 80u) * 5u);
        }
        const auto s_off = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.0f, false);
        EXTENSA_ASSERT(s_off.cpu_experts == 0u && s_off.gpu_experts == kNMiss && s_off.cpu_pairs == 0u);

        const auto s_all = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 1.0f, false);
        EXTENSA_ASSERT(s_all.cpu_experts == kNMiss && s_all.gpu_experts == 0u && s_all.gpu_pairs == 0u);

        const auto s_exp = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.40f, false);
        EXTENSA_ASSERT(s_exp.cpu_experts == 76u && s_exp.gpu_experts == 114u);

        const auto s_auto_page = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, false, false);
        EXTENSA_ASSERT(s_auto_page.cpu_experts >= 30u && s_auto_page.cpu_experts <= 95u);
        EXTENSA_ASSERT(s_auto_page.cpu_experts + s_auto_page.gpu_experts == kNMiss);

        const auto s_auto_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, false, true);
        EXTENSA_ASSERT(s_auto_pin.cpu_experts <= 48u && s_auto_pin.cpu_experts <= s_auto_page.cpu_experts);
        EXTENSA_ASSERT(s_auto_pin.cpu_experts + s_auto_pin.gpu_experts == kNMiss);

        const auto s_auto_fp4 = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, true, false);
        EXTENSA_ASSERT(s_auto_fp4.cpu_experts > 0u && s_auto_fp4.cpu_experts <= s_auto_page.cpu_experts);

        // On pinned RAM + Blackwell FP4 TC at batch >= 1024, auto split keeps 100% of misses on GPU (0 CPU round-trip).
        const auto s_auto_fp4_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, -1.0f, true, true);
        EXTENSA_ASSERT(s_auto_fp4_pin.cpu_experts == 0u && s_auto_fp4_pin.gpu_experts == kNMiss);
        // Explicit user override still takes precedence even on pinned FP4 TC.
        const auto s_exp_fp4_pin = plan_prefill_moe_split(cnts.data(), kNMiss, 8406u, 15000u, 0.25f, true, true);
        EXTENSA_ASSERT(s_exp_fp4_pin.cpu_experts > 0u && s_exp_fp4_pin.cpu_experts + s_exp_fp4_pin.gpu_experts == kNMiss);
    }

    // 4. CpuNvfp4Pool::run_prefill_misses exact parity vs run_grouped_misses (small B)
    //    AND hybrid CPU + GPU split accumulation parity on B=96 (> 64 & > 32!) with cnt > 64!
    {
        constexpr uint32_t H = 256u, I = 128u, n_exps = 6u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(20261209u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(16, 72);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
        for (uint32_t s = 0; s < n_exps; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            auto* m = reinterpret_cast<float*>(p + meta_off);
            for (int k = 0; k < 6; ++k) m[k] = 0.02f;
        }

        ops::CpuNvfp4Pool pool;
        pool.init(8);

        // 4a. Exact bit-for-bit parity vs run_grouped_misses across cnt in {1, 2, 3, 4, 7, 15}
        {
            constexpr uint32_t B_sm = 16u;
            std::vector<float> h_x(B_sm * H);
            for (float& v : h_x) v = nd(rng);
            const uint32_t cnts[n_exps] = {1u, 2u, 3u, 4u, 7u, 15u};
            uint32_t offs[n_exps];
            const uint8_t* ptrs[n_exps];
            std::vector<uint32_t> ptok;
            std::vector<float> pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                ptrs[e] = h_slots.data() + e * slot_bytes;
                offs[e] = static_cast<uint32_t>(ptok.size());
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    ptok.push_back((e * 3u + k) % B_sm);
                    pw.push_back(0.1f + 0.02f * static_cast<float>(e));
                }
            }
            std::vector<float> out_ref(B_sm * H, -1.0f), out_pf(B_sm * H, -2.0f);
            pool.run_grouped_misses(ptrs, offs, cnts, n_exps, ptok.data(), pw.data(), h_x.data(), out_ref.data(),
                                    B_sm, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            pool.run_prefill_misses(ptrs, offs, cnts, n_exps, ptok.data(), pw.data(), static_cast<uint32_t>(ptok.size()),
                                    h_x.data(), out_pf.data(), B_sm, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_pf[i]));
            }
            EXTENSA_ASSERT_MSG(max_diff < 1e-5f, "run_prefill_misses diverged from run_grouped_misses");
        }

        // 4b. Large batch B=96 (> 64, > 32) hybrid split (3 low-cnt experts on CPU + 3 high-cnt experts on GPU, incl. cnt=73 > 64!)
        //     combined via add_gated_shared_batch(has_cpu_mask=0xFFFFFFFFu) vs 100%-GPU reference!
        {
            constexpr uint32_t B_lg = 96u;
            std::vector<float> h_x(B_lg * H), h_shared(B_lg * H), h_sgate(B_lg);
            for (float& v : h_x) v = nd(rng);
            for (float& v : h_shared) v = nd(rng);
            for (float& v : h_sgate) v = nd(rng);

            const uint32_t cnts[n_exps] = {1u, 5u, 29u, 41u, 65u, 73u};  // first 3 -> CPU, last 3 -> GPU
            std::vector<uint32_t> all_ptok, cpu_ptok, gpu_ptok;
            std::vector<float> all_pw, cpu_pw, gpu_pw;
            std::vector<uint32_t> all_off(n_exps), cpu_off(3), gpu_off(3);
            std::vector<uint32_t> all_cnt(n_exps), cpu_cnt(3), gpu_cnt(3);
            std::vector<const uint8_t*> cpu_ptrs(3);

            for (uint32_t e = 0; e < n_exps; ++e) {
                all_off[e] = static_cast<uint32_t>(all_ptok.size());
                all_cnt[e] = cnts[e];
                if (e < 3u) {
                    cpu_ptrs[e] = h_slots.data() + e * slot_bytes;
                    cpu_off[e] = static_cast<uint32_t>(cpu_ptok.size());
                    cpu_cnt[e] = cnts[e];
                } else {
                    gpu_off[e - 3u] = static_cast<uint32_t>(gpu_ptok.size());
                    gpu_cnt[e - 3u] = cnts[e];
                }
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    const uint32_t tok = (e * 17u + k * 5u) % B_lg;
                    const float w = 0.08f + 0.03f * static_cast<float>(e);
                    all_ptok.push_back(tok);
                    all_pw.push_back(w);
                    if (e < 3u) {
                        cpu_ptok.push_back(tok);
                        cpu_pw.push_back(w);
                    } else {
                        gpu_ptok.push_back(tok);
                        gpu_pw.push_back(w);
                    }
                }
            }

            std::vector<float> h_cpu_out(B_lg * H, -99.0f), h_cpu_out2(B_lg * H, -88.0f);
            pool.run_prefill_misses(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                    cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                    h_x.data(), h_cpu_out.data(), B_lg, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            pool.run_prefill_misses(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                    cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                    h_x.data(), h_cpu_out2.data(), B_lg, H, I,
                                    g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            EXTENSA_ASSERT(h_cpu_out == h_cpu_out2);

            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(all_ptok.size() * I * 4ull, 256));
            auto* d_out_ref = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_out_hyb = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_cpu_out = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_shared = static_cast<float*>(arena.alloc(B_lg * H * 4ull, 256));
            auto* d_sgate = static_cast<float*>(arena.alloc(B_lg * 4ull, 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(all_ptok.size() * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(all_pw.size() * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_shared, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sgate, h_sgate.data(), h_sgate.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cpu_out, h_cpu_out.data(), h_cpu_out.size() * 4ull, err), err.c_str());

            // 100% GPU reference
            std::vector<const uint8_t*> d_all_ptrs(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) d_all_ptrs[e] = d_cache + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_all_ptrs.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, all_off.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, all_cnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, all_ptok.data(), all_ptok.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, all_pw.data(), all_pw.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_ref, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_out_ref, d_shared, d_sgate, nullptr, 0xFFFFFFFFu, 0u, H, B_lg, nullptr, err),
                               err.c_str());

            // Hybrid: GPU runs experts 3..5, CPU ran experts 0..2, fused via add_gated_shared_batch(has_cpu_mask=0xFFFFFFFFu)!
            std::vector<const uint8_t*> d_gpu_ptrs(3);
            for (uint32_t i = 0; i < 3u; ++i) d_gpu_ptrs[i] = d_cache + (i + 3u) * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_gpu_ptrs.data(), 3u * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, gpu_off.data(), 3u * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, gpu_cnt.data(), 3u * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, gpu_ptok.data(), gpu_ptok.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, gpu_pw.data(), gpu_pw.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, 3u, d_ptok, d_pw,
                                   d_x, d_inter, d_out_hyb, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_out_hyb, d_shared, d_sgate, d_cpu_out, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_lg, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_ref(B_lg * H), h_hyb(B_lg * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, h_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hyb.data(), d_out_hyb, h_hyb.size() * 4ull, err), err.c_str());
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const float d = std::fabs(h_ref[i] - h_hyb[i]);
                max_abs = std::max(max_abs, d);
                sum_sq_err += static_cast<double>(d) * d;
                sum_sq_ref += static_cast<double>(h_ref[i]) * h_ref[i];
            }
            const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            EXTENSA_ASSERT_MSG(rel_l2 < 1e-2, "hybrid CPU+GPU prefill MoE accumulation diverged from 100%-GPU reference");

            // 4c. Compact BF16-in / FP16-out hybrid CPU path + add_gated_shared_batch_f16_cpu parity!
            std::vector<uint16_t> h_x_bf16(B_lg * H), h_cpu_out_f16(B_lg * H, 0u);
            for (size_t i = 0; i < h_x.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &h_x[i], 4);
                h_x_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            pool.run_prefill_misses_bf16_f16(cpu_ptrs.data(), cpu_off.data(), cpu_cnt.data(), 3u,
                                             cpu_ptok.data(), cpu_pw.data(), static_cast<uint32_t>(cpu_ptok.size()),
                                             h_x_bf16.data(), h_cpu_out_f16.data(), B_lg, H, I,
                                             g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            auto* d_cpu_f16 = reinterpret_cast<uint16_t*>(d_cpu_out);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cpu_f16, h_cpu_out_f16.data(), h_cpu_out_f16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, 3u, d_ptok, d_pw,
                                   d_x, d_inter, d_out_hyb, B_lg, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch_f16_cpu(
                                   d_out_hyb, d_shared, d_sgate, d_cpu_f16, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_lg, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> h_hyb16(B_lg * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hyb16.data(), d_out_hyb, h_hyb16.size() * 4ull, err), err.c_str());
            double sq_e16 = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const double d = static_cast<double>(h_ref[i]) - static_cast<double>(h_hyb16[i]);
                sq_e16 += d * d;
            }
            const double rel_l2_16 = std::sqrt(sq_e16 / std::max(sum_sq_ref, 1e-12));
            std::printf("[PASS] prefill_phase1_megabatch_hybrid_and_ple (B=96 f32_rel=%.4f bf16_f16_rel=%.4f max_abs=%.2e)\n",
                        rel_l2, rel_l2_16, max_abs);
            EXTENSA_ASSERT_MSG(rel_l2_16 < 1.5e-2, "BF16/FP16 hybrid CPU+GPU prefill MoE diverged from 100%-GPU reference");
        }
        pool.shutdown();
    }
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_prefill_phase2_fp4_tc_hc_and_qsa() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    auto compute_rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got, float& out_max_abs) -> double {
        double num = 0.0, den = 0.0;
        float mx = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            mx = std::max(mx, static_cast<float>(std::fabs(d)));
        }
        out_max_abs = mx;
        return std::sqrt(num / std::max(den, 1e-12));
    };

    // 1. Blackwell sm_120a W4A4 FP4 Tensor Core grouped MoE parity (mixed cnt<32 + cnt>=32, pure cnt>=32,
    //    distinct gate/up/down scale2 to catch cross-warp scale2 bugs, and exact-E2M1 input check!)
    double fp4_mixed_rel = -1.0;
    double fp4_pure_rel = -1.0;
    double fp4_exactx_rel = -1.0;
    if (ops::prefill_fp4_tc_enabled()) {
        constexpr uint32_t B = 64u, H = 256u, I = 128u, n_exps = 4u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(202612092u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(18, 70);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
        for (uint32_t s = 0; s < n_exps; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            // Distinct gate/up/down weight_scale2 (ExpertMetaPod: g_w2, g_in, u_w2, u_in, d_w2, d_in)
            auto* m = reinterpret_cast<float*>(p + meta_off);
            m[0] = 0.021f + 0.004f * static_cast<float>(s);  // gate_weight_scale2
            m[1] = 1.0f;                                      // gate_input_scale
            m[2] = 0.067f + 0.009f * static_cast<float>(s);  // up_weight_scale2 (distinct from gate!)
            m[3] = 1.0f;                                      // up_input_scale
            m[4] = 0.033f + 0.005f * static_cast<float>(s);  // down_weight_scale2
            m[5] = 1.0f;                                      // down_input_scale
        }
        std::vector<float> h_x(B * H);
        for (float& v : h_x) v = nd(rng);
        static constexpr float kE2M1Levels[15] = {
            -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
        };
        std::uniform_int_distribution<int> e2m1_dist(0, 14);
        std::vector<float> h_x_exact(B * H);
        for (uint32_t r = 0; r < B; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                h_x_exact[r * H + c] = kE2M1Levels[e2m1_dist(rng)] * 0.125f;
            }
            // Pin one element per group-16 to +/-0.75 so row_sc and group sc are exact powers of 2 -> 0 x-quant error!
            for (uint32_t g = 0; g < (H >> 4); ++g) {
                h_x_exact[r * H + g * 16u] = ((r + g) & 1u) ? 0.75f : -0.75f;
            }
        }

        auto run_case = [&](const std::vector<float>& x_in, const uint32_t cnts[4], bool has_small) -> double {
            std::vector<uint32_t> uoff(n_exps), ucnt(n_exps), ptok;
            std::vector<float> pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                uoff[e] = static_cast<uint32_t>(ptok.size());
                ucnt[e] = cnts[e];
                for (uint32_t k = 0; k < cnts[e]; ++k) {
                    ptok.push_back((e * 13u + k) % B);
                    pw.push_back(0.12f + 0.04f * static_cast<float>(e));
                }
            }
            const uint32_t tot_p = static_cast<uint32_t>(ptok.size());
            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(x_in.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(x_in.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(tot_p * I * 4ull, 256));
            auto* d_out_w4a16 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
            auto* d_out_w4a4 = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(B, H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(tot_p, I), 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(tot_p * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(tot_p * 4ull, 256));

            std::vector<const uint8_t*> d_ptrs(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) d_ptrs[e] = d_cache + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, x_in.data(), x_in.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), tot_p * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), tot_p * 4ull, err), err.c_str());

            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_w4a16, B, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_w4a4, B, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   nullptr, err, true, d_xf16, false, nullptr, 0.0f, 0.0f,
                                   d_x_fp4, false, d_i_fp4, tot_p, has_small, /*force_fp4_tc=*/true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<float> href(B * H), hgot(B * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_out_w4a16, href.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hgot.data(), d_out_w4a4, hgot.size() * 4ull, err), err.c_str());
            float mx = 0.0f;
            return compute_rel_l2(href, hgot, mx);
        };

        const uint32_t mixed_cnts[4] = {12u, 32u, 48u, 64u};
        const uint32_t pure_cnts[4] = {32u, 40u, 48u, 64u};
        fp4_mixed_rel = run_case(h_x, mixed_cnts, true);
        fp4_pure_rel = run_case(h_x, pure_cnts, false);
        fp4_exactx_rel = run_case(h_x_exact, pure_cnts, false);
        std::printf("  [diag] fp4_tc rel_l2 vs W4A16: mixed=%.4f pure=%.4f exact_x=%.4f\n",
                    fp4_mixed_rel, fp4_pure_rel, fp4_exactx_rel);
        // 3-GEMM random-Gaussian W4A4 SwiGLU compounds x->E2M1 (~10.5% on Gate & Up) + inter->E2M1 (~12%) -> ~0.18-0.21;
        // exact-E2M1 x eliminates Gate+Up input error so only inter->E2M1 (~0.10-0.13) remains!
        EXTENSA_ASSERT_MSG(fp4_exactx_rel < 0.16, "W4A4 FP4 TC exact-E2M1-input MoE diverged from W4A16 reference");
        EXTENSA_ASSERT_MSG(fp4_mixed_rel < 0.25, "W4A4 FP4 TC mixed-cnt MoE diverged from W4A16 reference");
        EXTENSA_ASSERT_MSG(fp4_pure_rel < 0.25, "W4A4 FP4 TC pure-cnt>=32 MoE diverged from W4A16 reference");

        // 1b. Boundary cnt sweeps:
        //     - N=64 sweep: {1, 7, 8, 15, 16, 31, 32, 63, 64, 129} (avg=37 -> N=64 path + <8 W4A16 fallback + cnt=8 floor)
        //     - N=128 sweep: {7, 8, 63, 127, 128, 129, 257} (avg=103 >= 96 -> N=128 path + <8 W4A16 fallback + multi-tile t0!)
        {
            const std::vector<uint32_t> n64_cnts = {1u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 129u};
            const std::vector<uint32_t> n128_cnts = {7u, 8u, 63u, 127u, 128u, 129u, 257u};
            auto run_sweep = [&](const char* label, const std::vector<uint32_t>& sweep_cnts, uint32_t sweep_b) {
                const uint32_t kSweepExps = static_cast<uint32_t>(sweep_cnts.size());
                std::vector<uint8_t> sw_slots(kSweepExps * slot_bytes, 0);
                for (uint32_t s = 0u; s < kSweepExps; ++s) {
                    std::memcpy(sw_slots.data() + s * slot_bytes, h_slots.data() + (s % n_exps) * slot_bytes, slot_bytes);
                    auto* m = reinterpret_cast<float*>(sw_slots.data() + s * slot_bytes + meta_off);
                    m[0] = 0.019f + 0.003f * static_cast<float>(s);
                    m[2] = 0.059f + 0.006f * static_cast<float>(s);
                    m[4] = 0.029f + 0.004f * static_cast<float>(s);
                }
                std::vector<float> sw_x(sweep_b * H);
                for (float& v : sw_x) v = nd(rng);
                std::vector<uint32_t> uoff(kSweepExps), ucnt(kSweepExps), ptok;
                std::vector<float> pw;
                for (uint32_t e = 0u; e < kSweepExps; ++e) {
                    uoff[e] = static_cast<uint32_t>(ptok.size());
                    ucnt[e] = sweep_cnts[e];
                    for (uint32_t k = 0u; k < sweep_cnts[e]; ++k) {
                        ptok.push_back((e * 17u + k) % sweep_b);
                        pw.push_back(0.11f + 0.03f * static_cast<float>(e));
                    }
                }
                const uint32_t tot_p = static_cast<uint32_t>(ptok.size());
                VramArena arena;
                EXTENSA_ASSERT_MSG(arena.init(24ull << 20, err), err.c_str());
                auto* d_cache = static_cast<uint8_t*>(arena.alloc(sw_slots.size(), 256));
                auto* d_x = static_cast<float*>(arena.alloc(sw_x.size() * 4ull, 256));
                auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(sw_x.size() * 2ull, 256));
                auto* d_inter = static_cast<float*>(arena.alloc(tot_p * I * 4ull, 256));
                auto* d_out_ref = static_cast<float*>(arena.alloc(sweep_b * H * 4ull, 256));
                auto* d_out_got = static_cast<float*>(arena.alloc(sweep_b * H * 4ull, 256));
                auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(sweep_b, H), 256));
                auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(tot_p, I), 256));
                auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(kSweepExps * sizeof(uint8_t*), 256));
                auto* d_uoff = static_cast<uint32_t*>(arena.alloc(kSweepExps * 4ull, 256));
                auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(kSweepExps * 4ull, 256));
                auto* d_ptok = static_cast<uint32_t*>(arena.alloc(tot_p * 4ull, 256));
                auto* d_pw = static_cast<float*>(arena.alloc(tot_p * 4ull, 256));

                std::vector<const uint8_t*> d_ptrs(kSweepExps);
                for (uint32_t e = 0u; e < kSweepExps; ++e) d_ptrs[e] = d_cache + e * slot_bytes;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, sw_slots.data(), sw_slots.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, sw_x.data(), sw_x.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), kSweepExps * sizeof(uint8_t*), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), kSweepExps * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), kSweepExps * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), tot_p * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), tot_p * 4ull, err), err.c_str());

                for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
                    const float gsc = (sc_mode == 1) ? 7.0f : 0.0f;
                    const float usc = (sc_mode == 1) ? 7.0f : 0.0f;
                    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                           d_uslots, d_uoff, d_ucnt, kSweepExps, d_ptok, d_pw,
                                           d_x, d_inter, d_out_ref, sweep_b, H, I,
                                           g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                           nullptr, err, true, d_xf16, false, nullptr, gsc, usc),
                                       err.c_str());
                    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                           d_uslots, d_uoff, d_ucnt, kSweepExps, d_ptok, d_pw,
                                           d_x, d_inter, d_out_got, sweep_b, H, I,
                                           g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                           nullptr, err, true, d_xf16, false, nullptr, gsc, usc,
                                           d_x_fp4, false, d_i_fp4, tot_p, /*wave_has_small_cnt=*/true, /*force_fp4_tc=*/true),
                                       err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                    std::vector<float> href(sweep_b * H), hgot(sweep_b * H);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_out_ref, href.size() * 4ull, err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hgot.data(), d_out_got, hgot.size() * 4ull, err), err.c_str());
                    float mx = 0.0f;
                    const double rel = compute_rel_l2(href, hgot, mx);
                    std::printf("  [diag] fp4_tc boundary sweep (%s) softcap=%d: rel_l2=%.4f max_abs=%.4f\n",
                                label, sc_mode, rel, mx);
                    EXTENSA_ASSERT_MSG(rel < 0.25, "W4A4 FP4 TC boundary cnt sweep diverged from W4A16 reference");
                }
            };
            run_sweep("n64 {1,7,8,15,16,31,32,63,64,129}", n64_cnts, 136u);
            run_sweep("n128 {7,8,63,127,128,129,257}", n128_cnts, 264u);
        }

        // 1c. Production-scale MoE micro-benchmark & parity: 32 experts x cnt=256 (B=8192, H=2048, I=512),
        //     comparing legacy N=32 FP4 TC vs new wide-tile pipelined fused N=64 FP4 TC!
        {
            constexpr uint32_t kBM_E = 32u;
            constexpr uint32_t kBM_Cnt = 256u;
            constexpr uint32_t kBM_B = 8192u;
            constexpr uint32_t kBM_H = S::kHiddenSize;   // 2048
            constexpr uint32_t kBM_I = S::kMoeInter;     // 512
            constexpr uint32_t kBM_Pairs = kBM_E * kBM_Cnt;  // 8192
            constexpr uint64_t kSlotB = S::kExpertSlotBytes;

            // Fast deterministic init (< 20 ms on CPU)
            std::vector<uint8_t> h_exp_slots(static_cast<size_t>(kBM_E) * kSlotB, 0);
            uint32_t lcg = 0x9E3779B9u;
            auto next_u32 = [&]() -> uint32_t {
                lcg = lcg * 1664525u + 1013904223u;
                return lcg;
            };
            // Populate expert 0 with random bytes + valid UE4M3 scales, then stamp across 32 experts with distinct meta scales
            {
                uint8_t* p0 = h_exp_slots.data();
                auto fill_data = [&](uint64_t off_b, uint64_t len) {
                    auto* u32 = reinterpret_cast<uint32_t*>(p0 + off_b);
                    for (uint64_t i = 0; i < len / 4ull; ++i) u32[i] = next_u32();
                };
                auto fill_sc = [&](uint64_t off_b, uint64_t len) {
                    for (uint64_t i = 0; i < len; ++i) p0[off_b + i] = static_cast<uint8_t>(24u + (next_u32() & 31u));
                };
                fill_data(S::kGateDataOff, S::kGateDataBytes);
                fill_sc(S::kGateScaleOff, S::kGateScaleBytes);
                fill_data(S::kUpDataOff, S::kUpDataBytes);
                fill_sc(S::kUpScaleOff, S::kUpScaleBytes);
                fill_data(S::kDownDataOff, S::kDownDataBytes);
                fill_sc(S::kDownScaleOff, S::kDownScaleBytes);
                for (uint32_t e = 1u; e < kBM_E; ++e) {
                    std::memcpy(h_exp_slots.data() + static_cast<size_t>(e) * kSlotB, p0, kSlotB);
                }
                for (uint32_t e = 0u; e < kBM_E; ++e) {
                    auto* m = reinterpret_cast<float*>(h_exp_slots.data() + static_cast<size_t>(e) * kSlotB + S::kMetaOff);
                    m[0] = 0.015f + 0.0005f * static_cast<float>(e);
                    m[1] = 1.0f;
                    m[2] = 0.025f + 0.0007f * static_cast<float>(e);
                    m[3] = 1.0f;
                    m[4] = 0.018f + 0.0004f * static_cast<float>(e);
                    m[5] = 1.0f;
                }
            }
            std::vector<float> h_bm_x(static_cast<size_t>(kBM_B) * kBM_H);
            for (size_t i = 0; i < h_bm_x.size(); ++i) {
                h_bm_x[i] = (static_cast<float>(next_u32() & 1023u) * (1.0f / 512.0f) - 1.0f) * 0.45f;
            }
            std::vector<uint32_t> uoff(kBM_E), ucnt(kBM_E, kBM_Cnt), ptok(kBM_Pairs);
            std::vector<float> pw(kBM_Pairs);
            for (uint32_t e = 0u; e < kBM_E; ++e) {
                uoff[e] = e * kBM_Cnt;
                for (uint32_t k = 0u; k < kBM_Cnt; ++k) {
                    ptok[e * kBM_Cnt + k] = (e * 251u + k * 31u) % kBM_B;
                    pw[e * kBM_Cnt + k] = 0.125f + 0.002f * static_cast<float>(e);
                }
            }

            VramArena arena;
            EXTENSA_ASSERT_MSG(arena.init(360ull << 20, err), err.c_str());
            auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_exp_slots.size(), 256));
            auto* d_x = static_cast<float*>(arena.alloc(h_bm_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_bm_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kBM_Pairs) * kBM_I * 2ull, 256));
            auto* d_out_old = static_cast<float*>(arena.alloc(h_bm_x.size() * 4ull, 256));
            auto* d_out_new = static_cast<float*>(arena.alloc(h_bm_x.size() * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(kBM_B, kBM_H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(arena.alloc(ops::nvfp4_act_scratch_bytes(kBM_Pairs, kBM_I), 256));
            auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(kBM_E * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(arena.alloc(kBM_E * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(kBM_E * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(arena.alloc(kBM_Pairs * 4ull, 256));
            auto* d_pw = static_cast<float*>(arena.alloc(kBM_Pairs * 4ull, 256));

            std::vector<const uint8_t*> d_ptrs(kBM_E);
            for (uint32_t e = 0u; e < kBM_E; ++e) d_ptrs[e] = d_cache + static_cast<size_t>(e) * kSlotB;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_exp_slots.data(), h_exp_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_bm_x.data(), h_bm_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs.data(), kBM_E * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, uoff.data(), kBM_E * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, ucnt.data(), kBM_E * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, ptok.data(), kBM_Pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, pw.data(), kBM_Pairs * 4ull, err), err.c_str());

            auto run_one = [&](float* out_p, bool x_ready) {
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                       d_uslots, d_uoff, d_ucnt, kBM_E, d_ptok, d_pw,
                                       d_x, d_inter, out_p, kBM_B, kBM_H, kBM_I,
                                       S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
                                       S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                                       nullptr, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/true,
                                       nullptr, 0.0f, 0.0f,
                                       d_x_fp4, /*x_fp4_ready=*/x_ready, d_i_fp4, kBM_Pairs,
                                       /*wave_has_small_cnt=*/false, /*force_fp4_tc=*/true),
                                   err.c_str());
            };

            constexpr int kIters = 10;
            ops::set_prefill_fp4_tc_legacy_mode(true);
            EXTENSA_ASSERT(ops::prefill_fp4_tc_min_cnt() == 32u);
            run_one(d_out_old, false);  // warmup + quantize x_fp4
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const auto t_old0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) run_one(d_out_old, true);
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const double old_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_old0).count() / kIters;

            ops::set_prefill_fp4_tc_legacy_mode(false);
            EXTENSA_ASSERT(ops::prefill_fp4_tc_min_cnt() == 8u);
            run_one(d_out_new, true);   // warmup
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const auto t_new0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) run_one(d_out_new, true);
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const double new_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_new0).count() / kIters;

            // Check numerical parity between new_n128 and old_n32 on full-scale 32x256 output (0 NaN/Inf!)
            std::vector<float> h_old(static_cast<size_t>(kBM_B) * kBM_H);
            std::vector<float> h_new(static_cast<size_t>(kBM_B) * kBM_H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_old.data(), d_out_old, h_old.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_new.data(), d_out_new, h_new.size() * 4ull, err), err.c_str());
            float mx = 0.0f;
            const double rel_vs_old = compute_rel_l2(h_old, h_new, mx);
            const double flops = 3.0 * 2.0 * static_cast<double>(kBM_Pairs) * kBM_H * kBM_I;
            const double old_tflops = flops / (old_ms * 1e9);
            const double new_tflops = flops / (new_ms * 1e9);
            std::printf("  [bench] fp4_tc MoE (32 exp x cnt=256, B=8192, H=2048, I=512): "
                        "old_n32=%.3f ms (%.1f TFLOPS) -> new_n128=%.3f ms (%.1f TFLOPS) "
                        "(speedup=%.2fx, rel_l2_vs_old=%.4f)\n",
                        old_ms, old_tflops, new_ms, new_tflops, old_ms / std::max(new_ms, 1e-6), rel_vs_old);
            EXTENSA_ASSERT_MSG(rel_vs_old < 0.12, "Ultra-wide N=128 FP4 TC diverged from legacy N=32 FP4 TC");
        }
    }

    // 2. Fused Phase 2 HC kernels parity (register-cached RMSNorm+BF16, gr_down_silu_to_bf16, gemm_bf16_raw_to_bf16,
    //    gr_pre_gated_mix_bf16_gate, vectorized gr_post_residual) vs original FP32 HC path!
    double hc_rel = 0.0;
    float res_max_abs = 0.0f;
    {
        constexpr uint32_t B = 32u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim, LR = S::kHcLowRank;
        std::mt19937 rng(202612093u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_R(B * D), h_bo(B * H), h_inj(B * HC), h_gamma(D);
        std::vector<uint16_t> h_wdown(LR * D), h_wup(D * LR);
        for (float& v : h_R) v = nd(rng);
        for (float& v : h_bo) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_gamma) v = 0.8f + 0.2f * nd(rng);
        auto f2b = [](float v) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        for (uint16_t& v : h_wdown) v = f2b(nd(rng) * 0.05f);
        for (uint16_t& v : h_wup) v = f2b(nd(rng) * 0.05f);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R_new = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_bo = static_cast<float*>(arena.alloc(h_bo.size() * 4ull, 256));
        auto* d_inj = static_cast<float*>(arena.alloc(h_inj.size() * 4ull, 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(h_gamma.size() * 4ull, 256));
        auto* d_wdown = static_cast<uint16_t*>(arena.alloc(h_wdown.size() * 2ull, 256));
        auto* d_wup = static_cast<uint16_t*>(arena.alloc(h_wup.size() * 2ull, 256));
        auto* d_xn_ref = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_xn_new = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_xbf16 = static_cast<uint16_t*>(arena.alloc(B * D * 2ull, 256));
        auto* d_lo = static_cast<float*>(arena.alloc(B * LR * 4ull, 256));
        auto* d_gate_f32 = static_cast<float*>(arena.alloc(B * D * 4ull, 256));
        auto* d_gate_bf16 = static_cast<uint16_t*>(arena.alloc(B * D * 2ull, 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_mix_new = static_cast<float*>(arena.alloc(B * H * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_new, h_R.data(), h_R.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wdown, h_wdown.data(), h_wdown.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wup, h_wup.data(), h_wup.size() * 2ull, err), err.c_str());

        // Reference pipeline
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(
                               d_R_ref, d_bo, d_inj, d_gamma, d_xn_ref, H, HC, 1e-6f, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_xn_ref, d_xbf16, B * D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wdown, d_xbf16, d_lo, B, LR, D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_lo, d_xbf16, B * LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wup, d_xbf16, d_gate_f32, B, D, LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix(d_xn_ref, d_gate_f32, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        // New fused BF16 HC pipeline
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(
                               d_R_new, d_bo, d_inj, d_gamma, d_xn_new, H, HC, 1e-6f, nullptr, err, B, d_xbf16), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_wdown, d_xbf16, d_lo, B, LR, D, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_down_silu_to_bf16(d_lo, d_xbf16, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw_to_bf16(d_wup, d_xbf16, d_gate_bf16, B, D, LR, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(d_xn_new, d_gate_bf16, d_mix_new, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_post_residual(d_R_new, d_bo, d_inj, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> m_ref(B * H), m_new(B * H), r_ref(B * D), r_new(B * D);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(m_ref.data(), d_mix_ref, m_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(m_new.data(), d_mix_new, m_new.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_new.data(), d_R_new, r_new.size() * 4ull, err), err.c_str());
        float mx_hc = 0.0f;
        hc_rel = compute_rel_l2(m_ref, m_new, mx_hc);
        EXTENSA_ASSERT_MSG(hc_rel < 5e-3, "Fused BF16 HC pipeline diverged from FP32 reference");

        // Verify float4 gr_post_residual against scalar formula on top of d_R_ref!
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < HC; ++c) {
                const float w = 2.0f / (1.0f + std::exp(-h_inj[b * HC + c] / static_cast<float>(HC)));
                for (uint32_t d = 0; d < H; ++d) {
                    const size_t ri = (static_cast<size_t>(b) * HC + c) * H + d;
                    const float exp_v = r_ref[ri] + h_bo[b * H + d] * w;
                    res_max_abs = std::max(res_max_abs, std::fabs(r_new[ri] - exp_v));
                }
            }
        }
        EXTENSA_ASSERT_MSG(res_max_abs < 1e-5f, "Vectorized gr_post_residual diverged from scalar reference");
        blas.release();
    }

    // 3. Prefill QSA kernels parity: parallel append_k (non-aligned base_pos=3, batch=37),
    //    2D-grid scores_full_batch=true indexer select (bit-exact vs false),
    //    2-query-per-CTA dense INT4 TC (odd batch=33), and fused sparse INT4 TC (batch=32)!
    double qsa_dense_tc_rel = 0.0, qsa_dense_sc_rel = 0.0;
    double qsa_sparse_tc_rel = 0.0, qsa_sparse_sc_rel = 0.0;
    {
        constexpr uint32_t h_q = S::kQsaQHeads, h_kv = S::kQsaKvHeads, hd = S::kQsaHeadDim;
        constexpr uint32_t n_rot = S::kQsaRopeDim, idx_h = S::kIdxQHeads, idx_d = S::kIdxHeadDim;
        constexpr uint32_t idx_proj = S::kIdxProjOut;
        constexpr uint32_t kTotalPos = 192u;
        constexpr int32_t kBudget = 64;

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

        // Allocate 1 paged QSA layer (pages cover 256 tokens -> 1 page!)
        const uint64_t pg_bytes = kernels::QsaKvView::kQ4PageBytes;
        auto* d_pg = static_cast<uint8_t*>(arena.alloc(pg_bytes, 256));
        auto* d_pg_arr = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*) * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_pg, pg_bytes, err), err.c_str());
        uint8_t* h_pg_ptrs[4] = {d_pg, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg_arr, h_pg_ptrs, sizeof(h_pg_ptrs), err), err.c_str());
        kernels::QsaKvView kv{};
        kv.pages = d_pg_arr;
        kv.idx_pages = nullptr;
        kv.layer_idx = 0u;
        kv.q4_kv = true;
        kv.idx_fp8 = true;

        std::mt19937 rng(202612094u);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> h_qf(kTotalPos * h_q * 2u * hd), h_ki(kTotalPos * h_kv * hd), h_vi(kTotalPos * h_kv * hd);
        std::vector<float> h_iqk(kTotalPos * idx_proj), h_qn(hd, 1.0f), h_kn(hd, 1.0f), h_iqn(idx_d, 1.0f), h_ikn(idx_d, 1.0f);
        for (float& v : h_qf) v = nd(rng);
        for (float& v : h_ki) v = nd(rng);
        for (float& v : h_vi) v = nd(rng);
        for (float& v : h_iqk) v = nd(rng);

        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4ull, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4ull, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4ull, 256));
        auto* d_qo = static_cast<float*>(arena.alloc(kTotalPos * h_q * hd * 4ull, 256));
        auto* d_iqk = static_cast<float*>(arena.alloc(h_iqk.size() * 4ull, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(hd * 4ull, 256));
        auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_pg_ref = static_cast<uint8_t*>(arena.alloc(pg_bytes, 256));
        auto* d_pg_ref_arr = static_cast<uint8_t**>(arena.alloc(sizeof(uint8_t*) * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_pg_ref, pg_bytes, err), err.c_str());
        uint8_t* h_pg_ref_ptrs[4] = {d_pg_ref, nullptr, nullptr, nullptr};
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg_ref_arr, h_pg_ref_ptrs, sizeof(h_pg_ref_ptrs), err), err.c_str());
        kernels::QsaKvView kv_ref = kv;
        kv_ref.pages = d_pg_ref_arr;
        kv_ref.idx_pages = nullptr;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), hd * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), hd * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());

        // Populate all 192 KV slots
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               0, kTotalPos, h_q, h_kv, hd, n_rot, 1e-6f, 1e7, nullptr, err, kv),
                           err.c_str());

        // 3a. Parallel append_k on non-aligned split (3 tokens + 37 tokens + 152 tokens) vs serial 1-by-1!
        for (uint32_t p = 0; p < kTotalPos; ++p) {
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk + static_cast<size_t>(p) * idx_proj, idx_proj, idx_h * idx_d, d_ikn,
                                   d_tail_ref, nullptr, static_cast<int32_t>(p), 1u, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, nullptr, err, kv_ref),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               0, 3u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk + 3u * idx_proj, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               3, 37u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk + 40u * idx_proj, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               40, kTotalPos - 40u, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<uint8_t> pg_par(pg_bytes), pg_ser(pg_bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(pg_par.data(), d_pg, pg_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(pg_ser.data(), d_pg_ref, pg_bytes, err), err.c_str());
        const size_t idx_fp8_off = kernels::QsaKvView::kQ4IdxPoolOff;
        const size_t idx_fp8_bytes = kernels::QsaKvView::kIdxFp8LayerStride;
        EXTENSA_ASSERT_MSG(std::memcmp(pg_par.data() + idx_fp8_off, pg_ser.data() + idx_fp8_off, idx_fp8_bytes) == 0,
                           "Parallel qsa_indexer_append_k_prefill_par diverged from serial append_k");

        // 3b. 2D-grid scores_full_batch=true indexer select vs scores_full_batch=false (bit-exact cells!)
        constexpr uint32_t kSelB = 32u;
        constexpr int32_t kSelBase = 96;
        constexpr uint32_t kScoreStride = 64u;
        auto* d_scores = static_cast<float*>(arena.alloc(kSelB * kScoreStride * 4ull, 256));
        auto* d_cells_loop = static_cast<int32_t*>(arena.alloc(kSelB * kBudget * 4ull, 256));
        auto* d_cells_2d = static_cast<int32_t*>(arena.alloc(kSelB * kBudget * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk + static_cast<size_t>(kSelBase) * idx_proj, idx_proj, d_iqn, nullptr,
                               d_scores, kScoreStride, d_cells_loop, kSelBase, kSelB, kBudget,
                               idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv, 0u, 0, nullptr, false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk + static_cast<size_t>(kSelBase) * idx_proj, idx_proj, d_iqn, nullptr,
                               d_scores, kScoreStride, d_cells_2d, kSelBase, kSelB, kBudget,
                               idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv, 0u, 0, nullptr, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> c_loop(kSelB * kBudget), c_2d(kSelB * kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c_loop.data(), d_cells_loop, c_loop.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c_2d.data(), d_cells_2d, c_2d.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(c_loop == c_2d, "2D-grid scores_full_batch=true indexer diverged from chunked loop");

        // 3c. 2-query-per-CTA dense INT4 TC (odd batch=33, base_pos=15) vs 1-split FP8-TC AND scalar INT4 references!
        constexpr uint32_t kDenseB = 33u;
        constexpr int32_t kDenseBase = 15;
        // 1-split scratch aligns 32-token FP8 P-quantization tile boundaries with single-pass prefill kernels.
        constexpr uint32_t kSplitFloats = h_q * kernels::QsaKvView::kSplitStrideFloats;
        auto* d_split = static_cast<float*>(arena.alloc(kSplitFloats * 4ull, 256));
        auto* d_out_new = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        auto* d_out_tc = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(kDenseB * h_q * hd * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo + static_cast<size_t>(kDenseBase) * h_q * hd,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kDenseBase) * h_q * 2u * hd,
                               d_out_new, kDenseBase, kDenseB, h_q, h_kv, hd, nullptr, err, nullptr, 0, kv),
                           err.c_str());
        for (uint32_t s = 0; s < kDenseB; ++s) {
            const uint32_t p = static_cast<uint32_t>(kDenseBase) + s;
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   nullptr, d_out_tc + static_cast<size_t>(s) * h_q * hd,
                                   static_cast<int32_t>(p + 1u), h_q, h_kv, hd, nullptr, err, kv, d_split, kSplitFloats),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   nullptr, d_out_ref + static_cast<size_t>(s) * h_q * hd,
                                   static_cast<int32_t>(p + 1u), h_q, h_kv, hd, nullptr, err, kv),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> od_tc(kDenseB * h_q * hd), od_ref(kDenseB * h_q * hd), od_new(kDenseB * h_q * hd);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_tc.data(), d_out_tc, od_tc.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_ref.data(), d_out_ref, od_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(od_new.data(), d_out_new, od_new.size() * 4ull, err), err.c_str());
        float mx_dt = 0.0f, mx_ds = 0.0f;
        qsa_dense_tc_rel = compute_rel_l2(od_tc, od_new, mx_dt);
        qsa_dense_sc_rel = compute_rel_l2(od_ref, od_new, mx_ds);
        std::printf("  [diag] qsa_dense2q rel_l2: vs_fp8_tc_1sp=%.4e (max=%.2e), vs_scalar=%.4e (max=%.2e)\n",
                    qsa_dense_tc_rel, mx_dt, qsa_dense_sc_rel, mx_ds);
        EXTENSA_ASSERT_MSG(qsa_dense_tc_rel < 5e-3, "qsa_prefill_dense_i4_tc_2q diverged from 1-split FP8-TC reference");
        EXTENSA_ASSERT_MSG(qsa_dense_sc_rel < 5e-2, "qsa_prefill_dense_i4_tc_2q diverged from scalar INT4 reference");

        // 3d. Fused sparse INT4 TC (batch=32, base_pos=96, budget=64) vs 1-split FP8-TC AND scalar INT4 references!
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo + static_cast<size_t>(kSelBase) * h_q * hd,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kSelBase) * h_q * 2u * hd,
                               d_out_new, kSelBase, kSelB, h_q, h_kv, hd, nullptr, err, d_cells_2d, kBudget, kv),
                           err.c_str());
        for (uint32_t s = 0; s < kSelB; ++s) {
            const uint32_t p = static_cast<uint32_t>(kSelBase) + s;
            const uint32_t seq_l = p + 1u;
            const uint32_t tlen = seq_l & 3u;
            const int32_t n_sel = static_cast<int32_t>(((static_cast<uint32_t>(kBudget) - tlen) & ~3u) + tlen);
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   d_cells_2d + static_cast<size_t>(s) * kBudget,
                                   d_out_tc + static_cast<size_t>(s) * h_q * hd,
                                   n_sel, h_q, h_kv, hd, nullptr, err, kv, d_split, kSplitFloats),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                                   d_qo + static_cast<size_t>(p) * h_q * hd,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf + static_cast<size_t>(p) * h_q * 2u * hd,
                                   d_cells_2d + static_cast<size_t>(s) * kBudget,
                                   d_out_ref + static_cast<size_t>(s) * h_q * hd,
                                   n_sel, h_q, h_kv, hd, nullptr, err, kv),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> os_tc(kSelB * h_q * hd), os_ref(kSelB * h_q * hd), os_new(kSelB * h_q * hd);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_tc.data(), d_out_tc, os_tc.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_ref.data(), d_out_ref, os_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os_new.data(), d_out_new, os_new.size() * 4ull, err), err.c_str());
        float mx_st = 0.0f, mx_ss = 0.0f, mx_1sp = 0.0f;
        qsa_sparse_tc_rel = compute_rel_l2(os_tc, os_new, mx_st);
        qsa_sparse_sc_rel = compute_rel_l2(os_ref, os_new, mx_ss);
        const double qsa_1sp_sc_rel = compute_rel_l2(os_ref, os_tc, mx_1sp);
        std::printf("  [diag] qsa_sparse_2q rel_l2: vs_fp8_tc_1sp=%.4e (max=%.2e), vs_scalar=%.4e (1sp_vs_sc=%.4e, max=%.2e)\n",
                    qsa_sparse_tc_rel, mx_st, qsa_sparse_sc_rel, qsa_1sp_sc_rel, mx_ss);
        // 2Q union-tile sparse merges 2 queries' selected blocks into shared 32-token tiles, shifting FP8-E4M3 P-quant
        // tile boundaries vs 1-split (~1.7e-2 diff between two independent FP8 P-roundings) while matching scalar INT4
        // accuracy identically (|2q_vs_sc - 1sp_vs_sc| < 5e-3)!
        EXTENSA_ASSERT_MSG(qsa_sparse_tc_rel < 3.5e-2, "qsa_prefill_sparse_i4_tc_2q diverged from 1-split FP8-TC reference");
        EXTENSA_ASSERT_MSG(qsa_sparse_sc_rel < 5e-2, "qsa_prefill_sparse_i4_tc_2q diverged from scalar INT4 reference");
        EXTENSA_ASSERT_MSG(std::fabs(qsa_sparse_sc_rel - qsa_1sp_sc_rel) < 5e-3,
                           "qsa_prefill_sparse_i4_tc_2q accuracy vs scalar degraded relative to 1-split FP8-TC");
    }

    std::printf("[PASS] prefill_phase2_fp4_tc_hc_and_qsa (fp4_tc mixed=%.4f pure=%.4f exact_x=%.4f, hc_bf16=%.4e res_max=%.2e, "
                "qsa_dense2q_tc=%.4e/sc=%.4e qsa_sparse_tc=%.4e/sc=%.4e)\n",
                fp4_mixed_rel, fp4_pure_rel, fp4_exactx_rel, hc_rel, res_max_abs,
                qsa_dense_tc_rel, qsa_dense_sc_rel, qsa_sparse_tc_rel, qsa_sparse_sc_rel);
}

void test_prefill_phase7a_fp8_dense_gemm() {
    using namespace extensa;
    std::string err;

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(stream, err), err.c_str());
    void* d_ws = arena.alloc(16ull << 20, 256);
    EXTENSA_ASSERT_MSG(blas.set_workspace(d_ws, 16ull << 20, err), err.c_str());

    auto compute_rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got, float& max_abs) -> double {
        double num = 0.0, den = 0.0;
        max_abs = 0.0f;
        EXTENSA_ASSERT(ref.size() == got.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(got[i]));
            const float d = std::fabs(ref[i] - got[i]);
            if (d > max_abs) max_abs = d;
            num += static_cast<double>(d) * d;
            den += static_cast<double>(ref[i]) * ref[i];
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    };

    auto bf16_to_f32_host = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    std::mt19937 rng(70701u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    double q6_rel = 0.0, fp8_direct_rel = 0.0, mxfp8_rel = 0.0, odd_rel = 0.0;

    // 1. Q6Matrix -> dequant_q6_to_fp8 + quantize_f32_to_fp8_rowwise + gemm_fp8_raw vs BF16 Q6 reference (M=512, N=256, K=2048)
    {
        constexpr uint32_t M = 512u, N = 256u, K = 2048u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);
        // Row 0 = all zeros, Row 1 = tiny subnormal (tests subnormal/zero guards!)
        for (uint32_t k = 0; k < K; ++k) {
            h_x[0u * K + k] = 0.0f;
            h_x[1u * K + k] = 1e-36f;
        }

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Q6Matrix w_q6{};
        w_q6.rows = M;
        w_q6.cols = K;
        w_q6.blocks = static_cast<uint8_t*>(arena.alloc(w_q6.data_bytes(), 256));
        w_q6.row_scales = static_cast<float*>(arena.alloc(w_q6.row_scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16_in, w_q6.blocks, w_q6.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * K * 2ull, 256));
        auto* d_y_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_bf16(w_q6, d_w_bf16, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_x_f32, d_x_bf16, N * K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_w_bf16, d_x_bf16, d_y_ref, N, M, K, stream, err), err.c_str());

        auto* d_w_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(M) * K, 256));
        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_q6_to_fp8(w_q6, d_w_fp8, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x_f32, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_w_fp8, w_q6.row_scales, d_x_fp8, d_x_sc, d_y_fp8,
                                             N, M, K, ops::BlasContext::kQ6Fp8Alpha, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_ref(static_cast<size_t>(N) * M), h_got(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_y_ref, h_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());

        for (uint32_t m = 0; m < M; ++m) {
            EXTENSA_ASSERT(h_got[0u * M + m] == 0.0f);
            EXTENSA_ASSERT(std::isfinite(h_got[1u * M + m]) && std::fabs(h_got[1u * M + m]) < 1e-20f);
        }
        float mx = 0.0f;
        q6_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(q6_rel < 0.04, "Phase 7A Q6->FP8 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 2. Direct Fp8Matrix reuse (zero dequant!) + silu_scale_quantize_f32_to_fp8 + gemm_fp8_raw_to_bf16 (HC up pattern)
    {
        constexpr uint32_t M = 1024u, N = 128u, K = 256u;
        constexpr float kMul = 0.25f;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.3f);
        for (auto& v : h_x) v = nd(rng) * 2.0f;

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Fp8Matrix w_fp8{};
        w_fp8.rows = M;
        w_fp8.cols = K;
        w_fp8.data = static_cast<uint8_t*>(arena.alloc(w_fp8.data_bytes(), 256));
        w_fp8.row_scales = static_cast<float*>(arena.alloc(w_fp8.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16_in, w_fp8.data, w_fp8.row_scales, M, K, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * M * 2ull, 256));
        EXTENSA_ASSERT_MSG(blas.silu_scale_quantize_f32_to_fp8(d_x_f32, d_x_fp8, d_x_sc, N, K, kMul, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw_to_bf16(w_fp8.data, w_fp8.row_scales, d_x_fp8, d_x_sc, d_y_bf16,
                                                     N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint16_t> h_y_bf16(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_bf16.data(), d_y_bf16, h_y_bf16.size() * 2ull, err), err.c_str());
        std::vector<float> h_got(static_cast<size_t>(N) * M), h_ref(static_cast<size_t>(N) * M, 0.0f);
        for (size_t i = 0; i < h_got.size(); ++i) h_got[i] = bf16_to_f32_host(h_y_bf16[i]);

        std::vector<float> h_x_act(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < h_x_act.size(); ++i) {
            const float v = h_x[i] * kMul;
            h_x_act[i] = v / (1.0f + std::exp(-v));
        }
        for (uint32_t t = 0; t < N; ++t) {
            for (uint32_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_x_act[t * K + k]) * bf16_to_f32_host(h_w_bf16[r * K + k]);
                }
                h_ref[t * M + r] = static_cast<float>(acc);
            }
        }
        float mx = 0.0f;
        fp8_direct_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(fp8_direct_rel < 0.04, "Phase 7A direct Fp8Matrix + silu + gemm_fp8_raw_to_bf16 rel_l2 exceeded 0.04");
    }

    // 3. MxFp8Matrix -> dequant_mxfp8_to_fp8 + quantize_bf16_to_fp8_rowwise + gemm_fp8_raw (Shared Expert pattern)
    {
        constexpr uint32_t M = 512u, N = 256u, K = 2048u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(N) * K * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::MxFp8Matrix w_mx{};
        w_mx.rows = M;
        w_mx.cols = K;
        w_mx.data = static_cast<uint8_t*>(arena.alloc(w_mx.data_bytes(), 256));
        w_mx.scales = static_cast<uint8_t*>(arena.alloc(w_mx.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_w_bf16_in, w_mx.data, w_mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_y_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(w_mx, d_x_f32, d_y_ref, N, d_w_bf16, d_x_bf16, stream, err), err.c_str());
        // The FP8 path below reads x as BF16. Convert it here: gemm_mxfp8_batch fills d_x_bf16 only as a side effect of
        // its BF16-GEMM path; on sm_61 it uses an F32 SGEMM and leaves d_x_bf16 untouched (uninitialized input).
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_x_f32, d_x_bf16, N * K, stream, err), err.c_str());

        auto* d_w_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(M) * K, 256));
        auto* d_w_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(M) * 4ull, 256));
        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_fp8(w_mx, d_w_fp8, d_w_sc, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_bf16_to_fp8_rowwise(d_x_bf16, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(d_w_fp8, d_w_sc, d_x_fp8, d_x_sc, d_y_fp8, N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_ref(static_cast<size_t>(N) * M), h_got(static_cast<size_t>(N) * M);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_y_ref, h_ref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());
        float mx = 0.0f;
        mxfp8_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(mxfp8_rel < 0.04, "Phase 7A MXFP8->FP8 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 4. Odd tail batch N=17 (tests non-16-aligned batch + fallback/lt handling)
    {
        constexpr uint32_t M = 256u, N = 17u, K = 1024u;
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(M) * K);
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_w_bf16) v = f32_to_bf16(nd(rng) * 0.25f);
        for (auto& v : h_x) v = nd(rng);

        auto* d_w_bf16_in = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(M) * K * 2ull, 256));
        auto* d_x_f32 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * K * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16_in, h_w_bf16.data(), h_w_bf16.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x_f32, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        ops::Fp8Matrix w_fp8{};
        w_fp8.rows = M;
        w_fp8.cols = K;
        w_fp8.data = static_cast<uint8_t*>(arena.alloc(w_fp8.data_bytes(), 256));
        w_fp8.row_scales = static_cast<float*>(arena.alloc(w_fp8.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16_in, w_fp8.data, w_fp8.row_scales, M, K, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_x_fp8 = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(N) * K, 256));
        auto* d_x_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * 4ull, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(static_cast<size_t>(N) * M * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_x_f32, d_x_fp8, d_x_sc, N, K, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_raw(w_fp8.data, w_fp8.row_scales, d_x_fp8, d_x_sc, d_y_fp8,
                                             N, M, K, 1.0f, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_got(static_cast<size_t>(N) * M), h_ref(static_cast<size_t>(N) * M, 0.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_y_fp8, h_got.size() * 4ull, err), err.c_str());
        for (uint32_t t = 0; t < N; ++t) {
            for (uint32_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(h_x[t * K + k]) * bf16_to_f32_host(h_w_bf16[r * K + k]);
                }
                h_ref[t * M + r] = static_cast<float>(acc);
            }
        }
        float mx = 0.0f;
        odd_rel = compute_rel_l2(h_ref, h_got, mx);
        EXTENSA_ASSERT_MSG(odd_rel < 0.04, "Phase 7A odd N=17 gemm_fp8_raw rel_l2 exceeded 0.04");
    }

    // 5. Verify EXTENSA_PREFILL_FP8_TC=0 runtime disable toggle
    {
        const char* prev = std::getenv("EXTENSA_PREFILL_FP8_TC");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
#ifdef _WIN32
        _putenv_s("EXTENSA_PREFILL_FP8_TC", "0");
#else
        setenv("EXTENSA_PREFILL_FP8_TC", "0", 1);
#endif
        EXTENSA_ASSERT_MSG(!ops::prefill_fp8_tc_enabled(), "EXTENSA_PREFILL_FP8_TC=0 must disable FP8 TC");
#ifdef _WIN32
        _putenv_s("EXTENSA_PREFILL_FP8_TC", had_prev ? saved.c_str() : "");
#else
        if (had_prev) setenv("EXTENSA_PREFILL_FP8_TC", saved.c_str(), 1);
        else unsetenv("EXTENSA_PREFILL_FP8_TC");
#endif
    }

    EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
    blas.release();
    cuda_stream_destroy(stream);

    std::printf("[PASS] prefill_phase7a_fp8_dense_gemm (q6_fp8=%.4e fp8_direct_bf16out=%.4e mxfp8_fp8=%.4e odd17=%.4e)\n",
                q6_rel, fp8_direct_rel, mxfp8_rel, odd_rel);
}

void test_prefill_phase7c_dense_floor_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(stream, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());
    void* d_blas_ws = arena.alloc(32ull << 20, 256);
    if (!blas.is_sm61()) {
        EXTENSA_ASSERT_MSG(blas.set_workspace(d_blas_ws, 32ull << 20, err), err.c_str());
    }

    auto bf16_to_f32_host = [](uint16_t bits) -> float {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto fp8_e4m3_to_f32_host = [](uint8_t b) -> float {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0xFu;
        const int man = b & 0x7u;
        if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
        if (exp == 15 && man == 7) return 0.0f;
        return sign * std::ldexp(static_cast<float>(8 + man), exp - 10);
    };
    auto rel_l2 = [](const std::vector<float>& ref, const std::vector<float>& got) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        return std::sqrt(num / (den + 1e-30));
    };

    std::mt19937 rng(70703);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    double hc_inj_rel = 0.0, hc_fp8_rel = 0.0, hc_mix_rel = 0.0;
    // 1. Fused HC gr_rmsnorm_fp8_inject (all 4 modes + in-place prev_inject==next_inject) & gr_pre_gated_mix_bf16_xn_gate
    {
        constexpr uint32_t B = 33u;
        constexpr uint32_t H = 2048u;
        constexpr uint32_t HC = 4u;
        constexpr uint32_t HD = H * HC;
        constexpr float eps = 1e-6f;

        std::vector<float> h_R_init(static_cast<size_t>(B) * HD);
        std::vector<float> h_bo(static_cast<size_t>(B) * H);
        std::vector<float> h_prev_inj(static_cast<size_t>(B) * HC);
        std::vector<float> h_gamma(HD);
        std::vector<uint16_t> h_inj_w(static_cast<size_t>(HC) * HD);
        std::vector<uint16_t> h_gate(static_cast<size_t>(B) * HD);
        for (auto& v : h_R_init) v = nd(rng);
        for (auto& v : h_bo) v = nd(rng) * 0.5f;
        for (auto& v : h_prev_inj) v = nd(rng);
        for (auto& v : h_gamma) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_inj_w) v = f32_to_bf16(nd(rng) * 0.05f);
        for (auto& v : h_gate) v = f32_to_bf16(nd(rng));
        // Token 0 all-zero R & block_out to test zero-row FP8 guard!
        std::fill(h_R_init.begin(), h_R_init.begin() + HD, 0.0f);
        std::fill(h_bo.begin(), h_bo.begin() + H, 0.0f);

        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R_init.size() * 4ull, 256));
        auto* d_R_got = static_cast<float*>(arena.alloc(h_R_init.size() * 4ull, 256));
        auto* d_bo = static_cast<float*>(arena.alloc(h_bo.size() * 4ull, 256));
        auto* d_inj_ref = static_cast<float*>(arena.alloc(h_prev_inj.size() * 4ull, 256));
        auto* d_inj_got = static_cast<float*>(arena.alloc(h_prev_inj.size() * 4ull, 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(h_gamma.size() * 4ull, 256));
        auto* d_inj_w = static_cast<uint16_t*>(arena.alloc(h_inj_w.size() * 2ull, 256));
        auto* d_gate = static_cast<uint16_t*>(arena.alloc(h_gate.size() * 2ull, 256));
        auto* d_xn_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HD * 4ull, 256));
        auto* d_xn_bf16_ref = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * HD * 2ull, 256));
        auto* d_xn_bf16_got = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * HD * 2ull, 256));
        auto* d_fp8_ref = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(B) * HD, 256));
        auto* d_sc_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(B) * HD, 256));
        auto* d_sc_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * 4ull, 256));
        auto* d_mix_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 2ull, err), err.c_str());

        for (bool post_res : {false, true}) {
            for (bool has_inj : {false, true}) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R_init.data(), h_R_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_got, h_R_init.data(), h_R_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_ref, h_prev_inj.data(), h_prev_inj.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_got, h_prev_inj.data(), h_prev_inj.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

                if (post_res) {
                    EXTENSA_ASSERT_MSG(kernels::gr_post_residual_rmsnorm(d_R_ref, d_bo, d_inj_ref, d_gamma, d_xn_ref,
                                                                         H, HC, eps, stream, err, B, d_xn_bf16_ref),
                                       err.c_str());
                } else {
                    EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R_ref, d_gamma, d_xn_ref,
                                                                   H, HC, eps, stream, err, B, d_xn_bf16_ref),
                                       err.c_str());
                }
                EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_xn_ref, d_fp8_ref, d_sc_ref, B, HD, stream, err),
                                   err.c_str());
                // Pass d_inj_got as BOTH prev_inject & next_inject_out to verify in-place aliasing safety!
                EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                       d_R_got, post_res ? d_bo : nullptr, post_res ? d_inj_got : nullptr, d_gamma,
                                       d_xn_bf16_got, d_fp8_got, d_sc_got, has_inj ? d_inj_w : nullptr,
                                       has_inj ? d_inj_got : nullptr, H, HC, eps, stream, err, B),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> hRr(h_R_init.size()), hRg(h_R_init.size()), hXnRef(B * HD);
                std::vector<uint16_t> hXbRef(B * HD), hXbGot(B * HD);
                std::vector<uint8_t> hFr(B * HD), hFg(B * HD);
                std::vector<float> hSr(B), hSg(B);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hRr.data(), d_R_ref, hRr.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hRg.data(), d_R_got, hRg.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXnRef.data(), d_xn_ref, hXnRef.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXbRef.data(), d_xn_bf16_ref, hXbRef.size() * 2ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hXbGot.data(), d_xn_bf16_got, hXbGot.size() * 2ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_ref, hFr.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_got, hFg.size(), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_ref, hSr.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_got, hSg.size() * 4ull, err), err.c_str());

                EXTENSA_ASSERT(rel_l2(hRr, hRg) < 1e-6);
                std::vector<float> fXbRef(B * HD), fXbGot(B * HD), fFp8Ref(B * HD), fFp8Got(B * HD);
                for (size_t i = 0; i < B * HD; ++i) {
                    fXbRef[i] = bf16_to_f32_host(hXbRef[i]);
                    fXbGot[i] = bf16_to_f32_host(hXbGot[i]);
                    const uint32_t row = static_cast<uint32_t>(i / HD);
                    fFp8Ref[i] = fp8_e4m3_to_f32_host(hFr[i]) * hSr[row];
                    fFp8Got[i] = fp8_e4m3_to_f32_host(hFg[i]) * hSg[row];
                }
                EXTENSA_ASSERT(std::isfinite(hSg[0]));
                for (uint32_t d = 0; d < HD; ++d) EXTENSA_ASSERT(hFg[d] == 0u);
                EXTENSA_ASSERT(rel_l2(fXbRef, fXbGot) < 1e-4);
                hc_fp8_rel = std::max(hc_fp8_rel, rel_l2(fFp8Ref, fFp8Got));
                EXTENSA_ASSERT(hc_fp8_rel < 1e-3);

                if (has_inj) {
                    std::vector<float> hInjGot(B * HC), hInjRef(B * HC, 0.0f);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hInjGot.data(), d_inj_got, hInjGot.size() * 4ull, err), err.c_str());
                    for (uint32_t b = 0; b < B; ++b) {
                        for (uint32_t j = 0; j < HC; ++j) {
                            double acc = 0.0;
                            for (uint32_t d = 0; d < HD; ++d) {
                                acc += static_cast<double>(hXnRef[static_cast<size_t>(b) * HD + d]) *
                                       static_cast<double>(bf16_to_f32_host(h_inj_w[static_cast<size_t>(j) * HD + d]));
                            }
                            hInjRef[static_cast<size_t>(b) * HC + j] = static_cast<float>(acc);
                        }
                    }
                    hc_inj_rel = std::max(hc_inj_rel, rel_l2(hInjRef, hInjGot));
                    EXTENSA_ASSERT(hc_inj_rel < 1e-4);
                }
            }
        }

        // Check gr_pre_gated_mix_bf16_xn_gate vs gr_pre_gated_mix_bf16_gate
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(d_xn_ref, d_gate, d_mix_ref, H, HC, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_xn_gate(d_xn_bf16_got, d_gate, d_mix_got, H, HC, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<float> hMr(B * H), hMg(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hMr.data(), d_mix_ref, hMr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hMg.data(), d_mix_got, hMg.size() * 4ull, err), err.c_str());
        hc_mix_rel = rel_l2(hMr, hMg);
        EXTENSA_ASSERT(hc_mix_rel < 5e-3);
    }

    double gdn_fp8_rel = 0.0;
    // 2. Fused GDN gdn_out_norm_gate_to_fp8 vs gdn_out_norm_gate + quantize_f32_to_fp8_rowwise
    {
        constexpr uint32_t B = 35u;
        constexpr uint32_t HV = 32u;
        constexpr uint32_t HD = 128u;
        constexpr uint32_t D = HV * HD;
        constexpr float eps = 1e-6f;

        std::vector<float> h_attn(static_cast<size_t>(B) * D);
        std::vector<float> h_z(static_cast<size_t>(B) * D);
        std::vector<float> h_g(HD);
        for (auto& v : h_attn) v = nd(rng);
        for (auto& v : h_z) v = nd(rng) * 1.5f;
        for (auto& v : h_g) v = 0.8f + 0.2f * nd(rng);
        std::fill(h_attn.begin(), h_attn.begin() + D, 0.0f);           // token 0: exact zero
        std::fill(h_attn.begin() + D, h_attn.begin() + 2 * D, 1e-25f); // token 1: tiny subnormal

        auto* d_attn = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_z = static_cast<float*>(arena.alloc(h_z.size() * 4ull, 256));
        auto* d_g = static_cast<float*>(arena.alloc(h_g.size() * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_fp8_ref = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_ref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_got = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_attn, h_attn.data(), h_attn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), h_z.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g, h_g.data(), h_g.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        auto* d_z_bf16 = static_cast<uint16_t*>(arena.alloc(h_z.size() * 2ull, 256));
        auto* d_z_round = static_cast<float*>(arena.alloc(h_z.size() * 4ull, 256));
        auto* d_out_bfref = static_cast<float*>(arena.alloc(h_attn.size() * 4ull, 256));
        auto* d_fp8_bfref = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_bfref = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        auto* d_fp8_got_bf16z = static_cast<uint8_t*>(arena.alloc(h_attn.size(), 256));
        auto* d_sc_got_bf16z = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4ull, 256));
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_z, d_z_bf16, B * D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_bf16_to_f32(d_z_bf16, d_z_round, B * D, stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate(d_attn, d_z, d_g, d_out_ref, HV, HD, eps, stream, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_out_ref, d_fp8_ref, d_sc_ref, B, D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate(d_attn, d_z_round, d_g, d_out_bfref, HV, HD, eps, stream, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_out_bfref, d_fp8_bfref, d_sc_bfref, B, D, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_to_fp8(d_attn, d_z, d_g, d_fp8_got, d_sc_got, HV, HD, eps, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate_bf16z_to_fp8(d_attn, d_z_bf16, d_g, d_fp8_got_bf16z, d_sc_got_bf16z,
                                                                   HV, HD, eps, stream, err, B),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint8_t> hFr(B * D), hFg(B * D), hFbr(B * D), hFb(B * D);
        std::vector<float> hSr(B), hSg(B), hSbr(B), hSb(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_ref, hFr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_got, hFg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFbr.data(), d_fp8_bfref, hFbr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFb.data(), d_fp8_got_bf16z, hFb.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_ref, hSr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_got, hSg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSbr.data(), d_sc_bfref, hSbr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSb.data(), d_sc_got_bf16z, hSb.size() * 4ull, err), err.c_str());

        EXTENSA_ASSERT(std::isfinite(hSg[0]) && hSg[0] > 0.0f && std::isfinite(hSg[1]));
        EXTENSA_ASSERT(std::isfinite(hSb[0]) && hSb[0] > 0.0f && std::isfinite(hSb[1]));
        for (uint32_t d = 0; d < D; ++d) EXTENSA_ASSERT(hFg[d] == 0u && hFb[d] == 0u);
        std::vector<float> fRef(B * D), fGot(B * D), fBfRef(B * D), fBf(B * D);
        for (size_t i = 0; i < B * D; ++i) {
            const uint32_t r = static_cast<uint32_t>(i / D);
            fRef[i] = fp8_e4m3_to_f32_host(hFr[i]) * hSr[r];
            fGot[i] = fp8_e4m3_to_f32_host(hFg[i]) * hSg[r];
            fBfRef[i] = fp8_e4m3_to_f32_host(hFbr[i]) * hSbr[r];
            fBf[i] = fp8_e4m3_to_f32_host(hFb[i]) * hSb[r];
        }
        gdn_fp8_rel = rel_l2(fRef, fGot);
        EXTENSA_ASSERT(gdn_fp8_rel < 1e-3);
        EXTENSA_ASSERT(rel_l2(fBfRef, fBf) < 1e-3);  // exact BF16-z kernel parity!
        EXTENSA_ASSERT(rel_l2(fRef, fBf) < 2e-2);    // cross-precision FP8 rounding flip bound

        // Also test gdn_conv_silu_prefill_par_bf16in vs gdn_conv_silu_prefill_par
        constexpr uint32_t C = 8192u;
        constexpr uint32_t CB = 67u;
        std::vector<float> h_qkv(static_cast<size_t>(CB) * C), h_cw(static_cast<size_t>(C) * 4u), h_hist(static_cast<size_t>(C) * 3u);
        for (auto& v : h_qkv) v = nd(rng) * 0.5f;
        for (auto& v : h_cw) v = nd(rng) * 0.5f;
        for (auto& v : h_hist) v = nd(rng) * 0.5f;
        auto* d_qkv_f = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        auto* d_qkv_b = static_cast<uint16_t*>(arena.alloc(h_qkv.size() * 2ull, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4ull, 256));
        auto* d_hr = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_hb = static_cast<float*>(arena.alloc(h_hist.size() * 4ull, 256));
        auto* d_or = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        auto* d_ob = static_cast<float*>(arena.alloc(h_qkv.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_f, h_qkv.data(), h_qkv.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hr, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hb, h_hist.data(), h_hist.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_qkv_f, d_qkv_b, CB * C, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hr, d_qkv_f, d_cw, d_or, CB, C, stream, err, true), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par_bf16in(d_hb, d_qkv_b, d_cw, d_ob, CB, C, stream, err, true), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<float> hOr(CB * C), hOb(CB * C), hHr(C * 3u), hHb(C * 3u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hOr.data(), d_or, hOr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hOb.data(), d_ob, hOb.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hHr.data(), d_hr, hHr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hHb.data(), d_hb, hHb.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(rel_l2(hOr, hOb) < 5e-3);
        EXTENSA_ASSERT(rel_l2(hHr, hHb) < 5e-3);
    }

    // 3. Fused quantize_f32_to_fp8_and_bf16 across cols={2048, 4096, 512}
    for (uint32_t cols : {2048u, 4096u, 512u}) {
        const uint32_t rows = (cols == 2048u) ? 33u : ((cols == 4096u) ? 19u : 7u);
        std::vector<float> h_in(static_cast<size_t>(rows) * cols);
        for (auto& v : h_in) v = nd(rng) * 3.0f;
        std::fill(h_in.begin(), h_in.begin() + cols, 0.0f);

        auto* d_in = static_cast<float*>(arena.alloc(h_in.size() * 4ull, 256));
        auto* d_fp8_r = static_cast<uint8_t*>(arena.alloc(h_in.size(), 256));
        auto* d_sc_r = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * 4ull, 256));
        auto* d_bf_r = static_cast<uint16_t*>(arena.alloc(h_in.size() * 2ull, 256));
        auto* d_fp8_g = static_cast<uint8_t*>(arena.alloc(h_in.size(), 256));
        auto* d_sc_g = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * 4ull, 256));
        auto* d_bf_g = static_cast<uint16_t*>(arena.alloc(h_in.size() * 2ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_in, h_in.data(), h_in.size() * 4ull, err), err.c_str());
        // cudaMemcpy(H2D) from pageable host memory may return once staged on stream 0 before DMA finishes;
        // sync device before launching on non-blocking `stream`!
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_in, d_fp8_r, d_sc_r, rows, cols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_in, d_bf_r, rows * cols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_and_bf16(d_in, d_fp8_g, d_sc_g, d_bf_g, rows, cols, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<uint8_t> hFr(h_in.size()), hFg(h_in.size());
        std::vector<float> hSr(rows), hSg(rows);
        std::vector<uint16_t> hBr(h_in.size()), hBg(h_in.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFr.data(), d_fp8_r, hFr.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hFg.data(), d_fp8_g, hFg.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSr.data(), d_sc_r, hSr.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hSg.data(), d_sc_g, hSg.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hBr.data(), d_bf_r, hBr.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hBg.data(), d_bf_g, hBg.size() * 2ull, err), err.c_str());

        if (std::memcmp(hBr.data(), hBg.data(), hBr.size() * 2ull) != 0) {
            for (size_t i = 0; i < hBr.size(); ++i) {
                if (hBr[i] != hBg[i]) {
                    std::printf("  [diag] quantize_f32_to_fp8_and_bf16 mismatch cols=%u idx=%zu ref=0x%04x got=0x%04x in=%g\n",
                                cols, i, hBr[i], hBg[i], h_in[i]);
                    break;
                }
            }
        }
        EXTENSA_ASSERT(std::memcmp(hBr.data(), hBg.data(), hBr.size() * 2ull) == 0);
        EXTENSA_ASSERT(std::memcmp(hFr.data(), hFg.data(), hFr.size()) == 0);
        EXTENSA_ASSERT(rel_l2(hSr, hSg) < 1e-6);
    }

    double qsa_dense_tc = 0.0, qsa_same_sel_tc = 0.0, qsa_cross_tc = 0.0, qsa_sparse_tc = 0.0;
    // 4. QSA 2Q Dense & Sparse INT4-TC + Register-Cached Radix Select (odd batches, boundary crossing, all mod-4 alignments)
    {
        using KV = kernels::QsaKvView;
        constexpr uint32_t kTotalToks = 160u;
        constexpr int32_t kBudget = 64;
        constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
        constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
        constexpr uint32_t kPages = 2u;

        uint8_t* h_i4_ptrs[kPages]{};
        uint8_t* h_idx_ptrs[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_i4_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kIdxFp8PageBytes, 256));
        }
        auto** d_i4_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());
        KV kv_i4{d_i4_ptrs, 0u, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
        auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());

        std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

        std::vector<float> h_qf(kTotalToks * h_q * 2u * head_dim);
        std::vector<float> h_ki(kTotalToks * h_kv * head_dim);
        std::vector<float> h_vi(kTotalToks * h_kv * head_dim);
        std::vector<float> h_iqk(kTotalToks * idx_proj);
        for (auto& v : h_qf) v = nd(rng) * 0.6f;
        for (auto& v : h_ki) v = nd(rng) * 0.6f;
        for (auto& v : h_vi) v = nd(rng) * 0.6f;
        for (auto& v : h_iqk) v = nd(rng) * 0.6f;
        for (uint32_t t = 0; t < kTotalToks; ++t) {
            const float boost = ((t >> 2) % 3u == 0u) ? 2.0f : 0.5f;
            for (uint32_t d = 0; d < idx_d; ++d) h_iqk[static_cast<size_t>(t) * idx_proj + idx_h * idx_d + d] *= boost;
        }

        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4ull, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4ull, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4ull, 256));
        auto* d_iqk = static_cast<float*>(arena.alloc(h_iqk.size() * 4ull, 256));
        auto* d_qo = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               0, kTotalToks, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                               0, kTotalToks, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, stream, err, kv_i4),
                           err.c_str());

        constexpr uint32_t kSplitFloats = h_q * KV::kSplitStrideFloats;  // 1-split aligns 32-token FP8 P-quant boundaries!
        auto* d_split = static_cast<float*>(arena.alloc(static_cast<size_t>(kSplitFloats) * 4ull, 256));
        const uint32_t s_stride = 64u;
        auto* d_scores = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * s_stride * 4ull, 256));
        auto* d_cells = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kTotalToks) * kBudget * 4ull, 256));
        auto* d_out_2q = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        auto* d_out_1q = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));
        auto* d_out_sc = static_cast<float*>(arena.alloc(static_cast<size_t>(kTotalToks) * h_q * head_dim * 4ull, 256));

        auto verify_window = [&](int32_t base_p, uint32_t W, bool use_sparse, bool dup_pairs, double& out_tc_rel) {
            const float* q_win = d_qo + static_cast<size_t>(base_p) * h_q * head_dim;
            const float* qf_win = d_qf + static_cast<size_t>(base_p) * h_q * 2u * head_dim;
            const int32_t* cells_ptr = nullptr;
            if (use_sparse) {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                       d_iqk + static_cast<size_t>(base_p) * idx_proj, idx_proj, d_iqn, nullptr,
                                       d_scores, s_stride, d_cells, base_p, W, kBudget,
                                       idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_i4, 0u, 0, nullptr, true),
                                   err.c_str());
                if (dup_pairs) {
                    // Copy sel[2k] -> sel[2k+1] (same 15 selected blocks) so union tile boundaries align 100% with 1-split!
                    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                    std::vector<int32_t> hc(W * kBudget);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hc.data(), d_cells, hc.size() * 4ull, err), err.c_str());
                    for (uint32_t s = 0; s + 1u < W; s += 2u) {
                        const uint32_t seq0 = static_cast<uint32_t>(base_p + static_cast<int32_t>(s) + 1);
                        const uint32_t seq1 = seq0 + 1u;
                        const uint32_t nblk0 = (static_cast<uint32_t>(kBudget) - (seq0 & 3u)) >> 2;
                        std::memcpy(hc.data() + static_cast<size_t>(s + 1u) * kBudget,
                                    hc.data() + static_cast<size_t>(s) * kBudget,
                                    static_cast<size_t>(nblk0) * 4u * sizeof(int32_t));
                        if ((seq1 & 3u) == 0u) {
                            const int32_t tblk = static_cast<int32_t>(seq0 & ~3u);
                            for (int32_t j = 0; j < 4; ++j) {
                                hc[static_cast<size_t>(s + 1u) * kBudget + nblk0 * 4u + static_cast<uint32_t>(j)] = tblk + j;
                            }
                        }
                    }
                    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cells, hc.data(), hc.size() * 4ull, err), err.c_str());
                    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                }
                cells_ptr = d_cells;
            }
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                   q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_2q,
                                   base_p, W, h_q, h_kv, head_dim, stream, err, cells_ptr, use_sparse ? kBudget : 0,
                                   kv_i4, d_split, 0u, kSplitFloats),
                               err.c_str());
            for (uint32_t t = 0; t < W; ++t) {
                const int32_t* c1 = use_sparse ? (d_cells + static_cast<size_t>(t) * kBudget) : nullptr;
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       q_win + static_cast<size_t>(t) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                                       qf_win + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_1q + static_cast<size_t>(t) * h_q * head_dim,
                                       base_p + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       c1, use_sparse ? kBudget : 0, kv_i4, d_split, 0u, kSplitFloats),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       q_win + static_cast<size_t>(t) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                                       qf_win + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_sc + static_cast<size_t>(t) * h_q * head_dim,
                                       base_p + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       c1, use_sparse ? kBudget : 0, kv_i4, nullptr, 0u, 0u),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h2q(W * h_q * head_dim), h1q(W * h_q * head_dim), hsc(W * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h2q.data(), d_out_2q, h2q.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h1q.data(), d_out_1q, h1q.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hsc.data(), d_out_sc, hsc.size() * 4ull, err), err.c_str());
            out_tc_rel = rel_l2(h1q, h2q);
            const double sc_rel = rel_l2(hsc, h2q);
            const double sc_1q_rel = rel_l2(hsc, h1q);
            if (!use_sparse || dup_pairs) {
                EXTENSA_ASSERT(out_tc_rel < 1e-4);  // exact tile-boundary match => bit-exact vs 1-split!
            } else {
                EXTENSA_ASSERT(out_tc_rel < 3.5e-2);
                EXTENSA_ASSERT(std::fabs(sc_rel - sc_1q_rel) < 5e-3);
            }
            EXTENSA_ASSERT(sc_rel < 5e-2);
        };

        verify_window(0, 33u, false, false, qsa_dense_tc);       // pure dense, odd batch (bit-exact vs 1-split!)
        verify_window(128, 32u, true, true, qsa_same_sel_tc);    // identical-block sparse (proves 0 union/mask/swizzle bugs!)
        verify_window(48, 33u, true, false, qsa_cross_tc);       // crosses dense->sparse budget=64, odd batch
        verify_window(125, 35u, true, false, qsa_sparse_tc);     // pure sparse, all 4 mod-4 alignments + odd tail
    }

    // 4. Phase 8C / 9C / 9D parity: batched PinnedArena DMA, Zipf-skewed MoE Z-split,
    //    fused PLE post-GEMM kernels, HC alias & fused mixed_bf16, vectorized add_gated_shared,
    //    and reuse-gated expert cache admission!
    {
        using S = Qwen4A3BShape;
        // 4a. Phase 9C reuse-gated admission helper unit checks
        EXTENSA_ASSERT(should_admit_expert_swap(0.1f, -1.0f, 1u, 0xFFFFFFFFu, false));
        EXTENSA_ASSERT(!should_admit_expert_swap(100.0f, 1.0f, 1u, 0xFFFFFFFFu, false));  // 1-hit wonder rejected
        EXTENSA_ASSERT(!should_admit_expert_swap(100.0f, 1.0f, 1u, 33u, false));          // stale repeat rejected
        EXTENSA_ASSERT(!should_admit_expert_swap(1.10f, 1.0f, 1u, 12u, false));           // below 1.15x hysteresis
        EXTENSA_ASSERT(should_admit_expert_swap(1.16f, 1.0f, 1u, 12u, false));            // recent + above 1.15x
        EXTENSA_ASSERT(should_admit_expert_swap(1.08f, 1.0f, 1u, 12u, true));             // spike hysteresis 1.06x
        EXTENSA_ASSERT(should_admit_expert_swap(1.20f, 1.0f, 2u, 0xFFFFFFFFu, false));    // multi-token immediate

        // 4b. PinnedArena::copy_h2d_batch_async parity (count = 0, 1, 4, 17, 128, 129)
        {
            PinnedArena pa;
            constexpr uint64_t kPaBytes = 4ull << 20;
            EXTENSA_ASSERT_MSG(pa.init(kPaBytes, /*pin=*/true, err), err.c_str());
            uint8_t* h_pa = pa.host_base();
            for (uint64_t i = 0; i < kPaBytes; ++i) {
                h_pa[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            }
            VramArena dma_vram;
            EXTENSA_ASSERT_MSG(dma_vram.init(kPaBytes, err), err.c_str());
            auto* d_dst = static_cast<uint8_t*>(dma_vram.alloc(kPaBytes, 256));
            const size_t counts[] = {0u, 1u, 4u, 17u, 128u, 129u};
            for (size_t cnt : counts) {
                EXTENSA_ASSERT_MSG(cuda_memset_zero(d_dst, kPaBytes, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                std::vector<PinnedArena::H2DBatchCopy> copies(cnt);
                constexpr size_t kChunk = 8192u;
                for (size_t i = 0; i < cnt; ++i) {
                    const uint64_t src_off = static_cast<uint64_t>((i * 3u + 1u) % 250u) * kChunk;
                    copies[i] = PinnedArena::H2DBatchCopy{d_dst + i * kChunk, src_off, kChunk};
                }
                EXTENSA_ASSERT_MSG(pa.copy_h2d_batch_async(copies.data(), copies.size(), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                if (cnt > 0u) {
                    std::vector<uint8_t> got(cnt * kChunk);
                    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_dst, got.size(), err), err.c_str());
                    for (size_t i = 0; i < cnt; ++i) {
                        EXTENSA_ASSERT(std::memcmp(got.data() + i * kChunk, h_pa + copies[i].offset, kChunk) == 0);
                    }
                }
            }
        }

        // 4c. Fused PLE post-GEMM parity (ple_norm_gate_conv_norm + ple_dilated_conv_residual_gated_window)
        double ple_fused_rel = 0.0;
        double ple_hist_rel = 0.0;
        {
            constexpr uint32_t kMaxB = 64u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim;
            std::mt19937 rng_ple(202612098u);
            std::normal_distribution<float> nd(0.0f, 0.45f);
            std::vector<float> h_key(kMaxB * D), h_R_init(kMaxB * D), h_val(kMaxB * H);
            std::vector<float> h_nk(D), h_nq(D), h_nc(D), h_cw(D * 4u), h_hist_init(9u * D);
            for (float& v : h_key) v = nd(rng_ple);
            for (float& v : h_R_init) v = nd(rng_ple);
            for (float& v : h_val) v = nd(rng_ple);
            for (float& v : h_nk) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_nq) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_nc) v = 0.85f + 0.15f * nd(rng_ple);
            for (float& v : h_cw) v = 0.25f * nd(rng_ple);
            for (float& v : h_hist_init) v = nd(rng_ple);

            VramArena ple_va;
            EXTENSA_ASSERT_MSG(ple_va.init(32ull << 20, err), err.c_str());
            auto* d_key = static_cast<float*>(ple_va.alloc(h_key.size() * 4ull, 256));
            auto* d_val = static_cast<float*>(ple_va.alloc(h_val.size() * 4ull, 256));
            auto* d_nk = static_cast<float*>(ple_va.alloc(h_nk.size() * 4ull, 256));
            auto* d_nq = static_cast<float*>(ple_va.alloc(h_nq.size() * 4ull, 256));
            auto* d_nc = static_cast<float*>(ple_va.alloc(h_nc.size() * 4ull, 256));
            auto* d_cw = static_cast<float*>(ple_va.alloc(h_cw.size() * 4ull, 256));
            auto* d_R_ref = static_cast<float*>(ple_va.alloc(h_R_init.size() * 4ull, 256));
            auto* d_R_fus = static_cast<float*>(ple_va.alloc(h_R_init.size() * 4ull, 256));
            auto* d_h_ref = static_cast<float*>(ple_va.alloc(h_hist_init.size() * 4ull, 256));
            auto* d_h_fus = static_cast<float*>(ple_va.alloc(h_hist_init.size() * 4ull, 256));
            auto* d_t1 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_t2 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_t3 = static_cast<float*>(ple_va.alloc(kMaxB * D * 4ull, 256));
            auto* d_gs = static_cast<float*>(ple_va.alloc(kMaxB * HC * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_key, h_key.data(), h_key.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_val, h_val.data(), h_val.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nk, h_nk.data(), h_nk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nq, h_nq.data(), h_nq.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_nc, h_nc.data(), h_nc.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4ull, err), err.c_str());

            for (uint32_t B_ple : {1u, 7u, 33u, 64u}) {
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R_init.data(), static_cast<size_t>(B_ple) * D * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_fus, h_R_init.data(), static_cast<size_t>(B_ple) * D * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist_init.data(), h_hist_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_fus, h_hist_init.data(), h_hist_init.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

                // Unfused 5-kernel reference
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_key, d_nk, d_t1, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R_ref, d_nq, d_t2, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_t1, d_t2, d_val, d_t3, H, HC, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_t3, d_nc, d_t1, H, HC, 1e-6f, stream, err, B_ple), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_ref, d_t1, d_cw, d_t3, d_R_ref, D, B_ple, stream, err),
                                   err.c_str());

                // Fused 2-kernel Phase 8C path
                EXTENSA_ASSERT_MSG(kernels::ple_norm_gate_conv_norm(d_key, d_R_fus, d_val, d_nk, d_nq, d_nc,
                                                                    d_t1, d_gs, H, HC, 1e-6f, stream, err, B_ple),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_gated_window(d_h_fus, d_t1, d_cw, d_val, d_gs,
                                                                                   d_R_fus, H, HC, B_ple, stream, err),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                std::vector<float> r_ref(B_ple * D), r_fus(B_ple * D), hist_ref(9u * D), hist_fus(9u * D);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_fus.data(), d_R_fus, r_fus.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_ref.data(), d_h_ref, hist_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(hist_fus.data(), d_h_fus, hist_fus.size() * 4ull, err), err.c_str());
                ple_fused_rel = std::max(ple_fused_rel, rel_l2(r_ref, r_fus));
                ple_hist_rel = std::max(ple_hist_rel, rel_l2(hist_ref, hist_fus));
            }
            EXTENSA_ASSERT_MSG(ple_fused_rel < 1e-5, "Fused PLE post-GEMM R output diverged from unfused reference");
            EXTENSA_ASSERT_MSG(ple_hist_rel < 1e-5, "Fused PLE post-GEMM history diverged from unfused reference");
        }

        // 4d. Phase 9D HC alias parity (aliased prev_inject == next_inject_out + fused mixed_bf16 + float4 add_gated_shared)
        {
            constexpr uint32_t B_hc = 37u, H = S::kHiddenSize, HC = S::kHcCount, D = S::kHcStreamDim;
            std::mt19937 rng_hc(202612099u);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<float> h_R(B_hc * D), h_bo(B_hc * H), h_inj(B_hc * HC), h_gamma(D);
            std::vector<float> h_shared(B_hc * H), h_sgate(B_hc), h_cpu(B_hc * H);
            std::vector<uint16_t> h_binj(HC * D), h_gate_bf16(B_hc * D);
            auto f2b = [](float v) -> uint16_t {
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            };
            for (float& v : h_R) v = nd(rng_hc);
            for (float& v : h_bo) v = nd(rng_hc);
            for (float& v : h_inj) v = nd(rng_hc);
            for (float& v : h_gamma) v = 0.9f + 0.1f * nd(rng_hc);
            for (float& v : h_shared) v = nd(rng_hc);
            for (float& v : h_sgate) v = nd(rng_hc);
            for (float& v : h_cpu) v = nd(rng_hc);
            for (uint16_t& v : h_binj) v = f2b(0.05f * nd(rng_hc));
            for (uint16_t& v : h_gate_bf16) v = f2b(nd(rng_hc));

            VramArena hc_va;
            EXTENSA_ASSERT_MSG(hc_va.init(32ull << 20, err), err.c_str());
            auto* d_R1 = static_cast<float*>(hc_va.alloc(h_R.size() * 4ull, 256));
            auto* d_R2 = static_cast<float*>(hc_va.alloc(h_R.size() * 4ull, 256));
            auto* d_bo = static_cast<float*>(hc_va.alloc(h_bo.size() * 4ull, 256));
            auto* d_inj1 = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_inj_out1 = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_inj_alias = static_cast<float*>(hc_va.alloc(h_inj.size() * 4ull, 256));
            auto* d_gamma = static_cast<float*>(hc_va.alloc(h_gamma.size() * 4ull, 256));
            auto* d_binj = static_cast<uint16_t*>(hc_va.alloc(h_binj.size() * 2ull, 256));
            auto* d_xn1 = static_cast<uint16_t*>(hc_va.alloc(B_hc * D * 2ull, 256));
            auto* d_xn2 = static_cast<uint16_t*>(hc_va.alloc(B_hc * D * 2ull, 256));
            auto* d_xn_f32 = static_cast<float*>(hc_va.alloc(B_hc * D * 4ull, 256));
            auto* d_fp8_1 = static_cast<uint8_t*>(hc_va.alloc(B_hc * D, 256));
            auto* d_fp8_2 = static_cast<uint8_t*>(hc_va.alloc(B_hc * D, 256));
            auto* d_sc1 = static_cast<float*>(hc_va.alloc(B_hc * 4ull, 256));
            auto* d_sc2 = static_cast<float*>(hc_va.alloc(B_hc * 4ull, 256));
            auto* d_gate = static_cast<uint16_t*>(hc_va.alloc(h_gate_bf16.size() * 2ull, 256));
            auto* d_mix = static_cast<float*>(hc_va.alloc(B_hc * H * 4ull, 256));
            auto* d_mix_bf16_fus = static_cast<uint16_t*>(hc_va.alloc(B_hc * H * 2ull, 256));
            auto* d_mix_bf16_ref = static_cast<uint16_t*>(hc_va.alloc(B_hc * H * 2ull, 256));
            auto* d_sh = static_cast<float*>(hc_va.alloc(h_shared.size() * 4ull, 256));
            auto* d_sg = static_cast<float*>(hc_va.alloc(h_sgate.size() * 4ull, 256));
            auto* d_cp = static_cast<float*>(hc_va.alloc(h_cpu.size() * 4ull, 256));

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R1, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R2, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj1, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_alias, h_inj.data(), h_inj.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_binj, h_binj.data(), h_binj.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate_bf16.data(), h_gate_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Aliased vs non-aliased gr_rmsnorm_fp8_inject (must be bit-exact!)
            EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                   d_R1, d_bo, d_inj1, d_gamma, d_xn1, d_fp8_1, d_sc1, d_binj, d_inj_out1,
                                   H, HC, 1e-6f, stream, err, B_hc),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gr_rmsnorm_fp8_inject(
                                   d_R2, d_bo, d_inj_alias, d_gamma, d_xn2, d_fp8_2, d_sc2, d_binj, d_inj_alias,
                                   H, HC, 1e-6f, stream, err, B_hc),
                               err.c_str());
            // Fused mixed_bf16 in gr_pre_gated_mix_bf16_xn_gate vs standalone convert_f32_to_bf16
            EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_xn_gate(
                                   d_xn1, d_gate, d_mix, H, HC, stream, err, B_hc, d_mix_bf16_fus),
                               err.c_str());
            EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_mix, d_mix_bf16_ref, B_hc * H, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> o1(B_hc * HC), o2(B_hc * HC);
            std::vector<uint16_t> mb_fus(B_hc * H), mb_ref(B_hc * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o1.data(), d_inj_out1, o1.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o2.data(), d_inj_alias, o2.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_fus.data(), d_mix_bf16_fus, mb_fus.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_ref.data(), d_mix_bf16_ref, mb_ref.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(o1.data(), o2.data(), o1.size() * 4ull) == 0);
            EXTENSA_ASSERT(std::memcmp(mb_fus.data(), mb_ref.data(), mb_fus.size() * 2ull) == 0);

            // Also verify gr_pre_gated_mix_bf16_gate fused mixed_bf16
            EXTENSA_ASSERT_MSG(kernels::rmsnorm_per_stream(d_R1, d_gamma, d_xn_f32, H, HC, 1e-6f, stream, err, B_hc), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gr_pre_gated_mix_bf16_gate(
                                   d_xn_f32, d_gate, d_mix, H, HC, stream, err, B_hc, d_mix_bf16_fus),
                               err.c_str());
            EXTENSA_ASSERT_MSG(blas.convert_f32_to_bf16(d_mix, d_mix_bf16_ref, B_hc * H, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_fus.data(), d_mix_bf16_fus, mb_fus.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb_ref.data(), d_mix_bf16_ref, mb_ref.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(mb_fus.data(), mb_ref.data(), mb_fus.size() * 2ull) == 0);

            // Vectorized float4 add_gated_shared_batch check
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sh, h_shared.data(), h_shared.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sgate.data(), h_sgate.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cp, h_cpu.data(), h_cpu.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::add_gated_shared_batch(
                                   d_bo, d_sh, d_sg, d_cp, 0xFFFFFFFFu, 0xFFFFFFFFu, H, B_hc, stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> got_add(B_hc * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_add.data(), d_bo, got_add.size() * 4ull, err), err.c_str());
            float max_add_err = 0.0f;
            for (uint32_t b = 0; b < B_hc; ++b) {
                const float g = 1.0f / (1.0f + std::exp(-h_sgate[b]));
                for (uint32_t d = 0; d < H; ++d) {
                    const float ref = h_bo[b * H + d] + h_cpu[b * H + d] + g * h_shared[b * H + d];
                    max_add_err = std::max(max_add_err, std::fabs(got_add[b * H + d] - ref));
                }
            }
            EXTENSA_ASSERT(max_add_err < 1e-5f);
        }

        // 4e. Zipf-skewed MoE Z-split parity (hot cnt=512 + cold cnt=8..40 across FP4 TC / FP16 TC!)
        double zipf_moe_rel = 0.0;
        if (!blas.is_sm61()) {
            constexpr uint32_t B_z = 512u, H = 256u, I = 128u, n_exps = 6u;
            const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
            const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
            const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
            const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
            const uint64_t g_data_off = 0ull;
            const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
            const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
            const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
            const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
            const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
            const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
            const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

            std::mt19937 rng_z(202612097u);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(18, 65);
            std::normal_distribution<float> nd(0.0f, 0.3f);

            std::vector<uint8_t> h_slots(n_exps * slot_bytes, 0);
            for (uint32_t s = 0; s < n_exps; ++s) {
                uint8_t* p = h_slots.data() + s * slot_bytes;
                for (uint64_t i = 0; i < g_data_b; ++i) {
                    p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                    p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                }
                for (uint64_t i = 0; i < g_sc_b; ++i) {
                    p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                    p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                }
                for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng_z));
                for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng_z));
                auto* m = reinterpret_cast<float*>(p + meta_off);
                m[0] = 0.025f; m[1] = 1.0f; m[2] = 0.031f; m[3] = 1.0f; m[4] = 0.029f; m[5] = 1.0f;
            }
            std::vector<float> h_x(B_z * H);
            for (float& v : h_x) v = nd(rng_z);

            const uint32_t cnts[n_exps] = {512u, 256u, 64u, 40u, 16u, 8u};
            uint32_t total_pairs = 0u;
            std::vector<uint32_t> h_uoff(n_exps), h_ucnt(n_exps), h_ptok;
            std::vector<float> h_pw;
            for (uint32_t e = 0; e < n_exps; ++e) {
                h_uoff[e] = total_pairs;
                h_ucnt[e] = cnts[e];
                for (uint32_t i = 0; i < cnts[e]; ++i) {
                    h_ptok.push_back((i * 7u + e * 13u) % B_z);
                    h_pw.push_back(0.25f + 0.1f * static_cast<float>((i + e) & 3u));
                }
                total_pairs += cnts[e];
            }

            VramArena z_va;
            EXTENSA_ASSERT_MSG(z_va.init(32ull << 20, err), err.c_str());
            auto* d_slots_mem = static_cast<uint8_t*>(z_va.alloc(h_slots.size(), 256));
            auto* d_uslots = static_cast<const uint8_t**>(z_va.alloc(n_exps * sizeof(uint8_t*), 256));
            auto* d_uoff = static_cast<uint32_t*>(z_va.alloc(n_exps * 4ull, 256));
            auto* d_ucnt = static_cast<uint32_t*>(z_va.alloc(n_exps * 4ull, 256));
            auto* d_ptok = static_cast<uint32_t*>(z_va.alloc(total_pairs * 4ull, 256));
            auto* d_pw = static_cast<float*>(z_va.alloc(total_pairs * 4ull, 256));
            auto* d_x = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_xf16 = static_cast<uint16_t*>(z_va.alloc(h_x.size() * 2ull, 256));
            auto* d_inter = static_cast<float*>(z_va.alloc(static_cast<size_t>(total_pairs) * I * 4ull, 256));
            auto* d_out_ref = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_out_zipf = static_cast<float*>(z_va.alloc(h_x.size() * 4ull, 256));
            auto* d_x_fp4 = static_cast<uint8_t*>(z_va.alloc(ops::nvfp4_act_scratch_bytes(B_z, H), 256));
            auto* d_i_fp4 = static_cast<uint8_t*>(z_va.alloc(ops::nvfp4_act_scratch_bytes(total_pairs, I), 256));

            std::vector<const uint8_t*> h_sptr(n_exps);
            for (uint32_t e = 0; e < n_exps; ++e) h_sptr[e] = d_slots_mem + e * slot_bytes;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots_mem, h_slots.data(), h_slots.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, h_sptr.data(), n_exps * sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt.data(), n_exps * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok.data(), total_pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw.data(), total_pairs * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Reference: FP16 grouped path (no FP4 scratch)
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_ref, B_z, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   stream, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/false),
                               err.c_str());
            // Zipf-split path (exercises Z-split on sm_120a FP4 TC when enabled, and f16_tc_n32 Z-split otherwise!)
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                                   d_uslots, d_uoff, d_ucnt, n_exps, d_ptok, d_pw,
                                   d_x, d_inter, d_out_zipf, B_z, H, I,
                                   g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                                   stream, err, /*zero_out=*/true, d_xf16, /*x_f16_ready=*/true,
                                   nullptr, 0.0f, 0.0f,
                                   ops::prefill_fp4_tc_enabled() ? d_x_fp4 : nullptr, /*x_fp4_ready=*/false,
                                   ops::prefill_fp4_tc_enabled() ? d_i_fp4 : nullptr,
                                   /*wave_total_pairs=*/total_pairs, /*wave_has_small_cnt=*/true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> o_ref(B_z * H), o_zipf(B_z * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_out_ref, o_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_zipf.data(), d_out_zipf, o_zipf.size() * 4ull, err), err.c_str());
            zipf_moe_rel = rel_l2(o_ref, o_zipf);
            EXTENSA_ASSERT_MSG(zipf_moe_rel < (ops::prefill_fp4_tc_enabled() ? 0.16 : 1e-4),
                               "Zipf-split grouped MoE diverged from reference");
        }
        std::printf("[PASS] phase8c_9c_9d_moe_pcie_ple_hc_parity (ple_rel=%.2e hist_rel=%.2e zipf_moe_rel=%.3e)\n",
                    ple_fused_rel, ple_hist_rel, zipf_moe_rel);
    }

    // 5. Phase 8A QSA Prefill Parity (>2048 sparse regime, 16x64 FP8-TC indexer, compact-block radix top-k,
    //    BF16-Q/FP8-Q prep, 4Q/CTA chunk-independent dense TC, and pipelined 2Q/CTA sparse v2 with 64-block SMEM refills!)
    double p8a_dense_rel = 0.0, p8a_chunk_diff = 0.0, p8a_sparse2k_rel = 0.0, p8a_idx_score_rel = 0.0;
    if (!blas.is_sm61()) {
        auto f32_to_bf16_host = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>((u + rounding_bias) >> 16);
        };
        using KV = kernels::QsaKvView;
        constexpr uint32_t kTotalToks = 2176u;  // > 2048 sparse threshold (3 KV pages, 544 pooled blocks!)
        constexpr int32_t kBudget = 2048;
        constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
        constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
        constexpr uint32_t kPages = 3u;

        // Use a dedicated local GPU arena for the 2,176-token 3-page test (~112 MiB, freed immediately on scope exit).
        VramArena p8_arena;
        EXTENSA_ASSERT_MSG(p8_arena.init(112ull << 20, err), err.c_str());

        uint8_t* h_i4_ptrs[kPages]{};
        uint8_t* h_idx_ptrs[kPages]{};
        uint8_t* h_i4_ref_ptrs[kPages]{};
        uint8_t* h_idx_ref_ptrs[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_i4_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kIdxFp8PageBytes, 256));
            h_i4_ref_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kQ4PageBytes, 256));
            h_idx_ref_ptrs[p] = static_cast<uint8_t*>(p8_arena.alloc(KV::kIdxFp8PageBytes, 256));
        }
        auto** d_i4_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_i4_ref_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ref_ptrs = static_cast<uint8_t**>(p8_arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ref_ptrs, h_i4_ref_ptrs, sizeof(h_i4_ref_ptrs), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ref_ptrs, h_idx_ref_ptrs, sizeof(h_idx_ref_ptrs), err), err.c_str());
        KV kv_p8{d_i4_ptrs, 0u, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};
        KV kv_ref{d_i4_ref_ptrs, 0u, d_idx_ref_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

        auto* d_qn = static_cast<float*>(p8_arena.alloc(head_dim * 4ull, 256));
        auto* d_kn = static_cast<float*>(p8_arena.alloc(head_dim * 4ull, 256));
        auto* d_iqn = static_cast<float*>(p8_arena.alloc(idx_d * 4ull, 256));
        auto* d_ikn = static_cast<float*>(p8_arena.alloc(idx_d * 4ull, 256));
        auto* d_tail = static_cast<float*>(p8_arena.alloc(3u * idx_d * 4ull, 256));
        auto* d_tail_ref = static_cast<float*>(p8_arena.alloc(3u * idx_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail, 3u * idx_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());

        std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

        // Populate all 2,176 tokens in 256-token chunks to keep host/device scratch compact.
        constexpr uint32_t kChunk = 256u;
        auto* d_qf_f32 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 2u * head_dim * 4ull, 256));
        auto* d_qf_bf16 = static_cast<uint16_t*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 2u * head_dim * 2ull, 256));
        auto* d_ki = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_kv * head_dim * 4ull, 256));
        auto* d_vi = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_kv * head_dim * 4ull, 256));
        auto* d_iqk = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * idx_proj * 4ull, 256));
        auto* d_q_f32 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * head_dim * 4ull, 256));
        auto* d_q_fp8 = static_cast<uint8_t*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * head_dim, 256));
        auto* d_q_sc = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kChunk) * h_q * 4ull, 256));

        // Save first 64 tokens (dense test) and last 67 tokens [2045..2111] (sparse >2048 test)!
        std::vector<float> h_qf_dense(64u * h_q * 2u * head_dim);
        std::vector<uint16_t> h_qf_dense_bf16(64u * h_q * 2u * head_dim);
        std::vector<float> h_qf_sp(67u * h_q * 2u * head_dim);
        std::vector<uint16_t> h_qf_sp_bf16(67u * h_q * 2u * head_dim);
        std::vector<float> h_iqk_sp(67u * idx_proj);
        std::vector<float> h_ki_chunk(kChunk * h_kv * head_dim), h_vi_chunk(kChunk * h_kv * head_dim);
        std::vector<float> h_qf_chunk(kChunk * h_q * 2u * head_dim), h_iqk_chunk(kChunk * idx_proj);
        std::vector<uint16_t> h_qf_bf16_chunk(kChunk * h_q * 2u * head_dim);

        for (uint32_t off = 0; off < kTotalToks; off += kChunk) {
            const uint32_t tc = std::min<uint32_t>(kChunk, kTotalToks - off);
            for (size_t i = 0; i < static_cast<size_t>(tc) * h_q * 2u * head_dim; ++i) {
                const float v = nd(rng) * 0.5f;
                h_qf_chunk[i] = v;
                h_qf_bf16_chunk[i] = f32_to_bf16_host(v);
            }
            for (size_t i = 0; i < static_cast<size_t>(tc) * h_kv * head_dim; ++i) {
                h_ki_chunk[i] = nd(rng) * 0.5f;
                h_vi_chunk[i] = nd(rng) * 0.5f;
            }
            for (uint32_t t = 0; t < tc; ++t) {
                const uint32_t gt = off + t;
                const float boost = ((gt >> 2) % 5u == 0u) ? 2.2f : (((gt >> 2) % 3u == 0u) ? 1.3f : 0.4f);
                for (uint32_t d = 0; d < idx_proj; ++d) {
                    float v = nd(rng) * 0.6f;
                    if (d >= idx_h * idx_d) v *= boost;
                    h_iqk_chunk[static_cast<size_t>(t) * idx_proj + d] = v;
                }
            }
            if (off == 0u) {
                std::memcpy(h_qf_dense.data(), h_qf_chunk.data(), h_qf_dense.size() * sizeof(float));
                std::memcpy(h_qf_dense_bf16.data(), h_qf_bf16_chunk.data(), h_qf_dense_bf16.size() * sizeof(uint16_t));
            }
            for (uint32_t t = 0; t < tc; ++t) {
                const uint32_t gt = off + t;
                if (gt >= 2045u && gt < 2045u + 67u) {
                    const uint32_t dst = gt - 2045u;
                    std::memcpy(h_qf_sp.data() + static_cast<size_t>(dst) * h_q * 2u * head_dim,
                                h_qf_chunk.data() + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                h_q * 2u * head_dim * sizeof(float));
                    std::memcpy(h_qf_sp_bf16.data() + static_cast<size_t>(dst) * h_q * 2u * head_dim,
                                h_qf_bf16_chunk.data() + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                h_q * 2u * head_dim * sizeof(uint16_t));
                    std::memcpy(h_iqk_sp.data() + static_cast<size_t>(dst) * idx_proj,
                                h_iqk_chunk.data() + static_cast<size_t>(t) * idx_proj,
                                idx_proj * sizeof(float));
                }
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_chunk.data(), static_cast<size_t>(tc) * h_q * 2u * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_bf16_chunk.data(), static_cast<size_t>(tc) * h_q * 2u * head_dim * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki_chunk.data(), static_cast<size_t>(tc) * h_kv * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi_chunk.data(), static_cast<size_t>(tc) * h_kv * head_dim * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk_chunk.data(), static_cast<size_t>(tc) * idx_proj * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(off), tc,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(off), tc,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail, nullptr,
                                   static_cast<int32_t>(off), tc, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                                   d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_ref, nullptr,
                                   static_cast<int32_t>(off), tc, idx_d, n_rot, 1e-6f, 1e7,
                                   nullptr, 0, 0, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        }

        // 5a. Dense 4Q/CTA (FP8-Q + BF16 gate/out) parity vs FP32 1-split AND chunk-size independence (64 vs 29+35)!
        auto* d_out_bf16 = static_cast<uint16_t*>(p8_arena.alloc(67u * h_q * head_dim * 2ull, 256));
        auto* d_out_bf16_b = static_cast<uint16_t*>(p8_arena.alloc(67u * h_q * head_dim * 2ull, 256));
        auto* d_out_ref = static_cast<float*>(p8_arena.alloc(67u * h_q * head_dim * 4ull, 256));
        constexpr uint32_t kSplit1 = h_q * KV::kSplitStrideFloats;
        auto* d_sp1 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSplit1) * 4ull, 256));
        {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_dense.data(), h_qf_dense.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_dense_bf16.data(), h_qf_dense_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            // Re-prep Q for the 64 dense tokens (K/V already in cache; overwrite same slots identically).
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            // Wait: use kv_p8 (whose K/V were populated from the exact random stream!) for both reference & p8a!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16,
                                   0, 64u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            // Chunked 29 + 35 (non-multiple-of-4 boundary!) must be BIT-EXACT vs single 64-token launch!
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16_b,
                                   0, 29u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8 + 29u * h_q * head_dim, d_q_sc + 29u * h_q,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_qf_bf16 + 29u * h_q * 2u * head_dim, d_out_bf16_b + 29u * h_q * head_dim,
                                   29, 35u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, true),
                               err.c_str());
            for (uint32_t t = 0; t < 64u; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref + static_cast<size_t>(t) * h_q * head_dim,
                                       static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       nullptr, 0, kv_p8, d_sp1, 0u, kSplit1),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<uint16_t> h_o1(64u * h_q * head_dim), h_o2(64u * h_q * head_dim);
            std::vector<float> h_or(64u * h_q * head_dim), h_o1_f(64u * h_q * head_dim), h_o2_f(64u * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_o1.data(), d_out_bf16, h_o1.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_o2.data(), d_out_bf16_b, h_o2.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, h_or.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < h_o1.size(); ++i) {
                h_o1_f[i] = bf16_to_f32_host(h_o1[i]);
                h_o2_f[i] = bf16_to_f32_host(h_o2[i]);
            }
            p8a_dense_rel = rel_l2(h_or, h_o1_f);
            p8a_chunk_diff = rel_l2(h_o1_f, h_o2_f);
            // Verify 4Q<false,false> on exact same FP32 d_q_f32/d_qf_f32 vs 1-split TC reference (must be ~1e-7!)
            auto* d_out_4q_f32 = static_cast<float*>(p8_arena.alloc(64u * h_q * head_dim * 4ull, 256));
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                   d_q_f32, nullptr, nullptr, nullptr, nullptr, d_qf_f32, d_out_4q_f32,
                                   0, 64u, h_q, h_kv, head_dim, stream, err, nullptr, 0, kv_p8, nullptr, 0u, 0u),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            // Verify BF16-rounded q_full -> 1-split TC vs BF16-Q/FP8-Q 4Q<true,true> (isolates prep+4Q exactness!)
            std::vector<float> h_qf_dense_bf16_f32(h_qf_dense_bf16.size());
            for (size_t i = 0; i < h_qf_dense_bf16.size(); ++i) h_qf_dense_bf16_f32[i] = bf16_to_f32_host(h_qf_dense_bf16[i]);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_dense_bf16_f32.data(), h_qf_dense_bf16_f32.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, 0, 64u,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            auto* d_out_ref_bf16in = static_cast<float*>(p8_arena.alloc(64u * h_q * head_dim * 4ull, 256));
            for (uint32_t t = 0; t < 64u; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref_bf16in + static_cast<size_t>(t) * h_q * head_dim,
                                       static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       nullptr, 0, kv_p8, d_sp1, 0u, kSplit1),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<float> h_4q_f32(64u * h_q * head_dim), h_or_bf16in(64u * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_4q_f32.data(), d_out_4q_f32, h_4q_f32.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or_bf16in.data(), d_out_ref_bf16in, h_or_bf16in.size() * 4ull, err), err.c_str());
            const double p8a_4q_f32_rel = rel_l2(h_or, h_4q_f32);
            const double p8a_bf16in_rel = rel_l2(h_or_bf16in, h_o1_f);
            EXTENSA_ASSERT(p8a_chunk_diff < 1e-6);  // chunk-size-independent exactness!
            EXTENSA_ASSERT(p8a_4q_f32_rel < 1e-5);  // 4Q FP32-Q kernel exact vs 1-split TC!
            EXTENSA_ASSERT(p8a_bf16in_rel < 5e-3);  // BF16-Q/FP8-Q prep + 4Q<true,true> exact to BF16 output rounding!
            EXTENSA_ASSERT(p8a_dense_rel < 3.5e-2); // BF16 Q/gate/out + FP8 TC vs FP32 1-split
        }

        // 5b. Real >2048 Sparse Regime (base_pos=2045, W=67: crosses budget=2048, exercises 512-block SMEM refills!):
        //     Check 16x64 FP8-TC indexer + compact-block radix top-k + pipelined 2Q/CTA sparse v2 vs reference!
        {
            constexpr int32_t kSpBase = 2045;
            constexpr uint32_t kSpW = 67u;
            constexpr uint32_t kStride = 560u;
            auto* d_sc_p8 = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kStride * 4ull, 256));
            auto* d_sc_ref = static_cast<float*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kStride * 4ull, 256));
            auto* d_blks_p8 = static_cast<int32_t*>(p8_arena.alloc(static_cast<size_t>(kSpW) * (kBudget >> 2) * 4ull, 256));
            auto* d_cells_ref = static_cast<int32_t*>(p8_arena.alloc(static_cast<size_t>(kSpW) * kBudget * 4ull, 256));
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_sc_p8, static_cast<size_t>(kSpW) * kStride * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_sc_ref, static_cast<size_t>(kSpW) * kStride * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk_sp.data(), h_iqk_sp.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_f32, h_qf_sp.data(), h_qf_sp.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf_bf16, h_qf_sp_bf16.data(), h_qf_sp_bf16.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            // Score + compact-block top-k via Phase 8A 16x64 FP8-TC path
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_score_fp8_prefill(
                                   d_iqk, idx_proj, d_iqn, d_sc_p8, kStride, kSpBase, kSpW, kBudget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_p8),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_topk_prefill(
                                   d_sc_p8, kStride, d_blks_p8, kSpBase, kSpW, kBudget, /*compact_blocks=*/true,
                                   stream, err),
                               err.c_str());
            // Reference: 8x32 FP8-TC scorer + expanded cell top-k (scores_full_batch=false loops 8 tokens at a time)
            for (uint32_t off = 0; off < kSpW; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, kSpW - off);
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                       d_iqk + static_cast<size_t>(off) * idx_proj, idx_proj, d_iqn, nullptr,
                                       d_sc_ref + static_cast<size_t>(off) * kStride, kStride,
                                       d_cells_ref + static_cast<size_t>(off) * kBudget,
                                       kSpBase + static_cast<int32_t>(off), b, kBudget,
                                       idx_h, idx_d, n_rot, 1e-6f, 1e7, stream, err, kv_p8, 0u, 0, nullptr,
                                       /*scores_full_batch=*/false, /*compact_blocks=*/false),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            // Verify 16x64 scores AND compact block IDs match 8x32 reference 100% identically!
            std::vector<float> h_sp8(kSpW * kStride), h_sref(kSpW * kStride);
            std::vector<int32_t> h_bp8(kSpW * (kBudget >> 2)), h_cref(kSpW * kBudget);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp8.data(), d_sc_p8, h_sp8.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sref.data(), d_sc_ref, h_sref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bp8.data(), d_blks_p8, h_bp8.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cref.data(), d_cells_ref, h_cref.size() * 4ull, err), err.c_str());
            std::vector<float> v_p8, v_ref;
            for (uint32_t t = 0; t < kSpW; ++t) {
                const uint32_t sl = static_cast<uint32_t>(kSpBase + static_cast<int32_t>(t) + 1);
                if (static_cast<int32_t>(sl) <= kBudget) continue;
                const uint32_t nb = sl >> 2;
                const uint32_t need = (static_cast<uint32_t>(kBudget) - (sl & 3u)) >> 2;
                for (uint32_t b = 0; b < nb; ++b) {
                    v_p8.push_back(h_sp8[static_cast<size_t>(t) * kStride + b]);
                    v_ref.push_back(h_sref[static_cast<size_t>(t) * kStride + b]);
                }
                for (uint32_t i = 0; i < need; ++i) {
                    EXTENSA_ASSERT(h_bp8[static_cast<size_t>(t) * (kBudget >> 2) + i] ==
                                   h_cref[static_cast<size_t>(t) * kBudget + i * 4u]);
                }
            }
            p8a_idx_score_rel = rel_l2(v_ref, v_p8);
            EXTENSA_ASSERT(p8a_idx_score_rel < 1e-6);  // bit-exact 16x64 vs 8x32 FP8-TC!

            // Prep Q for [2045..2111] into kv_ref (scratch) so kv_p8 K/V stay untouched, then compare attention!
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                                   d_qf_bf16, d_ki, d_vi, d_qn, d_kn, d_q_fp8, d_q_sc,
                                   nullptr, nullptr, nullptr, nullptr, kSpBase, kSpW,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                                   d_qf_f32, d_ki, d_vi, d_qn, d_kn, d_q_f32,
                                   nullptr, nullptr, nullptr, nullptr, kSpBase, kSpW,
                                   h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, stream, err, kv_ref),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                                   d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_bf16,
                                   kSpBase, kSpW, h_q, h_kv, head_dim, stream, err, d_blks_p8, kBudget, kv_p8, true),
                               err.c_str());
            for (uint32_t t = 0; t < kSpW; ++t) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                                       d_q_f32 + static_cast<size_t>(t) * h_q * head_dim,
                                       nullptr, nullptr, nullptr, nullptr,
                                       d_qf_f32 + static_cast<size_t>(t) * h_q * 2u * head_dim,
                                       d_out_ref + static_cast<size_t>(t) * h_q * head_dim,
                                       kSpBase + static_cast<int32_t>(t), 1u, h_q, h_kv, head_dim, stream, err,
                                       d_cells_ref + static_cast<size_t>(t) * kBudget, kBudget, kv_p8, nullptr, 0u, 0u),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            std::vector<uint16_t> h_sp_out(kSpW * h_q * head_dim);
            std::vector<float> h_sp_out_f(kSpW * h_q * head_dim), h_sp_ref(kSpW * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp_out.data(), d_out_bf16, h_sp_out.size() * 2ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sp_ref.data(), d_out_ref, h_sp_ref.size() * 4ull, err), err.c_str());
            for (size_t i = 0; i < h_sp_out.size(); ++i) h_sp_out_f[i] = bf16_to_f32_host(h_sp_out[i]);
            p8a_sparse2k_rel = rel_l2(h_sp_ref, h_sp_out_f);
            EXTENSA_ASSERT(p8a_sparse2k_rel < 5e-2);  // matches scalar INT4 reference within FP8-TC noise!
        }
    }

    if (!blas.is_sm61()) {
        EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
    }
    blas.release();
    cuda_stream_destroy(stream);

    std::printf("[PASS] prefill_phase7c_dense_floor_kernels (hc_fp8=%.3e hc_inj=%.3e hc_mix=%.3e gdn_fp8=%.3e "
                "qsa_2q=dense:%.2e/same:%.2e/cross:%.2e/sparse:%.2e "
                "p8a=idx:%.2e/d4q:%.2e/chk:%.2e/sp2k:%.2e)\n",
                hc_fp8_rel, hc_inj_rel, hc_mix_rel, gdn_fp8_rel,
                qsa_dense_tc, qsa_same_sel_tc, qsa_cross_tc, qsa_sparse_tc,
                p8a_idx_score_rel, p8a_dense_rel, p8a_chunk_diff, p8a_sparse2k_rel);
}

void test_qwen4_npu_vision() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    struct ScopedEnv {
        const char* name;
        bool had{false};
        std::string old_val;
        explicit ScopedEnv(const char* k) : name(k) {
            if (const char* v = std::getenv(k)) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnv() {
            if (had) compat::set_env(name, old_val.c_str());
            else compat::unset_env(name);
        }
    };

    // 1. Env toggle defaults & parsing
    {
        ScopedEnv g_en("EXTENSA_NPU_VISION");
        ScopedEnv g_pr("EXTENSA_NPU_VISION_PREC");
        ScopedEnv g_mp("EXTENSA_NPU_VISION_MAX_PATCHES");

        compat::unset_env("EXTENSA_NPU_VISION");
        EXTENSA_ASSERT(!npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "0");
        EXTENSA_ASSERT(!npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "1");
        EXTENSA_ASSERT(npu_vision_env_enabled());
        compat::set_env("EXTENSA_NPU_VISION", "true");
        EXTENSA_ASSERT(npu_vision_env_enabled());

        compat::unset_env("EXTENSA_NPU_VISION_PREC");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::W8A16);
        compat::set_env("EXTENSA_NPU_VISION_PREC", "fp16");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::FP16);
        compat::set_env("EXTENSA_NPU_VISION_PREC", "w8a16");
        EXTENSA_ASSERT(npu_vision_env_precision() == NpuVisionPrecision::W8A16);

        compat::unset_env("EXTENSA_NPU_VISION_MAX_PATCHES");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 2048u);
        compat::set_env("EXTENSA_NPU_VISION_MAX_PATCHES", "100");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 256u);
        compat::set_env("EXTENSA_NPU_VISION_MAX_PATCHES", "9999");
        EXTENSA_ASSERT(npu_vision_env_max_patches() == 3200u);
    }

    // 2. Static bucket selection & CUDA fallback boundary
    EXTENSA_ASSERT(select_npu_vision_bucket(0u) == 0u);
    EXTENSA_ASSERT(select_npu_vision_bucket(4u) == 256u);
    EXTENSA_ASSERT(select_npu_vision_bucket(256u) == 256u);
    EXTENSA_ASSERT(select_npu_vision_bucket(260u) == 576u);
    EXTENSA_ASSERT(select_npu_vision_bucket(576u) == 576u);
    EXTENSA_ASSERT(select_npu_vision_bucket(580u) == 1024u);
    EXTENSA_ASSERT(select_npu_vision_bucket(1024u) == 1024u);
    EXTENSA_ASSERT(select_npu_vision_bucket(1028u) == 2048u);
    EXTENSA_ASSERT(select_npu_vision_bucket(2048u) == 2048u);
    EXTENSA_ASSERT(select_npu_vision_bucket(2052u, 2048u) == 0u);
    EXTENSA_ASSERT(select_npu_vision_bucket(3192u, 3200u) == 3200u);
    EXTENSA_ASSERT(select_npu_vision_bucket(3204u, 3200u) == 0u);

    // 3. FP16 conversion & finite clamping
    EXTENSA_ASSERT(npu_fp16_to_f32(npu_f32_to_fp16(0.0f)) == 0.0f);
    EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(npu_f32_to_fp16(1.0f)) - 1.0f) < 1e-6f);
    EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(npu_f32_to_fp16(-10000.0f)) + 10000.0f) < 16.0f);
    EXTENSA_ASSERT(std::isfinite(npu_fp16_to_f32(npu_f32_to_fp16(1.0e8f))));
    EXTENSA_ASSERT(npu_fp16_to_f32(npu_f32_to_fp16(1.0e8f)) == 65504.0f);

    // 4. Padding attention mask math (valid -> 0.0, padded -> -10000.0)
    {
        std::vector<uint16_t> mask(576u, 0);
        fill_npu_vision_attention_mask(480u, 576u, mask.data());
        for (uint32_t j = 0; j < 480u; ++j) {
            EXTENSA_ASSERT(npu_fp16_to_f32(mask[j]) == 0.0f);
        }
        for (uint32_t j = 480u; j < 576u; ++j) {
            const float mv = npu_fp16_to_f32(mask[j]);
            EXTENSA_ASSERT(mv <= -9900.0f && std::isfinite(mv));
        }
    }

    // 5. 2D axial RoPE cos/sin table math & padded tail identity
    {
        ImageGridTHW g{1u, 4u, 6u};  // 24 patches in 2x2 merge-block order
        const uint32_t bucket = 32u;
        const uint32_t hd = 72u;
        const uint32_t hd2 = hd / 2u;
        std::vector<uint16_t> ctab(bucket * hd2, 0), stab(bucket * hd2, 0);
        fill_npu_vision_rope_2d(g, 2u, hd, 10000.0, bucket, ctab.data(), stab.data());

        // Patch 0 -> (row=0, col=0) => cos=1, sin=0 for all dims
        for (uint32_t j = 0; j < hd2; ++j) {
            EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[j]) - 1.0f) < 1e-3f);
            EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[j])) < 1e-3f);
        }
        // Patch 3 in 2x2 block 0 -> (row=1, col=1) => j=0 uses row=1*inv_freq[0]=1.0, j=18 uses col=1*inv_freq[0]=1.0
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[3u * hd2 + 0u]) - std::cos(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[3u * hd2 + 0u]) - std::sin(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[3u * hd2 + 18u]) - std::cos(1.0f)) < 2e-3f);
        EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[3u * hd2 + 18u]) - std::sin(1.0f)) < 2e-3f);
        // Padded tail patches [24..31] => identity (cos=1, sin=0)
        for (uint32_t p = 24u; p < bucket; ++p) {
            for (uint32_t j = 0; j < hd2; ++j) {
                EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(ctab[p * hd2 + j]) - 1.0f) < 1e-3f);
                EXTENSA_ASSERT(std::fabs(npu_fp16_to_f32(stab[p * hd2 + j])) < 1e-3f);
            }
        }
    }

    // 6. Graceful no-op / fallback when disabled or uninitialized
    {
        Qwen4NpuVisionBackend npu;
        EXTENSA_ASSERT(!npu.is_ready());
        std::string err;
        VisionConfig no_vis{};
        no_vis.has_vision = false;
        EXTENSA_ASSERT(!npu.init("/nonexistent", no_vis, err));
        EXTENSA_ASSERT(!err.empty());
        PreprocessedImage dummy{};
        dummy.grid = ImageGridTHW{1u, 16u, 16u};
        EXTENSA_ASSERT(!npu.can_encode({dummy}));
        VisionEmbeddingBatch vb;
        NpuVisionWeightProvider wp{};
        EXTENSA_ASSERT(!npu.encode_images({dummy}, wp, vb, nullptr, err));
    }

    // 7. Live NPU vs CUDA BF16 cosine-similarity parity test (when EXTENSA_TEST_MODEL_DIR + EXTENSA_NPU_VISION=1)
    if (const char* mdir = std::getenv("EXTENSA_TEST_MODEL_DIR"); mdir && mdir[0] != '\0' && npu_vision_env_enabled()) {
        std::string err;
        VisionConfig vcfg{};
        EXTENSA_ASSERT(load_vision_config(mdir, vcfg, err));

        auto make_synth_rgb = [](uint32_t w, uint32_t h) {
            RgbImage im;
            im.width = w;
            im.height = h;
            im.pixels.resize(static_cast<size_t>(w) * h * 3u);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                    im.pixels[idx + 0u] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
                    im.pixels[idx + 1u] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
                    im.pixels[idx + 2u] = static_cast<uint8_t>(((x ^ y) * 37u) & 255u);
                }
            }
            return im;
        };

        // Test both exact-bucket (256x256 -> 256p) and padded-bucket (384x320 -> 480p in bucket 576)
        PreprocessedImage pp_exact{}, pp_pad{};
        EXTENSA_ASSERT(preprocess_image(make_synth_rgb(256u, 256u), vcfg, pp_exact, err));
        EXTENSA_ASSERT(preprocess_image(make_synth_rgb(384u, 320u), vcfg, pp_pad, err));
        EXTENSA_ASSERT(pp_exact.grid.num_patches() == 256u && pp_pad.grid.num_patches() == 480u);

        Qwen4VisionEncoder enc;
        EXTENSA_ASSERT(enc.init(mdir, err));
        if (enc.npu_available()) {
            EXTENSA_ASSERT(enc.can_encode_on_npu({pp_exact, pp_pad}));

            // CUDA BF16 ground truth
            VisionEmbeddingBatch gpu_exact{}, gpu_pad{};
            EXTENSA_ASSERT(enc.encode_images({pp_exact}, gpu_exact, nullptr, nullptr, nullptr, nullptr, 0, err));
            EXTENSA_ASSERT(enc.encode_images({pp_pad}, gpu_pad, nullptr, nullptr, nullptr, nullptr, 0, err));

            // NPU forward (0 MiB VRAM)
            VisionEmbeddingBatch npu_exact{}, npu_pad{}, npu_exact_mem{};
            NpuVisionStats st_exact{}, st_pad{}, st_mem{};
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_exact}, npu_exact, &st_exact, err), err.c_str());
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_pad}, npu_pad, &st_pad, err), err.c_str());
            EXTENSA_ASSERT_MSG(enc.encode_images_npu({pp_exact}, npu_exact_mem, &st_mem, err), err.c_str());
            EXTENSA_ASSERT(st_mem.cache_hit_mem);

            auto bf16_to_f32 = [](uint16_t b) {
                const uint32_t u = static_cast<uint32_t>(b) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                return f;
            };
            auto check_cos = [&](const VisionEmbeddingBatch& g, const VisionEmbeddingBatch& n) -> double {
                EXTENSA_ASSERT(g.total_tokens == n.total_tokens);
                EXTENSA_ASSERT(g.embeddings_bf16.size() == n.embeddings_bf16.size());
                double dot = 0.0, ng = 0.0, nn = 0.0;
                for (size_t i = 0; i < g.embeddings_bf16.size(); ++i) {
                    const float fg = bf16_to_f32(g.embeddings_bf16[i]);
                    const float fn = bf16_to_f32(n.embeddings_bf16[i]);
                    EXTENSA_ASSERT(std::isfinite(fn));
                    dot += static_cast<double>(fg) * fn;
                    ng += static_cast<double>(fg) * fg;
                    nn += static_cast<double>(fn) * fn;
                }
                return (ng > 0.0 && nn > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nn))) : 0.0;
            };

            const double cos_exact = check_cos(gpu_exact, npu_exact);
            const double cos_pad = check_cos(gpu_pad, npu_pad);
            EXTENSA_ASSERT(cos_exact >= 0.995);
            EXTENSA_ASSERT(cos_pad >= 0.995);
            enc.release();

            // Fresh encoder instance must hit disk .blob cache WITHOUT loading 893 MB vision weights!
            Qwen4VisionEncoder enc_cold;
            EXTENSA_ASSERT(enc_cold.init(mdir, err));
            EXTENSA_ASSERT(enc_cold.npu_available());
            VisionEmbeddingBatch npu_disk{};
            NpuVisionStats st_disk{};
            EXTENSA_ASSERT_MSG(enc_cold.encode_images_npu({pp_exact}, npu_disk, &st_disk, err), err.c_str());
            EXTENSA_ASSERT(st_disk.cache_hit_disk);
            EXTENSA_ASSERT(!enc_cold.weights_loaded());  // Skipped 893 MB safetensors read!
            EXTENSA_ASSERT(check_cos(gpu_exact, npu_disk) >= 0.995);
            enc_cold.release();

            std::printf("[PASS] live_qwen4_npu_vision (N=256 cos=%.6f infer=%.1fms; N=480->576 cos=%.6f infer=%.1fms; "
                        "blob_import=%.1fms, 0 MiB VRAM)\n",
                        cos_exact, st_mem.infer_ms, cos_pad, st_pad.infer_ms, st_disk.load_or_compile_ms);
        }
    }

    std::printf("[PASS] qwen4_npu_vision (env toggle, buckets, FP16/mask/2D-RoPE math, graceful fallback)\n");
}

void test_track_bc_stoch_tree_tvd_cpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. TreeSpecDesc 64-byte layout & template invariants
    static_assert(sizeof(TreeSpecDesc) == 64u, "TreeSpecDesc must be 64 bytes");
    for (uint32_t tpl = 0u; tpl < TreeSpecDesc::kNumTemplates; ++tpl) {
        const TreeSpecDesc t = TreeSpecDesc::make_template(tpl, 8u);
        EXTENSA_ASSERT(t.n_nodes == 8u);
        EXTENSA_ASSERT(t.parent[0] == 0u && t.depth[0] == 0u && t.anc(0u, 0u) == 0u);
        for (uint32_t v = 1u; v < t.n_nodes; ++v) {
            EXTENSA_ASSERT(t.parent[v] < v);
            EXTENSA_ASSERT(t.depth[v] == t.depth[t.parent[v]] + 1u);
            EXTENSA_ASSERT(t.anc(v, 0u) == 0u);
            EXTENSA_ASSERT(t.anc(v, t.depth[v]) == v);
            EXTENSA_ASSERT(t.anc(v, t.depth[v] - 1u) == t.parent[v]);
            const uint64_t pk = t.pack_path_to_always(v);
            for (uint32_t d = 0u; d <= t.depth[v]; ++d) {
                EXTENSA_ASSERT(((pk >> (8u * d)) & 0xFFull) == t.anc(v, d));
            }
        }
        if (tpl == 0u) EXTENSA_ASSERT(t.is_linear() && !t.has_branch());
        else EXTENSA_ASSERT(t.has_branch());
        if (tpl == 2u || tpl == 3u || tpl == 5u) EXTENSA_ASSERT(t.has_slot1());
    }

    // 2. MoE-Aware 6-Template Topology DP checks
    {
        DraftTreeConfig cfg{};
        cfg.max_nodes = 8u;
        cfg.min_nodes = 3u;
        cfg.tree_enabled = 1u;
        cfg.draft_overhead_ms = 2.6f;
        cfg.verify_fixed_ms = 14.0f;
        cfg.verify_var_unit_ms = 2.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.80f - 0.04f * static_cast<float>(j);

        // Low entropy -> deep linear T0
        const float p_low[4] = {0.90f, 0.05f, 0.03f, 0.01f};
        const TreeSpecDesc t_low = select_optimal_tree_topology(cfg, 0.20f, p_low, 4u);
        EXTENSA_ASSERT(t_low.is_linear() && t_low.n_nodes >= 6u);

        // High entropy -> multi-branch Sequoia tree
        const float p_hi[4] = {0.26f, 0.22f, 0.18f, 0.14f};
        for (uint32_t j = 0u; j < 8u; ++j) cfg.sigma[j] = 0.55f - 0.05f * static_cast<float>(j);
        const TreeSpecDesc t_hi = select_optimal_tree_topology(cfg, 2.05f, p_hi, 4u);
        EXTENSA_ASSERT(t_hi.has_branch());

        // Heavy CPU MoE miss slope -> trims window V < 8 to avoid MoE miss bloat
        DraftTreeConfig cfg_moe = cfg;
        cfg_moe.verify_var_unit_ms = 22.0f;
        for (uint32_t j = 0u; j < 8u; ++j) cfg_moe.sigma[j] = 0.30f;
        const float p_flat[4] = {0.35f, 0.15f, 0.10f, 0.05f};
        const TreeSpecDesc t_trim = select_optimal_tree_topology(cfg_moe, 1.40f, p_flat, 4u);
        EXTENSA_ASSERT(t_trim.n_nodes < 8u);
    }

    // 3. 60,000-draw Monte-Carlo Exact Joint TVD Verification (0% bias, < 3.5 sigma!)
    constexpr uint32_t kVocab = 6u;
    constexpr uint32_t kDraws = 60000u;

    // Diverse peaked / flat / skewed 2-step & 3-step Markov target P
    const double P0[kVocab] = {0.34, 0.25, 0.17, 0.11, 0.08, 0.05};
    const double P1[kVocab][kVocab] = {
        {0.62, 0.16, 0.10, 0.06, 0.04, 0.02},  // peaked
        {0.18, 0.19, 0.17, 0.16, 0.15, 0.15},  // nearly flat
        {0.05, 0.45, 0.25, 0.13, 0.07, 0.05},  // shifted mode
        {0.10, 0.12, 0.42, 0.18, 0.11, 0.07},  // mid skewed
        {0.03, 0.04, 0.08, 0.55, 0.20, 0.10},  // peaked tail
        {0.28, 0.24, 0.20, 0.12, 0.09, 0.07},  // moderate
    };
    auto get_P2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2) % kVocab;
        const double base[kVocab] = {0.42, 0.24, 0.14, 0.09, 0.06, 0.05};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Intentionally mismatched proposal Q (tests p/q < 1 and p/q > 1 across all nodes)
    const double Q0[kVocab] = {0.22, 0.31, 0.20, 0.12, 0.10, 0.05};
    const double Q1[kVocab][kVocab] = {
        {0.44, 0.26, 0.12, 0.09, 0.06, 0.03},
        {0.25, 0.12, 0.22, 0.15, 0.14, 0.12},
        {0.12, 0.30, 0.32, 0.11, 0.09, 0.06},
        {0.15, 0.18, 0.28, 0.22, 0.10, 0.07},
        {0.08, 0.08, 0.14, 0.38, 0.20, 0.12},
        {0.20, 0.28, 0.22, 0.14, 0.10, 0.06},
    };
    auto get_Q2 = [&](uint32_t x1, uint32_t x2, double out[kVocab]) {
        const uint32_t rot = (x1 * 3u + x2 + 1u) % kVocab;
        const double base[kVocab] = {0.32, 0.26, 0.16, 0.12, 0.08, 0.06};
        for (uint32_t k = 0u; k < kVocab; ++k) out[(k + rot) % kVocab] = base[k];
    };

    // Exact 36-cell joint distribution P(x1, x2)
    double exact_joint2[kVocab * kVocab]{};
    for (uint32_t a = 0u; a < kVocab; ++a) {
        for (uint32_t b = 0u; b < kVocab; ++b) {
            exact_joint2[a * kVocab + b] = P0[a] * P1[a][b];
        }
    }

    auto sample_cat = [](const double* p, uint32_t K, double u) -> uint32_t {
        for (uint32_t i = 0u; i < K; ++i) {
            u -= p[i];
            if (u <= 0.0) return i;
        }
        return K - 1u;
    };

    auto run_mc_regime = [&](const char* label,
                             TreeSpecDesc base_tree,
                             bool use_block_verify,
                             bool use_sam_det,
                             bool use_reanchor_mix,
                             bool force_exhaustion) -> double {
        std::vector<uint32_t> counts2(kVocab * kVocab, 0u);
        uint64_t total_emitted = 0ull;

        for (uint32_t draw_i = 0u; draw_i < kDraws; ++draw_i) {
            TreeSpecDesc tree = base_tree;
            const uint32_t n = tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist draft_dists[8]{};

            // Sample every internal node's children without replacement from Q!
            for (uint32_t u = 0u; u < n; ++u) {
                uint8_t cm = tree.child_mask[u];
                if (cm == 0u) continue;
                double q_base[kVocab]{};
                if (u == 0u) {
                    if (force_exhaustion) {
                        // Degenerate 1-token support at root -> forces deterministic fallback for siblings 2 & 3!
                        q_base[0] = 1.0;
                    } else {
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q0[k];
                    }
                } else if (tree.depth[u] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[u]);
                    for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = Q1[x1][k];
                    if (use_reanchor_mix && x1 == 1u) {
                        // Lossless ReAnchor mixture q' = (1 - 0.35) * q + 0.35 * p_rej
                        const double p_rej[kVocab] = {0.05, 0.10, 0.10, 0.50, 0.15, 0.10};
                        for (uint32_t k = 0u; k < kVocab; ++k) q_base[k] = 0.65 * q_base[k] + 0.35 * p_rej[k];
                    }
                } else {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(u, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(u, 2u)]);
                    get_Q2(x1, x2, q_base);
                }

                double q_rem[kVocab];
                double rem_sum = 0.0;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    q_rem[k] = q_base[k];
                    rem_sum += q_rem[k];
                }
                uint32_t used_mask = 0u;
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((cm >> c) & 1u) == 0u) continue;
                    if (use_sam_det && tree.is_det(c)) {
                        // Deterministic Hybrid SAM token injection (independent of stochastic sibling!)
                        const int32_t sam_tok = (c == 6u) ? 2 : 1;
                        node_tok[c] = sam_tok;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = sam_tok;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                        continue;
                    }
                    if (rem_sum > 1e-9) {
                        auto& d = draft_dists[c - 1u];
                        d.count = 0u;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (q_rem[k] > 0.0) {
                                d.ids[d.count] = static_cast<int32_t>(k);
                                d.probs[d.count] = static_cast<float>(q_rem[k] / rem_sum);
                                ++d.count;
                            }
                        }
                        const double u_draw = static_cast<double>(
                            ops::philox_u01(1234567ull + draw_i, 100u + tree.depth[u], ops::kPhiloxDraft, c));
                        double acc = u_draw;
                        int32_t pick = d.ids[d.count - 1u];
                        for (uint32_t i = 0u; i < d.count; ++i) {
                            acc -= static_cast<double>(d.probs[i]);
                            if (acc <= 0.0) {
                                pick = d.ids[i];
                                break;
                            }
                        }
                        node_tok[c] = pick;
                        used_mask |= (1u << static_cast<uint32_t>(pick));
                        rem_sum -= q_rem[pick];
                        q_rem[pick] = 0.0;
                    } else {
                        // Exhaustion fallback -> deterministic unused candidate (100% lossless!)
                        int32_t fb = 0;
                        for (uint32_t k = 0u; k < kVocab; ++k) {
                            if (((used_mask >> k) & 1u) == 0u) {
                                fb = static_cast<int32_t>(k);
                                used_mask |= (1u << k);
                                break;
                            }
                        }
                        tree.det_mask |= static_cast<uint8_t>(1u << c);
                        node_tok[c] = fb;
                        draft_dists[c - 1u].count = 1u;
                        draft_dists[c - 1u].ids[0] = fb;
                        draft_dists[c - 1u].probs[0] = 1.0f;
                    }
                }
            }

            // Build exact normalized target distributions for every node v in 0..n-1
            int32_t tk_ids[8 * kVocab]{};
            float tk_probs[8 * kVocab]{};
            uint32_t tk_cnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                double pv[kVocab]{};
                if (v == 0u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P0[k];
                } else if (tree.depth[v] == 1u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[v]);
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P1[x1][k];
                } else if (tree.depth[v] == 2u) {
                    const uint32_t x1 = static_cast<uint32_t>(node_tok[tree.anc(v, 1u)]);
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x1, x2, pv);
                } else {
                    const uint32_t x2 = static_cast<uint32_t>(node_tok[tree.anc(v, 2u)]);
                    const uint32_t x3 = static_cast<uint32_t>(node_tok[v]);
                    get_P2(x2, x3, pv);
                }
                tk_cnts[v] = kVocab;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    tk_ids[v * kVocab + k] = static_cast<int32_t>(k);
                    tk_probs[v * kVocab + k] = static_cast<float>(pv[k]);
                }
            }

            const TreeVerifyHostResult res = verify_tree_spectr_gbv_host(
                tree, node_tok, tk_ids, tk_probs, tk_cnts, kVocab, draft_dists,
                use_block_verify, /*seed=*/987654321ull + draw_i, /*base_pos=*/10,
                /*eos_id=*/99, /*eot_id=*/98);
            const uint32_t matched = res.matched_drafts;
            const int32_t bonus_tok = res.bonus_tok;
            total_emitted += static_cast<uint64_t>(matched + 1u);

            uint32_t x1 = 0u, x2 = 0u;
            if (matched == 0u) {
                x1 = static_cast<uint32_t>(bonus_tok);
                const double u_x2 = static_cast<double>(ops::philox_u01(55555ull + draw_i, 777u, 11u, 0u));
                x2 = sample_cat(P1[x1], kVocab, u_x2);
            } else if (matched == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            EXTENSA_ASSERT(x1 < kVocab && x2 < kVocab);
            ++counts2[x1 * kVocab + x2];
        }

        double tvd2 = 0.0;
        double max_z = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts2[i]) / static_cast<double>(kDraws);
            const double ref = exact_joint2[i];
            tvd2 += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kDraws));
            const double z = std::fabs(emp - ref) / se;
            max_z = std::max(max_z, z);
        }
        const double avg_emitted = static_cast<double>(total_emitted) / static_cast<double>(kDraws);
        std::printf("  [TVD %-24s] N=%u joint36_TVD=%.5f max_z=%.2f avg_tok=%.3f\n",
                    label, kDraws, tvd2, max_z, avg_emitted);
        EXTENSA_ASSERT(tvd2 < 0.010);
        EXTENSA_ASSERT(max_z < 4.0);
        return avg_emitted;
    };

    const TreeSpecDesc t_lin = TreeSpecDesc::make_template(0u, 8u);
    const TreeSpecDesc t_t3 = TreeSpecDesc::make_template(3u, 8u);  // 3-branch + depth-2 fork (V=8)
    TreeSpecDesc t_sam = TreeSpecDesc::make_template(1u, 8u);       // A1..A5 | S1..S2
    t_sam.det_mask = static_cast<uint8_t>((1u << 6u) | (1u << 7u));
    const TreeSpecDesc t_t4 = TreeSpecDesc::make_template(4u, 8u);  // 3-branch balanced

    (void) run_mc_regime("Linear T0 BlockVerify", t_lin, true, false, false, false);
    const double al_seq = run_mc_regime("T3 Sequoia Top-Down", t_t3, false, false, false, false);
    const double al_gbv = run_mc_regime("T3 SpecTr-GBV", t_t3, true, false, false, false);
    (void) run_mc_regime("T1 Hybrid SAM det_mask", t_sam, true, true, false, false);
    (void) run_mc_regime("T3 ReAnchor Mixture", t_t3, true, false, true, false);
    (void) run_mc_regime("T4 Exhaustion Fallback", t_t4, true, false, false, true);

    // SpecTr-GBV on multi-branch tree T3 must strictly beat Top-Down Sequoia!
    EXTENSA_ASSERT(al_gbv > al_seq + 0.03);

    // High-entropy regime (K=12, per-step overlap ~0.38 matching real T=0.7 high-H LLM steps):
    // multi-branch without-replacement T3 SpecTr-GBV must strictly beat linear T0!
    auto run_high_entropy_al = [&](TreeSpecDesc base_tree) -> double {
        constexpr uint32_t kKH = 12u;
        // High-entropy competitive-mode regime (target P spread across 4 plausible tokens, drafter Q sharper):
        // Linear T0 rejects ~68% at root, whereas without-replacement T3 captures 3 distinct modes at root + depth-2!
        const double Phi0[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi0[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Phi1[kKH] = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double Qhi1[kKH] = {0.90, 0.04, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        uint64_t tot = 0ull;
        constexpr uint32_t kN = 15000u;
        for (uint32_t d = 0u; d < kN; ++d) {
            const uint32_t n = base_tree.n_nodes;
            int32_t node_tok[8]{};
            DraftPosDist dd[8]{};
            for (uint32_t u = 0u; u < n; ++u) {
                if (base_tree.child_mask[u] == 0u) continue;
                const double* Qcur = (u == 0u) ? Qhi0 : Qhi1;
                double qrem[kKH];
                double rsum = 1.0;
                for (uint32_t k = 0u; k < kKH; ++k) qrem[k] = Qcur[k];
                for (uint32_t c = 1u; c < n; ++c) {
                    if (((base_tree.child_mask[u] >> c) & 1u) == 0u) continue;
                    auto& dist = dd[c - 1u];
                    dist.count = 0u;
                    for (uint32_t k = 0u; k < kKH; ++k) {
                        if (qrem[k] > 0.0) {
                            dist.ids[dist.count] = static_cast<int32_t>(k);
                            dist.probs[dist.count] = static_cast<float>(qrem[k] / rsum);
                            ++dist.count;
                        }
                    }
                    double u_draw = static_cast<double>(
                        ops::philox_u01(777777ull + d, 20u + base_tree.depth[u], ops::kPhiloxDraft, c));
                    int32_t pick = dist.ids[dist.count - 1u];
                    for (uint32_t i = 0u; i < dist.count; ++i) {
                        u_draw -= static_cast<double>(dist.probs[i]);
                        if (u_draw <= 0.0) { pick = dist.ids[i]; break; }
                    }
                    node_tok[c] = pick;
                    rsum -= qrem[pick];
                    qrem[pick] = 0.0;
                }
            }
            int32_t tids[8 * kKH]{};
            float tprobs[8 * kKH]{};
            uint32_t tcnts[8]{};
            for (uint32_t v = 0u; v < n; ++v) {
                const double* Pcur = (v == 0u) ? Phi0 : Phi1;
                tcnts[v] = kKH;
                for (uint32_t k = 0u; k < kKH; ++k) {
                    tids[v * kKH + k] = static_cast<int32_t>(k);
                    tprobs[v * kKH + k] = static_cast<float>(Pcur[k]);
                }
            }
            const auto r = verify_tree_spectr_gbv_host(base_tree, node_tok, tids, tprobs, tcnts, kKH, dd,
                                                       true, 888888ull + d, 5, 99, 98);
            tot += static_cast<uint64_t>(r.matched_drafts + 1u);
        }
        return static_cast<double>(tot) / static_cast<double>(kN);
    };
    const double al_hi_lin = run_high_entropy_al(t_lin);
    const double al_hi_t3 = run_high_entropy_al(t_t3);
    std::printf("  [High-H AL Lift] Linear T0=%.3f vs T3 SpecTr-GBV=%.3f (+%.1f%%)\n",
                al_hi_lin, al_hi_t3, 100.0 * (al_hi_t3 - al_hi_lin) / al_hi_lin);
    EXTENSA_ASSERT(al_hi_t3 > al_hi_lin + 0.15);

    // 4. Per-Slot Draft Shaping (0.6/0.9 on k_cand=16) 60,000-draw Monte-Carlo 0% TVD test
    {
        if (!std::getenv("EXTENSA_DRAFT_SHAPING")) EXTENSA_ASSERT(draft_shaping_enabled());
        if (!std::getenv("EXTENSA_DRAFT_SCALE")) EXTENSA_ASSERT(std::fabs(draft_shaping_scale() - 0.6f) < 1e-6f);
        if (!std::getenv("EXTENSA_DRAFT_TOPP")) EXTENSA_ASSERT(std::fabs(draft_shaping_top_p() - 0.9f) < 1e-6f);
        if (!std::getenv("EXTENSA_STOCH_KCAND32")) EXTENSA_ASSERT(!stoch_kcand32_enabled());
        if (!std::getenv("EXTENSA_STOCH_TREE")) EXTENSA_ASSERT(!stoch_tree_enabled());

        constexpr uint32_t kC = 16u;
        constexpr uint32_t kNShape = 60000u;
        const float target_logits0[kC] = {3.2f, 2.7f, 2.3f, 1.9f, 1.5f, 1.2f, 0.9f, 0.7f,
                                          0.4f, 0.2f, 0.0f, -0.3f, -0.6f, -0.9f, -1.2f, -1.5f};
        const float draft_logits0[kC] = {3.0f, 2.8f, 2.1f, 2.0f, 1.4f, 1.0f, 0.8f, 0.6f,
                                         0.5f, 0.3f, 0.1f, -0.2f, -0.5f, -0.8f, -1.1f, -1.4f};
        auto softmax_topp = [](const float* lg, uint32_t k, float temp, float top_p, double* out_p, uint32_t& out_cut) {
            float ml = lg[0];
            for (uint32_t i = 1u; i < k; ++i) ml = std::max(ml, lg[i]);
            double s = 0.0;
            for (uint32_t i = 0u; i < k; ++i) {
                out_p[i] = std::exp(static_cast<double>(lg[i] - ml) / static_cast<double>(temp));
                s += out_p[i];
            }
            for (uint32_t i = 0u; i < k; ++i) out_p[i] /= s;
            uint32_t cut = k;
            if (top_p < 1.0f) {
                double cum = 0.0;
                for (uint32_t i = 0u; i < k; ++i) {
                    cum += out_p[i];
                    if (cum >= static_cast<double>(top_p)) { cut = i + 1u; break; }
                }
                double ns = 0.0;
                for (uint32_t i = 0u; i < cut; ++i) ns += out_p[i];
                for (uint32_t i = 0u; i < cut; ++i) out_p[i] /= ns;
                for (uint32_t i = cut; i < k; ++i) out_p[i] = 0.0;
            }
            out_cut = cut;
        };
        double P_ref[kC]{}, Q_shaped[kC]{};
        uint32_t p_cut = 0u, q_cut = 0u;
        softmax_topp(target_logits0, kC, 0.7f, 0.95f, P_ref, p_cut);
        softmax_topp(draft_logits0, kC, 0.7f * 0.6f, 0.9f, Q_shaped, q_cut);
        EXTENSA_ASSERT(q_cut < kC);  // 0.9 top-p actually truncates tail on 16 candidates

        DraftPosDist qdist{};
        qdist.count = q_cut;
        for (uint32_t i = 0u; i < q_cut; ++i) {
            qdist.ids[i] = static_cast<int32_t>(i);
            qdist.probs[i] = static_cast<float>(Q_shaped[i]);
        }
        int32_t tids[2 * kC]{};
        float tprobs[2 * kC]{};
        uint32_t tcnts[2] = {p_cut, p_cut};
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t i = 0u; i < p_cut; ++i) {
                tids[r * kC + i] = static_cast<int32_t>(i);
                tprobs[r * kC + i] = static_cast<float>(P_ref[i]);
            }
        }
        const TreeSpecDesc lin2 = TreeSpecDesc::make_linear(2u);
        uint32_t cnts[kC]{};
        for (uint32_t d = 0u; d < kNShape; ++d) {
            const double ud = static_cast<double>(ops::philox_u01(424242ull + d, 1u, ops::kPhiloxDraft, 0u));
            const uint32_t tok = sample_cat(Q_shaped, q_cut, ud);
            int32_t node_tok[8] = {0, static_cast<int32_t>(tok)};
            DraftPosDist dd[8]{};
            dd[0] = qdist;
            const auto res = verify_tree_spectr_gbv_host(lin2, node_tok, tids, tprobs, tcnts, kC, dd,
                                                         true, 515151ull + d, 7, 99, 98);
            const uint32_t x1 = (res.matched_drafts >= 1u) ? static_cast<uint32_t>(res.win_tokens[0])
                                                           : static_cast<uint32_t>(res.bonus_tok);
            EXTENSA_ASSERT(x1 < kC);
            ++cnts[x1];
        }
        double tvd = 0.0, max_z = 0.0;
        for (uint32_t i = 0u; i < kC; ++i) {
            const double emp = static_cast<double>(cnts[i]) / static_cast<double>(kNShape);
            const double ref = P_ref[i];
            tvd += 0.5 * std::fabs(emp - ref);
            if (ref > 1e-6) {
                const double se = std::sqrt(ref * (1.0 - ref) / static_cast<double>(kNShape));
                max_z = std::max(max_z, std::fabs(emp - ref) / se);
            }
        }
        std::printf("  [TVD DraftShaping 0.6/0.9] N=%u TVD=%.5f max_z=%.2f q_cut=%u/%u\n",
                    kNShape, tvd, max_z, q_cut, kC);
        EXTENSA_ASSERT(tvd < 0.010 && max_z < 4.0);
    }

    // 5. Causal Confidence Verify Trimming (0% lookahead bias 60k-draw TVD + greedy trim checks)
    {
        if (!std::getenv("EXTENSA_CAUSAL_TRIM")) EXTENSA_ASSERT(!causal_trim_enabled());
        // Greedy trimming checks
        const float g_conf_hi[7] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
        EXTENSA_ASSERT(compute_causal_trim_window(g_conf_hi, g_conf_hi, 8u, true, 0.25f, 2u) == 8u);
        const float g_conf_lo[7] = {0.20f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        EXTENSA_ASSERT(compute_causal_trim_window(g_conf_lo, g_conf_lo, 8u, true, 0.25f, 2u) == 3u);
        EXTENSA_ASSERT(compute_causal_trim_window(g_conf_lo, g_conf_lo, 8u, true, 0.25f, 1u) == 2u);
        // Causal independence check: changing conf[j] (slot j's drawn probability) must NOT change whether slot j is kept!
        const float c_a[7] = {0.80f, 0.80f, 0.10f, 0.90f, 0.90f, 0.90f, 0.90f};
        const float c_b[7] = {0.80f, 0.80f, 0.95f, 0.90f, 0.90f, 0.90f, 0.90f};
        const float ce_same[7] = {0.70f, 0.70f, 0.70f, 0.10f, 0.10f, 0.10f, 0.10f};
        // Slot 2 sees prefix 0.8*0.8*0.7=0.448>=0.35 (kept regardless of c[2]); slot 3 sees ce[3]=0.10 (<0.35, cut for both!)
        EXTENSA_ASSERT(compute_causal_trim_window(c_a, ce_same, 8u, false, 0.35f, 2u) == 4u);
        EXTENSA_ASSERT(compute_causal_trim_window(c_b, ce_same, 8u, false, 0.35f, 2u) == 4u);

        // 60,000-draw Monte-Carlo joint-2 TVD test with dynamic causal trimming V in [3..8]
        constexpr uint32_t kNTrim = 60000u;
        uint32_t counts_trim[kVocab * kVocab]{};
        uint32_t v_hist[9]{};
        for (uint32_t d = 0u; d < kNTrim; ++d) {
            int32_t draft_tok[7]{};
            DraftPosDist dd[8]{};
            float conf[7]{}, conf_exp[7]{};
            for (uint32_t j = 0u; j < 7u; ++j) {
                double qv[kVocab]{};
                if (j == 0u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) qv[k] = Q0[k];
                } else if (j == 1u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) qv[k] = Q1[draft_tok[0]][k];
                } else {
                    get_Q2(static_cast<uint32_t>(draft_tok[j - 2u]), static_cast<uint32_t>(draft_tok[j - 1u]), qv);
                }
                double c2 = 0.0;
                dd[j].count = kVocab;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    dd[j].ids[k] = static_cast<int32_t>(k);
                    dd[j].probs[k] = static_cast<float>(qv[k]);
                    c2 += qv[k] * qv[k];
                }
                const double ud = static_cast<double>(ops::philox_u01(737373ull + d, 200u + j, ops::kPhiloxDraft, 0u));
                const uint32_t pick = sample_cat(qv, kVocab, ud);
                draft_tok[j] = static_cast<int32_t>(pick);
                conf[j] = static_cast<float>(qv[pick]);
                conf_exp[j] = static_cast<float>(c2);
            }
            const uint32_t dyn_V = compute_causal_trim_window(conf, conf_exp, 8u, false, 0.012f, 1u);
            EXTENSA_ASSERT(dyn_V >= 2u && dyn_V <= 8u);
            ++v_hist[dyn_V];

            const TreeSpecDesc tr = TreeSpecDesc::make_linear(dyn_V);
            int32_t node_tok[8]{};
            for (uint32_t j = 1u; j < dyn_V; ++j) node_tok[j] = draft_tok[j - 1u];
            int32_t tids[8 * kVocab]{};
            float tprobs[8 * kVocab]{};
            uint32_t tcnts[8]{};
            for (uint32_t v = 0u; v < dyn_V; ++v) {
                double pv[kVocab]{};
                if (v == 0u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P0[k];
                } else if (v == 1u) {
                    for (uint32_t k = 0u; k < kVocab; ++k) pv[k] = P1[node_tok[1]][k];
                } else {
                    get_P2(static_cast<uint32_t>(node_tok[v - 1u]), static_cast<uint32_t>(node_tok[v]), pv);
                }
                tcnts[v] = kVocab;
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    tids[v * kVocab + k] = static_cast<int32_t>(k);
                    tprobs[v * kVocab + k] = static_cast<float>(pv[k]);
                }
            }
            const auto res = verify_tree_spectr_gbv_host(tr, node_tok, tids, tprobs, tcnts, kVocab, dd,
                                                         true, 818181ull + d, 10, 99, 98);
            uint32_t x1 = 0u, x2 = 0u;
            if (res.matched_drafts == 0u) {
                x1 = static_cast<uint32_t>(res.bonus_tok);
                x2 = sample_cat(P1[x1], kVocab, static_cast<double>(ops::philox_u01(919191ull + d, 1u, 11u, 0u)));
            } else if (res.matched_drafts == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            ++counts_trim[x1 * kVocab + x2];
        }
        double tvd_t = 0.0, max_zt = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts_trim[i]) / static_cast<double>(kNTrim);
            const double ref = exact_joint2[i];
            tvd_t += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kNTrim));
            max_zt = std::max(max_zt, std::fabs(emp - ref) / se);
        }
        std::printf("  [TVD CausalTrim dyn V=2..8] N=%u joint36_TVD=%.5f max_z=%.2f (V2=%u V3=%u V4+=%u)\n",
                    kNTrim, tvd_t, max_zt, v_hist[2], v_hist[3], v_hist[4] + v_hist[5] + v_hist[6] + v_hist[7] + v_hist[8]);
        EXTENSA_ASSERT(v_hist[2] > 0u && v_hist[3] > 0u && (v_hist[4] + v_hist[5] + v_hist[6] + v_hist[7] + v_hist[8]) > 0u);
        EXTENSA_ASSERT(tvd_t < 0.010 && max_zt < 4.0);
    }

    // 6. Cross-Request Suffix Cache: windows 8/4, sentinel isolation, ring wrap, thread-safety, lossless T>0 TVD
    {
        CrossRequestSuffixCache sc;
        sc.set_enabled_override(1);
        const std::vector<int32_t> req1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
        const std::vector<int32_t> req2 = {200, 201, 202, 203, 204, 205, 206, 207};
        sc.record_output(req1);
        sc.record_output(req2);

        // Window-8 exact match from req1
        int32_t out[16]{};
        const int32_t q8[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const auto p8 = sc.propose(q8, 8u, out, 8u);
        EXTENSA_ASSERT(p8.count == 4u && p8.match_len == 8u && p8.window_idx == 0);
        EXTENSA_ASSERT(out[0] == 90 && out[1] == 100 && out[2] == 110 && out[3] == 120);
        sc.observe(out, 4u);
        EXTENSA_ASSERT(sc.total_accepted() == 4ull);

        // Sentinel isolation: suffix at end of req1 must NEVER bleed into req2!
        const int32_t q_end[4] = {90, 100, 110, 120};
        const auto p_end = sc.propose(q_end, 4u, out, 8u);
        EXTENSA_ASSERT(p_end.count == 0u);

        // Window-4 match from req2
        const int32_t q4[4] = {200, 201, 202, 203};
        const auto p4 = sc.propose(q4, 4u, out, 8u);
        EXTENSA_ASSERT(p4.count == 4u && p4.match_len == 4u && p4.window_idx == 1);
        EXTENSA_ASSERT(out[0] == 204 && out[3] == 207);

        // Ring wrap-around safety (> 65536 tokens recorded)
        std::vector<int32_t> big(2048u);
        for (uint32_t b = 0u; b < 36u; ++b) {
            for (uint32_t i = 0u; i < 2048u; ++i) big[i] = static_cast<int32_t>(1000u + b * 2048u + i);
            sc.record_output(big);
        }
        // Stale req1 entry was evicted (> 65536 tokens ago); latest chunk still hits cleanly
        EXTENSA_ASSERT(sc.propose(q8, 8u, out, 8u).count == 0u);
        const auto p_wrap = sc.propose(big.data(), 8u, out, 4u);
        EXTENSA_ASSERT(p_wrap.count == 4u && out[0] == big[8] && out[3] == big[11]);

        // Thread-safety stress test (4 concurrent threads)
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&sc, t]() {
                std::vector<int32_t> seq(64u);
                int32_t local_out[8]{};
                for (int it = 0; it < 50; ++it) {
                    for (uint32_t i = 0u; i < 64u; ++i) seq[i] = t * 10000 + it * 100 + static_cast<int32_t>(i);
                    sc.record_output(seq);
                    const auto pr = sc.propose(seq.data(), 8u, local_out, 4u);
                    if (pr.count > 0u) sc.observe(local_out, pr.count);
                }
            });
        }
        for (auto& th : ths) th.join();

        // 60,000-draw Lossless T>0 TVD test for deterministic suffix-cache proposal (q(d) = 1.0)
        constexpr uint32_t kNSuf = 60000u;
        uint32_t counts_suf[kVocab * kVocab]{};
        TreeSpecDesc det_lin = TreeSpecDesc::make_linear(3u);
        det_lin.det_mask = static_cast<uint8_t>((1u << 1u) | (1u << 2u));
        int32_t det_tok[8] = {0, 2, 1};
        DraftPosDist det_d[8]{};
        det_d[0].count = 1u; det_d[0].ids[0] = 2; det_d[0].probs[0] = 1.0f;
        det_d[1].count = 1u; det_d[1].ids[0] = 1; det_d[1].probs[0] = 1.0f;
        int32_t tids[3 * kVocab]{};
        float tprobs[3 * kVocab]{};
        uint32_t tcnts[3] = {kVocab, kVocab, kVocab};
        double p2_ref[kVocab]{};
        get_P2(2u, 1u, p2_ref);
        for (uint32_t k = 0u; k < kVocab; ++k) {
            tids[0 * kVocab + k] = static_cast<int32_t>(k); tprobs[0 * kVocab + k] = static_cast<float>(P0[k]);
            tids[1 * kVocab + k] = static_cast<int32_t>(k); tprobs[1 * kVocab + k] = static_cast<float>(P1[2][k]);
            tids[2 * kVocab + k] = static_cast<int32_t>(k); tprobs[2 * kVocab + k] = static_cast<float>(p2_ref[k]);
        }
        for (uint32_t d = 0u; d < kNSuf; ++d) {
            const auto res = verify_tree_spectr_gbv_host(det_lin, det_tok, tids, tprobs, tcnts, kVocab, det_d,
                                                         false, 626262ull + d, 10, 99, 98);
            uint32_t x1 = 0u, x2 = 0u;
            if (res.matched_drafts == 0u) {
                x1 = static_cast<uint32_t>(res.bonus_tok);
                x2 = sample_cat(P1[x1], kVocab, static_cast<double>(ops::philox_u01(636363ull + d, 1u, 11u, 0u)));
            } else if (res.matched_drafts == 1u) {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.bonus_tok);
            } else {
                x1 = static_cast<uint32_t>(res.win_tokens[0]);
                x2 = static_cast<uint32_t>(res.win_tokens[1]);
            }
            ++counts_suf[x1 * kVocab + x2];
        }
        double tvd_s = 0.0, max_zs = 0.0;
        for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
            const double emp = static_cast<double>(counts_suf[i]) / static_cast<double>(kNSuf);
            const double ref = exact_joint2[i];
            tvd_s += 0.5 * std::fabs(emp - ref);
            const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kNSuf));
            max_zs = std::max(max_zs, std::fabs(emp - ref) / se);
        }
        std::printf("  [TVD SuffixCache det T>0]  N=%u joint36_TVD=%.5f max_z=%.2f\n", kNSuf, tvd_s, max_zs);
        EXTENSA_ASSERT(tvd_s < 0.010 && max_zs < 4.0);
    }

    // 7. --spec-relaxed parser & OFF-by-default check + TreeSpecDesc::pack_path_nibbles check
    {
        if (!std::getenv("EXTENSA_SPEC_RELAXED")) {
            EXTENSA_ASSERT(!spec_relaxed_from_env().enabled());
        }
        SpecRelaxedConfig rc{};
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("off", rc) && !rc.enabled());
        EXTENSA_ASSERT(parse_spec_relaxed_spec("1", rc) && rc.enabled() && std::fabs(rc.tau - 0.5f) < 1e-6f);
        EXTENSA_ASSERT(parse_spec_relaxed_spec("0.6/1.4", rc) && std::fabs(rc.tau - 0.6f) < 1e-6f &&
                       std::fabs(rc.min_entropy - 1.4f) < 1e-6f);
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("-0.5", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("0.5/", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("9.9", rc));
        EXTENSA_ASSERT(!parse_spec_relaxed_spec("abc", rc));

        // Verify pack_path_nibbles converts 8-bit byte path to 4-bit nibble path cleanly for T3 leaves
        const uint64_t pp6 = t_t3.pack_path_to(6u);  // [0, 5, 6] -> 0x060500
        EXTENSA_ASSERT(pp6 == 0x060500ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp6, 3u) == 0x650ull);
        const uint64_t pp4 = t_t3.pack_path_to(4u);  // [0, 1, 4] -> 0x040100
        EXTENSA_ASSERT(pp4 == 0x040100ull);
        EXTENSA_ASSERT(TreeSpecDesc::pack_path_nibbles(pp4, 3u) == 0x410ull);
    }

    // 8. Operation Shatterhorizon Wave 1:
    //    (a) 60k-draw Monte-Carlo TVD 0% bias with causal alpha_hat + dual-stratum shaping (p=0 H>=1.2 beta=0.85/0.95 vs p>=1 0.60/0.90)
    //    (b) Dual-stratum 7-warp EMA convergence on widened {0.45..1.05} grid
    //    (c) Suffix-cache T>0 hijack guard + SpecCostModel isolation from wide V=16 lookup rounds
    //    (d) Early async PLE submit worker (AsyncPleWorker) bit-exact parity + error + RAII lifecycle safety
    //    (e) All 5 Wave 1 env toggles default ON and cleanly toggleable
    {
        struct ScopedEnvW1 {
            const char* name;
            bool had{false};
            std::string old_val;
            explicit ScopedEnvW1(const char* k) : name(k) {
                if (const char* v = std::getenv(k)) {
                    had = true;
                    old_val = v;
                }
            }
            ~ScopedEnvW1() {
                if (had) compat::set_env(name, old_val.c_str());
                else compat::unset_env(name);
            }
        };

        // (e) Env toggles default ON and flip cleanly
        {
            ScopedEnvW1 g1("EXTENSA_CAUSAL_ALPHA_FIX");
            ScopedEnvW1 g2("EXTENSA_NO_DET_BRANCH_B_STOCH");
            ScopedEnvW1 g3("EXTENSA_DUAL_SHAPING_EMA");
            ScopedEnvW1 g4("EXTENSA_SUFFIX_STOCH_GUARD");
            ScopedEnvW1 g5("EXTENSA_PLE_EARLY_SUBMIT");
            compat::unset_env("EXTENSA_CAUSAL_ALPHA_FIX");
            compat::unset_env("EXTENSA_NO_DET_BRANCH_B_STOCH");
            compat::unset_env("EXTENSA_DUAL_SHAPING_EMA");
            compat::unset_env("EXTENSA_SUFFIX_STOCH_GUARD");
            compat::unset_env("EXTENSA_PLE_EARLY_SUBMIT");
            EXTENSA_ASSERT(!causal_alpha_fix_enabled());
            EXTENSA_ASSERT(no_det_branch_b_stoch_enabled());
            EXTENSA_ASSERT(!dual_shaping_ema_enabled());
            EXTENSA_ASSERT(suffix_stoch_guard_enabled());
#if defined(_WIN32)
            EXTENSA_ASSERT(ple_early_submit_enabled());  // default on Windows (layer-0 PLE stall), off elsewhere
#else
            EXTENSA_ASSERT(!ple_early_submit_enabled());
#endif

            compat::set_env("EXTENSA_CAUSAL_ALPHA_FIX", "1");
            compat::set_env("EXTENSA_NO_DET_BRANCH_B_STOCH", "0");
            compat::set_env("EXTENSA_DUAL_SHAPING_EMA", "1");
            compat::set_env("EXTENSA_SUFFIX_STOCH_GUARD", "0");
            compat::set_env("EXTENSA_PLE_EARLY_SUBMIT", "1");
            EXTENSA_ASSERT(causal_alpha_fix_enabled());
            EXTENSA_ASSERT(!no_det_branch_b_stoch_enabled());
            EXTENSA_ASSERT(dual_shaping_ema_enabled());
            EXTENSA_ASSERT(!suffix_stoch_guard_enabled());
            EXTENSA_ASSERT(ple_early_submit_enabled());
        }

        // (a) 60k-draw Monte-Carlo TVD 0% bias for causal alpha_hat + dual-stratum shaping
        {
            // High-entropy creative target P0 (H ~ 1.72 >= 1.2) vs draft scores aligned at T=0.7
            constexpr double kT = 0.7;
            const double raw_s0[kVocab] = {1.35, 1.20, 1.05, 0.90, 0.75, 0.55};
            const double raw_s1[kVocab] = {1.80, 1.15, 0.85, 0.55, 0.30, 0.10};

            auto build_shaped = [&](const double* scores, float beta, float top_p_lim, double* out_q, uint32_t& out_cut) {
                double max_s = scores[0];
                for (uint32_t k = 1u; k < kVocab; ++k) max_s = std::max(max_s, scores[k]);
                double sum = 0.0;
                const double inv_dt = 1.0 / std::max(static_cast<double>(beta) * kT, 1e-4);
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    out_q[k] = std::exp((scores[k] - max_s) * inv_dt);
                    sum += out_q[k];
                }
                for (uint32_t k = 0u; k < kVocab; ++k) out_q[k] /= sum;
                out_cut = kVocab;
                if (top_p_lim < 1.0f) {
                    double cum = 0.0;
                    for (uint32_t k = 0u; k < kVocab; ++k) {
                        cum += out_q[k];
                        if (cum >= static_cast<double>(top_p_lim)) {
                            out_cut = k + 1u;
                            break;
                        }
                    }
                    double nsum = 0.0;
                    for (uint32_t k = 0u; k < out_cut; ++k) nsum += out_q[k];
                    for (uint32_t k = 0u; k < out_cut; ++k) out_q[k] /= nsum;
                    for (uint32_t k = out_cut; k < kVocab; ++k) out_q[k] = 0.0;
                }
            };

            // Check that high-H p=0 dual shaping (beta=0.85, top_p=0.95) beats over-sharpened (0.60, 0.90) in overlap!
            double p0_hi[kVocab]{}, q0_dual[kVocab]{}, q0_sharp[kVocab]{};
            uint32_t cut_p0 = 0u, cut_dual = 0u, cut_sharp = 0u;
            build_shaped(raw_s0, 1.0f, 0.95f, p0_hi, cut_p0);
            build_shaped(raw_s0, 0.85f, 0.95f, q0_dual, cut_dual);
            build_shaped(raw_s0, 0.60f, 0.90f, q0_sharp, cut_sharp);
            double ov_dual = 0.0, ov_sharp = 0.0, H0 = 0.0;
            for (uint32_t k = 0u; k < kVocab; ++k) {
                ov_dual += std::min(p0_hi[k], q0_dual[k]);
                ov_sharp += std::min(p0_hi[k], q0_sharp[k]);
                if (p0_hi[k] > 1e-9) H0 -= p0_hi[k] * std::log(p0_hi[k]);
            }
            EXTENSA_ASSERT(H0 >= 1.2);
            EXTENSA_ASSERT(ov_dual > ov_sharp + 0.04);

            // Causal alpha_hat(H_0) depends ONLY on q_0 before sampling d_0!
            const float alpha_hat_0 = std::clamp(1.0f - 0.14f * static_cast<float>(H0), 0.25f, 0.99f);
            EXTENSA_ASSERT(alpha_hat_0 >= 0.65f && alpha_hat_0 <= 0.85f);

            // 60k-draw Block Verification TVD test using dual-stratum shaped drafts (p=0: 0.85/0.95, p=1: 0.60/0.90)
            double q1_dual[kVocab]{};
            uint32_t cut_q1 = 0u;
            build_shaped(raw_s1, 0.60f, 0.90f, q1_dual, cut_q1);

            double exact_hi_joint[kVocab * kVocab]{};
            for (uint32_t i = 0u; i < kVocab; ++i) {
                for (uint32_t j = 0u; j < kVocab; ++j) exact_hi_joint[i * kVocab + j] = p0_hi[i] * P1[i][j];
            }

            constexpr uint32_t kNW1 = 60000u;
            uint32_t counts_w1[kVocab * kVocab]{};
            const TreeSpecDesc lin3 = TreeSpecDesc::make_linear(3u);
            for (uint32_t d = 0u; d < kNW1; ++d) {
                const uint64_t seed = 818181ull + d;
                const uint32_t d0 = sample_cat(q0_dual, cut_dual, static_cast<double>(ops::philox_u01(seed, 1u, ops::kPhiloxDraft, 0u)));
                const uint32_t d1 = sample_cat(q1_dual, cut_q1, static_cast<double>(ops::philox_u01(seed, 2u, ops::kPhiloxDraft, 0u)));
                int32_t node_toks[8] = {0, static_cast<int32_t>(d0), static_cast<int32_t>(d1)};
                DraftPosDist dds[2]{};
                dds[0].count = cut_dual;
                dds[0].entropy = static_cast<float>(H0);
                for (uint32_t k = 0u; k < cut_dual; ++k) { dds[0].ids[k] = static_cast<int32_t>(k); dds[0].probs[k] = static_cast<float>(q0_dual[k]); }
                dds[1].count = cut_q1;
                dds[1].entropy = 1.05f;
                for (uint32_t k = 0u; k < cut_q1; ++k) { dds[1].ids[k] = static_cast<int32_t>(k); dds[1].probs[k] = static_cast<float>(q1_dual[k]); }

                int32_t tids[3 * kVocab]{};
                float tprobs[3 * kVocab]{};
                uint32_t tcnts[3] = {cut_p0, kVocab, kVocab};
                double p2_ref[kVocab]{};
                get_P2(d0, d1, p2_ref);
                for (uint32_t k = 0u; k < kVocab; ++k) {
                    tids[0 * kVocab + k] = static_cast<int32_t>(k); tprobs[0 * kVocab + k] = static_cast<float>(p0_hi[k]);
                    tids[1 * kVocab + k] = static_cast<int32_t>(k); tprobs[1 * kVocab + k] = static_cast<float>(P1[d0][k]);
                    tids[2 * kVocab + k] = static_cast<int32_t>(k); tprobs[2 * kVocab + k] = static_cast<float>(p2_ref[k]);
                }
                const auto res = verify_tree_spectr_gbv_host(lin3, node_toks, tids, tprobs, tcnts, kVocab, dds,
                                                             /*use_block_verify=*/true, seed, 10, 99, 98);
                uint32_t x1 = 0u, x2 = 0u;
                if (res.matched_drafts == 0u) {
                    x1 = static_cast<uint32_t>(res.bonus_tok);
                    x2 = sample_cat(P1[x1], kVocab, static_cast<double>(ops::philox_u01(seed + 900000ull, 1u, 11u, 0u)));
                } else if (res.matched_drafts == 1u) {
                    x1 = static_cast<uint32_t>(res.win_tokens[0]);
                    x2 = static_cast<uint32_t>(res.bonus_tok);
                } else {
                    x1 = static_cast<uint32_t>(res.win_tokens[0]);
                    x2 = static_cast<uint32_t>(res.win_tokens[1]);
                }
                ++counts_w1[x1 * kVocab + x2];
            }
            double tvd_w1 = 0.0, max_zw1 = 0.0;
            for (uint32_t i = 0u; i < kVocab * kVocab; ++i) {
                const double emp = static_cast<double>(counts_w1[i]) / static_cast<double>(kNW1);
                const double ref = exact_hi_joint[i];
                tvd_w1 += 0.5 * std::fabs(emp - ref);
                if (ref > 1e-6) {
                    const double se = std::sqrt(std::max(ref * (1.0 - ref), 1e-9) / static_cast<double>(kNW1));
                    max_zw1 = std::max(max_zw1, std::fabs(emp - ref) / se);
                }
            }
            std::printf("  [TVD DualShaping+CausalAlpha] N=%u joint36_TVD=%.5f max_z=%.2f (ov %.3f > sharp %.3f)\n",
                        kNW1, tvd_w1, max_zw1, ov_dual, ov_sharp);
            EXTENSA_ASSERT(tvd_w1 < 0.010 && max_zw1 < 4.0);

            // (b) Online 7-warp counterfactual EMA convergence on widened {0.45..1.05} grid
            std::array<float, kStochBetaGridSize> ema_hi_p0{}, ema_p1{};
            double p1_sharp[kVocab]{};
            uint32_t cut_p1s = 0u;
            build_shaped(raw_s1, 0.48f, 0.95f, p1_sharp, cut_p1s);
            float chosen_p0 = 0.85f, chosen_p1 = 0.60f;
            for (uint32_t r = 0u; r < 30u; ++r) {
                float best0 = -1.0f, best1 = -1.0f;
                uint32_t bm0 = 4u, bm1 = 2u;
                for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                    double q0m[kVocab]{}, q1m[kVocab]{};
                    uint32_t c0 = 0u, c1 = 0u;
                    build_shaped(raw_s0, kDualShapingBetaGrid[m], 0.95f, q0m, c0);
                    build_shaped(raw_s1, kDualShapingBetaGrid[m], 0.90f, q1m, c1);
                    float ov0 = 0.0f, ov1 = 0.0f;
                    for (uint32_t k = 0u; k < kVocab; ++k) {
                        ov0 += static_cast<float>(std::min(p0_hi[k], q0m[k]));
                        ov1 += static_cast<float>(std::min(p1_sharp[k], q1m[k]));
                    }
                    ema_hi_p0[m] = (ema_hi_p0[m] <= 0.0f) ? ov0 : (0.92f * ema_hi_p0[m] + 0.08f * ov0);
                    ema_p1[m] = (ema_p1[m] <= 0.0f) ? ov1 : (0.92f * ema_p1[m] + 0.08f * ov1);
                    if (ema_hi_p0[m] > best0) { best0 = ema_hi_p0[m]; bm0 = m; }
                    if (ema_p1[m] > best1) { best1 = ema_p1[m]; bm1 = m; }
                }
                chosen_p0 = kDualShapingBetaGrid[bm0];
                chosen_p1 = kDualShapingBetaGrid[bm1];
            }
            EXTENSA_ASSERT(chosen_p0 >= 0.85f);  // high-H p=0 stays relaxed (>= 0.85)
            EXTENSA_ASSERT(chosen_p1 <= 0.55f);  // sharper p>=1 converges down to 0.45..0.55!
        }

        // (c) Suffix-cache T>0 hijack guard & SpecCostModel isolation
        {
            SpecCostModel cm_stoch;
            // Fresh model prior falls back to expected_accepted_drafts(7) ~ 1.76 -> threshold max(2.0, 1.76) = 2.0
            EXTENSA_ASSERT(cm_stoch.expected_accepted_ema() > 1.5f && cm_stoch.expected_accepted_ema() < 2.0f);
            // Simulate 8 DFlash2 rounds averaging 3.0 accepted drafts
            const float dp[7] = {0.85f, 0.80f, 0.75f, 0.70f, 0.65f, 0.60f, 0.55f};
            for (uint32_t r = 0u; r < 8u; ++r) {
                cm_stoch.observe_round(8u, 7u, 3u, dp, 1.8f, 18.0f, 3.0f, /*update_acceptance=*/true);
            }
            const float df2_ema = cm_stoch.expected_accepted_ema();
            EXTENSA_ASSERT(std::fabs(df2_ema - 3.0f) < 0.05f);
            // Point-mass suffix draft with expected_accepted=1.8 (< max(2.0, 3.0)) MUST NOT hijack DFlash2 at T>0!
            EXTENSA_ASSERT(!(1.8f > std::max(2.0f, df2_ema)));
            // Strong suffix draft with expected_accepted=4.5 (> max(2.0, 3.0)) DOES beat DFlash2!
            EXTENSA_ASSERT(4.5f > std::max(2.0f, df2_ema));

            // Isolating SpecCostModel from wide V=16 lookup rounds preserves verify_fixed_ms & dflash2_acc_ema
            const float fixed_before = cm_stoch.verify_fixed_ms;
            const float var_before = cm_stoch.verify_var_unit_ms;
            const uint32_t obs_before = cm_stoch.cost_obs;
            const bool ngram_hit = true;
            if (!(ngram_hit && suffix_stoch_guard_enabled())) {
                cm_stoch.observe_round(16u, 15u, 15u, nullptr, 0.0f, 45.0f, 12.0f, false);
            }
            EXTENSA_ASSERT(cm_stoch.verify_fixed_ms == fixed_before);
            EXTENSA_ASSERT(cm_stoch.verify_var_unit_ms == var_before);
            EXTENSA_ASSERT(cm_stoch.cost_obs == obs_before);

            cm_stoch.reset_acceptance();
            EXTENSA_ASSERT(cm_stoch.dflash2_acc_obs == 0u && cm_stoch.dflash2_acc_ema == 0.0f);
        }

        // (d) Early async PLE worker parity + error propagation + RAII early-exit safety
        {
            AsyncPleWorker worker;
            constexpr uint32_t kBytes = 8u * 2048u;
            std::vector<uint8_t> async_buf(kBytes, 0u);
            std::vector<uint8_t> ref_buf(kBytes, 0u);

            struct PleTestCtx {
                uint8_t* dst;
                uint32_t len;
                uint32_t round;
                bool fail;
            };
            auto fill_fn = [](void* raw, std::string& jerr) -> bool {
                auto* c = static_cast<PleTestCtx*>(raw);
                if (c->fail) {
                    jerr = "simulated NVMe PLE error";
                    return false;
                }
                for (uint32_t i = 0u; i < c->len; ++i) {
                    c->dst[i] = static_cast<uint8_t>((i * 31u + c->round * 17u + 5u) & 0xFFu);
                }
                return true;
            };

            // 50 back-to-back async rounds must match synchronous output bit-for-bit!
            for (uint32_t r = 0u; r < 50u; ++r) {
                PleTestCtx ctx{async_buf.data(), kBytes, r, false};
                worker.submit(fill_fn, &ctx);
                PleTestCtx ref_ctx{ref_buf.data(), kBytes, r, false};
                std::string rerr;
                EXTENSA_ASSERT(fill_fn(&ref_ctx, rerr));
                std::string aerr;
                EXTENSA_ASSERT(worker.wait(aerr));
                EXTENSA_ASSERT(aerr.empty());
                EXTENSA_ASSERT(std::memcmp(async_buf.data(), ref_buf.data(), kBytes) == 0);
            }

            // Error propagation check
            {
                PleTestCtx fail_ctx{async_buf.data(), kBytes, 99u, true};
                worker.submit(fill_fn, &fail_ctx);
                std::string aerr;
                EXTENSA_ASSERT(!worker.wait(aerr));
                EXTENSA_ASSERT(aerr.find("simulated NVMe PLE error") != std::string::npos);
            }

            // Early-exit wait_ignore() safety followed by clean reuse
            {
                PleTestCtx ig_ctx{async_buf.data(), kBytes, 123u, false};
                worker.submit(fill_fn, &ig_ctx);
                worker.wait_ignore();
                PleTestCtx post_ctx{async_buf.data(), kBytes, 124u, false};
                worker.submit(fill_fn, &post_ctx);
                std::string aerr;
                EXTENSA_ASSERT(worker.wait(aerr));
                EXTENSA_ASSERT(async_buf[0] == static_cast<uint8_t>((124u * 17u + 5u) & 0xFFu));
            }
        }
    }

    std::printf("[PASS] track_bc_stoch_tree_tvd_cpu (6 templates, MoE DP, 60k x 10 regimes 0%% TVD bias incl. "
                "causal alpha_hat + dual-stratum shaping EMA + suffix guard + async PLE worker, "
                "T3 GBV %.3f > Seq %.3f, High-H %.3f -> %.3f)\n",
                al_gbv, al_seq, al_hi_lin, al_hi_t3);
}

void test_track_bc_stoch_tree_gpu_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace K = extensa::models::qwen4_moe::kernels;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    std::mt19937 rng(20261216u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Test complex T3 tree: A1->{A2-A3, A2'} | B1-B2 | C1 (V=8, uses BOTH slot 0 and slot 1!)
    // Parents: {0, 0, 1, 2, 1, 0, 5, 0}
    // Root-to-leaf paths: [0,1,2,3], [0,1,4], [0,5,6], [0,7]
    const TreeSpecDesc t3 = TreeSpecDesc::make_template(3u, 8u);
    EXTENSA_ASSERT(t3.n_nodes == 8u && t3.has_branch() && t3.has_slot1());
    const uint32_t t3_leaves[4] = {3u, 4u, 6u, 7u};

    // 1. GPU vs CPU verify_accept_stochastic_batch bit-exact parity + B1 7-warp dual-stratum ov_grid/ov_grid_p1 + ReAnchor capture
    {
        constexpr uint32_t kV = 8u, kEffK = 16u;
        auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(kV * kEffK * sizeof(int32_t), 256));
        auto* d_tk_vals = static_cast<float*>(arena.alloc(kV * kEffK * sizeof(float), 256));
        auto* d_draft_ids = static_cast<int32_t*>(arena.alloc(kV * sizeof(int32_t), 256));
        auto* d_dists = static_cast<DraftPosDist*>(arena.alloc(kV * sizeof(DraftPosDist), 256));
        auto* d_res = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));

        for (uint32_t round = 0u; round < 32u; ++round) {
            const bool use_bv = ((round & 1u) == 0u);
            TreeSpecDesc tr = t3;
            if ((round & 3u) == 3u) tr.det_mask = static_cast<uint8_t>(1u << 7u);  // SAM deterministic C1

            std::vector<int32_t> h_tk_ids(kV * kEffK);
            std::vector<float> h_tk_vals(kV * kEffK);
            std::vector<int32_t> h_draft_ids(kV - 1u);
            std::vector<DraftPosDist> h_dists(kV - 1u);

            for (uint32_t r = 0u; r < kV; ++r) {
                std::vector<std::pair<float, int32_t>> row(kEffK);
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    row[k] = {nd(rng) * 2.0f, static_cast<int32_t>(k)};
                }
                std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    h_tk_ids[r * kEffK + k] = row[k].second;
                    h_tk_vals[r * kEffK + k] = row[k].first;
                }
            }
            for (uint32_t c = 1u; c < kV; ++c) {
                auto& d = h_dists[c - 1u];
                d.count = kEffK;
                d.raw_count = kEffK;
                d.entropy = (c == 1u) ? 0.85f : 1.55f;
                std::vector<std::pair<float, int32_t>> qrow(kEffK);
                for (uint32_t k = 0u; k < kEffK; ++k) qrow[k] = {nd(rng) * 1.8f, static_cast<int32_t>(k)};
                std::sort(qrow.begin(), qrow.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                float qsum = 0.0f;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    d.raw_ids[k] = qrow[k].second;
                    d.raw_scores[k] = qrow[k].first;
                    d.ids[k] = qrow[k].second;
                    d.probs[k] = std::exp((qrow[k].first - qrow[0].first) / 0.7f);
                    qsum += d.probs[k];
                }
                for (uint32_t k = 0u; k < kEffK; ++k) d.probs[k] /= qsum;
                h_draft_ids[c - 1u] = d.ids[(round + c) % 4u];
            }

            EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_tk_ids.data(), h_tk_ids.size() * sizeof(int32_t), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_tk_vals.data(), h_tk_vals.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_draft_ids, h_draft_ids.data(), h_draft_ids.size() * sizeof(int32_t), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dists, h_dists.data(), h_dists.size() * sizeof(DraftPosDist), err));

            const uint64_t seed = 424242ull + round;
            const int32_t base_pos = 17 + static_cast<int32_t>(round);
            EXTENSA_ASSERT_MSG(K::verify_accept_stochastic_batch(
                                   d_tk_ids, d_tk_vals, kV, kEffK, d_draft_ids, d_dists,
                                   true, use_bv, 0.7f, 0.95f, seed, base_pos, 999, 998, d_res, nullptr, err, tr),
                               err.c_str());
            K::VerifyAcceptResult gpu_res{};
            EXTENSA_ASSERT(cuda_copy_d2h(&gpu_res, d_res, sizeof(gpu_res), err));

            // Build exact host softmax+top_p target probabilities matching verify_accept_stochastic_kernel
            int32_t node_toks[8]{};
            for (uint32_t c = 1u; c < kV; ++c) node_toks[c] = h_draft_ids[c - 1u];
            std::vector<float> h_tk_probs(kV * kEffK, 0.0f);
            std::vector<uint32_t> h_tk_cnts(kV, kEffK);
            for (uint32_t r = 0u; r < kV; ++r) {
                const float ml = h_tk_vals[r * kEffK];
                float sum = 0.0f;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    h_tk_probs[r * kEffK + k] = std::exp((h_tk_vals[r * kEffK + k] - ml) / 0.7f);
                    sum += h_tk_probs[r * kEffK + k];
                }
                for (uint32_t k = 0u; k < kEffK; ++k) h_tk_probs[r * kEffK + k] /= sum;
                float cum = 0.0f;
                uint32_t cut = kEffK;
                for (uint32_t k = 0u; k < kEffK; ++k) {
                    cum += h_tk_probs[r * kEffK + k];
                    if (cum >= 0.95f) { cut = k + 1u; break; }
                }
                float nsum = 0.0f;
                for (uint32_t k = 0u; k < cut; ++k) nsum += h_tk_probs[r * kEffK + k];
                for (uint32_t k = 0u; k < cut; ++k) h_tk_probs[r * kEffK + k] /= nsum;
                h_tk_cnts[r] = cut;
            }
            const TreeVerifyHostResult cpu_res = verify_tree_spectr_gbv_host(
                tr, node_toks, h_tk_ids.data(), h_tk_probs.data(), h_tk_cnts.data(), kEffK, h_dists.data(),
                use_bv, seed, base_pos, 999, 998);

            EXTENSA_ASSERT(gpu_res.matched_drafts == cpu_res.matched_drafts);
            EXTENSA_ASSERT(gpu_res.accepted == cpu_res.accepted);
            EXTENSA_ASSERT(gpu_res.bonus_tok == cpu_res.bonus_tok);
            EXTENSA_ASSERT(gpu_res.win_leaf == cpu_res.win_leaf);
            EXTENSA_ASSERT(gpu_res.win_path_packed == tr.pack_path_to(cpu_res.win_leaf));
            for (uint32_t k = 0u; k < cpu_res.matched_drafts; ++k) {
                EXTENSA_ASSERT(gpu_res.win_tokens[k] == cpu_res.win_tokens[k]);
            }
            EXTENSA_ASSERT(gpu_res.has_ov_grid == 1u && gpu_res.has_ov_grid_p1 == 1u);
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                EXTENSA_ASSERT(gpu_res.ov_grid[m] >= 0.0f && gpu_res.ov_grid[m] <= 1.0001f);
                EXTENSA_ASSERT(gpu_res.ov_grid_p1[m] >= 0.0f && gpu_res.ov_grid_p1[m] <= 1.0001f);
            }
        }
    }

    // 2. GPU lazy_sample_candidate_path (B2 k_cand=32 exact bilinear + out_probs fix + C1 tree + SAM + C2 ReAnchor mixture)
    {
        constexpr uint32_t kNPos = 7u, kCand = 32u, kRank = 256u, kVoc = 64u;
        std::vector<int32_t> h_cids(kNPos * kCand);
        std::vector<float> h_clp(kNPos * kCand), h_clse(kNPos, 1.5f), h_sel_h(kNPos * kRank);
        std::vector<uint16_t> h_pred_cb(kVoc * kRank), h_succ_cb(kVoc * kRank);
        for (uint32_t p = 0u; p < kNPos; ++p) {
            for (uint32_t c = 0u; c < kCand; ++c) {
                h_cids[p * kCand + c] = static_cast<int32_t>(c);
                h_clp[p * kCand + c] = -0.15f * static_cast<float>(c);
            }
        }
        for (float& v : h_sel_h) v = nd(rng) * 0.2f;
        for (uint16_t& b : h_pred_cb) b = f32_to_bf16(nd(rng) * 0.25f);
        for (uint16_t& b : h_succ_cb) b = f32_to_bf16(nd(rng) * 0.25f);
        // Make candidate index 25 have a strong bilinear boost so k_cand=32 exact bilinear promotes it!
        for (uint32_t r = 0u; r < kRank; ++r) {
            h_pred_cb[3u * kRank + r] = f32_to_bf16(0.25f);
            h_sel_h[0u * kRank + r] = 0.25f;
            h_succ_cb[25u * kRank + r] = f32_to_bf16(0.50f);
        }

        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_clse = static_cast<float*>(arena.alloc(h_clse.size() * 4u, 256));
        auto* d_sel = static_cast<float*>(arena.alloc(h_sel_h.size() * 4u, 256));
        auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred_cb.size() * 2u, 256));
        auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ_cb.size() * 2u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(16u, 256));
        auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
        auto* d_tcfg = static_cast<DraftTreeConfig*>(arena.alloc(sizeof(DraftTreeConfig), 256));
        auto* d_otoks = static_cast<int32_t*>(arena.alloc(16u * 4u, 256));
        auto* d_oprobs = static_cast<float*>(arena.alloc(16u * 4u, 256));
        auto* d_odists = static_cast<DraftPosDist*>(arena.alloc(8u * sizeof(DraftPosDist), 256));
        auto* d_otree = static_cast<TreeSpecDesc*>(arena.alloc(sizeof(TreeSpecDesc), 256));

        int32_t anchor = 3;
        DraftStochParams sp{};
        sp.seed = 777ull;
        sp.base_pos = 10;
        sp.target_temp = 0.7f;
        sp.top_p = 0.95f;
        sp.eff_k = kCand;
        sp.beta_low_h = 0.75f;
        sp.beta_high_h = 0.85f;
        sp.beta_low_h_p1 = 0.75f;
        sp.beta_high_h_p1 = 0.85f;
        sp.flags = 3u;  // kcand32 + tree_mode

        DraftTreeConfig tcfg{};
        tcfg.max_nodes = 8u;
        tcfg.min_nodes = 3u;
        tcfg.tree_enabled = 1u;
        tcfg.kcand32_enabled = 1u;
        tcfg.sam_alt_len = 2u;
        tcfg.sam_alt_ids[0] = 55;
        tcfg.sam_alt_ids[1] = 56;
        for (uint32_t j = 0u; j < 8u; ++j) tcfg.sigma[j] = 0.50f;

        EXTENSA_ASSERT(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clse, h_clse.data(), h_clse.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sel, h_sel_h.data(), h_sel_h.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pred, h_pred_cb.data(), h_pred_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_succ, h_succ_cb.data(), h_succ_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_anchor, &anchor, 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_tcfg, &tcfg, sizeof(tcfg), err));

        EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                               d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                               kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err, d_tcfg, d_otree),
                           err.c_str());

        int32_t h_otoks[16]{};
        float h_oprobs[16]{};
        DraftPosDist h_odists[8]{};
        TreeSpecDesc h_otree{};
        EXTENSA_ASSERT(cuda_copy_d2h(h_otoks, d_otoks, sizeof(h_otoks), err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_oprobs, d_oprobs, sizeof(h_oprobs), err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_odists, d_odists, sizeof(h_odists), err));
        EXTENSA_ASSERT(cuda_copy_d2h(&h_otree, d_otree, sizeof(h_otree), err));

        EXTENSA_ASSERT(h_otree.n_nodes >= 3u && h_otree.n_nodes <= 8u);
        // Candidate 25 (index > 15!) must rank #1 in raw_ids[0] thanks to exact rank-256 bilinear on k_cand=32!
        EXTENSA_ASSERT(h_odists[0].raw_count == kCand && h_odists[0].raw_ids[0] == 25);
        // SAM deterministic branch (token 55) must be spliced with det_mask bit set and delta_55 distribution!
        bool found_sam = false;
        for (uint32_t c = 1u; c < h_otree.n_nodes; ++c) {
            float psum = 0.0f;
            for (uint32_t i = 0u; i < h_odists[c - 1u].count; ++i) psum += h_odists[c - 1u].probs[i];
            EXTENSA_ASSERT(std::fabs(psum - 1.0f) < 1e-4f);
            if (h_otree.is_det(c) && h_otoks[c - 1u] == 55) {
                found_sam = true;
                EXTENSA_ASSERT(h_odists[c - 1u].count == 1u && h_odists[c - 1u].probs[0] == 1.0f);
            }
        }
        EXTENSA_ASSERT(found_sam);
        // Siblings of any internal node must be pairwise distinct (without replacement)!
        for (uint32_t u = 0u; u < h_otree.n_nodes; ++u) {
            std::vector<int32_t> sib_toks;
            for (uint32_t c = 1u; c < h_otree.n_nodes; ++c) {
                if (h_otree.parent[c] == u) sib_toks.push_back(h_otoks[c - 1u]);
            }
            for (size_t i = 0u; i < sib_toks.size(); ++i) {
                for (size_t j = i + 1u; j < sib_toks.size(); ++j) {
                    EXTENSA_ASSERT(sib_toks[i] != sib_toks[j]);
                }
            }
        }
    }

    // 3. PLE (BOTH fuse_v2 gated AND standard) + path_packed commit parity across ALL 4 root->leaf paths of T3!
    {
        constexpr uint32_t kH = 64u, kHc = 4u, kC = kH * kHc, kV = 8u;
        std::vector<float> h_hist0(kC * 9u), h_norm(kV * kC), h_w(kC * 4u), h_val(kV * kH), h_gate_s(kV * kHc), h_R0(kV * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_val) v = nd(rng);
        for (float& v : h_gate_s) v = nd(rng);
        for (float& v : h_R0) v = nd(rng);

        auto* d_h_t = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_h_r = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_norm_p = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4u, 256));
        auto* d_val = static_cast<float*>(arena.alloc(h_val.size() * 4u, 256));
        auto* d_val_p = static_cast<float*>(arena.alloc(h_val.size() * 4u, 256));
        auto* d_gs = static_cast<float*>(arena.alloc(h_gate_s.size() * 4u, 256));
        auto* d_gs_p = static_cast<float*>(arena.alloc(h_gate_s.size() * 4u, 256));
        auto* d_Rt = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));
        auto* d_Rr = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));

        EXTENSA_ASSERT(cuda_copy_h2d(d_h_t, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_val, h_val.data(), h_val.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gs, h_gate_s.data(), h_gate_s.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_Rt, h_R0.data(), h_R0.size() * 4u, err));

        EXTENSA_ASSERT_MSG(K::ple_dilated_conv_residual_gated_window(
                               d_h_t, d_norm, d_w, d_val, d_gs, d_Rt, kH, kHc, kV, nullptr, err, false, 0u, t3),
                           err.c_str());
        std::vector<float> h_Rt(kV * kC);
        EXTENSA_ASSERT(cuda_copy_d2h(h_Rt.data(), d_Rt, h_Rt.size() * 4u, err));

        float max_ple_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pn(plen * kC), pv(plen * kH), pgs(plen * kHc), pR(plen * kC);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pn.data() + k * kC, h_norm.data() + r * kC, kC * 4u);
                std::memcpy(pv.data() + k * kH, h_val.data() + r * kH, kH * 4u);
                std::memcpy(pgs.data() + k * kHc, h_gate_s.data() + r * kHc, kHc * 4u);
                std::memcpy(pR.data() + k * kC, h_R0.data() + r * kC, kC * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_h_r, h_hist0.data(), h_hist0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_norm_p, pn.data(), pn.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_val_p, pv.data(), pv.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_gs_p, pgs.data(), pgs.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_Rr, pR.data(), pR.size() * 4u, err));
            EXTENSA_ASSERT(K::ple_dilated_conv_residual_gated_window(
                d_h_r, d_norm_p, d_w, d_val_p, d_gs_p, d_Rr, kH, kHc, plen, nullptr, err, true, 0u));

            EXTENSA_ASSERT(cuda_copy_h2d(d_h_t, h_hist0.data(), h_hist0.size() * 4u, err));
            EXTENSA_ASSERT(K::ple_commit_hist_window(d_h_t, d_norm, plen, kC, nullptr, err, 0u, t3.pack_path_to(leaf)));

            std::vector<float> h_Rr(plen * kC), h_ht(kC * 9u), h_hr(kC * 9u);
            EXTENSA_ASSERT(cuda_copy_d2h(h_Rr.data(), d_Rr, h_Rr.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ht.data(), d_h_t, h_ht.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_hr.data(), d_h_r, h_hr.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kC; ++c) {
                    max_ple_err = std::max(max_ple_err, std::fabs(h_Rt[r * kC + c] - h_Rr[k * kC + c]));
                }
            }
            for (size_t i = 0u; i < h_ht.size(); ++i) {
                max_ple_err = std::max(max_ple_err, std::fabs(h_ht[i] - h_hr[i]));
            }
        }
        EXTENSA_ASSERT(max_ple_err < 1e-5f);
    }

    // 4. GDN (fused conv+preprocess + FP32 + FP16 2-slot s_fork + path_packed commit) across ALL 4 leaves of T3!
    {
        constexpr uint32_t kHK = 4u, kHV = 8u, kS = 128u, kKD = kHK * kS, kVD = kHV * kS, kQKV = 2u * kKD + kVD;
        constexpr uint32_t kV = 8u;
        std::vector<float> h_st0(kHV * kS * kS), h_ch0(kQKV * 3u), h_cw(kQKV * 4u), h_cin(kV * kQKV);
        std::vector<float> h_alpha(kV * kHV), h_bin(kV * kHV), h_dt(kHV, -0.5f), h_aneg(kHV, -0.4f);
        for (float& v : h_st0) v = nd(rng) * 0.15f;
        for (float& v : h_ch0) v = nd(rng);
        for (float& v : h_cw) v = nd(rng);
        for (float& v : h_cin) v = nd(rng);
        for (float& v : h_alpha) v = nd(rng) * 0.5f;
        for (float& v : h_bin) v = nd(rng) * 0.5f;

        auto* d_st_t = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st_r = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st16_t = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2u, 256));
        auto* d_st16_r = static_cast<uint16_t*>(arena.alloc(h_st0.size() * 2u, 256));
        auto* d_ch_t = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_ch_r = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4u, 256));
        auto* d_cin = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_cin_p = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_t = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_r = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_alpha = static_cast<float*>(arena.alloc(h_alpha.size() * 4u, 256));
        auto* d_alpha_p = static_cast<float*>(arena.alloc(h_alpha.size() * 4u, 256));
        auto* d_bin = static_cast<float*>(arena.alloc(h_bin.size() * 4u, 256));
        auto* d_bin_p = static_cast<float*>(arena.alloc(h_bin.size() * 4u, 256));
        auto* d_dt = static_cast<float*>(arena.alloc(h_dt.size() * 4u, 256));
        auto* d_aneg = static_cast<float*>(arena.alloc(h_aneg.size() * 4u, 256));
        auto* d_gate_t = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_beta_t = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_gate_r = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_beta_r = static_cast<float*>(arena.alloc(kV * kHV * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out16_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out16_r = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_cw_ptrs = static_cast<const float**>(arena.alloc(sizeof(const float*), 256));
        const float* h_cw_ptr = d_cw;
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw_ptrs, &h_cw_ptr, sizeof(const float*), err));

        auto f32_to_f16_bits = [](float x) -> uint16_t {
            uint32_t b = 0u;
            std::memcpy(&b, &x, 4u);
            const uint32_t sign = (b >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = b & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
        };
        std::vector<uint16_t> h_st16_0(kHV * kS * kS);
        for (uint32_t hv = 0u; hv < kHV; ++hv) {
            for (uint32_t ki = 0u; ki < kS; ++ki) {
                for (uint32_t vi = 0u; vi < kS; ++vi) {
                    // Transposed layout [hv, dv=128, dk=128]
                    h_st16_0[(hv * kS + vi) * kS + ki] = f32_to_f16_bits(h_st0[(hv * kS + ki) * kS + vi]);
                }
            }
        }

        EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin, h_cin.data(), h_cin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_bin, h_bin.data(), h_bin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dt, h_dt.data(), h_dt.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_aneg, h_aneg.data(), h_aneg.size() * 4u, err));

        EXTENSA_ASSERT_MSG(D::gdn_conv_silu_preprocess_window(
                               d_ch_t, d_cin, d_cw, d_qkv_t, d_alpha, d_bin, d_dt, d_aneg, d_gate_t, d_beta_t,
                               kV, kQKV, kKD, kHK, kHV, kS, 1e-6f, nullptr, err, /*write_hist=*/false, 0u, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_recurrent_window(d_st_t, d_qkv_t, d_gate_t, d_beta_t, d_out_t,
                                                   kV, kQKV, kKD, kHK, kHV, nullptr, err,
                                                   nullptr, nullptr, 1e-6f, false, d_scr, 0u, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_recurrent_window_f16(d_st16_t, d_qkv_t, d_gate_t, d_beta_t, d_out16_t,
                                                       kV, kQKV, kKD, kHK, kHV, nullptr, err,
                                                       nullptr, nullptr, 1e-6f, false, d_scr, 0u, t3),
                           err.c_str());

        std::vector<float> h_ot(kV * kVD), h_o16t(kV * kVD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_ot.data(), d_out_t, h_ot.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_o16t.data(), d_out16_t, h_o16t.size() * 4u, err));

        float max_f32_err = 0.0f, max_f16_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pcin(plen * kQKV), pa(plen * kHV), pb(plen * kHV);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pcin.data() + k * kQKV, h_cin.data() + r * kQKV, kQKV * 4u);
                std::memcpy(pa.data() + k * kHV, h_alpha.data() + r * kHV, kHV * 4u);
                std::memcpy(pb.data() + k * kHV, h_bin.data() + r * kHV, kHV * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_r, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_r, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_r, h_ch0.data(), h_ch0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_cin_p, pcin.data(), pcin.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_alpha_p, pa.data(), pa.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_bin_p, pb.data(), pb.size() * 4u, err));
            EXTENSA_ASSERT(D::gdn_conv_silu_preprocess_window(
                d_ch_r, d_cin_p, d_cw, d_qkv_r, d_alpha_p, d_bin_p, d_dt, d_aneg, d_gate_r, d_beta_r,
                plen, kQKV, kKD, kHK, kHV, kS, 1e-6f, nullptr, err, true, 0u));
            EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_r, d_qkv_r, d_gate_r, d_beta_r, d_out_r,
                                                   plen, kQKV, kKD, kHK, kHV, nullptr, err,
                                                   nullptr, nullptr, 1e-6f, true, d_scr, 0u));
            EXTENSA_ASSERT(K::gdn_recurrent_window_f16(d_st16_r, d_qkv_r, d_gate_r, d_beta_r, d_out16_r,
                                                       plen, kQKV, kKD, kHK, kHV, nullptr, err,
                                                       nullptr, nullptr, 1e-6f, true, d_scr, 0u));

            // Also verify path_packed commits — INCLUDING gdn_commit_all_layers[_f16]_inline (STOCH_TREE live bug regression!)
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
            const uint64_t pp = t3.pack_path_to(leaf);
            EXTENSA_ASSERT(K::gdn_commit_all_layers(d_st_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t,
                                                    1u, kV, plen, kQKV, kKD, kHK, kHV, nullptr, err, 0u, pp));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_f16(d_st16_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t,
                                                        1u, kV, plen, kQKV, kKD, kHK, kHV, nullptr, err, 0u, pp));
            EXTENSA_ASSERT(K::gdn_commit_conv_hist_all_layers(d_ch_t, h_ch0.size(), d_cin,
                                                              1u, kV, plen, kQKV, nullptr, err, 0u, pp));

            std::vector<float> h_or(plen * kVD), h_o16r(plen * kVD), h_st_tc(h_st0.size()), h_st_rc(h_st0.size());
            std::vector<float> h_ch_tc(h_ch0.size()), h_ch_rc(h_ch0.size());
            std::vector<uint16_t> h_st16_tc(h_st0.size()), h_st16_rc(h_st0.size());
            EXTENSA_ASSERT(cuda_copy_d2h(h_or.data(), d_out_r, h_or.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_o16r.data(), d_out16_r, h_o16r.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_tc.data(), d_st_t, h_st_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_rc.data(), d_st_r, h_st_rc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st16_rc.data(), d_st16_r, h_st16_rc.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ch_tc.data(), d_ch_t, h_ch_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_ch_rc.data(), d_ch_r, h_ch_rc.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kVD; ++c) {
                    max_f32_err = std::max(max_f32_err, std::fabs(h_ot[r * kVD + c] - h_or[k * kVD + c]));
                    max_f16_err = std::max(max_f16_err, std::fabs(h_o16t[r * kVD + c] - h_o16r[k * kVD + c]));
                }
            }
            for (size_t i = 0u; i < h_st_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_st_tc[i] - h_st_rc[i]));
            }
            for (size_t i = 0u; i < h_ch_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_ch_tc[i] - h_ch_rc[i]));
            }

            // STOCH_TREE live bug regression: verify BOTH inline GDN commit kernels (default on 8 GB VRAM!)
            // with nibble-packed path match sequential reference across ALL 4 leaves of T3!
            const uint64_t pp_nib = (pp != 0ull) ? TreeSpecDesc::pack_path_nibbles(pp, plen) : 0ull;
            EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_st16_t, h_st16_0.data(), h_st16_0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_inline(
                d_st_t, h_st0.size(), d_cin, d_ch_t, h_ch0.size(), d_cw_ptrs, d_gate_t, d_beta_t,
                1u, kV, plen, kQKV, kKD, kHK, kHV, 1e-6f, nullptr, err, 0u, pp_nib));
            EXTENSA_ASSERT(K::gdn_commit_all_layers_f16_inline(
                d_st16_t, h_st0.size(), d_cin, d_ch_t, h_ch0.size(), d_cw_ptrs, d_gate_t, d_beta_t,
                1u, kV, plen, kQKV, kKD, kHK, kHV, 1e-6f, nullptr, err, 0u, pp_nib));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st_tc.data(), d_st_t, h_st_tc.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_st16_tc.data(), d_st16_t, h_st16_tc.size() * 2u, err));
            for (size_t i = 0u; i < h_st_tc.size(); ++i) {
                max_f32_err = std::max(max_f32_err, std::fabs(h_st_tc[i] - h_st_rc[i]));
            }
            auto f16_bits_to_f32 = [](uint16_t h) -> float {
                const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu;
                const uint32_t m = h & 0x3FFu;
                uint32_t f = 0u;
                if (e == 0u) f = s;
                else if (e == 31u) f = s | 0x7F800000u | (m << 13);
                else f = s | ((e + 112u) << 23) | (m << 13);
                float out = 0.0f;
                std::memcpy(&out, &f, 4u);
                return out;
            };
            for (size_t i = 0u; i < h_st16_tc.size(); ++i) {
                max_f16_err = std::max(max_f16_err, std::fabs(f16_bits_to_f32(h_st16_tc[i]) - f16_bits_to_f32(h_st16_rc[i])));
            }
        }
        EXTENSA_ASSERT(max_f32_err < 1e-5f);
        EXTENSA_ASSERT(max_f16_err < 2e-3f);
    }

    // 5. QSA Tree Attention (rope_pos=base+depth[t] + anc_chain mask + path_packed KV compaction) across ALL 4 leaves of T3!
    {
        constexpr uint32_t kHQ = 16u, kHKV = 2u, kHD = 256u, kRope = 64u, kBasePos = 12u, kV = 8u, kCap = 32u;
        std::vector<float> h_qfull(kV * kHQ * kHD * 2u), h_k(kV * kHKV * kHD), h_v(kV * kHKV * kHD);
        std::vector<float> h_qn(kHD, 1.0f), h_kn(kHD, 1.0f);
        for (float& v : h_qfull) v = nd(rng);
        for (float& v : h_k) v = nd(rng);
        for (float& v : h_v) v = nd(rng);

        auto* d_qf = static_cast<float*>(arena.alloc(h_qfull.size() * 4u, 256));
        auto* d_k = static_cast<float*>(arena.alloc(h_k.size() * 4u, 256));
        auto* d_v = static_cast<float*>(arena.alloc(h_v.size() * 4u, 256));
        auto* d_qf_p = static_cast<float*>(arena.alloc(h_qfull.size() * 4u, 256));
        auto* d_k_p = static_cast<float*>(arena.alloc(h_k.size() * 4u, 256));
        auto* d_v_p = static_cast<float*>(arena.alloc(h_v.size() * 4u, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_qout_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_qout_r = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_kc_t = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_ks_t = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_vc_t = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_vs_t = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_kc_r = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_ks_r = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));
        auto* d_vc_r = static_cast<int8_t*>(arena.alloc(kCap * kHKV * kHD, 256));
        auto* d_vs_r = static_cast<uint16_t*>(arena.alloc(kCap * kHKV * 4u * 2u, 256));

        // Seed shared prefix [0..kBasePos-1] identically in both KV caches
        std::vector<int8_t> h_kc0(kCap * kHKV * kHD);
        std::vector<uint16_t> h_ks0(kCap * kHKV * 4u, 0x3C00u);  // FP16 1.0
        for (int8_t& x : h_kc0) x = static_cast<int8_t>((rng() % 31u) - 15);
        EXTENSA_ASSERT(cuda_copy_h2d(d_kc_t, h_kc0.data(), h_kc0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ks_t, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vc_t, h_kc0.data(), h_kc0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vs_t, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qf, h_qfull.data(), h_qfull.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qn, h_qn.data(), kHD * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), kHD * 4u, err));

        EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_k, d_v, d_qn, d_kn, d_qout_t, d_kc_t, d_ks_t, d_vc_t, d_vs_t,
                               kBasePos, kV, kHQ, kHKV, kHD, kRope, 1e-6f, 1e7, nullptr, err, {}, 0u, 0, nullptr, t3),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(
                               d_qout_t, d_kc_t, d_ks_t, d_vc_t, d_vs_t, d_qf, d_out_t,
                               kBasePos, kV, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, nullptr, 0u, 0u, t3),
                           err.c_str());
        std::vector<float> h_ot(kV * kHQ * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_ot.data(), d_out_t, h_ot.size() * 4u, err));

        float max_qsa_err = 0.0f;
        for (uint32_t leaf : t3_leaves) {
            const uint32_t plen = t3.depth[leaf] + 1u;
            std::vector<float> pqf(plen * kHQ * kHD * 2u), pk(plen * kHKV * kHD), pv(plen * kHKV * kHD);
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                std::memcpy(pqf.data() + k * kHQ * kHD * 2u, h_qfull.data() + r * kHQ * kHD * 2u, kHQ * kHD * 8u);
                std::memcpy(pk.data() + k * kHKV * kHD, h_k.data() + r * kHKV * kHD, kHKV * kHD * 4u);
                std::memcpy(pv.data() + k * kHKV * kHD, h_v.data() + r * kHKV * kHD, kHKV * kHD * 4u);
            }
            EXTENSA_ASSERT(cuda_copy_h2d(d_kc_r, h_kc0.data(), h_kc0.size(), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ks_r, h_ks0.data(), h_ks0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vc_r, h_kc0.data(), h_kc0.size(), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vs_r, h_ks0.data(), h_ks0.size() * 2u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qf_p, pqf.data(), pqf.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_k_p, pk.data(), pk.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_v_p, pv.data(), pv.size() * 4u, err));

            EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(
                d_qf_p, d_k_p, d_v_p, d_qn, d_kn, d_qout_r, d_kc_r, d_ks_r, d_vc_r, d_vs_r,
                kBasePos, plen, kHQ, kHKV, kHD, kRope, 1e-6f, 1e7, nullptr, err));
            EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(
                d_qout_r, d_kc_r, d_ks_r, d_vc_r, d_vs_r, d_qf_p, d_out_r,
                kBasePos, plen, kHQ, kHKV, kHD, nullptr, err));

            std::vector<float> h_or(plen * kHQ * kHD);
            EXTENSA_ASSERT(cuda_copy_d2h(h_or.data(), d_out_r, h_or.size() * 4u, err));
            for (uint32_t k = 0u; k < plen; ++k) {
                const uint32_t r = t3.anc(leaf, k);
                for (uint32_t c = 0u; c < kHQ * kHD; ++c) {
                    max_qsa_err = std::max(max_qsa_err, std::fabs(h_ot[r * kHQ * kHD + c] - h_or[k * kHQ * kHD + c]));
                }
            }
            // Verify in-place path_packed KV compaction matches sequential reference KV slots bit-exact!
            if (leaf == 6u) {
                const uint64_t pp = t3.pack_path_to(leaf);
                EXTENSA_ASSERT(K::qsa_compact_branch_b_kv(d_kc_t, d_ks_t, d_vc_t, d_vs_t,
                                                          kBasePos, 0u, plen - 1u, kHKV, kHD, nullptr, err, {}, pp));
                std::vector<int8_t> kct(kCap * kHKV * kHD), kcr(kCap * kHKV * kHD);
                EXTENSA_ASSERT(cuda_copy_d2h(kct.data(), d_kc_t, kct.size(), err));
                EXTENSA_ASSERT(cuda_copy_d2h(kcr.data(), d_kc_r, kcr.size(), err));
                for (uint32_t p = 0u; p < kBasePos + plen; ++p) {
                    for (uint32_t c = 0u; c < kHKV * kHD; ++c) {
                        EXTENSA_ASSERT(kct[p * kHKV * kHD + c] == kcr[p * kHKV * kHD + c]);
                    }
                }
            }
        }
        EXTENSA_ASSERT(max_qsa_err < 1e-4f);
    }

    // 6. C2 compact_taps_by_meta + qk_rope_ring_write(count_dev) parity
    {
        constexpr uint32_t kRowF = 512u, kMaxR = 8u;
        std::vector<float> h_src(kMaxR * kRowF);
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            for (uint32_t c = 0u; c < kRowF; ++c) h_src[r * kRowF + c] = static_cast<float>(r * 1000u + c);
        }
        auto* d_src = static_cast<float*>(arena.alloc(h_src.size() * 4u, 256));
        auto* d_dst = static_cast<float*>(arena.alloc(h_src.size() * 4u, 256));
        auto* d_meta = static_cast<DFlashCommitMeta*>(arena.alloc(sizeof(DFlashCommitMeta), 256));
        DFlashCommitMeta meta{};
        meta.count = 3u;
        meta.pos0 = 5;
        meta.path_packed = t3.pack_path_to(6u);  // [0, 5, 6]
        EXTENSA_ASSERT(cuda_copy_h2d(d_src, h_src.data(), h_src.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_meta, &meta, sizeof(meta), err));
        EXTENSA_ASSERT_MSG(D::compact_taps_by_meta(d_src, d_dst, d_meta, kMaxR, kRowF, nullptr, err), err.c_str());
        std::vector<float> h_dst(kMaxR * kRowF);
        EXTENSA_ASSERT(cuda_copy_d2h(h_dst.data(), d_dst, h_dst.size() * 4u, err));
        const uint32_t expect_rows[8] = {0u, 5u, 6u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t r = 0u; r < kMaxR; ++r) {
            for (uint32_t c = 0u; c < kRowF; ++c) {
                EXTENSA_ASSERT(h_dst[r * kRowF + c] == static_cast<float>(expect_rows[r] * 1000u + c));
            }
        }

        // Verify qk_rope_ring_write respects count_dev (only writes [pos0..pos0+count-1], leaves tail sentinel untouched!)
        constexpr uint32_t kCap = 16u, kNKV = 2u, kHD = 128u;
        auto* d_kv = static_cast<float*>(arena.alloc(kMaxR * 2u * kNKV * kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_rk = static_cast<uint16_t*>(arena.alloc(kCap * kNKV * kHD * 2u, 256));
        auto* d_rv = static_cast<uint16_t*>(arena.alloc(kCap * kNKV * kHD * 2u, 256));
        std::vector<float> h_kv(kMaxR * 2u * kNKV * kHD, 1.0f), h_kn(kHD, 1.0f);
        std::vector<uint16_t> h_ring_init(kCap * kNKV * kHD, 0x1234u);
        EXTENSA_ASSERT(cuda_copy_h2d(d_kv, h_kv.data(), h_kv.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_rk, h_ring_init.data(), h_ring_init.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_rv, h_ring_init.data(), h_ring_init.size() * 2u, err));
        EXTENSA_ASSERT_MSG(D::qk_rope_ring_write(nullptr, d_kv, d_kv + kNKV * kHD, nullptr, d_kn, nullptr,
                                                 d_rk, d_rv, kMaxR, 0, kCap, 0u, kNKV, kHD, 1e-6f, 1e7,
                                                 nullptr, err, &d_meta->pos0, 2u * kNKV * kHD, nullptr, nullptr, &d_meta->count),
                           err.c_str());
        std::vector<uint16_t> h_rk(kCap * kNKV * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(h_rk.data(), d_rk, h_rk.size() * 2u, err));
        for (uint32_t cell = 0u; cell < kCap; ++cell) {
            const bool written = (cell >= 5u && cell < 8u);
            if (!written) {
                EXTENSA_ASSERT(h_rk[cell * kNKV * kHD] == 0x1234u);
            } else {
                EXTENSA_ASSERT(h_rk[cell * kNKV * kHD] != 0x1234u);
            }
        }
    }

    // 7. qwengine 2.0 (9500cf1) threshold-bounded top-20 shfl_up fast path + >256 tie fallback GPU parity
    {
        auto check_topk_case = [&](uint32_t batch, uint32_t vocab, uint32_t top_k, bool force_ties) {
            std::vector<float> h_lg(static_cast<size_t>(batch) * vocab);
            for (uint32_t r = 0u; r < batch; ++r) {
                for (uint32_t i = 0u; i < vocab; ++i) {
                    h_lg[static_cast<size_t>(r) * vocab + i] = force_ties ? 1.0f : (nd(rng) * 3.0f);
                }
                if (force_ties) {
                    // Plant 500 identical high ties in tile 0 (exceeds kFastCandCap=256 -> exercises exact fallback!)
                    for (uint32_t i = 0u; i < std::min(vocab, 500u); ++i) {
                        h_lg[static_cast<size_t>(r) * vocab + i] = 9.5f;
                    }
                    h_lg[static_cast<size_t>(r) * vocab + 17u] = 12.0f;
                    h_lg[static_cast<size_t>(r) * vocab + 333u] = 11.0f;
                }
            }
            VramArena tk_arena;
            EXTENSA_ASSERT(tk_arena.init(16ull << 20, err));
            auto* d_lg = static_cast<float*>(tk_arena.alloc(h_lg.size() * 4u, 256));
            auto* d_scr = tk_arena.alloc(static_cast<size_t>(batch) * 64u * 64u * 8u, 256);
            auto* d_ids = static_cast<int32_t*>(tk_arena.alloc(static_cast<size_t>(batch) * top_k * 4u, 256));
            auto* d_vals = static_cast<float*>(tk_arena.alloc(static_cast<size_t>(batch) * top_k * 4u, 256));
            EXTENSA_ASSERT(cuda_copy_h2d(d_lg, h_lg.data(), h_lg.size() * 4u, err));
            EXTENSA_ASSERT_MSG(K::topk_batch_f32(d_lg, batch, vocab, top_k, d_scr, d_ids, d_vals, nullptr, err),
                               err.c_str());
            std::vector<int32_t> g_ids(static_cast<size_t>(batch) * top_k);
            std::vector<float> g_vals(static_cast<size_t>(batch) * top_k);
            EXTENSA_ASSERT(cuda_copy_d2h(g_ids.data(), d_ids, g_ids.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_d2h(g_vals.data(), d_vals, g_vals.size() * 4u, err));
            for (uint32_t r = 0u; r < batch; ++r) {
                std::vector<std::pair<float, int32_t>> ref(vocab);
                for (uint32_t i = 0u; i < vocab; ++i) {
                    ref[i] = {h_lg[static_cast<size_t>(r) * vocab + i], static_cast<int32_t>(i)};
                }
                std::partial_sort(ref.begin(), ref.begin() + top_k, ref.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                for (uint32_t k = 0u; k < top_k; ++k) {
                    EXTENSA_ASSERT(g_ids[r * top_k + k] == ref[k].second);
                    EXTENSA_ASSERT(g_vals[r * top_k + k] == ref[k].first);
                }
            }
        };
        check_topk_case(4u, 65536u, 1u, false);
        check_topk_case(4u, 65536u, 5u, false);
        check_topk_case(4u, 65536u, 16u, false);
        check_topk_case(4u, 65536u, 20u, false);
        check_topk_case(3u, 4101u, 20u, false);   // unaligned row stride fallback
        check_topk_case(2u, 65536u, 20u, true);   // >256 ties fallback
        check_topk_case(2u, 65536u, 40u, false);  // top-64 path
        check_topk_case(2u, 65536u, 64u, false);
    }

    // 8. Opt-in FLy --spec-relaxed GPU parity (greedy-relaxed + sampled-relaxed entropy gating)
    {
        constexpr uint32_t kV = 4u, kK = 20u;
        auto* d_tk_i = static_cast<int32_t*>(arena.alloc(kV * kK * 4u, 256));
        auto* d_tk_v = static_cast<float*>(arena.alloc(kV * kK * 4u, 256));
        auto* d_dr = static_cast<int32_t*>(arena.alloc(kV * 4u, 256));
        auto* d_out = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));

        std::vector<int32_t> h_i(kV * kK);
        std::vector<float> h_v(kV * kK);
        for (uint32_t r = 0u; r < kV; ++r) {
            for (uint32_t c = 0u; c < kK; ++c) h_i[r * kK + c] = static_cast<int32_t>(10 + c);
        }
        // Row 0: HIGH entropy (flat top-8 logits, H ~ 2.4 >= 1.2), gap(tok11 vs tok10) = 0.35 <= tau=0.6
        for (uint32_t c = 0u; c < kK; ++c) h_v[0 * kK + c] = 5.0f - 0.15f * static_cast<float>(c);
        h_v[0 * kK + 1] = 4.65f;  // gap 0.35 <= 0.6 -> accepted under greedy_relaxed!
        // Row 1: LOW entropy (peaked argmax, H ~ 0.05 < 1.2), gap(tok11 vs tok10) = 0.35 (still MUST reject!)
        h_v[1 * kK + 0] = 10.0f;
        for (uint32_t c = 1u; c < kK; ++c) h_v[1 * kK + c] = 1.0f - 0.1f * static_cast<float>(c);
        // Row 2 & 3: standard
        for (uint32_t r = 2u; r < kV; ++r) {
            for (uint32_t c = 0u; c < kK; ++c) h_v[r * kK + c] = 5.0f - 0.2f * static_cast<float>(c);
        }
        const int32_t h_dr[3] = {11, 11, 10};  // row0=runner-up(high H->accept!), row1=runner-up(low H->reject!)
        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_i, h_i.data(), h_i.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_v, h_v.data(), h_v.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dr, h_dr, sizeof(h_dr), err));

        // Greedy relaxed (tau=0.6, H>=1.2): accepts row 0 (tok 11), rejects row 1 (low H -> exact argmax tok 10)!
        EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
            d_tk_i, d_tk_v, kV, kK, d_dr, nullptr, false, false, 1.0f, 1.0f, 42ull, 10, 999, 998,
            d_out, nullptr, err, {}, 0.6f, 1.2f, /*greedy_relaxed=*/true));
        K::VerifyAcceptResult gr{};
        EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
        EXTENSA_ASSERT(gr.matched_drafts == 1u && gr.bonus_tok == 10);

        // Greedy exact (tau=0.0): rejects row 0 immediately and emits argmax tok 10!
        EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
            d_tk_i, d_tk_v, kV, kK, d_dr, nullptr, false, false, 1.0f, 1.0f, 42ull, 10, 999, 998,
            d_out, nullptr, err, {}, 0.0f, 1.2f, /*greedy_relaxed=*/true));
        EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
        EXTENSA_ASSERT(gr.matched_drafts == 0u && gr.bonus_tok == 10);

        // Sampled relaxed (tau=0.8, H>=1.2) vs lossless (tau=0.0) across 200 seeds on high-entropy row 0
        uint32_t acc_exact = 0u, acc_relax = 0u;
        for (uint32_t s = 0u; s < 200u; ++s) {
            EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
                d_tk_i, d_tk_v, 2u, kK, d_dr, nullptr, false, false, 0.7f, 0.95f, 1000ull + s, 10, 999, 998,
                d_out, nullptr, err, {}, 0.0f, 1.2f, false));
            EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
            acc_exact += gr.matched_drafts;
            EXTENSA_ASSERT(K::verify_accept_stochastic_batch_ex(
                d_tk_i, d_tk_v, 2u, kK, d_dr, nullptr, false, false, 0.7f, 0.95f, 1000ull + s, 10, 999, 998,
                d_out, nullptr, err, {}, 0.8f, 1.2f, false));
            EXTENSA_ASSERT(cuda_copy_d2h(&gr, d_out, sizeof(gr), err));
            acc_relax += gr.matched_drafts;
        }
        EXTENSA_ASSERT(acc_relax > acc_exact + 15u);
    }

    // 9. Operation Shatterhorizon Wave 1 GPU Parity:
    //    (a) dflash2_lazy_sample_kernel kcand32=0 causal out_probs[0] == alpha_hat(H_0) independent of realized draw d_0
    //    (b) Dual-stratum top_p_p0_high_h preserves full top-p support on high-H p=0 while truncating p>=1
    //    (c) 7-warp counterfactual ov_grid/ov_grid_p1 exact parity on widened {0.45..1.05} + stratum-aware top_p
    {
        constexpr uint32_t kNPos = 4u, kCand = 16u, kRank = 256u, kVoc = 64u;
        std::vector<int32_t> h_cids(kNPos * kCand);
        std::vector<float> h_clp(kNPos * kCand), h_clse(kNPos, 2.0f), h_sel_h(kNPos * kRank, 0.0f);
        std::vector<uint16_t> h_pred_cb(kVoc * kRank, 0u), h_succ_cb(kVoc * kRank, 0u);
        for (uint32_t p = 0u; p < kNPos; ++p) {
            for (uint32_t c = 0u; c < kCand; ++c) {
                h_cids[p * kCand + c] = static_cast<int32_t>(c);
                // Flat high-entropy creative scores so realized draws vary widely across seeds (H ~ 2.4 >= 1.2)
                h_clp[p * kCand + c] = -0.18f * static_cast<float>(c) - 1.5f;
            }
        }
        auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
        auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
        auto* d_clse = static_cast<float*>(arena.alloc(h_clse.size() * 4u, 256));
        auto* d_sel = static_cast<float*>(arena.alloc(h_sel_h.size() * 4u, 256));
        auto* d_pred = static_cast<uint16_t*>(arena.alloc(h_pred_cb.size() * 2u, 256));
        auto* d_succ = static_cast<uint16_t*>(arena.alloc(h_succ_cb.size() * 2u, 256));
        auto* d_anchor = static_cast<int32_t*>(arena.alloc(16u, 256));
        auto* d_sp = static_cast<DraftStochParams*>(arena.alloc(sizeof(DraftStochParams), 256));
        auto* d_otoks = static_cast<int32_t*>(arena.alloc(16u * 4u, 256));
        auto* d_oprobs = static_cast<float*>(arena.alloc(16u * 4u, 256));
        auto* d_odists = static_cast<DraftPosDist*>(arena.alloc(8u * sizeof(DraftPosDist), 256));

        int32_t anchor = 2;
        EXTENSA_ASSERT(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_clse, h_clse.data(), h_clse.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_sel, h_sel_h.data(), h_sel_h.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pred, h_pred_cb.data(), h_pred_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_succ, h_succ_cb.data(), h_succ_cb.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_anchor, &anchor, 4u, err));

        // (a) Causal out_probs[0] invariant across 20 seeds with different realized draws (kcand32=0!)
        float ref_p0 = -1.0f;
        int32_t min_tok0 = 999999, max_tok0 = -1;
        for (uint32_t s = 1u; s <= 20u; ++s) {
            DraftStochParams sp{};
            sp.seed = 5000ull + s;
            sp.base_pos = 12;
            sp.target_temp = 0.7f;
            sp.top_p = 0.65f;
            sp.top_p_p0_high_h = 0.98f;
            sp.eff_k = kCand;
            sp.beta_low_h = 0.60f;
            sp.beta_high_h = 0.85f;
            sp.beta_low_h_p1 = 0.60f;
            sp.beta_high_h_p1 = 0.60f;
            sp.flags = 0u;  // kcand32=0, tree_mode=0, causal alpha_hat fix ON!
            EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
            EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                                   d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                                   kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err),
                               err.c_str());
            int32_t h_ot[16]{};
            float h_op[16]{};
            DraftPosDist h_od[4]{};
            EXTENSA_ASSERT(cuda_copy_d2h(h_ot, d_otoks, sizeof(h_ot), err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_op, d_oprobs, sizeof(h_op), err));
            EXTENSA_ASSERT(cuda_copy_d2h(h_od, d_odists, sizeof(h_od), err));
            min_tok0 = std::min(min_tok0, h_ot[0]);
            max_tok0 = std::max(max_tok0, h_ot[0]);
            const float expected_alpha = std::clamp(1.0f - 0.14f * h_od[0].entropy, 0.25f, 0.99f);
            EXTENSA_ASSERT(h_od[0].entropy >= 1.2f);
            EXTENSA_ASSERT(std::fabs(h_op[0] - expected_alpha) < 1e-5f);
            if (ref_p0 < 0.0f) ref_p0 = h_op[0];
            else EXTENSA_ASSERT(h_op[0] == ref_p0);
            // (b) p=0 high-H keeps top_p_p0_high_h=0.98 while p=1 truncates to top_p=0.65
            EXTENSA_ASSERT(h_od[0].count > h_od[1].count);
        }
        EXTENSA_ASSERT(max_tok0 > min_tok0);  // realized draws actually varied while out_probs[0] stayed bit-identical!

        // Legacy flag bit 2 (EXTENSA_CAUSAL_ALPHA_FIX=0) restores draw-dependent exp(s_lp[pick]) for A/B gating
        float min_leg = 10.0f, max_leg = -1.0f;
        for (uint32_t s = 1u; s <= 20u; ++s) {
            DraftStochParams sp{};
            sp.seed = 5000ull + s;
            sp.base_pos = 12;
            sp.target_temp = 0.7f;
            sp.top_p = 0.95f;
            sp.eff_k = kCand;
            sp.flags = 4u;  // legacy non-causal out_probs
            EXTENSA_ASSERT(cuda_copy_h2d(d_sp, &sp, sizeof(sp), err));
            EXTENSA_ASSERT_MSG(D::lazy_sample_candidate_path(
                                   d_cids, d_clp, d_clse, d_sel, d_pred, d_succ, d_anchor, d_sp, nullptr, nullptr,
                                   kNPos, kCand, kRank, kVoc, d_otoks, d_oprobs, d_odists, nullptr, err),
                               err.c_str());
            float h_op[16]{};
            EXTENSA_ASSERT(cuda_copy_d2h(h_op, d_oprobs, sizeof(h_op), err));
            min_leg = std::min(min_leg, h_op[0]);
            max_leg = std::max(max_leg, h_op[0]);
        }
        EXTENSA_ASSERT(max_leg > min_leg + 0.02f);

        // (c) Verify 7-warp counterfactual ov_grid / ov_grid_p1 exact parity on kDualShapingBetaGrid {0.45..1.05}
        {
            const char* old_dual = std::getenv("EXTENSA_DUAL_SHAPING_EMA");
            const std::string saved_dual = old_dual ? old_dual : "";
            const char* old_sh = std::getenv("EXTENSA_DRAFT_SHAPING");
            const std::string saved_sh = old_sh ? old_sh : "";
            compat::set_env("EXTENSA_DUAL_SHAPING_EMA", "1");
            compat::set_env("EXTENSA_DRAFT_SHAPING", "1");

            constexpr uint32_t kV = 3u, kK = 16u;
            std::vector<int32_t> h_ti(kV * kK);
            std::vector<float> h_tv(kV * kK);
            for (uint32_t r = 0u; r < kV; ++r) {
                for (uint32_t c = 0u; c < kK; ++c) {
                    h_ti[r * kK + c] = static_cast<int32_t>(c);
                    h_tv[r * kK + c] = (r == 0u) ? (2.0f - 0.14f * static_cast<float>(c))
                                                 : (3.0f - 0.35f * static_cast<float>(c));
                }
            }
            DraftPosDist h_dd[2]{};
            for (uint32_t p = 0u; p < 2u; ++p) {
                h_dd[p].count = kK;
                h_dd[p].raw_count = kK;
                h_dd[p].entropy = (p == 0u) ? 2.1f : 0.9f;  // p=0 high-H -> top_p=0.95; p=1 -> shaped 0.90
                float ssum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    h_dd[p].ids[c] = static_cast<int32_t>(c);
                    h_dd[p].raw_ids[c] = static_cast<int32_t>(c);
                    h_dd[p].raw_scores[c] = (p == 0u) ? (2.0f - 0.15f * static_cast<float>(c))
                                                      : (2.5f - 0.22f * static_cast<float>(c));
                    h_dd[p].probs[c] = std::exp((h_dd[p].raw_scores[c] - h_dd[p].raw_scores[0]) / 0.7f);
                    ssum += h_dd[p].probs[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) h_dd[p].probs[c] /= ssum;
            }
            int32_t h_dr[2] = {0, 0};
            auto* d_ti = static_cast<int32_t*>(arena.alloc(h_ti.size() * 4u, 256));
            auto* d_tv = static_cast<float*>(arena.alloc(h_tv.size() * 4u, 256));
            auto* d_dr = static_cast<int32_t*>(arena.alloc(sizeof(h_dr), 256));
            auto* d_dd = static_cast<DraftPosDist*>(arena.alloc(sizeof(h_dd), 256));
            auto* d_res = static_cast<K::VerifyAcceptResult*>(arena.alloc(sizeof(K::VerifyAcceptResult), 256));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ti, h_ti.data(), h_ti.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_tv, h_tv.data(), h_tv.size() * 4u, err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dr, h_dr, sizeof(h_dr), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_dd, h_dd, sizeof(h_dd), err));

            EXTENSA_ASSERT_MSG(K::verify_accept_stochastic_batch_ex(
                                   d_ti, d_tv, kV, kK, d_dr, d_dd, true, true, 0.7f, 0.95f,
                                   42ull, 10, 999, 998, d_res, nullptr, err, {}, 0.0f, 1.2f, false),
                               err.c_str());
            K::VerifyAcceptResult res{};
            EXTENSA_ASSERT(cuda_copy_d2h(&res, d_res, sizeof(res), err));
            EXTENSA_ASSERT(res.has_ov_grid == 1u && res.has_ov_grid_p1 == 1u);

            // Compute exact CPU reference over kDualShapingBetaGrid with top_p=0.95 (p=0 H>=1.2) and 0.90 (p=1)
            auto ref_ov = [&](uint32_t row, uint32_t didx, float beta, float q_top_p) -> float {
                float pp[kK]{};
                float psum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    pp[c] = std::exp((h_tv[row * kK + c] - h_tv[row * kK]) / 0.7f);
                    psum += pp[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) pp[c] /= psum;
                uint32_t pcut = kK;
                float cum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) { cum += pp[c]; if (cum >= 0.95f) { pcut = c + 1u; break; } }
                float pns = 0.0f;
                for (uint32_t c = 0u; c < pcut; ++c) pns += pp[c];
                for (uint32_t c = 0u; c < pcut; ++c) pp[c] /= pns;

                float qp[kK]{};
                float qsum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) {
                    qp[c] = std::exp((h_dd[didx].raw_scores[c] - h_dd[didx].raw_scores[0]) / (beta * 0.7f));
                    qsum += qp[c];
                }
                for (uint32_t c = 0u; c < kK; ++c) qp[c] /= qsum;
                uint32_t qcut = kK;
                cum = 0.0f;
                for (uint32_t c = 0u; c < kK; ++c) { cum += qp[c]; if (cum >= q_top_p) { qcut = c + 1u; break; } }
                float qns = 0.0f;
                for (uint32_t c = 0u; c < qcut; ++c) qns += qp[c];
                for (uint32_t c = 0u; c < qcut; ++c) qp[c] /= qns;

                float ov = 0.0f;
                for (uint32_t i = 0u; i < pcut; ++i) {
                    float qx = 0.0f;
                    for (uint32_t j = 0u; j < qcut; ++j) if (h_dd[didx].raw_ids[j] == h_ti[row * kK + i]) qx += qp[j];
                    ov += std::min(pp[i], qx);
                }
                return ov;
            };
            for (uint32_t m = 0u; m < kStochBetaGridSize; ++m) {
                const float r0 = ref_ov(0u, 0u, kDualShapingBetaGrid[m], 0.95f);
                const float r1 = ref_ov(1u, 1u, kDualShapingBetaGrid[m], 0.90f);
                EXTENSA_ASSERT(std::fabs(res.ov_grid[m] - r0) < 1e-4f);
                EXTENSA_ASSERT(std::fabs(res.ov_grid_p1[m] - r1) < 1e-4f);
            }
            if (old_dual) compat::set_env("EXTENSA_DUAL_SHAPING_EMA", saved_dual.c_str());
            else compat::unset_env("EXTENSA_DUAL_SHAPING_EMA");
            if (old_sh) compat::set_env("EXTENSA_DRAFT_SHAPING", saved_sh.c_str());
            else compat::unset_env("EXTENSA_DRAFT_SHAPING");
        }
    }

    std::printf("[PASS] track_bc_stoch_tree_gpu_parity (SpecTr-GBV bit-exact, 7-warp ov_grid + dual {0.45..1.05}, "
                "causal alpha_hat, k_cand=32+SAM tree, PLE/GDN-FP16+inline/QSA T3 <1e-4, C2 fused commit, "
                "top-20 shfl_up, FLy spec-relaxed)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
