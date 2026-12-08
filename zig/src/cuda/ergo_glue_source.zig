// Generated from zig/kernels/cuda/ergo.cu; keep identical so ergo_kernels.sameAsCompiled passes.
pub const text =
    \\// TensorFold Amazon Ergo CUDA operators; strict glue arithmetic flags.
    \\
    \\#include <cuda_bf16.h>
    \\#include <math.h>
    \\#include <stdint.h>
    \\
    \\static __device__ __forceinline__ float ergo_bf16_to_f32(uint16_t b) {
    \\    return __uint_as_float(static_cast<uint32_t>(b) << 16);
    \\}
    \\
    \\static __device__ __forceinline__ uint16_t ergo_f32_to_bf16_u16(float f) {
    \\    __nv_bfloat16 b = __float2bfloat16_rn(f);
    \\    return *reinterpret_cast<const uint16_t*>(&b);
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_round_bf16_f32(float f) {
    \\    return __bfloat162float(__float2bfloat16_rn(f));
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_load_norm_w(const void* w, uint64_t idx, bool is_bf16) {
    \\    if (!w) return 1.0f;
    \\    if (is_bf16) {
    \\        return ergo_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(w) + idx));
    \\    }
    \\    return __ldg(reinterpret_cast<const float*>(w) + idx);
    \\}
    \\
    \\// Numerically stable Ergo spherical residual coefficients:
    \\
    \\
    \\
    \\static __device__ __forceinline__ void ergo_spherical_coeffs(float s, float& alpha, float& beta) {
    \\    float ems = expf(-s);
    \\    alpha = __fdiv_rn(1.0f, 1.0f + ems);
    \\    if (s < 1.0f) {
    \\        float rem = 1.0f - alpha * alpha;
    \\        beta = __fsqrt_rn(rem > 0.0f ? rem : 0.0f);
    \\    } else {
    \\        beta = alpha * __fsqrt_rn(2.0f * ems + ems * ems);
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_warp_sum(float v) {
    \\    #pragma unroll
    \\    for (int offset = 16; offset >= 1; offset >>= 1) {
    \\        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    \\    }
    \\    return v;
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_block_sum_256(float v, float* s_red, uint32_t warp, uint32_t lane) {
    \\    v = ergo_warp_sum(v);
    \\    if (lane == 0u) s_red[warp] = v;
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
    \\        wv = ergo_warp_sum(wv);
    \\        if (lane == 0u) s_red[0] = wv;
    \\    }
    \\    __syncthreads();
    \\    float total = s_red[0];
    \\    __syncthreads();
    \\    return total;
    \\}
    \\
    \\// 1. Fused Ergo Sublayer Boundary:
    \\
    \\
    \\
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_residual_norm_f32_bf16_k(
    \\    const uint16_t* __restrict__ branch_bf16,
    \\    const float* __restrict__ residual_in,
    \\    const void* __restrict__ post_w,
    \\    const float* __restrict__ residual_scale,
    \\    const void* __restrict__ next_w,
    \\    const uint16_t* __restrict__ shared_bf16,
    \\    const void* __restrict__ shared_scale,
    \\    float* __restrict__ residual_out,
    \\    uint16_t* __restrict__ next_input_bf16,
    \\    uint32_t hidden,
    \\    uint32_t branch_stride,
    \\    uint32_t res_stride,
    \\    uint32_t shared_stride,
    \\    uint32_t next_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (hidden == 0u) return;
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool post_bf16 = (flags & 1u) != 0u;
    \\    const bool next_bf16 = (flags & 2u) != 0u;
    \\    const bool shared_w_bf16 = (flags & 4u) != 0u;
    \\    const bool has_shared = (shared_bf16 != nullptr);
    \\    const bool write_next = (next_w != nullptr && next_input_bf16 != nullptr);
    \\
    \\    const uint16_t* b_row = branch_bf16 + static_cast<uint64_t>(tok) * branch_stride;
    \\    const float* r_in_row = residual_in + static_cast<uint64_t>(tok) * res_stride;
    \\    float* r_out_row = residual_out + static_cast<uint64_t>(tok) * res_stride;
    \\    const uint16_t* sh_row = has_shared ? (shared_bf16 + static_cast<uint64_t>(tok) * shared_stride) : nullptr;
    \\    uint16_t* nxt_row = write_next ? (next_input_bf16 + static_cast<uint64_t>(tok) * next_stride) : nullptr;
    \\
    \\    __shared__ float s_red[8];
    \\    const float inv_h = __fdiv_rn(1.0f, static_cast<float>(hidden));
    \\
    \\    if (hidden == 8192u) {
    \\        float reg[32];
    \\        float inv_rms_s = 0.0f;
    \\
    \\        if (has_shared) {
    \\            float sum_s = 0.0f;
    \\            #pragma unroll
    \\            for (uint32_t c = 0u; c < 32u; ++c) {
    \\                const uint32_t i = c * 256u + tid;
    \\                float sv = ergo_bf16_to_f32(sh_row[i]);
    \\                reg[c] = sv;
    \\                sum_s += sv * sv;
    \\            }
    \\            float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\            inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\        }
    \\
    \\        float sum_b = 0.0f;
    \\        #pragma unroll
    \\        for (uint32_t c = 0u; c < 32u; ++c) {
    \\            const uint32_t i = c * 256u + tid;
    \\            float bv = ergo_bf16_to_f32(b_row[i]);
    \\            if (has_shared) {
    \\                float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\                float s_norm = ergo_round_bf16_f32(reg[c] * inv_rms_s * sw);
    \\                bv = ergo_round_bf16_f32(bv + s_norm);
    \\            }
    \\            reg[c] = bv;
    \\            sum_b += bv * bv;
    \\        }
    \\        float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\        float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\        float sum_r = 0.0f;
    \\        #pragma unroll
    \\        for (uint32_t c = 0u; c < 32u; ++c) {
    \\            const uint32_t i = c * 256u + tid;
    \\            float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\            float b_norm = reg[c] * inv_rms_b * pw;
    \\            float alpha = 0.0f, beta = 1.0f;
    \\            ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\            float res = alpha * b_norm + beta * r_in_row[i];
    \\            r_out_row[i] = res;
    \\            reg[c] = res;
    \\            sum_r += res * res;
    \\        }
    \\
    \\        if (write_next) {
    \\            float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\            float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\            #pragma unroll
    \\            for (uint32_t c = 0u; c < 32u; ++c) {
    \\                const uint32_t i = c * 256u + tid;
    \\                float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\                nxt_row[i] = ergo_f32_to_bf16_u16(reg[c] * inv_rms_r * nw);
    \\            }
    \\        }
    \\        return;
    \\    }
    \\
    \\    if (hidden <= 8192u) {
    \\        float reg[32];
    \\        uint32_t count = 0u;
    \\        float inv_rms_s = 0.0f;
    \\
    \\        if (has_shared) {
    \\            float sum_s = 0.0f;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float sv = ergo_bf16_to_f32(sh_row[i]);
    \\                reg[count++] = sv;
    \\                sum_s += sv * sv;
    \\            }
    \\            float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\            inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\        }
    \\
    \\        float sum_b = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float bv = ergo_bf16_to_f32(b_row[i]);
    \\            if (has_shared) {
    \\                float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\                float s_norm = ergo_round_bf16_f32(reg[count] * inv_rms_s * sw);
    \\                bv = ergo_round_bf16_f32(bv + s_norm);
    \\            }
    \\            reg[count++] = bv;
    \\            sum_b += bv * bv;
    \\        }
    \\        float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\        float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\        float sum_r = 0.0f;
    \\        count = 0u;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\            float b_norm = reg[count] * inv_rms_b * pw;
    \\            float alpha = 0.0f, beta = 1.0f;
    \\            ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\            float res = alpha * b_norm + beta * r_in_row[i];
    \\            r_out_row[i] = res;
    \\            reg[count++] = res;
    \\            sum_r += res * res;
    \\        }
    \\
    \\        if (write_next) {
    \\            float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\            float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\            count = 0u;
    \\            for (uint32_t i = tid; i < hidden; i += 256u) {
    \\                float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\                nxt_row[i] = ergo_f32_to_bf16_u16(reg[count++] * inv_rms_r * nw);
    \\            }
    \\        }
    \\        return;
    \\    }
    \\
    \\    // General fallback for hidden > 8192 (unbounded hidden dimension).
    \\    float inv_rms_s = 0.0f;
    \\    if (has_shared) {
    \\        float sum_s = 0.0f;
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float sv = ergo_bf16_to_f32(sh_row[i]);
    \\            sum_s += sv * sv;
    \\        }
    \\        float tot_s = ergo_block_sum_256(sum_s, s_red, warp, lane);
    \\        inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    \\    }
    \\
    \\    float sum_b = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        sum_b += bv * bv;
    \\    }
    \\    float tot_b = ergo_block_sum_256(sum_b, s_red, warp, lane);
    \\    float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));
    \\
    \\    float sum_r = 0.0f;
    \\    for (uint32_t i = tid; i < hidden; i += 256u) {
    \\        float bv = ergo_bf16_to_f32(b_row[i]);
    \\        if (has_shared) {
    \\            float sw = ergo_load_norm_w(shared_scale, i, shared_w_bf16);
    \\            float s_norm = ergo_round_bf16_f32(ergo_bf16_to_f32(sh_row[i]) * inv_rms_s * sw);
    \\            bv = ergo_round_bf16_f32(bv + s_norm);
    \\        }
    \\        float pw = ergo_load_norm_w(post_w, i, post_bf16);
    \\        float b_norm = bv * inv_rms_b * pw;
    \\        float alpha = 0.0f, beta = 1.0f;
    \\        ergo_spherical_coeffs(__ldg(residual_scale + i), alpha, beta);
    \\        float res = alpha * b_norm + beta * r_in_row[i];
    \\        r_out_row[i] = res;
    \\        sum_r += res * res;
    \\    }
    \\
    \\    if (write_next) {
    \\        float tot_r = ergo_block_sum_256(sum_r, s_red, warp, lane);
    \\        float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
    \\        for (uint32_t i = tid; i < hidden; i += 256u) {
    \\            float nw = ergo_load_norm_w(next_w, i, next_bf16);
    \\            nxt_row[i] = ergo_f32_to_bf16_u16(r_out_row[i] * inv_rms_r * nw);
    \\        }
    \\    }
    \\}
    \\
    \\// 2. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) + Interleaved-Pair (2i, 2i+1)
    \\
    \\
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_interleaved_rope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    const int32_t* __restrict__ positions,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    float rope_theta,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u || (head_dim & 1u) != 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    const uint32_t half_dim = head_dim >> 1;
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        float v0 = ergo_bf16_to_f32(vec[2u * p]);
    \\        float v1 = ergo_bf16_to_f32(vec[2u * p + 1u]);
    \\        sum_sq += v0 * v0 + v1 * v1;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    const double pos = static_cast<double>(positions[tok]);
    \\
    \\    for (uint32_t p = lane; p < half_dim; p += 32u) {
    \\        const uint32_t i0 = 2u * p;
    \\        const uint32_t i1 = i0 + 1u;
    \\        float x0 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i0]) * inv_rms * ergo_load_norm_w(norm_w, i0, w_bf16));
    \\        float x1 = ergo_round_bf16_f32(ergo_bf16_to_f32(vec[i1]) * inv_rms * ergo_load_norm_w(norm_w, i1, w_bf16));
    \\        // the reference's fp32 inverse frequency 1 / fp32(theta^(2i/d)), an fp64 phase, fp64 trig kept in fp32
    \\        const float expo = __fdiv_rn(static_cast<float>(i0), static_cast<float>(head_dim));
    \\        const float inv_freq = __fdiv_rn(1.0f, static_cast<float>(pow(static_cast<double>(rope_theta), static_cast<double>(expo))));
    \\        double angle = pos * static_cast<double>(inv_freq);
    \\        float c = static_cast<float>(cos(angle));
    \\        float s = static_cast<float>(sin(angle));
    \\        float r0 = x0 * c - x1 * s;
    \\        float r1 = x0 * s + x1 * c;
    \\        vec[i0] = ergo_f32_to_bf16_u16(r0);
    \\        vec[i1] = ergo_f32_to_bf16_u16(r1);
    \\    }
    \\}
    \\
    \\// 3. Per-Head QK RMSNorm (eps=1e-12, BF16 rounded) for global NoPE layers.
    \\
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(32) void ergo_qk_norm_nope_k(
    \\    uint16_t* __restrict__ q_bf16,
    \\    uint16_t* __restrict__ k_bf16,
    \\    const void* __restrict__ q_norm_w,
    \\    const void* __restrict__ k_norm_w,
    \\    uint32_t num_q_heads,
    \\    uint32_t num_kv_heads,
    \\    uint32_t head_dim,
    \\    uint32_t q_stride,
    \\    uint32_t k_stride,
    \\    float eps,
    \\    float qk_scale,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t h_idx = blockIdx.x;
    \\    const uint32_t tok = blockIdx.y;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (h_idx >= num_q_heads + num_kv_heads || head_dim == 0u) return;
    \\
    \\    const bool is_q = (h_idx < num_q_heads);
    \\    const uint32_t local_h = is_q ? h_idx : (h_idx - num_q_heads);
    \\    uint16_t* vec = is_q
    \\        ? (q_bf16 + static_cast<uint64_t>(tok) * q_stride + static_cast<uint64_t>(local_h) * head_dim)
    \\        : (k_bf16 + static_cast<uint64_t>(tok) * k_stride + static_cast<uint64_t>(local_h) * head_dim);
    \\    const void* norm_w = is_q ? q_norm_w : k_norm_w;
    \\    const bool w_bf16 = is_q ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);
    \\
    \\    float sum_sq = 0.0f;
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        sum_sq += v * v;
    \\    }
    \\    sum_sq = ergo_warp_sum(sum_sq);
    \\    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));
    \\
    \\    for (uint32_t i = lane; i < head_dim; i += 32u) {
    \\        float v = ergo_bf16_to_f32(vec[i]);
    \\        float y = ergo_round_bf16_f32(v * inv_rms * ergo_load_norm_w(norm_w, i, w_bf16));
    \\        // a global layer's qk_scale (a bf16 value; 0: none) times the bf16 normed value, the product rounded to bf16
    \\        if (qk_scale != 0.0f) y = __fmul_rn(y, qk_scale);
    \\        vec[i] = ergo_f32_to_bf16_u16(y);
    \\    }
    \\}
    \\
    \\// 4. Ergo Sigmoid + Router-Bias Top-K Router (top_k = 8, scale = 2*sqrt(2)):
    \\
    \\
    \\
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(32) void ergo_sigmoid_topk_router_k(
    \\    const float* __restrict__ logits,
    \\    const float* __restrict__ router_bias,
    \\    int32_t* __restrict__ top_ids,
    \\    float* __restrict__ top_weights,
    \\    uint32_t num_tokens,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t logit_stride,
    \\    uint32_t out_stride,
    \\    float routed_scaling_factor
    \\) {
    \\    const uint32_t tok = blockIdx.x;
    \\    const uint32_t lane = threadIdx.x;
    \\    if (tok >= num_tokens || num_experts == 0u || top_k == 0u) return;
    \\
    \\    const uint32_t k = (top_k < num_experts) ? ((top_k <= 32u) ? top_k : 32u) : ((num_experts <= 32u) ? num_experts : 32u);
    \\    const float* l_row = logits + static_cast<uint64_t>(tok) * logit_stride;
    \\
    \\    __shared__ int32_t s_ids[32];
    \\    __shared__ float s_probs[32];
    \\
    \\    for (uint32_t r = 0u; r < k; ++r) {
    \\        float best_sc = -3.402823466e+38f;
    \\        float best_p = 0.0f;
    \\        int32_t best_id = -1;
    \\
    \\        for (uint32_t e = lane; e < num_experts; e += 32u) {
    \\            bool taken = false;
    \\            for (uint32_t prev = 0u; prev < r; ++prev) {
    \\                if (s_ids[prev] == static_cast<int32_t>(e)) {
    \\                    taken = true;
    \\                    break;
    \\                }
    \\            }
    \\            if (taken) continue;
    \\
    \\            float p = __fdiv_rn(1.0f, 1.0f + expf(-l_row[e]));
    \\            float sc = p + (router_bias ? __ldg(router_bias + e) : 0.0f);
    \\            if (best_id < 0 || sc > best_sc || (sc == best_sc && static_cast<int32_t>(e) < best_id)) {
    \\                best_sc = sc;
    \\                best_p = p;
    \\                best_id = static_cast<int32_t>(e);
    \\            }
    \\        }
    \\
    \\        #pragma unroll
    \\        for (int offset = 16; offset >= 1; offset >>= 1) {
    \\            float o_sc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, offset);
    \\            float o_p = __shfl_xor_sync(0xFFFFFFFFu, best_p, offset);
    \\            int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
    \\            if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
    \\                best_sc = o_sc;
    \\                best_p = o_p;
    \\                best_id = o_id;
    \\            }
    \\        }
    \\
    \\        if (lane == 0u) {
    \\            s_ids[r] = best_id;
    \\            s_probs[r] = best_p;
    \\        }
    \\        __syncwarp();
    \\    }
    \\
    \\    float p_lane = (lane < k) ? s_probs[lane] : 0.0f;
    \\    float prob_sum = ergo_warp_sum(p_lane);
    \\    // the reference's order: w / (sum + 1e-20) * routed_scaling_factor in fp32, then the weight rounded to bf16
    \\    const float denom = __fadd_rn(prob_sum, 1e-20f);
    \\
    \\    if (lane < k) {
    \\        top_ids[static_cast<uint64_t>(tok) * out_stride + lane] = s_ids[lane];
    \\        top_weights[static_cast<uint64_t>(tok) * out_stride + lane] = ergo_round_bf16_f32(__fmul_rn(__fdiv_rn(p_lane, denom), routed_scaling_factor));
    \\    }
    \\}
    \\
    \\// 5. Exact BF16 ReLU^2 Activation: bf16(relu(f32(x))^2)
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_relu2_bf16_k(
    \\    const uint16_t* __restrict__ x_in,
    \\    uint16_t* __restrict__ y_out,
    \\    uint64_t count
    \\) {
    \\    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    \\    uint64_t step = static_cast<uint64_t>(gridDim.x) * 256ull;
    \\    for (; idx < count; idx += step) {
    \\        float v = ergo_bf16_to_f32(x_in[idx]);
    \\        float r = (v > 0.0f) ? v : 0.0f;
    \\        y_out[idx] = ergo_f32_to_bf16_u16(r * r);
    \\    }
    \\}
    \\
    \\// 6. Standalone Ergo Per-Expert Output RMSNorm + Weighted Top-K Sum Finalize:
    \\
    \\
    \\
    \\
    \\
    \\
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_expert_rmsnorm_weighted_sum_bf16_k(
    \\    const void* __restrict__ ey,
    \\    const void* __restrict__ expert_norm_w,
    \\    const int32_t* __restrict__ picks,
    \\    const float* __restrict__ weights,
    \\    void* __restrict__ out,
    \\    uint32_t dims,
    \\    uint32_t num_experts,
    \\    uint32_t top_k,
    \\    uint32_t pick_stride,
    \\    uint32_t weight_stride,
    \\    uint32_t slot_stride,
    \\    uint32_t out_stride,
    \\    float eps,
    \\    uint32_t flags
    \\) {
    \\    if (dims == 0u || top_k == 0u) return;
    \\    const uint32_t row = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\
    \\    const bool in_f32 = (flags & 1u) != 0u;
    \\    const bool out_f32 = (flags & 2u) != 0u;
    \\    const bool norm_bf16 = (flags & 4u) != 0u;
    \\    const uint32_t k = (top_k <= 32u) ? top_k : 32u;
    \\
    \\    __shared__ int32_t s_eid[32];
    \\    __shared__ float s_w[32];
    \\    __shared__ float s_inv_rms[32];
    \\
    \\    const float inv_d = __fdiv_rn(1.0f, static_cast<float>(dims));
    \\
    \\    // Phase 1: each warp reduces sum-of-squares for one expert slot in parallel.
    \\    for (uint32_t s = warp; s < k; s += 8u) {
    \\        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\        if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
    \\            if (lane == 0u) {
    \\                s_eid[s] = -1;
    \\                s_w[s] = 0.0f;
    \\                s_inv_rms[s] = 0.0f;
    \\            }
    \\            continue;
    \\        }
    \\        const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims;
    \\        float sum_sq = 0.0f;
    \\        if (in_f32) {
    \\            const float* src = reinterpret_cast<const float*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = src[j];
    \\                sum_sq += v * v;
    \\            }
    \\        } else {
    \\            const uint16_t* src = reinterpret_cast<const uint16_t*>(ey) + base;
    \\            for (uint32_t j = lane; j < dims; j += 32u) {
    \\                float v = ergo_bf16_to_f32(src[j]);
    \\                sum_sq += v * v;
    \\            }
    \\        }
    \\        sum_sq = ergo_warp_sum(sum_sq);
    \\        if (lane == 0u) {
    \\            s_eid[s] = eid;
    \\            s_w[s] = weights[static_cast<uint64_t>(row) * weight_stride + s];
    \\            s_inv_rms[s] = __fdiv_rn(1.0f, __fsqrt_rn(sum_sq * inv_d + eps));
    \\        }
    \\    }
    \\    __syncthreads();
    \\
    \\    // Phase 2: coalesced per-channel BF16-rounded RMSNorm + FP32 weighted sum across top_k.
    \\    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    \\    for (uint32_t j = tid; j < dims; j += 256u) {
    \\        float acc = 0.0f;
    \\        for (uint32_t s = 0u; s < k; ++s) {
    \\            int32_t eid = s_eid[s];
    \\            if (eid < 0) continue;
    \\            const uint64_t base = (static_cast<uint64_t>(row) * slot_stride + s) * dims + j;
    \\            float y = in_f32
    \\                ? reinterpret_cast<const float*>(ey)[base]
    \\                : ergo_bf16_to_f32(reinterpret_cast<const uint16_t*>(ey)[base]);
    \\            float nw = ergo_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + j, norm_bf16);
    \\            float y_norm = ergo_round_bf16_f32(y * s_inv_rms[s] * nw);
    \\            acc += s_w[s] * y_norm;
    \\        }
    \\        if (out_f32) {
    \\            reinterpret_cast<float*>(out)[out_base + j] = acc;
    \\        } else {
    \\            reinterpret_cast<uint16_t*>(out)[out_base + j] = ergo_f32_to_bf16_u16(acc);
    \\        }
    \\    }
    \\}
    \\
    \\// 7. Streaming BF16 GEMV for small-batch decode (M <= 4, K % 256 == 0).
    \\static __device__ __forceinline__ uint4 ergo_ld_stream_u4(const void* p) {
    \\    uint4 r;
    \\    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
    \\                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
    \\                 : "l"(p));
    \\    return r;
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_dot8_bf16(uint4 a, uint4 b) {
    \\    float s = __uint_as_float(a.x << 16) * __uint_as_float(b.x << 16);
    \\    s = fmaf(__uint_as_float(a.x & 0xFFFF0000u), __uint_as_float(b.x & 0xFFFF0000u), s);
    \\    s = fmaf(__uint_as_float(a.y << 16), __uint_as_float(b.y << 16), s);
    \\    s = fmaf(__uint_as_float(a.y & 0xFFFF0000u), __uint_as_float(b.y & 0xFFFF0000u), s);
    \\    s = fmaf(__uint_as_float(a.z << 16), __uint_as_float(b.z << 16), s);
    \\    s = fmaf(__uint_as_float(a.z & 0xFFFF0000u), __uint_as_float(b.z & 0xFFFF0000u), s);
    \\    s = fmaf(__uint_as_float(a.w << 16), __uint_as_float(b.w << 16), s);
    \\    s = fmaf(__uint_as_float(a.w & 0xFFFF0000u), __uint_as_float(b.w & 0xFFFF0000u), s);
    \\    return s;
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_bf16_gemv_k(
    \\    const uint16_t* __restrict__ x,
    \\    const uint16_t* __restrict__ w,
    \\    void* __restrict__ out,
    \\    uint32_t m,
    \\    uint32_t n,
    \\    uint32_t k,
    \\    uint32_t flags
    \\) {
    \\    // flags: bit 0 = out_f32, bit 1 = relu2 (after bf16 round, matching bf16 linear + relu2_bf16)
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\    const uint32_t row = blockIdx.x * 8u + warp;
    \\    const uint32_t chunks = k >> 3;
    \\    const uint32_t safe_row = (row < n) ? row : (n - 1u);
    \\    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(safe_row) * k);
    \\
    \\    __shared__ uint4 s_x[4][256];
    \\
    \\    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\    for (uint32_t c_base = 0u; c_base < chunks; c_base += 256u) {
    \\        const uint32_t c_rem = min(256u, chunks - c_base);
    \\        if (tid < c_rem) {
    \\            const uint32_t c_idx = c_base + tid;
    \\            s_x[0][tid] = reinterpret_cast<const uint4*>(x)[c_idx];
    \\            if (m > 1u) s_x[1][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(k))[c_idx];
    \\            if (m > 2u) s_x[2][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(2u) * k)[c_idx];
    \\            if (m > 3u) s_x[3][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(3u) * k)[c_idx];
    \\        }
    \\        __syncthreads();
    \\
    \\        uint4 wv[8];
    \\        #pragma unroll
    \\        for (uint32_t u = 0u; u < 8u; ++u) {
    \\            const uint32_t off = u * 32u + lane;
    \\            wv[u] = (off < c_rem) ? ergo_ld_stream_u4(w_row + c_base + off) : make_uint4(0u, 0u, 0u, 0u);
    \\        }
    \\        #pragma unroll
    \\        for (uint32_t u = 0u; u < 8u; ++u) {
    \\            const uint32_t off = u * 32u + lane;
    \\            if (off < c_rem) {
    \\                acc0 += ergo_dot8_bf16(wv[u], s_x[0][off]);
    \\                if (m > 1u) acc1 += ergo_dot8_bf16(wv[u], s_x[1][off]);
    \\                if (m > 2u) acc2 += ergo_dot8_bf16(wv[u], s_x[2][off]);
    \\                if (m > 3u) acc3 += ergo_dot8_bf16(wv[u], s_x[3][off]);
    \\            }
    \\        }
    \\        if (c_base + 256u < chunks) __syncthreads();
    \\    }
    \\
    \\    acc0 = ergo_warp_sum(acc0);
    \\    if (m > 1u) acc1 = ergo_warp_sum(acc1);
    \\    if (m > 2u) acc2 = ergo_warp_sum(acc2);
    \\    if (m > 3u) acc3 = ergo_warp_sum(acc3);
    \\
    \\    if (lane == 0u && row < n) {
    \\        const bool out_f32 = (flags & 1u) != 0u;
    \\        const bool do_relu2 = (flags & 2u) != 0u;
    \\        float vals[4] = { acc0, acc1, acc2, acc3 };
    \\        #pragma unroll
    \\        for (uint32_t r = 0u; r < 4u; ++r) {
    \\            if (r >= m) break;
    \\            float v = vals[r];
    \\            if (do_relu2) {
    \\                float vb = ergo_round_bf16_f32(v);
    \\                float rp = (vb > 0.0f) ? vb : 0.0f;
    \\                v = rp * rp;
    \\            }
    \\            const uint64_t idx = static_cast<uint64_t>(r) * n + row;
    \\            if (out_f32) {
    \\                reinterpret_cast<float*>(out)[idx] = v;
    \\            } else {
    \\                reinterpret_cast<uint16_t*>(out)[idx] = ergo_f32_to_bf16_u16(v);
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// 8. On-load symmetric per-row W8 quantization + streaming W8 GEMV (M <= 4, K % 256 == 0) + BF16 dequant for prefill.
    \\extern "C" __global__ __launch_bounds__(256) void ergo_quant_bf16_to_w8_k(
    \\    const uint16_t* __restrict__ w_bf16,
    \\    int8_t* __restrict__ w_i8,
    \\    float* __restrict__ row_sc,
    \\    uint32_t n,
    \\    uint32_t k
    \\) {
    \\    const uint32_t row = blockIdx.x;
    \\    if (row >= n) return;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\    const uint16_t* src = w_bf16 + static_cast<uint64_t>(row) * k;
    \\    int8_t* dst = w_i8 + static_cast<uint64_t>(row) * k;
    \\
    \\    float amax = 0.0f;
    \\    for (uint32_t j = tid; j < k; j += 256u) {
    \\        float v = fabsf(ergo_bf16_to_f32(src[j]));
    \\        if (v > amax) amax = v;
    \\    }
    \\    #pragma unroll
    \\    for (int off = 16; off >= 1; off >>= 1) {
    \\        float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
    \\        if (o > amax) amax = o;
    \\    }
    \\    __shared__ float s_max[8];
    \\    if (lane == 0u) s_max[warp] = amax;
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float v = (lane < 8u) ? s_max[lane] : 0.0f;
    \\        #pragma unroll
    \\        for (int off = 4; off >= 1; off >>= 1) {
    \\            float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    \\            if (o > v) v = o;
    \\        }
    \\        if (lane == 0u) s_max[0] = v;
    \\    }
    \\    __syncthreads();
    \\    const float max_v = s_max[0];
    \\    const float sc = (max_v > 0.0f) ? (max_v / 127.0f) : 0.0f;
    \\    const float inv_sc = (max_v > 0.0f) ? (127.0f / max_v) : 0.0f;
    \\    if (tid == 0u) row_sc[row] = sc;
    \\    for (uint32_t j = tid; j < k; j += 256u) {
    \\        float q = rintf(ergo_bf16_to_f32(src[j]) * inv_sc);
    \\        q = fminf(127.0f, fmaxf(-127.0f, q));
    \\        dst[j] = static_cast<int8_t>(static_cast<int32_t>(q));
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_dot8_i8_bf16(uint32_t w4_lo, uint32_t w4_hi, uint4 xb) {
    \\    int8_t a0 = static_cast<int8_t>(w4_lo & 0xFFu);
    \\    int8_t a1 = static_cast<int8_t>((w4_lo >> 8) & 0xFFu);
    \\    int8_t a2 = static_cast<int8_t>((w4_lo >> 16) & 0xFFu);
    \\    int8_t a3 = static_cast<int8_t>((w4_lo >> 24) & 0xFFu);
    \\    int8_t a4 = static_cast<int8_t>(w4_hi & 0xFFu);
    \\    int8_t a5 = static_cast<int8_t>((w4_hi >> 8) & 0xFFu);
    \\    int8_t a6 = static_cast<int8_t>((w4_hi >> 16) & 0xFFu);
    \\    int8_t a7 = static_cast<int8_t>((w4_hi >> 24) & 0xFFu);
    \\    float s = static_cast<float>(a0) * __uint_as_float(xb.x << 16);
    \\    s = fmaf(static_cast<float>(a1), __uint_as_float(xb.x & 0xFFFF0000u), s);
    \\    s = fmaf(static_cast<float>(a2), __uint_as_float(xb.y << 16), s);
    \\    s = fmaf(static_cast<float>(a3), __uint_as_float(xb.y & 0xFFFF0000u), s);
    \\    s = fmaf(static_cast<float>(a4), __uint_as_float(xb.z << 16), s);
    \\    s = fmaf(static_cast<float>(a5), __uint_as_float(xb.z & 0xFFFF0000u), s);
    \\    s = fmaf(static_cast<float>(a6), __uint_as_float(xb.w << 16), s);
    \\    s = fmaf(static_cast<float>(a7), __uint_as_float(xb.w & 0xFFFF0000u), s);
    \\    return s;
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_w8_gemv_k(
    \\    const uint16_t* __restrict__ x,
    \\    const int8_t* __restrict__ w_i8,
    \\    const float* __restrict__ row_sc,
    \\    void* __restrict__ out,
    \\    uint32_t m,
    \\    uint32_t n,
    \\    uint32_t k,
    \\    uint32_t flags
    \\) {
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5;
    \\    const uint32_t lane = tid & 31u;
    \\    const uint32_t row = blockIdx.x * 8u + warp;
    \\    const uint32_t chunks8 = k >> 3;
    \\    const uint32_t safe_row = (row < n) ? row : (n - 1u);
    \\    const uint4* w_row16 = reinterpret_cast<const uint4*>(w_i8 + static_cast<uint64_t>(safe_row) * k);
    \\
    \\    __shared__ uint4 s_x[4][256];
    \\
    \\    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\    for (uint32_t c_base = 0u; c_base < chunks8; c_base += 256u) {
    \\        const uint32_t c_rem = min(256u, chunks8 - c_base);
    \\        if (tid < c_rem) {
    \\            const uint32_t c_idx = c_base + tid;
    \\            s_x[0][tid] = reinterpret_cast<const uint4*>(x)[c_idx];
    \\            if (m > 1u) s_x[1][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(k))[c_idx];
    \\            if (m > 2u) s_x[2][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(2u) * k)[c_idx];
    \\            if (m > 3u) s_x[3][tid] = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(3u) * k)[c_idx];
    \\        }
    \\        __syncthreads();
    \\
    \\        const uint32_t w_base16 = c_base >> 1;
    \\        const uint32_t w_rem16 = c_rem >> 1;
    \\        uint4 wv[4];
    \\        #pragma unroll
    \\        for (uint32_t u = 0u; u < 4u; ++u) {
    \\            const uint32_t off16 = u * 32u + lane;
    \\            wv[u] = (off16 < w_rem16) ? ergo_ld_stream_u4(w_row16 + w_base16 + off16) : make_uint4(0u, 0u, 0u, 0u);
    \\        }
    \\        #pragma unroll
    \\        for (uint32_t u = 0u; u < 4u; ++u) {
    \\            const uint32_t off16 = u * 32u + lane;
    \\            if (off16 < w_rem16) {
    \\                const uint32_t x0 = off16 * 2u;
    \\                const uint32_t x1 = x0 + 1u;
    \\                acc0 += ergo_dot8_i8_bf16(wv[u].x, wv[u].y, s_x[0][x0]);
    \\                acc0 += ergo_dot8_i8_bf16(wv[u].z, wv[u].w, s_x[0][x1]);
    \\                if (m > 1u) {
    \\                    acc1 += ergo_dot8_i8_bf16(wv[u].x, wv[u].y, s_x[1][x0]);
    \\                    acc1 += ergo_dot8_i8_bf16(wv[u].z, wv[u].w, s_x[1][x1]);
    \\                }
    \\                if (m > 2u) {
    \\                    acc2 += ergo_dot8_i8_bf16(wv[u].x, wv[u].y, s_x[2][x0]);
    \\                    acc2 += ergo_dot8_i8_bf16(wv[u].z, wv[u].w, s_x[2][x1]);
    \\                }
    \\                if (m > 3u) {
    \\                    acc3 += ergo_dot8_i8_bf16(wv[u].x, wv[u].y, s_x[3][x0]);
    \\                    acc3 += ergo_dot8_i8_bf16(wv[u].z, wv[u].w, s_x[3][x1]);
    \\                }
    \\            }
    \\        }
    \\        if (c_base + 256u < chunks8) __syncthreads();
    \\    }
    \\
    \\    acc0 = ergo_warp_sum(acc0);
    \\    if (m > 1u) acc1 = ergo_warp_sum(acc1);
    \\    if (m > 2u) acc2 = ergo_warp_sum(acc2);
    \\    if (m > 3u) acc3 = ergo_warp_sum(acc3);
    \\
    \\    if (lane == 0u && row < n) {
    \\        const float sc = row_sc[row];
    \\        const bool out_f32 = (flags & 1u) != 0u;
    \\        const bool do_relu2 = (flags & 2u) != 0u;
    \\        float vals[4] = { acc0 * sc, acc1 * sc, acc2 * sc, acc3 * sc };
    \\        #pragma unroll
    \\        for (uint32_t r = 0u; r < 4u; ++r) {
    \\            if (r >= m) break;
    \\            float v = vals[r];
    \\            if (do_relu2) {
    \\                float vb = ergo_round_bf16_f32(v);
    \\                float rp = (vb > 0.0f) ? vb : 0.0f;
    \\                v = rp * rp;
    \\            }
    \\            const uint64_t idx = static_cast<uint64_t>(r) * n + row;
    \\            if (out_f32) {
    \\                reinterpret_cast<float*>(out)[idx] = v;
    \\            } else {
    \\                reinterpret_cast<uint16_t*>(out)[idx] = ergo_f32_to_bf16_u16(v);
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void ergo_dequant_w8_to_bf16_k(
    \\    const int8_t* __restrict__ w_i8,
    \\    const float* __restrict__ row_sc,
    \\    uint16_t* __restrict__ w_bf16,
    \\    uint32_t n,
    \\    uint32_t k
    \\) {
    \\    const uint64_t total = static_cast<uint64_t>(n) * k;
    \\    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    \\    const uint64_t step = static_cast<uint64_t>(gridDim.x) * 256ull;
    \\    for (; idx < total; idx += step) {
    \\        const uint32_t row = static_cast<uint32_t>(idx / k);
    \\        w_bf16[idx] = ergo_f32_to_bf16_u16(static_cast<float>(w_i8[idx]) * row_sc[row]);
    \\    }
    \\}
;
