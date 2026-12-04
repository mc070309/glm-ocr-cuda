#pragma once

#include "glmocr/common.hpp"
#include <cublasLt.h>
#include <cstdint>
#include <unordered_map>

namespace glmocr {

// Unified Blackwell GEMM + Decode GEMV engine:
// - Prefill / Vision: cuBLASLt BF16 and Blackwell Native MXFP8 (VEC32_UE8M0)
// - Decode (M = 1..8): custom warp-vectorized BF16 & MXFP8 W8A16 GEMV (reuses weights across M tokens!)
class GemmEngine {
public:
    explicit GemmEngine(size_t workspace_bytes = 32 * 1024 * 1024);
    ~GemmEngine();

    GemmEngine(const GemmEngine&)            = delete;
    GemmEngine& operator=(const GemmEngine&) = delete;

    // C[M, N] = A[M, K] @ B[N, K]^T  (+ optional bias[N])
    void gemm_bf16_nt(
        const bf16*  A,
        const bf16*  B,
        bf16*        C,
        int32_t      M,
        int32_t      N,
        int32_t      K,
        cudaStream_t stream,
        const bf16*  bias = nullptr) const;

    // C_f32[M, N] = A[M, K] @ B[N, K]^T (for LM head logits in FP32)
    void gemm_bf16_nt_f32out(
        const bf16*  A,
        const bf16*  B,
        float*       C_f32,
        int32_t      M,
        int32_t      N,
        int32_t      K,
        cudaStream_t stream) const;

    // Blackwell Native MXFP8 (VEC32_UE8M0): C[M, N] = A_fp8[M, K] @ B_fp8[N, K]^T (+ optional bias[N])
    void gemm_mxfp8_nt(
        const fp8_e4m3* A,
        const uint8_t*  A_sf,
        const fp8_e4m3* B,
        const uint8_t*  B_sf,
        bf16*           C,
        int32_t         M,
        int32_t         N,
        int32_t         K,
        cudaStream_t    stream,
        const bf16*     bias = nullptr) const;

    // Ultra-fast Blackwell W8A16 Decode GEMV for small M (1..8, e.g. M=1 single-token or M=4..8 MTP verify):
    // Reads MXFP8 weights ONCE from HBM (1.03 bytes/param = 1.94x BF16 bandwidth!), reuses across M tokens!
    void gemv_mxfp8_w8a16(
        const bf16*        A,     // [M, K] BF16 activations (ZERO quantization kernel!)
        const MxFp8Weight& W,     // [N, K] MXFP8 weights + swizzled UE8M0 sf
        bf16*              C,     // [M, N] BF16 output
        int32_t            M,     // 1..8
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream,
        const bf16*        bias = nullptr) const;

    // W8A16 Decode GEMV writing FP32 directly (for 59392-vocab lm_head logits — halves HBM traffic!)
    void gemv_mxfp8_w8a16_f32out(
        const bf16*        A,     // [M, K] BF16 activations
        const MxFp8Weight& W,     // [N, K] MXFP8 weights + swizzled UE8M0 sf
        float*             C_f32, // [M, N] FP32 logits output
        int32_t            M,     // 1..8
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream) const;

private:
    struct Key {
        int32_t kind; // 0=bf16->bf16, 1=bf16->f32, 2=mxfp8->bf16
        int32_t M, N, K;
        bool operator==(const Key& o) const noexcept {
            return kind == o.kind && M == o.M && N == o.N && K == o.K;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = (static_cast<uint64_t>(k.kind) << 60) ^
                         (static_cast<uint64_t>(k.M) << 40) ^
                         (static_cast<uint64_t>(k.N) << 20) ^
                         static_cast<uint64_t>(k.K);
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };
    struct Plan {
        cublasLtMatmulDesc_t      op_desc = nullptr;
        cublasLtMatrixLayout_t    a_desc  = nullptr; // B (col-major K x N)
        cublasLtMatrixLayout_t    b_desc  = nullptr; // A (col-major K x M)
        cublasLtMatrixLayout_t    c_desc  = nullptr; // C (col-major N x M)
        cublasLtMatmulAlgo_t      algo{};
        bool                      has_algo = false;
    };

    const Plan& get_plan(int32_t kind, int32_t M, int32_t N, int32_t K) const;

    cublasLtHandle_t handle_          = nullptr;
    void*            workspace_       = nullptr;
    size_t           workspace_bytes_ = 0;
    mutable std::unordered_map<Key, Plan, KeyHash> cache_;
};

} // namespace glmocr
