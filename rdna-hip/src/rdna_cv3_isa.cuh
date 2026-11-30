#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

// ============================================================================
// RDNA 4 (gfx1200, gfx1201) + RDNA 3 (gfx1100, gfx1101, gfx1102, gfx1103) ISA
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
  #define RDNA_CV3_GFX12 1
  #define RDNA_CV3_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
  #define RDNA_CV3_GFX12 0
  #define RDNA_CV3_GFX11 1
#else
  #define RDNA_CV3_GFX12 0
  #define RDNA_CV3_GFX11 0
#endif

struct HipRuntimeError : public std::runtime_error {
    hipError_t code;
    HipRuntimeError(hipError_t c, const std::string& msg) : std::runtime_error(msg), code(c) {}
    bool is_oom() const noexcept { return code == hipErrorOutOfMemory; }
};

struct RocblasRuntimeError : public std::runtime_error {
    rocblas_status status;
    RocblasRuntimeError(rocblas_status st, const std::string& msg) : std::runtime_error(msg), status(st) {}
};

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        std::string _msg = std::string("[HIP ERROR] ") + hipGetErrorString(_err) + " (" + std::to_string((int)_err) + ")"; \
        if (_err == hipErrorOutOfMemory) _msg += " [out of memory]"; \
        throw HipRuntimeError(_err, _msg); \
    } \
} while (0)

#define HIP_CHECK_KERNEL() HIP_CHECK(hipGetLastError())

#define ROCBLAS_CHECK(expr) do { \
    rocblas_status _st = (expr); \
    if (_st != rocblas_status_success) { \
        throw RocblasRuntimeError(_st, std::string("[rocBLAS ERROR] status=") + std::to_string((int)_st)); \
    } \
} while (0)

// Vector types for RDNA3/4 Wave32 WMMA
typedef float    cv3_v8f  __attribute__((ext_vector_type(8)));
typedef int      cv3_v8i  __attribute__((ext_vector_type(8)));
typedef int      cv3_v4i  __attribute__((ext_vector_type(4)));
typedef int      cv3_v2i  __attribute__((ext_vector_type(2)));
typedef _Float16 cv3_v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 cv3_v16h __attribute__((ext_vector_type(16)));

// 1-cycle signed int8x4 dot-product accumulate on RDNA 3 & RDNA 4 (v_dot4_i32_iu8)
__device__ __forceinline__ int dp4a_ss(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c;
#endif
}

// Wave32 reductions
__device__ __forceinline__ float warp_reduce_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v,  8, 32));
    v = fmaxf(v, __shfl_xor(v,  4, 32));
    v = fmaxf(v, __shfl_xor(v,  2, 32));
    v = fmaxf(v, __shfl_xor(v,  1, 32));
    return v;
}

// Activations (Sacred Invariant #4: EXACT erf-based GELU, NEVER tanh approx!)
__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_erf_f(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float mish_f(float x) {
    // softplus(x) = log1p(exp(x)) with overflow guard
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return x * tanhf(sp);
}

__device__ __forceinline__ float elu_f(float x) {
    return (x >= 0.0f) ? x : expm1f(x);
}

__device__ __forceinline__ float leaky_relu_f(float x, float slope) {
    return (x >= 0.0f) ? x : (x * slope);
}

// Map WMMA output index i in [0..7] -> row in [0..15] for RDNA4 vs RDNA3
__device__ __forceinline__ int wmma_out_row(int i, int ln_h) {
#if RDNA_CV3_GFX12
    return (ln_h << 3) + i;
#else
    return (i << 1) + ln_h;
#endif
}
