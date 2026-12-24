#pragma once
#include "gbxcule_ppo_kernels.cuh"
#include <cublasLt.h>
#include <cublas_v2.h>

namespace native_ppo {
inline void check(int code, const char *expr, int line) {
    if (!code) return;
    fprintf(stderr, "PPO line %d (%s) failed with status %d\n", line, expr, code);
    throw code;
}
#define PPO(expr) ::native_ppo::check((expr), #expr, __LINE__)

// Row-major [batch,in] times [out,in]^T. Present transposed storage to
// cuBLASLt. The lobe epilogues write directly into adjacent 96-wide slices
// of the same row, avoiding a second pass to concatenate the activations.
struct Linear {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulHeuristicResult_t algo{};

    void init(cublasLtHandle_t lt, U n, U in, U out, U stride, BF *bias, size_t space) {
        PPO(cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, in, out, in));
        PPO(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, in, n, in));
        PPO(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, out, n, stride));
        PPO(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto trans = CUBLAS_OP_T;
        auto ep = out == 18 ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_RELU_BIAS;
        PPO(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        PPO(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
        PPO(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        cublasLtMatmulPreference_t pref{};
        PPO(cublasLtMatmulPreferenceCreate(&pref));
        PPO(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &space, sizeof(space)));
        int count = 0;
        auto status = cublasLtMatmulAlgoGetHeuristic(lt, desc, w, x, y, y, pref, 1, &algo, &count);
        cublasLtMatmulPreferenceDestroy(pref);
        PPO(status);
        if (!count) {
            fprintf(stderr, "No cuBLASLt epilogue for %ux%ux%u\n", n, in, out);
            throw -3;
        }
    }
    ~Linear() {
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (y) cublasLtMatrixLayoutDestroy(y);
    }
};

struct Network {
    static constexpr size_t space = 32 << 20;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    void *workspace{};
    Linear layer[2][4];
    Optimizer opt{};
    Batch b{};
    Counters *counters{};
    float *bias_partials{};

    ~Network() {
        if (blas) cublasDestroy(blas);
        if (lt) cublasLtDestroy(lt);
    }

    void init(cudaStream_t s, void *scratch, U n, U batch) {
        stream = s;
        workspace = scratch;
        PPO(cublasCreate(&blas));
        PPO(cublasSetStream(blas, stream));
        PPO(cublasSetWorkspace(blas, workspace, space));
        PPO(cublasLtCreate(&lt));
        for (U i = 0; i < 2; ++i) {
            U rows = i ? batch : n;
            layer[i][0].init(lt, rows, 360, 96, 192, opt.weight + VB, space);
            layer[i][1].init(lt, rows, 96, 96, 192, opt.weight + RB, space);
            layer[i][2].init(lt, rows, 192, 128, 128, opt.weight + FB, space);
            layer[i][3].init(lt, rows, 128, 18, 18, opt.weight + HB, space);
        }
    }

    template <bool train>
    void forward(U n, Rollout r, U offset, const U *order, float *bootstrap = nullptr) {
        features<train><<<grid(n * 32), block, 0, stream>>>(n, r, b, opt.weight, offset, order, counters);
        auto linear = [&](U index, U weight, const BF *x, BF *out) {
            const auto &l = layer[train][index];
            float one = 1.f, zero = 0.f;
            PPO(cublasLtMatmul(lt, l.desc, &one, opt.weight + weight, l.w, x, l.x, &zero, out,
                               l.y, out, l.y, &l.algo.algo, workspace, space, stream));
        };
        linear(0, VW, train ? b.image : r.pooled + offset * 360, b.joined);
        linear(1, RW, b.ram, b.joined + 96);
        linear(2, FW, b.joined, b.fusion);
        linear(3, HW, b.fusion, b.out);
        select_head<<<grid(n), block, 0, stream>>>(n, b, bootstrap);
    }

    void backward(GbPpoConfig cfg) {
        U n = cfg.batch;
        route_grad<<<grid(n), block, 0, stream>>>(n, b);
        auto linear = [&](U in, U out, U stride, U weight, BF *x, BF *dx, BF *dy) {
            float one = 1.f, zero = 0.f;
            // dW = dY^T X, dX = dY W. Keep autocast's BF16 rounding
            // boundaries, including between dX and each ReLU derivative.
            PPO(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_T, in, out, n, &one, x, CUDA_R_16BF, in,
                             dy, CUDA_R_16BF, stride, &zero, opt.dw + weight, CUDA_R_16BF, in,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            if (dx)
                PPO(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, in, n, out, &one, opt.weight + weight,
                                 CUDA_R_16BF, in, dy, CUDA_R_16BF, stride, &zero, dx, CUDA_R_16BF, in,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        };
        linear(128, 18, 18, HW, b.fusion, b.dfusion, b.dout);
        relu_grad<<<grid(n * 16), block, 0, stream>>>(n * 128, b.fusion, b.dfusion);
        linear(192, 128, 128, FW, b.joined, b.djoined, b.dfusion);
        relu_grad<<<grid(n * 24), block, 0, stream>>>(n * 192, b.joined, b.djoined);
        linear(360, 96, 192, VW, b.image, nullptr, b.djoined);
        linear(96, 96, 192, RW, b.ram, b.dram, b.djoined + 96);
        PPO(cudaMemsetAsync(opt.grad + MAP, 0, (RW - MAP) * sizeof(float), stream));
        embedding_grad<<<grid((n + 15) / 16 * 32), block, 0, stream>>>(n, b, opt.grad);
        sum_bias<<<dim3(11, grid(n)), dim3(32, 8), 0, stream>>>(n, b, bias_partials);
        finish_bias<<<1, BIASES, 0, stream>>>(grid(n), bias_partials, opt.dw);
        norm_partials<<<grid(PARAMS), block, 0, stream>>>(opt);
        prepare_step<<<1, block, 0, stream>>>(opt, counters, cfg);
        adamw<<<grid(PARAMS), block, 0, stream>>>(opt, counters, static_cast<float *>(workspace));
        PPO(cudaGetLastError());
    }
};
} // namespace native_ppo
