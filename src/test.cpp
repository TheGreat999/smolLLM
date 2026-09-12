#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <kernels.cuh>

using std::cout, std::cerr, std::cin, std::to_string;

#define EMBEDDING_DIMENSIONS 5
#define KV_DIM 5
#define N_LAYERS 1
#define INPUT_TOKENS 5
#define MaxThreadCount 1024

#define TIMER_START(name) \
    auto name##_start = std::chrono::steady_clock::now()

#define TIMER_END(name) \
    std::cout << #name << ": " \
              << std::chrono::duration_cast<std::chrono::milliseconds>( \
                     std::chrono::steady_clock::now() - name##_start) \
                     .count() \
              << " ms\n"

int RMS_layer(__nv_bfloat16* inputTokens, __nv_bfloat16** normalizedTokens, __nv_bfloat16* normWeights, int input_token_size){


    // cout << "==========================\n";
    // cout << "Input layer Normalization \n";
    // cout << "==========================\n";
    // TIMER_START(RMSNorm1Time);
    cudaMalloc(normalizedTokens, sizeof(__nv_bfloat16) * input_token_size * 2048);

    callRMSNormKernel(inputTokens, *normalizedTokens, normWeights, input_token_size, MaxThreadCount);

    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        cerr<<cudaGetErrorName(err)<<'\n'<<cudaGetErrorString(err) << '\n';
        return 1;
    }

    // TIMER_END(RMSNorm1Time);
    // cout << "Normalized Input layer successfully\n\n";

    return 0;
    
}



int main(){

    int input_token_size = INPUT_TOKENS;

    // ---------------------------------------------------------
    // Sample embedding matrix
    // Shape: [input_token_size][EMBEDDING_DIMENSIONS]
    // ---------------------------------------------------------

    float h_embeddings[INPUT_TOKENS][EMBEDDING_DIMENSIONS] = {
        {1, 2, 3, 4, 5},
        {2, 3, 4, 5, 6},
        {3, 4, 5, 6, 7},
        {4, 5, 6, 7, 8},
        {5, 6, 7, 8, 9}
    };

    __nv_bfloat16* embeddedTokens;

    cudaMalloc(
        &embeddedTokens,
        INPUT_TOKENS * EMBEDDING_DIMENSIONS * sizeof(__nv_bfloat16)
    );


    // Convert float -> BF16 on host
    __nv_bfloat16 h_bf16[INPUT_TOKENS][EMBEDDING_DIMENSIONS];

    for(int i = 0; i < INPUT_TOKENS; i++)
        for(int j = 0; j < EMBEDDING_DIMENSIONS; j++)
            h_bf16[i][j] = __float2bfloat16(h_embeddings[i][j]);


    cudaMemcpy(
        embeddedTokens,
        h_bf16,
        INPUT_TOKENS * EMBEDDING_DIMENSIONS * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice
    );


    // =========================================================
    // Sample Q/K weights
    //
    // Q = X * Wq
    // K = X * Wk
    //
    // Shape:
    // X  = [5 x 5]
    // Wq = [5 x 5]
    // Wk = [5 x 5]
    // =========================================================

    float h_q_weights[EMBEDDING_DIMENSIONS][KV_DIM] = {
        {1, 0, 0, 0, 0},
        {0, 1, 0, 0, 0},
        {0, 0, 1, 0, 0},
        {0, 0, 0, 1, 0},
        {0, 0, 0, 0, 1}
    };

    float h_k_weights[EMBEDDING_DIMENSIONS][KV_DIM] = {
        {1, 1, 0, 0, 0},
        {0, 1, 1, 0, 0},
        {0, 0, 1, 1, 0},
        {0, 0, 0, 1, 1},
        {1, 0, 0, 0, 1}
    };


    __nv_bfloat16* q_weights;
    __nv_bfloat16* k_weights;

    cudaMalloc(
        &q_weights,
        EMBEDDING_DIMENSIONS * KV_DIM * sizeof(__nv_bfloat16)
    );

    cudaMalloc(
        &k_weights,
        EMBEDDING_DIMENSIONS * KV_DIM * sizeof(__nv_bfloat16)
    );


    __nv_bfloat16 h_q_bf16[EMBEDDING_DIMENSIONS][KV_DIM];
    __nv_bfloat16 h_k_bf16[EMBEDDING_DIMENSIONS][KV_DIM];

    for(int i = 0; i < EMBEDDING_DIMENSIONS; i++){
        for(int j = 0; j < KV_DIM; j++){
            h_q_bf16[i][j] = __float2bfloat16(h_q_weights[i][j]);
            h_k_bf16[i][j] = __float2bfloat16(h_k_weights[i][j]);
        }
    }


    cudaMemcpy(
        q_weights,
        h_q_bf16,
        EMBEDDING_DIMENSIONS * KV_DIM * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        k_weights,
        h_k_bf16,
        EMBEDDING_DIMENSIONS * KV_DIM * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice
    );


    // =========================================================
    // Test ONE layer
    // =========================================================

    __nv_bfloat16* prevOutput = embeddedTokens;

    int layer = 0;


    // ---------------------------------------------------------
    // RMSNorm
    // ---------------------------------------------------------

    TIMER_START(RMSNorm);

    __nv_bfloat16* rms1;

    if(RMS_layer(
        prevOutput,
        &rms1,
        *weights.input_layer_norm,
        input_token_size
    ))
        return 1;

    cudaDeviceSynchronize();

    TIMER_END(RMSNorm);


    // ---------------------------------------------------------
    // Attention
    // ---------------------------------------------------------

    TIMER_START(Attention);

    __nv_bfloat16* outputScore;

    cudaMalloc(
        &outputScore,
        input_token_size *
        input_token_size *
        sizeof(__nv_bfloat16)
    );

    attentionPass(
        layer,
        rms1,
        input_token_size,
        outputScore
    );

    cudaDeviceSynchronize();

    TIMER_END(Attention);


    // ---------------------------------------------------------
    // Attention residual
    // ---------------------------------------------------------

    TIMER_START(AttentionResidual);

    callresidualConnectionsKernel(
        outputScore,
        prevOutput,
        input_token_size,
        MaxThreadCount
    );

    cudaDeviceSynchronize();

    TIMER_END(AttentionResidual);


    // ---------------------------------------------------------
    // Copy attention output
    // ---------------------------------------------------------

    TIMER_START(CopyAttentionOutput);

    __nv_bfloat16* cpydata;

    cudaMalloc(
        &cpydata,
        input_token_size *
        input_token_size *
        sizeof(__nv_bfloat16)
    );

    cudaMemcpy(
        cpydata,
        outputScore,
        input_token_size *
        input_token_size *
        sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice
    );

    cudaDeviceSynchronize();

    TIMER_END(CopyAttentionOutput);


    // ---------------------------------------------------------
    // MLP
    // ---------------------------------------------------------

    TIMER_START(MLP);

    __nv_bfloat16* MLPoutput;

    MLP(
        layer,
        outputScore,
        MLPoutput
    );

    cudaDeviceSynchronize();

    TIMER_END(MLP);


    // ---------------------------------------------------------
    // MLP residual
    // ---------------------------------------------------------

    TIMER_START(MLPResidual);

    callresidualConnectionsKernel(
        MLPoutput,
        embeddedTokens,
        input_token_size,
        MaxThreadCount
    );

    cudaDeviceSynchronize();

    TIMER_END(MLPResidual);


    prevOutput = MLPoutput;


    std::cout << "Pass " << layer
              << " Completed successfully\n";


    // =========================================================
    // Cleanup
    // =========================================================

    cudaFree(embeddedTokens);
    cudaFree(q_weights);
    cudaFree(k_weights);
    cudaFree(rms1);
    cudaFree(outputScore);
    cudaFree(cpydata);
    cudaFree(MLPoutput);

    return 0;
}