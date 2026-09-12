#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>

#include "kernels.cuh"
#include "gpuFunc.hpp"

using std::cout, std::cerr, std::cin, std::to_string;

#define TIMER_START(name) \
    auto name##_start = std::chrono::steady_clock::now()

#define TIMER_END(name) \
    std::cout << #name << ": " \
              << std::chrono::duration_cast<std::chrono::milliseconds>( \
                     std::chrono::steady_clock::now() - name##_start) \
                     .count() \
              << " ms\n"

              

// These are need to configure for each model
// TODO: add coommments for each explaining their meaning
// TODO: encapsulate it inside a struct and load them at runtime from modelconfig file
// currently defined in gpuFunc.hpp as const need to dynamically config it at runtime
// N_LAYERS = 16;
// EMBEDDING_DIMENSIONS = 2048;
// VOCABULURY = 128256;
// MAX_TOKENS = 2048;
// MAX_INPUT_TOKENS = 512;
// Q_HEADS = 32;
// KV_DIM = 512;
// KV_HEADS = 8;
// GQA_Q_TO_K_RATIO = Q_HEADS / KV_HEADS;
// HEAD_DIM = EMBEDDING_DIMENSIONS / Q_HEADS;

int main(){
    if(loadWeights()) return 1;

    std::vector<int> input_tokens = {678, 264, 1933, 13};

    int input_token_size = input_tokens.size();

    __nv_bfloat16* embeddedTokens;
    int embedding_size = EMBEDDING_DIMENSIONS * input_token_size * sizeof(__nv_bfloat16);
    if(loadTokensandEmbedding(input_tokens, &embeddedTokens, input_token_size, embedding_size)) return 1;

    __nv_bfloat16* prevOutput = embeddedTokens;
    for(int layer = 0; layer < N_LAYERS; layer++){

        __nv_bfloat16* rms1;
        if(RMS_layer(prevOutput, &rms1, *weights.input_layer_norm, input_token_size)) return 1;

        __nv_bfloat16* outputScore;
        attentionPass(layer, rms1, input_token_size, outputScore);

        callresidualConnectionsKernel(outputScore, prevOutput, input_token_size, MaxThreadCount);

        __nv_bfloat16* cpydata;
        cudaMemcpy(cpydata, outputScore, input_token_size * input_token_size, cudaMemcpyDeviceToDevice);

        __nv_bfloat16* MLPoutput;
        MLP(layer, outputScore, MLPoutput);

        callresidualConnectionsKernel(MLPoutput, embeddedTokens, input_token_size, MaxThreadCount);

        prevOutput = MLPoutput;

        cout << "Pass " << layer << " Completed successfully\n";
       
    }
    return 0;
}
