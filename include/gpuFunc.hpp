#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map> 
#include <chrono>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include "json.hpp"
#include <iostream>
#include "kernels.cuh"


using std::cout, std::cerr, std::cin, std::to_string;

/*
    This prevent implicit convertion example:
        json j = {{"age", 20}}; 
        int age = j["age"] ❌
        int age = j["Age"].get<int>() ✔️
*/
// #define JSON_USE_IMPLICIT_CONVERSIONS 0
using json = nlohmann::json;

#define TIMER_START(name) \
    auto name##_start = std::chrono::steady_clock::now()

#define TIMER_END(name) \
    std::cout << #name << ": " \
              << std::chrono::duration_cast<std::chrono::milliseconds>( \
                     std::chrono::steady_clock::now() - name##_start) \
                     .count() \
              << " ms\n"

constexpr int B2MB = 1024 * 1024;


const int N_LAYERS = 16;
const int EMBEDDING_DIMENSIONS = 2048;
const int VOCABULURY = 128256;
const int MAX_TOKENS = 2048;
const int MAX_INPUT_TOKENS = 512;
const int Q_HEADS = 32;
const int KV_DIM = 512;
const int KV_HEADS = 8;
const int GQA_Q_TO_K_RATIO = Q_HEADS / KV_HEADS;
const int HEAD_DIM = EMBEDDING_DIMENSIONS / Q_HEADS;
int smCount, MaxThreadCount;

struct Weights{
    //Its only store the location of the weights on the GPU
    __nv_bfloat16 *embed_tokens;
    __nv_bfloat16 *input_layer_norm[N_LAYERS]; // RMS Norm 1
    __nv_bfloat16 *k_proj[N_LAYERS]; // Key
    __nv_bfloat16 *q_proj[N_LAYERS]; // Query
    __nv_bfloat16 *v_proj[N_LAYERS]; // Value
    __nv_bfloat16 *o_proj[N_LAYERS]; // Output
    __nv_bfloat16 *post_attn_layer_norms[N_LAYERS]; // RMS Norm 2
    __nv_bfloat16 *mlp_up_proj[N_LAYERS]; // 2048 -> 8192 thingy
    __nv_bfloat16 *mlp_gate_proj[N_LAYERS]; // the middle magic thingy
    __nv_bfloat16 *mlp_down_proj[N_LAYERS]; // 8192 -> 2048 thingy
    __nv_bfloat16 *final_norm; // RMS Norm 3
};

static Weights weights;

// Will add it later
// __nv_bfloat16* k_proj;
// __nv_bfloat16* v_proj;

int checkGPUStatus();

/*
Copy contains of a file into VRAM
currently uses CPU in future need to DMA
*/
int cpyToGPU(void** modelWeights, uint64_t maxOffset, std::ifstream& model);

int loadTokensandEmbedding(std::vector<int> & input_tokens, __nv_bfloat16** embeddedInputs, int input_token_size, int embedding_size);

int RMS_layer(__nv_bfloat16* inputTokens, __nv_bfloat16** normalizedTokens, __nv_bfloat16* normWeights, int input_token_size);

int attentionPass(int layer, nv_bfloat16* normalizedTokens, int input_token_size, nv_bfloat16* outputScore);

int MLP(int layer, __nv_bfloat16* inputScore, __nv_bfloat16* MLPoutput);