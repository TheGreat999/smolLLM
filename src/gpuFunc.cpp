#include "gpuFunc.hpp"


int checkGPUStatus(){
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0)
    {
        std::cerr << "No CUDA devices found\n";
        return 1;
    }
    cout << "==========================\n";
    cout << "Device Info\n";
    cout << "==========================\n";
    cudaDeviceSynchronize();
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n";
    // This is the version of the supported features not some quantity
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Global memory: " << prop.totalGlobalMem / B2MB << " MB\n";
    smCount = prop.multiProcessorCount;
    std::cout << "SM count: " << smCount << "\n";
    MaxThreadCount = prop.maxThreadsPerBlock;
    std::cout << "Max threads per block: " << MaxThreadCount << std::endl;
    size_t free_mem;
    size_t total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "Free memory: " << free_mem / B2MB << "MB, total memory: " << total_mem / B2MB << "MB\n\n";
    return 0;
}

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

int cpyToGPU(void** modelWeights, uint64_t maxOffset, std::ifstream& model){
    TIMER_START(Devalloc);
    cudaMalloc(modelWeights, maxOffset);
    TIMER_END(Devalloc);

    TIMER_START(Hostalloc);
    char* temp_cpu_buffer;
    cudaHostAlloc(&temp_cpu_buffer, maxOffset, cudaHostAllocDefault);
    TIMER_END(Hostalloc);

    TIMER_START(fileRead);
    model.read(temp_cpu_buffer, maxOffset);
    TIMER_END(fileRead);

    TIMER_START(Host2Devcpy);
    cudaError_t err = cudaMemcpy(*modelWeights, temp_cpu_buffer, maxOffset, cudaMemcpyHostToDevice);
    if(err != cudaSuccess){
        cout<<"There was a error when copying weights to the GPU\n";
        cerr<<cudaGetErrorName(err)<<'\n'<<cudaGetErrorString(err) << '\n';
        model.close();
        return 1;
    }
    cudaDeviceSynchronize();
    TIMER_END(Host2Devcpy);
    cudaFreeHost(temp_cpu_buffer);
    cout<<"Copied "<<maxOffset / B2MB <<" MB of weights to GPU successfully\n";
    model.close();
    return 0;
}

int loadWeights(){

    if(checkGPUStatus() != 0)return 1;
    std::ifstream model("./models/Llama-3.2-1B-Instruct/model.safetensors", std::ios_base::binary);
    if(!model.is_open()){
        cout<<"Could not open model file\n";
        model.close();
        return 1;
    }
    // cout<<"Model file opened successfully\n";


    uint64_t header_size;
    model.read(reinterpret_cast<char *> (&header_size), 8);
    std::string header(header_size, '\0');
    model.read(header.data(), header_size);
    json header_json = json::parse(header);
    std::unordered_map<std::string, uint64_t> offsets;
    uint64_t maxOffset = 0;
    for(auto& [key, val] : header_json.items()){
        if(key == "__metadata__")continue;
        uint64_t offsetEnd = val["data_offsets"].at(1).get<uint64_t>();
        if(offsetEnd > maxOffset){
            maxOffset = offsetEnd;
        }
        offsets[key] = val["data_offsets"].at(0).get<uint64_t>();
    }

    cout << "==========================\n";
    cout << "Loading Weights\n";
    cout << "==========================\n";
    void* modelWeights; // This pointer will track the location of the weights;
    // REMEBER TO PASS THE POINTER AS A REFF
    if(cpyToGPU(&modelWeights, maxOffset, model) != 0){
        return 1;
    }

    weights.embed_tokens = (__nv_bfloat16 *)((char *) modelWeights + offsets["model.embed_tokens.weight"]);
    for(int layer = 0; layer < N_LAYERS; layer++){
        weights.input_layer_norm[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".input_layernorm.weight"]);
        weights.k_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".self_attn.k_proj.weight"]);
        weights.q_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".self_attn.q_proj.weight"]);
        weights.v_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".self_attn.v_proj.weight"]);
        weights.o_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".self_attn.o_proj.weight"]);
        weights.post_attn_layer_norms[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".post_attention_layernorm.weight"]);
        weights.mlp_down_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".mlp.down_proj.weight"]);
        weights.mlp_gate_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".mlp.gate_proj.weight"]);
        weights.mlp_up_proj[layer] = (__nv_bfloat16 *) ((char *)modelWeights + offsets["model.layers." +to_string(layer) + ".mlp.up_proj.weight"]);
    }
    weights.final_norm = (__nv_bfloat16 *)((char *) modelWeights + offsets["model.norm.weight"]);
    cout<<"Weights pointers marked successfully\n\n";
    return 0;

}

int loadTokensandEmbedding(std::vector<int> & input_tokens, __nv_bfloat16** embeddedInputs, int input_token_size, int embedding_size){
    if(input_token_size == 0){
        cerr << "Input tokens are empty\n";
        return 1;
    }
    cout << "==========================\n";
    cout << "Embedding Tokens\n";
    cout << "==========================\n";
    TIMER_START(EmbeddingTime);
    int* gpu_inputTokens;
    cudaMalloc(&gpu_inputTokens, sizeof(int) * input_token_size);
    cudaMemcpy(gpu_inputTokens, input_tokens.data(), sizeof(int) * input_token_size, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // __nv_bfloat16* embeddedInputs;
    cudaMalloc(embeddedInputs, embedding_size);

    /*This is how you envoke a kernel(function) on a gpu
        kernel_name<<<number of blocks, thread per block>>>(attribs);
        thread per block should not exccedd MaxThreadCount
    */
    callEmbeddingKernel(gpu_inputTokens, *embeddedInputs, weights.embed_tokens, input_token_size, MaxThreadCount);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        cerr<<cudaGetErrorName(err)<<'\n'<<cudaGetErrorString(err) << '\n';
        return 1;
    }

    cudaFree(gpu_inputTokens);
    TIMER_END(EmbeddingTime);
    cout << "Embedding successfull\n\n";

    return 0;
}

int attentionPass(int layer, nv_bfloat16* normalizedTokens, int input_token_size, nv_bfloat16* outputScore){

    nv_bfloat16* k_proj;
    cudaMalloc(&k_proj, input_token_size * KV_DIM * sizeof(__nv_bfloat16));
    callmatMul(normalizedTokens, weights.k_proj[layer], k_proj, input_token_size, EMBEDDING_DIMENSIONS, KV_DIM, 0, 0);
    nv_bfloat16* q_proj;
    cudaMalloc(&q_proj, input_token_size * EMBEDDING_DIMENSIONS * sizeof(__nv_bfloat16));
    callmatMul(normalizedTokens, weights.q_proj[layer], q_proj, input_token_size, EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, 0, 0);

    nv_bfloat16* v_proj;
    cudaMalloc(&v_proj, input_token_size * KV_DIM * sizeof(__nv_bfloat16));
    callmatMul(normalizedTokens, weights.v_proj[layer], v_proj, input_token_size, EMBEDDING_DIMENSIONS, KV_DIM, 0, 0);

    nv_bfloat16* attentionScore;
    cudaMalloc(&attentionScore, Q_HEADS *input_token_size * input_token_size * sizeof(__nv_bfloat16));

    nv_bfloat16* attentionOutput;
    cudaMalloc(&attentionOutput, input_token_size * EMBEDDING_DIMENSIONS * sizeof(__nv_bfloat16));

    cudaMalloc(&outputScore, input_token_size * EMBEDDING_DIMENSIONS * sizeof(__nv_bfloat16));

    callRoPEKernel(k_proj, input_token_size, MaxThreadCount, KV_HEADS, KV_DIM);
    callRoPEKernel(q_proj, input_token_size, MaxThreadCount, Q_HEADS, HEAD_DIM);

    int strideA = input_token_size * HEAD_DIM;
    int strideB = 0;
    int strideC = input_token_size * input_token_size;
    for(int KHeadIdx = 0; KHeadIdx < KV_HEADS; KHeadIdx ++){
        
        int QHeadIdx = KHeadIdx * GQA_Q_TO_K_RATIO;
        __nv_bfloat16* k_head = k_proj + KHeadIdx * input_token_size * HEAD_DIM;
        __nv_bfloat16* q_head = q_proj + QHeadIdx * strideA;
        __nv_bfloat16* attentionScore_head = attentionScore + QHeadIdx * strideC;
        callmatMul_batched(q_head, k_head, attentionScore_head, input_token_size, HEAD_DIM, input_token_size, 0, 1, strideA, strideB, strideC, GQA_Q_TO_K_RATIO);

    }

    float d = sqrt(HEAD_DIM);
    int sz = 1 << (32 - __builtin_clz(input_token_size - 1)); // sz = smallest power of 2 greater than equal to input_token_size
    callScaling_CasualMasking_SoftMaxKernel(attentionScore, input_token_size, MaxThreadCount, sz, d);

    // output = A* V similar to A = Q * KT
    strideA = input_token_size * input_token_size;
    strideB = 0;
    strideC = input_token_size * HEAD_DIM;
    for(int VHeadIdx = 0; VHeadIdx < KV_HEADS; VHeadIdx ++){
        
        int QHeadIdx = VHeadIdx * GQA_Q_TO_K_RATIO;
        __nv_bfloat16* v_head = v_proj + VHeadIdx * input_token_size * HEAD_DIM;
        __nv_bfloat16* attenattentionScore_headtion_ = attentionScore + QHeadIdx * strideA;
        __nv_bfloat16* output_head = attentionOutput + QHeadIdx * strideC;
        callmatMul_batched(attenattentionScore_headtion_, v_head, output_head, input_token_size, input_token_size, HEAD_DIM, 0, 0, strideA, strideB, strideC, GQA_Q_TO_K_RATIO);

    }

    callmatMul(attentionOutput, weights.o_proj[layer], outputScore, input_token_size, EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, 0, 0);

    cudaFree(q_proj);
    cudaFree(attentionScore);
    cudaFree(attentionOutput);
    cudaFree(k_proj);
    cudaFree(v_proj);

    return 0;
}

int MLP(int layer, __nv_bfloat16* inputScore, __nv_bfloat16* MLPoutput){
    return 0;
}
