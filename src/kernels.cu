#include "kernels.cuh"


/*
__global__ is a cuda syntax its for the function which are host->dev(invoke by host run on dev)
give a matrix embeddedInput of size (inputTokenSize * embeddedDim) 
the blockidx here act as the idx of the token 
and threadidx act as the ith number outtta the 2048 numbs of a embeddedtoken
HARDCODDING 2048 EMBEDDED DIM AND 1024 MAXTHREADSIZE
note here the threadidx goes from [0, 1023]
*/
__global__ void embeddingKernel(int* inputTokens, __nv_bfloat16* embeddedInputs, __nv_bfloat16* embedTokensWeight){
    embeddedInputs[blockIdx.x * 2048 + threadIdx.x] = embedTokensWeight[inputTokens[blockIdx.x] * 2048 + threadIdx.x];
    embeddedInputs[blockIdx.x * 2048 + threadIdx.x + 1024] = embedTokensWeight[inputTokens[blockIdx.x] * 2048 + threadIdx.x + 1024];
}

void callEmbeddingKernel(int* inputTokens, __nv_bfloat16* embeddedInputs, __nv_bfloat16* embedTokensWeight, int input_token_size, int MaxThreadCount){
    embeddingKernel<<<input_token_size, MaxThreadCount>>>(inputTokens, embeddedInputs, embedTokensWeight);

}
    
    
/*
__shared__ shares the variable with all the threads within a block
we areusing float here so we dont loose precision
here we are initially storing square of i and i + 1024 in rms_vals this saves space and time of one iteration
__syncthreads() block the execution till all threads reached this point within a block
*/
__global__ void RMSNormKernel(__nv_bfloat16* inputTokens, __nv_bfloat16* normalizedTokens, __nv_bfloat16* normWeights){
    __shared__ float rms_vals[1024];
    int idx = threadIdx.x + blockIdx.x * 2048;
    rms_vals[threadIdx.x] = ((float)inputTokens[idx] * (float)inputTokens[idx]) + ((float)inputTokens[idx + 1024] * (float)inputTokens[idx + 1024]);
    __syncthreads();
    #pragma unroll
    for(int stride = 512; stride >= 64; stride >>= 1){
        if(threadIdx.x < stride){
            rms_vals[threadIdx.x] += rms_vals[threadIdx.x + stride];
        }
        __syncthreads();
    }

    /*IMPORTANT SHIT HERE
        here now the number of working threads is 32 they all are in the same warp 
        and threads in the same warp are executed synchronously so we dont need to add __syncthreads();
        __shfl_down_sync this essensially let the thread copy its neighboring threads register value in its own register
        __shfl_down_sync(mask, variable, offset)
        mask define which register will execute the shfl function
        variable is the name of the var which will be copied
        offset is the idx of thread relative to current ie idx = thread.x + offset
    */
    if(threadIdx.x < 32){
        float sum = rms_vals[threadIdx.x] + rms_vals[threadIdx.x + 32];

        #pragma unroll
        for(int offset = 16; offset > 0; offset >>= 1){
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if(threadIdx.x == 0){
            rms_vals[0] = sqrt(sum/2048.0 + 1.0e-5);
        }
    }

    __syncthreads();

    normalizedTokens[idx] = (__nv_bfloat16)((float)(inputTokens[idx]) / rms_vals[0] * (float)normWeights[threadIdx.x]);
    normalizedTokens[idx + 1024] = (__nv_bfloat16)((float)(inputTokens[idx + 1024]) / rms_vals[0] * (float)normWeights[threadIdx.x + 1024]);

}

void callRMSNormKernel(__nv_bfloat16* inputTokens, __nv_bfloat16* normalizedTokens, __nv_bfloat16* normWeights,int input_token_size, int MaxThreadCount){
    RMSNormKernel<<<input_token_size, MaxThreadCount>>>(inputTokens, normalizedTokens, normWeights);
}


/*
This is the adder function
*/
__global__ void residualConnectionsKernel(__nv_bfloat16* output, __nv_bfloat16* input){
    int idx = threadIdx.x + blockIdx.x * 2048;
    output[idx] += input[idx];
    output[idx + 1024] += input[idx + 1024];
}

void callresidualConnectionsKernel(__nv_bfloat16* output, __nv_bfloat16* input, int input_token_size, int MaxThreadCount){
    residualConnectionsKernel<<<input_token_size, MaxThreadCount>>>(input, output);
}



/*
A[m*k]xB[k*n] = C[m*n]
==========
GemmEx basically do C = αAB + βC
LD = leading dimention(stride) the ammount of spaces to move to get the next value of this attribute(general def)
                                the number of vals to move to go to the next column here it is row(special def)
it accepts matrix in column major format

IMPORTANT HERE 
==========
internally since it asusmes the mats are column major 
we want C = AxB
but since in mem A and B are row major it will give use BxA
so we pass B first then A now when it will compute it will give use B'xA' = (AB)' = C' 
and since it also assumes C is stored in column major we get row major as ouput
=========
If you are reading this not the one how wrote these comments dont worry even I didn't understood it the main takeaway is this pass CUBLAS_OP_N to both A and B
*/
void callmatMul(__nv_bfloat16* A, __nv_bfloat16* B, __nv_bfloat16* C, int m, int k, int n, bool ta, bool tb){
    cublasHandle_t handle;
    cublasCreate_v2(&handle);
    cublasOperation_t TA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t TB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    float alpha = 1;
    float beta = 0;

    cublasGemmEx(
        handle, // Pointer to the context same thing as OpenGL context
        TB,    // Dont rotate B
        TA,    // Dont rotate A
        n,  
        m,  
        k,  
        &alpha, 
        B, 
        CUDA_R_16BF,    // datatype of B
        n,              // LD of B
        A,  
        CUDA_R_16BF,    // datatype of A
        k,              // LD of A
        &beta,  
        C,  
        CUDA_R_16BF,    // datatype of C
        n,              // LD of C
        CUBLAS_COMPUTE_32F, // datatype used for intermediate computation(float32)
        CUBLAS_GEMM_DEFAULT_TENSOR_OP   // ]cores used for multiplication(it doesnt expose algo)
                                        // Here if tensor cores are there and support datatype use them 
    );
}

void callmatMul_batched(__nv_bfloat16* A, __nv_bfloat16* B, __nv_bfloat16* C, int m, int k, int n, bool ta, bool tb, int strideA, int strideB, int strideC, int batchCnt){
    cublasHandle_t handle;
    cublasCreate_v2(&handle);
    cublasOperation_t TA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t TB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    float alpha = 1;
    float beta = 0;

    cublasGemmStridedBatchedEx(
        handle, // Pointer to the context same thing as OpenGL context
        TA,    // Dont rotate A
        TB,    // Dont rotate B
        n,  
        m,  
        k,  
        &alpha, 
        B, 
        CUDA_R_16BF,    // datatype of B
        n,              // LD of B
        strideB,
        A,  
        CUDA_R_16BF,    // datatype of A
        k,              // LD of A
        strideA,
        &beta,  
        C,  
        CUDA_R_16BF,    // datatype of C
        n,              // LD of C
        strideC,
        batchCnt,

        CUBLAS_COMPUTE_32F, // datatype used for intermediate computation(float32)
        CUBLAS_GEMM_DEFAULT_TENSOR_OP   // ]cores used for multiplication(it doesnt expose algo)
                                        // Here if tensor cores are there and support datatype use them 
    );
}

// These cached the values of sin and cos used in RoPE
float* ropeCosVals = nullptr;
float* ropeSinVals = nullptr;
int ropeSeqLen = 0;
int ropeHeadDim = 0;
void precomputeRoPEVals(int num_tokens, int head_dim){
    int sz = num_tokens * (head_dim / 2);
    float* h_cosVals = new float[sz];
    float* h_sinVals = new float[sz];

    for(int token = 0; token < num_tokens; token++){
        for(int i = 0; i < head_dim / 2; i++){
            float theta = 1.0f / powf(10000.0f, (2.0f * i) / head_dim);
            float angle = token * theta;
            h_cosVals[token * (head_dim / 2) + i] = cosf(angle);
            h_sinVals[token * (head_dim / 2) + i] = sinf(angle);
        }
    }

    if(!ropeCosVals)cudaHostAlloc(&ropeCosVals, sz * sizeof(float), cudaHostAllocDefault);
    if(!ropeSinVals)cudaHostAlloc(&ropeSinVals, sz * sizeof(float), cudaHostAllocDefault);
    cudaMemcpy(ropeCosVals, h_cosVals, sz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ropeSinVals, h_sinVals, sz * sizeof(float), cudaMemcpyHostToDevice);

    delete[] h_cosVals;
    delete[] h_sinVals;

    ropeSeqLen = num_tokens;
    ropeHeadDim = head_dim;
}

/*
Rq = qicos(ptheta(i/2)) +- qi+1sin(ptheta(i/2))
here p = token index
theta is a arbitrary value(1/10000)
i is the index of the ith embedding
This function's formula is stupidly simple just the intuition is quiet hard
*/
__global__ void RoPEKernel(__nv_bfloat16* mat, int input_token_size, int proj_dim, int head_dim, float* cosVals, float* sinVals){

    int dim = threadIdx.x;

    if(dim < proj_dim / 2){

        int i = dim % (head_dim / 2);

        int idx1 = blockIdx.x * proj_dim + dim * 2;
        int idx2 = idx1 + 1;

        float x1 = (float)mat[idx1];
        float x2 = (float)mat[idx2];

        float c = cosVals[blockIdx.x * (head_dim / 2) + i];
        float s = sinVals[blockIdx.x * (head_dim / 2) + i];

        mat[idx1] = (__nv_bfloat16)(x1 * c - x2 * s);
        mat[idx2] = (__nv_bfloat16)(x1 * s + x2 * c);
    }
}

void callRoPEKernel(__nv_bfloat16* mat, int input_token_size, int maxThreadCount, int num_heads, int head_dim){
    int proj_dim = num_heads * head_dim;

    // if(proj_dim / 2 > maxThreadCount){
    //     std::cerr<<"proj_dim exceed maxThreadCount in RoPE\n";
    //     return;
    // }

    // if(ropeCosVals == nullptr || ropeSeqLen != input_token_size || ropeHeadDim != head_dim){
    // }
    precomputeRoPEVals(input_token_size, head_dim);

    RoPEKernel<<<input_token_size, maxThreadCount>>>(mat, input_token_size, proj_dim, head_dim, ropeCosVals, ropeSinVals);
}


__global__ void scaling_CasualMasking_SoftMaxKernel(__nv_bfloat16* score, int input_token_size, int sz, float d){
    extern __shared__ float vals[];
    __shared__ float mx;
    int idx = threadIdx.x + blockIdx.x * input_token_size;
    /*
    This tree reduction calculate max value
    */
    if(threadIdx.x < input_token_size && threadIdx.x <= blockIdx.x){
        float x = (float)score[idx];
        x *= d;

        vals[threadIdx.x] = x;
        
    }
    else vals[threadIdx.x] = -INFINITY;
    #pragma unroll
    for(int stride = sz>>1; stride >= 64; stride >>= 1){
        if(threadIdx.x < stride){
            vals[threadIdx.x] = fmaxf(vals[threadIdx.x], vals[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if(threadIdx.x < 32){
        float local_mx;
        if(input_token_size > 32)local_mx = fmaxf(vals[threadIdx.x], vals[threadIdx.x + 32]);
        else local_mx = vals[threadIdx.x];

        #pragma unroll
        for(int offset = 16; offset > 0; offset >>= 1){
            local_mx = fmaxf(local_mx, __shfl_down_sync(0xffffffff, local_mx, offset));
        }
        if(threadIdx.x == 0){
            mx = local_mx;
        }
    }
    __syncthreads();

    /*
    This tree reduction calculate the sum of stable exp in vals[0];
    */
    float exp = 0.0f;
    if(threadIdx.x < input_token_size) exp = expf((float)(vals[threadIdx.x]) - mx);
    vals[threadIdx.x] = exp;
    #pragma unroll
    for(int stride = sz>>1; stride >= 64; stride >>= 1){
        if(threadIdx.x < stride){
            vals[threadIdx.x] += vals[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if(threadIdx.x < 32){
        float sum;
        if(input_token_size > 32)sum = vals[threadIdx.x] + vals[threadIdx.x + 32];
        else sum = vals[threadIdx.x];

        #pragma unroll
        for(int offset = 16; offset > 0; offset >>= 1){
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if(threadIdx.x == 0){
            vals[0] = sum;
        }
    }
    __syncthreads();

    if(threadIdx.x < input_token_size) score[idx] = (__nv_bfloat16)(exp / vals[0]);

}
/*
This single function do scaling by 1/sqrt(head_dim) + casual masking + softmax
WARNING dont let input_token_size be greater than maxThreadCount
*/
void callScaling_CasualMasking_SoftMaxKernel(__nv_bfloat16* score, int input_token_size, int maxThreadCount, int sz, float d){
    if(sz > maxThreadCount){
        std::cerr<<"Input token size exceed maxThreadCoutn in softmax\n";
        return;
    }
    scaling_CasualMasking_SoftMaxKernel<<<input_token_size, sz, sz * sizeof(float)>>>(score, input_token_size, sz, 1.0f/d);
}

