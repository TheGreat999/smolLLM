#pragma once

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <cfloat>

void callEmbeddingKernel(int* inputTokens, __nv_bfloat16* embeddedInputs, __nv_bfloat16* embedTokensWeight, int input_token_size, int MaxThreadCount);

void callRMSNormKernel(__nv_bfloat16* inputTokens, __nv_bfloat16* normalizedTokens, __nv_bfloat16* normWeights,int input_token_size, int MaxThreadCount);

void callresidualConnectionsKernel(__nv_bfloat16* output, __nv_bfloat16* input, int input_token_size, int MaxThreadCount);

void callmatMul(__nv_bfloat16* A, __nv_bfloat16* B, __nv_bfloat16* C, int m, int k, int n, bool ta, bool tb);

void callmatMul_batched(__nv_bfloat16* A, __nv_bfloat16* B, __nv_bfloat16* C, int m, int k, int n, bool ta, bool tb, int strideA, int strideB, int strideC, int batchCnt);

void callRoPEKernel(__nv_bfloat16* mat, int input_token_size, int maxThreadCount, int num_heads, int head_dim);

//WARNING dont let input_token_size be greater than maxThreadCount(1024)
void callScaling_CasualMasking_SoftMaxKernel(__nv_bfloat16* score, int input_token_size, int maxThreadCount, int sz, float d);

