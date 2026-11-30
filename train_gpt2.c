/*
This file trains the GPT-2 model.
This version is the clean, minimal, reference. As such:
- it runs on CPU.
- it does not make the code too complex; it is readable.
- it does not use any processor-specific instructions, intrinsics and such.
- it _does_ use a few OpenMP pragmas because this is a large speedup at very low cost
There will be other versions of this code that specialize it and make it fast.

LiteOrbit restyle: names follow the LiteOrbit CODING_NOTES (PicoGK conventions,
adapted for C). The math and the order of operations are unchanged from
karpathy/llm.c commit f1e2ace651495b74ae22d45d1723443fd00ecd3a. See NOTES.md.
*/

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <assert.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <unistd.h>
#ifdef OMP
#include <omp.h>
#endif
// our own utilities
// defines: fopenCheck, freadCheck, fcloseCheck, fseekCheck, mallocCheck
#include "llmc/utils.h"
// defines: tokenizer_init, tokenizer_decode, tokenizer_free
#include "llmc/tokenizer.h"
// defines: dataloader_init, dataloader_reset, dataloader_next_batch, dataloader_free
#include "llmc/dataloader.h"
// defines: manual_seed, normal_ (same as torch.manual_seed and torch.normal)
#include "llmc/rand.h"

// ----------------------------------------------------------------------------
// all the individual layers' forward and backward passes
// B = batch_size, T = sequence_length, C = channels, V = vocab_size

void Encoder_Forward(float* pfOut,
                     int* pnInp,
                     float* pfWte,
                     float* pfWpe,
                     int B,
                     int T,
                     int C)
{
    // out is (B,T,C). At each position (b,t), a C-dimensional vector summarizing token & position
    // inp is (B,T) of integers, holding the token ids at each (b,t) position
    // wte is (V,C) of token embeddings, short for "weight token embeddings"
    // wpe is (maxT,C) of position embeddings, short for "weight positional embedding"
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            // seek to the output position in out[b,t,:]
            float* pfOutBt = pfOut + b * T * C + t * C;
            // get the index of the token at inp[b, t]
            int nIx = pnInp[b * T + t];
            // seek to the position in wte corresponding to the token
            float* pfWteIx = pfWte + nIx * C;
            // seek to the position in wpe corresponding to the position
            float* pfWpeT = pfWpe + t * C;
            // add the two vectors and store the result in out[b,t,:]
            for (int i = 0; i < C; i++)
            {
                pfOutBt[i] = pfWteIx[i] + pfWpeT[i];
            }
        }
    }
}

void Encoder_Backward(float* pfDWte,
                      float* pfDWpe,
                      float* pfDOut,
                      int* pnInp,
                      int B,
                      int T,
                      int C)
{
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            float* pfDOutBt = pfDOut + b * T * C + t * C;
            int nIx = pnInp[b * T + t];
            float* pfDWteIx = pfDWte + nIx * C;
            float* pfDWpeT = pfDWpe + t * C;
            for (int i = 0; i < C; i++)
            {
                float fD = pfDOutBt[i];
                pfDWteIx[i] += fD;
                pfDWpeT[i] += fD;
            }
        }
    }
}

void LayerNorm_Forward(float* pfOut,
                       float* pfMean,
                       float* pfRstd,
                       float* pfInp,
                       float* pfWeight,
                       float* pfBias,
                       int B,
                       int T,
                       int C)
{
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float fEps = 1e-5f;
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            // seek to the input position inp[b,t,:]
            float* pfX = pfInp + b * T * C + t * C;
            // calculate the mean
            float fM = 0.0f;
            for (int i = 0; i < C; i++)
            {
                fM += pfX[i];
            }
            fM = fM / C;
            // calculate the variance (without any bias correction)
            float fV = 0.0f;
            for (int i = 0; i < C; i++)
            {
                float fXShift = pfX[i] - fM;
                fV += fXShift * fXShift;
            }
            fV = fV / C;
            // calculate the rstd (reciprocal standard deviation)
            float fS = 1.0f / sqrtf(fV + fEps);
            // seek to the output position in out[b,t,:]
            float* pfOutBt = pfOut + b * T * C + t * C;
            for (int i = 0; i < C; i++)
            {
                float fN = (fS * (pfX[i] - fM)); // normalize
                float fO = fN * pfWeight[i] + pfBias[i]; // scale and shift
                pfOutBt[i] = fO; // write
            }
            // cache the mean and rstd for the backward pass later
            pfMean[b * T + t] = fM;
            pfRstd[b * T + t] = fS;
        }
    }
}

void LayerNorm_Backward(float* pfDInp,
                        float* pfDWeight,
                        float* pfDBias,
                        float* pfDOut,
                        float* pfInp,
                        float* pfWeight,
                        float* pfMean,
                        float* pfRstd,
                        int B,
                        int T,
                        int C)
{
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            float* pfDOutBt = pfDOut + b * T * C + t * C;
            float* pfInpBt = pfInp + b * T * C + t * C;
            float* pfDInpBt = pfDInp + b * T * C + t * C;
            float fMeanBt = pfMean[b * T + t];
            float fRstdBt = pfRstd[b * T + t];

            // first: two reduce operations
            float fDNormMean = 0.0f;
            float fDNormNormMean = 0.0f;
            for (int i = 0; i < C; i++)
            {
                float fNormBti = (pfInpBt[i] - fMeanBt) * fRstdBt;
                float fDNormI = pfWeight[i] * pfDOutBt[i];
                fDNormMean += fDNormI;
                fDNormNormMean += fDNormI * fNormBti;
            }
            fDNormMean = fDNormMean / C;
            fDNormNormMean = fDNormNormMean / C;

            // now iterate again and accumulate all the gradients
            for (int i = 0; i < C; i++)
            {
                float fNormBti = (pfInpBt[i] - fMeanBt) * fRstdBt;
                float fDNormI = pfWeight[i] * pfDOutBt[i];
                // gradient contribution to bias
                pfDBias[i] += pfDOutBt[i];
                // gradient contribution to weight
                pfDWeight[i] += fNormBti * pfDOutBt[i];
                // gradient contribution to input
                float fDVal = 0.0f;
                fDVal += fDNormI; // term 1
                fDVal -= fDNormMean; // term 2
                fDVal -= fNormBti * fDNormNormMean; // term 3
                fDVal *= fRstdBt; // final scale
                pfDInpBt[i] += fDVal;
            }
        }
    }
}

void Matmul_ForwardNaive(float* pfOut,
                         const float* pfInp,
                         const float* pfWeight,
                         const float* pfBias,
                         int B,
                         int T,
                         int C,
                         int OC)
{
// the most naive implementation of matrix multiplication
// this serves as an algorithmic reference, and as a fallback for
// unfriendly input shapes inside Matmul_Forward(), below.
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            int bt = b * T + t;
            for (int o = 0; o < OC; o++)
            {
                float fVal = (pfBias != NULL) ? pfBias[o] : 0.0f;
                for (int i = 0; i < C; i++)
                {
                    fVal += pfInp[bt * C + i] * pfWeight[o * C + i];
                }
                pfOut[bt * OC + o] = fVal;
            }
        }
    }
}

void Matmul_Forward(float* pfOut,
                    const float* pfInp,
                    const float* pfWeight,
                    const float* pfBias,
                    int B,
                    int T,
                    int C,
                    int OC)
{
    // most of the running time is spent here and in Matmul_Backward
    // therefore, the implementation below is very mildly optimized
    // this function is otherwise identical to that of Matmul_ForwardNaive()
    // OC is short for "output channels"
    // inp is (B,T,C), weight is (OC, C), bias is (OC)
    // out will be (B,T,OC)

    // make sure the tiled loop will be correct or fallback to naive version
    const int nLoopUnroll = 8;
    if (B * T % nLoopUnroll != 0)
    {
        Matmul_ForwardNaive(pfOut, pfInp, pfWeight, pfBias, B, T, C, OC);
        return;
    }

// collapse the B and T loops into one and turn it into a strided loop.
// then we can tile the inner loop, and reuse the loaded weight nLoopUnroll many times
#pragma omp parallel for
    for (int obt = 0; obt < B * T; obt += nLoopUnroll)
    {
        for (int o = 0; o < OC; o++)
        {
            // we'll keep nLoopUnroll many results in registers
            float afResult[nLoopUnroll];
            // initialize the bias, if it exists
            for (int ibt = 0; ibt < nLoopUnroll; ibt++)
            {
                afResult[ibt] = (pfBias != NULL) ? pfBias[o] : 0.0f;
            }
            // inner loops. Because we do nLoopUnroll steps of inner bt, we can cache
            // the value of weight[i + o * C] and reuse it.
            // we compile with -Ofast, so the compiler will turn the inner loop into FMAs
            for (int i = 0; i < C; i++)
            {
                float fW = pfWeight[i + o * C];
                for (int ibt = 0; ibt < nLoopUnroll; ibt++)
                {
                    int bt = obt + ibt;
                    afResult[ibt] += pfInp[bt * C + i] * fW;
                }
            }
            // write back results to main memory
            for (int ibt = 0; ibt < nLoopUnroll; ibt++)
            {
                int bt = obt + ibt;
                pfOut[bt * OC + o] = afResult[ibt];
            }
        }
    }
}

void Matmul_Backward(float* pfDInp,
                     float* pfDWeight,
                     float* pfDBias,
                     const float* pfDOut,
                     const float* pfInp,
                     const float* pfWeight,
                     int B,
                     int T,
                     int C,
                     int OC)
{
// most of the running time is spent here and in Matmul_Forward
// this backward could be done in a single "round" of loops
// but that doesn't afford an efficient parallelization strategy

// backward into inp first, parallelize over B,T
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            const float* pfDOutBt = pfDOut + b * T * OC + t * OC;
            float* pfDInpBt = pfDInp + b * T * C + t * C;
            for (int o = 0; o < OC; o++)
            {
                const float* pfWRow = pfWeight + o * C;
                float fD = pfDOutBt[o];
                for (int i = 0; i < C; i++)
                {
                    pfDInpBt[i] += pfWRow[i] * fD;
                }
            }
        }
    }
// backward into weight/bias, parallelize over output channels OC
#pragma omp parallel for
    for (int o = 0; o < OC; o++)
    {
        for (int b = 0; b < B; b++)
        {
            for (int t = 0; t < T; t++)
            {
                const float* pfDOutBt = pfDOut + b * T * OC + t * OC;
                const float* pfInpBt = pfInp + b * T * C + t * C;
                float* pfDWRow = pfDWeight + o * C;
                float fD = pfDOutBt[o];
                if (pfDBias != NULL)
                {
                    pfDBias[o] += fD;
                }
                for (int i = 0; i < C; i++)
                {
                    pfDWRow[i] += pfInpBt[i] * fD;
                }
            }
        }
    }
}

void Attention_Forward(float* pfOut,
                       float* pfPreatt,
                       float* pfAtt,
                       float* pfInp,
                       int B,
                       int T,
                       int C,
                       int NH)
{
    // input is (B, T, 3C) holding the query, key, value (Q, K, V) vectors
    // preatt, att are (B, NH, T, T). NH = number of heads, T = sequence length
    // that holds the pre-attention and post-attention scores (used in backward)
    // output is (B, T, C)
    // attention is the only layer that mixes information across time
    // every other operation is applied at every (b,t) position independently
    // (and of course, no layer mixes information across batch)
    int C3 = C * 3;
    int hs = C / NH; // head size
    float fScale = 1.0 / sqrtf(hs);

#pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            for (int h = 0; h < NH; h++)
            {
                float* pfQueryT = pfInp + b * T * C3 + t * C3 + h * hs;
                float* pfPreattBth = pfPreatt + b * NH * T * T + h * T * T + t * T;
                float* pfAttBth = pfAtt + b * NH * T * T + h * T * T + t * T;

                // pass 1: calculate query dot key and maxval
                float fMaxVal = -10000.0f; // TODO something better
                for (int t2 = 0; t2 <= t; t2++)
                {
                    float* pfKeyT2 = pfInp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key

                    // (pfQueryT) dot (pfKeyT2)
                    float fVal = 0.0f;
                    for (int i = 0; i < hs; i++)
                    {
                        fVal += pfQueryT[i] * pfKeyT2[i];
                    }
                    fVal *= fScale;
                    if (fVal > fMaxVal)
                    {
                        fMaxVal = fVal;
                    }

                    pfPreattBth[t2] = fVal;
                }

                // pass 2: calculate the exp and keep track of sum
                // maxval is being calculated and subtracted only for numerical stability
                float fExpSum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++)
                {
                    float fExpV = expf(pfPreattBth[t2] - fMaxVal);
                    fExpSum += fExpV;
                    pfAttBth[t2] = fExpV;
                }
                float fExpSumInv = fExpSum == 0.0f ? 0.0f : 1.0f / fExpSum;

                // pass 3: normalize to get the softmax
                for (int t2 = 0; t2 < T; t2++)
                {
                    if (t2 <= t)
                    {
                        pfAttBth[t2] *= fExpSumInv;
                    }
                    else
                    {
                        // causal attention mask. not strictly necessary to set to zero here
                        // only doing this explicitly for debugging and checking to PyTorch
                        pfAttBth[t2] = 0.0f;
                    }
                }

                // pass 4: accumulate weighted values into the output of attention
                float* pfOutBth = pfOut + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++)
                {
                    pfOutBth[i] = 0.0f;
                }
                for (int t2 = 0; t2 <= t; t2++)
                {
                    float* pfValueT2 = pfInp + b * T * C3 + t2 * C3 + h * hs + C * 2; // +C*2 because it's value
                    float fAttBthT2 = pfAttBth[t2];
                    for (int i = 0; i < hs; i++)
                    {
                        pfOutBth[i] += fAttBthT2 * pfValueT2[i];
                    }
                }
            }
        }
    }
}

void Attention_Backward(float* pfDInp,
                        float* pfDPreatt,
                        float* pfDAtt,
                        float* pfDOut,
                        float* pfInp,
                        float* pfAtt,
                        int B,
                        int T,
                        int C,
                        int NH)
{
    // inp/dinp are (B, T, 3C) Q,K,V
    // att/datt/dpreatt are (B, NH, T, T)
    // dout is (B, T, C)
    int C3 = C * 3;
    int hs = C / NH; // head size
    float fScale = 1.f / sqrtf(hs);

    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            for (int h = 0; h < NH; h++)
            {
                float* pfAttBth = pfAtt + b * NH * T * T + h * T * T + t * T;
                float* pfDAttBth = pfDAtt + b * NH * T * T + h * T * T + t * T;
                float* pfDPreattBth = pfDPreatt + b * NH * T * T + h * T * T + t * T;
                float* pfDQueryT = pfDInp + b * T * C3 + t * C3 + h * hs;
                float* pfQueryT = pfInp + b * T * C3 + t * C3 + h * hs;

                // backward pass 4, through the value accumulation
                float* pfDOutBth = pfDOut + b * T * C + t * C + h * hs;
                for (int t2 = 0; t2 <= t; t2++)
                {
                    float* pfValueT2 = pfInp + b * T * C3 + t2 * C3 + h * hs + C * 2; // +C*2 because it's value
                    float* pfDValueT2 = pfDInp + b * T * C3 + t2 * C3 + h * hs + C * 2;
                    for (int i = 0; i < hs; i++)
                    {
                        // in the forward pass this was:
                        // pfOutBth[i] += pfAttBth[t2] * pfValueT2[i];
                        // so now we have:
                        pfDAttBth[t2] += pfValueT2[i] * pfDOutBth[i];
                        pfDValueT2[i] += pfAttBth[t2] * pfDOutBth[i];
                    }
                }

                // backward pass 2 & 3, the softmax
                // note that softmax (like e.g. tanh) doesn't need the input (preatt) to backward
                for (int t2 = 0; t2 <= t; t2++)
                {
                    for (int t3 = 0; t3 <= t; t3++)
                    {
                        float fIndicator = t2 == t3 ? 1.0f : 0.0f;
                        float fLocalDerivative = pfAttBth[t2] * (fIndicator - pfAttBth[t3]);
                        pfDPreattBth[t3] += fLocalDerivative * pfDAttBth[t2];
                    }
                }

                // backward pass 1, the query @ key matmul
                for (int t2 = 0; t2 <= t; t2++)
                {
                    float* pfKeyT2 = pfInp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key
                    float* pfDKeyT2 = pfDInp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key
                    for (int i = 0; i < hs; i++)
                    {
                        // in the forward pass this was:
                        // pfPreattBth[t2] += (pfQueryT[i] * pfKeyT2[i]) * scale;
                        // so now we have:
                        pfDQueryT[i] += pfKeyT2[i] * pfDPreattBth[t2] * fScale;
                        pfDKeyT2[i] += pfQueryT[i] * pfDPreattBth[t2] * fScale;
                    }
                }
            }
        }
    }
}

#define c_fGeluScalingFactor sqrtf(2.0f / M_PI)
void Gelu_Forward(float* pfOut,
                  float* pfInp,
                  int N)
{
    // (approximate) GeLU elementwise non-linearity in the MLP block of Transformer
    for (int i = 0; i < N; i++)
    {
        float fX = pfInp[i];
        float fCube = 0.044715f * fX * fX * fX;
        pfOut[i] = 0.5f * fX * (1.0f + tanhf(c_fGeluScalingFactor * (fX + fCube)));
    }
}

// we want to use -Ofast optimization, but sadly GeLU breaks, so disable this flag just for it (#168)
#pragma float_control(precise, on, push)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-finite-math-only")))
#endif
void Gelu_Backward(float* pfDInp,
                   float* pfInp,
                   float* pfDOut,
                   int N)
{
    for (int i = 0; i < N; i++)
    {
        float fX = pfInp[i];
        float fCube = 0.044715f * fX * fX * fX;
        float fTanhArg = c_fGeluScalingFactor * (fX + fCube);
        float fTanhOut = tanhf(fTanhArg);
        float fCoshfOut = coshf(fTanhArg);
        float fSechOut = 1.0f / (fCoshfOut * fCoshfOut);
        float fLocalGrad = 0.5f * (1.0f + fTanhOut) + fX * 0.5f * fSechOut * c_fGeluScalingFactor * (1.0f + 3.0f * 0.044715f * fX * fX);
        pfDInp[i] += fLocalGrad * pfDOut[i];
    }
}
#pragma float_control(pop)

void Residual_Forward(float* pfOut,
                      float* pfInp1,
                      float* pfInp2,
                      int N)
{
    for (int i = 0; i < N; i++)
    {
        pfOut[i] = pfInp1[i] + pfInp2[i];
    }
}

void Residual_Backward(float* pfDInp1,
                       float* pfDInp2,
                       float* pfDOut,
                       int N)
{
    for (int i = 0; i < N; i++)
    {
        pfDInp1[i] += pfDOut[i];
        pfDInp2[i] += pfDOut[i];
    }
}

void Softmax_Forward(float* pfProbs,
                     float* pfLogits,
                     int B,
                     int T,
                     int V,
                     int Vp)
{
// output: probs are (B,T,Vp) of the probabilities (sums to 1.0 in each b,t position)
// input: logits is (B,T,Vp) of the unnormalized log probabilities
// Vp is the padded vocab size (for efficiency), V is the "real" vocab size
// example: Vp is 50304 and V is 50257
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            // probs <- softmax(logits)
            float* pfLogitsBt = pfLogits + b * T * Vp + t * Vp;
            float* pfProbsBt = pfProbs + b * T * Vp + t * Vp;

            // maxval is only calculated and subtracted for numerical stability
            float fMaxVal = -10000.0f; // TODO something better
            for (int i = 0; i < V; i++)
            {
                if (pfLogitsBt[i] > fMaxVal)
                {
                    fMaxVal = pfLogitsBt[i];
                }
            }
            float fSum = 0.0f;
            for (int i = 0; i < V; i++)
            {
                pfProbsBt[i] = expf(pfLogitsBt[i] - fMaxVal);
                fSum += pfProbsBt[i];
            }
            // note we only loop to V, leaving the padded dimensions
            for (int i = 0; i < V; i++)
            {
                pfProbsBt[i] /= fSum;
            }
            // for extra super safety we may wish to include this too,
            // forcing the probabilities here to be zero, but it shouldn't matter
            for (int i = V; i < Vp; i++)
            {
                pfProbsBt[i] = 0.0f;
            }
        }
    }
}

void CrossEntropy_Forward(float* pfLosses,
                          float* pfProbs,
                          int* pnTargets,
                          int B,
                          int T,
                          int Vp)
{
    // output: losses is (B,T) of the individual losses at each position
    // input: probs are (B,T,Vp) of the probabilities
    // input: targets is (B,T) of integers giving the correct index in logits
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            // loss = -log(probs[target])
            float* pfProbsBt = pfProbs + b * T * Vp + t * Vp;
            int nIx = pnTargets[b * T + t];
            pfLosses[b * T + t] = -logf(pfProbsBt[nIx]);
        }
    }
}

void CrossEntropySoftmax_Backward(float* pfDLogits,
                                  float* pfDLosses,
                                  float* pfProbs,
                                  int* pnTargets,
                                  int B,
                                  int T,
                                  int V,
                                  int Vp)
{
    // backwards through both softmax and crossentropy
    for (int b = 0; b < B; b++)
    {
        for (int t = 0; t < T; t++)
        {
            float* pfDLogitsBt = pfDLogits + b * T * Vp + t * Vp;
            float* pfProbsBt = pfProbs + b * T * Vp + t * Vp;
            float fDLoss = pfDLosses[b * T + t];
            int nIx = pnTargets[b * T + t];
            // note we only loop to V, leaving the padded dimensions
            // of dlogits untouched, so gradient there stays at zero
            for (int i = 0; i < V; i++)
            {
                float fP = pfProbsBt[i];
                float fIndicator = i == nIx ? 1.0f : 0.0f;
                pfDLogitsBt[i] += (fP - fIndicator) * fDLoss;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPT-2 model definition

typedef struct
{
    int m_nMaxSeqLen; // max sequence length, e.g. 1024
    int m_nVocabSize; // vocab size, e.g. 50257
    int m_nPaddedVocabSize; // padded to e.g. %128==0, 50304
    int m_nNumLayers; // number of layers, e.g. 12
    int m_nNumHeads; // number of heads in attention, e.g. 12
    int m_nChannels; // number of channels, e.g. 768
} GPT2_Config;

// the parameters of the model
#define c_nNumParameterTensors 16
typedef struct
{
    float* m_pfWte; // (V, C)
    float* m_pfWpe; // (maxT, C)
    float* m_pfLn1w; // (L, C)
    float* m_pfLn1b; // (L, C)
    float* m_pfQkvw; // (L, 3*C, C)
    float* m_pfQkvb; // (L, 3*C)
    float* m_pfAttprojw; // (L, C, C)
    float* m_pfAttprojb; // (L, C)
    float* m_pfLn2w; // (L, C)
    float* m_pfLn2b; // (L, C)
    float* m_pfFcw; // (L, 4*C, C)
    float* m_pfFcb; // (L, 4*C)
    float* m_pfFcprojw; // (L, C, 4*C)
    float* m_pfFcprojb; // (L, C)
    float* m_pfLnfw; // (C)
    float* m_pfLnfb; // (C)
} GPT2_ParameterTensors;

void GPT2_FillInParameterSizes(size_t* pnParamSizes, GPT2_Config oConfig)
{
    size_t Vp = oConfig.m_nPaddedVocabSize;
    size_t C = oConfig.m_nChannels;
    size_t maxT = oConfig.m_nMaxSeqLen;
    size_t L = oConfig.m_nNumLayers;
    pnParamSizes[0] = Vp * C; // wte
    pnParamSizes[1] = maxT * C; // wpe
    pnParamSizes[2] = L * C; // ln1w
    pnParamSizes[3] = L * C; // ln1b
    pnParamSizes[4] = L * (3 * C) * C; // qkvw
    pnParamSizes[5] = L * (3 * C); // qkvb
    pnParamSizes[6] = L * C * C; // attprojw
    pnParamSizes[7] = L * C; // attprojb
    pnParamSizes[8] = L * C; // ln2w
    pnParamSizes[9] = L * C; // ln2b
    pnParamSizes[10] = L * (4 * C) * C; // fcw
    pnParamSizes[11] = L * (4 * C); // fcb
    pnParamSizes[12] = L * C * (4 * C); // fcprojw
    pnParamSizes[13] = L * C; // fcprojb
    pnParamSizes[14] = C; // lnfw
    pnParamSizes[15] = C; // lnfb
}

// allocate memory for the parameters and point the individual tensors to the right places
float* GPT2_pfMallocAndPointParameters(GPT2_ParameterTensors* poParams, size_t* pnParamSizes)
{
    size_t nNumParameters = 0;
    for (size_t i = 0; i < c_nNumParameterTensors; i++)
    {
        nNumParameters += pnParamSizes[i];
    }
    // malloc all parameters all at once
    float* pfParamsMemory = (float*)mallocCheck(nNumParameters * sizeof(float));
    // assign all the tensors
    float** appfPtrs[] = {
        &poParams->m_pfWte, &poParams->m_pfWpe, &poParams->m_pfLn1w, &poParams->m_pfLn1b, &poParams->m_pfQkvw, &poParams->m_pfQkvb,
        &poParams->m_pfAttprojw, &poParams->m_pfAttprojb, &poParams->m_pfLn2w, &poParams->m_pfLn2b, &poParams->m_pfFcw, &poParams->m_pfFcb,
        &poParams->m_pfFcprojw, &poParams->m_pfFcprojb, &poParams->m_pfLnfw, &poParams->m_pfLnfb};
    float* pfParamsMemoryIterator = pfParamsMemory;
    for (size_t i = 0; i < c_nNumParameterTensors; i++)
    {
        *(appfPtrs[i]) = pfParamsMemoryIterator;
        pfParamsMemoryIterator += pnParamSizes[i];
    }
    return pfParamsMemory;
}

#define c_nNumActivationTensors 23
typedef struct
{
    float* m_pfEncoded; // (B, T, C)
    float* m_pfLn1; // (L, B, T, C)
    float* m_pfLn1Mean; // (L, B, T)
    float* m_pfLn1Rstd; // (L, B, T)
    float* m_pfQkv; // (L, B, T, 3*C)
    float* m_pfAtty; // (L, B, T, C)
    float* m_pfPreatt; // (L, B, NH, T, T)
    float* m_pfAtt; // (L, B, NH, T, T)
    float* m_pfAttproj; // (L, B, T, C)
    float* m_pfResidual2; // (L, B, T, C)
    float* m_pfLn2; // (L, B, T, C)
    float* m_pfLn2Mean; // (L, B, T)
    float* m_pfLn2Rstd; // (L, B, T)
    float* m_pfFch; // (L, B, T, 4*C)
    float* m_pfFchGelu; // (L, B, T, 4*C)
    float* m_pfFcproj; // (L, B, T, C)
    float* m_pfResidual3; // (L, B, T, C)
    float* m_pfLnf; // (B, T, C)
    float* m_pfLnfMean; // (B, T)
    float* m_pfLnfRstd; // (B, T)
    float* m_pfLogits; // (B, T, V)
    float* m_pfProbs; // (B, T, V)
    float* m_pfLosses; // (B, T)
} GPT2_ActivationTensors;

void GPT2_FillInActivationSizes(size_t* pnActSizes,
                                GPT2_Config oConfig,
                                int B,
                                int T)
{
    size_t C = oConfig.m_nChannels;
    size_t NH = oConfig.m_nNumHeads;
    size_t L = oConfig.m_nNumLayers;
    size_t Vp = oConfig.m_nPaddedVocabSize;
    pnActSizes[0] = B * T * C; // encoded
    pnActSizes[1] = L * B * T * C; // ln1
    pnActSizes[2] = L * B * T; // ln1_mean
    pnActSizes[3] = L * B * T; // ln1_rstd
    pnActSizes[4] = L * B * T * 3 * C; // qkv
    pnActSizes[5] = L * B * T * C; // atty
    pnActSizes[6] = L * B * NH * T * T; // preatt
    pnActSizes[7] = L * B * NH * T * T; // att
    pnActSizes[8] = L * B * T * C; // attproj
    pnActSizes[9] = L * B * T * C; // residual2
    pnActSizes[10] = L * B * T * C; // ln2
    pnActSizes[11] = L * B * T; // ln2_mean
    pnActSizes[12] = L * B * T; // ln2_rstd
    pnActSizes[13] = L * B * T * 4 * C; // fch
    pnActSizes[14] = L * B * T * 4 * C; // fch_gelu
    pnActSizes[15] = L * B * T * C; // fcproj
    pnActSizes[16] = L * B * T * C; // residual3
    pnActSizes[17] = B * T * C; // lnf
    pnActSizes[18] = B * T; // lnf_mean
    pnActSizes[19] = B * T; // lnf_rstd
    pnActSizes[20] = B * T * Vp; // logits
    pnActSizes[21] = B * T * Vp; // probs
    pnActSizes[22] = B * T; // losses
}

float* GPT2_pfMallocAndPointActivations(GPT2_ActivationTensors* poActs, size_t* pnActSizes)
{
    size_t nNumActivations = 0;
    for (size_t i = 0; i < c_nNumActivationTensors; i++)
    {
        nNumActivations += pnActSizes[i];
    }
    float* pfActsMemory = (float*)mallocCheck(nNumActivations * sizeof(float));
    float** appfPtrs[] = {
        &poActs->m_pfEncoded, &poActs->m_pfLn1, &poActs->m_pfLn1Mean, &poActs->m_pfLn1Rstd, &poActs->m_pfQkv, &poActs->m_pfAtty,
        &poActs->m_pfPreatt, &poActs->m_pfAtt, &poActs->m_pfAttproj, &poActs->m_pfResidual2, &poActs->m_pfLn2, &poActs->m_pfLn2Mean,
        &poActs->m_pfLn2Rstd, &poActs->m_pfFch, &poActs->m_pfFchGelu, &poActs->m_pfFcproj, &poActs->m_pfResidual3, &poActs->m_pfLnf,
        &poActs->m_pfLnfMean, &poActs->m_pfLnfRstd, &poActs->m_pfLogits, &poActs->m_pfProbs, &poActs->m_pfLosses};
    float* pfActsMemoryIterator = pfActsMemory;
    for (size_t i = 0; i < c_nNumActivationTensors; i++)
    {
        *(appfPtrs[i]) = pfActsMemoryIterator;
        pfActsMemoryIterator += pnActSizes[i];
    }
    return pfActsMemory;
}

typedef struct
{
    GPT2_Config m_oConfig;
    // the weights (parameters) of the model, and their sizes
    GPT2_ParameterTensors m_oParams;
    size_t m_anParamSizes[c_nNumParameterTensors];
    float* m_pfParamsMemory;
    size_t m_nNumParameters;
    // gradients of the weights
    GPT2_ParameterTensors m_oGrads;
    float* m_pfGradsMemory;
    // buffers for the AdamW optimizer
    float* m_pfMMemory;
    float* m_pfVMemory;
    // the activations of the model, and their sizes
    GPT2_ActivationTensors m_oActs;
    size_t m_anActSizes[c_nNumActivationTensors];
    float* m_pfActsMemory;
    size_t m_nNumActivations;
    // gradients of the activations
    GPT2_ActivationTensors m_oGradsActs;
    float* m_pfGradsActsMemory;
    // other run state configuration
    int m_nBatchSize; // the batch size (B) of current forward pass
    int m_nSeqLen; // the sequence length (T) of current forward pass
    int* m_pnInputs; // the input tokens for the current forward pass
    int* m_pnTargets; // the target tokens for the current forward pass
    float m_fMeanLoss; // after a forward pass with targets, will be populated with the mean loss
} GPT2;

void GPT2_BuildFromCheckpoint(GPT2* poModel, const char* strCheckpointPath)
{

    // read in model from a checkpoint file
    FILE* poModelFile = fopenCheck(strCheckpointPath, "rb");
    int anModelHeader[256];
    freadCheck(anModelHeader, sizeof(int), 256, poModelFile);
    if (anModelHeader[0] != 20240326)
    {
        printf("Bad magic model file\n");
        exit(1);
    }
    if (anModelHeader[1] != 3)
    {
        printf("Bad version in model file\n");
        printf("---> HINT: try to re-run `python train_gpt2.py`\n");
        exit(1);
    }

    // read in hyperparameters
    size_t maxT, V, Vp, L, NH, C; // size_t to prevent int overflow
    poModel->m_oConfig.m_nMaxSeqLen = maxT = anModelHeader[2];
    poModel->m_oConfig.m_nVocabSize = V = anModelHeader[3];
    poModel->m_oConfig.m_nNumLayers = L = anModelHeader[4];
    poModel->m_oConfig.m_nNumHeads = NH = anModelHeader[5];
    poModel->m_oConfig.m_nChannels = C = anModelHeader[6];
    poModel->m_oConfig.m_nPaddedVocabSize = Vp = anModelHeader[7];
    printf("[GPT-2]\n");
    printf("max_seq_len: %zu\n", maxT);
    printf("vocab_size: %zu\n", V);
    printf("padded_vocab_size: %zu\n", Vp);
    printf("num_layers: %zu\n", L);
    printf("num_heads: %zu\n", NH);
    printf("channels: %zu\n", C);

    // allocate space for all the parameters and read them in
    GPT2_FillInParameterSizes(poModel->m_anParamSizes, poModel->m_oConfig);

    // count the number of parameters
    size_t nNumParameters = 0;
    for (size_t i = 0; i < c_nNumParameterTensors; i++)
    {
        nNumParameters += poModel->m_anParamSizes[i];
    }
    printf("num_parameters: %zu\n", nNumParameters);
    poModel->m_nNumParameters = nNumParameters;

    // read in all the parameters from file
    poModel->m_pfParamsMemory = GPT2_pfMallocAndPointParameters(&poModel->m_oParams, poModel->m_anParamSizes);
    freadCheck(poModel->m_pfParamsMemory, sizeof(float), nNumParameters, poModelFile);
    fcloseCheck(poModelFile);

    // other inits
    poModel->m_pfActsMemory = NULL;
    poModel->m_pfGradsMemory = NULL;
    poModel->m_pfMMemory = NULL;
    poModel->m_pfVMemory = NULL;
    poModel->m_pfGradsActsMemory = NULL;
    poModel->m_pnInputs = NULL;
    poModel->m_pnTargets = NULL;
    poModel->m_nBatchSize = 0;
    poModel->m_nSeqLen = 0;
    poModel->m_fMeanLoss = -1.0f; // -1.0f will designate no loss
}

// write a freshly (randomly) initialized GPT-2 model with nLayers layers and nChannels channels
// (12 and 768 give GPT-2 124M) to a checkpoint file,
// in the same v3 format that GPT2_BuildFromCheckpoint() reads and train_gpt2.py writes.
// the init follows gpt_build_from_descriptor() in train_gpt2.cu (GPT-2 / PyTorch schema):
// weights ~N(0, 0.02), biases 0, layernorm weights 1, and the two projections back into
// the residual stream (attprojw, fcprojw) ~N(0, 0.02/sqrt(2*L)). seed 42, same draw order.
void GPT2_CreateFreshCheckpoint(const char* strCheckpointPath,
                                int nLayers,
                                int nChannels)
{
    // GPT-2 hyperparameters. head size is fixed at 64 like GPT-2, so heads = channels / 64
    if (nLayers <= 0 || nChannels <= 0 || nChannels % 64 != 0)
    {
        printf("Error: layers must be > 0 and channels must be > 0 and divisible by 64 (got layers=%d, channels=%d)\n", nLayers, nChannels);
        exit(1);
    }
    GPT2_Config oConfig;
    oConfig.m_nMaxSeqLen = 1024;
    oConfig.m_nVocabSize = 50257;
    oConfig.m_nPaddedVocabSize = 50304; // padded to a multiple of 128, same as gpt2_124M.bin
    oConfig.m_nNumLayers = nLayers;
    oConfig.m_nNumHeads = nChannels / 64;
    oConfig.m_nChannels = nChannels;

    // sizes of all the parameter tensors, in the order they are stored in the file
    size_t anParamSizes[c_nNumParameterTensors];
    GPT2_FillInParameterSizes(anParamSizes, oConfig);
    size_t nNumParameters = 0;
    for (size_t i = 0; i < c_nNumParameterTensors; i++)
    {
        nNumParameters += anParamSizes[i];
    }
    printf("Fresh model: layers=%d channels=%d heads=%d num_parameters=%zu\n",
           oConfig.m_nNumLayers, oConfig.m_nChannels, oConfig.m_nNumHeads, nNumParameters);

    // all parameters start at zero (this covers the biases and the padded rows of wte)
    float* pfParamsMemory = (float*)mallocCheck(nNumParameters * sizeof(float));
    memset(pfParamsMemory, 0, nNumParameters * sizeof(float));

    mt19937_state oInitRng;
    manual_seed(&oInitRng, 42);
    float fResidualScale = 1.0f / sqrtf(2.0f * oConfig.m_nNumLayers);
    // init the tensors in exactly the order PyTorch does (layer by layer), like train_gpt2.cu
    size_t L = oConfig.m_nNumLayers;
    size_t nOffset = 0;
    for (size_t l = 0; l < L; l++)
    {
        nOffset = 0;
        for (int i = 0; i < c_nNumParameterTensors; i++)
        {
            // the layernorm weights (ln1w, ln2w, lnfw) are all initialized to 1, once
            if (l == 0 && (i == 2 || i == 8 || i == 14))
            {
                for (size_t j = 0; j < anParamSizes[i]; j++)
                {
                    pfParamsMemory[nOffset + j] = 1.0f;
                }
            }
            // weight tensors: wte and wpe once, then qkvw, attprojw, fcw, fcprojw for layer l
            if ((l == 0 && (i == 0 || i == 1)) || i == 4 || i == 6 || i == 10 || i == 12)
            {
                size_t nCount = anParamSizes[i];
                size_t nLayerOffset = 0;
                if (i == 0)
                {
                    // wte: only init the V real rows, the padded rows up to Vp stay zero
                    nCount = oConfig.m_nVocabSize * oConfig.m_nChannels;
                }
                if (i == 4 || i == 6 || i == 10 || i == 12)
                {
                    // per-layer weight tensor, we only init the slice for layer l
                    assert(nCount % L == 0);
                    nCount = nCount / L;
                    nLayerOffset = l * nCount;
                }
                // in GPT-2, the projections back into the residual stream are scaled by 1/sqrt(2*L)
                float fScale = (i == 6 || i == 12) ? 0.02f * fResidualScale : 0.02f;
                normal_(pfParamsMemory + nOffset + nLayerOffset, nCount, 0.0f, fScale, &oInitRng);
            }
            nOffset += anParamSizes[i];
        }
    }

    // write the header (256 ints) and then all the parameters as float32
    printf("Writing fresh model to %s\n", strCheckpointPath);
    FILE* poModelFile = fopenCheck(strCheckpointPath, "wb");
    int anModelHeader[256];
    memset(anModelHeader, 0, sizeof(anModelHeader));
    anModelHeader[0] = 20240326; // magic number
    anModelHeader[1] = 3;        // version 3 = float32 weights, padded vocab
    anModelHeader[2] = oConfig.m_nMaxSeqLen;
    anModelHeader[3] = oConfig.m_nVocabSize;
    anModelHeader[4] = oConfig.m_nNumLayers;
    anModelHeader[5] = oConfig.m_nNumHeads;
    anModelHeader[6] = oConfig.m_nChannels;
    anModelHeader[7] = oConfig.m_nPaddedVocabSize;
    fwriteCheck(anModelHeader, sizeof(int), 256, poModelFile);
    fwriteCheck(pfParamsMemory, sizeof(float), nNumParameters, poModelFile);
    fcloseCheck(poModelFile);
    free(pfParamsMemory);
}

void GPT2_Forward(GPT2* poModel,
                  int* pnInputs,
                  int* pnTargets,
                  size_t B,
                  size_t T)
{
    // targets are optional and could be NULL

    // ensure the model was initialized or error out
    if (poModel->m_pfParamsMemory == NULL)
    {
        printf("Error: model was not initialized properly.\n");
        exit(1);
    }

    // convenience parameters (size_t to help prevent int overflow)
    size_t V = poModel->m_oConfig.m_nVocabSize;
    size_t Vp = poModel->m_oConfig.m_nPaddedVocabSize;
    size_t L = poModel->m_oConfig.m_nNumLayers;
    size_t NH = poModel->m_oConfig.m_nNumHeads;
    size_t C = poModel->m_oConfig.m_nChannels;

    // validate inputs, all indices must be in the range [0, V)
    for (int i = 0; i < B * T; i++)
    {
        assert(0 <= pnInputs[i] && pnInputs[i] < V);
        if (pnTargets != NULL)
        {
            assert(0 <= pnTargets[i] && pnTargets[i] < V);
        }
    }

    // allocate space for all the activations if needed (done here, lazily)
    if (poModel->m_pfActsMemory == NULL)
    {
        // record the current B,T as well
        poModel->m_nBatchSize = B;
        poModel->m_nSeqLen = T;
        // and now allocate the space
        GPT2_FillInActivationSizes(poModel->m_anActSizes, poModel->m_oConfig, B, T);
        size_t nNumActivations = 0;
        for (size_t i = 0; i < c_nNumActivationTensors; i++)
        {
            nNumActivations += poModel->m_anActSizes[i];
        }
        printf("num_activations: %zu\n", nNumActivations);
        poModel->m_nNumActivations = nNumActivations;
        poModel->m_pfActsMemory = GPT2_pfMallocAndPointActivations(&poModel->m_oActs, poModel->m_anActSizes);
        // also create memory for caching inputs and targets
        poModel->m_pnInputs = (int*)mallocCheck(B * T * sizeof(int));
        poModel->m_pnTargets = (int*)mallocCheck(B * T * sizeof(int)); // might be unused if we never have targets but it's small
    }
    else
    {
        // validate B,T is consistent with how we've allocated the memory before
        // in principle we could get more clever here in the future, for now this is safest
        if (B != poModel->m_nBatchSize || T != poModel->m_nSeqLen)
        {
            printf("Model: B=%d T=%d, Desired: B=%d T=%d\n", poModel->m_nBatchSize, poModel->m_nSeqLen, (int)B, (int)T);
            exit(EXIT_FAILURE);
        }
    }

    // cache the inputs/targets
    memcpy(poModel->m_pnInputs, pnInputs, B * T * sizeof(int));
    if (pnTargets != NULL)
    {
        memcpy(poModel->m_pnTargets, pnTargets, B * T * sizeof(int));
    }

    // forward pass
    GPT2_ParameterTensors oParams = poModel->m_oParams; // for brevity
    GPT2_ActivationTensors oActs = poModel->m_oActs;
    float* pfResidual;
    Encoder_Forward(oActs.m_pfEncoded, pnInputs, oParams.m_pfWte, oParams.m_pfWpe, B, T, C); // encoding goes into residual[0]
    for (int l = 0; l < L; l++)
    {

        pfResidual = l == 0 ? oActs.m_pfEncoded : oActs.m_pfResidual3 + (l - 1) * B * T * C;

        // get the pointers of the weights for this layer
        float* pfLn1w = oParams.m_pfLn1w + l * C;
        float* pfLn1b = oParams.m_pfLn1b + l * C;
        float* pfQkvw = oParams.m_pfQkvw + l * 3 * C * C;
        float* pfQkvb = oParams.m_pfQkvb + l * 3 * C;
        float* pfAttprojw = oParams.m_pfAttprojw + l * C * C;
        float* pfAttprojb = oParams.m_pfAttprojb + l * C;
        float* pfLn2w = oParams.m_pfLn2w + l * C;
        float* pfLn2b = oParams.m_pfLn2b + l * C;
        float* pfFcw = oParams.m_pfFcw + l * 4 * C * C;
        float* pfFcb = oParams.m_pfFcb + l * 4 * C;
        float* pfFcprojw = oParams.m_pfFcprojw + l * C * 4 * C;
        float* pfFcprojb = oParams.m_pfFcprojb + l * C;

        // get the pointers of the activations for this layer
        float* pfLn1 = oActs.m_pfLn1 + l * B * T * C;
        float* pfLn1Mean = oActs.m_pfLn1Mean + l * B * T;
        float* pfLn1Rstd = oActs.m_pfLn1Rstd + l * B * T;
        float* pfQkv = oActs.m_pfQkv + l * B * T * 3 * C;
        float* pfAtty = oActs.m_pfAtty + l * B * T * C;
        float* pfPreatt = oActs.m_pfPreatt + l * B * NH * T * T;
        float* pfAtt = oActs.m_pfAtt + l * B * NH * T * T;
        float* pfAttproj = oActs.m_pfAttproj + l * B * T * C;
        float* pfResidual2 = oActs.m_pfResidual2 + l * B * T * C;
        float* pfLn2 = oActs.m_pfLn2 + l * B * T * C;
        float* pfLn2Mean = oActs.m_pfLn2Mean + l * B * T;
        float* pfLn2Rstd = oActs.m_pfLn2Rstd + l * B * T;
        float* pfFch = oActs.m_pfFch + l * B * T * 4 * C;
        float* pfFchGelu = oActs.m_pfFchGelu + l * B * T * 4 * C;
        float* pfFcproj = oActs.m_pfFcproj + l * B * T * C;
        float* pfResidual3 = oActs.m_pfResidual3 + l * B * T * C;

        // now do the forward pass
        LayerNorm_Forward(pfLn1, pfLn1Mean, pfLn1Rstd, pfResidual, pfLn1w, pfLn1b, B, T, C);
        Matmul_Forward(pfQkv, pfLn1, pfQkvw, pfQkvb, B, T, C, 3 * C);
        Attention_Forward(pfAtty, pfPreatt, pfAtt, pfQkv, B, T, C, NH);
        Matmul_Forward(pfAttproj, pfAtty, pfAttprojw, pfAttprojb, B, T, C, C);
        Residual_Forward(pfResidual2, pfResidual, pfAttproj, B * T * C);
        LayerNorm_Forward(pfLn2, pfLn2Mean, pfLn2Rstd, pfResidual2, pfLn2w, pfLn2b, B, T, C);
        Matmul_Forward(pfFch, pfLn2, pfFcw, pfFcb, B, T, C, 4 * C);
        Gelu_Forward(pfFchGelu, pfFch, B * T * 4 * C);
        Matmul_Forward(pfFcproj, pfFchGelu, pfFcprojw, pfFcprojb, B, T, 4 * C, C);
        Residual_Forward(pfResidual3, pfResidual2, pfFcproj, B * T * C);
    }
    pfResidual = oActs.m_pfResidual3 + (L - 1) * B * T * C; // last residual is in residual3
    LayerNorm_Forward(oActs.m_pfLnf, oActs.m_pfLnfMean, oActs.m_pfLnfRstd, pfResidual, oParams.m_pfLnfw, oParams.m_pfLnfb, B, T, C);
    Matmul_Forward(oActs.m_pfLogits, oActs.m_pfLnf, oParams.m_pfWte, NULL, B, T, C, Vp);
    Softmax_Forward(oActs.m_pfProbs, oActs.m_pfLogits, B, T, V, Vp);

    // also forward the cross-entropy loss function if we have the targets
    if (pnTargets != NULL)
    {
        CrossEntropy_Forward(poModel->m_oActs.m_pfLosses, poModel->m_oActs.m_pfProbs, pnTargets, B, T, Vp);
        // for convenience also evaluate the mean loss
        float fMeanLoss = 0.0f;
        for (int i = 0; i < B * T; i++)
        {
            fMeanLoss += poModel->m_oActs.m_pfLosses[i];
        }
        fMeanLoss /= B * T;
        poModel->m_fMeanLoss = fMeanLoss;
    }
    else
    {
        // if we don't have targets, we don't have a loss
        poModel->m_fMeanLoss = -1.0f;
    }
}

void GPT2_ZeroGrad(GPT2* poModel)
{
    if (poModel->m_pfGradsMemory != NULL)
    {
        memset(poModel->m_pfGradsMemory, 0, poModel->m_nNumParameters * sizeof(float));
    }
    if (poModel->m_pfGradsActsMemory != NULL)
    {
        memset(poModel->m_pfGradsActsMemory, 0, poModel->m_nNumActivations * sizeof(float));
    }
}

void GPT2_Backward(GPT2* poModel)
{

    // double check we forwarded previously, with targets
    if (poModel->m_fMeanLoss == -1.0f)
    {
        printf("Error: must forward with targets before backward\n");
        exit(1);
    }

    // lazily allocate the memory for gradients of the weights and activations, if needed
    if (poModel->m_pfGradsMemory == NULL)
    {
        poModel->m_pfGradsMemory = GPT2_pfMallocAndPointParameters(&poModel->m_oGrads, poModel->m_anParamSizes);
        poModel->m_pfGradsActsMemory = GPT2_pfMallocAndPointActivations(&poModel->m_oGradsActs, poModel->m_anActSizes);
        GPT2_ZeroGrad(poModel);
    }

    // convenience shortcuts (and size_t to help prevent int overflow)
    size_t B = poModel->m_nBatchSize;
    size_t T = poModel->m_nSeqLen;
    size_t V = poModel->m_oConfig.m_nVocabSize;
    size_t Vp = poModel->m_oConfig.m_nPaddedVocabSize;
    size_t L = poModel->m_oConfig.m_nNumLayers;
    size_t NH = poModel->m_oConfig.m_nNumHeads;
    size_t C = poModel->m_oConfig.m_nChannels;

    // backward pass: go in the reverse order of the forward pass, and call backward() functions
    GPT2_ParameterTensors oParams = poModel->m_oParams; // for brevity
    GPT2_ParameterTensors oGrads = poModel->m_oGrads;
    GPT2_ActivationTensors oActs = poModel->m_oActs;
    GPT2_ActivationTensors oGradsActs = poModel->m_oGradsActs;

    // we kick off the chain rule by filling in dlosses with 1.0f/(B*T)
    // technically this is a small, inline backward() pass of calculating
    // total, final loss as the mean over all losses over all (B,T) positions in the batch
    float fDLossMean = 1.0f / (B * T);
    for (int i = 0; i < B * T; i++)
    {
        oGradsActs.m_pfLosses[i] = fDLossMean;
    }

    CrossEntropySoftmax_Backward(oGradsActs.m_pfLogits, oGradsActs.m_pfLosses, oActs.m_pfProbs, poModel->m_pnTargets, B, T, V, Vp);
    Matmul_Backward(oGradsActs.m_pfLnf, oGrads.m_pfWte, NULL, oGradsActs.m_pfLogits, oActs.m_pfLnf, oParams.m_pfWte, B, T, C, Vp);
    float* pfResidual = oActs.m_pfResidual3 + (L - 1) * B * T * C; // last layer's residual
    float* pfDResidual = oGradsActs.m_pfResidual3 + (L - 1) * B * T * C; // write to last layer's residual
    LayerNorm_Backward(pfDResidual, oGrads.m_pfLnfw, oGrads.m_pfLnfb, oGradsActs.m_pfLnf, pfResidual, oParams.m_pfLnfw, oActs.m_pfLnfMean, oActs.m_pfLnfRstd, B, T, C);

    for (int l = L - 1; l >= 0; l--)
    {

        pfResidual = l == 0 ? oActs.m_pfEncoded : oActs.m_pfResidual3 + (l - 1) * B * T * C;
        pfDResidual = l == 0 ? oGradsActs.m_pfEncoded : oGradsActs.m_pfResidual3 + (l - 1) * B * T * C;

        // get the pointers of the weights for this layer
        float* pfLn1w = oParams.m_pfLn1w + l * C;
        float* pfQkvw = oParams.m_pfQkvw + l * 3 * C * C;
        float* pfAttprojw = oParams.m_pfAttprojw + l * C * C;
        float* pfLn2w = oParams.m_pfLn2w + l * C;
        float* pfFcw = oParams.m_pfFcw + l * 4 * C * C;
        float* pfFcprojw = oParams.m_pfFcprojw + l * C * 4 * C;
        // get the pointers of the gradients of the weights for this layer
        float* pfDLn1w = oGrads.m_pfLn1w + l * C;
        float* pfDLn1b = oGrads.m_pfLn1b + l * C;
        float* pfDQkvw = oGrads.m_pfQkvw + l * 3 * C * C;
        float* pfDQkvb = oGrads.m_pfQkvb + l * 3 * C;
        float* pfDAttprojw = oGrads.m_pfAttprojw + l * C * C;
        float* pfDAttprojb = oGrads.m_pfAttprojb + l * C;
        float* pfDLn2w = oGrads.m_pfLn2w + l * C;
        float* pfDLn2b = oGrads.m_pfLn2b + l * C;
        float* pfDFcw = oGrads.m_pfFcw + l * 4 * C * C;
        float* pfDFcb = oGrads.m_pfFcb + l * 4 * C;
        float* pfDFcprojw = oGrads.m_pfFcprojw + l * C * 4 * C;
        float* pfDFcprojb = oGrads.m_pfFcprojb + l * C;
        // get the pointers of the activations for this layer
        float* pfLn1 = oActs.m_pfLn1 + l * B * T * C;
        float* pfLn1Mean = oActs.m_pfLn1Mean + l * B * T;
        float* pfLn1Rstd = oActs.m_pfLn1Rstd + l * B * T;
        float* pfQkv = oActs.m_pfQkv + l * B * T * 3 * C;
        float* pfAtty = oActs.m_pfAtty + l * B * T * C;
        float* pfAtt = oActs.m_pfAtt + l * B * NH * T * T;
        float* pfResidual2 = oActs.m_pfResidual2 + l * B * T * C;
        float* pfLn2 = oActs.m_pfLn2 + l * B * T * C;
        float* pfLn2Mean = oActs.m_pfLn2Mean + l * B * T;
        float* pfLn2Rstd = oActs.m_pfLn2Rstd + l * B * T;
        float* pfFch = oActs.m_pfFch + l * B * T * 4 * C;
        float* pfFchGelu = oActs.m_pfFchGelu + l * B * T * 4 * C;
        // get the pointers of the gradients of the activations for this layer
        float* pfDLn1 = oGradsActs.m_pfLn1 + l * B * T * C;
        float* pfDQkv = oGradsActs.m_pfQkv + l * B * T * 3 * C;
        float* pfDAtty = oGradsActs.m_pfAtty + l * B * T * C;
        float* pfDPreatt = oGradsActs.m_pfPreatt + l * B * NH * T * T;
        float* pfDAtt = oGradsActs.m_pfAtt + l * B * NH * T * T;
        float* pfDAttproj = oGradsActs.m_pfAttproj + l * B * T * C;
        float* pfDResidual2 = oGradsActs.m_pfResidual2 + l * B * T * C;
        float* pfDLn2 = oGradsActs.m_pfLn2 + l * B * T * C;
        float* pfDFch = oGradsActs.m_pfFch + l * B * T * 4 * C;
        float* pfDFchGelu = oGradsActs.m_pfFchGelu + l * B * T * 4 * C;
        float* pfDFcproj = oGradsActs.m_pfFcproj + l * B * T * C;
        float* pfDResidual3 = oGradsActs.m_pfResidual3 + l * B * T * C;

        // backprop this layer
        Residual_Backward(pfDResidual2, pfDFcproj, pfDResidual3, B * T * C);
        Matmul_Backward(pfDFchGelu, pfDFcprojw, pfDFcprojb, pfDFcproj, pfFchGelu, pfFcprojw, B, T, 4 * C, C);
        Gelu_Backward(pfDFch, pfFch, pfDFchGelu, B * T * 4 * C);
        Matmul_Backward(pfDLn2, pfDFcw, pfDFcb, pfDFch, pfLn2, pfFcw, B, T, C, 4 * C);
        LayerNorm_Backward(pfDResidual2, pfDLn2w, pfDLn2b, pfDLn2, pfResidual2, pfLn2w, pfLn2Mean, pfLn2Rstd, B, T, C);
        Residual_Backward(pfDResidual, pfDAttproj, pfDResidual2, B * T * C);
        Matmul_Backward(pfDAtty, pfDAttprojw, pfDAttprojb, pfDAttproj, pfAtty, pfAttprojw, B, T, C, C);
        Attention_Backward(pfDQkv, pfDPreatt, pfDAtt, pfDAtty, pfQkv, pfAtt, B, T, C, NH);
        Matmul_Backward(pfDLn1, pfDQkvw, pfDQkvb, pfDQkv, pfLn1, pfQkvw, B, T, C, 3 * C);
        LayerNorm_Backward(pfDResidual, pfDLn1w, pfDLn1b, pfDLn1, pfResidual, pfLn1w, pfLn1Mean, pfLn1Rstd, B, T, C);
    }
    Encoder_Backward(oGrads.m_pfWte, oGrads.m_pfWpe, oGradsActs.m_pfEncoded, poModel->m_pnInputs, B, T, C);
}

void GPT2_Update(GPT2* poModel,
                 float fLearningRate,
                 float fBeta1,
                 float fBeta2,
                 float fEps,
                 float fWeightDecay,
                 int nT)
{
    // reference: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html

    // lazily allocate the memory for m_pfMMemory and m_pfVMemory
    if (poModel->m_pfMMemory == NULL)
    {
        poModel->m_pfMMemory = (float*)calloc(poModel->m_nNumParameters, sizeof(float));
        poModel->m_pfVMemory = (float*)calloc(poModel->m_nNumParameters, sizeof(float));
    }

    for (size_t i = 0; i < poModel->m_nNumParameters; i++)
    {
        float fParam = poModel->m_pfParamsMemory[i];
        float fGrad = poModel->m_pfGradsMemory[i];

        // update the first moment (momentum)
        float fM = fBeta1 * poModel->m_pfMMemory[i] + (1.0f - fBeta1) * fGrad;
        // update the second moment (RMSprop)
        float fV = fBeta2 * poModel->m_pfVMemory[i] + (1.0f - fBeta2) * fGrad * fGrad;
        // bias-correct both moments
        float fMHat = fM / (1.0f - powf(fBeta1, nT));
        float fVHat = fV / (1.0f - powf(fBeta2, nT));

        // update
        poModel->m_pfMMemory[i] = fM;
        poModel->m_pfVMemory[i] = fV;
        poModel->m_pfParamsMemory[i] -= fLearningRate * (fMHat / (sqrtf(fVHat) + fEps) + fWeightDecay * fParam);
    }
}

void GPT2_Free(GPT2* poModel)
{
    free(poModel->m_pfParamsMemory);
    free(poModel->m_pfGradsMemory);
    free(poModel->m_pfMMemory);
    free(poModel->m_pfVMemory);
    free(poModel->m_pfActsMemory);
    free(poModel->m_pfGradsActsMemory);
    free(poModel->m_pnInputs);
    free(poModel->m_pnTargets);
}

#ifndef TESTING
// if we are TESTING (see test_gpt2.c), we'll skip the int main below
// ----------------------------------------------------------------------------
// sampler

unsigned int Sampler_nRandomU32(uint64_t* pnState)
{
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *pnState ^= *pnState >> 12;
    *pnState ^= *pnState << 25;
    *pnState ^= *pnState >> 27;
    return (*pnState * 0x2545F4914F6CDD1Dull) >> 32;
}
float Sampler_fRandomF32(uint64_t* pnState)
{ // random float32 in [0,1)
    return (Sampler_nRandomU32(pnState) >> 8) / 16777216.0f;
}

int Sampler_nSampleMult(float* pfProbabilities,
                        int nN,
                        float fCoin)
{
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from Sampler_fRandomF32()
    float fCdf = 0.0f;
    for (int i = 0; i < nN; i++)
    {
        fCdf += pfProbabilities[i];
        if (fCoin < fCdf)
        {
            return i;
        }
    }
    return nN - 1; // in case of rounding errors
}

// ----------------------------------------------------------------------------
// main training loop
int main(int nArgc,
         char* astrArgv[])
{

    // pick the starting model: --model=gpt2 (default) loads the pretrained gpt2_124M.bin,
    // --model=fresh writes a randomly initialized GPT-2 to gpt2_L{layers}_C{channels}_fresh.bin
    // and starts from that. --layers and --channels (default 12 and 768 = 124M) only apply to fresh
    const char* strModelPath = "gpt2_124M.bin";
    int bFresh = 0;
    int bSizeGiven = 0;
    int nLayers = 12;
    int nChannels = 768;
    for (int i = 1; i < nArgc; i++)
    {
        char* strEnd = NULL;
        if (strcmp(astrArgv[i], "--model=gpt2") == 0)
        {
            bFresh = 0;
        }
        else if (strcmp(astrArgv[i], "--model=fresh") == 0)
        {
            bFresh = 1;
        }
        else if (strncmp(astrArgv[i], "--layers=", 9) == 0)
        {
            nLayers = (int)strtol(astrArgv[i] + 9, &strEnd, 10);
            if (strEnd == astrArgv[i] + 9 || *strEnd != '\0' || nLayers <= 0)
            {
                printf("Error: --layers must be a whole number > 0 (got %s)\n", astrArgv[i] + 9);
                exit(1);
            }
            bSizeGiven = 1;
        }
        else if (strncmp(astrArgv[i], "--channels=", 11) == 0)
        {
            nChannels = (int)strtol(astrArgv[i] + 11, &strEnd, 10);
            if (strEnd == astrArgv[i] + 11 || *strEnd != '\0' || nChannels <= 0 || nChannels % 64 != 0)
            {
                printf("Error: --channels must be a whole number > 0 and divisible by 64 (got %s)\n", astrArgv[i] + 11);
                exit(1);
            }
            bSizeGiven = 1;
        }
        else
        {
            printf("Unknown argument: %s\n", astrArgv[i]);
            printf("Usage: %s [--model=gpt2|--model=fresh] [--layers=L] [--channels=C]\n", astrArgv[0]);
            exit(1);
        }
    }
    if (bSizeGiven && !bFresh)
    {
        printf("Error: --layers and --channels only apply with --model=fresh\n");
        exit(1);
    }
    char strFreshPath[64];
    if (bFresh)
    {
        snprintf(strFreshPath, sizeof(strFreshPath), "gpt2_L%d_C%d_fresh.bin", nLayers, nChannels);
        GPT2_CreateFreshCheckpoint(strFreshPath, nLayers, nChannels);
        strModelPath = strFreshPath;
    }

    // build the GPT-2 model from a checkpoint
    GPT2 oModel;
    GPT2_BuildFromCheckpoint(&oModel, strModelPath);

    // build the DataLoaders from tokens files. for now use tiny_shakespeare if available, else tiny_stories
    const char* strTinyStoriesTrain = "dev/data/tinystories/TinyStories_train.bin";
    const char* strTinyStoriesVal = "dev/data/tinystories/TinyStories_val.bin";
    const char* strTinyShakespeareTrain = "dev/data/tinyshakespeare/tiny_shakespeare_train.bin";
    const char* strTinyShakespeareVal = "dev/data/tinyshakespeare/tiny_shakespeare_val.bin";
    const char* strTrainTokens = access(strTinyShakespeareTrain, F_OK) != -1 ? strTinyShakespeareTrain : strTinyStoriesTrain;
    const char* strValTokens = access(strTinyShakespeareVal, F_OK) != -1 ? strTinyShakespeareVal : strTinyStoriesVal;
    int B = 4; // batch size 4 (i.e. 4 independent token sequences will be trained on)
    int T = 64; // sequence length 64 (i.e. each sequence is 64 tokens long). must be <= maxT, which is 1024 for GPT-2
    DataLoader oTrainLoader, oValLoader;
    dataloader_init(&oTrainLoader, strTrainTokens, B, T, 0, 1, 1);
    dataloader_init(&oValLoader, strValTokens, B, T, 0, 1, 0);
    printf("train dataset num_batches: %zu\n", oTrainLoader.num_tokens / (B * T));
    printf("val dataset num_batches: %zu\n", oValLoader.num_tokens / (B * T));
    int nValNumBatches = 5;

    // build the Tokenizer
    Tokenizer oTokenizer;
    tokenizer_init(&oTokenizer, "gpt2_tokenizer.bin");

    // some memory for generating samples from the model
    uint64_t nRngState = 1337;
    int* pnGenTokens = (int*)mallocCheck(B * T * sizeof(int));
    const int nGenT = 64; // number of steps of inference we will do

    // train
    struct timespec oStart, oEnd;
    for (int nStep = 0; nStep <= 40; nStep++)
    {

        // once in a while estimate the validation loss
        if (nStep % 10 == 0)
        {
            float fValLoss = 0.0f;
            dataloader_reset(&oValLoader);
            for (int i = 0; i < nValNumBatches; i++)
            {
                dataloader_next_batch(&oValLoader);
                GPT2_Forward(&oModel, oValLoader.inputs, oValLoader.targets, B, T);
                fValLoss += oModel.m_fMeanLoss;
            }
            fValLoss /= nValNumBatches;
            printf("val loss %f\n", fValLoss);
        }

        // once in a while do model inference to print generated text
        if (nStep > 0 && nStep % 20 == 0)
        {
            // fill up pnGenTokens with the GPT2_EOT, which kicks off the generation
            for (int i = 0; i < B * T; ++i)
            {
                pnGenTokens[i] = oTokenizer.eot_token;
            }
            // now sample from the model autoregressively
            printf("generating:\n---\n");
            for (int t = 1; t < nGenT; t++)
            {
                // note that inference is very wasteful here because for each token
                // we re-calculate the forward pass for all of (B,T) positions from scratch
                // but the inference here is just for sanity checking anyway
                // and we can maybe optimize a bit more later, with careful tests
                GPT2_Forward(&oModel, pnGenTokens, NULL, B, T);
                // furthermore, below we're only using b=0 (i.e. the first row) of all B rows
                // we're in principle running B "inference streams" in parallel here
                // but only using position 0
                // get the Vp-dimensional vector probs[0, t-1, :]
                float* pfProbs = oModel.m_oActs.m_pfProbs + (t - 1) * oModel.m_oConfig.m_nPaddedVocabSize;
                float fCoin = Sampler_fRandomF32(&nRngState);
                // note we're only sampling from the first V elements, ignoring padding
                // (the probabilities in the padded region should be zero anyway)
                int nNextToken = Sampler_nSampleMult(pfProbs, oModel.m_oConfig.m_nVocabSize, fCoin);
                pnGenTokens[t] = nNextToken;
                // print the generated token, either using the Tokenizer or a fallback
                if (oTokenizer.init_ok)
                {
                    const char* strToken = tokenizer_decode(&oTokenizer, nNextToken);
                    safe_printf(strToken);
                }
                else
                {
                    // fall back to printing the token id
                    printf("%d ", nNextToken);
                }
                fflush(stdout);
            }
            printf("\n---\n");
        }

        // do a training step
        clock_gettime(CLOCK_MONOTONIC, &oStart);
        dataloader_next_batch(&oTrainLoader);
        GPT2_Forward(&oModel, oTrainLoader.inputs, oTrainLoader.targets, B, T);
        GPT2_ZeroGrad(&oModel);
        GPT2_Backward(&oModel);
        GPT2_Update(&oModel, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.0f, nStep + 1);
        clock_gettime(CLOCK_MONOTONIC, &oEnd);
        double fTimeElapsedS = (oEnd.tv_sec - oStart.tv_sec) + (oEnd.tv_nsec - oStart.tv_nsec) / 1e9;
        printf("step %d: train loss %f (took %f ms)\n", nStep, oModel.m_fMeanLoss, fTimeElapsedS * 1000);
    }

    // free
    dataloader_free(&oTrainLoader);
    dataloader_free(&oValLoader);
    tokenizer_free(&oTokenizer);
    GPT2_Free(&oModel);
    free(pnGenTokens);
    return 0;
}
#endif
