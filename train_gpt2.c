/*
train_gpt2.c: trains the GPT-2 model on the CPU. (Readable version.)

This is Karpathy's clean, minimal reference file from github.com/karpathy/llm.c
(upstream commit f1e2ace651495b74ae22d45d1723443fd00ecd3a), renamed and commented
so it is easier to read. The math and the order of operations are NOT changed.
The untouched original is saved next to this file as train_gpt2_original.c.

What this file does, in plain English:
  1. Loads a GPT-2 model (a big pile of numbers called "weights") from a file.
  2. Reads text that was already turned into token ids (small whole numbers).
  3. Repeats: forward pass (make a guess), loss (how wrong was it?),
     backward pass (which weights caused the error?), update (nudge the weights).
  4. Once in a while it prints a validation loss and some generated text.

How to read the names (LiteOrbit coding notes, adapted for C):
  f = float, n = integer or count, b = bool, str = string, o = object (a struct),
  a = array, p = pointer (pf = pointer to floats, pn = pointer to ints).
  m_ = a field inside a struct, c_ = a constant, Thing_Action = a function.
  A leading D (pfDInp, m_pfDTokenEmbed ...) means "gradient of": how much the loss
  changes when that value changes a tiny bit.

Shape letters used in the comments (the code uses the long names):
  B = nBatchSize     how many text sequences we process at once
  T = nSeqLen        how many tokens are in each sequence
  C = nChannels      how many numbers describe one token (the "embedding size")
  3C = nQkvChannels  query + key + value, C numbers each, stored side by side
  NH = nNumHeads     number of attention heads
  hs = nHeadSize     C / NH, the size of one head
  L = nNumLayers     number of transformer layers (blocks)
  V = nVocabSize     number of real tokens the model knows, Vp = nPaddedVocabSize (padded)
  OC = nOutChannels  how many numbers a matrix multiply produces per token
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


// ----------------------------------------------------------------------------
// all the individual layers' forward and backward passes
// Every layer has two functions:
//   _Forward  takes inputs and produces outputs (the "guess")
//   _Backward takes how wrong the outputs were, and works out how wrong the inputs and weights were
// The data is stored as flat lists of floats, so "(B,T,C)" in a comment means
// "B*T*C floats, indexed like [batch][position][channel]".
// B = batch size, T = sequence length, C = channels, V = vocab size (see the top of the file)

// ENCODER: turns each token id into a list of C numbers (an "embedding").
// It adds two lists together: one for WHICH token it is, one for WHERE it sits in the text.
void Encoder_Forward(float* pfOut,
                     int* pnInp,
                     float* pfTokenEmbed,
                     float* pfPosEmbed,
                     int nBatchSize,
                     int nSeqLen,
                     int nChannels)
{
    // out is (B,T,C). At each position (b,t), a C-dimensional vector summarizing token & position
    // inp is (B,T) of integers, holding the token ids at each (b,t) position
    // wte is (V,C) of token embeddings, short for "weight token embeddings"
    // wpe is (maxT,C) of position embeddings, short for "weight positional embedding"
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            // seek to the output position in out[b,t,:]
            float* pfOutPos = pfOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            // get the index of the token at inp[b, t]
            int nTokenId = pnInp[nBatchIx * nSeqLen + nPos];
            // seek to the position in wte corresponding to the token
            float* pfTokenEmbedRow = pfTokenEmbed + nTokenId * nChannels;
            // seek to the position in wpe corresponding to the position
            float* pfPosEmbedRow = pfPosEmbed + nPos * nChannels;
            // add the two vectors and store the result in out[b,t,:]
            for (int i = 0; i < nChannels; i++)
            {
                pfOutPos[i] = pfTokenEmbedRow[i] + pfPosEmbedRow[i];
            }
        }
    }
}

// Encoder backward: the gradient just flows straight into the two embedding tables
// (the token row that was used, and the position row that was used).
void Encoder_Backward(float* pfDTokenEmbed,
                      float* pfDPosEmbed,
                      float* pfDOut,
                      int* pnInp,
                      int nBatchSize,
                      int nSeqLen,
                      int nChannels)
{
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            float* pfDOutPos = pfDOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            int nTokenId = pnInp[nBatchIx * nSeqLen + nPos];
            float* pfDTokenEmbedRow = pfDTokenEmbed + nTokenId * nChannels;
            float* pfDPosEmbedRow = pfDPosEmbed + nPos * nChannels;
            for (int i = 0; i < nChannels; i++)
            {
                float fDOutVal = pfDOutPos[i];
                pfDTokenEmbedRow[i] += fDOutVal;
                pfDPosEmbedRow[i] += fDOutVal;
            }
        }
    }
}

// LAYER NORM: rescales each token's C numbers so they have mean 0 and spread 1,
// then applies a learned scale (weight) and shift (bias). This keeps numbers from
// blowing up or shrinking to nothing as they pass through many layers.
void LayerNorm_Forward(float* pfOut,
                       float* pfMean,
                       float* pfRstd,
                       float* pfInp,
                       float* pfWeight,
                       float* pfBias,
                       int nBatchSize,
                       int nSeqLen,
                       int nChannels)
{
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float fEps = 1e-5f;
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            // seek to the input position inp[b,t,:]
            float* pfInpPos = pfInp + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            // calculate the mean
            float fMean = 0.0f;
            for (int i = 0; i < nChannels; i++)
            {
                fMean += pfInpPos[i];
            }
            fMean = fMean / nChannels;
            // calculate the variance (without any bias correction)
            float fVariance = 0.0f;
            for (int i = 0; i < nChannels; i++)
            {
                float fShift = pfInpPos[i] - fMean;
                fVariance += fShift * fShift;
            }
            fVariance = fVariance / nChannels;
            // calculate the rstd (reciprocal standard deviation)
            float fRstd = 1.0f / sqrtf(fVariance + fEps);
            // seek to the output position in out[b,t,:]
            float* pfOutPos = pfOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            for (int i = 0; i < nChannels; i++)
            {
                float fNormalized = (fRstd * (pfInpPos[i] - fMean)); // normalize
                float fOutput = fNormalized * pfWeight[i] + pfBias[i]; // scale and shift
                pfOutPos[i] = fOutput; // write
            }
            // cache the mean and rstd for the backward pass later
            pfMean[nBatchIx * nSeqLen + nPos] = fMean;
            pfRstd[nBatchIx * nSeqLen + nPos] = fRstd;
        }
    }
}

// Layer norm backward: the calculus for the forward pass above.
// It needs the mean and rstd that the forward pass saved, so it doesn't recompute them.
void LayerNorm_Backward(float* pfDInp,
                        float* pfDWeight,
                        float* pfDBias,
                        float* pfDOut,
                        float* pfInp,
                        float* pfWeight,
                        float* pfMean,
                        float* pfRstd,
                        int nBatchSize,
                        int nSeqLen,
                        int nChannels)
{
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            float* pfDOutPos = pfDOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            float* pfInpPos = pfInp + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            float* pfDInpPos = pfDInp + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            float fMeanPos = pfMean[nBatchIx * nSeqLen + nPos];
            float fRstdPos = pfRstd[nBatchIx * nSeqLen + nPos];

            // first: two reduce operations
            float fDNormMean = 0.0f;
            float fDNormNormMean = 0.0f;
            for (int i = 0; i < nChannels; i++)
            {
                float fNormI = (pfInpPos[i] - fMeanPos) * fRstdPos;
                float fDNormI = pfWeight[i] * pfDOutPos[i];
                fDNormMean += fDNormI;
                fDNormNormMean += fDNormI * fNormI;
            }
            fDNormMean = fDNormMean / nChannels;
            fDNormNormMean = fDNormNormMean / nChannels;

            // now iterate again and accumulate all the gradients
            for (int i = 0; i < nChannels; i++)
            {
                float fNormI = (pfInpPos[i] - fMeanPos) * fRstdPos;
                float fDNormI = pfWeight[i] * pfDOutPos[i];
                // gradient contribution to bias
                pfDBias[i] += pfDOutPos[i];
                // gradient contribution to weight
                pfDWeight[i] += fNormI * pfDOutPos[i];
                // gradient contribution to input
                float fDVal = 0.0f;
                fDVal += fDNormI; // term 1
                fDVal -= fDNormMean; // term 2
                fDVal -= fNormI * fDNormNormMean; // term 3
                fDVal *= fRstdPos; // final scale
                pfDInpPos[i] += fDVal;
            }
        }
    }
}

// MATRIX MULTIPLY: the workhorse. Each of the OC outputs is a weighted sum of the C inputs
// plus a bias. Almost all of the training time is spent in the matmul functions.
// This first version is the simple, slow one. It is the "reference answer".
void Matmul_ForwardNaive(float* pfOut,
                         const float* pfInp,
                         const float* pfWeight,
                         const float* pfBias,
                         int nBatchSize,
                         int nSeqLen,
                         int nChannels,
                         int nOutChannels)
{
// the most naive implementation of matrix multiplication
// this serves as an algorithmic reference, and as a fallback for
// unfriendly input shapes inside Matmul_Forward(), below.
#pragma omp parallel for collapse(2)
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            int nBatchPos = nBatchIx * nSeqLen + nPos;
            for (int nOutChannel = 0; nOutChannel < nOutChannels; nOutChannel++)
            {
                float fVal = (pfBias != NULL) ? pfBias[nOutChannel] : 0.0f;
                for (int i = 0; i < nChannels; i++)
                {
                    fVal += pfInp[nBatchPos * nChannels + i] * pfWeight[nOutChannel * nChannels + i];
                }
                pfOut[nBatchPos * nOutChannels + nOutChannel] = fVal;
            }
        }
    }
}

// Faster matrix multiply: same answer as Matmul_ForwardNaive, but it handles
// nLoopUnroll (8) positions at once so each weight we load from memory gets reused.
void Matmul_Forward(float* pfOut,
                    const float* pfInp,
                    const float* pfWeight,
                    const float* pfBias,
                    int nBatchSize,
                    int nSeqLen,
                    int nChannels,
                    int nOutChannels)
{
    // most of the running time is spent here and in Matmul_Backward
    // therefore, the implementation below is very mildly optimized
    // this function is otherwise identical to that of Matmul_ForwardNaive()
    // OC is short for "output channels"
    // inp is (B,T,C), weight is (OC, C), bias is (OC)
    // out will be (B,T,OC)

    // make sure the tiled loop will be correct or fallback to naive version
    const int nLoopUnroll = 8;
    if (nBatchSize * nSeqLen % nLoopUnroll != 0)
    {
        Matmul_ForwardNaive(pfOut, pfInp, pfWeight, pfBias, nBatchSize, nSeqLen, nChannels, nOutChannels);
        return;
    }

// collapse the B and T loops into one and turn it into a strided loop.
// then we can tile the inner loop, and reuse the loaded weight nLoopUnroll many times
#pragma omp parallel for
    for (int nBlockStart = 0; nBlockStart < nBatchSize * nSeqLen; nBlockStart += nLoopUnroll)
    {
        for (int nOutChannel = 0; nOutChannel < nOutChannels; nOutChannel++)
        {
            // we'll keep nLoopUnroll many results in registers
            float afResult[nLoopUnroll];
            // initialize the bias, if it exists
            for (int nBlockOffset = 0; nBlockOffset < nLoopUnroll; nBlockOffset++)
            {
                afResult[nBlockOffset] = (pfBias != NULL) ? pfBias[nOutChannel] : 0.0f;
            }
            // inner loops. Because we do nLoopUnroll steps of inner bt, we can cache
            // the value of weight[i + o * C] and reuse it.
            // we compile with -Ofast, so the compiler will turn the inner loop into FMAs
            for (int i = 0; i < nChannels; i++)
            {
                float fWeightVal = pfWeight[i + nOutChannel * nChannels];
                for (int nBlockOffset = 0; nBlockOffset < nLoopUnroll; nBlockOffset++)
                {
                    int nBatchPos = nBlockStart + nBlockOffset;
                    afResult[nBlockOffset] += pfInp[nBatchPos * nChannels + i] * fWeightVal;
                }
            }
            // write back results to main memory
            for (int nBlockOffset = 0; nBlockOffset < nLoopUnroll; nBlockOffset++)
            {
                int nBatchPos = nBlockStart + nBlockOffset;
                pfOut[nBatchPos * nOutChannels + nOutChannel] = afResult[nBlockOffset];
            }
        }
    }
}

// Matrix multiply backward: gives gradients for the inputs, the weights and the bias.
// Done in two separate loop nests so each can be spread across CPU cores safely.
void Matmul_Backward(float* pfDInp,
                     float* pfDWeight,
                     float* pfDBias,
                     const float* pfDOut,
                     const float* pfInp,
                     const float* pfWeight,
                     int nBatchSize,
                     int nSeqLen,
                     int nChannels,
                     int nOutChannels)
{
// most of the running time is spent here and in Matmul_Forward
// this backward could be done in a single "round" of loops
// but that doesn't afford an efficient parallelization strategy

// backward into inp first, parallelize over B,T
#pragma omp parallel for collapse(2)
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            const float* pfDOutPos = pfDOut + nBatchIx * nSeqLen * nOutChannels + nPos * nOutChannels;
            float* pfDInpPos = pfDInp + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
            for (int nOutChannel = 0; nOutChannel < nOutChannels; nOutChannel++)
            {
                const float* pfWeightRow = pfWeight + nOutChannel * nChannels;
                float fDOutVal = pfDOutPos[nOutChannel];
                for (int i = 0; i < nChannels; i++)
                {
                    pfDInpPos[i] += pfWeightRow[i] * fDOutVal;
                }
            }
        }
    }
// backward into weight/bias, parallelize over output channels OC
#pragma omp parallel for
    for (int nOutChannel = 0; nOutChannel < nOutChannels; nOutChannel++)
    {
        for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
        {
            for (int nPos = 0; nPos < nSeqLen; nPos++)
            {
                const float* pfDOutPos = pfDOut + nBatchIx * nSeqLen * nOutChannels + nPos * nOutChannels;
                const float* pfInpPos = pfInp + nBatchIx * nSeqLen * nChannels + nPos * nChannels;
                float* pfDWeightRow = pfDWeight + nOutChannel * nChannels;
                float fDOutVal = pfDOutPos[nOutChannel];
                if (pfDBias != NULL)
                {
                    pfDBias[nOutChannel] += fDOutVal;
                }
                for (int i = 0; i < nChannels; i++)
                {
                    pfDWeightRow[i] += pfInpPos[i] * fDOutVal;
                }
            }
        }
    }
}

// ATTENTION: lets each token look at the tokens before it and mix in information.
// Each token makes a "query" (what am I looking for?), a "key" (what do I contain?)
// and a "value" (what do I hand over?). Query dot key gives a score for every earlier token,
// softmax turns the scores into percentages, and the output is the percentage-weighted
// average of the values. It is "causal": a token may never look at later tokens.
// "Heads" are NH independent copies of this, each working on a slice of hs numbers.
void Attention_Forward(float* pfOut,
                       float* pfAttScores,
                       float* pfAttProbs,
                       float* pfInp,
                       int nBatchSize,
                       int nSeqLen,
                       int nChannels,
                       int nNumHeads)
{
    // input is (B, T, 3C) holding the query, key, value (Q, K, V) vectors
    // preatt, att are (B, NH, T, T). NH = number of heads, T = sequence length
    // that holds the pre-attention and post-attention scores (used in backward)
    // output is (B, T, C)
    // attention is the only layer that mixes information across time
    // every other operation is applied at every (b,t) position independently
    // (and of course, no layer mixes information across batch)
    int nQkvChannels = nChannels * 3;
    int nHeadSize = nChannels / nNumHeads; // head size
    float fScale = 1.0 / sqrtf(nHeadSize);

#pragma omp parallel for collapse(3)
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            for (int nHead = 0; nHead < nNumHeads; nHead++)
            {
                float* pfQuery = pfInp + nBatchIx * nSeqLen * nQkvChannels + nPos * nQkvChannels + nHead * nHeadSize;
                float* pfAttScoresRow = pfAttScores + nBatchIx * nNumHeads * nSeqLen * nSeqLen + nHead * nSeqLen * nSeqLen + nPos * nSeqLen;
                float* pfAttProbsRow = pfAttProbs + nBatchIx * nNumHeads * nSeqLen * nSeqLen + nHead * nSeqLen * nSeqLen + nPos * nSeqLen;

                // pass 1: calculate query dot key and maxval
                float fMaxVal = -10000.0f; // TODO something better
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    float* pfKey = pfInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels; // +C because it's key

                    // (pfQuery) dot (pfKey)
                    float fVal = 0.0f;
                    for (int i = 0; i < nHeadSize; i++)
                    {
                        fVal += pfQuery[i] * pfKey[i];
                    }
                    fVal *= fScale;
                    if (fVal > fMaxVal)
                    {
                        fMaxVal = fVal;
                    }

                    pfAttScoresRow[nKeyPos] = fVal;
                }

                // pass 2: calculate the exp and keep track of sum
                // maxval is being calculated and subtracted only for numerical stability
                float fExpSum = 0.0f;
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    float fExpV = expf(pfAttScoresRow[nKeyPos] - fMaxVal);
                    fExpSum += fExpV;
                    pfAttProbsRow[nKeyPos] = fExpV;
                }
                float fExpSumInv = fExpSum == 0.0f ? 0.0f : 1.0f / fExpSum;

                // pass 3: normalize to get the softmax
                for (int nKeyPos = 0; nKeyPos < nSeqLen; nKeyPos++)
                {
                    if (nKeyPos <= nPos)
                    {
                        pfAttProbsRow[nKeyPos] *= fExpSumInv;
                    }
                    else
                    {
                        // causal attention mask. not strictly necessary to set to zero here
                        // only doing this explicitly for debugging and checking to PyTorch
                        pfAttProbsRow[nKeyPos] = 0.0f;
                    }
                }

                // pass 4: accumulate weighted values into the output of attention
                float* pfOutHead = pfOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels + nHead * nHeadSize;
                for (int i = 0; i < nHeadSize; i++)
                {
                    pfOutHead[i] = 0.0f;
                }
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    float* pfValue = pfInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels * 2; // +C*2 because it's value
                    float fAttProb = pfAttProbsRow[nKeyPos];
                    for (int i = 0; i < nHeadSize; i++)
                    {
                        pfOutHead[i] += fAttProb * pfValue[i];
                    }
                }
            }
        }
    }
}

// Attention backward: the four forward passes (query.key, softmax, normalize, weighted sum of values)
// undone in reverse order.
void Attention_Backward(float* pfDInp,
                        float* pfDAttScores,
                        float* pfDAttProbs,
                        float* pfDOut,
                        float* pfInp,
                        float* pfAttProbs,
                        int nBatchSize,
                        int nSeqLen,
                        int nChannels,
                        int nNumHeads)
{
    // inp/dinp are (B, T, 3C) Q,K,V
    // att/datt/dpreatt are (B, NH, T, T)
    // dout is (B, T, C)
    int nQkvChannels = nChannels * 3;
    int nHeadSize = nChannels / nNumHeads; // head size
    float fScale = 1.f / sqrtf(nHeadSize);

    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            for (int nHead = 0; nHead < nNumHeads; nHead++)
            {
                float* pfAttProbsRow = pfAttProbs + nBatchIx * nNumHeads * nSeqLen * nSeqLen + nHead * nSeqLen * nSeqLen + nPos * nSeqLen;
                float* pfDAttProbsRow = pfDAttProbs + nBatchIx * nNumHeads * nSeqLen * nSeqLen + nHead * nSeqLen * nSeqLen + nPos * nSeqLen;
                float* pfDAttScoresRow = pfDAttScores + nBatchIx * nNumHeads * nSeqLen * nSeqLen + nHead * nSeqLen * nSeqLen + nPos * nSeqLen;
                float* pfDQuery = pfDInp + nBatchIx * nSeqLen * nQkvChannels + nPos * nQkvChannels + nHead * nHeadSize;
                float* pfQuery = pfInp + nBatchIx * nSeqLen * nQkvChannels + nPos * nQkvChannels + nHead * nHeadSize;

                // backward pass 4, through the value accumulation
                float* pfDOutHead = pfDOut + nBatchIx * nSeqLen * nChannels + nPos * nChannels + nHead * nHeadSize;
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    float* pfValue = pfInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels * 2; // +C*2 because it's value
                    float* pfDValue = pfDInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels * 2;
                    for (int i = 0; i < nHeadSize; i++)
                    {
                        // in the forward pass this was:
                        // pfOutHead[i] += pfAttProbsRow[t2] * pfValue[i];
                        // so now we have:
                        pfDAttProbsRow[nKeyPos] += pfValue[i] * pfDOutHead[i];
                        pfDValue[i] += pfAttProbsRow[nKeyPos] * pfDOutHead[i];
                    }
                }

                // backward pass 2 & 3, the softmax
                // note that softmax (like e.g. tanh) doesn't need the input (preatt) to backward
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    for (int nKeyPos2 = 0; nKeyPos2 <= nPos; nKeyPos2++)
                    {
                        float fIndicator = nKeyPos == nKeyPos2 ? 1.0f : 0.0f;
                        float fLocalDerivative = pfAttProbsRow[nKeyPos] * (fIndicator - pfAttProbsRow[nKeyPos2]);
                        pfDAttScoresRow[nKeyPos2] += fLocalDerivative * pfDAttProbsRow[nKeyPos];
                    }
                }

                // backward pass 1, the query @ key matmul
                for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
                {
                    float* pfKey = pfInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels; // +C because it's key
                    float* pfDKey = pfDInp + nBatchIx * nSeqLen * nQkvChannels + nKeyPos * nQkvChannels + nHead * nHeadSize + nChannels; // +C because it's key
                    for (int i = 0; i < nHeadSize; i++)
                    {
                        // in the forward pass this was:
                        // pfAttScoresRow[t2] += (pfQuery[i] * pfKey[i]) * scale;
                        // so now we have:
                        pfDQuery[i] += pfKey[i] * pfDAttScoresRow[nKeyPos] * fScale;
                        pfDKey[i] += pfQuery[i] * pfDAttScoresRow[nKeyPos] * fScale;
                    }
                }
            }
        }
    }
}

// GELU: a smooth "bend" applied to each number in the MLP. Without a bend like this
// stacking layers would just be one big matrix multiply. (Uses the tanh approximation.)
#define c_fGeluScalingFactor sqrtf(2.0f / M_PI)
void Gelu_Forward(float* pfOut,
                  float* pfInp,
                  int nCount)
{
    // (approximate) GeLU elementwise non-linearity in the MLP block of Transformer
    for (int i = 0; i < nCount; i++)
    {
        float fInpVal = pfInp[i];
        float fCube = 0.044715f * fInpVal * fInpVal * fInpVal;
        pfOut[i] = 0.5f * fInpVal * (1.0f + tanhf(c_fGeluScalingFactor * (fInpVal + fCube)));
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
                   int nCount)
{
    for (int i = 0; i < nCount; i++)
    {
        float fInpVal = pfInp[i];
        float fCube = 0.044715f * fInpVal * fInpVal * fInpVal;
        float fTanhArg = c_fGeluScalingFactor * (fInpVal + fCube);
        float fTanhOut = tanhf(fTanhArg);
        float fCoshfOut = coshf(fTanhArg);
        float fSechOut = 1.0f / (fCoshfOut * fCoshfOut);
        float fLocalGrad = 0.5f * (1.0f + fTanhOut) + fInpVal * 0.5f * fSechOut * c_fGeluScalingFactor * (1.0f + 3.0f * 0.044715f * fInpVal * fInpVal);
        pfDInp[i] += fLocalGrad * pfDOut[i];
    }
}
#pragma float_control(pop)

// RESIDUAL: out = inp1 + inp2. Each block adds its work on top of what came in,
// so the original signal always has a clean path through the whole network.
void Residual_Forward(float* pfOut,
                      float* pfInp1,
                      float* pfInp2,
                      int nCount)
{
    for (int i = 0; i < nCount; i++)
    {
        pfOut[i] = pfInp1[i] + pfInp2[i];
    }
}

void Residual_Backward(float* pfDInp1,
                       float* pfDInp2,
                       float* pfDOut,
                       int nCount)
{
    for (int i = 0; i < nCount; i++)
    {
        pfDInp1[i] += pfDOut[i];
        pfDInp2[i] += pfDOut[i];
    }
}

// SOFTMAX: turns the model's raw scores (logits) for every possible next token
// into probabilities that are positive and add up to 1.
void Softmax_Forward(float* pfProbs,
                     float* pfLogits,
                     int nBatchSize,
                     int nSeqLen,
                     int nVocabSize,
                     int nPaddedVocabSize)
{
// output: probs are (B,T,Vp) of the probabilities (sums to 1.0 in each b,t position)
// input: logits is (B,T,Vp) of the unnormalized log probabilities
// Vp is the padded vocab size (for efficiency), V is the "real" vocab size
// example: Vp is 50304 and V is 50257
#pragma omp parallel for collapse(2)
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            // probs <- softmax(logits)
            float* pfLogitsPos = pfLogits + nBatchIx * nSeqLen * nPaddedVocabSize + nPos * nPaddedVocabSize;
            float* pfProbsPos = pfProbs + nBatchIx * nSeqLen * nPaddedVocabSize + nPos * nPaddedVocabSize;

            // maxval is only calculated and subtracted for numerical stability
            float fMaxVal = -10000.0f; // TODO something better
            for (int i = 0; i < nVocabSize; i++)
            {
                if (pfLogitsPos[i] > fMaxVal)
                {
                    fMaxVal = pfLogitsPos[i];
                }
            }
            float fSum = 0.0f;
            for (int i = 0; i < nVocabSize; i++)
            {
                pfProbsPos[i] = expf(pfLogitsPos[i] - fMaxVal);
                fSum += pfProbsPos[i];
            }
            // note we only loop to V, leaving the padded dimensions
            for (int i = 0; i < nVocabSize; i++)
            {
                pfProbsPos[i] /= fSum;
            }
            // for extra super safety we may wish to include this too,
            // forcing the probabilities here to be zero, but it shouldn't matter
            for (int i = nVocabSize; i < nPaddedVocabSize; i++)
            {
                pfProbsPos[i] = 0.0f;
            }
        }
    }
}

// CROSS-ENTROPY LOSS: how surprised was the model by the correct next token?
// loss = -log(probability the model gave to the right answer). Perfect guess = 0, bad guess = big.
void CrossEntropy_Forward(float* pfLosses,
                          float* pfProbs,
                          int* pnTargets,
                          int nBatchSize,
                          int nSeqLen,
                          int nPaddedVocabSize)
{
    // output: losses is (B,T) of the individual losses at each position
    // input: probs are (B,T,Vp) of the probabilities
    // input: targets is (B,T) of integers giving the correct index in logits
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            // loss = -log(probs[target])
            float* pfProbsPos = pfProbs + nBatchIx * nSeqLen * nPaddedVocabSize + nPos * nPaddedVocabSize;
            int nTokenId = pnTargets[nBatchIx * nSeqLen + nPos];
            pfLosses[nBatchIx * nSeqLen + nPos] = -logf(pfProbsPos[nTokenId]);
        }
    }
}

// Gradient of softmax + cross-entropy together. It simplifies to (probability - 1 for the
// correct token, probability for every other token), scaled by dloss.
void CrossEntropySoftmax_Backward(float* pfDLogits,
                                  float* pfDLosses,
                                  float* pfProbs,
                                  int* pnTargets,
                                  int nBatchSize,
                                  int nSeqLen,
                                  int nVocabSize,
                                  int nPaddedVocabSize)
{
    // backwards through both softmax and crossentropy
    for (int nBatchIx = 0; nBatchIx < nBatchSize; nBatchIx++)
    {
        for (int nPos = 0; nPos < nSeqLen; nPos++)
        {
            float* pfDLogitsPos = pfDLogits + nBatchIx * nSeqLen * nPaddedVocabSize + nPos * nPaddedVocabSize;
            float* pfProbsPos = pfProbs + nBatchIx * nSeqLen * nPaddedVocabSize + nPos * nPaddedVocabSize;
            float fDLoss = pfDLosses[nBatchIx * nSeqLen + nPos];
            int nTokenId = pnTargets[nBatchIx * nSeqLen + nPos];
            // note we only loop to V, leaving the padded dimensions
            // of dlogits untouched, so gradient there stays at zero
            for (int i = 0; i < nVocabSize; i++)
            {
                float fProb = pfProbsPos[i];
                float fIndicator = i == nTokenId ? 1.0f : 0.0f;
                pfDLogitsPos[i] += (fProb - fIndicator) * fDLoss;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPT-2 model definition

// The model's size settings, read from the checkpoint file header.
// GPT-2 124M uses: 1024 / 50257 / 50304 / 12 layers / 12 heads / 768 channels.
typedef struct
{
    int m_nMaxSeqLen; // max sequence length, e.g. 1024
    int m_nVocabSize; // vocab size, e.g. 50257
    int m_nPaddedVocabSize; // padded to e.g. %128==0, 50304
    int m_nNumLayers; // number of layers, e.g. 12
    int m_nNumHeads; // number of heads in attention, e.g. 12
    int m_nChannels; // number of channels, e.g. 768
} GPT2_Config;


// the parameters (weights) of the model: all the numbers that training adjusts.
// Each field points into one big block of memory (see GPT2_pfMallocAndPointParameters).
// Names in the comments are the original GPT-2/PyTorch names (wte, wpe, ln1w, ...).
// "ln" = layer norm, "qkv" = query/key/value, "attproj" = attention output projection,
// "fc" = the MLP's first (expanding) layer, "fcproj" = its second (shrinking) layer.
// Anything with a leading L is stored once per layer, back to back.
#define c_nNumParameterTensors 16
typedef struct
{
    float* m_pfTokenEmbed; // (Vp, C) one row of C numbers per token (wte)
    float* m_pfPosEmbed; // (maxT, C) one row per position in the text (wpe)
    float* m_pfLn1Weight; // (L, C)
    float* m_pfLn1Bias; // (L, C)
    float* m_pfQkvWeight; // (L, 3*C, C)
    float* m_pfQkvBias; // (L, 3*C)
    float* m_pfAttProjWeight; // (L, C, C)
    float* m_pfAttProjBias; // (L, C)
    float* m_pfLn2Weight; // (L, C)
    float* m_pfLn2Bias; // (L, C)
    float* m_pfFcWeight; // (L, 4*C, C)
    float* m_pfFcBias; // (L, 4*C)
    float* m_pfFcProjWeight; // (L, C, 4*C)
    float* m_pfFcProjBias; // (L, C)
    float* m_pfFinalLnWeight; // (C) layer norm after the last layer (lnfw)
    float* m_pfFinalLnBias; // (C)
} GPT2_ParameterTensors;

// How many floats each parameter tensor needs, in the same order as the struct above
// (and the same order they are stored in the checkpoint file).
void GPT2_FillInParameterSizes(size_t* pnParamSizes, GPT2_Config oConfig)
{
    size_t nPaddedVocabSize = oConfig.m_nPaddedVocabSize;
    size_t nChannels = oConfig.m_nChannels;
    size_t nMaxSeqLen = oConfig.m_nMaxSeqLen;
    size_t nNumLayers = oConfig.m_nNumLayers;
    pnParamSizes[0] = nPaddedVocabSize * nChannels; // wte
    pnParamSizes[1] = nMaxSeqLen * nChannels; // wpe
    pnParamSizes[2] = nNumLayers * nChannels; // ln1w
    pnParamSizes[3] = nNumLayers * nChannels; // ln1b
    pnParamSizes[4] = nNumLayers * (3 * nChannels) * nChannels; // qkvw
    pnParamSizes[5] = nNumLayers * (3 * nChannels); // qkvb
    pnParamSizes[6] = nNumLayers * nChannels * nChannels; // attprojw
    pnParamSizes[7] = nNumLayers * nChannels; // attprojb
    pnParamSizes[8] = nNumLayers * nChannels; // ln2w
    pnParamSizes[9] = nNumLayers * nChannels; // ln2b
    pnParamSizes[10] = nNumLayers * (4 * nChannels) * nChannels; // fcw
    pnParamSizes[11] = nNumLayers * (4 * nChannels); // fcb
    pnParamSizes[12] = nNumLayers * nChannels * (4 * nChannels); // fcprojw
    pnParamSizes[13] = nNumLayers * nChannels; // fcprojb
    pnParamSizes[14] = nChannels; // lnfw
    pnParamSizes[15] = nChannels; // lnfb
}

// allocate memory for the parameters and point the individual tensors to the right places.
// One big malloc, then each tensor is just a pointer to its slice. Returns the big block.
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
        &poParams->m_pfTokenEmbed, &poParams->m_pfPosEmbed, &poParams->m_pfLn1Weight, &poParams->m_pfLn1Bias, &poParams->m_pfQkvWeight, &poParams->m_pfQkvBias,
        &poParams->m_pfAttProjWeight, &poParams->m_pfAttProjBias, &poParams->m_pfLn2Weight, &poParams->m_pfLn2Bias, &poParams->m_pfFcWeight, &poParams->m_pfFcBias,
        &poParams->m_pfFcProjWeight, &poParams->m_pfFcProjBias, &poParams->m_pfFinalLnWeight, &poParams->m_pfFinalLnBias};
    float* pfParamsMemoryIterator = pfParamsMemory;
    for (size_t i = 0; i < c_nNumParameterTensors; i++)
    {
        *(appfPtrs[i]) = pfParamsMemoryIterator;
        pfParamsMemoryIterator += pnParamSizes[i];
    }
    return pfParamsMemory;
}

// the activations: the intermediate results of the forward pass.
// We keep them all (not just the last one) because the backward pass needs them.
// Most are stored once per layer, hence the leading L.
#define c_nNumActivationTensors 23
typedef struct
{
    float* m_pfEncoded; // (B, T, C)
    float* m_pfLn1Out; // (L, B, T, C) layer norm 1 output (ln1)
    float* m_pfLn1Mean; // (L, B, T)
    float* m_pfLn1Rstd; // (L, B, T)
    float* m_pfQkvOut; // (L, B, T, 3*C) queries, keys, values (qkv)
    float* m_pfAttMixed; // (L, B, T, C) what attention produced, before projection (atty)
    float* m_pfAttScores; // (L, B, NH, T, T) raw attention scores (preatt)
    float* m_pfAttProbs; // (L, B, NH, T, T) scores after softmax = percentages (att)
    float* m_pfAttProjOut; // (L, B, T, C) attention after its output projection (attproj)
    float* m_pfResidual2; // (L, B, T, C)
    float* m_pfLn2Out; // (L, B, T, C)
    float* m_pfLn2Mean; // (L, B, T)
    float* m_pfLn2Rstd; // (L, B, T)
    float* m_pfFcHidden; // (L, B, T, 4*C) MLP hidden layer, before GELU (fch)
    float* m_pfFcHiddenGelu; // (L, B, T, 4*C) MLP hidden layer, after GELU (fch_gelu)
    float* m_pfFcProjOut; // (L, B, T, C)
    float* m_pfResidual3; // (L, B, T, C)
    float* m_pfFinalLnOut; // (B, T, C)
    float* m_pfFinalLnMean; // (B, T)
    float* m_pfFinalLnRstd; // (B, T)
    float* m_pfLogits; // (B, T, Vp) raw score for every possible next token
    float* m_pfProbs; // (B, T, Vp) the same scores turned into probabilities
    float* m_pfLosses; // (B, T) the loss at every position
} GPT2_ActivationTensors;

// How many floats each activation tensor needs for a given batch size and sequence length.
void GPT2_FillInActivationSizes(size_t* pnActSizes,
                                GPT2_Config oConfig,
                                int nBatchSize,
                                int nSeqLen)
{
    size_t nChannels = oConfig.m_nChannels;
    size_t nNumHeads = oConfig.m_nNumHeads;
    size_t nNumLayers = oConfig.m_nNumLayers;
    size_t nPaddedVocabSize = oConfig.m_nPaddedVocabSize;
    pnActSizes[0] = nBatchSize * nSeqLen * nChannels; // encoded
    pnActSizes[1] = nNumLayers * nBatchSize * nSeqLen * nChannels; // ln1
    pnActSizes[2] = nNumLayers * nBatchSize * nSeqLen; // ln1_mean
    pnActSizes[3] = nNumLayers * nBatchSize * nSeqLen; // ln1_rstd
    pnActSizes[4] = nNumLayers * nBatchSize * nSeqLen * 3 * nChannels; // qkv
    pnActSizes[5] = nNumLayers * nBatchSize * nSeqLen * nChannels; // atty
    pnActSizes[6] = nNumLayers * nBatchSize * nNumHeads * nSeqLen * nSeqLen; // preatt
    pnActSizes[7] = nNumLayers * nBatchSize * nNumHeads * nSeqLen * nSeqLen; // att
    pnActSizes[8] = nNumLayers * nBatchSize * nSeqLen * nChannels; // attproj
    pnActSizes[9] = nNumLayers * nBatchSize * nSeqLen * nChannels; // residual2
    pnActSizes[10] = nNumLayers * nBatchSize * nSeqLen * nChannels; // ln2
    pnActSizes[11] = nNumLayers * nBatchSize * nSeqLen; // ln2_mean
    pnActSizes[12] = nNumLayers * nBatchSize * nSeqLen; // ln2_rstd
    pnActSizes[13] = nNumLayers * nBatchSize * nSeqLen * 4 * nChannels; // fch
    pnActSizes[14] = nNumLayers * nBatchSize * nSeqLen * 4 * nChannels; // fch_gelu
    pnActSizes[15] = nNumLayers * nBatchSize * nSeqLen * nChannels; // fcproj
    pnActSizes[16] = nNumLayers * nBatchSize * nSeqLen * nChannels; // residual3
    pnActSizes[17] = nBatchSize * nSeqLen * nChannels; // lnf
    pnActSizes[18] = nBatchSize * nSeqLen; // lnf_mean
    pnActSizes[19] = nBatchSize * nSeqLen; // lnf_rstd
    pnActSizes[20] = nBatchSize * nSeqLen * nPaddedVocabSize; // logits
    pnActSizes[21] = nBatchSize * nSeqLen * nPaddedVocabSize; // probs
    pnActSizes[22] = nBatchSize * nSeqLen; // losses
}

// same trick as for the parameters: one big block, each tensor points into it.
float* GPT2_pfMallocAndPointActivations(GPT2_ActivationTensors* poActs, size_t* pnActSizes)
{
    size_t nNumActivations = 0;
    for (size_t i = 0; i < c_nNumActivationTensors; i++)
    {
        nNumActivations += pnActSizes[i];
    }
    float* pfActsMemory = (float*)mallocCheck(nNumActivations * sizeof(float));
    float** appfPtrs[] = {
        &poActs->m_pfEncoded, &poActs->m_pfLn1Out, &poActs->m_pfLn1Mean, &poActs->m_pfLn1Rstd, &poActs->m_pfQkvOut, &poActs->m_pfAttMixed,
        &poActs->m_pfAttScores, &poActs->m_pfAttProbs, &poActs->m_pfAttProjOut, &poActs->m_pfResidual2, &poActs->m_pfLn2Out, &poActs->m_pfLn2Mean,
        &poActs->m_pfLn2Rstd, &poActs->m_pfFcHidden, &poActs->m_pfFcHiddenGelu, &poActs->m_pfFcProjOut, &poActs->m_pfResidual3, &poActs->m_pfFinalLnOut,
        &poActs->m_pfFinalLnMean, &poActs->m_pfFinalLnRstd, &poActs->m_pfLogits, &poActs->m_pfProbs, &poActs->m_pfLosses};
    float* pfActsMemoryIterator = pfActsMemory;
    for (size_t i = 0; i < c_nNumActivationTensors; i++)
    {
        *(appfPtrs[i]) = pfActsMemoryIterator;
        pfActsMemoryIterator += pnActSizes[i];
    }
    return pfActsMemory;
}

// The whole model in one struct: settings, weights, gradients, optimizer memory and activations.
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
    // buffers for the AdamW optimizer: one running average of the gradients (momentum)
    // and one of the squared gradients (variance), one slot per parameter
    float* m_pfAdamMomentumMemory;
    float* m_pfAdamVarianceMemory;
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

// Load a model from a checkpoint file. The file starts with a 256-int header
// (magic number, version, then the size settings), followed by all weights as floats.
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
    size_t nMaxSeqLen, nVocabSize, nPaddedVocabSize, nNumLayers, nNumHeads, nChannels; // size_t to prevent int overflow
    poModel->m_oConfig.m_nMaxSeqLen = nMaxSeqLen = anModelHeader[2];
    poModel->m_oConfig.m_nVocabSize = nVocabSize = anModelHeader[3];
    poModel->m_oConfig.m_nNumLayers = nNumLayers = anModelHeader[4];
    poModel->m_oConfig.m_nNumHeads = nNumHeads = anModelHeader[5];
    poModel->m_oConfig.m_nChannels = nChannels = anModelHeader[6];
    poModel->m_oConfig.m_nPaddedVocabSize = nPaddedVocabSize = anModelHeader[7];
    printf("[GPT-2]\n");
    printf("max_seq_len: %zu\n", nMaxSeqLen);
    printf("vocab_size: %zu\n", nVocabSize);
    printf("padded_vocab_size: %zu\n", nPaddedVocabSize);
    printf("num_layers: %zu\n", nNumLayers);
    printf("num_heads: %zu\n", nNumHeads);
    printf("channels: %zu\n", nChannels);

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
    poModel->m_pfAdamMomentumMemory = NULL;
    poModel->m_pfAdamVarianceMemory = NULL;
    poModel->m_pfGradsActsMemory = NULL;
    poModel->m_pnInputs = NULL;
    poModel->m_pnTargets = NULL;
    poModel->m_nBatchSize = 0;
    poModel->m_nSeqLen = 0;
    poModel->m_fMeanLoss = -1.0f; // -1.0f will designate no loss
}

// FORWARD PASS: push a batch of token ids through the whole model and get, for every
// position, a probability for each possible next token. If targets (the true next tokens)
// are given, it also computes the loss.
// One transformer layer is: layer norm -> attention -> add residual -> layer norm -> MLP -> add residual.
void GPT2_Forward(GPT2* poModel,
                  int* pnInputs,
                  int* pnTargets,
                  size_t nBatchSize,
                  size_t nSeqLen)
{
    // targets are optional and could be NULL

    // ensure the model was initialized or error out
    if (poModel->m_pfParamsMemory == NULL)
    {
        printf("Error: model was not initialized properly.\n");
        exit(1);
    }

    // convenience parameters (size_t to help prevent int overflow)
    size_t nVocabSize = poModel->m_oConfig.m_nVocabSize;
    size_t nPaddedVocabSize = poModel->m_oConfig.m_nPaddedVocabSize;
    size_t nNumLayers = poModel->m_oConfig.m_nNumLayers;
    size_t nNumHeads = poModel->m_oConfig.m_nNumHeads;
    size_t nChannels = poModel->m_oConfig.m_nChannels;

    // validate inputs, all indices must be in the range [0, V)
    for (int i = 0; i < nBatchSize * nSeqLen; i++)
    {
        assert(0 <= pnInputs[i] && pnInputs[i] < nVocabSize);
        if (pnTargets != NULL)
        {
            assert(0 <= pnTargets[i] && pnTargets[i] < nVocabSize);
        }
    }

    // allocate space for all the activations if needed (done here, lazily)
    if (poModel->m_pfActsMemory == NULL)
    {
        // record the current B,T as well
        poModel->m_nBatchSize = nBatchSize;
        poModel->m_nSeqLen = nSeqLen;
        // and now allocate the space
        GPT2_FillInActivationSizes(poModel->m_anActSizes, poModel->m_oConfig, nBatchSize, nSeqLen);
        size_t nNumActivations = 0;
        for (size_t i = 0; i < c_nNumActivationTensors; i++)
        {
            nNumActivations += poModel->m_anActSizes[i];
        }
        printf("num_activations: %zu\n", nNumActivations);
        poModel->m_nNumActivations = nNumActivations;
        poModel->m_pfActsMemory = GPT2_pfMallocAndPointActivations(&poModel->m_oActs, poModel->m_anActSizes);
        // also create memory for caching inputs and targets
        poModel->m_pnInputs = (int*)mallocCheck(nBatchSize * nSeqLen * sizeof(int));
        poModel->m_pnTargets = (int*)mallocCheck(nBatchSize * nSeqLen * sizeof(int)); // might be unused if we never have targets but it's small
    }
    else
    {
        // validate B,T is consistent with how we've allocated the memory before
        // in principle we could get more clever here in the future, for now this is safest
        if (nBatchSize != poModel->m_nBatchSize || nSeqLen != poModel->m_nSeqLen)
        {
            printf("Model: B=%d T=%d, Desired: B=%d T=%d\n", poModel->m_nBatchSize, poModel->m_nSeqLen, (int)nBatchSize, (int)nSeqLen);
            exit(EXIT_FAILURE);
        }
    }

    // cache the inputs/targets
    memcpy(poModel->m_pnInputs, pnInputs, nBatchSize * nSeqLen * sizeof(int));
    if (pnTargets != NULL)
    {
        memcpy(poModel->m_pnTargets, pnTargets, nBatchSize * nSeqLen * sizeof(int));
    }

    // forward pass
    GPT2_ParameterTensors oParams = poModel->m_oParams; // for brevity
    GPT2_ActivationTensors oActs = poModel->m_oActs;
    float* pfResidual;
    Encoder_Forward(oActs.m_pfEncoded, pnInputs, oParams.m_pfTokenEmbed, oParams.m_pfPosEmbed, nBatchSize, nSeqLen, nChannels); // encoding goes into residual[0]
    for (int nLayer = 0; nLayer < nNumLayers; nLayer++)
    {

        pfResidual = nLayer == 0 ? oActs.m_pfEncoded : oActs.m_pfResidual3 + (nLayer - 1) * nBatchSize * nSeqLen * nChannels;

        // get the pointers of the weights for this layer
        float* pfLn1Weight = oParams.m_pfLn1Weight + nLayer * nChannels;
        float* pfLn1Bias = oParams.m_pfLn1Bias + nLayer * nChannels;
        float* pfQkvWeight = oParams.m_pfQkvWeight + nLayer * 3 * nChannels * nChannels;
        float* pfQkvBias = oParams.m_pfQkvBias + nLayer * 3 * nChannels;
        float* pfAttProjWeight = oParams.m_pfAttProjWeight + nLayer * nChannels * nChannels;
        float* pfAttProjBias = oParams.m_pfAttProjBias + nLayer * nChannels;
        float* pfLn2Weight = oParams.m_pfLn2Weight + nLayer * nChannels;
        float* pfLn2Bias = oParams.m_pfLn2Bias + nLayer * nChannels;
        float* pfFcWeight = oParams.m_pfFcWeight + nLayer * 4 * nChannels * nChannels;
        float* pfFcBias = oParams.m_pfFcBias + nLayer * 4 * nChannels;
        float* pfFcProjWeight = oParams.m_pfFcProjWeight + nLayer * nChannels * 4 * nChannels;
        float* pfFcProjBias = oParams.m_pfFcProjBias + nLayer * nChannels;

        // get the pointers of the activations for this layer
        float* pfLn1Out = oActs.m_pfLn1Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn1Mean = oActs.m_pfLn1Mean + nLayer * nBatchSize * nSeqLen;
        float* pfLn1Rstd = oActs.m_pfLn1Rstd + nLayer * nBatchSize * nSeqLen;
        float* pfQkvOut = oActs.m_pfQkvOut + nLayer * nBatchSize * nSeqLen * 3 * nChannels;
        float* pfAttMixed = oActs.m_pfAttMixed + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfAttScores = oActs.m_pfAttScores + nLayer * nBatchSize * nNumHeads * nSeqLen * nSeqLen;
        float* pfAttProbs = oActs.m_pfAttProbs + nLayer * nBatchSize * nNumHeads * nSeqLen * nSeqLen;
        float* pfAttProjOut = oActs.m_pfAttProjOut + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfResidual2 = oActs.m_pfResidual2 + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn2Out = oActs.m_pfLn2Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn2Mean = oActs.m_pfLn2Mean + nLayer * nBatchSize * nSeqLen;
        float* pfLn2Rstd = oActs.m_pfLn2Rstd + nLayer * nBatchSize * nSeqLen;
        float* pfFcHidden = oActs.m_pfFcHidden + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        float* pfFcHiddenGelu = oActs.m_pfFcHiddenGelu + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        float* pfFcProjOut = oActs.m_pfFcProjOut + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfResidual3 = oActs.m_pfResidual3 + nLayer * nBatchSize * nSeqLen * nChannels;

        // now do the forward pass for this layer
        // attention block: normalize, make Q/K/V, attend, project, add back to the residual stream
        LayerNorm_Forward(pfLn1Out, pfLn1Mean, pfLn1Rstd, pfResidual, pfLn1Weight, pfLn1Bias, nBatchSize, nSeqLen, nChannels);
        Matmul_Forward(pfQkvOut, pfLn1Out, pfQkvWeight, pfQkvBias, nBatchSize, nSeqLen, nChannels, 3 * nChannels);
        Attention_Forward(pfAttMixed, pfAttScores, pfAttProbs, pfQkvOut, nBatchSize, nSeqLen, nChannels, nNumHeads);
        Matmul_Forward(pfAttProjOut, pfAttMixed, pfAttProjWeight, pfAttProjBias, nBatchSize, nSeqLen, nChannels, nChannels);
        Residual_Forward(pfResidual2, pfResidual, pfAttProjOut, nBatchSize * nSeqLen * nChannels);
        // MLP block: normalize, expand to 4*C, bend with GELU, shrink back to C, add to the residual stream
        LayerNorm_Forward(pfLn2Out, pfLn2Mean, pfLn2Rstd, pfResidual2, pfLn2Weight, pfLn2Bias, nBatchSize, nSeqLen, nChannels);
        Matmul_Forward(pfFcHidden, pfLn2Out, pfFcWeight, pfFcBias, nBatchSize, nSeqLen, nChannels, 4 * nChannels);
        Gelu_Forward(pfFcHiddenGelu, pfFcHidden, nBatchSize * nSeqLen * 4 * nChannels);
        Matmul_Forward(pfFcProjOut, pfFcHiddenGelu, pfFcProjWeight, pfFcProjBias, nBatchSize, nSeqLen, 4 * nChannels, nChannels);
        Residual_Forward(pfResidual3, pfResidual2, pfFcProjOut, nBatchSize * nSeqLen * nChannels);
    }
    pfResidual = oActs.m_pfResidual3 + (nNumLayers - 1) * nBatchSize * nSeqLen * nChannels; // last residual is in residual3
    // after the last layer: one more layer norm, then multiply by the token embedding table
    // (re-used as the output layer) to get a score for every token, then softmax to probabilities
    LayerNorm_Forward(oActs.m_pfFinalLnOut, oActs.m_pfFinalLnMean, oActs.m_pfFinalLnRstd, pfResidual, oParams.m_pfFinalLnWeight, oParams.m_pfFinalLnBias, nBatchSize, nSeqLen, nChannels);
    Matmul_Forward(oActs.m_pfLogits, oActs.m_pfFinalLnOut, oParams.m_pfTokenEmbed, NULL, nBatchSize, nSeqLen, nChannels, nPaddedVocabSize);
    Softmax_Forward(oActs.m_pfProbs, oActs.m_pfLogits, nBatchSize, nSeqLen, nVocabSize, nPaddedVocabSize);

    // also forward the cross-entropy loss function if we have the targets
    if (pnTargets != NULL)
    {
        CrossEntropy_Forward(poModel->m_oActs.m_pfLosses, poModel->m_oActs.m_pfProbs, pnTargets, nBatchSize, nSeqLen, nPaddedVocabSize);
        // for convenience also evaluate the mean loss
        float fMeanLoss = 0.0f;
        for (int i = 0; i < nBatchSize * nSeqLen; i++)
        {
            fMeanLoss += poModel->m_oActs.m_pfLosses[i];
        }
        fMeanLoss /= nBatchSize * nSeqLen;
        poModel->m_fMeanLoss = fMeanLoss;
    }
    else
    {
        // if we don't have targets, we don't have a loss
        poModel->m_fMeanLoss = -1.0f;
    }
}

// Set all the gradients back to zero before a new backward pass (they accumulate with +=).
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

// BACKWARD PASS: go through the model in reverse and work out, for every weight, how much
// the loss would change if that weight changed a little. Those are the gradients.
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
    size_t nBatchSize = poModel->m_nBatchSize;
    size_t nSeqLen = poModel->m_nSeqLen;
    size_t nVocabSize = poModel->m_oConfig.m_nVocabSize;
    size_t nPaddedVocabSize = poModel->m_oConfig.m_nPaddedVocabSize;
    size_t nNumLayers = poModel->m_oConfig.m_nNumLayers;
    size_t nNumHeads = poModel->m_oConfig.m_nNumHeads;
    size_t nChannels = poModel->m_oConfig.m_nChannels;

    // backward pass: go in the reverse order of the forward pass, and call backward() functions
    GPT2_ParameterTensors oParams = poModel->m_oParams; // for brevity
    GPT2_ParameterTensors oGrads = poModel->m_oGrads;
    GPT2_ActivationTensors oActs = poModel->m_oActs;
    GPT2_ActivationTensors oGradsActs = poModel->m_oGradsActs;

    // we kick off the chain rule by filling in dlosses with 1.0f/(B*T)
    // technically this is a small, inline backward() pass of calculating
    // total, final loss as the mean over all losses over all (B,T) positions in the batch
    float fDLossMean = 1.0f / (nBatchSize * nSeqLen);
    for (int i = 0; i < nBatchSize * nSeqLen; i++)
    {
        oGradsActs.m_pfLosses[i] = fDLossMean;
    }

    CrossEntropySoftmax_Backward(oGradsActs.m_pfLogits, oGradsActs.m_pfLosses, oActs.m_pfProbs, poModel->m_pnTargets, nBatchSize, nSeqLen, nVocabSize, nPaddedVocabSize);
    Matmul_Backward(oGradsActs.m_pfFinalLnOut, oGrads.m_pfTokenEmbed, NULL, oGradsActs.m_pfLogits, oActs.m_pfFinalLnOut, oParams.m_pfTokenEmbed, nBatchSize, nSeqLen, nChannels, nPaddedVocabSize);
    float* pfResidual = oActs.m_pfResidual3 + (nNumLayers - 1) * nBatchSize * nSeqLen * nChannels; // last layer's residual
    float* pfDResidual = oGradsActs.m_pfResidual3 + (nNumLayers - 1) * nBatchSize * nSeqLen * nChannels; // write to last layer's residual
    LayerNorm_Backward(pfDResidual, oGrads.m_pfFinalLnWeight, oGrads.m_pfFinalLnBias, oGradsActs.m_pfFinalLnOut, pfResidual, oParams.m_pfFinalLnWeight, oActs.m_pfFinalLnMean, oActs.m_pfFinalLnRstd, nBatchSize, nSeqLen, nChannels);

    for (int nLayer = nNumLayers - 1; nLayer >= 0; nLayer--)
    {

        pfResidual = nLayer == 0 ? oActs.m_pfEncoded : oActs.m_pfResidual3 + (nLayer - 1) * nBatchSize * nSeqLen * nChannels;
        pfDResidual = nLayer == 0 ? oGradsActs.m_pfEncoded : oGradsActs.m_pfResidual3 + (nLayer - 1) * nBatchSize * nSeqLen * nChannels;

        // get the pointers of the weights for this layer
        float* pfLn1Weight = oParams.m_pfLn1Weight + nLayer * nChannels;
        float* pfQkvWeight = oParams.m_pfQkvWeight + nLayer * 3 * nChannels * nChannels;
        float* pfAttProjWeight = oParams.m_pfAttProjWeight + nLayer * nChannels * nChannels;
        float* pfLn2Weight = oParams.m_pfLn2Weight + nLayer * nChannels;
        float* pfFcWeight = oParams.m_pfFcWeight + nLayer * 4 * nChannels * nChannels;
        float* pfFcProjWeight = oParams.m_pfFcProjWeight + nLayer * nChannels * 4 * nChannels;
        // get the pointers of the gradients of the weights for this layer
        float* pfDLn1Weight = oGrads.m_pfLn1Weight + nLayer * nChannels;
        float* pfDLn1Bias = oGrads.m_pfLn1Bias + nLayer * nChannels;
        float* pfDQkvWeight = oGrads.m_pfQkvWeight + nLayer * 3 * nChannels * nChannels;
        float* pfDQkvBias = oGrads.m_pfQkvBias + nLayer * 3 * nChannels;
        float* pfDAttProjWeight = oGrads.m_pfAttProjWeight + nLayer * nChannels * nChannels;
        float* pfDAttProjBias = oGrads.m_pfAttProjBias + nLayer * nChannels;
        float* pfDLn2Weight = oGrads.m_pfLn2Weight + nLayer * nChannels;
        float* pfDLn2Bias = oGrads.m_pfLn2Bias + nLayer * nChannels;
        float* pfDFcWeight = oGrads.m_pfFcWeight + nLayer * 4 * nChannels * nChannels;
        float* pfDFcBias = oGrads.m_pfFcBias + nLayer * 4 * nChannels;
        float* pfDFcProjWeight = oGrads.m_pfFcProjWeight + nLayer * nChannels * 4 * nChannels;
        float* pfDFcProjBias = oGrads.m_pfFcProjBias + nLayer * nChannels;
        // get the pointers of the activations for this layer
        float* pfLn1Out = oActs.m_pfLn1Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn1Mean = oActs.m_pfLn1Mean + nLayer * nBatchSize * nSeqLen;
        float* pfLn1Rstd = oActs.m_pfLn1Rstd + nLayer * nBatchSize * nSeqLen;
        float* pfQkvOut = oActs.m_pfQkvOut + nLayer * nBatchSize * nSeqLen * 3 * nChannels;
        float* pfAttMixed = oActs.m_pfAttMixed + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfAttProbs = oActs.m_pfAttProbs + nLayer * nBatchSize * nNumHeads * nSeqLen * nSeqLen;
        float* pfResidual2 = oActs.m_pfResidual2 + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn2Out = oActs.m_pfLn2Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfLn2Mean = oActs.m_pfLn2Mean + nLayer * nBatchSize * nSeqLen;
        float* pfLn2Rstd = oActs.m_pfLn2Rstd + nLayer * nBatchSize * nSeqLen;
        float* pfFcHidden = oActs.m_pfFcHidden + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        float* pfFcHiddenGelu = oActs.m_pfFcHiddenGelu + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        // get the pointers of the gradients of the activations for this layer
        float* pfDLn1Out = oGradsActs.m_pfLn1Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDQkvOut = oGradsActs.m_pfQkvOut + nLayer * nBatchSize * nSeqLen * 3 * nChannels;
        float* pfDAttMixed = oGradsActs.m_pfAttMixed + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDAttScores = oGradsActs.m_pfAttScores + nLayer * nBatchSize * nNumHeads * nSeqLen * nSeqLen;
        float* pfDAttProbs = oGradsActs.m_pfAttProbs + nLayer * nBatchSize * nNumHeads * nSeqLen * nSeqLen;
        float* pfDAttProjOut = oGradsActs.m_pfAttProjOut + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDResidual2 = oGradsActs.m_pfResidual2 + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDLn2Out = oGradsActs.m_pfLn2Out + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDFcHidden = oGradsActs.m_pfFcHidden + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        float* pfDFcHiddenGelu = oGradsActs.m_pfFcHiddenGelu + nLayer * nBatchSize * nSeqLen * 4 * nChannels;
        float* pfDFcProjOut = oGradsActs.m_pfFcProjOut + nLayer * nBatchSize * nSeqLen * nChannels;
        float* pfDResidual3 = oGradsActs.m_pfResidual3 + nLayer * nBatchSize * nSeqLen * nChannels;

        // backprop this layer: the same steps as the forward pass, in the opposite order
        Residual_Backward(pfDResidual2, pfDFcProjOut, pfDResidual3, nBatchSize * nSeqLen * nChannels);
        Matmul_Backward(pfDFcHiddenGelu, pfDFcProjWeight, pfDFcProjBias, pfDFcProjOut, pfFcHiddenGelu, pfFcProjWeight, nBatchSize, nSeqLen, 4 * nChannels, nChannels);
        Gelu_Backward(pfDFcHidden, pfFcHidden, pfDFcHiddenGelu, nBatchSize * nSeqLen * 4 * nChannels);
        Matmul_Backward(pfDLn2Out, pfDFcWeight, pfDFcBias, pfDFcHidden, pfLn2Out, pfFcWeight, nBatchSize, nSeqLen, nChannels, 4 * nChannels);
        LayerNorm_Backward(pfDResidual2, pfDLn2Weight, pfDLn2Bias, pfDLn2Out, pfResidual2, pfLn2Weight, pfLn2Mean, pfLn2Rstd, nBatchSize, nSeqLen, nChannels);
        Residual_Backward(pfDResidual, pfDAttProjOut, pfDResidual2, nBatchSize * nSeqLen * nChannels);
        Matmul_Backward(pfDAttMixed, pfDAttProjWeight, pfDAttProjBias, pfDAttProjOut, pfAttMixed, pfAttProjWeight, nBatchSize, nSeqLen, nChannels, nChannels);
        Attention_Backward(pfDQkvOut, pfDAttScores, pfDAttProbs, pfDAttMixed, pfQkvOut, pfAttProbs, nBatchSize, nSeqLen, nChannels, nNumHeads);
        Matmul_Backward(pfDLn1Out, pfDQkvWeight, pfDQkvBias, pfDQkvOut, pfLn1Out, pfQkvWeight, nBatchSize, nSeqLen, nChannels, 3 * nChannels);
        LayerNorm_Backward(pfDResidual, pfDLn1Weight, pfDLn1Bias, pfDLn1Out, pfResidual, pfLn1Weight, pfLn1Mean, pfLn1Rstd, nBatchSize, nSeqLen, nChannels);
    }
    Encoder_Backward(oGrads.m_pfTokenEmbed, oGrads.m_pfPosEmbed, oGradsActs.m_pfEncoded, poModel->m_pnInputs, nBatchSize, nSeqLen, nChannels);
}

// ADAMW UPDATE: nudge every weight a little in the direction that lowers the loss.
// AdamW keeps a running average of the gradient (momentum) and of the squared gradient,
// which gives each weight its own sensible step size. Weight decay slowly shrinks weights
// toward zero to keep them from growing too large.
void GPT2_Update(GPT2* poModel,
                 float fLearningRate,
                 float fBeta1,
                 float fBeta2,
                 float fEps,
                 float fWeightDecay,
                 int nTimeStep)
{
    // reference: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html

    // lazily allocate the memory for the momentum and variance buffers
    if (poModel->m_pfAdamMomentumMemory == NULL)
    {
        poModel->m_pfAdamMomentumMemory = (float*)calloc(poModel->m_nNumParameters, sizeof(float));
        poModel->m_pfAdamVarianceMemory = (float*)calloc(poModel->m_nNumParameters, sizeof(float));
    }

    for (size_t i = 0; i < poModel->m_nNumParameters; i++)
    {
        float fParam = poModel->m_pfParamsMemory[i];
        float fGrad = poModel->m_pfGradsMemory[i];

        // update the first moment (momentum)
        float fMomentum = fBeta1 * poModel->m_pfAdamMomentumMemory[i] + (1.0f - fBeta1) * fGrad;
        // update the second moment (RMSprop)
        float fSecondMoment = fBeta2 * poModel->m_pfAdamVarianceMemory[i] + (1.0f - fBeta2) * fGrad * fGrad;
        // bias-correct both moments
        float fMomentumHat = fMomentum / (1.0f - powf(fBeta1, nTimeStep));
        float fSecondMomentHat = fSecondMoment / (1.0f - powf(fBeta2, nTimeStep));

        // update
        poModel->m_pfAdamMomentumMemory[i] = fMomentum;
        poModel->m_pfAdamVarianceMemory[i] = fSecondMoment;
        poModel->m_pfParamsMemory[i] -= fLearningRate * (fMomentumHat / (sqrtf(fSecondMomentHat) + fEps) + fWeightDecay * fParam);
    }
}

void GPT2_Free(GPT2* poModel)
{
    free(poModel->m_pfParamsMemory);
    free(poModel->m_pfGradsMemory);
    free(poModel->m_pfAdamMomentumMemory);
    free(poModel->m_pfAdamVarianceMemory);
    free(poModel->m_pfActsMemory);
    free(poModel->m_pfGradsActsMemory);
    free(poModel->m_pnInputs);
    free(poModel->m_pnTargets);
}

#ifndef TESTING
// if we are TESTING (see test_gpt2.c), we'll skip the int main below
// ----------------------------------------------------------------------------
// sampler: picks the next token at random, weighted by the model's probabilities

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
                        int nNumProbs,
                        float fCoin)
{
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from Sampler_fRandomF32()
    float fCdf = 0.0f;
    for (int i = 0; i < nNumProbs; i++)
    {
        fCdf += pfProbabilities[i];
        if (fCoin < fCdf)
        {
            return i;
        }
    }
    return nNumProbs - 1; // in case of rounding errors
}

// ----------------------------------------------------------------------------
// main training loop
// Settings are hard-coded: batch of 4 sequences of 64 tokens, 41 steps, learning rate 1e-4.
int main()
{

    // 1. load the GPT-2 model (the weights) from a checkpoint file
    GPT2 oModel;
    GPT2_BuildFromCheckpoint(&oModel, "gpt2_124M.bin");

    // 2. set up the data loaders. They hand us batches of token ids: "inputs" is a run of tokens,
    // "targets" is the same run shifted by one, so targets[i] is the token that comes after inputs[i].
    // build the DataLoaders from tokens files. for now use tiny_shakespeare if available, else tiny_stories
    const char* strTinyStoriesTrain = "dev/data/tinystories/TinyStories_train.bin";
    const char* strTinyStoriesVal = "dev/data/tinystories/TinyStories_val.bin";
    const char* strTinyShakespeareTrain = "dev/data/tinyshakespeare/tiny_shakespeare_train.bin";
    const char* strTinyShakespeareVal = "dev/data/tinyshakespeare/tiny_shakespeare_val.bin";
    const char* strTrainTokens = access(strTinyShakespeareTrain, F_OK) != -1 ? strTinyShakespeareTrain : strTinyStoriesTrain;
    const char* strValTokens = access(strTinyShakespeareVal, F_OK) != -1 ? strTinyShakespeareVal : strTinyStoriesVal;
    int nBatchSize = 4; // batch size 4 (i.e. 4 independent token sequences will be trained on)
    int nSeqLen = 64; // sequence length 64 (i.e. each sequence is 64 tokens long). must be <= maxT, which is 1024 for GPT-2
    DataLoader oTrainLoader, oValLoader;
    dataloader_init(&oTrainLoader, strTrainTokens, nBatchSize, nSeqLen, 0, 1, 1);
    dataloader_init(&oValLoader, strValTokens, nBatchSize, nSeqLen, 0, 1, 0);
    printf("train dataset num_batches: %zu\n", oTrainLoader.num_tokens / (nBatchSize * nSeqLen));
    printf("val dataset num_batches: %zu\n", oValLoader.num_tokens / (nBatchSize * nSeqLen));
    int nValNumBatches = 5;

    // 3. the tokenizer turns token ids back into readable text (only used when printing samples)
    Tokenizer oTokenizer;
    tokenizer_init(&oTokenizer, "gpt2_tokenizer.bin");

    // some memory for generating samples from the model
    uint64_t nRngState = 1337;
    int* pnGenTokens = (int*)mallocCheck(nBatchSize * nSeqLen * sizeof(int));
    const int nNumGenSteps = 64; // number of steps of inference we will do

    // 4. the training loop: 41 steps (0..40), each one batch of data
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
                GPT2_Forward(&oModel, oValLoader.inputs, oValLoader.targets, nBatchSize, nSeqLen);
                fValLoss += oModel.m_fMeanLoss;
            }
            fValLoss /= nValNumBatches;
            printf("val loss %f\n", fValLoss);
        }

        // once in a while do model inference to print generated text
        if (nStep > 0 && nStep % 20 == 0)
        {
            // fill up pnGenTokens with the GPT2_EOT, which kicks off the generation
            for (int i = 0; i < nBatchSize * nSeqLen; ++i)
            {
                pnGenTokens[i] = oTokenizer.eot_token;
            }
            // now sample from the model autoregressively
            printf("generating:\n---\n");
            for (int nPos = 1; nPos < nNumGenSteps; nPos++)
            {
                // note that inference is very wasteful here because for each token
                // we re-calculate the forward pass for all of (B,T) positions from scratch
                // but the inference here is just for sanity checking anyway
                // and we can maybe optimize a bit more later, with careful tests
                GPT2_Forward(&oModel, pnGenTokens, NULL, nBatchSize, nSeqLen);
                // furthermore, below we're only using b=0 (i.e. the first row) of all B rows
                // we're in principle running B "inference streams" in parallel here
                // but only using position 0
                // get the Vp-dimensional vector probs[0, t-1, :]
                float* pfProbs = oModel.m_oActs.m_pfProbs + (nPos - 1) * oModel.m_oConfig.m_nPaddedVocabSize;
                float fCoin = Sampler_fRandomF32(&nRngState);
                // note we're only sampling from the first V elements, ignoring padding
                // (the probabilities in the padded region should be zero anyway)
                int nNextToken = Sampler_nSampleMult(pfProbs, oModel.m_oConfig.m_nVocabSize, fCoin);
                pnGenTokens[nPos] = nNextToken;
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

        // do a training step:
        //   forward (guess + loss) -> zero the gradients -> backward (gradients) -> AdamW update
        clock_gettime(CLOCK_MONOTONIC, &oStart);
        dataloader_next_batch(&oTrainLoader);
        GPT2_Forward(&oModel, oTrainLoader.inputs, oTrainLoader.targets, nBatchSize, nSeqLen);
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
