/*
train_gpt2_mini.c: the smallest GPT-2-style model that still has every important part.

It is a teaching version of train_gpt2.c. Same ideas, much less code:
  - tiny model: 2 layers, 32 numbers per token, 4 attention heads
  - tiny "tokenizer": one token per character (the vocabulary is just the characters in the text)
  - tiny training text: a few KB of text built into this file (or pass your own text file)
  - one sequence at a time, plain loops, no OpenMP, no checkpoint files, no data files

Build and run (needs only a C compiler and the math library):
    gcc -O2 train_gpt2_mini.c -o train_gpt2_mini -lm
    ./train_gpt2_mini                (trains on the built-in text)
    ./train_gpt2_mini mytext.txt     (trains on your own text file instead, first 20 KB used)

What happens when you run it:
  1. Turn the text into token ids (a = 0, b = 1, ...).
  2. Make a model with small random weights.
  3. Repeat: take a few random snippets, run the forward pass (guess the next character at
     every position), measure the loss (how wrong), run the backward pass (find out which
     weights were responsible), and let AdamW nudge the weights.
  4. Print the loss as it goes down, then let the model write some text of its own.

Names follow the same LiteOrbit-style conventions as train_gpt2.c:
  f = float, n = integer/count, a = array, p = pointer (pf = float*, pn = int*),
  o = struct object, m_ = struct field, c_ = constant, Thing_Action = function.
  A leading D means "gradient of" (how much the loss changes if that number changes a little).

Shape letters in comments: T = c_nSeqLen (tokens per snippet), C = c_nChannels (numbers per token),
NH = number of heads, hs = head size (C / NH), L = c_nNumLayers, V = vocabulary size.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

// ----------------------------------------------------------------------------
// settings. Everything is fixed at compile time so the arrays below can have real shapes.

#define c_nNumLayers 2 // how many transformer layers (blocks) are stacked
#define c_nChannels 32 // how many numbers describe one token (the "embedding size")
#define c_nNumHeads 4 // attention heads per layer
#define c_nHeadSize (c_nChannels / c_nNumHeads) // numbers per head
#define c_nSeqLen 32 // how many tokens the model sees at once (its memory)
#define c_nMaxVocab 128 // room for up to 128 different characters
#define c_nBatchSize 4 // snippets per training step (gradients are averaged over them)
#define c_nNumSteps 3000 // training steps
#define c_fLearningRate 3e-3f // starting step size for AdamW (it is lowered to 10% by the end)
#define c_nMaxTextBytes 20000 // we only read this much of the text

// ----------------------------------------------------------------------------
// the text we train on (a short made-up story with a lot of repetition, so a tiny model can learn it)

static const char* c_strBuiltInText =
    "the little robot lived in a small house at the edge of a quiet town.\n"
    "every morning the little robot woke up, drank a cup of oil, and looked out of the window.\n"
    "the sun came up over the hills, and the birds began to sing.\n"
    "\"good morning, sun,\" said the little robot. \"good morning, birds.\"\n"
    "then the little robot put on a yellow hat and walked down to the river.\n"
    "at the river lived a friendly frog named finn. finn sat on a big green leaf and watched the water.\n"
    "\"good morning, little robot,\" said finn. \"will you play with me today?\"\n"
    "\"yes,\" said the little robot. \"i would like that very much.\"\n"
    "so the little robot and finn played by the river all morning.\n"
    "they threw small stones into the water and counted the circles. one, two, three, four circles.\n"
    "they raced twigs down the river and cheered for the fastest one.\n"
    "when the sun was high, the little robot grew hungry, and so did finn.\n"
    "\"let us have lunch,\" said the little robot. \"i have bread and a little jam.\"\n"
    "\"i like jam,\" said finn, and he smiled a big green smile.\n"
    "they sat together on the leaf and shared the bread and the jam.\n"
    "after lunch a gray cloud rolled over the hills, and it began to rain.\n"
    "\"oh no,\" said the little robot. \"the rain is bad for my gears.\"\n"
    "\"come under my leaf,\" said finn. \"the rain is good for frogs, but the leaf is big enough for two.\"\n"
    "so the little robot sat under the big green leaf, and the rain tapped on it, tap tap tap.\n"
    "the rain stopped, and a rainbow stretched over the river.\n"
    "\"look at the rainbow,\" said finn. \"it has red, orange, yellow, green, blue, and purple.\"\n"
    "\"it is the most beautiful thing i have ever seen,\" said the little robot.\n"
    "they watched the rainbow until it faded away.\n"
    "in the evening the little robot said goodbye to finn and walked home.\n"
    "\"good night, finn,\" said the little robot. \"see you tomorrow.\"\n"
    "\"good night, little robot,\" said finn. \"sleep well.\"\n"
    "the little robot took off the yellow hat, drank a cup of oil, and went to bed.\n"
    "the moon came up over the hills, and the stars began to shine.\n"
    "outside, the river kept singing a quiet song, and finn kept watching the water.\n"
    "and the next morning the little robot woke up, drank a cup of oil, and looked out of the window.\n"
    "the sun came up over the hills, and the birds began to sing.\n"
    "\"good morning, sun,\" said the little robot. \"good morning, birds.\"\n"
    "then the little robot put on a yellow hat and walked down to the river, where finn was waiting.\n"
    "\"good morning, little robot,\" said finn. \"will you play with me today?\"\n"
    "and of course the answer was yes.\n";

// ----------------------------------------------------------------------------
// the tokenizer: the simplest possible one. Each different character gets its own id.

typedef struct
{
    int m_nVocabSize; // how many different characters we found
    char m_acCharOfId[c_nMaxVocab]; // id -> character
    int m_anIdOfChar[256]; // character -> id (-1 = never seen)
} Tokenizer;

// Look at the text, collect its characters in order of first appearance, and give each an id.
// Returns the text as an array of token ids (the caller frees it) and sets *pnNumTokens.
int* Tokenizer_Build(Tokenizer* poTokenizer,
                     const char* strText,
                     int* pnNumTokens)
{
    poTokenizer->m_nVocabSize = 0;
    for (int i = 0; i < 256; i++)
    {
        poTokenizer->m_anIdOfChar[i] = -1;
    }
    int nLength = (int)strlen(strText);
    int* pnTokens = (int*)malloc(nLength * sizeof(int));
    for (int i = 0; i < nLength; i++)
    {
        unsigned char ucChar = (unsigned char)strText[i];
        if (poTokenizer->m_anIdOfChar[ucChar] < 0)
        {
            if (poTokenizer->m_nVocabSize >= c_nMaxVocab)
            {
                printf("Error: more than %d different characters in the text\n", c_nMaxVocab);
                exit(1);
            }
            poTokenizer->m_anIdOfChar[ucChar] = poTokenizer->m_nVocabSize;
            poTokenizer->m_acCharOfId[poTokenizer->m_nVocabSize] = (char)ucChar;
            poTokenizer->m_nVocabSize++;
        }
        pnTokens[i] = poTokenizer->m_anIdOfChar[ucChar];
    }
    *pnNumTokens = nLength;
    return pnTokens;
}

// ----------------------------------------------------------------------------
// the model's numbers

// The parameters (weights): everything training adjusts. Same tensors as train_gpt2.c, but as
// real C arrays. A leading [c_nNumLayers] means "one copy per layer".
typedef struct
{
    float m_afTokenEmbed[c_nMaxVocab][c_nChannels]; // one row of C numbers per token (also used as the output layer)
    float m_afPosEmbed[c_nSeqLen][c_nChannels]; // one row of C numbers per position in the snippet
    float m_afLn1Weight[c_nNumLayers][c_nChannels]; // layer norm before attention: scale
    float m_afLn1Bias[c_nNumLayers][c_nChannels]; // layer norm before attention: shift
    float m_afQkvWeight[c_nNumLayers][3 * c_nChannels][c_nChannels]; // makes the query, key and value
    float m_afQkvBias[c_nNumLayers][3 * c_nChannels];
    float m_afAttProjWeight[c_nNumLayers][c_nChannels][c_nChannels]; // mixes the heads back together
    float m_afAttProjBias[c_nNumLayers][c_nChannels];
    float m_afLn2Weight[c_nNumLayers][c_nChannels]; // layer norm before the MLP
    float m_afLn2Bias[c_nNumLayers][c_nChannels];
    float m_afFcWeight[c_nNumLayers][4 * c_nChannels][c_nChannels]; // MLP: expand C -> 4C
    float m_afFcBias[c_nNumLayers][4 * c_nChannels];
    float m_afFcProjWeight[c_nNumLayers][c_nChannels][4 * c_nChannels]; // MLP: shrink 4C -> C
    float m_afFcProjBias[c_nNumLayers][c_nChannels];
    float m_afFinalLnWeight[c_nChannels]; // the last layer norm
    float m_afFinalLnBias[c_nChannels];
} Parameters;

// The activations: every intermediate result of one forward pass over one snippet of T tokens.
// We keep all of them because the backward pass needs them. This same struct type is also used to
// hold the gradients of the activations during the backward pass.
typedef struct
{
    float m_afResidual[c_nNumLayers + 1][c_nSeqLen][c_nChannels]; // the main "stream"; [0] = embeddings, [l+1] = after layer l
    float m_afResidualMid[c_nNumLayers][c_nSeqLen][c_nChannels]; // the stream in the middle of a layer (after attention)
    float m_afLn1Out[c_nNumLayers][c_nSeqLen][c_nChannels];
    float m_afLn1Mean[c_nNumLayers][c_nSeqLen];
    float m_afLn1Rstd[c_nNumLayers][c_nSeqLen];
    float m_afQkvOut[c_nNumLayers][c_nSeqLen][3 * c_nChannels]; // query, key, value side by side
    float m_afAttProbs[c_nNumLayers][c_nNumHeads][c_nSeqLen][c_nSeqLen]; // [head][this token][token it looks at]
    float m_afAttMixed[c_nNumLayers][c_nSeqLen][c_nChannels]; // attention output before the projection
    float m_afAttProjOut[c_nNumLayers][c_nSeqLen][c_nChannels];
    float m_afLn2Out[c_nNumLayers][c_nSeqLen][c_nChannels];
    float m_afLn2Mean[c_nNumLayers][c_nSeqLen];
    float m_afLn2Rstd[c_nNumLayers][c_nSeqLen];
    float m_afFcHidden[c_nNumLayers][c_nSeqLen][4 * c_nChannels]; // MLP hidden layer before GELU
    float m_afFcHiddenGelu[c_nNumLayers][c_nSeqLen][4 * c_nChannels]; // ... and after GELU
    float m_afFcProjOut[c_nNumLayers][c_nSeqLen][c_nChannels];
    float m_afFinalLnOut[c_nSeqLen][c_nChannels];
    float m_afFinalLnMean[c_nSeqLen];
    float m_afFinalLnRstd[c_nSeqLen];
    float m_afLogits[c_nSeqLen][c_nMaxVocab]; // a raw score for every possible next character
    float m_afProbs[c_nSeqLen][c_nMaxVocab]; // the scores turned into probabilities
} Activations;

typedef struct
{
    int m_nVocabSize; // real vocabulary size (the arrays are sized for c_nMaxVocab)
    Parameters m_oParams; // the weights
    Parameters m_oGrads; // how the loss changes with each weight (filled by the backward pass)
    Parameters m_oAdamMomentum; // AdamW memory: running average of the gradients
    Parameters m_oAdamVariance; // AdamW memory: running average of the squared gradients
    Activations m_oActs; // results of the forward pass
    Activations m_oGradsActs; // gradients flowing backward through the activations
    float m_fMeanLoss; // loss of the most recent forward pass (-1 if there were no targets)
} Model;

// ----------------------------------------------------------------------------
// random numbers (our own, so the program gives the same result on every machine)

static uint64_t s_nRngState = 1337;

float Random_fUniform(void)
{
    // xorshift: a tiny, fast random number generator. Returns a float in [0, 1)
    s_nRngState ^= s_nRngState >> 12;
    s_nRngState ^= s_nRngState << 25;
    s_nRngState ^= s_nRngState >> 27;
    unsigned int nRandom = (unsigned int)((s_nRngState * 0x2545F4914F6CDD1Dull) >> 32);
    return (nRandom >> 8) / 16777216.0f;
}

float Random_fNormal(void)
{
    // bell-curve random number (mean 0, spread 1), made from two uniform ones (Box-Muller)
    float fU1 = 1.0f - Random_fUniform(); // 1 - [0,1) is (0,1], so log() never sees 0
    float fU2 = Random_fUniform();
    return sqrtf(-2.0f * logf(fU1)) * cosf(6.2831853f * fU2);
}

// ----------------------------------------------------------------------------
// layers. Each has a _Forward (inputs -> outputs) and a _Backward (gradient of outputs -> gradient
// of inputs and weights). Backward functions ADD into the gradients (+=), so call them on zeroed memory.
// The "inp" and "out" arrays are (T, something): T rows, one per token position.

// LINEAR LAYER (matrix multiply): every output is a weighted sum of all the inputs, plus a bias.
// inp is (T, nIn), weight is (nOut, nIn), bias is (nOut) or NULL, out is (T, nOut).
void Linear_Forward(float* pfOut,
                    const float* pfInp,
                    const float* pfWeight,
                    const float* pfBias,
                    int nIn,
                    int nOut)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int nO = 0; nO < nOut; nO++)
        {
            float fSum = (pfBias != NULL) ? pfBias[nO] : 0.0f;
            for (int i = 0; i < nIn; i++)
            {
                fSum += pfInp[nPos * nIn + i] * pfWeight[nO * nIn + i];
            }
            pfOut[nPos * nOut + nO] = fSum;
        }
    }
}

void Linear_Backward(float* pfDInp,
                     float* pfDWeight,
                     float* pfDBias,
                     const float* pfDOut,
                     const float* pfInp,
                     const float* pfWeight,
                     int nIn,
                     int nOut)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int nO = 0; nO < nOut; nO++)
        {
            float fDOut = pfDOut[nPos * nOut + nO]; // how much the loss cares about this output
            if (pfDBias != NULL)
            {
                pfDBias[nO] += fDOut;
            }
            for (int i = 0; i < nIn; i++)
            {
                pfDInp[nPos * nIn + i] += pfWeight[nO * nIn + i] * fDOut; // change the input that fed this output
                pfDWeight[nO * nIn + i] += pfInp[nPos * nIn + i] * fDOut; // change the weight that was used
            }
        }
    }
}

// LAYER NORM: for each token, shift and scale its C numbers to mean 0 and spread 1,
// then apply a learned scale (weight) and shift (bias). Keeps the numbers well-behaved.
// The mean and rstd (1 / standard deviation) are saved for the backward pass.
void LayerNorm_Forward(float* pfOut,
                       float* pfMean,
                       float* pfRstd,
                       const float* pfInp,
                       const float* pfWeight,
                       const float* pfBias)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        const float* pfInpPos = pfInp + nPos * c_nChannels;
        float fMean = 0.0f;
        for (int i = 0; i < c_nChannels; i++)
        {
            fMean += pfInpPos[i];
        }
        fMean /= c_nChannels;
        float fVariance = 0.0f;
        for (int i = 0; i < c_nChannels; i++)
        {
            float fShift = pfInpPos[i] - fMean;
            fVariance += fShift * fShift;
        }
        fVariance /= c_nChannels;
        float fRstd = 1.0f / sqrtf(fVariance + 1e-5f); // the 1e-5 avoids dividing by zero
        for (int i = 0; i < c_nChannels; i++)
        {
            float fNormalized = (pfInpPos[i] - fMean) * fRstd;
            pfOut[nPos * c_nChannels + i] = fNormalized * pfWeight[i] + pfBias[i];
        }
        pfMean[nPos] = fMean;
        pfRstd[nPos] = fRstd;
    }
}

void LayerNorm_Backward(float* pfDInp,
                        float* pfDWeight,
                        float* pfDBias,
                        const float* pfDOut,
                        const float* pfInp,
                        const float* pfWeight,
                        const float* pfMean,
                        const float* pfRstd)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        const float* pfDOutPos = pfDOut + nPos * c_nChannels;
        const float* pfInpPos = pfInp + nPos * c_nChannels;
        float* pfDInpPos = pfDInp + nPos * c_nChannels;
        // two averages we need first
        float fDNormMean = 0.0f;
        float fDNormNormMean = 0.0f;
        for (int i = 0; i < c_nChannels; i++)
        {
            float fNormalized = (pfInpPos[i] - pfMean[nPos]) * pfRstd[nPos];
            float fDNorm = pfWeight[i] * pfDOutPos[i];
            fDNormMean += fDNorm;
            fDNormNormMean += fDNorm * fNormalized;
        }
        fDNormMean /= c_nChannels;
        fDNormNormMean /= c_nChannels;
        // then the gradients themselves
        for (int i = 0; i < c_nChannels; i++)
        {
            float fNormalized = (pfInpPos[i] - pfMean[nPos]) * pfRstd[nPos];
            float fDNorm = pfWeight[i] * pfDOutPos[i];
            pfDBias[i] += pfDOutPos[i];
            pfDWeight[i] += fNormalized * pfDOutPos[i];
            pfDInpPos[i] += (fDNorm - fDNormMean - fNormalized * fDNormNormMean) * pfRstd[nPos];
        }
    }
}

// ATTENTION: lets each token look back at earlier tokens and mix in what they know.
// inp is (T, 3C): for every token a query ("what am I looking for?"), a key ("what do I contain?")
// and a value ("what do I hand over?"), C numbers each, split into NH heads of hs numbers.
// For one head and one token: score = query . key for each earlier-or-same token, softmax turns the
// scores into percentages (pfAttProbs), and the output is the percentage-weighted mix of the values.
// A token can never look at later tokens (the "causal mask"): that is why we only loop nKeyPos <= nPos.
void Attention_Forward(float* pfOut,
                       float* pfAttProbs,
                       const float* pfInp)
{
    float fScale = 1.0f / sqrtf((float)c_nHeadSize); // keeps the scores from getting too big
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int nHead = 0; nHead < c_nNumHeads; nHead++)
        {
            const float* pfQuery = pfInp + nPos * 3 * c_nChannels + nHead * c_nHeadSize;
            float* pfProbsRow = pfAttProbs + (nHead * c_nSeqLen + nPos) * c_nSeqLen;
            // scores, remembering the biggest (subtracting it makes exp() safe, the answer is unchanged)
            float fMaxScore = -1e30f;
            for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
            {
                const float* pfKey = pfInp + nKeyPos * 3 * c_nChannels + c_nChannels + nHead * c_nHeadSize;
                float fScore = 0.0f;
                for (int i = 0; i < c_nHeadSize; i++)
                {
                    fScore += pfQuery[i] * pfKey[i];
                }
                fScore *= fScale;
                pfProbsRow[nKeyPos] = fScore;
                if (fScore > fMaxScore)
                {
                    fMaxScore = fScore;
                }
            }
            // softmax: scores -> percentages that add up to 1
            float fSum = 0.0f;
            for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
            {
                pfProbsRow[nKeyPos] = expf(pfProbsRow[nKeyPos] - fMaxScore);
                fSum += pfProbsRow[nKeyPos];
            }
            for (int nKeyPos = 0; nKeyPos < c_nSeqLen; nKeyPos++)
            {
                pfProbsRow[nKeyPos] = (nKeyPos <= nPos) ? pfProbsRow[nKeyPos] / fSum : 0.0f;
            }
            // output = percentage-weighted mix of the values
            float* pfOutHead = pfOut + nPos * c_nChannels + nHead * c_nHeadSize;
            for (int i = 0; i < c_nHeadSize; i++)
            {
                pfOutHead[i] = 0.0f;
            }
            for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
            {
                const float* pfValue = pfInp + nKeyPos * 3 * c_nChannels + 2 * c_nChannels + nHead * c_nHeadSize;
                for (int i = 0; i < c_nHeadSize; i++)
                {
                    pfOutHead[i] += pfProbsRow[nKeyPos] * pfValue[i];
                }
            }
        }
    }
}

void Attention_Backward(float* pfDInp,
                        const float* pfDOut,
                        const float* pfInp,
                        const float* pfAttProbs)
{
    float fScale = 1.0f / sqrtf((float)c_nHeadSize);
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int nHead = 0; nHead < c_nNumHeads; nHead++)
        {
            const float* pfProbsRow = pfAttProbs + (nHead * c_nSeqLen + nPos) * c_nSeqLen;
            const float* pfDOutHead = pfDOut + nPos * c_nChannels + nHead * c_nHeadSize;
            const float* pfQuery = pfInp + nPos * 3 * c_nChannels + nHead * c_nHeadSize;
            float* pfDQuery = pfDInp + nPos * 3 * c_nChannels + nHead * c_nHeadSize;
            // step 1: undo the weighted mix of values. Gives the gradient of each percentage and of each value.
            float afDProb[c_nSeqLen];
            float fProbDotDProb = 0.0f; // sum of prob * dprob, needed for the softmax step
            for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
            {
                const float* pfValue = pfInp + nKeyPos * 3 * c_nChannels + 2 * c_nChannels + nHead * c_nHeadSize;
                float* pfDValue = pfDInp + nKeyPos * 3 * c_nChannels + 2 * c_nChannels + nHead * c_nHeadSize;
                afDProb[nKeyPos] = 0.0f;
                for (int i = 0; i < c_nHeadSize; i++)
                {
                    afDProb[nKeyPos] += pfDOutHead[i] * pfValue[i];
                    pfDValue[i] += pfProbsRow[nKeyPos] * pfDOutHead[i];
                }
                fProbDotDProb += pfProbsRow[nKeyPos] * afDProb[nKeyPos];
            }
            // step 2: undo the softmax, then step 3: undo query . key
            for (int nKeyPos = 0; nKeyPos <= nPos; nKeyPos++)
            {
                float fDScore = pfProbsRow[nKeyPos] * (afDProb[nKeyPos] - fProbDotDProb) * fScale;
                const float* pfKey = pfInp + nKeyPos * 3 * c_nChannels + c_nChannels + nHead * c_nHeadSize;
                float* pfDKey = pfDInp + nKeyPos * 3 * c_nChannels + c_nChannels + nHead * c_nHeadSize;
                for (int i = 0; i < c_nHeadSize; i++)
                {
                    pfDQuery[i] += fDScore * pfKey[i];
                    pfDKey[i] += fDScore * pfQuery[i];
                }
            }
        }
    }
}

// GELU: a smooth bend applied to every number in the MLP. Without a bend like this,
// stacking layers would be no better than one big matrix multiply.
void Gelu_Forward(float* pfOut,
                  const float* pfInp,
                  int nCount)
{
    const float fScalingFactor = sqrtf(2.0f / 3.14159265f);
    for (int i = 0; i < nCount; i++)
    {
        float fX = pfInp[i];
        pfOut[i] = 0.5f * fX * (1.0f + tanhf(fScalingFactor * (fX + 0.044715f * fX * fX * fX)));
    }
}

void Gelu_Backward(float* pfDInp,
                   const float* pfInp,
                   const float* pfDOut,
                   int nCount)
{
    const float fScalingFactor = sqrtf(2.0f / 3.14159265f);
    for (int i = 0; i < nCount; i++)
    {
        float fX = pfInp[i];
        float fTanh = tanhf(fScalingFactor * (fX + 0.044715f * fX * fX * fX));
        float fSech2 = 1.0f - fTanh * fTanh; // the slope of tanh
        float fSlope = 0.5f * (1.0f + fTanh) + 0.5f * fX * fSech2 * fScalingFactor * (1.0f + 3.0f * 0.044715f * fX * fX);
        pfDInp[i] += fSlope * pfDOut[i];
    }
}

// RESIDUAL: out = a + b. Each block ADDS its result to the stream instead of replacing it,
// so the original information always has a clean path through the network.
// (The backward pass of an addition just copies the gradient to both inputs, so we do it inline.)
void Residual_Forward(float* pfOut,
                      const float* pfInp1,
                      const float* pfInp2,
                      int nCount)
{
    for (int i = 0; i < nCount; i++)
    {
        pfOut[i] = pfInp1[i] + pfInp2[i];
    }
}

void Residual_Backward(float* pfDInp1,
                       float* pfDInp2,
                       const float* pfDOut,
                       int nCount)
{
    for (int i = 0; i < nCount; i++)
    {
        pfDInp1[i] += pfDOut[i];
        pfDInp2[i] += pfDOut[i];
    }
}

// SOFTMAX: turns the model's raw scores (logits) for every possible next character into
// probabilities that are positive and add up to 1. Only the first nVocabSize scores are real.
void Softmax_Forward(float* pfProbs,
                     const float* pfLogits,
                     int nVocabSize)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        const float* pfLogitsPos = pfLogits + nPos * c_nMaxVocab;
        float* pfProbsPos = pfProbs + nPos * c_nMaxVocab;
        float fMaxLogit = pfLogitsPos[0];
        for (int i = 1; i < nVocabSize; i++)
        {
            if (pfLogitsPos[i] > fMaxLogit)
            {
                fMaxLogit = pfLogitsPos[i];
            }
        }
        float fSum = 0.0f;
        for (int i = 0; i < nVocabSize; i++)
        {
            pfProbsPos[i] = expf(pfLogitsPos[i] - fMaxLogit);
            fSum += pfProbsPos[i];
        }
        for (int i = 0; i < nVocabSize; i++)
        {
            pfProbsPos[i] /= fSum;
        }
    }
}

// CROSS-ENTROPY LOSS: how surprised was the model by the character that really came next?
// loss = -log(probability the model gave to the right character). A perfect guess gives 0.
// Returns the average loss over the T positions.
float CrossEntropy_fMeanLoss(const float* pfProbs,
                             const int* pnTargets)
{
    float fTotal = 0.0f;
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        fTotal += -logf(pfProbs[nPos * c_nMaxVocab + pnTargets[nPos]]);
    }
    return fTotal / c_nSeqLen;
}

// Gradient of softmax + cross-entropy together: (probability - 1) for the right character and
// (probability) for all the others. fScale is 1 / (number of positions averaged into the loss).
void CrossEntropySoftmax_Backward(float* pfDLogits,
                                  const float* pfProbs,
                                  const int* pnTargets,
                                  int nVocabSize,
                                  float fScale)
{
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int i = 0; i < nVocabSize; i++)
        {
            float fIndicator = (i == pnTargets[nPos]) ? 1.0f : 0.0f;
            pfDLogits[nPos * c_nMaxVocab + i] += (pfProbs[nPos * c_nMaxVocab + i] - fIndicator) * fScale;
        }
    }
}

// ----------------------------------------------------------------------------
// the model: put the layers together

// Give every weight its starting value. Random small numbers, except layer norm (scale 1, shift 0)
// and biases (0). The two layers that write back into the residual stream start a bit smaller,
// so a deep stack doesn't start out too loud. (Same recipe as GPT-2.)
void Model_Init(Model* poModel,
                int nVocabSize)
{
    memset(poModel, 0, sizeof(Model));
    poModel->m_nVocabSize = nVocabSize;
    float* pfParams = (float*)&poModel->m_oParams;
    int nNumParams = (int)(sizeof(Parameters) / sizeof(float));
    for (int i = 0; i < nNumParams; i++)
    {
        pfParams[i] = 0.02f * Random_fNormal();
    }
    float fProjScale = 0.02f / sqrtf(2.0f * c_nNumLayers);
    for (int nLayer = 0; nLayer < c_nNumLayers; nLayer++)
    {
        for (int i = 0; i < c_nChannels; i++)
        {
            poModel->m_oParams.m_afLn1Weight[nLayer][i] = 1.0f;
            poModel->m_oParams.m_afLn1Bias[nLayer][i] = 0.0f;
            poModel->m_oParams.m_afLn2Weight[nLayer][i] = 1.0f;
            poModel->m_oParams.m_afLn2Bias[nLayer][i] = 0.0f;
            poModel->m_oParams.m_afAttProjBias[nLayer][i] = 0.0f;
            poModel->m_oParams.m_afFcProjBias[nLayer][i] = 0.0f;
            for (int j = 0; j < c_nChannels; j++)
            {
                poModel->m_oParams.m_afAttProjWeight[nLayer][i][j] *= fProjScale / 0.02f;
            }
            for (int j = 0; j < 4 * c_nChannels; j++)
            {
                poModel->m_oParams.m_afFcProjWeight[nLayer][i][j] *= fProjScale / 0.02f;
                poModel->m_oParams.m_afFcBias[nLayer][j] = 0.0f;
            }
        }
        for (int i = 0; i < 3 * c_nChannels; i++)
        {
            poModel->m_oParams.m_afQkvBias[nLayer][i] = 0.0f;
        }
    }
    for (int i = 0; i < c_nChannels; i++)
    {
        poModel->m_oParams.m_afFinalLnWeight[i] = 1.0f;
        poModel->m_oParams.m_afFinalLnBias[i] = 0.0f;
    }
}

// FORWARD PASS: push one snippet of T token ids through the whole model. Afterwards
// m_oActs.m_afProbs[t] holds, for every position t, the model's probability for each possible next
// token. If pnTargets (the true next tokens) is given, the mean loss is computed and returned.
// One layer is: layer norm -> attention -> add to stream -> layer norm -> MLP -> add to stream.
float Model_Forward(Model* poModel,
                    const int* pnInputs,
                    const int* pnTargets)
{
    Parameters* poParams = &poModel->m_oParams;
    Activations* poActs = &poModel->m_oActs;
    const int nStreamSize = c_nSeqLen * c_nChannels;

    // the encoder: token embedding + position embedding gives the first stream
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int i = 0; i < c_nChannels; i++)
        {
            poActs->m_afResidual[0][nPos][i] = poParams->m_afTokenEmbed[pnInputs[nPos]][i] + poParams->m_afPosEmbed[nPos][i];
        }
    }

    for (int nLayer = 0; nLayer < c_nNumLayers; nLayer++)
    {
        // attention block
        LayerNorm_Forward((float*)poActs->m_afLn1Out[nLayer], poActs->m_afLn1Mean[nLayer], poActs->m_afLn1Rstd[nLayer],
                          (float*)poActs->m_afResidual[nLayer], poParams->m_afLn1Weight[nLayer], poParams->m_afLn1Bias[nLayer]);
        Linear_Forward((float*)poActs->m_afQkvOut[nLayer], (float*)poActs->m_afLn1Out[nLayer],
                       (float*)poParams->m_afQkvWeight[nLayer], poParams->m_afQkvBias[nLayer], c_nChannels, 3 * c_nChannels);
        Attention_Forward((float*)poActs->m_afAttMixed[nLayer], (float*)poActs->m_afAttProbs[nLayer], (float*)poActs->m_afQkvOut[nLayer]);
        Linear_Forward((float*)poActs->m_afAttProjOut[nLayer], (float*)poActs->m_afAttMixed[nLayer],
                       (float*)poParams->m_afAttProjWeight[nLayer], poParams->m_afAttProjBias[nLayer], c_nChannels, c_nChannels);
        Residual_Forward((float*)poActs->m_afResidualMid[nLayer], (float*)poActs->m_afResidual[nLayer],
                         (float*)poActs->m_afAttProjOut[nLayer], nStreamSize);
        // MLP block: expand to 4C, bend with GELU, shrink back to C
        LayerNorm_Forward((float*)poActs->m_afLn2Out[nLayer], poActs->m_afLn2Mean[nLayer], poActs->m_afLn2Rstd[nLayer],
                          (float*)poActs->m_afResidualMid[nLayer], poParams->m_afLn2Weight[nLayer], poParams->m_afLn2Bias[nLayer]);
        Linear_Forward((float*)poActs->m_afFcHidden[nLayer], (float*)poActs->m_afLn2Out[nLayer],
                       (float*)poParams->m_afFcWeight[nLayer], poParams->m_afFcBias[nLayer], c_nChannels, 4 * c_nChannels);
        Gelu_Forward((float*)poActs->m_afFcHiddenGelu[nLayer], (float*)poActs->m_afFcHidden[nLayer], c_nSeqLen * 4 * c_nChannels);
        Linear_Forward((float*)poActs->m_afFcProjOut[nLayer], (float*)poActs->m_afFcHiddenGelu[nLayer],
                       (float*)poParams->m_afFcProjWeight[nLayer], poParams->m_afFcProjBias[nLayer], 4 * c_nChannels, c_nChannels);
        Residual_Forward((float*)poActs->m_afResidual[nLayer + 1], (float*)poActs->m_afResidualMid[nLayer],
                         (float*)poActs->m_afFcProjOut[nLayer], nStreamSize);
    }

    // the output: one last layer norm, then multiply by the token embedding table (re-used as the
    // output layer, like GPT-2 does) to get a score for every possible next token, then softmax
    LayerNorm_Forward((float*)poActs->m_afFinalLnOut, poActs->m_afFinalLnMean, poActs->m_afFinalLnRstd,
                      (float*)poActs->m_afResidual[c_nNumLayers], poParams->m_afFinalLnWeight, poParams->m_afFinalLnBias);
    Linear_Forward((float*)poActs->m_afLogits, (float*)poActs->m_afFinalLnOut,
                   (float*)poParams->m_afTokenEmbed, NULL, c_nChannels, c_nMaxVocab);
    Softmax_Forward((float*)poActs->m_afProbs, (float*)poActs->m_afLogits, poModel->m_nVocabSize);

    poModel->m_fMeanLoss = -1.0f;
    if (pnTargets != NULL)
    {
        poModel->m_fMeanLoss = CrossEntropy_fMeanLoss((float*)poActs->m_afProbs, pnTargets);
    }
    return poModel->m_fMeanLoss;
}

// BACKWARD PASS: go through the model in reverse and add into m_oGrads how much the loss would change
// if each weight changed a little. fLossScale is the weight of this snippet in the final average
// (1 / number of snippets in the batch), because the loss is averaged over positions and snippets.
void Model_Backward(Model* poModel,
                    const int* pnInputs,
                    const int* pnTargets,
                    float fLossScale)
{
    Parameters* poParams = &poModel->m_oParams;
    Parameters* poGrads = &poModel->m_oGrads;
    Activations* poActs = &poModel->m_oActs;
    Activations* poDActs = &poModel->m_oGradsActs;
    const int nStreamSize = c_nSeqLen * c_nChannels;
    memset(poDActs, 0, sizeof(Activations)); // gradients of activations start from zero for every snippet

    // start at the loss and go backward through the output layers
    CrossEntropySoftmax_Backward((float*)poDActs->m_afLogits, (float*)poActs->m_afProbs, pnTargets,
                                 poModel->m_nVocabSize, fLossScale / c_nSeqLen);
    Linear_Backward((float*)poDActs->m_afFinalLnOut, (float*)poGrads->m_afTokenEmbed, NULL, (float*)poDActs->m_afLogits,
                    (float*)poActs->m_afFinalLnOut, (float*)poParams->m_afTokenEmbed, c_nChannels, c_nMaxVocab);
    LayerNorm_Backward((float*)poDActs->m_afResidual[c_nNumLayers], poGrads->m_afFinalLnWeight, poGrads->m_afFinalLnBias,
                       (float*)poDActs->m_afFinalLnOut, (float*)poActs->m_afResidual[c_nNumLayers], poParams->m_afFinalLnWeight,
                       poActs->m_afFinalLnMean, poActs->m_afFinalLnRstd);

    // the layers, last one first. Each step undoes the matching step of the forward pass.
    for (int nLayer = c_nNumLayers - 1; nLayer >= 0; nLayer--)
    {
        // MLP block
        Residual_Backward((float*)poDActs->m_afResidualMid[nLayer], (float*)poDActs->m_afFcProjOut[nLayer],
                          (float*)poDActs->m_afResidual[nLayer + 1], nStreamSize);
        Linear_Backward((float*)poDActs->m_afFcHiddenGelu[nLayer], (float*)poGrads->m_afFcProjWeight[nLayer], poGrads->m_afFcProjBias[nLayer],
                        (float*)poDActs->m_afFcProjOut[nLayer], (float*)poActs->m_afFcHiddenGelu[nLayer],
                        (float*)poParams->m_afFcProjWeight[nLayer], 4 * c_nChannels, c_nChannels);
        Gelu_Backward((float*)poDActs->m_afFcHidden[nLayer], (float*)poActs->m_afFcHidden[nLayer],
                      (float*)poDActs->m_afFcHiddenGelu[nLayer], c_nSeqLen * 4 * c_nChannels);
        Linear_Backward((float*)poDActs->m_afLn2Out[nLayer], (float*)poGrads->m_afFcWeight[nLayer], poGrads->m_afFcBias[nLayer],
                        (float*)poDActs->m_afFcHidden[nLayer], (float*)poActs->m_afLn2Out[nLayer],
                        (float*)poParams->m_afFcWeight[nLayer], c_nChannels, 4 * c_nChannels);
        LayerNorm_Backward((float*)poDActs->m_afResidualMid[nLayer], poGrads->m_afLn2Weight[nLayer], poGrads->m_afLn2Bias[nLayer],
                           (float*)poDActs->m_afLn2Out[nLayer], (float*)poActs->m_afResidualMid[nLayer], poParams->m_afLn2Weight[nLayer],
                           poActs->m_afLn2Mean[nLayer], poActs->m_afLn2Rstd[nLayer]);
        // attention block
        Residual_Backward((float*)poDActs->m_afResidual[nLayer], (float*)poDActs->m_afAttProjOut[nLayer],
                          (float*)poDActs->m_afResidualMid[nLayer], nStreamSize);
        Linear_Backward((float*)poDActs->m_afAttMixed[nLayer], (float*)poGrads->m_afAttProjWeight[nLayer], poGrads->m_afAttProjBias[nLayer],
                        (float*)poDActs->m_afAttProjOut[nLayer], (float*)poActs->m_afAttMixed[nLayer],
                        (float*)poParams->m_afAttProjWeight[nLayer], c_nChannels, c_nChannels);
        Attention_Backward((float*)poDActs->m_afQkvOut[nLayer], (float*)poDActs->m_afAttMixed[nLayer],
                           (float*)poActs->m_afQkvOut[nLayer], (float*)poActs->m_afAttProbs[nLayer]);
        Linear_Backward((float*)poDActs->m_afLn1Out[nLayer], (float*)poGrads->m_afQkvWeight[nLayer], poGrads->m_afQkvBias[nLayer],
                        (float*)poDActs->m_afQkvOut[nLayer], (float*)poActs->m_afLn1Out[nLayer],
                        (float*)poParams->m_afQkvWeight[nLayer], c_nChannels, 3 * c_nChannels);
        LayerNorm_Backward((float*)poDActs->m_afResidual[nLayer], poGrads->m_afLn1Weight[nLayer], poGrads->m_afLn1Bias[nLayer],
                           (float*)poDActs->m_afLn1Out[nLayer], (float*)poActs->m_afResidual[nLayer], poParams->m_afLn1Weight[nLayer],
                           poActs->m_afLn1Mean[nLayer], poActs->m_afLn1Rstd[nLayer]);
    }

    // finally the encoder: the gradient of the first stream goes to the embedding rows that were used
    for (int nPos = 0; nPos < c_nSeqLen; nPos++)
    {
        for (int i = 0; i < c_nChannels; i++)
        {
            float fDStream = poDActs->m_afResidual[0][nPos][i];
            poGrads->m_afTokenEmbed[pnInputs[nPos]][i] += fDStream;
            poGrads->m_afPosEmbed[nPos][i] += fDStream;
        }
    }
}

// ADAMW UPDATE: nudge every weight a little in the direction that lowers the loss.
// AdamW keeps a running average of the gradient (momentum) and of the squared gradient, which gives
// each weight its own sensible step size. Weight decay slowly pulls weights toward zero.
// nTimeStep counts from 1 and is used to correct the averages, which start at zero.
void Model_AdamWUpdate(Model* poModel,
                       float fLearningRate,
                       float fBeta1,
                       float fBeta2,
                       float fEps,
                       float fWeightDecay,
                       int nTimeStep)
{
    // treat each Parameters struct as one long list of floats
    float* pfParams = (float*)&poModel->m_oParams;
    float* pfGrads = (float*)&poModel->m_oGrads;
    float* pfMomentum = (float*)&poModel->m_oAdamMomentum;
    float* pfVariance = (float*)&poModel->m_oAdamVariance;
    int nNumParams = (int)(sizeof(Parameters) / sizeof(float));
    for (int i = 0; i < nNumParams; i++)
    {
        pfMomentum[i] = fBeta1 * pfMomentum[i] + (1.0f - fBeta1) * pfGrads[i];
        pfVariance[i] = fBeta2 * pfVariance[i] + (1.0f - fBeta2) * pfGrads[i] * pfGrads[i];
        float fMomentumHat = pfMomentum[i] / (1.0f - powf(fBeta1, (float)nTimeStep));
        float fVarianceHat = pfVariance[i] / (1.0f - powf(fBeta2, (float)nTimeStep));
        pfParams[i] -= fLearningRate * (fMomentumHat / (sqrtf(fVarianceHat) + fEps) + fWeightDecay * pfParams[i]);
    }
}

// SAMPLING: write new text. Start from one token, ask the model for the probabilities of the next
// one, pick one at random (likely ones more often), add it, repeat.
void Model_Sample(Model* poModel,
                  const Tokenizer* poTokenizer,
                  int nStartToken,
                  int nNumNewTokens)
{
    int anContext[c_nSeqLen] = {0}; // the model always reads exactly T tokens
    int nFilled = 1; // how many of them are real
    anContext[0] = nStartToken;
    printf("%c", poTokenizer->m_acCharOfId[nStartToken]);
    for (int nNew = 0; nNew < nNumNewTokens; nNew++)
    {
        // when the window is full, slide it one token to the left
        if (nFilled == c_nSeqLen)
        {
            for (int i = 1; i < c_nSeqLen; i++)
            {
                anContext[i - 1] = anContext[i];
            }
            nFilled--;
        }
        // positions after nFilled hold zeros, but they cannot influence earlier positions (causal mask)
        Model_Forward(poModel, anContext, NULL);
        const float* pfProbs = poModel->m_oActs.m_afProbs[nFilled - 1];
        float fCoin = Random_fUniform();
        float fCdf = 0.0f;
        int nNextToken = poModel->m_nVocabSize - 1; // in case of rounding errors
        for (int i = 0; i < poModel->m_nVocabSize; i++)
        {
            fCdf += pfProbs[i];
            if (fCoin < fCdf)
            {
                nNextToken = i;
                break;
            }
        }
        anContext[nFilled] = nNextToken;
        nFilled++;
        printf("%c", poTokenizer->m_acCharOfId[nNextToken]);
    }
    printf("\n");
}

// ----------------------------------------------------------------------------
// the program

// pick a random snippet: inputs are T tokens, targets are the same tokens shifted by one
// (so for every position the target is "the token that comes next")
static void PickSnippet(const int* pnTokens,
                        int nFirstStart,
                        int nNumStarts,
                        int* pnInputs,
                        int* pnTargets)
{
    int nStart = nFirstStart + (int)(Random_fUniform() * nNumStarts);
    for (int i = 0; i < c_nSeqLen; i++)
    {
        pnInputs[i] = pnTokens[nStart + i];
        pnTargets[i] = pnTokens[nStart + i + 1];
    }
}

int main(int nArgc,
         char* astrArgv[])
{
    // 1. get the text, either built in or from a file given on the command line
    static char acFileText[c_nMaxTextBytes + 1];
    const char* strText = c_strBuiltInText;
    if (nArgc > 1)
    {
        FILE* poFile = fopen(astrArgv[1], "rb");
        if (poFile == NULL)
        {
            printf("Error: cannot open %s\n", astrArgv[1]);
            return 1;
        }
        size_t nRead = fread(acFileText, 1, c_nMaxTextBytes, poFile);
        acFileText[nRead] = '\0';
        fclose(poFile);
        strText = acFileText;
    }

    // 2. turn the text into token ids and split it: the first 90% to train on, the last 10% to test on
    Tokenizer oTokenizer;
    int nNumTokens = 0;
    int* pnTokens = Tokenizer_Build(&oTokenizer, strText, &nNumTokens);
    int nNumTrain = nNumTokens * 9 / 10;
    if (nNumTrain < c_nSeqLen + 2 || nNumTokens - nNumTrain < c_nSeqLen + 2)
    {
        printf("Error: the text is too short (need at least %d characters)\n", 10 * (c_nSeqLen + 2));
        return 1;
    }
    printf("text: %d characters, vocabulary: %d different characters\n", nNumTokens, oTokenizer.m_nVocabSize);

    // 3. make the model
    static Model oModel; // static: it is big, so keep it off the stack
    Model_Init(&oModel, oTokenizer.m_nVocabSize);
    printf("model: %d layers, %d channels, %d heads, %d parameters\n", c_nNumLayers, c_nChannels, c_nNumHeads,
           (int)(sizeof(Parameters) / sizeof(float)));
    printf("if the model knew nothing, the loss would be ln(%d) = %.3f\n", oTokenizer.m_nVocabSize, logf((float)oTokenizer.m_nVocabSize));

    // 4. train
    int anInputs[c_nSeqLen];
    int anTargets[c_nSeqLen];
    for (int nStep = 0; nStep < c_nNumSteps; nStep++)
    {
        // learning rate slowly goes down to 10% of the starting value
        float fLearningRate = c_fLearningRate * (1.0f - 0.9f * nStep / c_nNumSteps);
        memset(&oModel.m_oGrads, 0, sizeof(Parameters)); // start the gradients from zero
        float fBatchLoss = 0.0f;
        for (int nSnippet = 0; nSnippet < c_nBatchSize; nSnippet++)
        {
            PickSnippet(pnTokens, 0, nNumTrain - c_nSeqLen - 1, anInputs, anTargets);
            fBatchLoss += Model_Forward(&oModel, anInputs, anTargets) / c_nBatchSize;
            Model_Backward(&oModel, anInputs, anTargets, 1.0f / c_nBatchSize);
        }
        Model_AdamWUpdate(&oModel, fLearningRate, 0.9f, 0.95f, 1e-8f, 0.01f, nStep + 1);
        if (nStep % 100 == 0 || nStep == c_nNumSteps - 1)
        {
            printf("step %4d: train loss %.4f\n", nStep, fBatchLoss);
        }
    }

    // 5. check on text the model never trained on
    float fValLoss = 0.0f;
    const int nNumValSnippets = 20;
    for (int nSnippet = 0; nSnippet < nNumValSnippets; nSnippet++)
    {
        PickSnippet(pnTokens, nNumTrain, nNumTokens - nNumTrain - c_nSeqLen - 1, anInputs, anTargets);
        fValLoss += Model_Forward(&oModel, anInputs, anTargets) / nNumValSnippets;
    }
    printf("validation loss (text it has not trained on): %.4f\n", fValLoss);

    // 6. let the model write some text
    printf("---\n");
    Model_Sample(&oModel, &oTokenizer, pnTokens[0], 400);
    printf("---\n");

    free(pnTokens);
    return 0;
}
