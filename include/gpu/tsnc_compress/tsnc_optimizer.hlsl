// Copyright (C) 2026 Intel Corporation

// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom
// the Software is furnished to do so, subject to the following conditions:

// The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software.

// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
// OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
// OR OTHER DEALINGS IN THE SOFTWARE.

#include "tsnc_training.hlsl"

#if defined(TSNC_ENTRY_BACKWARD)

cbuffer BackwardConstants : register(b0)
{
    TsncUInt32x2 dispatchDimensions;
    TsncReal     maximumMipLevel;
    TsncUInt32   backwardPadding;
    TsncLatentTextureConstants latentTextureConstants[4];
    TsncFloat4 lossScales[3];
};

RWStructuredBuffer<TsncUInt32> randomStateBuffer : register(u0);
RWStructuredBuffer<TsncGradientData> latent0GradientData : register(u1);
RWStructuredBuffer<TsncGradientData> latent1GradientData : register(u2);
RWStructuredBuffer<TsncGradientData> latent2GradientData : register(u3);
RWStructuredBuffer<TsncGradientData> latent3GradientData : register(u4);
RWStructuredBuffer<TsncGradientData> modelLayer0GradientData : register(u5);
RWStructuredBuffer<TsncGradientData> modelLayer1GradientData : register(u6);
RWStructuredBuffer<TsncGradientData> modelLayer2GradientData : register(u7);

StructuredBuffer<TsncUInt32x2> latent0MipDimensions : register(t0);
StructuredBuffer<TsncUInt32> latent0MipOffsets : register(t1);
StructuredBuffer<TsncUInt32x2> latent1MipDimensions : register(t2);
StructuredBuffer<TsncUInt32> latent1MipOffsets : register(t3);
StructuredBuffer<TsncUInt32x2> latent2MipDimensions : register(t4);
StructuredBuffer<TsncUInt32> latent2MipOffsets : register(t5);
StructuredBuffer<TsncUInt32x2> latent3MipDimensions : register(t6);
StructuredBuffer<TsncUInt32> latent3MipOffsets : register(t7);
Texture2D<TsncFloat4> targetTexture0 : register(t8);
Texture2D<TsncFloat4> targetTexture1 : register(t9);
#if TSNC_MODEL_LAYER2_OUT > 6
Texture2D<TsncFloat4> targetTexture2 : register(t10);
#endif
#if TSNC_MODEL_LAYER2_OUT > 9
Texture2D<TsncFloat4> targetTexture3 : register(t11);
#endif

SamplerState linearSampler : register(s0);

TsncUInt32 tsncNextRandom(TSNC_PARAMETER_INOUT TsncUInt32 state)
{
    state = 1664525u * state + 1013904223u;
    return state;
}

TsncReal tsncNextRandomFloat(TSNC_PARAMETER_INOUT TsncUInt32 state)
{
    return (TsncReal)(tsncNextRandom(state) >> 8u) * (TsncReal)5.9604644775390625e-08f;
}

TsncReal tsncLossDerivative(TsncReal difference)
{
    return difference > (TsncReal)0.0f ? (TsncReal)1.0f : (difference == (TsncReal)0.0f ? (TsncReal)0.0f : (TsncReal)-1.0f);
}

[numthreads(16, 16, 1)]
void backward(TsncUInt32x3 dispatchThreadId : SV_DispatchThreadID, TsncUInt32 groupIndex : SV_GroupIndex)
{
    const bool inBounds = all(dispatchThreadId.xy < dispatchDimensions);

    TsncFloat2 textureCoordinates = TsncFloat2(0.0f, 0.0f);
    TsncReal   mipLevel           = (TsncReal)0.0f;

    TsncReal inputChannels[TSNC_MODEL_LAYER0_IN];
    [unroll]
    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER0_IN; ++inputIndex)
        inputChannels[inputIndex] = (TsncReal)0.0f;

    TsncReal outputGradient[TSNC_MODEL_LAYER2_OUT];
    [unroll]
    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
        outputGradient[outputIndex] = (TsncReal)0.0f;

    if (inBounds)
    {
        TsncUInt32 randomStateIndex         = dispatchThreadId.y * dispatchDimensions.x + dispatchThreadId.x;
        TsncUInt32 randomState              = randomStateBuffer[randomStateIndex];
        randomStateBuffer[randomStateIndex] = tsncNextRandom(randomState);

        textureCoordinates = (TsncFloat2(dispatchThreadId.xy) + TsncFloat2(tsncNextRandomFloat(randomState), tsncNextRandomFloat(randomState))) / TsncFloat2(dispatchDimensions);
        mipLevel           = pow(tsncNextRandomFloat(randomState), (TsncReal)4.0f) * maximumMipLevel;

        TsncFloat3 packedTarget0 = targetTexture0.SampleLevel(linearSampler, textureCoordinates, mipLevel).xyz;
        TsncFloat3 packedTarget1 = targetTexture1.SampleLevel(linearSampler, textureCoordinates, mipLevel).xyz;
#if TSNC_MODEL_LAYER2_OUT > 6
        TsncFloat3 packedTarget2 = targetTexture2.SampleLevel(linearSampler, textureCoordinates, mipLevel).xyz;
#endif
#if TSNC_MODEL_LAYER2_OUT > 9
        TsncFloat3 packedTarget3 = targetTexture3.SampleLevel(linearSampler, textureCoordinates, mipLevel).xyz;
#endif

        TsncFloat3 latentSample0 = tsncSampleLatentTrilinear(latent0GradientData, latent0MipDimensions, latent0MipOffsets, latentTextureConstants[0], textureCoordinates, mipLevel);
        TsncFloat3 latentSample1 = tsncSampleLatentTrilinear(latent1GradientData, latent1MipDimensions, latent1MipOffsets, latentTextureConstants[1], textureCoordinates, mipLevel);
        TsncFloat3 latentSample2 = tsncSampleLatentTrilinear(latent2GradientData, latent2MipDimensions, latent2MipOffsets, latentTextureConstants[2], textureCoordinates, mipLevel);
        TsncFloat3 latentSample3 = tsncSampleLatentTrilinear(latent3GradientData, latent3MipDimensions, latent3MipOffsets, latentTextureConstants[3], textureCoordinates, mipLevel);
        inputChannels[0]         = latentSample0.x;
        inputChannels[1]         = latentSample0.y;
        inputChannels[2]         = latentSample0.z;
        inputChannels[3]         = latentSample1.x;
        inputChannels[4]         = latentSample1.y;
        inputChannels[5]         = latentSample1.z;
        inputChannels[6]         = latentSample2.x;
        inputChannels[7]         = latentSample2.y;
        inputChannels[8]         = latentSample2.z;
        inputChannels[9]         = latentSample3.x;
        inputChannels[10]        = latentSample3.y;
        inputChannels[11]        = latentSample3.z;

        TsncReal targetChannels[TSNC_MODEL_LAYER2_OUT];
        targetChannels[0] = packedTarget0.x;
        targetChannels[1] = packedTarget0.y;
        targetChannels[2] = packedTarget0.z;
        targetChannels[3] = packedTarget1.x;
        targetChannels[4] = packedTarget1.y;
        targetChannels[5] = packedTarget1.z;
#if TSNC_MODEL_LAYER2_OUT > 6
        targetChannels[6] = packedTarget2.x;
        targetChannels[7] = packedTarget2.y;
        targetChannels[8] = packedTarget2.z;
#endif
#if TSNC_MODEL_LAYER2_OUT > 9
        targetChannels[9]  = packedTarget3.x;
        targetChannels[10] = packedTarget3.y;
        targetChannels[11] = packedTarget3.z;
#endif

        TsncReal outputChannels[TSNC_MODEL_LAYER2_OUT];
        tsncModelForward(modelLayer0GradientData, modelLayer1GradientData, modelLayer2GradientData, inputChannels, outputChannels);

        [unroll]
        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
            outputGradient[outputIndex] = tsncLossDerivative(outputChannels[outputIndex] - targetChannels[outputIndex]) * lossScales[outputIndex / 4u][outputIndex % 4u];
    }

    // All threads in the 16x16 workgroup participate uniformly in groupshared gradient reductions.
    // Out-of-bounds lanes carry zero outputGradient and contribute 0.0 to every parameter gradient.
    TsncReal inputGradient[TSNC_MODEL_LAYER0_IN];
    tsncModelBackward(modelLayer0GradientData, modelLayer1GradientData, modelLayer2GradientData, inputChannels, outputGradient, inputGradient, groupIndex);

    if (inBounds)
    {
        tsncSampleLatentTrilinearBackward(latent3GradientData, latent3MipDimensions, latent3MipOffsets, latentTextureConstants[3], textureCoordinates, mipLevel, TsncFloat3(inputGradient[9], inputGradient[10], inputGradient[11]));
        tsncSampleLatentTrilinearBackward(latent2GradientData, latent2MipDimensions, latent2MipOffsets, latentTextureConstants[2], textureCoordinates, mipLevel, TsncFloat3(inputGradient[6], inputGradient[7], inputGradient[8]));
        tsncSampleLatentTrilinearBackward(latent1GradientData, latent1MipDimensions, latent1MipOffsets, latentTextureConstants[1], textureCoordinates, mipLevel, TsncFloat3(inputGradient[3], inputGradient[4], inputGradient[5]));
        tsncSampleLatentTrilinearBackward(latent0GradientData, latent0MipDimensions, latent0MipOffsets, latentTextureConstants[0], textureCoordinates, mipLevel, TsncFloat3(inputGradient[0], inputGradient[1], inputGradient[2]));
    }
}

#elif defined(TSNC_ENTRY_ADAM)

cbuffer AdamConstants : register(b0)
{
    TsncUInt32 optimizerElementCount;
    TsncUInt32x3 optimizerDispatchDimensions;
    TsncReal learningRate;
    TsncReal beta1;
    TsncReal beta2;
    TsncReal inverseBias1;
    TsncReal inverseBias2;
    TsncUInt32 stepIndex;
};

RWStructuredBuffer<TsncGradientData> optimizerData : register(u0);

[numthreads(32, 32, 1)]
void adam(TsncUInt32x3 dispatchThreadId : SV_DispatchThreadID)
{
    TsncUInt32 linearIndex       = dispatchThreadId.x + optimizerDispatchDimensions.x * (dispatchThreadId.y + optimizerDispatchDimensions.y * dispatchThreadId.z);
    TsncUInt32 firstElementIndex = linearIndex * 4u;

    [unroll]
    for (TsncUInt32 elementOffset = 0u; elementOffset < 4u; ++elementOffset)
    {
        TsncUInt32 elementIndex = firstElementIndex + elementOffset;
        if (elementIndex >= optimizerElementCount)
            continue;

        TsncGradientData gradientData = optimizerData[elementIndex];
        if (stepIndex == 0u)
        {
            gradientData.firstMoment = (TsncReal)0.0f;
            gradientData.secondMoment = (TsncReal)0.0f;
        }

        TsncReal gradient           = tsncGetGradient(optimizerData, elementIndex);
        TsncReal firstMoment        = lerp(gradient, gradientData.firstMoment, beta1);
        TsncReal secondMoment       = lerp(gradient * gradient, gradientData.secondMoment, beta2);
        TsncReal normalizedGradient = firstMoment * inverseBias1 / (tsncSqrt(secondMoment * inverseBias2) + (TsncReal)1.0e-8f);
        gradientData.value -= learningRate * normalizedGradient;
        gradientData.gradient = 0u;
        gradientData.firstMoment = firstMoment;
        gradientData.secondMoment = secondMoment;
        optimizerData[elementIndex] = gradientData;
    }
}

#elif defined(TSNC_ENTRY_INIT_LATENT)

cbuffer LatentConstants : register(b0)
{
    TsncUInt32x3 latentDispatchDimensions;
    TsncUInt32 latentMipLevel;
    TsncLatentTextureConstants latentTextureConstants;
};

StructuredBuffer<TsncUInt32x2> latentMipDimensions : register(t0);
StructuredBuffer<TsncUInt32> latentMipOffsets : register(t1);
RWStructuredBuffer<TsncGradientData> latentGradientData : register(u0);

[numthreads(32, 32, 1)]
void init_latent(TsncUInt32x3 dispatchThreadId : SV_DispatchThreadID)
{
    if (any(dispatchThreadId >= latentDispatchDimensions))
        return;

    TsncUInt32 endpoint0Index = tsncGetLatentEndpoint0Index(latentMipDimensions, latentMipOffsets, dispatchThreadId.xy * 4u, latentMipLevel, 0u);
    TsncUInt32 endpoint1Index = tsncGetLatentEndpoint1Index(latentMipDimensions, latentMipOffsets, dispatchThreadId.xy * 4u, latentMipLevel, 0u);

    latentGradientData[endpoint0Index + 0u].value = (TsncReal)0.1f * latentGradientData[endpoint0Index + 0u].value + (TsncReal)3.0f;
    latentGradientData[endpoint0Index + 1u].value = (TsncReal)0.1f * latentGradientData[endpoint0Index + 1u].value + (TsncReal)3.0f;
    latentGradientData[endpoint0Index + 2u].value = (TsncReal)0.1f * latentGradientData[endpoint0Index + 2u].value + (TsncReal)3.0f;
    latentGradientData[endpoint1Index + 0u].value = (TsncReal)0.1f * latentGradientData[endpoint1Index + 0u].value - (TsncReal)3.0f;
    latentGradientData[endpoint1Index + 1u].value = (TsncReal)0.1f * latentGradientData[endpoint1Index + 1u].value - (TsncReal)3.0f;
    latentGradientData[endpoint1Index + 2u].value = (TsncReal)0.1f * latentGradientData[endpoint1Index + 2u].value - (TsncReal)3.0f;
}

#else
#error A TSNC_ENTRY_* define is required.
#endif