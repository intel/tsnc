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

#ifndef TSNC_TRAINING_HLSL
#define TSNC_TRAINING_HLSL

#include "../tsnc_shared/tsnc_core.hlsl"

struct TsncGradientData
{
    TsncReal   value;
    TsncUInt32 gradient;
    TsncReal   firstMoment;
    TsncReal   secondMoment;
};

struct TsncLatentTextureConstants
{
    TsncUInt32 mipLevelCount;
    TsncFloat2 textureCoordinateShift;
    TsncUInt32 padding;
};

TsncReal tsncGetGradient(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index)
{
    return asfloat(gradientData[index].gradient);
}

void tsncAtomicAddGlobalGradient(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index, TsncReal value)
{
    if (value == (TsncReal)0.0f)
        return;

    TsncUInt32 expectedGradient = gradientData[index].gradient;

    for (;;)
    {
        TsncUInt32 originalGradient;
        InterlockedCompareExchange(gradientData[index].gradient, expectedGradient, asuint(asfloat(expectedGradient) + value), originalGradient);
        if (originalGradient == expectedGradient)
            break;

        expectedGradient = originalGradient;
    }
}

void tsncStoreGradient(RWStructuredBuffer<TsncGradientData> gradientData, TsncUInt32 index, TsncReal value)
{
    TsncUInt32x4 matchMask  = WaveMatch(index);
    TsncUInt32   groupCount = countbits(matchMask.x) + countbits(matchMask.y) + countbits(matchMask.z) + countbits(matchMask.w);
    TsncUInt32   groupRank  = WaveMultiPrefixCountBits(true, matchMask);
    TsncReal     groupTotal = WaveMultiPrefixSum(value, matchMask) + value;

    if (groupRank == groupCount - 1u)
        tsncAtomicAddGlobalGradient(gradientData, index, groupTotal);
}

#if defined(TSNC_ENTRY_BACKWARD)
groupshared TsncUInt32 gs_tsncGroupGrad[TSNC_MAX_LAYER_SIZE];

void tsncAtomicAddGroupGradient(TsncUInt32 slot, TsncReal value)
{
    if (value == (TsncReal)0.0f)
        return;

    TsncUInt32 expectedGradient = gs_tsncGroupGrad[slot];

    for (;;)
    {
        TsncUInt32 originalGradient;
        InterlockedCompareExchange(gs_tsncGroupGrad[slot], expectedGradient, asuint(asfloat(expectedGradient) + value), originalGradient);
        if (originalGradient == expectedGradient)
            break;

        expectedGradient = originalGradient;
    }
}
#endif

TsncReal tsncSigmoid(TsncReal value)
{
    return (TsncReal)1.0f / ((TsncReal)1.0f + tsncExp(-value));
}

TsncUInt32 tsncQuantizeUnsigned(TsncReal value, TsncUInt32 bitCount)
{
    TsncUInt32 scale = 1u << bitCount;
    return clamp((TsncUInt32)floor(value * (TsncReal)scale), 0u, scale - 1u);
}

TsncUInt32 tsncQuantizeEndpoint(TsncReal value, TsncUInt32 bitCount)
{
    TsncUInt32 quantizedValue = tsncQuantizeUnsigned(value, bitCount) << (8u - bitCount);
    return quantizedValue + (quantizedValue >> bitCount);
}

TsncUInt32 tsncGetLatentSelectorIndex(StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                      StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                      TsncUInt32x2 pixelPosition,
                                      TsncUInt32 mipLevel)
{
    TsncUInt32x2 mipDimensions = mipDimensionsBuffer.Load(mipLevel);
    return mipOffsetBuffer.Load(mipLevel) + pixelPosition.y * mipDimensions.x + pixelPosition.x;
}

TsncUInt32 tsncGetLatentEndpoint0Index(StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                       StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                       TsncUInt32x2 pixelPosition,
                                       TsncUInt32 mipLevel,
                                       TsncUInt32 channelIndex)
{
    TsncUInt32x2 mipDimensions = mipDimensionsBuffer.Load(mipLevel);
    TsncUInt32   blockIndex    = pixelPosition.y / 4u * (mipDimensions.x / 4u) + pixelPosition.x / 4u;
    return mipOffsetBuffer.Load(mipLevel) + mipDimensions.x * mipDimensions.y + blockIndex * 6u + channelIndex;
}

TsncUInt32 tsncGetLatentEndpoint1Index(StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                       StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                       TsncUInt32x2 pixelPosition,
                                       TsncUInt32 mipLevel,
                                       TsncUInt32 channelIndex)
{
    return tsncGetLatentEndpoint0Index(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, channelIndex) + 3u;
}

TsncReal tsncGetLatentValue(RWStructuredBuffer<TsncGradientData> gradientData,
                            StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                            StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                            TsncUInt32x2 pixelPosition,
                            TsncUInt32 mipLevel,
                            TsncUInt32 channelIndex)
{
    static const TsncUInt32 bitsPerChannel[3] = {5u, 6u, 5u};

    TsncReal selectorValue  = tsncSigmoid(gradientData[tsncGetLatentSelectorIndex(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel)].value);
    TsncReal endpoint0Value = tsncSigmoid(gradientData[tsncGetLatentEndpoint0Index(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, channelIndex)].value);
    TsncReal endpoint1Value = tsncSigmoid(gradientData[tsncGetLatentEndpoint1Index(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, channelIndex)].value);

    TsncUInt32 quantizedSelector  = tsncQuantizeUnsigned(selectorValue, 2u);
    TsncUInt32 quantizedEndpoint0 = tsncQuantizeEndpoint(endpoint0Value, bitsPerChannel[channelIndex]);
    TsncUInt32 quantizedEndpoint1 = tsncQuantizeEndpoint(endpoint1Value, bitsPerChannel[channelIndex]);
    TsncUInt32 result = ((quantizedEndpoint0 * (3u - quantizedSelector) + quantizedEndpoint1 * quantizedSelector) / 3u) & 0xffu;
    return (TsncReal)result / (TsncReal)255.0f;
}

TsncFloat3 tsncGetLatentPixel(RWStructuredBuffer<TsncGradientData> gradientData,
                              StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                              StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                              TsncUInt32x2 pixelPosition,
                              TsncUInt32 mipLevel)
{
    return TsncFloat3(tsncGetLatentValue(gradientData, mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, 0u),
                      tsncGetLatentValue(gradientData, mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, 1u),
                      tsncGetLatentValue(gradientData, mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, 2u));
}

void tsncLatentPixelBackward(RWStructuredBuffer<TsncGradientData> gradientData,
                             StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                             StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                             TsncUInt32x2 pixelPosition,
                             TsncUInt32 mipLevel,
                             TsncFloat3 gradient)
{
    TsncUInt32 selectorIndex    = tsncGetLatentSelectorIndex(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel);
    TsncReal   selectorValue    = tsncSigmoid(gradientData[selectorIndex].value);
    TsncReal   selectorGradient = (TsncReal)0.0f;

    [unroll]
    for (TsncUInt32 channelIndex = 0u; channelIndex < 3u; ++channelIndex)
    {
        TsncUInt32 endpoint0Index = tsncGetLatentEndpoint0Index(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, channelIndex);
        TsncUInt32 endpoint1Index = tsncGetLatentEndpoint1Index(mipDimensionsBuffer, mipOffsetBuffer, pixelPosition, mipLevel, channelIndex);
        TsncReal   endpoint0Value = tsncSigmoid(gradientData[endpoint0Index].value);
        TsncReal   endpoint1Value = tsncSigmoid(gradientData[endpoint1Index].value);

        tsncStoreGradient(gradientData, endpoint0Index, gradient[channelIndex] * ((TsncReal)1.0f - selectorValue));
        tsncStoreGradient(gradientData, endpoint1Index, gradient[channelIndex] * selectorValue);
        selectorGradient += gradient[channelIndex] * (endpoint1Value - endpoint0Value);
    }

    tsncStoreGradient(gradientData, selectorIndex, selectorGradient);
}

void tsncGetBilinearCoordinates(TsncLatentTextureConstants constants,
                                StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                TsncFloat2 textureCoordinates,
                                TsncUInt32 mipLevel,
                                out TsncUInt32x2 coordinate0,
                                out TsncUInt32x2 coordinate1,
                                out TsncFloat2 interpolationFraction)
{
    TsncFloat2 shiftedTextureCoordinates = textureCoordinates + constants.textureCoordinateShift - TsncFloat2(0.5f, 0.5f) / TsncFloat2(mipDimensionsBuffer.Load(0u));
    TsncUInt32x2 mipDimensions           = mipDimensionsBuffer.Load(mipLevel);
    TsncFloat2 pixelPosition             = shiftedTextureCoordinates * TsncFloat2(mipDimensions);
    coordinate0 = clamp(TsncUInt32x2(TsncInt32x2(pixelPosition)), TsncUInt32x2(0u, 0u), mipDimensions - 1u);
    coordinate1 = min(coordinate0 + 1u, mipDimensions - 1u);
    interpolationFraction = saturate(pixelPosition - TsncFloat2(coordinate0));
}

TsncFloat3 tsncSampleLatentBilinear(RWStructuredBuffer<TsncGradientData> gradientData,
                                    StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                    StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                    TsncLatentTextureConstants constants,
                                    TsncFloat2 textureCoordinates,
                                    TsncUInt32 mipLevel)
{
    TsncUInt32x2 coordinate0;
    TsncUInt32x2 coordinate1;
    TsncFloat2   interpolationFraction;
    tsncGetBilinearCoordinates(constants, mipDimensionsBuffer, textureCoordinates, mipLevel, coordinate0, coordinate1, interpolationFraction);

    TsncFloat3 pixel00 = tsncGetLatentPixel(gradientData, mipDimensionsBuffer, mipOffsetBuffer, coordinate0, mipLevel);
    TsncFloat3 pixel10 = tsncGetLatentPixel(gradientData, mipDimensionsBuffer, mipOffsetBuffer, TsncUInt32x2(coordinate1.x, coordinate0.y), mipLevel);
    TsncFloat3 pixel01 = tsncGetLatentPixel(gradientData, mipDimensionsBuffer, mipOffsetBuffer, TsncUInt32x2(coordinate0.x, coordinate1.y), mipLevel);
    TsncFloat3 pixel11 = tsncGetLatentPixel(gradientData, mipDimensionsBuffer, mipOffsetBuffer, coordinate1, mipLevel);
    return lerp(lerp(pixel00, pixel10, interpolationFraction.x), lerp(pixel01, pixel11, interpolationFraction.x), interpolationFraction.y);
}

TsncFloat3 tsncSampleLatentTrilinear(RWStructuredBuffer<TsncGradientData> gradientData,
                                     StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                     StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                     TsncLatentTextureConstants constants,
                                     TsncFloat2 textureCoordinates,
                                     TsncReal mipLevel)
{
    TsncUInt32 mipLevel0 = (TsncUInt32)mipLevel;
    TsncUInt32 mipLevel1 = min(mipLevel0 + 1u, constants.mipLevelCount - 1u);
    TsncFloat3 value0    = tsncSampleLatentBilinear(gradientData, mipDimensionsBuffer, mipOffsetBuffer, constants, textureCoordinates, mipLevel0);
    TsncFloat3 value1    = tsncSampleLatentBilinear(gradientData, mipDimensionsBuffer, mipOffsetBuffer, constants, textureCoordinates, mipLevel1);
    return lerp(value0, value1, saturate(mipLevel - (TsncReal)mipLevel0));
}

void tsncSampleLatentBilinearBackward(RWStructuredBuffer<TsncGradientData> gradientData,
                                      StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                      StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                      TsncLatentTextureConstants constants,
                                      TsncFloat2 textureCoordinates,
                                      TsncUInt32 mipLevel,
                                      TsncFloat3 gradient)
{
    TsncUInt32x2 coordinate0;
    TsncUInt32x2 coordinate1;
    TsncFloat2   interpolationFraction;
    tsncGetBilinearCoordinates(constants, mipDimensionsBuffer, textureCoordinates, mipLevel, coordinate0, coordinate1, interpolationFraction);

    TsncFloat3 gradient0  = ((TsncReal)1.0f - interpolationFraction.y) * gradient;
    TsncFloat3 gradient1  = interpolationFraction.y * gradient;
    TsncFloat3 gradient00 = ((TsncReal)1.0f - interpolationFraction.x) * gradient0;
    TsncFloat3 gradient10 = interpolationFraction.x * gradient0;
    TsncFloat3 gradient01 = ((TsncReal)1.0f - interpolationFraction.x) * gradient1;
    TsncFloat3 gradient11 = interpolationFraction.x * gradient1;

    tsncLatentPixelBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, coordinate1, mipLevel, gradient11);
    tsncLatentPixelBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, TsncUInt32x2(coordinate0.x, coordinate1.y), mipLevel, gradient01);
    tsncLatentPixelBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, TsncUInt32x2(coordinate1.x, coordinate0.y), mipLevel, gradient10);
    tsncLatentPixelBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, coordinate0, mipLevel, gradient00);
}

void tsncSampleLatentTrilinearBackward(RWStructuredBuffer<TsncGradientData> gradientData,
                                       StructuredBuffer<TsncUInt32x2> mipDimensionsBuffer,
                                       StructuredBuffer<TsncUInt32> mipOffsetBuffer,
                                       TsncLatentTextureConstants constants,
                                       TsncFloat2 textureCoordinates,
                                       TsncReal mipLevel,
                                       TsncFloat3 gradient)
{
    TsncUInt32 mipLevel0            = (TsncUInt32)mipLevel;
    TsncUInt32 mipLevel1            = min(mipLevel0 + 1u, constants.mipLevelCount - 1u);
    TsncReal   interpolationFraction = saturate(mipLevel - (TsncReal)mipLevel0);
    tsncSampleLatentBilinearBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, constants, textureCoordinates, mipLevel1, interpolationFraction * gradient);
    tsncSampleLatentBilinearBackward(gradientData, mipDimensionsBuffer, mipOffsetBuffer, constants, textureCoordinates, mipLevel0, ((TsncReal)1.0f - interpolationFraction) * gradient);
}

void tsncModelLayer0Forward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                            TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                            out TsncReal outputChannels[TSNC_MODEL_LAYER0_OUT])
{
    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER0_OUT; ++outputIndex)
        outputChannels[outputIndex] = modelLayerData[TSNC_MODEL_LAYER0_IN * TSNC_MODEL_LAYER0_OUT + outputIndex].value;

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER0_IN; ++inputIndex)
        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER0_OUT; ++outputIndex)
            outputChannels[outputIndex] = mad(modelLayerData[inputIndex * TSNC_MODEL_LAYER0_OUT + outputIndex].value, inputChannels[inputIndex], outputChannels[outputIndex]);
}

void tsncModelLayer1Forward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                            TsncReal inputChannels[TSNC_MODEL_LAYER1_IN],
                            out TsncReal outputChannels[TSNC_MODEL_LAYER1_OUT])
{
    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER1_OUT; ++outputIndex)
        outputChannels[outputIndex] = modelLayerData[TSNC_MODEL_LAYER1_IN * TSNC_MODEL_LAYER1_OUT + outputIndex].value;

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER1_IN; ++inputIndex)
        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER1_OUT; ++outputIndex)
            outputChannels[outputIndex] = mad(modelLayerData[inputIndex * TSNC_MODEL_LAYER1_OUT + outputIndex].value, inputChannels[inputIndex], outputChannels[outputIndex]);
}

void tsncModelLayer2Forward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                            TsncReal inputChannels[TSNC_MODEL_LAYER2_IN],
                            out TsncReal outputChannels[TSNC_MODEL_LAYER2_OUT])
{
    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
        outputChannels[outputIndex] = modelLayerData[TSNC_MODEL_LAYER2_IN * TSNC_MODEL_LAYER2_OUT + outputIndex].value;

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER2_IN; ++inputIndex)
        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
            outputChannels[outputIndex] = mad(modelLayerData[inputIndex * TSNC_MODEL_LAYER2_OUT + outputIndex].value, inputChannels[inputIndex], outputChannels[outputIndex]);
}

void tsncApplyModelLayer0Activation(TsncReal inputChannels[TSNC_MODEL_LAYER0_OUT], out TsncReal outputChannels[TSNC_MODEL_LAYER0_OUT])
{
    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER0_OUT; ++channelIndex)
        outputChannels[channelIndex] = tsncActivation(inputChannels[channelIndex]);
}

void tsncApplyModelLayer1Activation(TsncReal inputChannels[TSNC_MODEL_LAYER1_OUT], out TsncReal outputChannels[TSNC_MODEL_LAYER1_OUT])
{
    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER1_OUT; ++channelIndex)
        outputChannels[channelIndex] = tsncActivation(inputChannels[channelIndex]);
}

void tsncModelForward(RWStructuredBuffer<TsncGradientData> modelLayer0Data,
                      RWStructuredBuffer<TsncGradientData> modelLayer1Data,
                      RWStructuredBuffer<TsncGradientData> modelLayer2Data,
                      TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                      out TsncReal outputChannels[TSNC_MODEL_LAYER2_OUT])
{
    TsncReal hiddenLayer0PreActivation[TSNC_MODEL_LAYER0_OUT];
    TsncReal hiddenLayer0[TSNC_MODEL_LAYER0_OUT];
    TsncReal hiddenLayer1PreActivation[TSNC_MODEL_LAYER1_OUT];
    TsncReal hiddenLayer1[TSNC_MODEL_LAYER1_OUT];

    tsncModelLayer0Forward(modelLayer0Data, inputChannels, hiddenLayer0PreActivation);
    tsncApplyModelLayer0Activation(hiddenLayer0PreActivation, hiddenLayer0);
    tsncModelLayer1Forward(modelLayer1Data, hiddenLayer0, hiddenLayer1PreActivation);
    tsncApplyModelLayer1Activation(hiddenLayer1PreActivation, hiddenLayer1);
    tsncModelLayer2Forward(modelLayer2Data, hiddenLayer1, outputChannels);
}

#if defined(TSNC_ENTRY_BACKWARD)
void tsncModelLayer2Backward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                             TsncReal inputChannels[TSNC_MODEL_LAYER2_IN],
                             TsncReal outputGradient[TSNC_MODEL_LAYER2_OUT],
                             out TsncReal inputGradient[TSNC_MODEL_LAYER2_IN],
                             TsncUInt32 groupIndex)
{
    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER2_IN; ++inputIndex)
        inputGradient[inputIndex] = (TsncReal)0.0f;

    if (groupIndex < TSNC_MODEL_LAYER2_OUT)
        gs_tsncGroupGrad[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
    {
        TsncReal waveSum = WaveActiveSum(outputGradient[outputIndex]);
        if (WaveIsFirstLane())
            tsncAtomicAddGroupGradient(outputIndex, waveSum);
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupIndex < TSNC_MODEL_LAYER2_OUT)
        tsncAtomicAddGlobalGradient(modelLayerData, TSNC_MODEL_LAYER2_IN * TSNC_MODEL_LAYER2_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER2_IN; ++inputIndex)
    {
        if (groupIndex < TSNC_MODEL_LAYER2_OUT)
            gs_tsncGroupGrad[groupIndex] = 0u;
        GroupMemoryBarrierWithGroupSync();

        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER2_OUT; ++outputIndex)
        {
            TsncUInt32 weightIndex = inputIndex * TSNC_MODEL_LAYER2_OUT + outputIndex;
            TsncReal   weight      = modelLayerData[weightIndex].value;
            TsncReal   waveSum     = WaveActiveSum(outputGradient[outputIndex] * inputChannels[inputIndex]);
            if (WaveIsFirstLane())
                tsncAtomicAddGroupGradient(outputIndex, waveSum);
            inputGradient[inputIndex] = mad(weight, outputGradient[outputIndex], inputGradient[inputIndex]);
        }

        GroupMemoryBarrierWithGroupSync();

        if (groupIndex < TSNC_MODEL_LAYER2_OUT)
            tsncAtomicAddGlobalGradient(modelLayerData, inputIndex * TSNC_MODEL_LAYER2_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));
    }
}

void tsncModelLayer1Backward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                             TsncReal inputChannels[TSNC_MODEL_LAYER1_IN],
                             TsncReal outputGradient[TSNC_MODEL_LAYER1_OUT],
                             out TsncReal inputGradient[TSNC_MODEL_LAYER1_IN],
                             TsncUInt32 groupIndex)
{
    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER1_IN; ++inputIndex)
        inputGradient[inputIndex] = (TsncReal)0.0f;

    if (groupIndex < TSNC_MODEL_LAYER1_OUT)
        gs_tsncGroupGrad[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER1_OUT; ++outputIndex)
    {
        TsncReal waveSum = WaveActiveSum(outputGradient[outputIndex]);
        if (WaveIsFirstLane())
            tsncAtomicAddGroupGradient(outputIndex, waveSum);
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupIndex < TSNC_MODEL_LAYER1_OUT)
        tsncAtomicAddGlobalGradient(modelLayerData, TSNC_MODEL_LAYER1_IN * TSNC_MODEL_LAYER1_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER1_IN; ++inputIndex)
    {
        if (groupIndex < TSNC_MODEL_LAYER1_OUT)
            gs_tsncGroupGrad[groupIndex] = 0u;
        GroupMemoryBarrierWithGroupSync();

        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER1_OUT; ++outputIndex)
        {
            TsncUInt32 weightIndex = inputIndex * TSNC_MODEL_LAYER1_OUT + outputIndex;
            TsncReal   weight      = modelLayerData[weightIndex].value;
            TsncReal   waveSum     = WaveActiveSum(outputGradient[outputIndex] * inputChannels[inputIndex]);
            if (WaveIsFirstLane())
                tsncAtomicAddGroupGradient(outputIndex, waveSum);
            inputGradient[inputIndex] = mad(weight, outputGradient[outputIndex], inputGradient[inputIndex]);
        }

        GroupMemoryBarrierWithGroupSync();

        if (groupIndex < TSNC_MODEL_LAYER1_OUT)
            tsncAtomicAddGlobalGradient(modelLayerData, inputIndex * TSNC_MODEL_LAYER1_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));
    }
}

void tsncModelLayer0Backward(RWStructuredBuffer<TsncGradientData> modelLayerData,
                             TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                             TsncReal outputGradient[TSNC_MODEL_LAYER0_OUT],
                             out TsncReal inputGradient[TSNC_MODEL_LAYER0_IN],
                             TsncUInt32 groupIndex)
{
    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER0_IN; ++inputIndex)
        inputGradient[inputIndex] = (TsncReal)0.0f;

    if (groupIndex < TSNC_MODEL_LAYER0_OUT)
        gs_tsncGroupGrad[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER0_OUT; ++outputIndex)
    {
        TsncReal waveSum = WaveActiveSum(outputGradient[outputIndex]);
        if (WaveIsFirstLane())
            tsncAtomicAddGroupGradient(outputIndex, waveSum);
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupIndex < TSNC_MODEL_LAYER0_OUT)
        tsncAtomicAddGlobalGradient(modelLayerData, TSNC_MODEL_LAYER0_IN * TSNC_MODEL_LAYER0_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));

    for (TsncUInt32 inputIndex = 0u; inputIndex < TSNC_MODEL_LAYER0_IN; ++inputIndex)
    {
        if (groupIndex < TSNC_MODEL_LAYER0_OUT)
            gs_tsncGroupGrad[groupIndex] = 0u;
        GroupMemoryBarrierWithGroupSync();

        for (TsncUInt32 outputIndex = 0u; outputIndex < TSNC_MODEL_LAYER0_OUT; ++outputIndex)
        {
            TsncUInt32 weightIndex = inputIndex * TSNC_MODEL_LAYER0_OUT + outputIndex;
            TsncReal   weight      = modelLayerData[weightIndex].value;
            TsncReal   waveSum     = WaveActiveSum(outputGradient[outputIndex] * inputChannels[inputIndex]);
            if (WaveIsFirstLane())
                tsncAtomicAddGroupGradient(outputIndex, waveSum);
            inputGradient[inputIndex] = mad(weight, outputGradient[outputIndex], inputGradient[inputIndex]);
        }

        GroupMemoryBarrierWithGroupSync();

        if (groupIndex < TSNC_MODEL_LAYER0_OUT)
            tsncAtomicAddGlobalGradient(modelLayerData, inputIndex * TSNC_MODEL_LAYER0_OUT + groupIndex, asfloat(gs_tsncGroupGrad[groupIndex]));
    }
}

void tsncModelBackward(RWStructuredBuffer<TsncGradientData> modelLayer0Data,
                       RWStructuredBuffer<TsncGradientData> modelLayer1Data,
                       RWStructuredBuffer<TsncGradientData> modelLayer2Data,
                       TsncReal inputChannels[TSNC_MODEL_LAYER0_IN],
                       TsncReal outputGradient[TSNC_MODEL_LAYER2_OUT],
                       out TsncReal inputGradient[TSNC_MODEL_LAYER0_IN],
                       TsncUInt32 groupIndex)
{
    TsncReal hiddenLayer0PreActivation[TSNC_MODEL_LAYER0_OUT];
    TsncReal hiddenLayer0[TSNC_MODEL_LAYER0_OUT];
    TsncReal hiddenLayer1PreActivation[TSNC_MODEL_LAYER1_OUT];
    TsncReal hiddenLayer1[TSNC_MODEL_LAYER1_OUT];
    tsncModelLayer0Forward(modelLayer0Data, inputChannels, hiddenLayer0PreActivation);
    tsncApplyModelLayer0Activation(hiddenLayer0PreActivation, hiddenLayer0);
    tsncModelLayer1Forward(modelLayer1Data, hiddenLayer0, hiddenLayer1PreActivation);
    tsncApplyModelLayer1Activation(hiddenLayer1PreActivation, hiddenLayer1);

    TsncReal hiddenLayer1Gradient[TSNC_MODEL_LAYER2_IN];
    TsncReal hiddenLayer1PreActivationGradient[TSNC_MODEL_LAYER1_OUT];
    TsncReal hiddenLayer0Gradient[TSNC_MODEL_LAYER1_IN];
    TsncReal hiddenLayer0PreActivationGradient[TSNC_MODEL_LAYER0_OUT];
    tsncModelLayer2Backward(modelLayer2Data, hiddenLayer1, outputGradient, hiddenLayer1Gradient, groupIndex);

    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER1_OUT; ++channelIndex)
        hiddenLayer1PreActivationGradient[channelIndex] = hiddenLayer1Gradient[channelIndex] * tsncActivationDerivative(hiddenLayer1PreActivation[channelIndex]);

    tsncModelLayer1Backward(modelLayer1Data, hiddenLayer0, hiddenLayer1PreActivationGradient, hiddenLayer0Gradient, groupIndex);

    for (TsncUInt32 channelIndex = 0u; channelIndex < TSNC_MODEL_LAYER0_OUT; ++channelIndex)
        hiddenLayer0PreActivationGradient[channelIndex] = hiddenLayer0Gradient[channelIndex] * tsncActivationDerivative(hiddenLayer0PreActivation[channelIndex]);

    tsncModelLayer0Backward(modelLayer0Data, inputChannels, hiddenLayer0PreActivationGradient, inputGradient, groupIndex);
}
#endif

#endif