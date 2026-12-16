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

// Vulkan GLSL (4.60 / SPIR-V 1.6) implementation of Intel(R) TSNC runtime decoding.
//
// Required extensions in the including shader:
//   - Always:
//       #extension GL_EXT_buffer_reference : require
//   - When TSNC_FP16 is defined:
//       #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
//   - When TSNC_VK_COOPVEC_IMPLEMENTATION is defined (requires TSNC_FP16):
//       #extension GL_NV_cooperative_vector : require
//       #extension GL_KHR_memory_scope_semantics : require

#ifndef TSNC_INFERENCE_VK_GLSL
#define TSNC_INFERENCE_VK_GLSL

#define TSNC_MAX_CHANNELS           12
#define TSNC_TEXTURE_BUNDLE_LAYERS  3
#define TSNC_MODEL_LAYER0_IN        TSNC_MAX_CHANNELS

#ifndef TSNC_MODEL_LAYER1_IN
#define TSNC_MODEL_LAYER1_IN        32
#endif

#ifndef TSNC_MODEL_LAYER2_IN
#define TSNC_MODEL_LAYER2_IN        32
#endif

#ifndef TSNC_MODEL_LAYER2_OUT
#define TSNC_MODEL_LAYER2_OUT       9
#endif

#define TSNC_MODEL_LAYER0_OUT       TSNC_MODEL_LAYER1_IN
#define TSNC_MODEL_LAYER1_OUT       TSNC_MODEL_LAYER2_IN
#define TSNC_MAX_LAYER_SIZE         ((TSNC_MODEL_LAYER0_OUT) > (TSNC_MODEL_LAYER1_OUT) ? (TSNC_MODEL_LAYER0_OUT) : (TSNC_MODEL_LAYER1_OUT))

#if !((TSNC_MODEL_LAYER2_OUT == 6) || (TSNC_MODEL_LAYER2_OUT == 9) || (TSNC_MODEL_LAYER2_OUT == 12))
#error Only 6, 9 or 12 output channels are supported for TSNC_MODEL_LAYER2_OUT.
#endif

#if !((TSNC_MODEL_LAYER1_IN == 16) || (TSNC_MODEL_LAYER1_IN == 32) || (TSNC_MODEL_LAYER1_IN == 64))
#error Only 16, 32 or 64 input channels are supported for TSNC_MODEL_LAYER1_IN.
#endif

#if !((TSNC_MODEL_LAYER2_IN == 16) || (TSNC_MODEL_LAYER2_IN == 32) || (TSNC_MODEL_LAYER2_IN == 64))
#error Only 16, 32 or 64 input channels are supported for TSNC_MODEL_LAYER2_IN.
#endif

#if (defined(TSNC_ACTIVATION_RELU) && defined(TSNC_ACTIVATION_SILU)) || \
    (defined(TSNC_ACTIVATION_RELU) && defined(TSNC_ACTIVATION_GELU)) || \
    (defined(TSNC_ACTIVATION_SILU) && defined(TSNC_ACTIVATION_GELU))
#error Choose only one TSNC activation function.
#elif !defined(TSNC_ACTIVATION_RELU) && !defined(TSNC_ACTIVATION_SILU) && !defined(TSNC_ACTIVATION_GELU)
#define TSNC_ACTIVATION_RELU 1
#endif

#if defined(TSNC_VK_FMA_IMPLEMENTATION) && defined(TSNC_VK_COOPVEC_IMPLEMENTATION)
#error Choose only one of TSNC_VK_FMA_IMPLEMENTATION or TSNC_VK_COOPVEC_IMPLEMENTATION.
#elif !defined(TSNC_VK_FMA_IMPLEMENTATION) && !defined(TSNC_VK_COOPVEC_IMPLEMENTATION)
#error Choose one of TSNC_VK_FMA_IMPLEMENTATION or TSNC_VK_COOPVEC_IMPLEMENTATION.
#endif

#if defined(TSNC_FP32) && defined(TSNC_FP16)
#error Choose only one of TSNC_FP32 or TSNC_FP16.
#elif !defined(TSNC_FP32) && !defined(TSNC_FP16)
#error Choose one of TSNC_FP32 or TSNC_FP16.
#endif

#if defined(TSNC_VK_COOPVEC_IMPLEMENTATION)
#if !defined(TSNC_FP16)
#error TSNC_VK_COOPVEC_IMPLEMENTATION requires TSNC_FP16.
#endif
#endif

#if defined(TSNC_FP16)
#define TsncReal  float16_t
#define TsncReal4 f16vec4
#else
#define TsncReal  float
#define TsncReal4 vec4
#endif

#if defined(TSNC_VK_COOPVEC_IMPLEMENTATION)

// Raw byte-addressable storage buffer references holding driver-converted
// VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV FP16 weights and FP16 biases.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer TsncBufferReal
{
    uint data[];
};

struct TsncChannels
{
    coopvecNV<TsncReal, TSNC_MAX_CHANNELS> data;
};

#else  // TSNC_VK_FMA_IMPLEMENTATION

// Vectorized storage buffer references holding tsncNetworkLayerConvert()-packed weights
// and 4-element-aligned bias vectors (identical layout to HLSL TSNC_FMA_IMPLEMENTATION).
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer TsncBufferReal
{
    TsncReal4 data[];
};

struct TsncChannels
{
    TsncReal data[TSNC_MAX_CHANNELS];
};

#endif

struct TsncModelLayer
{
    TsncBufferReal weightBuffer;
    TsncBufferReal biasesBuffer;
};

struct TsncModel
{
    TsncModelLayer layers[TSNC_TEXTURE_BUNDLE_LAYERS];
};

TsncReal tsncActivationScalar(TsncReal value)
{
#if defined(TSNC_ACTIVATION_RELU)
    return max(value, TsncReal(0.0));
#elif defined(TSNC_ACTIVATION_SILU)
    return value * (TsncReal(1.0) / (TsncReal(1.0) + exp(-value)));
#elif defined(TSNC_ACTIVATION_GELU)
    return TsncReal(0.5) * value * (TsncReal(1.0) + value / sqrt(TsncReal(0.544790) + value * value));
#endif
}

void tsncSetChannelData(inout TsncChannels channels, uint channel, TsncReal value)
{
    if (channel < uint(TSNC_MAX_CHANNELS))
    {
        channels.data[channel] = value;
    }
}

#if defined(TSNC_VK_COOPVEC_IMPLEMENTATION)

coopvecNV<TsncReal, 16> tsncActivationCoopVec16(coopvecNV<TsncReal, 16> value)
{
#if defined(TSNC_ACTIVATION_RELU)
    return max(value, coopvecNV<TsncReal, 16>(TsncReal(0.0)));
#else
    coopvecNV<TsncReal, 16> result;
    for (int i = 0; i < 16; ++i)
    {
        result[i] = tsncActivationScalar(value[i]);
    }
    return result;
#endif
}

coopvecNV<TsncReal, 32> tsncActivationCoopVec32(coopvecNV<TsncReal, 32> value)
{
#if defined(TSNC_ACTIVATION_RELU)
    return max(value, coopvecNV<TsncReal, 32>(TsncReal(0.0)));
#else
    coopvecNV<TsncReal, 32> result;
    for (int i = 0; i < 32; ++i)
    {
        result[i] = tsncActivationScalar(value[i]);
    }
    return result;
#endif
}

coopvecNV<TsncReal, 64> tsncActivationCoopVec64(coopvecNV<TsncReal, 64> value)
{
#if defined(TSNC_ACTIVATION_RELU)
    return max(value, coopvecNV<TsncReal, 64>(TsncReal(0.0)));
#else
    coopvecNV<TsncReal, 64> result;
    for (int i = 0; i < 64; ++i)
    {
        result[i] = tsncActivationScalar(value[i]);
    }
    return result;
#endif
}

void tsncDecode(inout TsncChannels channels, TsncModel model)
{
    coopvecNV<TsncReal, TSNC_MODEL_LAYER0_OUT> layer0;
    coopVecMatMulAddNV(layer0,
                       channels.data,
                       gl_ComponentTypeFloat16NV,
                       model.layers[0].weightBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       model.layers[0].biasesBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       TSNC_MODEL_LAYER0_OUT,
                       TSNC_MODEL_LAYER0_IN,
                       gl_CooperativeVectorMatrixLayoutInferencingOptimalNV,
                       false,
                       0);
#if TSNC_MODEL_LAYER0_OUT == 16
    layer0 = tsncActivationCoopVec16(layer0);
#elif TSNC_MODEL_LAYER0_OUT == 32
    layer0 = tsncActivationCoopVec32(layer0);
#else
    layer0 = tsncActivationCoopVec64(layer0);
#endif

    coopvecNV<TsncReal, TSNC_MODEL_LAYER1_OUT> layer1;
    coopVecMatMulAddNV(layer1,
                       layer0,
                       gl_ComponentTypeFloat16NV,
                       model.layers[1].weightBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       model.layers[1].biasesBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       TSNC_MODEL_LAYER1_OUT,
                       TSNC_MODEL_LAYER1_IN,
                       gl_CooperativeVectorMatrixLayoutInferencingOptimalNV,
                       false,
                       0);
#if TSNC_MODEL_LAYER1_OUT == 16
    layer1 = tsncActivationCoopVec16(layer1);
#elif TSNC_MODEL_LAYER1_OUT == 32
    layer1 = tsncActivationCoopVec32(layer1);
#else
    layer1 = tsncActivationCoopVec64(layer1);
#endif

    coopvecNV<TsncReal, TSNC_MODEL_LAYER2_OUT> layer2;
    coopVecMatMulAddNV(layer2,
                       layer1,
                       gl_ComponentTypeFloat16NV,
                       model.layers[2].weightBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       model.layers[2].biasesBuffer.data,
                       0,
                       gl_ComponentTypeFloat16NV,
                       TSNC_MODEL_LAYER2_OUT,
                       TSNC_MODEL_LAYER2_IN,
                       gl_CooperativeVectorMatrixLayoutInferencingOptimalNV,
                       false,
                       0);

    channels.data[0] = layer2[0];
    channels.data[1] = layer2[1];
    channels.data[2] = layer2[2];
#if (TSNC_MODEL_LAYER2_OUT > 3)
    channels.data[3] = layer2[3];
    channels.data[4] = layer2[4];
    channels.data[5] = layer2[5];
#endif
#if (TSNC_MODEL_LAYER2_OUT > 6)
    channels.data[6] = layer2[6];
    channels.data[7] = layer2[7];
    channels.data[8] = layer2[8];
#endif
#if (TSNC_MODEL_LAYER2_OUT > 9)
    channels.data[9]  = layer2[9];
    channels.data[10] = layer2[10];
    channels.data[11] = layer2[11];
#endif
}

#else  // TSNC_VK_FMA_IMPLEMENTATION

void tsncDecodeLayer0(TsncChannels channels, TsncModel model, inout TsncReal intermediateBuffer[TSNC_MAX_LAYER_SIZE * 2])
{
    for (uint xTile = 0u; xTile < uint(TSNC_MODEL_LAYER0_OUT); xTile += 8u)
    {
        TsncReal4 acc0 = model.layers[0].biasesBuffer.data[(xTile >> 2u) + 0u];
        TsncReal4 acc1 = model.layers[0].biasesBuffer.data[(xTile >> 2u) + 1u];

        for (uint y = 0u; y < uint(TSNC_MODEL_LAYER0_IN); ++y)
        {
            const TsncReal  inputVal         = channels.data[y];
            const uint      weightVectorBase = ((xTile * uint(TSNC_MODEL_LAYER0_IN)) >> 2u) + (y << 1u);
            const TsncReal4 weight0          = model.layers[0].weightBuffer.data[weightVectorBase + 0u];
            const TsncReal4 weight1          = model.layers[0].weightBuffer.data[weightVectorBase + 1u];

            acc0 = fma(weight0, TsncReal4(inputVal), acc0);
            acc1 = fma(weight1, TsncReal4(inputVal), acc1);
        }

        intermediateBuffer[xTile + 0u] = tsncActivationScalar(acc0.x);
        intermediateBuffer[xTile + 1u] = tsncActivationScalar(acc0.y);
        intermediateBuffer[xTile + 2u] = tsncActivationScalar(acc0.z);
        intermediateBuffer[xTile + 3u] = tsncActivationScalar(acc0.w);
        intermediateBuffer[xTile + 4u] = tsncActivationScalar(acc1.x);
        intermediateBuffer[xTile + 5u] = tsncActivationScalar(acc1.y);
        intermediateBuffer[xTile + 6u] = tsncActivationScalar(acc1.z);
        intermediateBuffer[xTile + 7u] = tsncActivationScalar(acc1.w);
    }
}

void tsncDecodeLayer1(TsncModel model, inout TsncReal intermediateBuffer[TSNC_MAX_LAYER_SIZE * 2])
{
    const uint writeOffset = uint(TSNC_MAX_LAYER_SIZE);

    for (uint xTile = 0u; xTile < uint(TSNC_MODEL_LAYER1_OUT); xTile += 8u)
    {
        TsncReal4 acc0 = model.layers[1].biasesBuffer.data[(xTile >> 2u) + 0u];
        TsncReal4 acc1 = model.layers[1].biasesBuffer.data[(xTile >> 2u) + 1u];

        for (uint y = 0u; y < uint(TSNC_MODEL_LAYER1_IN); ++y)
        {
            const TsncReal  inputVal         = intermediateBuffer[y];
            const uint      weightVectorBase = ((xTile * uint(TSNC_MODEL_LAYER1_IN)) >> 2u) + (y << 1u);
            const TsncReal4 weight0          = model.layers[1].weightBuffer.data[weightVectorBase + 0u];
            const TsncReal4 weight1          = model.layers[1].weightBuffer.data[weightVectorBase + 1u];

            acc0 = fma(weight0, TsncReal4(inputVal), acc0);
            acc1 = fma(weight1, TsncReal4(inputVal), acc1);
        }

        intermediateBuffer[writeOffset + xTile + 0u] = tsncActivationScalar(acc0.x);
        intermediateBuffer[writeOffset + xTile + 1u] = tsncActivationScalar(acc0.y);
        intermediateBuffer[writeOffset + xTile + 2u] = tsncActivationScalar(acc0.z);
        intermediateBuffer[writeOffset + xTile + 3u] = tsncActivationScalar(acc0.w);
        intermediateBuffer[writeOffset + xTile + 4u] = tsncActivationScalar(acc1.x);
        intermediateBuffer[writeOffset + xTile + 5u] = tsncActivationScalar(acc1.y);
        intermediateBuffer[writeOffset + xTile + 6u] = tsncActivationScalar(acc1.z);
        intermediateBuffer[writeOffset + xTile + 7u] = tsncActivationScalar(acc1.w);
    }
}

void tsncDecodeLayer2(inout TsncChannels channels, TsncModel model, TsncReal intermediateBuffer[TSNC_MAX_LAYER_SIZE * 2])
{
    const uint readOffset = uint(TSNC_MAX_LAYER_SIZE);

    TsncReal4 acc0 = model.layers[2].biasesBuffer.data[0u];
#if (TSNC_MODEL_LAYER2_OUT > 4)
    TsncReal4 acc1 = model.layers[2].biasesBuffer.data[1u];
#endif
#if (TSNC_MODEL_LAYER2_OUT > 8)
    TsncReal4 acc2 = model.layers[2].biasesBuffer.data[2u];
#endif

    for (uint y = 0u; y < uint(TSNC_MODEL_LAYER2_IN); ++y)
    {
        const TsncReal  inputVal         = intermediateBuffer[readOffset + y];
        const uint      weightVectorBase = y * uint((TSNC_MODEL_LAYER2_OUT + 3) / 4);
        const TsncReal4 weightX          = model.layers[2].weightBuffer.data[weightVectorBase + 0u];
#if (TSNC_MODEL_LAYER2_OUT > 4)
        const TsncReal4 weightY          = model.layers[2].weightBuffer.data[weightVectorBase + 1u];
#endif
#if (TSNC_MODEL_LAYER2_OUT > 8)
        const TsncReal4 weightZ          = model.layers[2].weightBuffer.data[weightVectorBase + 2u];
#endif

        acc0 = fma(weightX, TsncReal4(inputVal), acc0);
#if (TSNC_MODEL_LAYER2_OUT > 4)
        acc1 = fma(weightY, TsncReal4(inputVal), acc1);
#endif
#if (TSNC_MODEL_LAYER2_OUT > 8)
        acc2 = fma(weightZ, TsncReal4(inputVal), acc2);
#endif
    }

    channels.data[0] = acc0.x;
    channels.data[1] = acc0.y;
    channels.data[2] = acc0.z;
#if (TSNC_MODEL_LAYER2_OUT > 3)
    channels.data[3] = acc0.w;
    channels.data[4] = acc1.x;
    channels.data[5] = acc1.y;
#endif
#if (TSNC_MODEL_LAYER2_OUT > 6)
    channels.data[6] = acc1.z;
    channels.data[7] = acc1.w;
    channels.data[8] = acc2.x;
#endif
#if (TSNC_MODEL_LAYER2_OUT > 9)
    channels.data[9]  = acc2.y;
    channels.data[10] = acc2.z;
    channels.data[11] = acc2.w;
#endif
}

void tsncDecode(inout TsncChannels channels, TsncModel model)
{
    TsncReal intermediateBuffer[TSNC_MAX_LAYER_SIZE * 2];

    tsncDecodeLayer0(channels, model, intermediateBuffer);
    tsncDecodeLayer1(model, intermediateBuffer);
    tsncDecodeLayer2(channels, model, intermediateBuffer);
}

#endif  // TSNC_VK_COOPVEC_IMPLEMENTATION
#endif  // TSNC_INFERENCE_VK_GLSL
