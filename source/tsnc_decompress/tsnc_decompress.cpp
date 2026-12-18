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

#include <host/tsnc_decompress/tsnc_decompress.h>
#include <host/tsnc_shared/tsnc_assert.h>
#include <host/tsnc_shared/tsnc_error.h>
#include <host/tsnc_shared/tsnc_half.h>
#include <string.h>

#define DECOMPRESS_OUTPUT_TEXTURE_COUNT_MIN (2)
#define DECOMPRESS_OUTPUT_TEXTURE_COUNT_MAX (4)
#define DECOMPRESS_MAX_INPUT_CHANNELS       (TSNC_TEXTURE_BUNDLE_MAX_LATENTS * TSNC_MAX_CHANNELS_PER_TEXTURE)
#define DECOMPRESS_MAX_HIDDEN_CHANNELS      (64)
#define DECOMPRESS_MAX_OUTPUT_CHANNELS      (DECOMPRESS_OUTPUT_TEXTURE_COUNT_MAX * TSNC_MAX_CHANNELS_PER_TEXTURE)

extern "C"
{
void ispcDecodeFloat16(const float* channels, uint32_t activation, TsncPoint dimensions[3], const TsncFloat16* weights[3], const TsncFloat16* biases[3], float* output);
void ispcDecodeFloat32(const float* channels, uint32_t activation, TsncPoint dimensions[3], const float* weights[3], const float* biases[3], float* output);
void ispcDecodeBlocksFloat16(const TsncBc1Block* block0,
                             const TsncBc1Block* block1,
                             const TsncBc1Block* block2,
                             const TsncBc1Block* block3,
                             uint32_t            activation,
                             TsncPoint           dimensions[3],
                             const TsncFloat16*  weights[3],
                             const TsncFloat16*  biases[3],
                             TsncColorRgba8*     outPixels);
void ispcDecodeBlocksFloat32(const TsncBc1Block* block0,
                             const TsncBc1Block* block1,
                             const TsncBc1Block* block2,
                             const TsncBc1Block* block3,
                             uint32_t            activation,
                             TsncPoint           dimensions[3],
                             const float*        weights[3],
                             const float*        biases[3],
                             TsncColorRgba8*     outPixels);
}

// The private contents of the decompression context.
typedef struct TsncDecompressionContext_Private
{
    TsncTextureBundle*      textureBundle;
    TsncActiviationFunction activation;
    TsncValueFormat         format;
    uint32_t                outputTextureCount;
    TsncPoint               dimensions[3];
    const void*             weights[3];
    const void*             biases[3];
} TsncDecompressionContext_Private;

// Create a decompression context
TSNC_INTERFACE tsncDecompressCreateContext(TsncTextureBundle* textureBundle, TsncDecompressionContext* outContext)
{
    TSNC_RETURN_ON_ERROR(textureBundle, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outContext, TSNC_ERROR_NULL_POINTER);

    TSNC_STATIC_ASSERT(sizeof(TsncDecompressionContext_Private) <= sizeof(TsncDecompressionContext));
    TsncDecompressionContext_Private* contextPrivate = (TsncDecompressionContext_Private*)outContext;
    TsncDecompressionContext_Private  tempContext    = {};

    TsncReturnCode returnCode = TSNC_OK;

    // Set up the model we are using.
    TsncActiviationFunction activationFunction = TSNC_ACTIVATION_FUNCTION_RELU;
    returnCode                                 = tsncTextureBundleGetActivationFunction(textureBundle, &activationFunction);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    TSNC_RETURN_ON_ERROR(activationFunction == TSNC_ACTIVATION_FUNCTION_RELU || activationFunction == TSNC_ACTIVATION_FUNCTION_SILU ||
                             activationFunction == TSNC_ACTIVATION_FUNCTION_GELU,
                         TSNC_ERROR_INVALID_FORMAT);

    tempContext.activation = activationFunction;

    uint32_t layerCount = 0;
    returnCode          = tsncTextureBundleGetNetworkLayerCount(textureBundle, &layerCount);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    TSNC_RETURN_ON_ERROR(layerCount == TSNC_TEXTURE_BUNDLE_MAX_LAYERS, TSNC_ERROR_INVALID_FORMAT);

    for (uint32_t currentLayerIndex = 0; currentLayerIndex < layerCount; ++currentLayerIndex)
    {
        TsncNetworkLayer* currentLayer            = NULL;
        uint32_t          currentLayerOutput      = 0;
        uint32_t          currentLayerInput       = 0;
        uint32_t          currentLayerWeightCount = 0;
        uint32_t          currentLayerBiasCount   = 0;
        void*             currentLayerWeights     = NULL;
        void*             currentLayerBiases      = NULL;
        TsncValueFormat   currentLayerFormat      = TSNC_VALUE_FORMAT_FLOAT32;

        // Get the layer data.
        returnCode = tsncTextureBundleGetNetworkLayerAtIndex(textureBundle, currentLayerIndex, &currentLayer);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetOutputCount(currentLayer, &currentLayerOutput);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetInputCount(currentLayer, &currentLayerInput);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetWeightCount(currentLayer, &currentLayerWeightCount);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetBiasCount(currentLayer, &currentLayerBiasCount);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetWeights(currentLayer, &currentLayerWeights);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetBiases(currentLayer, &currentLayerBiases);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncNetworkLayerGetFormat(currentLayer, &currentLayerFormat);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);

        // Validate backing buffers, element format, and counts.
        TSNC_RETURN_ON_ERROR(currentLayerWeights != NULL && currentLayerBiases != NULL, TSNC_ERROR_INVALID_FORMAT);
        TSNC_RETURN_ON_ERROR(currentLayerFormat == TSNC_VALUE_FORMAT_FLOAT16 || currentLayerFormat == TSNC_VALUE_FORMAT_FLOAT32, TSNC_ERROR_INVALID_FORMAT);
        if (currentLayerIndex > 0)
        {
            TSNC_RETURN_ON_ERROR(currentLayerFormat == tempContext.format, TSNC_ERROR_INVALID_FORMAT);
        }

        // Validate layer shapes fit the fixed-size CPU evaluator buffers and chain cleanly.
        const uint32_t maxLayerInput  = (currentLayerIndex == 0) ? DECOMPRESS_MAX_INPUT_CHANNELS : DECOMPRESS_MAX_HIDDEN_CHANNELS;
        const uint32_t maxLayerOutput = (currentLayerIndex == (layerCount - 1)) ? DECOMPRESS_MAX_OUTPUT_CHANNELS : DECOMPRESS_MAX_HIDDEN_CHANNELS;
        TSNC_RETURN_ON_ERROR(currentLayerInput > 0 && currentLayerInput <= maxLayerInput, TSNC_ERROR_INVALID_FORMAT);
        TSNC_RETURN_ON_ERROR(currentLayerOutput > 0 && currentLayerOutput <= maxLayerOutput, TSNC_ERROR_INVALID_FORMAT);
        if (currentLayerIndex > 0)
        {
            TSNC_RETURN_ON_ERROR(currentLayerInput == tempContext.dimensions[currentLayerIndex - 1].x, TSNC_ERROR_INVALID_FORMAT);
        }

        const uint64_t requiredWeightCount = (uint64_t)currentLayerInput * (uint64_t)currentLayerOutput;
        TSNC_RETURN_ON_ERROR((uint64_t)currentLayerWeightCount >= requiredWeightCount, TSNC_ERROR_INVALID_FORMAT);
        TSNC_RETURN_ON_ERROR(currentLayerBiasCount >= currentLayerOutput, TSNC_ERROR_INVALID_FORMAT);

        // Populate the context.
        tempContext.format                          = currentLayerFormat;
        tempContext.dimensions[currentLayerIndex].x = currentLayerOutput;
        tempContext.dimensions[currentLayerIndex].y = currentLayerInput;
        tempContext.weights[currentLayerIndex]      = currentLayerWeights;
        tempContext.biases[currentLayerIndex]       = currentLayerBiases;
    }

    uint32_t outputTextureCount = 0;
    returnCode                  = tsncTextureBundleGetOutputTextureCount(textureBundle, &outputTextureCount);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    TSNC_RETURN_ON_ERROR(outputTextureCount >= DECOMPRESS_OUTPUT_TEXTURE_COUNT_MIN && outputTextureCount <= DECOMPRESS_OUTPUT_TEXTURE_COUNT_MAX, TSNC_ERROR_INVALID_FORMAT);

    tempContext.textureBundle      = textureBundle;
    tempContext.outputTextureCount = outputTextureCount;
    *contextPrivate                = tempContext;

    return TSNC_OK;
}

// Structure containing parameters to the decode job that runs on the worker threads.
typedef struct DecodeJobParameters
{
    TsncTextureBundle*        textureBundle;
    TsncDecompressionContext* context;
    uint32_t*                 outputImageData;
    uint32_t                  outputImageIndex;
    uint32_t                  outputWidth;
    uint32_t                  outputHeight;
    uint32_t                  outputBlockWidth;
    uint32_t                  outputBlockHeight;
    uint32_t                  outputMipLevel;
    uint32_t                  outputTotalMipLevel;
    uint32_t                  latentCount;
    uint32_t                  blocksPerThread;
} DecodeJobParameters;

typedef struct LatentSampleContext
{
    uint64_t*      mipData[2];
    uint32_t       mipWidth[2];
    uint32_t       mipHeight[2];
    uint32_t       blockWidth[2];
    float          blend;
    int32_t        cachedBlockIndex[2];
    TsncColorRgba8 cachedTexels[2][TSNC_BC1_BLOCK_PIXELS];
} LatentSampleContext;

static TsncColorRgba8 sampleLatentTexel(LatentSampleContext* latentContext, uint32_t mipSampleIndex, uint32_t outputPixelX, uint32_t outputPixelY, uint32_t outputWidth, uint32_t outputHeight)
{
    const uint32_t mipWidth   = latentContext->mipWidth[mipSampleIndex];
    const uint32_t mipHeight  = latentContext->mipHeight[mipSampleIndex];
    const uint32_t blockWidth = latentContext->blockWidth[mipSampleIndex];

    const float    sampleU      = ((float)outputPixelX + 0.5f) / (float)outputWidth;
    const float    sampleV      = ((float)outputPixelY + 0.5f) / (float)outputHeight;
    const uint32_t latentPixelX = TSNC_MIN((uint32_t)(sampleU * (float)mipWidth), mipWidth - 1);
    const uint32_t latentPixelY = TSNC_MIN((uint32_t)(sampleV * (float)mipHeight), mipHeight - 1);
    const uint32_t blockX       = latentPixelX / TSNC_BC1_BLOCK_WIDTH;
    const uint32_t blockY       = latentPixelY / TSNC_BC1_BLOCK_HEIGHT;
    const uint32_t texelX       = latentPixelX % TSNC_BC1_BLOCK_WIDTH;
    const uint32_t texelY       = latentPixelY % TSNC_BC1_BLOCK_HEIGHT;
    const uint32_t blockIndex   = blockY * blockWidth + blockX;

    if (latentContext->cachedBlockIndex[mipSampleIndex] != (int32_t)blockIndex)
    {
        TsncBc1Block block;
        memcpy(&block.value, (const uint8_t*)latentContext->mipData[mipSampleIndex] + ((size_t)blockIndex * sizeof(uint64_t)), sizeof(block.value));
        tsncDecodeBc1Block(&block, latentContext->cachedTexels[mipSampleIndex]);
        latentContext->cachedBlockIndex[mipSampleIndex] = (int32_t)blockIndex;
    }

    return latentContext->cachedTexels[mipSampleIndex][texelY * TSNC_BC1_BLOCK_WIDTH + texelX];
}

// Decode job that runs on the worker threads.
static void decodeWorker(void* context, uint32_t jobId, uint32_t threadId)
{
#define TSNC_LERP_U8(A, B, T) ((uint8_t)((float)(A) + (((float)(B) - (float)(A)) * (T)) + 0.5f))

#define TSNC_BLEND_COLOR_VALUE(OUT_VALUE, A_VALUE, B_VALUE, T) \
    do                                                         \
    {                                                          \
        uint8_t*       outBytes = (uint8_t*)&(OUT_VALUE);      \
        const uint8_t* aBytes   = (const uint8_t*)&(A_VALUE);  \
        const uint8_t* bBytes   = (const uint8_t*)&(B_VALUE);  \
                                                               \
        outBytes[0] = TSNC_LERP_U8(aBytes[0], bBytes[0], (T)); \
        outBytes[1] = TSNC_LERP_U8(aBytes[1], bBytes[1], (T)); \
        outBytes[2] = TSNC_LERP_U8(aBytes[2], bBytes[2], (T)); \
        outBytes[3] = TSNC_LERP_U8(aBytes[3], bBytes[3], (T)); \
    }                                                          \
    while (0)

    TSNC_UNUSED(threadId);

    TsncReturnCode returnCode = TSNC_OK;

    const DecodeJobParameters* parameters = (const DecodeJobParameters*)context;

    LatentSampleContext latentContexts[TSNC_TEXTURE_BUNDLE_MAX_LATENTS] = {};
    for (uint32_t currentLatentIndex = 0; currentLatentIndex < parameters->latentCount; ++currentLatentIndex)
    {
        TsncLatentSurface* currentLatentSurface         = NULL;
        uint32_t           currentLatentSurfaceMipCount = 0;

        returnCode = tsncTextureBundleGetLatentSurfaceAtIndex(parameters->textureBundle, currentLatentIndex, &currentLatentSurface);
        TSNC_ASSERT(returnCode == TSNC_OK);
        returnCode = tsncLatentSurfaceGetMipCount(currentLatentSurface, &currentLatentSurfaceMipCount);
        TSNC_ASSERT(returnCode == TSNC_OK);
        TSNC_ASSERT(currentLatentSurfaceMipCount > 0);

        const float    mipFraction  = (float)parameters->outputMipLevel / (float)parameters->outputTotalMipLevel;
        const float    mip          = mipFraction * (float)(currentLatentSurfaceMipCount - 1);
        const uint32_t mip0         = TSNC_MIN((uint32_t)mip, currentLatentSurfaceMipCount - 1);
        const uint32_t mip1         = TSNC_MIN(mip0 + 1, currentLatentSurfaceMipCount - 1);
        const uint32_t mipLevels[2] = {mip0, mip1};

        latentContexts[currentLatentIndex].blend = mip - (float)mip0;
        for (uint32_t currentMipSampleIndex = 0; currentMipSampleIndex < 2; ++currentMipSampleIndex)
        {
            returnCode = tsncGetMipDimensionsForMipLevel(currentLatentSurface,
                                                         mipLevels[currentMipSampleIndex],
                                                         &latentContexts[currentLatentIndex].mipWidth[currentMipSampleIndex],
                                                         &latentContexts[currentLatentIndex].mipHeight[currentMipSampleIndex]);
            TSNC_ASSERT(returnCode == TSNC_OK);
            returnCode = tsncLatentSurfaceGetDataForMipLevel(currentLatentSurface, mipLevels[currentMipSampleIndex], (void**)&latentContexts[currentLatentIndex].mipData[currentMipSampleIndex]);
            TSNC_ASSERT(returnCode == TSNC_OK);

            latentContexts[currentLatentIndex].blockWidth[currentMipSampleIndex] = TSNC_ALIGN_UP(latentContexts[currentLatentIndex].mipWidth[currentMipSampleIndex], TSNC_BC1_BLOCK_WIDTH) /
                                                                                   TSNC_BC1_BLOCK_WIDTH;
            latentContexts[currentLatentIndex].cachedBlockIndex[currentMipSampleIndex] = -1;
        }
    }

    for (uint32_t currentBlockJobIndex = 0; currentBlockJobIndex < parameters->blocksPerThread; ++currentBlockJobIndex)
    {
        const uint32_t currentJobIndex = ((jobId * parameters->blocksPerThread) + currentBlockJobIndex);
        const uint32_t currentOutputX  = currentJobIndex % parameters->outputBlockWidth;
        const uint32_t currentOutputY  = currentJobIndex / parameters->outputBlockWidth;

        // Check the values are inside the valid range of blocks. If not,
        // then exit from the worker early.
        if (currentOutputY >= parameters->outputBlockHeight)
        {
            continue;
        }

        TsncColorRgba8 outColors0[TSNC_BC1_BLOCK_PIXELS];
        TsncColorRgba8 outColors1[TSNC_BC1_BLOCK_PIXELS];
        TsncColorRgba8 outColors2[TSNC_BC1_BLOCK_PIXELS];
        TsncColorRgba8 outColors3[TSNC_BC1_BLOCK_PIXELS];

        const uint32_t outputBlockStartX = currentOutputX * TSNC_BC1_BLOCK_WIDTH;
        const uint32_t outputBlockStartY = currentOutputY * TSNC_BC1_BLOCK_HEIGHT;
        for (uint32_t currentPixelY = 0; currentPixelY < TSNC_BC1_BLOCK_HEIGHT; ++currentPixelY)
        {
            for (uint32_t currentPixelX = 0; currentPixelX < TSNC_BC1_BLOCK_WIDTH; ++currentPixelX)
            {
                const uint32_t outputPixelX                                   = outputBlockStartX + currentPixelX;
                const uint32_t outputPixelY                                   = outputBlockStartY + currentPixelY;
                const uint32_t outputPixelIndex                               = currentPixelY * TSNC_BC1_BLOCK_WIDTH + currentPixelX;
                TsncColorRgba8 latentSamples[TSNC_TEXTURE_BUNDLE_MAX_LATENTS] = {};

                for (uint32_t currentLatentIndex = 0; currentLatentIndex < parameters->latentCount; ++currentLatentIndex)
                {
                    LatentSampleContext* latentContext = &latentContexts[currentLatentIndex];
                    const TsncColorRgba8 sample0       = sampleLatentTexel(latentContext, 0, outputPixelX, outputPixelY, parameters->outputWidth, parameters->outputHeight);
                    const TsncColorRgba8 sample1       = sampleLatentTexel(latentContext, 1, outputPixelX, outputPixelY, parameters->outputWidth, parameters->outputHeight);
                    TSNC_BLEND_COLOR_VALUE(latentSamples[currentLatentIndex].value, sample0.value, sample1.value, latentContext->blend);
                }

                returnCode = tsncDecompressPixelUncompressed(parameters->context,
                                                             latentSamples[0],
                                                             latentSamples[1],
                                                             latentSamples[2],
                                                             latentSamples[3],
                                                             &outColors0[outputPixelIndex],
                                                             &outColors1[outputPixelIndex],
                                                             &outColors2[outputPixelIndex],
                                                             &outColors3[outputPixelIndex]);
                TSNC_ASSERT(returnCode == TSNC_OK);
            }
        }

        // Write the output colors to the correct places in the decompressed images.
        uint32_t* imageBaseAddress = parameters->outputImageData;

        if ((outputBlockStartX >= parameters->outputWidth) || (outputBlockStartY >= parameters->outputHeight))
        {
            continue;
        }

        const uint32_t pixelWidth  = TSNC_MIN(parameters->outputWidth - outputBlockStartX, TSNC_BC1_BLOCK_WIDTH);
        const uint32_t pixelHeight = TSNC_MIN(parameters->outputHeight - outputBlockStartY, TSNC_BC1_BLOCK_HEIGHT);

        // Iterate the whole block, and store the values to the output image.
        for (uint32_t currentPixelY = 0; currentPixelY < pixelHeight; ++currentPixelY)
        {
            for (uint32_t currentPixelX = 0; currentPixelX < pixelWidth; ++currentPixelX)
            {
                const uint32_t inputPixelIndex  = currentPixelY * TSNC_BC1_BLOCK_WIDTH + currentPixelX;
                const uint32_t outputX          = outputBlockStartX + currentPixelX;
                const uint32_t outputY          = outputBlockStartY + currentPixelY;
                const uint32_t outputPixelIndex = outputY * parameters->outputWidth + outputX;

                if (parameters->outputImageIndex == 0)
                    imageBaseAddress[outputPixelIndex] = outColors0[inputPixelIndex].value;
                else if (parameters->outputImageIndex == 1)
                    imageBaseAddress[outputPixelIndex] = outColors1[inputPixelIndex].value;
                else if (parameters->outputImageIndex == 2)
                    imageBaseAddress[outputPixelIndex] = outColors2[inputPixelIndex].value;
                else if (parameters->outputImageIndex == 3)
                    imageBaseAddress[outputPixelIndex] = outColors3[inputPixelIndex].value;
            }
        }
    }

#undef TSNC_BLEND_COLOR_VALUE
#undef TSNC_LERP_U8
}

TSNC_INTERFACE tsncDecompressMipLevel(TsncDecompressionContext* context, uint32_t imageIndex, uint32_t mipLevel, void* buffer, size_t bufferSize)
{
    TSNC_RETURN_ON_ERROR(context, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(buffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(bufferSize, TSNC_ERROR_INVALID_ARGUMENT);

    TsncDecompressionContext_Private* contextPrivate   = (TsncDecompressionContext_Private*)context;
    const uint32_t                    outputImageCount = contextPrivate->outputTextureCount;
    TSNC_RETURN_ON_ERROR(imageIndex < outputImageCount, TSNC_ERROR_OUT_OF_BOUNDS);

    TsncReturnCode returnCode = TSNC_OK;

    uint32_t latentCount = 0;
    returnCode           = tsncTextureBundleGetLatentCount(contextPrivate->textureBundle, &latentCount);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    TSNC_RETURN_ON_ERROR(latentCount > 0 && latentCount <= TSNC_TEXTURE_BUNDLE_MAX_LATENTS, TSNC_ERROR_INVALID_FORMAT);

    TsncLatentSurface* baseLatentSurface = NULL;
    uint32_t           outputWidth       = 0;
    uint32_t           outputHeight      = 0;
    uint32_t           outputMipCount    = 0;

    // Get the first latent image, we can use this to compute the dimensions for the
    // output textures we are producing.
    returnCode = tsncTextureBundleGetLatentSurfaceAtIndex(contextPrivate->textureBundle, 0, &baseLatentSurface);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK && baseLatentSurface != NULL, TSNC_ERROR_INVALID_FORMAT);
    returnCode = tsncLatentSurfaceGetWidth(baseLatentSurface, &outputWidth);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    returnCode = tsncLatentSurfaceGetHeight(baseLatentSurface, &outputHeight);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    returnCode = tsncLatentSurfaceGetMipCount(baseLatentSurface, &outputMipCount);
    TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
    TSNC_RETURN_ON_ERROR(outputWidth > 0 && outputHeight > 0 && outputMipCount > 0, TSNC_ERROR_INVALID_FORMAT);
    TSNC_RETURN_ON_ERROR(mipLevel < outputMipCount, TSNC_ERROR_OUT_OF_BOUNDS);

    for (uint32_t currentLatentIndex = 0; currentLatentIndex < latentCount; ++currentLatentIndex)
    {
        TsncLatentSurface* currentLatentSurface = NULL;
        uint32_t           latentWidth          = 0;
        uint32_t           latentHeight         = 0;
        uint32_t           latentMipCount       = 0;
        void*              latentMipData        = NULL;

        returnCode = tsncTextureBundleGetLatentSurfaceAtIndex(contextPrivate->textureBundle, currentLatentIndex, &currentLatentSurface);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK && currentLatentSurface != NULL, TSNC_ERROR_INVALID_FORMAT);
        returnCode = tsncLatentSurfaceGetWidth(currentLatentSurface, &latentWidth);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncLatentSurfaceGetHeight(currentLatentSurface, &latentHeight);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        returnCode = tsncLatentSurfaceGetMipCount(currentLatentSurface, &latentMipCount);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK, returnCode);
        TSNC_RETURN_ON_ERROR(latentWidth > 0 && latentHeight > 0 && latentMipCount > 0, TSNC_ERROR_INVALID_FORMAT);
        returnCode = tsncLatentSurfaceGetDataForMipLevel(currentLatentSurface, 0, &latentMipData);
        TSNC_RETURN_ON_ERROR(returnCode == TSNC_OK && latentMipData != NULL, TSNC_ERROR_INVALID_FORMAT);
    }

    const uint32_t currentMipWidth          = TSNC_MAX(outputWidth >> mipLevel, 1);
    const uint32_t currentMipHeight         = TSNC_MAX(outputHeight >> mipLevel, 1);
    const uint64_t requiredBufferSize       = (uint64_t)currentMipWidth * (uint64_t)currentMipHeight * sizeof(uint32_t);
    TSNC_RETURN_ON_ERROR((uint64_t)bufferSize >= requiredBufferSize, TSNC_ERROR_NOT_ENOUGH_MEMORY);
    const uint32_t currentOutputBlockWidth  = TSNC_ALIGN_UP(currentMipWidth, TSNC_BC1_BLOCK_WIDTH) / TSNC_BC1_BLOCK_WIDTH;
    const uint32_t currentOutputBlockHeight = TSNC_ALIGN_UP(currentMipHeight, TSNC_BC1_BLOCK_HEIGHT) / TSNC_BC1_BLOCK_HEIGHT;
    const uint32_t blockCount               = TSNC_MAX(currentOutputBlockWidth, 1) * TSNC_MAX(currentOutputBlockHeight, 1);
    const uint32_t blocksPerThread          = TSNC_MIN(blockCount, 8);  // degrade blocks per thread as we get to small counts.

    // Create a set of job parameters to decode the output images for this mip level.
    DecodeJobParameters decoderParams;
    decoderParams.textureBundle       = contextPrivate->textureBundle;
    decoderParams.context             = context;
    decoderParams.outputImageData     = (uint32_t*)buffer;
    decoderParams.outputImageIndex    = imageIndex;
    decoderParams.outputWidth         = currentMipWidth;
    decoderParams.outputHeight        = currentMipHeight;
    decoderParams.outputBlockWidth    = currentOutputBlockWidth;
    decoderParams.outputBlockHeight   = currentOutputBlockHeight;
    decoderParams.outputMipLevel      = mipLevel;
    decoderParams.outputTotalMipLevel = outputMipCount;
    decoderParams.latentCount         = latentCount;
    decoderParams.blocksPerThread     = blocksPerThread;
    for (uint32_t currentJobIndex = 0; currentJobIndex < blockCount / blocksPerThread; ++currentJobIndex)
        decodeWorker((void*)&decoderParams, currentJobIndex, 1);

    return TSNC_OK;
}

// Decompress a single BC1 block using the model we built in inside the context.
TSNC_INTERFACE tsncDecompressBlockBC1(TsncDecompressionContext* context,
                                      TsncBc1Block              block0,
                                      TsncBc1Block              block1,
                                      TsncBc1Block              block2,
                                      TsncBc1Block              block3,
                                      TsncColorRgba8            outPixels[TSNC_TEXTURE_BUNDLE_MAX_LATENTS * TSNC_BC1_BLOCK_PIXELS])
{
    TSNC_RETURN_ON_ERROR(context, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outPixels, TSNC_ERROR_NULL_POINTER);

    TsncDecompressionContext_Private* contextPrivate = (TsncDecompressionContext_Private*)context;

    TSNC_RETURN_ON_ERROR(contextPrivate->format == TSNC_VALUE_FORMAT_FLOAT32 || contextPrivate->format == TSNC_VALUE_FORMAT_FLOAT16, TSNC_ERROR_INVALID_ARGUMENT);

    switch (contextPrivate->format)
    {
    case TSNC_VALUE_FORMAT_FLOAT16:
        ispcDecodeBlocksFloat16(&block0,
                                &block1,
                                &block2,
                                &block3,
                                contextPrivate->activation,
                                contextPrivate->dimensions,
                                (const TsncFloat16**)contextPrivate->weights,
                                (const TsncFloat16**)contextPrivate->biases,
                                outPixels);
        break;
    case TSNC_VALUE_FORMAT_FLOAT32:
        ispcDecodeBlocksFloat32(&block0, &block1, &block2, &block3, contextPrivate->activation, contextPrivate->dimensions, (const float**)contextPrivate->weights, (const float**)contextPrivate->biases, outPixels);
        break;
    }

    return TSNC_OK;
}

// Decompress a single pixel across the texture bundle.
TSNC_INTERFACE tsncDecompressPixelUncompressed(TsncDecompressionContext* context,
                                               TsncColorRgba8            in0,
                                               TsncColorRgba8            in1,
                                               TsncColorRgba8            in2,
                                               TsncColorRgba8            in3,
                                               TsncColorRgba8*           out0,
                                               TsncColorRgba8*           out1,
                                               TsncColorRgba8*           out2,
                                               TsncColorRgba8*           out3)
{
    TSNC_RETURN_ON_ERROR(context, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(out0 && out1 && out2 && out3, TSNC_ERROR_NULL_POINTER);

    TsncDecompressionContext_Private* contextPrivate = (TsncDecompressionContext_Private*)context;

    TSNC_RETURN_ON_ERROR(contextPrivate->format == TSNC_VALUE_FORMAT_FLOAT32 || contextPrivate->format == TSNC_VALUE_FORMAT_FLOAT16, TSNC_ERROR_INVALID_ARGUMENT);

    const float normalizeScalar = 1.0f / 255.0f;
    const float channels[16]    = {
        (float)in0.r * normalizeScalar,
        (float)in0.g * normalizeScalar,
        (float)in0.b * normalizeScalar,
        (float)in1.r * normalizeScalar,
        (float)in1.g * normalizeScalar,
        (float)in1.b * normalizeScalar,
        (float)in2.r * normalizeScalar,
        (float)in2.g * normalizeScalar,
        (float)in2.b * normalizeScalar,
        (float)in3.r * normalizeScalar,
        (float)in3.g * normalizeScalar,
        (float)in3.b * normalizeScalar,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
    };

    float output[16]{0};

    switch (contextPrivate->format)
    {
    case TSNC_VALUE_FORMAT_FLOAT16:
        ispcDecodeFloat16(channels, contextPrivate->activation, contextPrivate->dimensions, (const TsncFloat16**)contextPrivate->weights, (const TsncFloat16**)contextPrivate->biases, output);
        break;
    case TSNC_VALUE_FORMAT_FLOAT32:
        ispcDecodeFloat32(channels, contextPrivate->activation, contextPrivate->dimensions, (const float**)contextPrivate->weights, (const float**)contextPrivate->biases, output);
        break;
    }

    out0->r = (uint8_t)((output[0] * 255.0f) + 0.5f);
    out0->g = (uint8_t)((output[1] * 255.0f) + 0.5f);
    out0->b = (uint8_t)((output[2] * 255.0f) + 0.5f);
    out0->a = 255;

    out1->r = (uint8_t)((output[3] * 255.0f) + 0.5f);
    out1->g = (uint8_t)((output[4] * 255.0f) + 0.5f);
    out1->b = (uint8_t)((output[5] * 255.0f) + 0.5f);
    out1->a = 255;

    out2->r = (uint8_t)((output[6] * 255.0f) + 0.5f);
    out2->g = (uint8_t)((output[7] * 255.0f) + 0.5f);
    out2->b = (uint8_t)((output[8] * 255.0f) + 0.5f);
    out2->a = 255;

    out3->r = (uint8_t)((output[9] * 255.0f) + 0.5f);
    out3->g = (uint8_t)((output[10] * 255.0f) + 0.5f);
    out3->b = (uint8_t)((output[11] * 255.0f) + 0.5f);
    out3->a = 255;

    return TSNC_OK;
}
