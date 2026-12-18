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

#include <host/tsnc_shared/tsnc_assert.h>
#include <host/tsnc_shared/tsnc_error.h>
#include <host/tsnc_shared/tsnc_serializer.h>
#include <string.h>

TSNC_INTERFACE tsncMemoryBufferInitialize(TsncMemoryBuffer* memoryBuffer, void* buffer, size_t bufferSize)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(buffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(bufferSize > 0, TSNC_ERROR_INVALID_ARGUMENT);

    memoryBuffer->memoryBuffer     = buffer;
    memoryBuffer->memoryBufferSize = bufferSize;
    memoryBuffer->offset           = 0;

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferReset(TsncMemoryBuffer* memoryBuffer)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);

    memoryBuffer->offset = 0;

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferGetBaseAddress(TsncMemoryBuffer* memoryBuffer, void** outBaseAddress)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outBaseAddress, TSNC_ERROR_NULL_POINTER);

    *outBaseAddress = memoryBuffer->memoryBuffer;

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferGetOffset(TsncMemoryBuffer* memoryBuffer, size_t* outOffset)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outOffset, TSNC_ERROR_NULL_POINTER);

    *outOffset = memoryBuffer->offset;

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferSetOffset(TsncMemoryBuffer* memoryBuffer, size_t offset)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(offset <= memoryBuffer->memoryBufferSize, TSNC_ERROR_OUT_OF_BOUNDS);

    memoryBuffer->offset = offset;
    return TSNC_OK;
}

static bool hasRemainingBytes(const TsncMemoryBuffer* memoryBuffer, size_t byteCount)
{
    return memoryBuffer->offset <= memoryBuffer->memoryBufferSize && byteCount <= memoryBuffer->memoryBufferSize - memoryBuffer->offset;
}

TSNC_INTERFACE tsncMemoryBufferReadUInt8(TsncMemoryBuffer* memoryBuffer, uint8_t* outValue)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outValue, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint8_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    const uint8_t* readAddress = (const uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    *outValue                  = *readAddress;
    memoryBuffer->offset += sizeof(uint8_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferReadUInt32(TsncMemoryBuffer* memoryBuffer, uint32_t* outValue)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outValue, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint32_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    const uint8_t* readAddress = (const uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(outValue, readAddress, sizeof(uint32_t));
    memoryBuffer->offset += sizeof(uint32_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferReadFloat16(TsncMemoryBuffer* memoryBuffer, TsncFloat16* outValue)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outValue, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(TsncFloat16)), TSNC_ERROR_OUT_OF_BOUNDS);

    const uint8_t* readAddress = (const uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(outValue, readAddress, sizeof(TsncFloat16));
    memoryBuffer->offset += sizeof(TsncFloat16);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferReadFloat32(TsncMemoryBuffer* memoryBuffer, float* outValue)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outValue, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(float)), TSNC_ERROR_OUT_OF_BOUNDS);

    const uint8_t* readAddress = (const uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(outValue, readAddress, sizeof(float));
    memoryBuffer->offset += sizeof(float);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferReadUInt64(TsncMemoryBuffer* memoryBuffer, uint64_t* outValue)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(outValue, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint64_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    const uint8_t* readAddress = (const uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(outValue, readAddress, sizeof(uint64_t));
    memoryBuffer->offset += sizeof(uint64_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteUInt8(TsncMemoryBuffer* memoryBuffer, uint8_t value)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint8_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    *writeAddress         = value;
    memoryBuffer->offset += sizeof(uint8_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteUInt32(TsncMemoryBuffer* memoryBuffer, uint32_t value)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint32_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(writeAddress, &value, sizeof(uint32_t));
    memoryBuffer->offset += sizeof(uint32_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteUInt64(TsncMemoryBuffer* memoryBuffer, uint64_t value)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(uint64_t)), TSNC_ERROR_OUT_OF_BOUNDS);

    uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(writeAddress, &value, sizeof(uint64_t));
    memoryBuffer->offset += sizeof(uint64_t);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteFloat16(TsncMemoryBuffer* memoryBuffer, TsncFloat16 value)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(TsncFloat16)), TSNC_ERROR_OUT_OF_BOUNDS);

    uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(writeAddress, &value, sizeof(TsncFloat16));
    memoryBuffer->offset += sizeof(TsncFloat16);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteFloat32(TsncMemoryBuffer* memoryBuffer, float value)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, sizeof(float)), TSNC_ERROR_OUT_OF_BOUNDS);

    uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
    memcpy(writeAddress, &value, sizeof(float));
    memoryBuffer->offset += sizeof(float);

    return TSNC_OK;
}

TSNC_INTERFACE tsncMemoryBufferWriteBytes(TsncMemoryBuffer* memoryBuffer, const void* buffer, size_t bufferSize)
{
    TSNC_RETURN_ON_ERROR(memoryBuffer, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(buffer || bufferSize == 0, TSNC_ERROR_NULL_POINTER);
    TSNC_RETURN_ON_ERROR(hasRemainingBytes(memoryBuffer, bufferSize), TSNC_ERROR_OUT_OF_BOUNDS);

    if (bufferSize > 0)
    {
        uint8_t* writeAddress = (uint8_t*)memoryBuffer->memoryBuffer + memoryBuffer->offset;
        memcpy(writeAddress, buffer, bufferSize);
        memoryBuffer->offset += bufferSize;
    }

    return TSNC_OK;
}
