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

#include <host/tsnc_shared/tsnc_half.h>
#include <host/tsnc_shared/tsnc_types.h>
#include <string.h>  // for memcpy

float tsncFloat16ToFloat32(TsncFloat16 bits)
{
    uint16_t h    = bits;
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t frac = (h & 0x03FFu);
    uint32_t f;

    if (exp == 0)
    {
        if (frac == 0)
        {
            f = sign;
        }
        else
        {
            // Normalize binary16 subnormal: (-1)^sign * frac * 2^-24.
            uint32_t newExp = 127u - 14u;
            while ((frac & 0x0400u) == 0u)
            {
                frac <<= 1;
                --newExp;
            }
            frac &= 0x03FFu;
            f = sign | (newExp << 23) | (frac << 13);
        }
    }
    else if (exp == 0x1F)
    {
        // Inf or NaN.
        f = sign | 0x7F800000u | (frac << 13);
    }
    else
    {
        // Normalized.
        uint32_t newExp  = exp + (127 - 15);
        uint32_t newFrac = frac << 13;
        f                = sign | (newExp << 23) | newFrac;
    }

    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

TsncFloat16 tsncFloat32ToFloat16(float x)
{
    // IEEE-754 binary32 to binary16 conversion (round to nearest, ties to even).
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));

    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x007FFFFFu;

    if (exp == 0xFFu)
    {
        if (frac == 0u)
        {
            // Infinity.
            return (TsncFloat16)(sign | 0x7C00u);
        }

        // Preserve NaN as a quiet binary16 NaN (never collapse to infinity).
        const uint16_t nanFrac = (uint16_t)((frac >> 13) | 0x0200u);
        return (TsncFloat16)(sign | 0x7C00u | nanFrac);
    }

    if (exp == 0u)
    {
        // Signed zero or binary32 subnormal (always underflows to signed zero in binary16).
        return sign;
    }

    const int32_t halfExp = (int32_t)exp - 127 + 15;

    if (halfExp >= 31)
    {
        // Overflow to signed infinity.
        return (TsncFloat16)(sign | 0x7C00u);
    }

    if (halfExp <= 0)
    {
        if (halfExp < -10)
        {
            // Strictly smaller than 2^-25 (halfway to smallest subnormal 2^-24): underflows to signed zero.
            return sign;
        }

        // Subnormal binary16 range (or rounding up into smallest normal 0x0400).
        const uint32_t mant      = frac | 0x00800000u;
        const uint32_t shift     = (uint32_t)(14 - halfExp);  // 14..24
        const uint32_t half      = 1u << (shift - 1u);
        const uint32_t lowMask   = (1u << shift) - 1u;
        const uint32_t remainder = mant & lowMask;
        uint32_t       shifted   = mant >> shift;

        if (remainder > half || (remainder == half && (shifted & 1u) != 0u))
        {
            ++shifted;
        }

        return (TsncFloat16)(sign | (uint16_t)shifted);
    }

    // Normal binary16 range with round-to-nearest-even.
    // Adding 0x0FFF + LSB rounds ties to even and carries cleanly into the exponent
    // (including overflowing max finite 0x7BFF to 0x7C00 when >= 65520.0f).
    const uint32_t roundedMant = frac + 0x00000FFFu + ((frac >> 13) & 1u);
    return (TsncFloat16)(sign | (uint16_t)(((uint32_t)halfExp << 10) + (roundedMant >> 13)));
}
