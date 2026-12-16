[Intel(R) TSNC SDK Documentation](../index.md) > [Intel(R) TSNC SDK programming guide](index.md) > Integrating Intel(R) Texture Set Neural Compression into a HLSL shader

# Integrating **Intel(R) Texture Set Neural Compression** into a HLSL shader

## Introduction

The **Intel(R) Texture Set Neural Compression** HLSL integration is controlled mainly through preprocessor defines. These defines select the implementation path, precision, activation function, shader model assumptions, and network shape used by the decode shader.

In a renderer, you normally set these defines from your shader build system before including the **Intel(R) TSNC** HLSL headers. The defines must match both:

1. The GPU resources you create on the host via the DirectX(R)12 API.
2. The shader implementation path you want to compile.

The two primary runtime shader paths are:

- LinAlg path: selected with `TSNC_LINALG_IMPLEMENTATION`. This is the preferred path when the target hardware and SDK stack support DirectX(R) 12 HLSL Linear Algebra. It requires a profile with Shader Model 6.10 or higher and FP16.
- FMA fallback path: selected with `TSNC_FMA_IMPLEMENTATION`. This path uses regular HLSL arithmetic and buffer access. It is useful for compatibility when the LinAlg path is not available.

## Recommended include pattern

Define the configuration first, then include the **Intel(R) TSNC** core and inference headers.

```hlsl
#define TSNC_LINALG_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_ACTIVATION_RELU
#define TSNC_MODEL_LAYER1_IN 32
#define TSNC_MODEL_LAYER2_IN 32
#define TSNC_MODEL_LAYER2_OUT 9

#include "tsnc_core.hlsl"
#include "tsnc_inference.hlsl"
```

For the fallback path, use Shader Model 6.2 or higher and FP16:

```hlsl
#define TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_ACTIVATION_RELU
#define TSNC_MODEL_LAYER1_IN 32
#define TSNC_MODEL_LAYER2_IN 32
#define TSNC_MODEL_LAYER2_OUT 9

#include "tsnc_core.hlsl"
#include "tsnc_inference.hlsl"
```

## Define reference table

## Fixed constant values
| Define | Valid values | Default | Controls |
|---|---:|---:|---|
| `TSNC_MAX_CHANNELS` | Fixed value: `12` | `12` | Sets the maximum number of channel values stored in `TsncChannels`. The LinAlg path uses this as the width of the cooperative vector used for channel storage. |
| `TSNC_TEXTURE_BUNDLE_LAYERS` | Fixed value: `3` | `3` | Sets the number of neural network layers represented in `TsncModel`. The inference header expects a three-layer network. |
| `TSNC_MODEL_LAYER0_IN` | Fixed value: `12` | `12` | Defines the input width of layer 0. This matches the 12 latent channels consumed by the network. |

## User-configurable values

| Define | Valid values | Default | Controls | Shader model requirements |
|---|---:|---:|---|---|
| `TSNC_FMA_IMPLEMENTATION` | Defined or undefined | No default | Selects the fallback HLSL implementation. Weights and biases use structured buffer style access. The decode path uses regular multiply-add arithmetic. | Compile with Shader Model 6.10 or higher, such as `ps_6_10`. |
| `TSNC_LINALG_IMPLEMENTATION` | Defined or undefined | No default | Selects the DirectX(R) 12 HLSL Linear Algebra path. Weight buffers are expected to use the multiply-optimal matrix layout produced by the Linear Algebra API. | Compile with Shader Model 6.10 or higher, such as `ps_6_10`. Requires `TSNC_FP16`. |
| `TSNC_FP32` | Defined or undefined | No default | Selects 32-bit floating point for `TsncReal` in supported paths. Should not be combined with `TSNC_FP16`. | Valid for FMA-style HLSL types and CPU-style types. Not valid for the LinAlg inference path, which requires `TSNC_FP16`. |
| `TSNC_FP16` | Defined or undefined | No default | Selects 16-bit floating point for `TsncReal`. Required by the LinAlg path. Should not be combined with `TSNC_FP32`. | LinAlg requires Shader Model 6.10 or higher and `TSNC_FP16`. For FMA, use a compatible shader model and DXC options for 16-bit types when required by your build. |
| `TSNC_ACTIVATION_RELU` | Defined or undefined | Defined automatically if no activation define is provided | Selects ReLU for hidden-layer activation. Only one activation define should be selected for a given shader variant. |  |
| `TSNC_ACTIVATION_SILU` | Defined or undefined | No default | Selects SiLU for hidden-layer activation. Only one activation define should be selected for a given shader variant. |  |
| `TSNC_ACTIVATION_GELU` | Defined or undefined | No default | Selects GELU for hidden-layer activation. Only one activation define should be selected for a given shader variant. |  |
| `TSNC_MODEL_LAYER1_IN` | `16`, `32`, or `64` | `32` | Defines the input width of layer 1. It also drives the output width of layer 0 through `TSNC_MODEL_LAYER0_OUT`. Must match the encoded network data. | |
| `TSNC_MODEL_LAYER2_IN` | `16`, `32`, or `64` | `32` | Defines the input width of layer 2. It also drives the output width of layer 1 through `TSNC_MODEL_LAYER1_OUT`. Must match the encoded network data. | |
| `TSNC_MODEL_LAYER2_OUT` | `9` or `12` | `9` | Defines the number of output channels produced by the final layer. Use `9` or `12` to match the asset and consuming material pipeline. | |
| `TSNC_TYPES_ONLY` | Defined or undefined | Undefined | When defined before including the core header, type declarations are kept but the core math and activation helper function implementations are omitted. This is the main hook for custom core implementations. |  |

## Values which derive from user-configurable values
| Define | Valid values | Default | Controls |
|---|---:|---:|---|
| `TSNC_MODEL_LAYER0_OUT` | Derived from `TSNC_MODEL_LAYER1_IN` | Same as `TSNC_MODEL_LAYER1_IN` | Semantic alias for the output width of layer 0. Applications do not set this directly. |
| `TSNC_MODEL_LAYER1_OUT` | Derived from `TSNC_MODEL_LAYER2_IN` | Same as `TSNC_MODEL_LAYER2_IN` | Semantic alias for the output width of layer 1. Applications do not set this directly. |
| `TSNC_MAX_LAYER_SIZE`   | Derived from layer sizes. Must resolve to `16`, `32`, or `64`. | Maximum of `TSNC_MODEL_LAYER0_OUT` and `TSNC_MODEL_LAYER1_OUT` | Sizes the intermediate buffer used by the fallback decode path. Applications normally do not set this directly. |

## Implementation defines and shader model selection
### LinAlg path

Use the LinAlg path when DirectX(R) 12 HLSL Linear Algebra support is available. This should be the preferred path on supported hardware.

Required defines:

```hlsl
#define TSNC_LINALG_IMPLEMENTATION
#define TSNC_FP16
```

The LinAlg path includes `linalg.h`, uses `dx::linalg` matrix and vector types, and expects matrix weights to be available in the layout required by the Linear Algebra path. In practice, that means your DirectX(R) 12 upload path should convert or prepare weights for the multiply-optimal layout used by the shader.

### FMA fallback path

Use the FMA path when you want a broad compatibility path that does not require DirectX(R)12 Linear Algebra.

Required defines:

```hlsl
#define TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16
```

You may also use Shader models exceed 6.2 with the FMA path.

The FMA path uses `StructuredBuffer`-style access for weights and biases. If you select this path, create resource views that match the FMA buffer layout expected by the shader. In practice, that means you should have converted the weight values using the `tsncNetworkLayerConvert` API.

### CPU path

Use the CPU path only when compiling the core for a compatible host-side environment.

Required define:

```hlsl
#define TSNC_CPU_IMPLEMENTATION
```

For CPU integration, the header maps **Intel(R) TSNC** scalar and vector types to C/C++ style structs and pointers, rather than HLSL shader resources.

## Precision selection

Exactly one precision define should be selected.

Use FP16 for the LinAlg path:

```hlsl
#define TSNC_FP16
```

Use FP16 or FP32 for the FMA path, depending on your asset, shader build, and resource setup:

```hlsl
#define TSNC_FP16
```

or:

```hlsl
#define TSNC_FP32
```

Do not define both `TSNC_FP16` and `TSNC_FP32` for the same shader variant. The headers require one of them to be defined.

For FP16 HLSL builds, make sure your DXC setup and shader target support the 16-bit types used by the integration. In many DirectX(R)12 shader builds this also means passing `-enable-16bit-types` when native 16-bit shader operations are supported and desired.

## Activation selection

Choose one activation define for the network hidden layers:

```hlsl
#define TSNC_ACTIVATION_RELU
```

or:

```hlsl
#define TSNC_ACTIVATION_SILU
```

or:

```hlsl
#define TSNC_ACTIVATION_GELU
```

If none of these is defined, the core header defines `TSNC_ACTIVATION_RELU` and emits a warning message. In production builds, define the activation explicitly so the shader variant is clear and reproducible.

## Network shape defines

The inference header is specialized for a three-layer network. The configurable shape defines are:

```hlsl
#define TSNC_MODEL_LAYER1_IN 32
#define TSNC_MODEL_LAYER2_IN 32
#define TSNC_MODEL_LAYER2_OUT 9
```

Valid hidden dimensions are `16`, `32`, and `64`. The final output channel count must be `9` or `12`.

These values must match the network stored in the `.tsnc` asset and the resources you bind. If the shape defines do not match the uploaded weights and biases, the shader will read the wrong data and produce invalid output.

## Overriding the core with custom implementations and types

The core header provides a small abstraction layer around types, parameter qualifiers, math helpers, activation helpers, and buffer types. You can override parts of this layer when integrating **Intel(R) TSNC** into an engine with custom shader conventions or a custom compilation environment.

### Using `TSNC_TYPES_ONLY`

Define `TSNC_TYPES_ONLY` before including the core header if you want the core type declarations without the default helper function implementations.

```hlsl
#define TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_TYPES_ONLY

#include "tsnc_core.hlsl"
```

With `TSNC_TYPES_ONLY` defined, the header does not emit the default implementations for helpers such as:

```hlsl
tsncFMA
tsncMax
tsncExp
tsncTanh
tsncSqrt
tsncActivation
```

You must provide compatible replacements before compiling code that calls them, such as the inference header.

A typical custom pattern is:

```hlsl
#define TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_TYPES_ONLY

#include "tsnc_core.hlsl"

TsncReal tsncFMA(TsncReal a, TsncReal b, TsncReal c)
{
    return mad(a, b, c);
}

TsncReal tsncMax(TsncReal a, TsncReal b)
{
    return max(a, b);
}

TsncReal tsncExp(TsncReal a)
{
    return TsncReal(exp(a));
}

TsncReal tsncTanh(TsncReal a)
{
    return TsncReal(tanh(a));
}

TsncReal tsncSqrt(TsncReal a)
{
    return TsncReal(sqrt(a));
}

TsncReal tsncActivation(TsncReal x)
{
    return tsncMax(x, TsncReal(0.0f));
}

#include "tsnc_inference.hlsl"
```

This lets your application keep the standard **Intel(R) Texture Set Neural Compression** data structures while replacing the default math functions.

### Custom decode implementation

If you want to replace the full decode path, include only the core types and provide your own decode function instead of including the standard inference header.

```hlsl
#define TSNC_FMA_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_TYPES_ONLY

#include "tsnc_core.hlsl"

void myTsncDecode(TsncChannels channels, TsncModel model)
{
    // Your custom network evaluation here.
}
```

This is useful if you want to fuse **Intel(R) TSNC** decode with other material work, change intermediate storage, or integrate with an engine-specific shader library.

### Custom types

The default core maps `TsncReal`, `TsncReal4`, `TsncBufferReal`, `TsncChannels`, and `TsncModel` based on the selected implementation path. If your renderer needs a different type system, you have two practical options:

1. Use the standard core types and write adapter code around them.
2. Provide a replacement core header that exposes the same public type and function names expected by the inference layer.

If you replace the core header, preserve the expected API surface:

```text
TsncReal
TsncReal4
TsncBufferReal
TsncChannels
TsncModelLayer
TsncModel
tsncSetChannelData
tsncDecode, if you also replace the inference path
```

The replacement types must still match the resource layout and shader path. For example, a LinAlg replacement must still be compatible with the Linear Algebra matrix loads used by the LinAlg decode path, while an FMA replacement must still match the structured buffer layout used by the fallback decode path.

## Practical integration checklist

1. Select one implementation define: `TSNC_LINALG_IMPLEMENTATION`, `TSNC_FMA_IMPLEMENTATION`, or `TSNC_CPU_IMPLEMENTATION`.
2. Prefer `TSNC_LINALG_IMPLEMENTATION` with `TSNC_FP16` when the hardware supports DirectX(R) 12 HLSL Linear Algebra.
3. Use `TSNC_FMA_IMPLEMENTATION` as the compatibility fallback.
4. Select exactly one precision define: `TSNC_FP16` or `TSNC_FP32`. NOTE: `TSNC_FP32` is not compatible with `TSNC_LINALG_IMPLEMENTATION`.
5. Select one activation define explicitly.
6. Set the network shape defines so they match the `.tsnc` asset.
7. Make sure your resource views match the selected implementation path.
8. Use `TSNC_TYPES_ONLY` only when you are providing compatible replacement helper functions or a custom decode path.
9. Compile with the shader target required by the selected path.

## Vulkan / GLSL (SPIR-V) integration

For Vulkan 1.2+ / SPIR-V renderers (Linux, Android, macOS/MoltenVK, and cross-platform engines), the SDK provides a native GLSL 4.60 decode header at `include/gpu/tsnc_decompress/tsnc_inference_vk.glsl` using the same shape, precision, and activation defines as the HLSL headers.

Two compile-time paths are supported:

- **Cooperative Vector path (`TSNC_VK_COOPVEC_IMPLEMENTATION`):** Requires `TSNC_FP16`, `GL_EXT_buffer_reference`, `GL_EXT_shader_explicit_arithmetic_types_float16`, `GL_NV_cooperative_vector`, and `GL_KHR_memory_scope_semantics`. Expects on-disk column-major FP16 weights converted via `vkConvertCooperativeVectorMatrixNV` into `VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV`.
- **FMA fallback path (`TSNC_VK_FMA_IMPLEMENTATION`):** Requires `GL_EXT_buffer_reference` (plus `GL_EXT_shader_explicit_arithmetic_types_float16` when `TSNC_FP16` is selected; also supports `TSNC_FP32`). Consumes the exact same `tsncNetworkLayerConvert()` buffer layout as the HLSL FMA path.

```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#define TSNC_VK_FMA_IMPLEMENTATION
#define TSNC_FP16
#define TSNC_ACTIVATION_RELU
#define TSNC_MODEL_LAYER1_IN 32
#define TSNC_MODEL_LAYER2_IN 32
#define TSNC_MODEL_LAYER2_OUT 9

#include "tsnc_inference_vk.glsl"
```

## Summary

The **Intel(R) TSNC** HLSL headers are designed to be configured at compile time. The most important choices are the implementation path, shader model, precision, activation function, and network shape.

For best performance on supported hardware, compile the LinAlg path with Shader Model 6.10 or higher and FP16. For broader compatibility, compile the FMA path with the fallback shader model used by your application. If your engine needs custom math functions, custom activation behavior, or a custom decode path, use `TSNC_TYPES_ONLY` or provide a compatible replacement core layer.
