---
title: "NNNN - Gather at an Explicit Level of Detail"
draft: true
params:
  authors:
    - tbd: TBD
  sponsors:
    - tbd: TBD
  status: Under Consideration
---

> **AI-drafted working copy for prototyping. A human will rewrite it before any upstream PR (hlsl-specs AIToolPolicy).**

<!-- Proposal number, author and sponsor are placeholders. -->

* Planned Version: Shader Model 6.10 or later
* Issues: [hlsl-specs#35](https://github.com/microsoft/hlsl-specs/issues/35),
  [DirectXShaderCompiler#4523](https://github.com/microsoft/DirectXShaderCompiler/issues/4523)

## Introduction

This proposal adds `GatherLevel` texture methods to HLSL. They return the same
four texels as `Gather`, `GatherCmp` and `GatherRaw`, but from a mip level that
the shader selects with an explicit level of detail (LOD), instead of always
from the most detailed mip of the view. The level is selected exactly as
`SampleLevel` selects it with a point mip filter. Three DXIL operations, a
shader feature flag and an optional D3D12 capability support the methods.

## Motivation

HLSL can gather a 2x2 footprint only from a view's most detailed mip. Shaders
that need a footprint from a level computed per thread must use four point
`SampleLevel` calls or four `Load` calls, which quadruples the texture
instructions, or a separate view per mip, which makes the descriptor index
divergent.

The pattern is common:

* hierarchical depth (HZB) occlusion tests, which read a 2x2 or 4x4 block of
  minimum depth at a level chosen from each object's screen size;
* page tables for virtual textures and virtual shadow maps, which read a 2x2
  block of integer entries from a mip of the table;
* min/max and distance-field pyramids for tracing;
* custom filters applied at a chosen mip.

Engines that also run on platforms with an explicit-LOD gather already use it in
these paths. In one engine's GPU-driven culling shaders, the four-sample
fallback accounts for between a third and nearly half of the memory
instructions. Users asked for the operation in
[hlsl-specs#35](https://github.com/microsoft/hlsl-specs/issues/35) ("Provide
Gather() with MIP level specified") and
[DirectXShaderCompiler#4523](https://github.com/microsoft/DirectXShaderCompiler/issues/4523)
("Even if it is integer mip levels it would be very useful for example,
accessing quads of HZB data in a compute shader").

## Proposed solution

Add `Level` forms of the existing gather methods, each taking a `float LOD`
argument after the existing arguments:

```hlsl
Texture2D<float> HZB : register(t0);
SamplerState PointClamp : register(s0);

float4 depths = HZB.GatherLevelRed(PointClamp, uv, (float)mip);
```

The semantics are defined entirely by existing operations:

* **Level:** the mip level that `SampleLevel` would read for the same view,
  location and LOD, with the same sampler except for a point mip filter. The
  sampler's `MipLODBias`, `MinLOD` and `MaxLOD` and the view's mip range and
  `ResourceMinLODClamp` all apply. The LOD is rounded to the nearest level.
* **Footprint, addressing, order, comparison and raw conversion:** as for
  `Gather`, `GatherCmp` and `GatherRaw`, at that level.

Support is optional and is reported by a new D3D12 capability. Hardware with an
explicit-LOD gather maps the methods to it. Other hardware can emulate them
exactly with four point fetches, because D3D12 descriptor formats are
implementation-defined and can carry the sampler and view state the shader
needs.

The full D3D12 specification, including the interaction with every sampler and
view field, is the companion D3D spec draft "HLSL Gather at an Explicit Level of
Detail".

## Detailed design

### HLSL Additions

In the following:

* `<TexObjectG>` is `Texture2D`, `Texture2DArray`, `TextureCube` or
  `TextureCubeArray`;
* `<TexObject2D>` is `Texture2D` or `Texture2DArray`;
* `N` is the location dimension for the object, as for `Gather`;
* `Type4` is a four-component vector of the object's element type.

```c++
template<typename ElementType, int CoordsCt>
vector<ElementType, 4> TextureBase::GatherLevel(SamplerState S,
    vector<float, CoordsCt> Location, float LOD);
template<typename ElementType, int CoordsCt>
vector<ElementType, 4> TextureBase::GatherLevel(SamplerState S,
    vector<float, CoordsCt> Location, float LOD, out uint Status);
```

The full set, each with and without a trailing `out uint Status`:

```c++
Type4 <TexObjectG>::GatherLevel      (SamplerState S, float<N> Location, float LOD);
Type4 <TexObjectG>::GatherLevelRed   (SamplerState S, float<N> Location, float LOD);
Type4 <TexObjectG>::GatherLevelGreen (SamplerState S, float<N> Location, float LOD);
Type4 <TexObjectG>::GatherLevelBlue  (SamplerState S, float<N> Location, float LOD);
Type4 <TexObjectG>::GatherLevelAlpha (SamplerState S, float<N> Location, float LOD);

float4 <TexObjectG>::GatherCmpLevel     (SamplerComparisonState S, float<N> Location,
                                         float CompareValue, float LOD);
float4 <TexObjectG>::GatherCmpLevelRed  (SamplerComparisonState S, float<N> Location,
                                         float CompareValue, float LOD);
float4 <TexObjectG>::GatherCmpLevelGreen(SamplerComparisonState S, float<N> Location,
                                         float CompareValue, float LOD);
float4 <TexObjectG>::GatherCmpLevelBlue (SamplerComparisonState S, float<N> Location,
                                         float CompareValue, float LOD);
float4 <TexObjectG>::GatherCmpLevelAlpha(SamplerComparisonState S, float<N> Location,
                                         float CompareValue, float LOD);

uint<bits>_t4 <TexObject2D>::GatherRawLevel(SamplerState S, float<N> Location,
                                            float LOD);
```

* `GatherLevel` reads channel 0, like `Gather`. `GatherCmpLevel*` returns
  `half4` where the corresponding `GatherCmp` does. `GatherRawLevel` has the
  16-bit and 64-bit overloads of `GatherRaw`, with the same requirements.
* **Stages:** all stages. The methods use no derivatives.
* **Offsets:** no offset overloads in this version.
* **Names:** the existing modifier order: `Cmp` and `Raw` before `Level`, as in
  `SampleCmpLevel`, and the channel last, as in `GatherCmpRed`.
* **Source compatibility:** the methods are new names, so existing code is
  unaffected.

### Interchange Format Additions

Three DXIL operations. Each has the operands of an existing gather operation
followed by `float LOD`:

| Operation | Based on | Overloads |
|---|---|---|
| `TextureGatherLevel` | `TextureGather` (73) | `f16`, `f32`, `i16`, `i32` |
| `TextureGatherCmpLevel` | `TextureGatherCmp` (74) | `f16`, `f32` |
| `TextureGatherRawLevel` | `TextureGatherRaw` (223) | `i16`, `i32`, `i64` |

```llvm
declare %dx.types.ResRet.f32 @dx.op.textureGatherLevel.f32(
    i32,                  ; opcode
    %dx.types.Handle,     ; texture handle
    %dx.types.Handle,     ; sampler handle
    float,                ; coordinate c0
    float,                ; coordinate c1
    float,                ; coordinate c2
    float,                ; coordinate c3
    i32,                  ; offset o0 (reserved: undef or 0)
    i32,                  ; offset o1 (reserved: undef or 0)
    i32,                  ; channel, constant in {0=red, 1=green, 2=blue, 3=alpha}
    float)                ; LOD

declare %dx.types.ResRet.f32 @dx.op.textureGatherCmpLevel.f32(
    i32,                  ; opcode
    %dx.types.Handle,     ; texture handle
    %dx.types.Handle,     ; sampler handle
    float,                ; coordinate c0
    float,                ; coordinate c1
    float,                ; coordinate c2
    float,                ; coordinate c3
    i32,                  ; offset o0 (reserved: undef or 0)
    i32,                  ; offset o1 (reserved: undef or 0)
    i32,                  ; channel, constant in {0=red, 1=green, 2=blue, 3=alpha}
    float,                ; compare value
    float)                ; LOD

declare %dx.types.ResRet.i32 @dx.op.textureGatherRawLevel.i32(
    i32,                  ; opcode
    %dx.types.Handle,     ; texture handle
    %dx.types.Handle,     ; sampler handle
    float,                ; coordinate c0
    float,                ; coordinate c1
    float,                ; coordinate c2
    float,                ; coordinate c3
    i32,                  ; offset o0 (reserved: undef or 0)
    i32,                  ; offset o1 (reserved: undef or 0)
    float)                ; LOD
```

* The resource kinds and active coordinates are those of `TextureGather` for
  the first two operations (Texture2D 2, Texture2DArray 3, TextureCube 3,
  TextureCubeArray 4), and of `TextureGatherRaw` for the third (Texture2D,
  Texture2DArray).
* The offset operands are reserved, so that offsets can be enabled later
  without new operations.
* The operations start in the experimental opcode partition
  ([0052](0052-experimental-dxil-ops.md)) and receive final opcodes when the
  feature ships.
* **Shader feature flag:** a new **Gather Level** flag is set by any use of the
  three operations. `TextureGatherRawLevel` also sets **Advanced Texture Ops**
  (flag 34), as `TextureGatherRaw` does.
* **SPIR-V:** `TextureGatherLevel` and `TextureGatherRawLevel` map to
  `OpImageGather` (or `OpImageSparseGather`) with the `Lod` image operand,
  under `SPV_AMD_texture_gather_bias_lod` and the `ImageGatherBiasLodAMD`
  capability. Raw gathers map as `GatherRaw` does today.
  * That extension allows `Lod` only on non-comparison gathers, so
    `TextureGatherCmpLevel` has no SPIR-V mapping. The SPIR-V back end reports
    an error for it until an extension allows it.
  * The extension doesn't specify level selection, so implementations must
    confirm that it matches.
  * Code generation that declares the capability must keep plain gathers on the
    base level: under the extension, a gather without `Lod` uses an implicit LOD
    in fragment shaders.
  * There is no core SPIR-V equivalent.

### Diagnostic Changes

New errors:

* a `Level` gather method used before the shader model that introduces it;
* a `Level` gather method called on an object that doesn't support it
  (`Texture1D[Array]`, `Texture3D`, `Texture2DMS[Array]`, or `GatherRawLevel` on
  a cube texture);
* the wrong sampler kind, as for the existing gathers.

#### Validation Changes

The validator checks that:

* the resource kind and active coordinates are as listed, and inactive
  coordinates are `undef`;
* the sampler is of the default kind (`TextureGatherLevel`,
  `TextureGatherRawLevel`) or the comparison kind (`TextureGatherCmpLevel`);
* `channel` is a constant in 0..3;
* the offset operands are `undef` or constant 0;
* the overload matches the resource element type as for the base operation;
* the Gather Level flag, and Advanced Texture Ops for `TextureGatherRawLevel`,
  is set.

### Runtime Additions

#### Runtime information

The Gather Level shader feature flag is recorded in the shader's feature info,
like the existing flags. The runtime compares it with the device capability when
it creates a pipeline state or state object.

#### Device Capability

* A new `BOOL GatherLevelSupported` member of a new
  `D3D12_FEATURE_DATA_D3D12_OPTIONSnn` (preview: `OPTIONS_PREVIEW`). It is
  reported by drivers through the matching DDI options structure.
* Pipeline and state object creation fail with `E_INVALIDARG` if a shader uses
  the flag and the device doesn't report the capability.
* `GatherRawLevel` also requires `AdvancedTextureOpsSupported`, and its 16-bit
  and 64-bit overloads the capabilities that `GatherRaw` requires.
* The capability is optional. Hardware with an explicit-LOD gather implements
  it directly, and other hardware can emulate it. Whether a later shader model
  should require it is an open question.

## Testing

* **Code generation:** every method and overload for each texture object, with
  and without `Status`, lowers to the expected operation with the expected
  operands, flags and SPIR-V.
* **Diagnostics:** errors for unsupported objects, earlier shader models and
  wrong sampler kinds.
* **Validation:** a failing and a passing test for each rule in
  [Validation Changes](#validation-changes).
* **Execution** (HLK, on WARP and hardware with the capability):
  * every mip level at integer LODs;
  * fractional, negative, large, infinite and NaN LODs;
  * a literal 0.0 LOD against the same LOD computed at run time;
  * the sampler's filter, bias, `MinLOD` and `MaxLOD`, and the view's mip range
    and `ResourceMinLODClamp`. The level read is compared with point
    `SampleLevel`'s, and the values with the texture contents under `Gather`'s
    conversion rules, including float denormals;
  * footprints at texel boundaries;
  * every address mode at the edges of each level;
  * all channels and comparison functions;
  * raw formats;
  * cube edges and corners, against `Gather` on a rebased view;
  * reserved resources with `Status`;
  * every shader stage;
  * a pixel shader that mixes `Gather` and `GatherLevel` on a minified texture.

## Alternatives considered (Optional)

* **An LOD operand on the existing operations.** DXIL operation signatures are
  fixed, and `SampleCmpLevel` and `TextureGatherRaw` set the precedent of new
  operations.
* **An integer mip argument, as for `Load`.** Simpler to describe, but explicit-
  LOD gather hardware takes a floating-point LOD with sampler clamps, so an
  integer form would still need the same level-selection rules. It would also
  break symmetry with `SampleLevel` and `SampleCmpLevel`.
* **Ignoring the sampler's LOD state.** That would make `GatherLevel` differ
  from `SampleLevel` and require hardware to strip sampler state.
* **Allowing integer formats in the non-raw methods.** Integer formats don't
  support `Gather` today. `GatherRawLevel` covers integer data without new
  format support.
* **Offsets.** Some explicit-LOD gather hardware has no form that also takes an
  offset. The DXIL operands are reserved for a later version.
* **Application-side emulation** (four point samples, or a view per mip).
  These are the workarounds the proposal removes.

## Acknowledgments (Optional)

* hlsl-specs#35 and DirectXShaderCompiler#4523 for the original requests.
