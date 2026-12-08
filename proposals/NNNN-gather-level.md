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

This document is the complete specification of the feature: the HLSL methods,
their semantics, the DXIL operations and validation, the D3D12 capability,
runtime and driver behaviour, and the conformance tests.

## Motivation

HLSL can gather a 2x2 footprint only from a view's most detailed mip. Several
common algorithms need the same footprint from a level computed per thread:

* **Hierarchical depth (HZB) occlusion tests.** A culling shader projects a
  bounding box, picks the mip level at which the box covers a few texels, and
  reads the minimum or maximum depth of a 2x2 or 4x4 block there. Each thread
  picks its own level.
* **Page tables and indirection textures** for virtual texturing and virtual
  shadow maps. Lookups read a 2x2 block of integer entries from a mip of the
  page table.
* **Min/max and distance-field pyramids** used for ray marching, screen-space
  tracing and conservative tests.
* **Custom filters at a chosen level**, such as bicubic, bilateral or
  depth-aware upsampling from a mip chain.

Today these shaders use one of two workarounds:

* **Four point samples or four loads per 2x2 block.** This multiplies the
  texture instructions of the test by four. In one engine's GPU-driven culling
  shaders, the four-sample fallback accounts for between a third and nearly
  half of the shaders' memory instructions, compared with hardware that does
  the same work with one gather per block.
* **One shader resource view per mip level**, with `Gather` through
  `ResourceDescriptorHeap`. Because the level differs per thread, the view
  index is non-uniform, and the cost moves to divergent descriptor loads.

Engines that also run on platforms with an explicit-LOD gather already use it in
these paths. Users asked for the operation in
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

The semantics introduce no new sampling rules:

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

The goals are to:

* gather a 2x2 footprint from a mip level selected by an explicit LOD, in every
  shader stage;
* define the semantics entirely by reference to existing operations, so that
  level selection, clamping, addressing and texel order need no new rules;
* cover the existing gather forms: per-channel, comparison and raw;
* make every result testable against existing operations on the same device;
* allow every D3D12 implementation to support the feature, natively or by
  emulation.

Out of scope for this version:

* gather with an LOD bias applied to an implicit LOD, or with explicit
  gradients;
* blending between two mip levels;
* texel offsets at an explicit LOD (see [Open Issues](#open-issues));
* per-texel (four-offset) gather;
* gather from 1D or 3D textures, and raw gather from cube textures;
* new format support: each method supports exactly the formats of the gather it
  extends;
* returning bilinear weights with the gathered texels (hlsl-specs#35 item 1).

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
  16-bit and 64-bit overloads of `GatherRaw`, with the same requirements;
  `<bits>` is 16, 32 or 64, from the texture's element type.
* **Stages:** all stages. The methods use no derivatives.
* **Offsets:** no offset overloads in this version.
* **Names:** the existing modifier order: `Cmp` and `Raw` before `Level`, as in
  `SampleCmpLevel`, and the channel last, as in `GatherCmpRed`.
* **Availability:** from the shader model that introduces the feature.
  Compiling for an earlier shader model is an error. A shader that uses any of
  the methods can only be used on a device that reports `GatherLevelSupported`;
  `GatherRawLevel` also requires `AdvancedTextureOpsSupported`.
* **Source compatibility:** the methods are new names, so existing code is
  unaffected.

#### Example

Minimum depth of a 4x4 texel block of a hierarchical depth buffer, at a level
chosen per thread:

```hlsl
Texture2D<float> HZB        : register(t0);
SamplerState     PointClamp : register(s0);   // MIN_MAG_MIP_POINT, CLAMP, default LOD settings

float MinDepth4x4(uint2 texelMin, uint level)
{
    uint w, h, levels;
    HZB.GetDimensions(level, w, h, levels);                  // exact size of 'level', for any base size
    float2 texel = 1.0 / float2(w, h);
    float2 uv0 = (float2(texelMin) + 1.0) * texel;           // corner shared by the first 2x2 block
    float2 uv1 = uv0 + 2.0 * texel;                          // corner shared by the opposite block

    float4 d00 = HZB.GatherLevelRed(PointClamp, uv0, (float)level);
    float4 d10 = HZB.GatherLevelRed(PointClamp, float2(uv1.x, uv0.y), (float)level);
    float4 d01 = HZB.GatherLevelRed(PointClamp, float2(uv0.x, uv1.y), (float)level);
    float4 d11 = HZB.GatherLevelRed(PointClamp, uv1, (float)level);

    float4 d = min(min(d00, d10), min(d01, d11));
    return min(min(d.x, d.y), min(d.z, d.w));
}
```

Each location is the shared corner of a 2x2 block, so the footprint is
unambiguous. The level is an integer and the sampler has default LOD settings,
so the shader is in the [exact levels](#exact-levels) case. Shaders that know
the texture is a power of two in size can replace `GetDimensions` with
`exp2(level) / sizeLevel0`.

### Semantics

In this section:

* `T` is the texture object, read through its shader resource view (SRV).
* `S` is the sampler.
* `L` is the `LOD` argument.
* `S_point` is a sampler identical to `S` except that its filter is
  `D3D12_FILTER_MIN_MAG_MIP_POINT` with the standard reduction type. Comparison
  is not used. `S_point` is a definition device; applications don't create it.
* "Level" means a mip level index in the resource, unless stated otherwise.

#### Level Selection

A `GatherLevel` operation reads exactly one mip level, the **selected level**
`M`.

`M` is the mip level that `T.SampleLevel(S_point, Location, L)` reads on the
same device.

This definition is normative. It makes all the existing `SampleLevel` LOD
processing apply. In D3D11.3 functional spec terms (7.18.10, 7.18.11, and 5.8
for the per-view clamp), that processing is:

1. The sampler's `MipLODBias` is added to `L`.
2. The sampler's `MinLOD` and `MaxLOD` clamp it. If `MinLOD > MaxLOD`, `MinLOD`
   takes precedence.
3. The view's `ResourceMinLODClamp` applies, in the resource's mip numbering.
4. A level is chosen as for a point mip filter: the LOD is converted to at
   least 8.8 fixed point, 0.5 is added, and the integer part is taken, relative
   to the view's `MostDetailedMip`.
5. The level is clamped to the mips in the view (`MostDetailedMip` to
   `MostDetailedMip + MipLevels - 1`).

**Where the list and the device differ, the device's `SampleLevel` governs.**
When `MinLOD`, `MaxLOD` or `ResourceMinLODClamp` is fractional, implementations
differ in how the clamp combines with step 4. Some clamp the LOD and then round
it. Others round first and then limit the level to the integer part of the
clamp, so that a `MaxLOD` of 2.75 allows level 2 but not 3. Whatever an
implementation's `SampleLevel` does, `GatherLevel` must do the same. See
[Open Issues](#open-issues).

`L` may be negative, larger than the number of levels, infinite or NaN. The
level selected for each such value is the level `SampleLevel` selects for it.
Huge and infinite values aren't special: the clamps apply to them as to any
other value, and the fixed-point conversion saturates (D3D11.3 3.2.4.1). So
without clamps, `+INF` and any value beyond the last level select the view's
least detailed level, and `-INF` its most detailed. A NaN `L` selects whatever
level the implementation's `SampleLevel` selects for it.

The level depends only on the value of `L`. A `GatherLevel` whose `LOD` is the
literal constant 0.0 selects the same level as one whose `LOD` evaluates to 0.0
at run time, including when the sampler's bias or clamps move it away from the
most detailed mip.

The sampler's filter doesn't matter. The minification, magnification and mip
filters, the maximum anisotropy and the reduction type are ignored, as they are
for `Gather`. The level is always selected as for a point mip filter, and no
two levels are ever blended.

#### Exact Levels

If all of the following hold, `M` is exactly `MostDetailedMip + L`:

* `L` is an integer with `0 <= L < MipLevels` (the view's mip count);
* the sampler's `MipLODBias` is 0;
* the sampler's `MinLOD <= L <= MaxLOD`;
* the view's `ResourceMinLODClamp` is at most `MostDetailedMip + L`.

This is the common case, in which the shader computes an integer level and the
sampler and view have default LOD settings. Applications that stay inside it
get identical results on every implementation.

#### Footprint

At the selected level `M`, `GatherLevel` reads the four texels that bilinear
filtering would use at level `M`. These are the texels that `Gather` would read
if `M` were the only level in the view (D3D11.3 functional spec, 22.4.2).

For a 2D location `(u, v)` in normalized coordinates, with level `M` of size
`W_M x H_M`:

```
a  = u * W_M - 0.5        b  = v * H_M - 0.5
i0 = floor(a)             j0 = floor(b)
i1 = i0 + 1               j1 = j0 + 1
```

The texel address computation has the precision `Gather` has: the scaled
coordinates are converted to fixed point, with at least 8 fractional bits and
the float-to-fixed tolerance of D3D11.3 3.2.4.1, before the integer parts are
taken. So a location within one fixed-point step of a texel boundary may select
either footprint origin on that axis, as it may for `Gather`. Elsewhere the
footprint is exactly as above.

Each of the four texel addresses is then resolved with the sampler's address
mode for its axis, at level `M`'s dimensions. `WRAP`, `MIRROR`, `CLAMP`,
`BORDER` and `MIRROR_ONCE` all apply per texel, as for `Gather`. A texel
addressed outside the level under `BORDER` returns the sampler's border colour,
converted as for `Gather`.

For cube textures, the footprint at a face edge or corner is the one `Gather`
defines, at level `M`. At a cube corner only three real texels exist, and
`Gather` synthesizes the fourth value; `GatherLevel` does the same.

#### Returned Values

The four values are returned in the existing gather order: the texel at
`(i0, j1)` in `x`, `(i1, j1)` in `y`, `(i1, j0)` in `z`, and `(i0, j0)` in `w`.
That is `(-,+)`, `(+,+)`, `(+,-)`, `(-,-)` around the location.

* **`GatherLevel`** and **`GatherLevelRed`** return channel 0 of each texel.
  **`GatherLevelGreen`**, **`GatherLevelBlue`** and **`GatherLevelAlpha`**
  return channels 1, 2 and 3. Channels are taken after the view's component
  mapping and converted to the return type exactly as for `Gather`. In
  particular, 32-bit floating-point denormals are preserved as `Gather`
  preserves them, although point sampling may flush them.
* **`GatherCmpLevel`** and **`GatherCmpLevelRed`** compare `CompareValue`
  against channel 0 of each texel with the sampler's comparison function,
  exactly as `GatherCmp` does. Comparison gathers are defined on
  single-component formats, so **`GatherCmpLevelGreen`**,
  **`GatherCmpLevelBlue`** and **`GatherCmpLevelAlpha`** return what
  `GatherCmpGreen`, `GatherCmpBlue` and `GatherCmpAlpha` return at level `M`.
  Each result is 1.0 or 0.0, except at cube corners, where `GatherCmp` may
  synthesize intermediate values for the missing texel.
* **`GatherRawLevel`** returns a raw, bitwise copy of each texel element,
  exactly as `GatherRaw` does.

#### No Accessible Level

If the view's `ResourceMinLODClamp` is greater than its least detailed level,
no level is accessible. `SampleLevel` then returns the defined out-of-bounds
result (D3D11.3 functional spec, 5.8.5), and `GatherLevel` returns that result
for all four texels: 0 for every channel present in the format, and the
format's default for missing channels. `GatherCmpLevel` compares against those
values.

#### Residency Feedback

The optional `Status` output reports residency exactly as for `Gather`, for the
four texels at level `M`. Other levels, including the level that `Gather` would
read, don't affect it. `CheckAccessFullyMapped(Status)` is `true` if and only if
all four texels that were read are mapped.

#### Formats

| Methods | Supported formats |
|---|---|
| `GatherLevel`, `GatherLevelRed`, `GatherLevelGreen`, `GatherLevelBlue`, `GatherLevelAlpha` | Formats with `D3D12_FORMAT_SUPPORT1_SHADER_GATHER`, as for `Gather` |
| `GatherCmpLevel`, `GatherCmpLevelRed`, `GatherCmpLevelGreen`, `GatherCmpLevelBlue`, `GatherCmpLevelAlpha` | Formats with `D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON`, as for `GatherCmp` |
| `GatherRawLevel` | `DXGI_FORMAT_R16_UINT`, `DXGI_FORMAT_R32_UINT` and `DXGI_FORMAT_R32G32_UINT` views, as for `GatherRaw` (including views of castable resources) |

Integer formats such as `R32_UINT` don't support `Gather`
(`D3D12_FORMAT_SUPPORT1_SHADER_GATHER` is not reported for them), so they don't
support `GatherLevel` either. They are read with `GatherRawLevel`. Using a
method with an unsupported format gives undefined results, as it does for
`Gather`.

#### Relationship to Existing Operations

| | `Gather` | `GatherLevel` | `SampleLevel` (point mip) | `Load` |
|---|---|---|---|---|
| Level | View's most detailed mip | `M` (selected as `SampleLevel`) | `M` | Explicit integer mip, no clamps |
| `MipLODBias`, `MinLOD`, `MaxLOD` | Ignored | Applied | Applied | Ignored |
| View `ResourceMinLODClamp` | Out-of-bounds result if it excludes the most detailed mip | Applied | Applied | Existing `Load` rules (unchanged) |
| Address modes, border colour | Applied | Applied | Applied | Not applied |
| Texels returned | 4 (one channel) | 4 (one channel) | 1 (filtered) | 1 |
| Stages | All | All | All | All |

Consequences:

* `GatherLevel(S, location, L)` reads the same four texels at level `M` that
  four point `SampleLevel(S_point, ...)` calls would read at the four texel
  centres of level `M`, away from cube corners. The returned values follow
  `Gather`'s conversion rules, not `SampleLevel`'s: for example, `Gather`
  preserves 32-bit float denormals. Conformance tests use `SampleLevel` to
  check which **level** is read, and the texture contents to check the
  **values**.
* `GatherLevel(S, location, 0)` equals `Gather(S, location)` when
  `S.MipLODBias` is 0, `S.MinLOD <= 0` and the view's `ResourceMinLODClamp`
  doesn't exceed `MostDetailedMip`. Otherwise the two may differ: `Gather` uses
  only the sampler's address modes and always reads the view's most detailed
  mip, returning the out-of-bounds result if a `ResourceMinLODClamp` excludes
  it (D3D11.3 functional spec, 22.4.2 and 5.8.4).

#### Interactions

* **Shader stages.** All methods are available in every shader stage that can
  sample textures: vertex, hull, domain, geometry, pixel, compute,
  amplification, mesh, ray tracing and node shaders.
* **Derivatives and helper lanes.** The methods use no derivatives and no
  implicit LOD. They don't need helper lanes or quad layout, and their results
  don't depend on other lanes. Unlike `Gather`, a `GatherLevel` in a pixel
  shader never uses an implicit LOD.
* **Shader resource view.** `MostDetailedMip`, `MipLevels`,
  `ResourceMinLODClamp`, `FirstArraySlice`, `ArraySize`, `PlaneSlice` and
  `Shader4ComponentMapping` apply as for `SampleLevel` and `Gather`. Level `M`
  is always within the view.
* **Cube textures.** `TextureCube` and `TextureCubeArray` support
  `GatherLevel*` and `GatherCmpLevel*`. Face selection and the footprint at
  face edges and corners, including the value synthesized at a cube corner, are
  as for `Gather` and `GatherCmp`, at level `M`. There is no `GatherRawLevel`
  for cube textures, as there is no `GatherRaw` for them.
* **Texture arrays.** The array index is computed from the location exactly as
  for `Gather`. All four texels come from the same slice.
* **Tiled resources.** Only level `M` needs to be resident. On reserved
  resources, `Status` reports residency for the four texels read, and
  non-resident texels return the values defined for `Gather` at the device's
  tiled resources tier.
* **Sampler feedback.** The methods don't write sampler feedback, and no
  interaction is defined in this version. `WriteSamplerFeedbackLevel` records a
  requested mip for a single location, before mip clamping. It doesn't record
  the clamped level `M` or the whole 2x2 footprint, so it isn't an exact record
  of what `GatherLevel` reads. An application that needs feedback for a
  `GatherLevel` footprint must record the level and region it needs explicitly.
* **Dynamic resources and static samplers.** Textures and samplers may come
  from descriptor tables, static samplers, or `ResourceDescriptorHeap` and
  `SamplerDescriptorHeap` (Shader Model 6.6).
* **16-bit and 64-bit types.** Return types follow the gather each method
  extends. `GatherLevel*` on `min16float`, `half`, `int16_t` and `uint16_t`
  textures is available where `Gather` is. The 16-bit and 64-bit
  `GatherRawLevel` overloads have the same requirements as the corresponding
  `GatherRaw` overloads.

The sampler's fields are used as follows:

| Sampler field | Effect |
|---|---|
| `Filter` (minification, magnification, mip, anisotropic) | Ignored, except that the comparison bit is used by `GatherCmpLevel*` |
| `Filter` reduction type (minimum, maximum) | Ignored, as for `Gather` |
| `AddressU`, `AddressV`, `AddressW` | Applied per texel at level `M` |
| `BorderColor`, including integer border colours | Applied as for `Gather` and `GatherRaw` |
| `MipLODBias` | Added to `L` |
| `MinLOD`, `MaxLOD` | Applied |
| `MaxAnisotropy` | Ignored |
| `ComparisonFunc` | Used by `GatherCmpLevel*` |
| `D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES` | The same restrictions as for `SampleLevel` with such a sampler |

### Interchange Format Additions

Three DXIL operations. Each has the operands of an existing gather operation
followed by `float LOD`:

| Operation | Based on | Overloads | Resource kinds (active coordinates) |
|---|---|---|---|
| `TextureGatherLevel` | `TextureGather` (73) | `f16`, `f32`, `i16`, `i32` | Texture2D (2), Texture2DArray (3), TextureCube (3), TextureCubeArray (4) |
| `TextureGatherCmpLevel` | `TextureGatherCmp` (74) | `f16`, `f32` | as `TextureGatherLevel` |
| `TextureGatherRawLevel` | `TextureGatherRaw` (223) | `i16`, `i32`, `i64` | Texture2D (2), Texture2DArray (3) |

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

* New operations are used, rather than an operand on the existing ones, because
  DXIL operation signatures are fixed. That is also the precedent of
  `SampleCmpLevel` and `TextureGatherRaw`.
* The offset operands are reserved, so that a later version can enable offsets
  without new operations. In this version they must be `undef` or constant 0.
* The status output is the fifth element of `%dx.types.ResRet`, used with
  `CheckAccessFullyMapped`, as for the existing gathers.
* The operations start in the experimental opcode partition
  ([0052](0052-experimental-dxil-ops.md)) and receive final opcodes when the
  feature ships.

#### Shader Feature Flag

A new shader feature flag, **Gather Level**, is set for any shader that uses
`TextureGatherLevel`, `TextureGatherCmpLevel` or `TextureGatherRawLevel`. Its
bit value is assigned at integration, in both the DXIL metadata shader flags
and the runtime's shader feature info.

* A shader that uses `TextureGatherRawLevel` also sets the existing **Advanced
  Texture Ops** flag, as `TextureGatherRaw` does.
* The 16-bit and 64-bit overloads also set the flags that the corresponding
  `Gather` and `GatherRaw` overloads set.

#### SPIR-V

`TextureGatherLevel` and `TextureGatherRawLevel` map to `OpImageGather` (or
`OpImageSparseGather`) with the `Lod` image operand, under
`SPV_AMD_texture_gather_bias_lod` and the `ImageGatherBiasLodAMD` capability.
Raw gathers map as `GatherRaw` does today.

* That extension allows `Lod` only on non-comparison gathers, so
  `TextureGatherCmpLevel` has no SPIR-V mapping. The SPIR-V back end reports an
  error for it until an extension allows it.
* The extension doesn't specify level selection, so implementations must
  confirm that it matches [Level Selection](#level-selection).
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

* the resource kind is one listed for the operation, and the coordinate
  operands beyond the active count are `undef`;
* the texture handle is an SRV, and the sampler handle is a sampler of the
  default kind (`TextureGatherLevel`, `TextureGatherRawLevel`) or the comparison
  kind (`TextureGatherCmpLevel`);
* `channel` is a constant in 0..3;
* the offset operands are `undef` or constant 0;
* the return type is an allowed overload and matches the resource's element
  type, under the same rules as the corresponding existing operation;
* the shader model is at least the one that introduces the feature;
* the Gather Level flag, and Advanced Texture Ops for `TextureGatherRawLevel`,
  is set.

### Runtime Additions

#### Runtime information

The Gather Level shader feature flag is recorded in the shader's feature info,
like the existing flags. The runtime compares it with the device capability when
it creates a pipeline state or state object.

#### Device Capability

```c++
typedef enum D3D12_FEATURE
{
    // ... existing values
    D3D12_FEATURE_D3D12_OPTIONSnn = /* assigned at integration */,
} D3D12_FEATURE;

typedef struct D3D12_FEATURE_DATA_D3D12_OPTIONSnn
{
    [annotation("_Out_")] BOOL GatherLevelSupported;
} D3D12_FEATURE_DATA_D3D12_OPTIONSnn;
```

* `GatherLevelSupported` is `TRUE` if the device supports `GatherLevel*`,
  `GatherCmpLevel*` and, when `AdvancedTextureOpsSupported` is also `TRUE`,
  `GatherRawLevel`. It can only be `TRUE` if the device supports the shader
  model that introduces the feature.
* During preview, the field is reported in
  `D3D12_FEATURE_DATA_D3D12_OPTIONS_PREVIEW`. The final options number is
  assigned when the feature ships.
* The 16-bit and 64-bit `GatherRawLevel` overloads also need the capabilities
  that the corresponding `GatherRaw` overloads need.
* The capability is optional. Hardware with an explicit-LOD gather implements
  it directly, and other hardware can emulate it (see
  [Implementation Notes](#implementation-notes)). WARP supports it. Whether a
  later shader model should require it is an [open issue](#open-issues).

Usage:

```c++
D3D12_FEATURE_DATA_D3D12_OPTIONSnn options = {};
bool gatherLevel = SUCCEEDED(device->CheckFeatureSupport(
                       D3D12_FEATURE_D3D12_OPTIONSnn, &options, sizeof(options)))
                   && options.GatherLevelSupported;

// Choose the shader permutation: GatherLevelRed, or four point SampleLevel calls.
ComPtr<ID3D12PipelineState> culling = CreateCullingPipeline(
    gatherLevel ? L"CULL_GATHER_LEVEL=1" : L"CULL_GATHER_LEVEL=0");
```

#### Pipeline and State Object Creation

Creating a pipeline state, or a state object, that contains a shader with the
Gather Level flag fails with `E_INVALIDARG` if the device doesn't report
`GatherLevelSupported`. This uses the existing check of shader feature flags
against device capabilities, the same path as for Advanced Texture Ops, which
fails in the same way if a shader sets Advanced Texture Ops and the device
doesn't report `AdvancedTextureOpsSupported`.

#### Driver Interface

Drivers report support through `D3D12DDICAPS_TYPE_OPTIONS_01NN` (the DDI
version that introduces this feature). The `D3D12DDI_D3D12_OPTIONS_DATA_01NN`
structure carries forward every field of the previous version and appends:

```c++
typedef struct D3D12DDI_D3D12_OPTIONS_DATA_01NN
{
    // Same fields as the previous D3D12DDI_D3D12_OPTIONS_DATA version.
    BOOL GatherLevelSupported;
} D3D12DDI_D3D12_OPTIONS_DATA_01NN;
```

* Drivers built against an earlier DDI version are treated as not supporting
  the feature.
* No new entry points or pipeline state are added. Drivers receive the new
  operations in DXIL.
* A driver may report the capability whether it implements the operations
  natively or by emulation.

#### Debug Layer

* **Pipeline creation:** the creation failure above is reported with a message
  naming the missing capability and the shader that requires it.
* **Draw and dispatch time:** none. As for `Gather`, the format of the bound
  view is not validated on the CPU.
* **GPU-based validation:** where it already checks the view format of
  `Gather`, `GatherCmp` and `GatherRaw` against the format support table, it
  applies the same checks to the new operations.

#### Reference Device (WARP)

WARP reports `GatherLevelSupported = TRUE`. Its gather path already computes the
bilinear footprint, addressing and texel order. The changes:

1. Compute the LOD as for `sample_l`: add `MipLODBias`, apply `MinLOD`, `MaxLOD`
   and the view's `ResourceMinLODClamp`.
2. Select the level with the point mip rule, whatever the sampler's mip filter.
3. Run the existing gather at that level, for the per-channel, comparison and
   raw forms.

WARP is the reference for the [execution tests](#testing). Its level selection
for fractional clamps is whatever its `sample_l` does, and the tests compare
the two.

### Implementation Notes

This section is informative. It describes how implementations with different
hardware can meet the specification.

#### Explicit-LOD Gather Instruction

Some hardware has a gather instruction that takes an explicit LOD, with
comparison and residency forms. Such an implementation maps the operations
directly, at a cost of one gather per call. Points for the implementer to
check:

* **Level selection matches the point `SampleLevel`.** The instruction must
  select the same level as the implementation's explicit-LOD sample with a
  point mip filter, including bias, sampler clamps and the view clamp. If the
  gather instruction is affected by the sampler's mip filter (for example, by
  truncating instead of rounding under a linear mip filter), the implementation
  forces a point mip filter for gathers, for example by adjusting the sampler
  descriptor in the shader.
* **A constant LOD of 0.** An instruction set's level-zero gather may ignore the
  sampler's bias and clamps, which is right for plain `Gather`. A compiler must
  not lower `GatherLevel` with a literal 0.0 LOD to such an instruction unless
  it knows that the sampler and view don't move LOD 0. Level-zero sample
  instructions may behave differently from level-zero gather instructions on
  the same hardware.
* **Gathers without a LOD.** Some instruction sets treat a gather without a LOD
  operand as using an implicit LOD in pixel shaders once explicit-LOD gathers
  are enabled. Plain `Gather` must keep reading the view's most detailed mip
  whatever the sampler's LOD settings. Use the existing level-zero gather for
  it, which ignores the sampler's bias and clamps, rather than an explicit-LOD
  gather with LOD 0.
* **Integer formats.** Some hardware gathers integer formats only with a
  coordinate adjustment that depends on the dimensions of the level being read.
  With an explicit LOD, the adjustment must use level `M`'s dimensions, not
  those of the most detailed mip.

#### Emulation with Four Point Fetches

Hardware without an explicit-LOD gather can emulate the operations exactly. The
shader needs the selected level and whether any level is accessible. Both
depend on the sampler's `MipLODBias`, `MinLOD` and `MaxLOD` and on the view's
mip range and `ResourceMinLODClamp`.

* D3D12 descriptor formats are implementation-defined, so an implementation can
  store these values, or a point copy of each sampler, alongside its sampler and
  view descriptors.
* Static samplers are known when the pipeline is created.

```hlsl
// Driver-generated code for T.GatherLevelRed(S, uv, L) on hardware without an explicit-LOD gather.
// From driver descriptor data: P = a point copy of S (same address modes, border colour and LOD settings),
// and the parameters SelectLevel needs.
bool   ok;
uint   m    = SelectLevel(S, T, L, ok);       // exactly the level T.SampleLevel(P, uv, L) reads on this device;
                                              // ok = false when the view clamp leaves no accessible level
float2 size = LevelSize(T, m);                // dimensions of level m
float2 base = floor(Quantize(uv * size - 0.5));   // footprint origin, at the device's Gather address precision
float4 r;
r.x = FetchPoint(T, P, m, base + int2(0, 1));     // (i0, j1)
r.y = FetchPoint(T, P, m, base + int2(1, 1));     // (i1, j1)
r.z = FetchPoint(T, P, m, base + int2(1, 0));     // (i1, j0)
r.w = FetchPoint(T, P, m, base + int2(0, 0));     // (i0, j0)
if (!ok) r = OutOfBoundsResult();
```

The emulation conforms only if:

* **`SelectLevel` must reproduce the device's point `SampleLevel` level
  selection exactly,** including its handling of fractional clamps and NaN. The
  level sizes the footprint, so fetching with the hardware's own level selection
  doesn't correct a wrong `m`.
* **`Quantize` converts to fixed point with at least 8 fractional bits.** Near
  a texel boundary either footprint origin is allowed (see
  [Footprint](#footprint)), so it needn't match `Gather`'s precision exactly.
* **`FetchPoint` returns one texel of level `m`** with the sampler's address
  mode and border colour applied, and the values converted as `Gather` converts
  them. A point fetch through `P` at the texel centre does this where point
  sampling preserves the format's values, including 32-bit float denormals.
  Otherwise, `Load` the texel and apply the address modes in the shader.
* **`GatherCmpLevel`** compares the four values with the sampler's comparison
  function, after quantizing `CompareValue` to the format's precision and range
  as `GatherCmp` does (D3D11.3 22.4.19). **`GatherRawLevel`** uses raw loads.
* **Cube textures** need `Gather`'s face, edge and corner rules, including the
  corner synthesis, as an emulated cube `Gather` does.
* **`Status`** reports full residency only if all four fetches were fully
  mapped. Combine the decoded residency results, not the raw status codes,
  whose encoding is implementation-defined.

The cost is four point fetches plus some arithmetic, which is no more than the
four-fetch code applications use today. Such an implementation may report
`GatherLevelSupported`. See [Open Issues](#open-issues) on reporting emulation.

#### Layered Implementations

A D3D12 implementation layered on another API maps the operations to that API's
explicit-LOD gather where one exists, such as the SPIR-V mapping
[above](#spir-v). Points for such a layer to check:

* **Level selection:** the other API may not specify level selection, rounding
  or clamping. The layer must confirm that they match
  [Level Selection](#level-selection), or emulate.
* **Comparison:** the other API may allow an explicit LOD only on
  non-comparison gathers. `GatherCmpLevel` then needs emulation, or the layer
  doesn't report the capability.
* **Plain gathers:** a gather without a LOD may use an implicit LOD in fragment
  shaders once explicit-LOD gathers are enabled. In modules that enable them,
  the layer must keep every translated `Gather`, `GatherCmp` and `GatherRaw` on
  the view's most detailed mip, whatever the sampler's LOD settings.
* **Elsewhere,** the layer emulates the operations as above, or doesn't report
  the capability.

### Application Guidance

* **Check the capability.** Build a `GatherLevel` permutation and a fallback
  permutation, and select at runtime from `GatherLevelSupported`.
* **Stay in the exact case where you can.** Pass an integer level within the
  view, with a sampler whose `MipLODBias` is 0 and whose `MinLOD` and `MaxLOD`
  don't exclude the level. Results are then identical on every implementation.
* **Pick unambiguous locations.** To read a specific 2x2 block at level `m`,
  use the shared corner of its four texels: `(texel + 1) / size_m`.
* **Use `GatherRawLevel` for integer data.** Integer formats don't support
  `Gather`. Read `R16_UINT`, `R32_UINT` and `R32G32_UINT` views with
  `GatherRawLevel`, which also requires `AdvancedTextureOpsSupported`. The
  sampler's filter doesn't matter, so the sampler used for other reads can be
  reused.
* **Don't assume `GatherLevel(S, uv, 0) == Gather(S, uv)`** with a sampler or
  view that changes LOD 0. See
  [Relationship to Existing Operations](#relationship-to-existing-operations).
* **Fallback.** Without the capability, four point `SampleLevel` calls at the
  texel centres, with a point sampler, read the same level and texels. They may
  differ in value only where point sampling flushes 32-bit float denormals.
  Four `Load` calls give the same result when no address mode applies.

## Testing

* **Code generation:** every method and overload for each texture object, with
  and without `Status`, lowers to the expected operation with the expected
  operands, flags and SPIR-V.
* **Diagnostics:** errors for unsupported objects (1D, 3D, multisample, raw
  cube), earlier shader models and wrong sampler kinds.
* **Validation:** a failing and a passing test for each rule in
  [Validation Changes](#validation-changes).
* **Runtime:** unit tests for the capability, the creation-time check and the
  driver caps plumbing; debug layer tests for the creation-time message.
* **Execution:** the HLK tests below, on hardware and on WARP.

A prototype of these execution tests, with every expectation taken from a CPU
model of this specification, runs on WARP with dynamic code allowed and
prohibited. It led to four clarifications here: the `GatherCmpLevel` channel
forms, footprint precision near texel boundaries, reference quantization, and
saturation of huge and infinite LODs.

Each execution test runs in compute and pixel shaders and in at least one other
stage, and is skipped when `GatherLevelSupported` is `FALSE`. Unless stated
otherwise:

* each texel's mip level and coordinates are encoded in its value, so that
  every returned value identifies the level and texel read;
* the **level** read is compared with the level the device's point
  `SampleLevel` reads for the same sampler state, view and LOD;
* the **values** are compared bit-exactly with the texture contents at the
  texels the definition selects, using `Gather`'s conversion rules.

| Test | What it checks |
|---|---|
| `GatherLevel::Caps` | `CheckFeatureSupport` is consistent with the supported shader model. `GatherRawLevel` is usable only with `AdvancedTextureOpsSupported`. |
| `GatherLevel::ExactLevels` | Every level of mip chains of several sizes, including non-power-of-two and 1-texel levels, at integer LODs: the level is `MostDetailedMip + L`, and the footprint and order are those of `Gather`. |
| `GatherLevel::Rounding` | Fractional LODs including `n + 0.5` and values 1/256 either side of it, and negative, large, infinite and NaN LODs: the level equals that of point `SampleLevel`, and is `floor(L + 0.5)` where no clamp applies. Huge values either side of 2^23, `FLT_MAX` and infinities saturate, with and without `MinLOD`/`MaxLOD`. |
| `GatherLevel::LiteralLOD` | A literal 0.0 (and other constant) LOD gives the same results as the same LOD computed at run time, with sampler bias, `MinLOD` and view clamps that move LOD 0. |
| `GatherLevel::FilterIndependence` | Point, linear, anisotropic, minimum and maximum filters on the same sampler give identical results. |
| `GatherLevel::SamplerLODState` | `MipLODBias` (positive, negative, fractional), integer and fractional `MinLOD`/`MaxLOD`, and `MinLOD > MaxLOD`: the level equals point `SampleLevel`'s. |
| `GatherLevel::ViewLODState` | `MostDetailedMip`, `MipLevels`, integer and fractional `ResourceMinLODClamp`, alone and combined with sampler clamps. A clamp beyond the last level returns the out-of-bounds result. |
| `GatherLevel::Footprint` | Locations on texel centres, texel edges and shared corners, at sub-texel offsets, and within one fixed-point step either side of texel boundaries, at each level: away from boundaries the footprint is the defined one and equals `Gather`'s on a view whose most detailed mip is `M`; within one step of a boundary it is either footprint the precision allows. |
| `GatherLevel::AddressModes` | `WRAP`, `MIRROR`, `CLAMP`, `BORDER` (float and integer border colours) and `MIRROR_ONCE`, at the edges and corners of each level, including 1-texel levels and locations several texture widths outside. |
| `GatherLevel::Values` | 32-bit float denormals, signed zeros, infinities and NaNs in the texels are returned as `Gather` returns them. |
| `GatherLevel::Channels` | Red, green, blue, alpha and unsuffixed, with SRV component mappings including constants. |
| `GatherLevel::Comparison` | Every comparison function, at several levels, on every format with `SHADER_GATHER_COMPARISON` support, with references that quantize to a texel's value or its neighbour's. |
| `GatherLevel::Raw` | `R16_UINT`, `R32_UINT` and `R32G32_UINT` views (including castable aliases), with point and linear samplers, at several levels. |
| `GatherLevel::Cube` | Every face, edges and corners, at several levels, for `TextureCube` and `TextureCubeArray`, for `GatherLevel*` and `GatherCmpLevel*`. The reference is `Gather`/`GatherCmp` on a view whose most detailed mip is `M` (WARP for corner synthesis), not four point samples. |
| `GatherLevel::Arrays` | Array index rounding and clamping for `Texture2DArray` and `TextureCubeArray`. |
| `GatherLevel::Formats` | Every format with `SHADER_GATHER` support, including 16-bit return types. |
| `GatherLevel::Tiled` | A reserved resource whose selected level is resident and whose other levels aren't, and the reverse. Footprints that cross a tile boundary with exactly one unmapped texel: values and `Status`. |
| `GatherLevel::GatherEquivalence` | With default sampler LOD settings and no view clamp, `GatherLevel(S, uv, 0)` equals `Gather(S, uv)`. With a sampler `MinLOD`, bias or view clamp, the two follow their own definitions. |
| `GatherLevel::MixedGather` | A pixel shader that uses both `Gather` and `GatherLevel` on a minified texture: `Gather` still reads the most detailed mip. |
| `GatherLevel::Stages` | Every shader stage that can sample textures. |
| `GatherLevel::NotSupported` | On devices without the capability, pipeline and state object creation fails. |

## Open Issues

1. **Method names.** This draft uses
   `Gather[Cmp|Raw]Level[Red|Green|Blue|Alpha]`. The alternative,
   `GatherRedLevel` and so on, keeps `Level` last as in `SampleLevel`.
2. **Offsets.** Offsets at an explicit LOD are left out. Some hardware with an
   explicit-LOD gather has no instruction form that also takes an offset, and
   would have to adjust the location by the selected level's texel size. The
   DXIL operations keep reserved offset operands, so a later version can add
   offset overloads with the same rules as `Gather`.
3. **Fractional clamps.** This draft defines the level by `SampleLevel`. The
   D3D11.3 functional spec clamps the LOD and then rounds it, but at least one
   implementation's point `SampleLevel` limits the rounded level to the integer
   part of a fractional `MaxLOD` or `ResourceMinLODClamp`. Should the spec
   require the D3D11.3 formula for both operations, or keep the per-device
   equivalence?
4. **Required or optional.** Every implementation can emulate the operations. A
   later shader model or feature level could require them.
5. **Reporting emulation.** Should implementations report whether the
   operations are native, so that applications can keep their own fallback
   where emulation is slower?
6. **Bias and gradient forms.** `GatherBias` (implicit LOD plus bias, pixel
   shaders) and `GatherGrad` would complete the set, as `SampleCmpBias` and
   `SampleCmpGrad` did for comparison sampling. They aren't needed by the
   motivating cases.
7. **Integer formats in `GatherLevel`.** Allowing `R32_UINT` and similar views
   with the non-raw methods would need new format support. `GatherRawLevel`
   covers the known cases.
8. **LOD precision.** The 8.8 fixed-point minimum is inherited from
   `SampleLevel`. Should the spec require that `GatherLevel` and `SampleLevel`
   use the same precision on a device, rather than leaving it implied by the
   equivalence?
9. **Comparison in layered implementations.** At least one portable shader
   interchange allows an explicit LOD only on non-comparison gathers, so layered
   implementations must emulate `GatherCmpLevel`. Should `GatherCmpLevel` have
   its own capability, so that such implementations can report `GatherLevel`
   without it?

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
