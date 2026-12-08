---
title: "NNNN - Single-precision fma"
draft: true
params:
  authors:
    - JoeCitizen: Jack Elliott
  sponsors:
    - tbd: TBD
  status: Under Consideration
---

> AI-drafted working copy for prototyping. A human will rewrite it before any upstream PR (hlsl-specs AIToolPolicy).

* Planned Version: Shader Model 6.x
* Issues: [#31](https://github.com/microsoft/hlsl-specs/issues/31)

## Introduction

This proposal adds `float` overloads of the `fma` intrinsic. `fma(a, b, c)`
computes `a * b + c` with a single rounding (IEEE 754 `fusedMultiplyAdd`), and
the compiler never splits, contracts or reassociates it. The overloads lower to
the existing DXIL `Fma` operation (opcode 47), which gains a 32-bit
floating-point overload. Today `fma` is only defined for `double`.

## Motivation

HLSL has no single-precision multiply-add that is guaranteed to be fused:

* `fma` only accepts `double`, `double` vectors and `double` matrices.
  `fma(float, float, float)` doesn't compile.
* `mad` lowers to DXIL `FMad` (opcode 46). DXIL.rst describes `FMad` as
  "not fused for 'precise' operations", and doesn't require it to be fused
  otherwise. An implementation may compute `mad` as a multiply, a rounding,
  then an add.

Many algorithms need the fused result:

* **Error-free transforms and double-word ("float-float") arithmetic.** The
  exact rounding error of a product is `fma(a, b, -(a * b))` (TwoProduct). This
  is the building block for extended-precision multiply, divide and square
  root, used for example to keep large-world coordinates precise far from the
  origin.
  * With an unfused multiply-add the error term is exactly 0 for every input, so
    the result silently drops back to single precision.
  * For `a = b = 1 + 2^-12`, the fused error term is `2^-24`; unfused, it's 0.
* **Porting from other APIs and languages.** OpenCL C, Metal, CUDA and C/C++
  all have a single-precision `fma` that rounds once. Vulkan added a guaranteed
  fused `OpFmaKHR` ([SPV_KHR_fma](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_fma.html)),
  because `GLSL.std.450 Fma` doesn't guarantee fusion. Layers that translate
  those languages to DXIL, such as OpenCL-on-D3D12, can't express `fma` today
  (see [#31](https://github.com/microsoft/hlsl-specs/issues/31)).

The workarounds are all poor:

| Workaround | Problem |
|---|---|
| `mad` | Whether it fuses depends on the implementation and on `precise`. The same DXIL gives different results on different devices, and correct results only by accident. |
| `precise` + `mad` | `precise` requests the *unfused* form for `FMad`, so the error term is 0. `precise` also propagates backwards through everything that feeds the value, which blocks contraction across large parts of a shader. |
| Dekker/Veltkamp splitting (no fma) | Correct everywhere, but TwoProduct grows from 2 operations to about 17, and it must itself be protected from reassociation. |
| `double` `fma` and convert back | Needs the optional double-precision capability, runs at double-precision rate, and still rounds twice. |
| Integer emulation (for example libclc's `fma`) | Correct, but many times the cost. |

Fused single-precision multiply-add is native in current GPU hardware, and many
implementations already use it for `mad`. What's missing is the guarantee, not
the hardware.

## Proposed solution

Add `float` overloads of `fma`:

```hlsl
float      fma(float a, float b, float c);
vector<float, N>    fma(vector<float, N> a, vector<float, N> b, vector<float, N> c);
matrix<float, R, C> fma(matrix<float, R, C> a, matrix<float, R, C> b, matrix<float, R, C> c);
```

The result is `a * b + c` computed as if with unbounded precision, then rounded
once to `float` (round to nearest even). The operation is opaque to the
optimizer: it is never split into a multiply and an add, never formed from a
separate multiply and add, and never reassociated, whatever the `precise` and
fast-math settings.

The overloads are available from the shader model that introduces them.
Earlier targets get an availability error. Code that compiles today keeps its
meaning: `fma(double…)` and calls whose arguments are all literals still
resolve to the `double` overload.

Example: an exact product without `precise`.

```hlsl
// hi + lo == a * b exactly.
void TwoProduct(float a, float b, out float hi, out float lo) {
  hi = a * b;
  lo = fma(a, b, -hi);
}
```

The rest of the shader keeps normal contraction. Only the `fma` is constrained.

## Detailed design

### HLSL Additions

* Element type: `float` (32-bit). Overloads for scalars, vectors of any length
  allowed by the target, and matrices. Matrices apply the operation per
  component.
* `half` and min-precision types are not included. See
  [Open questions](#open-questions).
* Available in all shader stages.
* Overload resolution:
  * All arguments `float`: the `float` overload.
  * All arguments `double`: the `double` overload, unchanged.
  * All arguments literals: resolves to the `double` overload as today.
  * A mix of `float` and literal arguments: the `float` overload, with the
    literals converted to `float`.
  * A mix of `float` and `double` arguments: still an error.
* Source compatibility: purely additive. Every call that resolves to the new
  overload was an error before.

### Interchange Format Additions

#### DXIL

The existing `Fma` operation (opcode 47, class `Tertiary`) gains a 32-bit
floating-point overload:

```llvm
declare float @dx.op.tertiary.f32(i32, float, float, float)    ; Fma(a,b,c), opcode 47
```

* Semantics: `a * b + c` with a single rounding (round to nearest even). Unlike
  `FMad`, `Fma` is never split into a multiply and an add, whether or not the
  operation is `precise`. The `double` overload has always meant this; the
  definition becomes type-generic.
* From Shader Model 6.9, the native-vector overloads (`dx.op.tertiary.v4f32`
  and so on) apply as for other element-wise operations.
* No new opcode, metadata or shader feature flag. The `float` overload doesn't
  set the double-precision flags.
* **Denormals and special values:** the inputs and the result follow the
  module's 32-bit denormal mode, as for other 32-bit floating-point operations.
  The intermediate product is neither rounded nor flushed. With
  `-denorm preserve`, the operation is exactly IEEE 754 `fusedMultiplyAdd` for
  finite values. Infinities, NaNs and signed zeros follow the same D3D
  floating-point rules as other 32-bit arithmetic. An implementation may apply
  simplifications that are exact for all finite inputs, for example
  `fma(a, b, 0.0)` → `a * b` (which differs only in the sign of a zero result).
  The guarantee that matters is the single rounding of `a * b + c` for finite
  values.
* Constant folding must fold with a single rounding (for example, LLVM
  `APFloat::fusedMultiplyAdd`).

DXIL.rst changes the `Fma` description from "only defined in double
precision" to the semantics above.

#### SPIR-V

* `fma(float…)` lowers to `OpFmaKHR` (capability `FMAKHR`, extension
  `SPV_KHR_fma`). Matrices are lowered row by row.
* `GLSL.std.450 Fma` is not acceptable for the `float` overload, because Vulkan
  doesn't guarantee that it is fused.
* If `SPV_KHR_fma` isn't allowed for the compilation (`-fspv-extension`), the
  compiler reports an error rather than emitting a possibly unfused operation.
* Whether `fma(double…)` should also move to `OpFmaKHR` is tracked separately
  in
  [DirectXShaderCompiler#8330](https://github.com/microsoft/DirectXShaderCompiler/issues/8330).

### Diagnostic Changes

* For targets below the introducing shader model:
  `intrinsic fma potentially used by '<entry>' requires shader model 6.x or greater`.
  Previously this was `no matching function for call to 'fma'`.
* No other diagnostics are added or removed.

#### Validation Changes

* New rule: `Fma` with a non-`double` overload requires the introducing shader
  model. Overload legality on its own doesn't depend on the shader model, so
  this is checked explicitly.
* Validators that predate this feature reject the overload as an illegal
  overload of `Fma`.

### Runtime Additions

#### Runtime information

None. The operation needs no new shader feature flag.

#### Device Capability

* Recommended: **required** in the introducing shader model, with no new cap.
  * Fused single-precision multiply-add is native in current GPU
    architectures.
  * WARP can use the CPU's FMA instructions, or an exact software sequence.
* If an implementation can't provide it natively, an exact emulation is
  possible but expensive. The product of two `float`s is exact in `double`, but
  adding `c` in `double` and rounding to `float` rounds twice. A correct
  emulation needs round-to-odd for the intermediate, or integer arithmetic. If
  that cost isn't acceptable for some implementation, the alternative is an
  optional cap with a shader feature flag. See [Open questions](#open-questions).

## Testing

* **DXIL codegen:**
  * scalar, vector and matrix `float` overloads lower to `Fma` with the `f32`
    overload (and the vector overloads from SM 6.9);
  * `fma(double…)` and literal-only calls are unchanged;
  * no double-precision flags are set for the `float` overload;
  * a `precise` TwoProduct still produces one `Fma`.
* **Constant folding:** `fma(a, a, -(a * a))` with `a = 1 + 2^-12` folds to
  exactly `2^-24`.
* **Diagnostics:** an availability error below the introducing shader model,
  and an error for mixed `float`/`double` arguments.
* **Validation:** the `float` overload fails validation below the introducing
  shader model and passes at or above it.
* **SPIR-V:** `OpFmaKHR` with `FMAKHR` and `SPV_KHR_fma` for scalars, vectors
  and matrices (per row). `fma(double…)` is unchanged.
* **Execution** (HLK and WARP), with inputs where the fused and unfused results
  differ:
  * TwoProduct error terms for random and worst-case inputs, checked bit-exactly
    against a reference `fusedMultiplyAdd`;
  * intermediate overflow: `fma(FLT_MAX, 2.0, -FLT_MAX)` is `FLT_MAX` when
    fused, and `+inf` when unfused;
  * special values (infinities, NaNs, signed zeros), checked against the D3D
    floating-point rules for 32-bit arithmetic rather than strict IEEE 754;
  * denormal inputs and results under each `-denorm` mode, including a
    denormal intermediate product with a normal result:
    `fma(2^-70, 2^-70, 2^-120)` is `2^-120 + 2^-140` (`0x03800008`) in every
    mode, and `0x03800000` if the product is flushed.

## Alternatives considered

* **A new DXIL operation** instead of an `f32` overload of opcode 47. It would
  keep `Fma` double-only, but opcode 47 already means "fused multiply-add", and a
  new opcode needs new handling in every DXIL consumer. Widening the overload
  set reuses existing consumer code paths.
* **Guarantee that `mad` is fused.** This changes the meaning, and possibly the
  performance, of existing shaders. It also conflicts with `FMad`'s definition
  as unfused under `precise`.
* **Scoped math modes**
  ([0009](https://github.com/microsoft/hlsl-specs/blob/main/proposals/0009-math-modes.md)).
  Scoped strictness would limit how far `precise` propagates, which helps. But
  a fused, opaque `fma` is the minimal primitive for error-free transforms, and
  a much smaller change.
* **Leave it to vendor intrinsics.** Some platform-specific toolchains already
  provide a fused single-precision `fma` intrinsic, but portable code can't rely
  on one.

## Open questions

* **`half`:** add `fma(half…)` (lowering to an `f16` overload of `Fma`) when
  native 16-bit types are enabled? Native fused 16-bit multiply-add is common,
  but not universal.
* **Capability:** required in the shader model (recommended), or an optional
  cap with a shader feature flag? This depends on whether every implementation
  has native fused single-precision multiply-add, or accepts the cost of exact
  emulation.
* **Shader model:** which shader model introduces the overloads. The prototype
  gates them on the current preview shader model.

## Prototype

A prototype implementation is in a fork of DirectXShaderCompiler, commit
[`027bb1cf5`](https://github.com/JoeCitizen/DirectXShaderCompiler/commit/027bb1cf5)
on branch `user/jackell/fma32`. It covers:
* the HLSL overloads, gated on the current preview shader model;
* the `f32` overload of `Fma`;
* the validation rule;
* `OpFmaKHR` for SPIR-V (the prototype doesn't yet report an error when
  `-fspv-extension` excludes `SPV_KHR_fma`);
* the tests listed above, except execution tests.
