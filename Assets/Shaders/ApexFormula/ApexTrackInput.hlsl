// ApexFormula road layers (November 9 2026). Written offline: NEVER COMPILED until the lead installs it. Installed path: Assets/Shaders/Road/ApexTrackInput.hlsl
// Kerbs, Armco, concrete, tyre walls, foam blocks, posts. These GLB primitives have no tangents (no normalTexture in the GLB, so glTFast generates none),
// so the normal map is applied through a per-pixel cotangent frame and input.normalWS is rewritten before URP uses it.
#ifndef APEX_TRACK_INPUT_INCLUDED
#define APEX_TRACK_INPUT_INCLUDED

#define UNIVERSAL_LIT_INPUT_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.core/ShaderLibrary/CommonMaterial.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/SurfaceInput.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DBuffer.hlsl"
#include "Packages/com.unity.render-pipelines.core/ShaderLibrary/DebugMipmapStreamingMacros.hlsl"
#include "Packages/com.unity.render-pipelines.universal/Shaders/Utils/SurfaceType.hlsl"

CBUFFER_START(UnityPerMaterial)
float4 _BaseMap_ST;
float4 _BaseMap_TexelSize;
half4 _BaseColor;
half4 _EmissionColor;
float _BaseTileV;       // kerbs: 0.25 (one 8 m tile holding four worn stripe pairs); everything else 1
float _LapV;            // kerbs: 2 / L, reads the road's lap map at u = 0.5 for the corner's rubber
float _GrimeTile;       // metres per repeat of the shared grime map (3.7)
half _Cutoff;
half _Smoothness;       // multiplied by the mask A channel
half _Metallic;         // multiplied by the mask R channel
half _BumpScale;
half _DetailNormalMapScale;
half _GrimeAmount;      // 0.22 to 0.30
half _KerbRubber;       // 0 off the kerbs, 0.55 on them
UNITY_TEXTURE_STREAMING_DEBUG_VARS;
CBUFFER_END

TEXTURE2D(_MaskMap);    SAMPLER(sampler_MaskMap);       // R metallic, G occlusion, A smoothness, linear
TEXTURE2D(_GrimeMap);   SAMPLER(sampler_GrimeMap);      // R tone around 0.5, linear, shared by all circuits
TEXTURE2D(_RoadLap);    SAMPLER(sampler_RoadLap);

half3 ApexCotangentNormal(half3 N, float3 P, float2 uv, half3 tn)
{
    float3 dp1 = ddx(P), dp2 = ddy(P);
    float2 duv1 = ddx(uv), duv2 = ddy(uv);
    float3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float scale = sqrt(max(dot(T, T), dot(B, B)));
    if (scale < 1e-8) return N;
    return normalize(T * (tn.x / scale) + B * (tn.y / scale) + N * tn.z);
}

void ApexTrackSurface(float2 uv, float3 positionWS, inout float3 normalWS, out SurfaceData s)
{
    float2 baseUV = float2(uv.x, uv.y * _BaseTileV);
    half3 base = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, baseUV).rgb * _BaseColor.rgb;
    half4 mask = SAMPLE_TEXTURE2D(_MaskMap, sampler_MaskMap, baseUV);
    half3 tn = UnpackNormalScale(SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, baseUV), _BumpScale);
    half3 N = normalize(normalWS);
    // A flat vertical or horizontal projection is enough for a low-contrast repeat breaker.
    float2 gp = abs(N.y) > 0.7 ? positionWS.xz : (abs(N.x) > abs(N.z) ? float2(positionWS.z, positionWS.y) : float2(positionWS.x, positionWS.y));
    half grime = SAMPLE_TEXTURE2D(_GrimeMap, sampler_GrimeMap, gp / _GrimeTile).r;
    base *= lerp(1.0, grime * 2.0, _GrimeAmount);
#if defined(_APEX_KERB)
    half r = SAMPLE_TEXTURE2D_LOD(_RoadLap, sampler_RoadLap, float2(0.5, (1.0 - uv.y) * _LapV), 3.0).r;
    half rub = saturate(r * 1.8) * _KerbRubber * smoothstep(0.35, 0.65, grime + (1.0 - uv.x) * 0.25);
    base *= 1.0 - rub;
#endif
    normalWS = ApexCotangentNormal(N, positionWS, baseUV, tn);
    half trackWet = saturate((_Smoothness - 0.58) / 0.22);
    half grimeRough = lerp(0.86h, 1.12h, saturate(grime * 1.35h));
    half kerbPolish = 0.0h;
#if defined(_APEX_KERB)
    kerbPolish = saturate(r * 1.6h) * 0.08h;
#endif
    half maskSmooth = lerp(saturate(mask.a * grimeRough + kerbPolish), lerp(0.72, 0.96, mask.a), trackWet);
    s.albedo = saturate(base);
    s.alpha = 1.0;
    s.metallic = saturate(_Metallic * mask.r);
    s.specular = half3(0.0, 0.0, 0.0);
    s.smoothness = saturate(_Smoothness * maskSmooth);
    s.normalTS = half3(0.0, 0.0, 1.0);
    s.occlusion = mask.g * lerp(0.86h, 1.0h, grime);
    s.emission = half3(0.0, 0.0, 0.0);
    s.clearCoatMask = 0.0;
    s.clearCoatSmoothness = 0.0;
}

// Runs before InitializeInputData in LitPassFragment; without _NORMALMAP URP then uses input.normalWS, which now holds the perturbed normal.
#define InitializeStandardLitSurfaceData(uvIn, outData) ApexTrackSurface(uvIn, input.positionWS, input.normalWS, outData)

#endif
