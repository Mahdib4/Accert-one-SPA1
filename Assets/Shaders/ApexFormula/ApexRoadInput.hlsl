// ApexFormula road layers (November 9 2026; micro gloss, colour and contrast added December 2 2026, realism stage 2). Written offline: NEVER COMPILED until the lead installs it. Installed path: Assets/Shaders/Road/ApexRoadInput.hlsl
// Replaces URP 17.6.0 Shaders/LitInput.hlsl for ApexFormula/RoadSurface. The weather code writes _BaseColor, _Smoothness, _BumpScale and
// _DetailNormalMapScale by name, so those keep their URP names and meaning.
#ifndef APEX_ROAD_INPUT_INCLUDED
#define APEX_ROAD_INPUT_INCLUDED

// LitForwardPass.hlsl begins with #include "LitInput.hlsl". This guard makes that include a no-op, so the CBUFFER below is the only one.
#define UNIVERSAL_LIT_INPUT_INCLUDED

// ---- Realism stage 2, road (December 2 2026): TUNABLES of this file. The defaults of _MicroGloss, _MicroColor and _MicroContrast
// ---- are in ApexRoadSurface.shader (Properties) and per material in layers.json.
#define APEX_MICRO_GLOSS_FADE_START 55.0    // m: the micro gloss starts to fade here (the same range as the far smoothness reduction)
#define APEX_MICRO_GLOSS_FADE_END 220.0     // m: no micro gloss beyond this, so the road does not sparkle at the horizon
// ----

// ---- December 9 2026 (Sunset road bands, SourceData/RoadBands_dec09/NOTES.md): TUNABLES of the low-sun flattening.
// ---- The micro normal carries a slow tilt (about 2 degrees over 0.5 to 2 m) that repeats with its 2 m tile. Under the
// ---- 5.8 degree Sunset sun that tilt swung the sunlit road by about 30 % and drew bands across the sun's direction (at Day,
// ---- 38 degrees or more, about 4 %, unseen). Under a low sun the micro normal's 25 cm average is taken out, so the stones
// ---- keep their relief and the slow tilt goes. Above APEX_LOWSUN_FLAT_NONE nothing is sampled or changed.
#define APEX_LOWSUN_FLAT_FULL 0.17          // sun height (sine) at or below which the slow tilt is fully out: about 10 degrees
#define APEX_LOWSUN_FLAT_NONE 0.34          // sun height (sine) at or above which the road draws as before: about 20 degrees
#define APEX_LOWSUN_FLAT_TEXELS 3.0         // the slow part is the mip 2^3 = 8 texels across: 25 cm of the 2 m tile
// ----

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.core/ShaderLibrary/CommonMaterial.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/SurfaceInput.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DBuffer.hlsl"
#include "Packages/com.unity.render-pipelines.core/ShaderLibrary/DebugMipmapStreamingMacros.hlsl"
#include "Packages/com.unity.render-pipelines.universal/Shaders/Utils/SurfaceType.hlsl"

// The same layout in every pass (ForwardLit, DepthOnly, DepthNormals), so the SRP Batcher can batch them.
CBUFFER_START(UnityPerMaterial)
float4 _BaseMap_ST;
float4 _BaseMap_TexelSize;
half4 _BaseColor;
half4 _EmissionColor;
half4 _DustColor;           // linear RGB, set with SetVector so Unity does not gamma-convert it
float _LapV;                // lap fraction per unit of (1 - uv.y): 8 / L on the racing surface
float _MicroTile;           // metres per micro repeat (2.0)
float _MicroTile2;          // metres per coarse repeat (7.34), HQ only
float _MidTile;             // metres per mid repeat (6.0), HQ only
half _Cutoff;
half _Smoothness;
half _Metallic;
half _BumpScale;            // kept for the weather code; the base normal is no longer sampled
half _DetailNormalMapScale; // micro normal strength: 0.85 dry; the wet copy multiplies it by 0.45
half _RoadGain;             // per-circuit albedo calibration against the captured "now" road
half _RubberDark;           // 0.57
half _DustAmount;           // 0.62
half _MarbleDark;           // 0.55
half _PatchDark;            // 0.14
half _SeamDark;             // 0.45: seams are 0.20 to 0.65 dark, broken up by the mid layer
half _MidAlbedo;            // 0.32
half _PaintWear;            // 0.40
half _MicroGloss;           // 0.20: smoothness from the micro alpha (gloss ratio around 0.5), dry only (realism stage 2)
half _MicroColor;           // 1.0: 0 = only the stones' brightness, 1 = their full colour (realism stage 2)
half _MicroContrast;        // 1.0: scales the micro colour ratio around 0.5 (realism stage 2)
float4 _RoadMicroN_TexelSize;   // set by Unity: z = the micro normal's width, for the low-sun flattening (December 9 2026)
UNITY_TEXTURE_STREAMING_DEBUG_VARS;
CBUFFER_END

// December 9 2026: 1 switches the low-sun flattening off (F1LowSunRoad.Enabled = false); a global, 0 unless set.
float _ApexRoadLowSunOff;

TEXTURE2D(_RoadMicro);    SAMPLER(sampler_RoadMicro);     // RGB colour ratio around 0.5, A gloss ratio around 0.5, linear
TEXTURE2D(_RoadMicroN);   SAMPLER(sampler_RoadMicroN);    // tangent normal, imported as NormalMap
TEXTURE2D(_RoadMid);      SAMPLER(sampler_RoadMid);       // R albedo mottling, G gloss and wear noise, linear, HQ only
TEXTURE2D(_RoadLap);      SAMPLER(sampler_RoadLap);       // R rubber, G off-line (0.5 clean, down dust, up marbles), B tone, A patch distance

void ApexRoadSurface(float2 uv, float3 positionWS, half3 normalWS, half4 tangentWS, out SurfaceData s)
{
    half3 baseTex = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, uv).rgb;
    half baseLum = dot(baseTex, half3(0.2126, 0.7152, 0.0722));
    half paint = smoothstep(0.18, 0.34, baseLum);
    half k = 1.0 - paint;

    float dist = distance(positionWS, GetCameraPositionWS());
    float2 xz = positionWS.xz;
    float2 uv1 = xz / _MicroTile;
    half4 micro1 = SAMPLE_TEXTURE2D(_RoadMicro, sampler_RoadMicro, uv1);
    half3 n1 = UnpackNormalScale(SAMPLE_TEXTURE2D(_RoadMicroN, sampler_RoadMicroN, uv1), 1.0);

#if defined(_APEX_HQ)
    const float c = 0.8309, sn = 0.5564;    // 33.8 degrees
    float2 uv2 = float2(c * xz.x - sn * xz.y, sn * xz.x + c * xz.y) / _MicroTile2 + float2(0.37, 0.71);
    half4 micro2 = SAMPLE_TEXTURE2D(_RoadMicro, sampler_RoadMicro, uv2);
    half3 n2 = UnpackNormalScale(SAMPLE_TEXTURE2D(_RoadMicroN, sampler_RoadMicroN, uv2), 1.0);
    half w2 = smoothstep(6.0, 34.0, dist);
    half4 microRaw = lerp(micro1, micro2, 0.55 * w2);
    half2 mid = SAMPLE_TEXTURE2D(_RoadMid, sampler_RoadMid, xz / _MidTile).rg;
#else
    half w2 = 0.0;
    half4 microRaw = micro1;
    half3 n2 = half3(0.0, 0.0, 1.0);
    half2 mid = half2(0.5, 0.5);
#endif

    // December 9 2026 (Sunset road bands): under a low sun the micro normal's slow tilt is taken out (TUNABLES above).
    // The sun height is the main light's direction; Day suns (38 degrees or more) skip this block, so Day draws as before.
    half lowSun = (1.0h - (half)smoothstep(APEX_LOWSUN_FLAT_FULL, APEX_LOWSUN_FLAT_NONE, _MainLightPosition.y))
                * (1.0h - (half)saturate(_ApexRoadLowSunOff));
    UNITY_BRANCH
    if (lowSun > 0.001h)
    {
        float slowMip = max(log2(max(_RoadMicroN_TexelSize.z, 1.0)) - APEX_LOWSUN_FLAT_TEXELS, 0.0);
        n1.xy -= UnpackNormalScale(SAMPLE_TEXTURE2D_LOD(_RoadMicroN, sampler_RoadMicroN, uv1, slowMip), 1.0).xy * lowSun;
#if defined(_APEX_HQ)
        n2.xy -= UnpackNormalScale(SAMPLE_TEXTURE2D_LOD(_RoadMicroN, sampler_RoadMicroN, uv2, slowMip), 1.0).xy * lowSun;
#endif
    }
    // Realism stage 2: stone colour (0 grey .. 1 full) and contrast around 0.5; alpha is the gloss ratio (0.5 = none).
    half3 micro = lerp(dot(microRaw.rgb, half3(0.2126, 0.7152, 0.0722)).xxx, microRaw.rgb, _MicroColor);
    micro = max(0.5 + (micro - 0.5) * _MicroContrast, 0.0);
    half microLum = dot(micro, half3(0.2126, 0.7152, 0.0722));

#if defined(_APEX_LAP)
    half4 lap = SAMPLE_TEXTURE2D(_RoadLap, sampler_RoadLap, float2(uv.x, (1.0 - uv.y) * _LapV));
#else
    half4 lap = half4(0.0, 0.5, 0.5, 1.0);
#endif
    half rubber = lap.r;
    half offLine = (lap.g - 0.5) * 2.0;
    half dust = saturate(-offLine);
    half marble = saturate(offLine);
    half tone = clamp(lap.b * 2.0, 0.2, 1.8);
    half dark = saturate(0.5 - lap.b) * 2.0;
    half inside = 1.0 - smoothstep(0.494, 0.506, lap.a);
    half seam = 1.0 - smoothstep(0.0, 0.022, abs(lap.a - 0.5 + (mid.r - 0.5) * 0.018));

    // Rubber fills the aggregate: the contrast of the stones falls on the line.
    half3 microFilled = lerp(micro, half3(0.5, 0.5, 0.5), rubber * 0.35);
    half3 albedo = baseTex * _BaseColor.rgb * microFilled * 2.0 * _RoadGain;
    albedo *= 1.0 + (mid.r - 0.5) * 2.0 * _MidAlbedo;
    half wear = smoothstep(0.42, 0.70, mid.g + (1.0 - microLum) * 0.55 - 0.1) * _PaintWear + 0.10;
    albedo *= 1.0 - paint * wear * 0.55;
    albedo *= lerp(1.0, tone, k);
    // Realism stage 1 (lead, December 2 2026): the rubbered line also darkens the paint it crosses (start line, grid boxes,
    // edge lines), at 70 % of its strength on asphalt. Before, paint under the racing line stayed clean white.
    albedo *= 1.0 - lerp(0.7, 1.0, k) * rubber * _RubberDark;
    // _BaseColor carries the weather darkening, so wet dust darkens with the road instead of glowing at the edges.
    albedo = lerp(albedo, _DustColor.rgb * _BaseColor.rgb, k * dust * _DustAmount);
    albedo *= 1.0 - k * marble * _MarbleDark * (microLum > 0.52 ? 1.0 : 0.25);
    albedo *= 1.0 - k * inside * _PatchDark;
    albedo *= 1.0 - k * seam * (0.20 + _SeamDark * saturate((mid.g - 0.36) * 3.0));

    // Gloss moves while dry; when wet (_Smoothness raised by F1WeatherManager), the water film darkens porous
    // aggregate slightly and adds continuous wet racing-line and patch-film sheen without periodic tile spots.
    half dry = saturate(1.0 - (_Smoothness - 0.25) / 0.3);
    half wet = 1.0 - dry;
    half waterFilm = wet * saturate(0.45 * rubber + 0.30 * inside + 0.25 * dark + (mid.g - 0.5) * 0.18 + (microLum - 0.5) * 0.12);
    albedo *= 1.0 - wet * (0.08 + 0.08 * waterFilm);
    half delta = 0.14 * rubber + 0.06 * dark + 0.05 * seam - 0.06 * dust - 0.04 * marble + (mid.g - 0.5) * 0.11
               + (microRaw.a - 0.5) * _MicroGloss * (1.0 - smoothstep(APEX_MICRO_GLOSS_FADE_START, APEX_MICRO_GLOSS_FADE_END, dist));
    half drySmooth = clamp(_Smoothness + delta, 0.10, 0.95) * (1.0 - 0.22 * smoothstep(55.0, 220.0, dist));
    half wetSmooth = clamp(_Smoothness + 0.10 * waterFilm - 0.04 * dust, 0.72, 0.94);
    half smoothness = lerp(drySmooth, wetSmooth, wet);

    // Aggregate normal in world XZ, moved to tangent space; rubber, patch fill, and water film flatten it.
    half fill = saturate(1.0 - 0.55 * rubber - 0.30 * inside) * lerp(1.0, lerp(0.48, 0.22, waterFilm), wet);
    half strength = _DetailNormalMapScale * fill;
#if !defined(_APEX_HQ)
    strength *= 1.0 - 0.6 * smoothstep(25.0, 90.0, dist);              // the phone tier has no coarse sample to take over in the distance
#endif
    float2 w = n1.xy * strength * (1.0 - 0.4 * w2) + n2.xy * strength * 0.53 * w2;
    float3 perturb = float3(w.x, 0.0, w.y);
    float3 T = tangentWS.xyz;
    float3 B = cross(normalWS, T) * tangentWS.w;
    half3 normalTS = normalize(half3(dot(perturb, T), dot(perturb, B), 1.0));

    s.albedo = saturate(albedo);
    s.alpha = 1.0;
    s.metallic = _Metallic;
    s.specular = half3(0.0, 0.0, 0.0);
    s.smoothness = smoothness;
    s.normalTS = normalTS;
    s.occlusion = lerp(0.84h, 1.0h, saturate(microLum * 1.15h));
    s.emission = half3(0.0, 0.0, 0.0);
    s.clearCoatMask = 0.0;
    s.clearCoatSmoothness = 0.0;
}

// LitPassFragment calls InitializeStandardLitSurfaceData(input.uv, surfaceData) with its Varyings parameter in scope as "input".
#define InitializeStandardLitSurfaceData(uvIn, outData) ApexRoadSurface(uvIn, input.positionWS, input.normalWS, input.tangentWS, outData)

#endif
