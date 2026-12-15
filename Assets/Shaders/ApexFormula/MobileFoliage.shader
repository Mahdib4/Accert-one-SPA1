Shader "ApexFormula/MobileFoliage"
{
    // Alpha-tested foliage cards for the circuit trees and shrubs.
    // Upgrades: height/AO-weighted wind, preserved spherical crown normals for sunlit vs shaded volume,
    // world-space per-tree hue/value variety, distance-faded leaf micro-relief, waxy cuticle specular,
    // sunset/night canopy illumination, snow tip accumulation, and DepthNormals for Desktop SSAO.
    Properties
    {
        _BaseMap ("Albedo", 2D) = "white" {}
        _BaseColor ("Color", Color) = (1,1,1,1)
        _Cutoff ("Alpha cutoff", Range(0,1)) = 0.34
        _UpBlend ("Canopy normal blend toward up", Range(0,1)) = 0.55
        _Translucency ("Back-light through leaves", Range(0,1)) = 0.3
        // 1 = multiply albedo by mesh vertex color (per-tree tint and baked canopy AO on in-house circuits).
        _VertexColorTint ("Vertex colour tint", Range(0,1)) = 0
        // 1 = flip back-face normal toward viewer (legacy cards); 0 = keep authored spherical crown normals.
        _BackFaceNormalFlip ("Flip normal on back faces", Range(0,1)) = 1
        // December 3 2026 (trees realism, Monza first): 1 = the light inside a crown is leaf-filtered (green, warm) instead
        // of sky blue, and inner leaves are no longer tinted blue (the shaded leaves read teal). 0 = the look before.
        _CanopyFill ("Leaf-filtered canopy fill", Range(0,1)) = 0
        _EmissionMap ("Emission", 2D) = "white" {}
        [HDR] _EmissionColor ("Emission color", Color) = (0,0,0,1)
        [HideInInspector] _BumpMap ("Unused normal (compatibility)", 2D) = "bump" {}
        [HideInInspector] _BumpScale ("Unused normal scale", Float) = 0
        [HideInInspector] _Smoothness ("Smoothness", Range(0,1)) = 0
        [HideInInspector] _Metallic ("Metallic", Range(0,1)) = 0
        [HideInInspector] _Surface ("Surface", Float) = 0
        [HideInInspector] _AlphaClip ("Alpha clip", Float) = 1
        [HideInInspector] _ZWrite ("ZWrite", Float) = 1
        [HideInInspector] _AlphaToMask ("Alpha to coverage", Float) = 0
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 0
    }
    SubShader
    {
        Tags { "RenderType"="TransparentCutout" "Queue"="AlphaTest" "RenderPipeline"="UniversalPipeline" }
        Cull [_Cull]
        HLSLINCLUDE
        #ifndef _ALPHATEST_ON
            #define _ALPHATEST_ON 1
        #endif
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
        TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
        TEXTURE2D(_EmissionMap); SAMPLER(sampler_EmissionMap);
        // Globals kept outside UnityPerMaterial so SRP Batcher state remains intact.
        float _ApexFoliageWind;
        float _ApexFoliageWetness;
        float _ApexFoliageSnow;
        float _ApexFoliageNight;
        float4 _ApexWindDirection;
        // December 8 2026 (circuit look, owner: trees "really cartoonish and on sunset it even gets worse"). Set by
        // F1CircuitLook per circuit and weather: x = 0 the look before, 1 the new light (leaves glow only where the sun is
        // behind them, shade lit by the sky instead of by the sun's colour, no added orange); y = light through leaves;
        // z = sky fill in shade; w = how much cooler the shade is than the sun side. Outside UnityPerMaterial (globals).
        float4 _ApexFoliageLook;
        // December 8 2026 (circuit look, second round): x = how strongly a crown card seen edge-on thins out (0 off). Set by
        // F1CircuitLook with _ApexFoliageLook. Outside UnityPerMaterial (a global).
        float4 _ApexFoliageLook2;
        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST, _EmissionMap_ST, _BumpMap_ST;
            half4 _BaseColor, _EmissionColor;
            half _Cutoff, _UpBlend, _Translucency, _VertexColorTint, _BackFaceNormalFlip, _CanopyFill, _BumpScale, _Smoothness, _Metallic, _Surface, _AlphaClip, _ZWrite, _AlphaToMask;
        CBUFFER_END
        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 uv0 : TEXCOORD0;
            half4 color : COLOR;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };
        half4 SampleBase(float2 uv)
        {
            return SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, TRANSFORM_TEX(uv, _BaseMap)) * _BaseColor;
        }
        half ComputeSwayWeight(half4 vertexColor)
        {
            half luma = dot(vertexColor.rgb, half3(0.299h, 0.587h, 0.114h));
            return lerp(0.65h, smoothstep(0.22h, 0.88h, luma), _VertexColorTint);
        }
        float FoliageHash21(float2 p)
        {
            p = frac(p * float2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return frac(p.x * p.y);
        }
        float FoliageNoise2D(float2 p)
        {
            float2 i = floor(p);
            float2 f = frac(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = FoliageHash21(i);
            float b = FoliageHash21(i + float2(1.0, 0.0));
            float c = FoliageHash21(i + float2(0.0, 1.0));
            float d = FoliageHash21(i + float2(1.0, 1.0));
            return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
        }
        // December 8 2026 (circuit look): a crown card seen edge-on drew a hard line of leaves across the sky (the
        // "needles" beside the Silverstone crowns). The card's own plane, from the screen derivatives of its position (so
        // the up-leaned vertex normals some circuits carry do not matter), raises the cut-out as the card turns edge-on:
        // its leaves thin out and vanish instead. The colour pass and both depth passes use it, so they agree; the shadow
        // pass does not (the sun sees the card from another side).
        half EdgeOnCutoff(float3 positionWS, half cutoff)
        {
            float3 faceN = cross(ddy(positionWS), ddx(positionWS));
            float len2 = max(dot(faceN, faceN), 1e-20);
            float3 toCamera = GetCameraPositionWS() - positionWS;
            float facing = abs(dot(faceN, toCamera)) * rsqrt(len2 * max(dot(toCamera, toCamera), 1e-8));
            half edgeOn = saturate((half)_ApexFoliageLook2.x) * (1.0h - (half)smoothstep(0.10, 0.38, facing));
            return lerp(cutoff, 1.0h, edgeOn);
        }
        // Coherent traveling gust wave plus light outer-crown tip flutter, weighted by canopy depth.
        float3 FoliageWind(float3 positionWS, half weight)
        {
            float strength = _ApexFoliageWind;
            if (strength <= 0.0) return float3(0, 0, 0);
            float t = _Time.y;
            float2 dir = _ApexWindDirection.xz;
            if (dot(dir, dir) < 1e-4) dir = float2(0.8, 0.6);
            float2 perp = float2(-dir.y, dir.x);
            float speed = _ApexWindDirection.w > 0.0 ? _ApexWindDirection.w : 1.0;
            float gust = 0.45 + 0.55 * sin(dot(positionWS.xz, dir) * 0.032 - t * 0.52 * speed);
            float sway = sin(dot(positionWS.xz, float2(0.11, 0.08)) + t * 1.35 * speed) * gust;
            float flutter = sin(positionWS.x * 2.1 + positionWS.z * 1.7 + positionWS.y * 1.4 + t * 3.8 * speed);
            float3 lateral = float3(dir.x, 0.0, dir.y) * ((0.030 * gust + 0.065 * sway) + 0.012 * flutter)
                           + float3(perp.x, 0.0, perp.y) * (0.016 * cos(t * 1.15 * speed + positionWS.z * 0.14) + 0.008 * flutter);
            float lift = (0.012 * sway + 0.006 * flutter);
            return strength * (float)weight * (lateral + float3(0.0, lift, 0.0));
        }
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            ZWrite On
            AlphaToMask [_AlphaToMask]
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #pragma multi_compile_fog
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #pragma multi_compile_fragment _ _LIGHT_LAYERS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 fogAndVertexLight : TEXCOORD3;
                float4 shadowCoord : TEXCOORD4;
                half3 vColor : TEXCOORD5;
                half3 speciesTint : TEXCOORD6;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                half swayWeight = ComputeSwayWeight(input.color);
                positionWS += FoliageWind(positionWS, swayWeight);
                float4 positionCS = TransformWorldToHClip(positionWS);
                half3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                half upAmount = _BackFaceNormalFlip < 0.5h ? _UpBlend * 0.28h : _UpBlend;
                half3 canopy = normalize(lerp(normalWS, half3(0, 1, 0), upAmount));
                output.positionCS = positionCS;
                output.positionWS = positionWS;
                output.normalWS = normalWS;
                output.uv = input.uv0;
                output.vColor = input.color.rgb;
                // December 9 2026 (owner: "tree leaves are still inconsistent"): with the look on, the tint changes over
                // tens of metres instead of every 9 m, so one crown has one colour (its cards were a patchwork); the
                // per-tree difference now comes from the crown colours of the model patch (crowns_dec09.py).
                half lookV = saturate((half)_ApexFoliageLook.x);
                half treeN1 = (half)FoliageNoise2D(positionWS.xz * lerp(0.11, 0.02, lookV));
                half treeN2 = (half)FoliageNoise2D(positionWS.xz * lerp(0.045, 0.015, lookV) + float2(7.3, 13.1));
                half hueShift = (treeN1 - 0.5h) * lerp(0.14h, 0.05h, lookV);
                half valShift = 1.0h + (treeN2 - 0.5h) * lerp(0.20h, 0.08h, lookV);
                output.speciesTint = half3(1.0h + hueShift * 0.9h, 1.0h - hueShift * 0.25h, 1.0h - hueShift * 1.1h) * valShift;
                output.fogAndVertexLight = half4(ComputeFogFactor(positionCS.z), VertexLighting(positionWS, canopy));
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    output.shadowCoord = ComputeScreenPos(positionCS);
                #else
                    output.shadowCoord = float4(0, 0, 0, 0);
                #endif
                return output;
            }
            half4 Frag(Varyings input, FRONT_FACE_TYPE face : FRONT_FACE_SEMANTIC) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                half4 albedo = SampleBase(input.uv);
                half alpha = 1.0h;
                half cutoff = EdgeOnCutoff(input.positionWS, _Cutoff);   // December 8 2026: _Cutoff itself while the look is off
                if (_AlphaToMask > 0.5h)
                {
                    // Phone path (December 6 2026): the cut-out edge becomes MSAA coverage, one pixel wide at any
                    // distance, so leaf edges stop flickering between drawn and not drawn from frame to frame.
                    alpha = saturate((albedo.a - cutoff) / max(fwidth(albedo.a), 0.0001h) + 0.5h);
                    clip(alpha - 0.01h);
                }
                else clip(albedo.a - cutoff);

                half albedoLuma = dot(albedo.rgb, half3(0.2126h, 0.7152h, 0.0722h));
                half vLuma = dot(input.vColor, half3(0.299h, 0.587h, 0.114h));
                half canopyAo = lerp(1.0h, saturate(pow(max(vLuma, 0.001h), 0.92h)), _VertexColorTint);
                half3 vTint = lerp(half3(1, 1, 1), saturate(input.vColor * 1.04h + 0.02h), _VertexColorTint);
                albedo.rgb *= vTint;

                // World-space per-tree species variation computed in vertex shader so adjacent trees avoid flat olive uniformity.
                float dist = distance(input.positionWS, GetCameraPositionWS());
                albedo.rgb *= input.speciesTint;

                // Subtle sunlit outer-leaf warmth and deeper interior pocket saturation.
                half tipWarmth = smoothstep(0.55h, 0.96h, canopyAo);
                half3 innerTint = lerp(half3(0.92h, 0.98h, 1.02h), half3(0.97h, 1.0h, 0.90h), _CanopyFill);
                half lookAmt = saturate((half)_ApexFoliageLook.x);
                // New look: no yellowing of the outer leaves (under a low warm sun it added to the orange cast).
                half3 tipOld = lerp(innerTint, half3(1.05h, 1.03h, 0.88h), tipWarmth);
                half3 tipNew = lerp(half3(0.97h, 0.99h, 0.98h), half3(1.02h, 1.02h, 0.97h), tipWarmth);
                albedo.rgb *= lerp(tipOld, tipNew, lookAmt);

                half3 normal = normalize(input.normalWS);
                normal = IS_FRONT_VFACE(face, normal, lerp(normal, -normal, _BackFaceNormalFlip));
                half yFloor = _BackFaceNormalFlip < 0.5h ? 0.06h : 0.12h;
                if (_BackFaceNormalFlip < 0.5h && normal.y < yFloor) normal = normalize(half3(normal.x, yFloor, normal.z));
                half upBlendFrag = _BackFaceNormalFlip < 0.5h ? _UpBlend * 0.28h : _UpBlend * 0.72h;
                half3 canopy = normalize(lerp(normal, half3(0, 1, 0), upBlendFrag));

                // Distance-faded leaf-facet micro-normal relief without introducing far aliasing.
                half leafGradX = ddx(albedoLuma);
                half leafGradY = ddy(albedoLuma);
                half microFade = (1.0h - (half)smoothstep(18.0, 65.0, dist));
                if (microFade > 0.01h)
                {
                    half3 camRight = UNITY_MATRIX_V[0].xyz;
                    half3 camUp = UNITY_MATRIX_V[1].xyz;
                    half leafWaveX = (half)sin(input.positionWS.x * 3.7 + input.positionWS.z * 2.9);
                    half leafWaveZ = (half)cos(input.positionWS.z * 3.3 - input.positionWS.y * 2.4);
                    half3 microN = camRight * (-leafGradX * 3.2h + leafWaveX * 0.12h) + camUp * (-leafGradY * 3.2h + leafWaveZ * 0.12h);
                    canopy = normalize(canopy + microN * (0.28h * microFade));
                }

                half wetness = saturate((half)_ApexFoliageWetness);
                if (wetness > 0.001h)
                {
                    half luma = dot(albedo.rgb, half3(0.2126h, 0.7152h, 0.0722h));
                    half3 sat = lerp(half3(luma, luma, luma), albedo.rgb, 1.15h);
                    albedo.rgb = lerp(albedo.rgb, sat * 0.74h, wetness);
                }

                // Snow dusting on upward-facing outer crown tips when Snow is selected.
                half snowFrac = saturate((half)_ApexFoliageSnow);
                half snowMask = 0.0h;
                if (snowFrac > 0.001h)
                {
                    half patchSnow = 0.78h + 0.32h * (half)FoliageNoise2D(input.positionWS.xz * 0.28 + float2(3.1, 5.7));
                    snowMask = saturate(snowFrac * patchSnow * smoothstep(0.50h, 0.88h, canopy.y) * smoothstep(0.45h, 0.88h, canopyAo)) * 0.74h;
                    albedo.rgb = lerp(albedo.rgb, half3(0.84h, 0.88h, 0.94h), snowMask);
                }

                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(input.positionWS);
                #endif

                half leafShine = saturate(albedoLuma * 1.55h) * lerp(0.55h, 1.0h, canopyAo);
                half cuticleSmooth = lerp(lerp(0.10h, 0.28h, leafShine), lerp(0.30h, 0.62h, leafShine), wetness);
                cuticleSmooth = lerp(cuticleSmooth, 0.34h, snowMask);

                SurfaceData surface = (SurfaceData)0;
                surface.albedo = albedo.rgb;
                surface.alpha = alpha;
                surface.metallic = 0;
                surface.smoothness = saturate(cuticleSmooth);
                surface.occlusion = lerp(0.50h + 0.12h * _CanopyFill, 1.0h, canopyAo);
                surface.normalTS = half3(0, 0, 1);
                surface.emission = SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, TRANSFORM_TEX(input.uv, _EmissionMap)).rgb * _EmissionColor.rgb;

                InputData lighting = (InputData)0;
                lighting.positionWS = input.positionWS;
                lighting.normalWS = canopy;
                lighting.viewDirectionWS = GetWorldSpaceNormalizeViewDir(input.positionWS);
                lighting.shadowCoord = shadowCoord;
                lighting.fogCoord = input.fogAndVertexLight.x;
                lighting.vertexLighting = input.fogAndVertexLight.yzw;
                // Leaf-filtered fill (_CanopyFill): the sky light that reaches a leaf inside a crown has passed through and
                // between other leaves; same brightness, green-warm instead of blue (more so deeper in the crown).
                half3 leafFilter = half3(1.0h, 1.05h, 0.80h);
                half3 skyFill = SampleSH(canopy);
                lighting.bakedGI = lerp(skyFill, dot(skyFill, half3(0.2126h, 0.7152h, 0.0722h)) * leafFilter,
                                        _CanopyFill * (1.0h - 0.45h * canopyAo) * (1.0h - 0.6h * lookAmt));
                // New look: the sky that lights the shade is bluer than the sun (cool shade, warm sun side).
                lighting.bakedGI *= lerp(half3(1, 1, 1), half3(0.90h, 0.97h, 1.12h), lookAmt * saturate((half)_ApexFoliageLook.w));
                lighting.shadowMask = half4(1, 1, 1, 1);
                lighting.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(input.positionCS);
                #if defined(_SCREEN_SPACE_OCCLUSION)
                    AmbientOcclusionFactor ao = GetScreenSpaceAmbientOcclusion(lighting.normalizedScreenSpaceUV);
                    surface.occlusion = min(surface.occlusion, ao.indirectAmbientOcclusion);
                #endif

                half4 color = UniversalFragmentPBR(lighting, surface);
                Light sun = GetMainLight();
                half sunShadow = dist < 165.0 ? MainLightRealtimeShadow(shadowCoord) : 1.0h;

                half nightMix = saturate((half)_ApexFoliageNight);
                half dayWeight = 1.0h - nightMix;
                half backLit = pow(saturate(dot(-lighting.viewDirectionWS, sun.direction)), 2.4h);
                half wrapSun = saturate((dot(normal, sun.direction) + 0.45h) / 1.45h) * 0.26h;
                half sunsetFactor = 1.0h - smoothstep(0.08h, 0.34h, sun.direction.y);
                half3 sssTint = albedo.rgb * lerp(half3(1.16h, 1.32h, 0.60h), half3(1.42h, 1.05h, 0.45h), sunsetFactor * 0.65h);
                half sssShadow = lerp(0.28h, 1.0h, sunShadow);
                half sssMask = (backLit * _Translucency * (1.15h + 0.45h * sunsetFactor) + wrapSun * _Translucency * 0.68h) * lerp(0.45h, 1.0h, canopyAo) * sssShadow * dayWeight;
                // Canopy-transmitted dappled light and soft sky bounce eliminate harsh black self-shadow cards.
                // With _CanopyFill, shaded leaves pass on more of it (thin leaves in sun-lit crowns rarely read black).
                half3 addOld = sssTint * sun.color * sssMask
                             + albedo.rgb * sun.color * (1.0h - sunShadow) * ((0.18h + 0.10h * _CanopyFill) * dayWeight)
                               * lerp(0.42h + 0.18h * _CanopyFill, 1.0h, canopyAo);
                half3 addNew = half3(0, 0, 0);
                UNITY_BRANCH
                if (lookAmt > 0.001h)
                {
                    // December 8 2026 (circuit look): light passes through a leaf only when the sun is behind it (the card
                    // faces away from the sun), more so when looking toward the sun; what comes through is yellow-green.
                    // The old term lit every leaf in view with the same orange glow whenever the camera faced the sun.
                    half behind = saturate(-dot(normal, sun.direction));
                    half through = behind * (0.35h + 0.65h * backLit) * _Translucency * 2.0h * (half)_ApexFoliageLook.y
                                 * lerp(0.5h, 1.0h, canopyAo) * sunShadow * dayWeight;
                    addNew = albedo.rgb * half3(0.78h, 1.12h, 0.42h) * sun.color * through;
                    // Leaves in the crown's own shade are lit by the sky (and a little sun through the leaves above),
                    // not by a share of the sun's full colour, so shade stays darker and cooler than the sun side.
                    half3 skyUp = SampleSH(half3(0.0h, 1.0h, 0.0h)) * lerp(half3(1, 1, 1), half3(0.90h, 0.97h, 1.12h), saturate((half)_ApexFoliageLook.w));
                    half sunLuma = dot(sun.color, half3(0.2126h, 0.7152h, 0.0722h));
                    half3 sunSoft = lerp(half3(sunLuma, sunLuma, sunLuma), sun.color, 0.4h);
                    half shadeAmt = (1.0h - sunShadow) * lerp(0.60h, 1.0h, canopyAo) * dayWeight;
                    addNew += albedo.rgb * shadeAmt * (skyUp * (0.35h * (half)_ApexFoliageLook.z) + sunSoft * (0.10h * (1.0h - 0.6h * sunsetFactor)));
                }
                color.rgb += lerp(addOld, addNew, lookAmt);
                half3 upFillSH = SampleSH(half3(0.0h, 1.0h, 0.0h));
                upFillSH = lerp(upFillSH, dot(upFillSH, half3(0.2126h, 0.7152h, 0.0722h)) * leafFilter, _CanopyFill * 0.6h);
                color.rgb += albedo.rgb * upFillSH * (0.12h * dayWeight);

                // At Night / Singapore twilight, separate outer canopy silhouettes with soft city/floodlight bounce.
                if (nightMix > 0.01h)
                {
                    half nDotV = saturate(dot(canopy, lighting.viewDirectionWS));
                    half skyRim = pow(1.0h - nDotV, 2.2h) * smoothstep(-0.15h, 0.65h, normal.y);
                    half upFill = smoothstep(0.05h, 0.85h, 0.52h - normal.y * 0.48h) * lerp(0.55h, 1.0h, canopyAo);
                    half3 nightGlow = albedo.rgb * (half3(0.11h, 0.13h, 0.17h) * skyRim + half3(0.09h, 0.085h, 0.075h) * upFill);
                    color.rgb += nightGlow * nightMix * (1.0h - 0.55h * (half)smoothstep(180.0, 600.0, dist));
                }

                color.rgb = MixFog(color.rgb, lighting.fogCoord);
                return half4(color.rgb, alpha);
            }
            ENDHLSL
        }
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode"="ShadowCaster" }
            ZWrite On
            ZTest LEqual
            ColorMask 0
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex ShadowVert
            #pragma fragment DepthFrag
            #pragma multi_compile_instancing
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            float3 _LightDirection;
            float3 _LightPosition;
            struct DepthVaryings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            DepthVaryings ShadowVert(Attributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                float3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                float3 direction = _LightDirection;
                #if defined(_CASTING_PUNCTUAL_LIGHT_SHADOW)
                    direction = normalize(_LightPosition - positionWS);
                #endif
                if (dot(normalWS, direction) < 0.0) normalWS = -normalWS;
                output.positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, direction));
                output.positionCS = ApplyShadowClamping(output.positionCS);
                output.uv = input.uv0;
                return output;
            }
            half4 DepthFrag(DepthVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                clip(SampleBase(input.uv).a - _Cutoff);
                return 0;
            }
            ENDHLSL
        }
        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode"="DepthOnly" }
            ZWrite On
            ColorMask R
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex DepthVert
            #pragma fragment DepthFrag
            #pragma multi_compile_instancing
            struct DepthVaryings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            DepthVaryings DepthVert(Attributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                positionWS += FoliageWind(positionWS, ComputeSwayWeight(input.color));
                output.positionCS = TransformWorldToHClip(positionWS);
                output.uv = input.uv0;
                output.positionWS = positionWS;
                return output;
            }
            half4 DepthFrag(DepthVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                clip(SampleBase(input.uv).a - EdgeOnCutoff(input.positionWS, _Cutoff));
                return input.positionCS.z;
            }
            ENDHLSL
        }
        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode"="DepthNormals" }
            ZWrite On
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex NormVert
            #pragma fragment NormFrag
            #pragma multi_compile_instancing
            struct NormVaryings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                half3 normalWS : TEXCOORD1;
                float3 positionWS : TEXCOORD2;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            NormVaryings NormVert(Attributes input)
            {
                NormVaryings output = (NormVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                positionWS += FoliageWind(positionWS, ComputeSwayWeight(input.color));
                output.positionCS = TransformWorldToHClip(positionWS);
                output.uv = input.uv0;
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                output.positionWS = positionWS;
                return output;
            }
            half4 NormFrag(NormVaryings input, FRONT_FACE_TYPE face : FRONT_FACE_SEMANTIC) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                clip(SampleBase(input.uv).a - EdgeOnCutoff(input.positionWS, _Cutoff));
                half3 normal = normalize(input.normalWS);
                normal = IS_FRONT_VFACE(face, normal, lerp(normal, -normal, _BackFaceNormalFlip));
                return half4(normal, 0.0h);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
