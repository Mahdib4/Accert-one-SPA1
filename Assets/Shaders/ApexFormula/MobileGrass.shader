Shader "ApexFormula/MobileGrass"
{
    // Photorealistic multi-scale grass surface for Interlagos (November 25 2026).
    // Uses dual-octave world-space anti-tiling, seamless macro meadow field variation, subtle flat-ground
    // mowing bands, gentle steep-slope thatch blending, analytic tangent-space normal relief, cascade-safe
    // fragment shadow coordinates, and subtle grazing/backlit blade fuzz.
    Properties
    {
        _BaseMap ("Albedo (sRGB)", 2D) = "white" {}
        _BaseColor ("Color", Color) = (1,1,1,1)
        _BumpMap ("Normal (linear RGB)", 2D) = "bump" {}
        _BumpScale ("Normal strength", Range(0,2)) = 1.35
        _MacroMap ("Macro turf variation (sRGB)", 2D) = "gray" {}
        _FuzzColor ("Velvet fuzz tint", Color) = (0.56,0.54,0.34,1)
        _SlopeDirtTint ("Slope earth tint", Color) = (0.56,0.48,0.32,1)
        _Smoothness ("Smoothness", Range(0,1)) = 0.04
        _Metallic ("Metallic", Range(0,1)) = 0
        _MicroScale ("Micro tile (m)", Float) = 2.6
        _MidScale ("Mid tile (m)", Float) = 14.5
        _MacroScale ("Macro tile (m)", Float) = 26.0
        _StripeStrength ("Mowing stripe strength", Range(0,0.25)) = 0.032
        _FuzzStrength ("Velvet fuzz strength", Range(0,0.5)) = 0.045
        _VertexColorTint ("Vertex colour AO", Range(0,1)) = 1
        // December 7 2026 (grass)
        _DryColor ("Dry straw colour", Color) = (0.70,0.69,0.40,1)
        _DryStrength ("Dry patch strength", Range(0,1)) = 0.45
        _DampStrength ("Dark clump strength", Range(0,1)) = 0.40
        _Desaturate ("Desaturate", Range(0,1)) = 0.14
        _FineScale ("Near blade tile (m)", Float) = 0.85
        _FineStrength ("Near blade strength", Range(0,1)) = 0.55
        _StripeWidth ("Mowing band period (m)", Float) = 6.0
        [HideInInspector] _Surface ("Surface", Float) = 0
        [HideInInspector] _Cull ("Cull", Float) = 2
        [HideInInspector] _Cutoff ("Cutoff", Float) = 0.5
        [HideInInspector] _EmissionColor ("Emission", Color) = (0,0,0,1)
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" "RenderPipeline"="UniversalPipeline" "UniversalMaterialType"="Lit" }
        Cull [_Cull]
        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
        TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
        TEXTURE2D(_BumpMap); SAMPLER(sampler_BumpMap);
        TEXTURE2D(_MacroMap); SAMPLER(sampler_MacroMap);
        // December 8 2026 (circuit look, owner: grass "really cartoonish and on sunset it even gets worse"). Set by
        // F1CircuitLook per circuit and weather: x = 0 the look before, 1 the new one; y = the velvet sheen (it is not
        // shadowed and took the sun's colour: at a low sun whole fields glowed); z = how much bump relief is kept under a
        // low sun (raking light on a colour-made bump map reads embossed); w = extra desaturation. Global, not per material.
        float4 _ApexGrassLook;
        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST, _BumpMap_ST, _MacroMap_ST;
            half4 _BaseColor, _FuzzColor, _SlopeDirtTint, _EmissionColor, _DryColor;
            half _BumpScale, _Smoothness, _Metallic, _StripeStrength, _FuzzStrength, _VertexColorTint, _Surface, _Cutoff;
            half _DryStrength, _DampStrength, _Desaturate, _FineStrength;
            float _MicroScale, _MidScale, _MacroScale, _FineScale, _StripeWidth;
        CBUFFER_END
        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 uv0 : TEXCOORD0;
            half4 color : COLOR;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            ZWrite On
            Blend One Zero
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
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 fogAndVertexLight : TEXCOORD3;
                float4 shadowCoord : TEXCOORD4;
                half3 vcol : TEXCOORD5;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                VertexPositionInputs position = GetVertexPositionInputs(input.positionOS.xyz);
                half3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                output.positionCS = position.positionCS;
                output.positionWS = position.positionWS;
                output.normalWS = normalWS;
                output.uv = input.uv0;
                output.vcol = lerp(half3(1, 1, 1), input.color.rgb, _VertexColorTint);
                output.fogAndVertexLight = half4(ComputeFogFactor(position.positionCS.z), VertexLighting(position.positionWS, normalWS));
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    output.shadowCoord = GetShadowCoord(position);
                #else
                    output.shadowCoord = float4(0, 0, 0, 0);
                #endif
                return output;
            }
            half3 DecodeLinearNormal(float2 uv, half scale)
            {
                half3 n = SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, uv).xyz * 2.0h - 1.0h;
                n.xy *= scale;
                n.z = max(n.z, 0.25h);
                return normalize(n);
            }
            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float2 xz = input.positionWS.xz;
                float dist = distance(input.positionWS, GetCameraPositionWS());
                float invMicro = 1.0 / max(_MicroScale, 0.25);
                float invMid = 1.0 / max(_MidScale, 0.5);
                float invMacro = 1.0 / max(_MacroScale, 2.0);

                // Dual-octave world-space sampling (micro blades + 37 deg rotated mid turf) prevents visible grid repeats.
                const float c37 = 0.7986355;
                const float s37 = 0.6018150;
                float2 xzRot = float2(c37 * xz.x - s37 * xz.y, s37 * xz.x + c37 * xz.y);
                float2 uvMicro = xz * invMicro;
                float2 uvMid = xzRot * invMid + float2(0.31, 0.67);

                half3 macro1 = SAMPLE_TEXTURE2D(_MacroMap, sampler_MacroMap, xz * invMacro).rgb;
                half3 macro2 = SAMPLE_TEXTURE2D(_MacroMap, sampler_MacroMap, xzRot * (invMacro * 0.350877) + float2(0.43, 0.19)).rgb;
                half3 macro = lerp(macro1, macro2, 0.42h);

                half distW = (half)smoothstep(10.0, 55.0, dist);
                half octBlend = clamp(0.28h + 0.42h * distW + (macro1.g - 0.36h) * 0.35h, 0.12h, 0.78h);

                half3 aMicro = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, uvMicro).rgb;
                half3 aMid = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, uvMid).rgb;
                half3 baseAlbedo = lerp(aMicro, aMid, octBlend);

                // High-contrast organic meadow patch variation normalized around GrassMacro mean (142, 162, 114 sRGB).
                half3 macroRatio = macro / half3(0.270h, 0.361h, 0.168h);
                half3 macroMod = clamp(lerp(half3(1, 1, 1), macroRatio, 0.92h), 0.62h, 1.34h);
                baseAlbedo *= macroMod;

                // December 7 2026 (grass): owner, "the grasses on the side of the road need to be better and more
                // realistic". A verge is never one green: the lighter areas of the meadow map go dry and straw-coloured,
                // the darker ones deeper and cooler, in patches 10 to 70 m across (no new texture reads).
                half tone = (macro2.g * 0.6h + macro1.g * 0.4h) / 0.361h;
                half dry = (half)smoothstep(0.99, 1.24, tone) * _DryStrength;
                // December 9 2026 (owner: "the grass on sunset too"): straw patches are lighter than the grass and as much
                // red as green, so under a 7 degree orange sun they glowed yellow across the whole verge. With the look on
                // they fade toward the grass as the sun goes down (a real low sun shows them as olive, not yellow).
                half dryLowSun = 1.0h - (half)smoothstep(0.10, 0.45, _MainLightPosition.y);
                dry *= 1.0h - 0.6h * dryLowSun * saturate((half)_ApexGrassLook.x);
                half damp = (1.0h - (half)smoothstep(0.85, 0.98, tone)) * _DampStrength;
                half lumA = dot(baseAlbedo, half3(0.30h, 0.59h, 0.11h));
                // Tuned in Play the same day: at 1.8 with a redder colour the dry patches read as brown earth; straw is lighter
                // than the grass around it and as much green as red.
                baseAlbedo = lerp(baseAlbedo, _DryColor.rgb * (lumA * 2.8h), dry);
                baseAlbedo *= lerp(half3(1, 1, 1), half3(0.74h, 0.84h, 0.80h), damp);

                half3 geoN = normalize(input.normalWS);

                // Restrained 6 m mowing bands on flat terrain fading out on slopes and distance.
                half flatMask = smoothstep(0.95h, 0.995h, geoN.y) * (1.0h - (half)smoothstep(90.0, 260.0, dist));
                float stripePhase = sin(6.2831853 * ((xz.x * 0.85 + xz.y * 0.52) / max(_StripeWidth, 0.5)));
                half3 stripeTint = 1.0h + (half)stripePhase * _StripeStrength * flatMask * half3(0.85h, 1.0h, 0.75h);
                baseAlbedo *= stripeTint;

                // Natural warm dry-grass/earth blend on steeper hillside cuts, modulated by macro patches.
                half patchDry = 0.5h + 0.8h * saturate(1.1h - macro1.g / 0.361h);
                half slopeFactor = smoothstep(0.95h, 0.72h, geoN.y) * 0.42h * patchDry;
                baseAlbedo = lerp(baseAlbedo, baseAlbedo * _SlopeDirtTint.rgb * 2.1h, saturate(slopeFactor));

                // December 7 2026 (grass): next to the car the 2.6 m tile shows blades as wide as a hand. Under 13 m a
                // third, finer copy of the same texture is laid over it as detail (its colour divided by the texture's
                // average, so it changes the grain and not the tone). Read for near pixels only.
                float2 uvFine = float2(xzRot.y, -xzRot.x) / max(_FineScale, 0.2) + float2(0.17, 0.53);
                float2 dxFine = ddx(uvFine), dyFine = ddy(uvFine);
                half fineW = (1.0h - (half)smoothstep(3.5, 13.0, dist)) * _FineStrength;
                UNITY_BRANCH
                if (fineW > 0.004h)
                {
                    half3 aFine = SAMPLE_TEXTURE2D_GRAD(_BaseMap, sampler_BaseMap, uvFine, dxFine, dyFine).rgb;
                    half3 aMean = SAMPLE_TEXTURE2D_LOD(_BaseMap, sampler_BaseMap, uvFine, 8.0).rgb;
                    baseAlbedo *= lerp(half3(1, 1, 1), clamp(aFine / max(aMean, half3(0.02h, 0.02h, 0.02h)), 0.45h, 1.9h), fineW);
                }

                half lumB = dot(baseAlbedo, half3(0.30h, 0.59h, 0.11h));
                half grassLook = saturate((half)_ApexGrassLook.x);
                baseAlbedo = lerp(baseAlbedo, half3(lumB, lumB, lumB), saturate(_Desaturate + grassLook * (half)_ApexGrassLook.w));

                baseAlbedo *= input.vcol * _BaseColor.rgb;

                // Analytic tangent frame + macro slope relief so 25..140 m hillsides show textured lighting.
                half3 nMicro = DecodeLinearNormal(uvMicro, _BumpScale);
                half3 nMidRaw = DecodeLinearNormal(uvMid, _BumpScale * 0.75h);
                half3 nMid = half3((half)c37 * nMidRaw.x + (half)s37 * nMidRaw.y, -(half)s37 * nMidRaw.x + (half)c37 * nMidRaw.y, nMidRaw.z);
                half3 nTS = normalize(lerp(nMicro, nMid, octBlend));
                half detailFade = 1.0h - 0.65h * (half)smoothstep(35.0, 140.0, dist);
                // New look: under a low sun keep only part of the bump relief (sun height from the main light).
                half sunHeight = (half)_MainLightPosition.y;
                half reliefKeep = lerp(1.0h, lerp(saturate((half)_ApexGrassLook.z), 1.0h, smoothstep(0.10h, 0.45h, sunHeight)), grassLook);
                nTS.xy *= detailFade * reliefKeep;

                float epsM = 0.6 * invMacro;
                half macroReliefFade = 1.0h - (half)smoothstep(140.0, 420.0, dist);
                if (macroReliefFade > 0.01h)
                {
                    half hX = SAMPLE_TEXTURE2D(_MacroMap, sampler_MacroMap, xz * invMacro + float2(epsM, 0)).g - macro1.g;
                    half hZ = SAMPLE_TEXTURE2D(_MacroMap, sampler_MacroMap, xz * invMacro + float2(0, epsM)).g - macro1.g;
                    nTS.x -= hX * 2.6h * macroReliefFade * reliefKeep;
                    nTS.y -= hZ * 2.6h * macroReliefFade * reliefKeep;
                }
                nTS = normalize(nTS);

                half3 refZ = abs(geoN.z) < 0.95h ? half3(0, 0, 1) : half3(0, 1, 0);
                half3 tanW = normalize(cross(geoN, refZ));
                half3 bitW = normalize(cross(tanW, geoN));
                half3 litN = normalize(tanW * nTS.x + bitW * nTS.y + geoN * nTS.z);

                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(input.positionWS);
                #endif

                SurfaceData surface = (SurfaceData)0;
                surface.albedo = baseAlbedo;
                surface.alpha = 1;
                surface.metallic = _Metallic;
                surface.smoothness = _Smoothness;
                surface.occlusion = 1;
                surface.normalTS = half3(0, 0, 1);
                surface.emission = half3(0, 0, 0);

                InputData lighting = (InputData)0;
                lighting.positionWS = input.positionWS;
                lighting.normalWS = litN;
                lighting.viewDirectionWS = GetWorldSpaceNormalizeViewDir(input.positionWS);
                lighting.shadowCoord = shadowCoord;
                lighting.fogCoord = input.fogAndVertexLight.x;
                lighting.vertexLighting = input.fogAndVertexLight.yzw;
                lighting.bakedGI = SampleSH(litN);
                lighting.shadowMask = half4(1, 1, 1, 1);
                lighting.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(input.positionCS);
                #if defined(_SCREEN_SPACE_OCCLUSION)
                    AmbientOcclusionFactor ao = GetScreenSpaceAmbientOcclusion(lighting.normalizedScreenSpaceUV);
                    surface.occlusion = min(surface.occlusion, ao.indirectAmbientOcclusion);
                #endif

                half4 color = UniversalFragmentPBR(lighting, surface);

                // Subtle grazing velvet grass-tip sheen scaled by sun illumination.
                Light mainLight = GetMainLight();
                half sunAtten = saturate(dot(geoN, mainLight.direction) * 1.4h + 0.30h);
                // New look: the sheen follows the sun's height (none at the horizon) and is less coloured by it.
                sunAtten = lerp(sunAtten, saturate(dot(geoN, mainLight.direction) * 2.0h) * (half)_ApexGrassLook.y, grassLook);
                half sunLumaG = dot(mainLight.color, half3(0.2126h, 0.7152h, 0.0722h));
                mainLight.color = lerp(mainLight.color, lerp(mainLight.color, half3(sunLumaG, sunLumaG, sunLumaG), 0.5h), grassLook);
                half fresnel = pow(saturate(1.0h - dot(geoN, lighting.viewDirectionWS)), 2.6h);
                half distFuzzFade = 1.0h - (half)smoothstep(65.0, 210.0, dist);
                color.rgb += baseAlbedo * _FuzzColor.rgb * half3(1.12h, 1.16h, 0.85h) * (fresnel * _FuzzStrength * 1.35h * sunAtten * distFuzzFade * mainLight.color);

                color.rgb = MixFog(color.rgb, lighting.fogCoord);
                return half4(color.rgb, 1.0h);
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
            #pragma fragment ShadowFrag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            float3 _LightDirection;
            float3 _LightPosition;
            struct ShadowVaryings
            {
                float4 positionCS : SV_POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            ShadowVaryings ShadowVert(Attributes input)
            {
                ShadowVaryings output = (ShadowVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
                float3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                    float3 direction = normalize(_LightPosition - positionWS);
                #else
                    float3 direction = _LightDirection;
                #endif
                output.positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, direction));
                #if UNITY_REVERSED_Z
                    output.positionCS.z = min(output.positionCS.z, UNITY_NEAR_CLIP_VALUE);
                #else
                    output.positionCS.z = max(output.positionCS.z, UNITY_NEAR_CLIP_VALUE);
                #endif
                return output;
            }
            half4 ShadowFrag(ShadowVaryings input) : SV_Target { return 0; }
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
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            DepthVaryings DepthVert(Attributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                return output;
            }
            half4 DepthFrag(DepthVaryings input) : SV_Target { return input.positionCS.z; }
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
                half3 normalWS : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            NormVaryings NormVert(Attributes input)
            {
                NormVaryings output = (NormVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                return output;
            }
            half4 NormFrag(NormVaryings input) : SV_Target
            {
                return half4(normalize(input.normalWS), 0.0h);
            }
            ENDHLSL
        }
    }
    Fallback "Universal Render Pipeline/Lit"
}
