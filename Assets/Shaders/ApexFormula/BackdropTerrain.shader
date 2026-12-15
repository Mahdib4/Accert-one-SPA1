Shader "ApexFormula/BackdropTerrain"
{
    // December 6 2026 (test users: "make the monaco mountains a bit more realistic"). The hills around a circuit carry one
    // colour picture stretched over many kilometres (about 13 m a pixel at Monaco), so up close in the view they are smooth
    // painted shapes. This keeps that picture as the colour and adds what it cannot hold: a photographed rock surface laid
    // on by world position (so it never stretches, whatever the mesh mapping), stronger and paler on steep faces, and
    // darker scrub patches on gentle slopes. Lit like the pipeline's own matte surface: sun, sky light, shadows, fog.
    Properties
    {
        _BaseMap ("Colour map", 2D) = "white" {}
        _BaseColor ("Tint", Color) = (1,1,1,1)
        _FlatBase ("Use the tint only (no colour map)", Range(0,1)) = 0
        _VertexTint ("Vertex colour tint", Range(0,1)) = 1
        _DetailMap ("Rock detail (tiling photo)", 2D) = "gray" {}
        _DetailSize ("Detail size in metres (near, far, patches)", Vector) = (26, 170, 900, 0)
        _DetailStrength ("Detail strength", Range(0,1)) = 0.7
        _RockColor ("Rock tint on steep faces", Color) = (0.80, 0.76, 0.68, 1)
        _RockAmount ("Rock on steep faces", Range(0,1)) = 0.7
        _SlopeRange ("Rock from and to steepness", Vector) = (0.10, 0.38, 0, 0)
        _ScrubColor ("Scrub tint on gentle slopes", Color) = (0.20, 0.26, 0.15, 1)
        _ScrubAmount ("Scrub cover", Range(0,1)) = 0.5
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" "RenderPipeline"="UniversalPipeline" }

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

        TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
        TEXTURE2D(_DetailMap); SAMPLER(sampler_DetailMap);

        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST;
            float4 _DetailMap_ST;
            float4 _DetailSize;
            float4 _SlopeRange;
            half4 _BaseColor;
            half4 _RockColor;
            half4 _ScrubColor;
            half _FlatBase;
            half _VertexTint;
            half _DetailStrength;
            half _RockAmount;
            half _ScrubAmount;
        CBUFFER_END

        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 uv : TEXCOORD0;
            half4 color : COLOR;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 colorAndFog : TEXCOORD3;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionWS = TransformObjectToWorld(input.positionOS.xyz);
                output.positionCS = TransformWorldToHClip(output.positionWS);
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                output.uv = TRANSFORM_TEX(input.uv, _BaseMap);
                output.colorAndFog.rgb = lerp(half3(1, 1, 1), input.color.rgb, _VertexTint);
                output.colorAndFog.a = ComputeFogFactor(output.positionCS.z);
                return output;
            }

            // The rock photo on the ground plane and on the two wall planes, weighted by where the surface faces.
            half3 RockAt(float3 p, half3 w, float perMetre, float shift)
            {
                half3 top = SAMPLE_TEXTURE2D(_DetailMap, sampler_DetailMap, p.xz * perMetre + shift).rgb;
                half3 wallX = SAMPLE_TEXTURE2D(_DetailMap, sampler_DetailMap, p.zy * perMetre + shift).rgb;
                half3 wallZ = SAMPLE_TEXTURE2D(_DetailMap, sampler_DetailMap, p.xy * perMetre + shift).rgb;
                return top * w.y + wallX * w.x + wallZ * w.z;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                half3 n = normalize(input.normalWS);
                float3 p = input.positionWS;
                float dist = distance(p, _WorldSpaceCameraPos);

                half3 w = n * n;
                w = w * w;
                w /= max(1e-4h, w.x + w.y + w.z);

                half farBlend = (half)saturate((dist - 300.0) / 1300.0);
                half3 detail = lerp(RockAt(p, w, 1.0 / max(1.0, _DetailSize.x), 0.0),
                                    RockAt(p, w, 1.0 / max(1.0, _DetailSize.y), 0.37), farBlend);
                const half3 lumaWeights = half3(0.2126h, 0.7152h, 0.0722h);
                // The photo's mean brightness is about 0.46: around 1 the surface keeps its own level.
                half relief = dot(detail, lumaWeights) / 0.46h;

                half3 mapColor = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv).rgb;
                half3 base = lerp(mapColor, half3(1, 1, 1), _FlatBase) * _BaseColor.rgb * input.colorAndFog.rgb;
                half baseLuma = dot(base, lumaWeights);

                half steep = smoothstep((half)_SlopeRange.x, (half)_SlopeRange.y, 1.0h - saturate(n.y));
                half3 color = base * lerp(1.0h, relief, _DetailStrength * lerp(0.55h, 1.0h, steep));
                // Steep faces: the rock's own colour at the brightness the colour map gives the place.
                half3 rock = detail * (1.0h / 0.46h) * _RockColor.rgb * (baseLuma * 1.42h);
                color = lerp(color, rock, steep * _RockAmount);
                // Gentle slopes: scrub in soft patches a few hundred metres across (a blurred read of the same photo).
                half patches = SAMPLE_TEXTURE2D_LOD(_DetailMap, sampler_DetailMap, p.xz / max(1.0, _DetailSize.z) + 0.61, 4.0).g;
                half scrub = smoothstep(0.40h, 0.54h, patches) * (1.0h - steep) * _ScrubAmount;
                color = lerp(color, _ScrubColor.rgb * (0.7h + 0.6h * relief) * (0.6h + baseLuma * 1.6h), scrub);

                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
                    float4 shadowCoord = ComputeScreenPos(TransformWorldToHClip(p));
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(p);
                #endif
                Light sun = GetMainLight(shadowCoord);
                half lambert = saturate(dot(n, sun.direction)) * sun.shadowAttenuation * sun.distanceAttenuation;
                // Facets of the photo catch a little more or less sun, which reads as relief.
                half3 lit = color * (sun.color * (lambert * lerp(1.0h, 0.82h + 0.36h * relief, 0.6h)) + SampleSH(n));
                lit = MixFog(lit, input.colorAndFog.a);
                return half4(lit, 1.0h);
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
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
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
                float3 direction = _LightDirection;
                #if defined(_CASTING_PUNCTUAL_LIGHT_SHADOW)
                    direction = normalize(_LightPosition - positionWS);
                #endif
                output.positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, direction));
                output.positionCS = ApplyShadowClamping(output.positionCS);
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
