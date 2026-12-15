Shader "ApexFormula/MobileBark"
{
    // Living tree bark shader for circuit trunks and primary limbs.
    // Replaces flat dark default glTFast trunks with lifted albedo response, cotangent-frame normal relief,
    // world-space per-trunk species hue shift, mossy root grounding, canopy-filtered bounce light in shadow,
    // and Rain/Snow/Night weather response across all 7 circuits.
    Properties
    {
        _BaseMap ("Albedo", 2D) = "white" {}
        _BaseColor ("Color", Color) = (1,1,1,1)
        _BumpMap ("Normal Map", 2D) = "bump" {}
        _BumpScale ("Normal Scale", Float) = 1.65
        _Smoothness ("Smoothness", Range(0,1)) = 0.12
        _Metallic ("Metallic", Range(0,1)) = 0.0
        _VertexColorTint ("Vertex Color Tint", Range(0,1)) = 1.0
        _BarkLift ("Albedo Shadow Lift", Range(0.5, 2.5)) = 1.35
        _MossTint ("Root Moss Tint", Color) = (0.24, 0.30, 0.16, 1)
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 2
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" "RenderPipeline"="UniversalPipeline" }
        Cull [_Cull]

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

        TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
        TEXTURE2D(_BumpMap); SAMPLER(sampler_BumpMap);

        float _ApexFoliageWetness;
        float _ApexFoliageSnow;
        float _ApexFoliageNight;

        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST;
            float4 _BumpMap_ST;
            half4 _BaseColor;
            half4 _MossTint;
            half _BumpScale;
            half _Smoothness;
            half _Metallic;
            half _VertexColorTint;
            half _BarkLift;
            half _Cull;
        CBUFFER_END

        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 uv0 : TEXCOORD0;
            half4 color : COLOR;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };

        float BarkHash21(float2 p)
        {
            p = frac(p * float2(127.1, 311.7));
            p += dot(p, p + 34.23);
            return frac(p.x * p.y);
        }

        float BarkNoise2D(float2 p)
        {
            float2 i = floor(p);
            float2 f = frac(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = BarkHash21(i);
            float b = BarkHash21(i + float2(1.0, 0.0));
            float c = BarkHash21(i + float2(0.0, 1.0));
            float d = BarkHash21(i + float2(1.0, 1.0));
            return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
        }
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            ZWrite On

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
            #pragma shader_feature_local_fragment _NORMALMAP

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 fogAndVertexLight : TEXCOORD3;
                float4 shadowCoord : TEXCOORD4;
                half3 vColor : TEXCOORD5;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                VertexPositionInputs pos = GetVertexPositionInputs(input.positionOS.xyz);
                half3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                output.positionCS = pos.positionCS;
                output.positionWS = pos.positionWS;
                output.normalWS = normalWS;
                output.uv = input.uv0;
                output.vColor = input.color.rgb;
                output.fogAndVertexLight = half4(ComputeFogFactor(pos.positionCS.z), VertexLighting(pos.positionWS, normalWS));
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    output.shadowCoord = ComputeScreenPos(pos.positionCS);
                #else
                    output.shadowCoord = float4(0, 0, 0, 0);
                #endif
                return output;
            }

            half3 PerturbNormalCotangent(float3 positionWS, half3 geoN, float2 uv, half3 nTS)
            {
                float3 dp1 = ddx(positionWS);
                float3 dp2 = ddy(positionWS);
                float2 duv1 = ddx(uv);
                float2 duv2 = ddy(uv);
                float det = duv1.x * duv2.y - duv1.y * duv2.x;
                if (abs(det) < 1e-7) return geoN;
                float invDet = rcp(det);
                float3 T = (dp1 * duv2.y - dp2 * duv1.y) * invDet;
                float3 B = (dp2 * duv1.x - dp1 * duv2.x) * invDet;
                float maxSq = max(dot(T, T), dot(B, B));
                if (maxSq < 1e-8) return geoN;
                float invLen = rsqrt(maxSq);
                T *= invLen;
                B *= invLen;
                half3 tWS = normalize((half3)T - geoN * dot(geoN, (half3)T));
                half3 bWS = normalize((half3)B - geoN * dot(geoN, (half3)B));
                return normalize(tWS * nTS.x + bWS * nTS.y + geoN * nTS.z);
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                float2 uvBase = TRANSFORM_TEX(input.uv, _BaseMap);
                half3 baseRgb = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, uvBase).rgb * _BaseColor.rgb;
                half vLuma = dot(input.vColor, half3(0.299h, 0.587h, 0.114h));
                half liftedAo = lerp(0.65h, 1.0h, saturate(vLuma));
                half3 vCol = lerp(half3(1.0h, 1.0h, 1.0h), saturate(input.vColor * 0.45h + 0.55h), _VertexColorTint);

                // Lift dark linear bark textures cleanly and separate species trunk tones (oak vs plane vs pine).
                half3 albedo = saturate(baseRgb * _BarkLift) * vCol;
                float3 posWS = input.positionWS;
                float dist = distance(posWS, GetCameraPositionWS());
                half trunkSeed = (half)BarkNoise2D(posWS.xz * 0.14);
                half trunkTone = (trunkSeed - 0.5h);
                half3 speciesBark = half3(1.0h + trunkTone * 0.16h, 1.0h + trunkTone * 0.08h, 1.0h - trunkTone * 0.10h);
                albedo *= speciesBark;

                // Subtle root-base moss where vertex AO drops near ground contact.
                half mossPatch = (half)BarkNoise2D(float2(posWS.x * 1.4 + posWS.z * 1.4, posWS.y * 2.1));
                half rootMoss = smoothstep(0.84h, 0.56h, saturate(vLuma)) * smoothstep(0.38h, 0.78h, mossPatch) * _VertexColorTint;
                albedo = lerp(albedo, _MossTint.rgb * 1.15h, rootMoss * 0.42h);

                half3 geoN = normalize(input.normalWS);
                half3 litN = geoN;
                #if defined(_NORMALMAP)
                    half3 nTS = SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, TRANSFORM_TEX(input.uv, _BumpMap)).xyz * 2.0h - 1.0h;
                    nTS.xy *= _BumpScale;
                    nTS.z = max(nTS.z, 0.20h);
                    litN = PerturbNormalCotangent(posWS, geoN, uvBase, normalize(nTS));
                #endif

                // Distance-faded vertical bark fissure micro-normal relief.
                half fissureFade = 1.0h - (half)smoothstep(15.0, 85.0, dist);
                if (fissureFade > 0.01h)
                {
                    half furrow = (half)BarkNoise2D(float2((posWS.x + posWS.z) * 18.0, posWS.y * 3.5));
                    half3 sideAxis = normalize(cross(half3(0, 1, 0), geoN) + half3(1e-4h, 0, 0));
                    litN = normalize(litN + sideAxis * ((furrow - 0.5h) * 0.34h * fissureFade));
                }

                half wetness = saturate((half)_ApexFoliageWetness);
                half smoothVal = lerp(_Smoothness, 0.42h, wetness);
                if (wetness > 0.001h)
                    albedo *= lerp(1.0h, 0.76h, wetness);

                half snowFrac = saturate((half)_ApexFoliageSnow);
                if (snowFrac > 0.001h)
                {
                    half windward = smoothstep(0.22h, 0.72h, litN.y) * 0.70h + smoothstep(0.35h, 0.85h, litN.x * 0.6h + 0.4h) * 0.25h;
                    half snowMask = saturate(snowFrac * windward * (0.75h + 0.25h * mossPatch));
                    albedo = lerp(albedo, half3(0.84h, 0.88h, 0.93h), snowMask);
                    smoothVal = lerp(smoothVal, 0.34h, snowMask);
                }

                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(posWS);
                #endif

                SurfaceData surface = (SurfaceData)0;
                surface.albedo = albedo;
                surface.alpha = 1.0h;
                surface.metallic = _Metallic;
                surface.smoothness = saturate(smoothVal);
                surface.occlusion = lerp(0.62h, 1.0h, liftedAo);
                surface.normalTS = half3(0, 0, 1);
                surface.emission = half3(0, 0, 0);

                InputData lighting = (InputData)0;
                lighting.positionWS = posWS;
                lighting.normalWS = litN;
                lighting.viewDirectionWS = GetWorldSpaceNormalizeViewDir(posWS);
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

                // Woodland bounce light keeps shaded bark readable as warm grey/brown timber rather than black poles.
                half nightMix = saturate((half)_ApexFoliageNight);
                half3 bounce = lighting.bakedGI * 0.34h + half3(0.088h, 0.080h, 0.064h) * (1.0h - nightMix);
                color.rgb += albedo * bounce * surface.occlusion;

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
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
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
                output.positionCS = TransformObjectToHClip(TransformObjectToWorld(input.positionOS.xyz));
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
                output.positionCS = TransformObjectToHClip(TransformObjectToWorld(input.positionOS.xyz));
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
