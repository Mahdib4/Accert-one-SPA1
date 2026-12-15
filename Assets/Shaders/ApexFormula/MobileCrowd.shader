Shader "ApexFormula/MobileCrowd"
{
    // Matte alpha-tested spectator cards for circuit grandstands. Uses alpha-to-coverage when MSAA is available,
    // preserves upward sky-blended normals on back faces (zero black backs from aerial/reverse angles), multiplies
    // baked roof-shadow and row-contact AO from COLOR.rgb, and omits ShadowCaster so cards never cast hard
    // rectangular shadows onto concrete steps while still receiving architectural roof/truss shadows cleanly.
    Properties
    {
        _BaseMap ("Albedo", 2D) = "white" {}
        _BaseColor ("Color", Color) = (1,1,1,1)
        _Cutoff ("Alpha cutoff", Range(0,1)) = 0.5
        _UpBlend ("Crowd normal blend toward up", Range(0,1)) = 0.35
        _VertexColorTint ("Vertex colour tint", Range(0,1)) = 1
        _BackFaceNormalFlip ("Flip normal on back faces", Range(0,1)) = 0
        _MotionScale ("Crowd motion scale", Range(0,1)) = 0
        _EmissionMap ("Emission", 2D) = "white" {}
        [HDR] _EmissionColor ("Emission color", Color) = (0,0,0,1)
        [HideInInspector] _BumpMap ("Unused normal", 2D) = "bump" {}
        [HideInInspector] _BumpScale ("Unused normal scale", Float) = 0
        [HideInInspector] _Smoothness ("Smoothness", Range(0,1)) = 0.04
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
        float _ApexCrowdMotion;
        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST, _EmissionMap_ST, _BumpMap_ST;
            half4 _BaseColor, _EmissionColor;
            half _Cutoff, _UpBlend, _VertexColorTint, _BackFaceNormalFlip, _MotionScale, _BumpScale, _Smoothness, _Metallic, _Surface, _AlphaClip, _ZWrite, _AlphaToMask;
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
        // Subtle per-spectator breathing and posture shift masked by vertex alpha (0 at feet on tread, 1 at shoulders/head).
        float3 CrowdMotion(float3 positionWS, half headMask)
        {
            float strength = _ApexCrowdMotion * (float)_MotionScale * (float)headMask;
            if (strength <= 0.001) return float3(0, 0, 0);
            float t = _Time.y;
            float phase = dot(positionWS.xz, float2(1.73, 2.41));
            float wave = sin(phase + t * 2.15) * 0.65 + sin(phase * 2.3 - t * 3.4) * 0.35;
            float lean = cos(phase * 1.41 + t * 1.35);
            return strength * float3(lean * 0.009, max(0.0, wave) * 0.016, sin(phase * 0.9 - t * 1.6) * 0.009);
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
            #pragma multi_compile_fragment _ _LIGHT_LAYERS
            #pragma shader_feature_local_fragment _ALPHATEST_ON
            #pragma shader_feature_local_fragment _EMISSION
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 fogAndVertexLight : TEXCOORD3;
                float4 shadowCoord : TEXCOORD4;
                half3 tint : TEXCOORD5;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 movedWS = TransformObjectToWorld(input.positionOS.xyz);
                movedWS += CrowdMotion(movedWS, input.color.a);
                float4 positionCS = TransformWorldToHClip(movedWS);
                half3 normalWS = TransformObjectToWorldNormal(input.normalOS);
                half3 litN = normalize(lerp(normalWS, half3(0, 1, 0), _UpBlend));
                output.positionCS = positionCS;
                output.positionWS = movedWS;
                output.normalWS = normalWS;
                output.uv = input.uv0;
                output.tint = lerp(half3(1, 1, 1), input.color.rgb, _VertexColorTint);
                output.fogAndVertexLight = half4(ComputeFogFactor(positionCS.z), VertexLighting(movedWS, litN));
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
                clip(albedo.a - _Cutoff);
                half alpha = 1.0h;
                albedo.rgb *= input.tint;
                half3 normal = normalize(input.normalWS);
                normal = IS_FRONT_VFACE(face, normal, lerp(normal, -normal, _BackFaceNormalFlip));
                half3 litN = normalize(lerp(normal, half3(0, 1, 0), _UpBlend * 0.65h));
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(input.positionWS);
                #endif
                SurfaceData surface = (SurfaceData)0;
                surface.albedo = albedo.rgb;
                surface.alpha = alpha;
                surface.metallic = 0;
                surface.smoothness = 0.04h;
                surface.specular = half3(0, 0, 0);
                surface.occlusion = 1;
                surface.normalTS = half3(0, 0, 1);
                #if defined(_EMISSION)
                    surface.emission = SAMPLE_TEXTURE2D(_EmissionMap, sampler_EmissionMap, TRANSFORM_TEX(input.uv, _EmissionMap)).rgb * _EmissionColor.rgb;
                #else
                    surface.emission = half3(0, 0, 0);
                #endif
                InputData lighting = (InputData)0;
                lighting.positionWS = input.positionWS;
                lighting.normalWS = litN;
                lighting.viewDirectionWS = GetWorldSpaceNormalizeViewDir(input.positionWS);
                lighting.shadowCoord = shadowCoord;
                lighting.fogCoord = input.fogAndVertexLight.x;
                lighting.vertexLighting = input.fogAndVertexLight.yzw;
                lighting.bakedGI = SampleSH(litN) + SampleSH(half3(0, 1, 0)) * 0.25h;
                lighting.shadowMask = half4(1, 1, 1, 1);
                lighting.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(input.positionCS);
                half4 color = UniversalFragmentBlinnPhong(lighting, surface);
                color.rgb = MixFog(color.rgb, lighting.fogCoord);
                return half4(color.rgb, alpha);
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
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            DepthVaryings DepthVert(Attributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 movedWS = TransformObjectToWorld(input.positionOS.xyz);
                movedWS += CrowdMotion(movedWS, input.color.a);
                output.positionCS = TransformWorldToHClip(movedWS);
                output.uv = input.uv0;
                return output;
            }
            half4 DepthFrag(DepthVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                clip(SampleBase(input.uv).a - _Cutoff);
                return input.positionCS.z;
            }
            ENDHLSL
        }
    }
    Fallback Off
}
