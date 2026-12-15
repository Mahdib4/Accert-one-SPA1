Shader "ApexFormula/MobileWater"
{
    // Opaque open water for phones (October 10 2026, Monaco harbour and sea). No depth or opaque texture: two
    // world-space wave normal layers scroll in different directions, the surface reflects the scene's environment
    // reflection (the sky the atmosphere refreshes) by Schlick fresnel, the water body colour shows where the view
    // looks down into it, and the sun leaves a sharp glint that the main-light shadow hides under quays and hulls.
    // Normal detail fades with distance so the far sea does not shimmer. The wave map is a plain RGB tangent-space
    // map (imported as Default, linear), decoded with UnpackNormalRGB like the glTF shaders do.
    Properties
    {
        _WaveMap ("Wave normals (RGB, linear)", 2D) = "bump" {}
        _WaveTiling ("Wave tiling: A metres, B metres", Vector) = (14, 37, 0, 0)
        _WaveVelocity ("Wave velocity: A xy, B xy (m/s)", Vector) = (0.22, 0.10, -0.12, 0.17)
        _WaveStrength ("Wave strength near, far", Vector) = (0.85, 0.22, 0, 0)
        _WaveFadeDistance ("Wave fade distance (m)", Float) = 220
        _DeepColor ("Deep water", Color) = (0.016, 0.075, 0.105, 1)
        _ShallowColor ("Looking down into the water", Color) = (0.035, 0.20, 0.23, 1)
        _ReflectionStrength ("Sky reflection", Range(0, 1.5)) = 1.0
        _ReflectionRoughness ("Reflection roughness", Range(0, 1)) = 0.08
        _SunGlint ("Sun glint", Range(0, 40)) = 14
        _SunSharpness ("Sun glint sharpness", Range(16, 2048)) = 700
        _Fresnel0 ("Fresnel at normal incidence", Range(0, 0.2)) = 0.02
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" "RenderPipeline"="UniversalPipeline" }
        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        TEXTURE2D(_WaveMap); SAMPLER(sampler_WaveMap);
        CBUFFER_START(UnityPerMaterial)
            float4 _WaveMap_ST, _WaveTiling, _WaveVelocity, _WaveStrength;
            half4 _DeepColor, _ShallowColor;
            float _WaveFadeDistance;
            half _ReflectionStrength, _ReflectionRoughness, _SunGlint, _SunSharpness, _Fresnel0;
        CBUFFER_END
        ENDHLSL
        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            ZWrite On
            Cull Back
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #pragma multi_compile_fog
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionWS : TEXCOORD0;
                half fog : TEXCOORD1;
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
                output.positionCS = position.positionCS;
                output.positionWS = position.positionWS;
                output.fog = ComputeFogFactor(position.positionCS.z);
                return output;
            }
            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                float3 toCamera = GetCameraPositionWS() - input.positionWS;
                float distance = length(toCamera);
                half3 V = (half3)(toCamera / max(distance, 1e-4));
                float t = _Time.y;
                float2 uvA = (input.positionWS.xz + _WaveVelocity.xy * t) / _WaveTiling.x;
                float2 uvB = (input.positionWS.xz + _WaveVelocity.zw * t) / _WaveTiling.y;
                half fade = saturate(distance / max(_WaveFadeDistance, 1.0));
                half strength = lerp(_WaveStrength.x, _WaveStrength.y, fade);
                half3 a = UnpackNormalRGB(SAMPLE_TEXTURE2D(_WaveMap, sampler_WaveMap, uvA), strength);
                half3 b = UnpackNormalRGB(SAMPLE_TEXTURE2D(_WaveMap, sampler_WaveMap, uvB), strength);
                // Whiteout blend in tangent space (z = up), then x -> world x, y -> world z.
                half3 n = normalize(half3(a.xy + b.xy, a.z * b.z));
                half3 N = normalize(half3(n.x, n.z, n.y));
                half NdotV = saturate(dot(N, V));
                half fresnel = _Fresnel0 + (1.0h - _Fresnel0) * pow(1.0h - NdotV, 5.0h);
                half3 R = reflect(-V, N);
                // Waves never reflect what lies below the horizon: fold such rays up so the far sea keeps the sky.
                R.y = abs(R.y);
                half3 sky = GlossyEnvironmentReflection(R, _ReflectionRoughness, 1.0h) * _ReflectionStrength;
                float4 shadowCoord = TransformWorldToShadowCoord(input.positionWS);
                Light sun = GetMainLight(shadowCoord);
                half shadow = sun.shadowAttenuation;
                half lookDown = saturate(V.y);
                half3 body = lerp(_DeepColor.rgb, _ShallowColor.rgb, lookDown * lookDown);
                half3 ambient = SampleSH(half3(0, 1, 0));
                half3 lit = body * (ambient + sun.color * saturate(sun.direction.y) * (0.35h + 0.65h * shadow) * 0.6h);
                half3 H = normalize(sun.direction + V);
                half glint = pow(saturate(dot(N, H)), _SunSharpness) * _SunGlint * shadow;
                half3 color = lerp(lit, sky, fresnel) + sun.color * glint;
                color = MixFog(color, input.fog);
                return half4(color, 1);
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
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            struct Attributes { float4 positionOS : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID UNITY_VERTEX_OUTPUT_STEREO };
            Varyings DepthVert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                return output;
            }
            half4 DepthFrag(Varyings input) : SV_Target { return input.positionCS.z; }
            ENDHLSL
        }
    }
    Fallback Off
}
