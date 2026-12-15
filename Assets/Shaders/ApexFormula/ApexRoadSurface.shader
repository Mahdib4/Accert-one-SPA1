// ApexFormula road layers (November 9 2026). Written offline: NEVER COMPILED until the lead installs it. Installed path: Assets/Shaders/Road/ApexRoadSurface.shader
// The URP keyword lists were checked by hand against URP 17.6.0 Lit.shader (Library/PackageCache/com.unity.render-pipelines.universal@1e1cf3dcbd40).
// Left out on purpose: lightmap keywords (circuits are loaded at runtime and not baked), _SCREEN_SPACE_REFLECTION and _SCREEN_SPACE_IRRADIANCE (no renderer feature uses them).
// No ShadowCaster, GBuffer, Meta, Universal2D or MotionVectors pass: the road casts no useful shadow and the PC renderer is Forward+.
Shader "ApexFormula/RoadSurface"
{
    Properties
    {
        _BaseMap ("Base strip (sRGB)", 2D) = "white" {}
        _BaseColor ("Base tint", Color) = (1, 1, 1, 1)
        [HideInInspector] _BumpMap ("Unused base normal (kept for weather copies)", 2D) = "bump" {}
        [HideInInspector] _BumpScale ("Unused", Float) = 1
        _Smoothness ("Smoothness", Range(0, 1)) = 0.13
        _Metallic ("Metallic", Range(0, 1)) = 0
        _DetailNormalMapScale ("Micro normal strength", Range(0, 2)) = 0.85
        _RoadMicro ("Micro colour ratio (linear)", 2D) = "gray" {}
        _RoadMicroN ("Micro normal", 2D) = "bump" {}
        _RoadMid ("Mid RG (linear)", 2D) = "gray" {}
        _RoadLap ("Lap map (linear)", 2D) = "black" {}
        _LapV ("Lap V per (1 - uv.y)", Float) = 0.00145
        _MicroTile ("Micro tile (m)", Float) = 2
        _MicroTile2 ("Coarse tile (m)", Float) = 7.34
        _MidTile ("Mid tile (m)", Float) = 6
        _RoadGain ("Albedo gain", Float) = 1
        _DustColor ("Dust colour (linear RGB)", Vector) = (0.235, 0.228, 0.212, 1)
        _RubberDark ("Rubber darkening", Range(0, 1)) = 0.57
        _DustAmount ("Dust amount", Range(0, 1)) = 0.62
        _MarbleDark ("Marble darkening", Range(0, 1)) = 0.55
        _PatchDark ("Patch darkening", Range(0, 1)) = 0.14
        _SeamDark ("Seam darkening", Range(0, 1)) = 0.45
        _MidAlbedo ("Mid albedo strength", Range(0, 1)) = 0.32
        _PaintWear ("Line wear", Range(0, 1)) = 0.40
        _MicroGloss ("Micro gloss strength", Range(0, 1)) = 0.2
        _MicroColor ("Micro stone colour (0 grey, 1 full)", Range(0, 1)) = 1
        _MicroContrast ("Micro contrast", Range(0, 2)) = 1
        [HideInInspector] _Cull ("Cull", Float) = 2
        [HideInInspector] _Cutoff ("Cutoff", Float) = 0.5
        [HideInInspector] _EmissionColor ("Emission", Color) = (0, 0, 0, 1)
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "UniversalMaterialType" = "Lit" "IgnoreProjector" = "True" }
        LOD 300

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }
            Blend One Zero
            ZWrite On
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex LitPassVertex
            #pragma fragment LitPassFragment
            #define _NORMALMAP 1

            #pragma shader_feature_local_fragment _APEX_LAP
            #pragma shader_feature_local_fragment _APEX_HQ

            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile _ EVALUATE_SH_MIXED EVALUATE_SH_VERTEX
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BLENDING
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BOX_PROJECTION
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_ATLAS
            #pragma multi_compile_fragment _ REFLECTION_PROBE_ROTATION
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile_fragment _ _DBUFFER_MRT1 _DBUFFER_MRT2 _DBUFFER_MRT3
            #pragma multi_compile_fragment _ _LIGHT_COOKIES
            #pragma multi_compile _ _LIGHT_LAYERS
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #include_with_pragmas "Packages/com.unity.render-pipelines.core/ShaderLibrary/FoveatedRenderingKeywords.hlsl"
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
            #pragma multi_compile _ LIGHTMAP_SHADOW_MIXING
            #pragma multi_compile _ SHADOWS_SHADOWMASK
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #pragma multi_compile_fragment _ DEBUG_DISPLAY
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Fog.hlsl"
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/ProbeVolumeVariants.hlsl"
            #pragma multi_compile_instancing
            #pragma instancing_options renderinglayer
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DOTS.hlsl"

            #include "ApexRoadInput.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitForwardPass.hlsl"
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On
            ColorMask R
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex DepthOnlyVertex
            #pragma fragment DepthOnlyFragment
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #pragma multi_compile_instancing
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DOTS.hlsl"
            #include "ApexRoadInput.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/DepthOnlyPass.hlsl"
            ENDHLSL
        }

        Pass
        {
            Name "DepthNormals"
            Tags { "LightMode" = "DepthNormals" }
            ZWrite On
            Cull [_Cull]
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex DepthNormalsVertex
            #pragma fragment DepthNormalsFragment
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
            // No _WRITE_SMOOTHNESS: that path needs SampleMetallicSpecGloss, and the project uses its own wet-road reflection, not URP SSR.
            #pragma multi_compile_fragment _ _GBUFFER_NORMALS_OCT
            #pragma multi_compile_instancing
            #include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DOTS.hlsl"
            #include "ApexRoadInput.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/LitDepthNormalsPass.hlsl"
            ENDHLSL
        }
    }
    Fallback "Universal Render Pipeline/Lit"
}
