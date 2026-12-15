Shader "ApexFormula/ApexBuilding"
{
    // Architectural PBR shader for circuit buildings, grandstands, pit complexes, roofs, and landmarks.
    // Provides cotangent-frame normal mapping (no vertex tangents needed), per-pixel glass vs masonry separation,
    // per-pane normal warp, 2D interior parallax depth, weathering/soot streaks, overhang AO, macro variation,
    // full Rain/Snow/Night integration, Forward+ clustering, and DepthNormals for Desktop SSAO.
    Properties
    {
        _BaseMap ("Base Map", 2D) = "white" {}
        _BaseColor ("Base Color", Color) = (1,1,1,1)
        _BumpMap ("Normal Map", 2D) = "bump" {}
        _BumpScale ("Normal Scale", Float) = 1.0
        _Metallic ("Base Metallic", Range(0,1)) = 0.0
        _Smoothness ("Base Smoothness", Range(0,1)) = 0.16
        _VertexColorTint ("Vertex Color Tint", Range(0,1)) = 1.0
        // 0 = Facade/Masonry (auto window detect), 1 = Curtain-Wall / Glass, 2 = Roof/Stone/Concrete, 3 = Architectural Metal/Steel
        _SurfaceMode ("Surface Mode", Float) = 0
        _GlassLumaMax ("Glass Luma Ceiling", Range(0,1)) = 0.34
        _GlassChromaWeight ("Cool Glass Weight", Range(0,1)) = 0.55
        _GlassSmoothness ("Glass Smoothness", Range(0,1)) = 0.90
        _GlassMetallic ("Glass Metallic", Range(0,1)) = 0.28
        _GlassTint ("Glass Reflection Tint", Color) = (0.78, 0.86, 0.94, 1)
        _InteriorDepth ("Interior Parallax Depth", Range(0,1)) = 0.65
        _DetailScale ("Micro Detail Scale", Float) = 0.85
        _DetailStrength ("Micro Detail Strength", Range(0,1)) = 0.45
        _Weathering ("Weathering Strength", Range(0,1)) = 0.45
        _MacroVar ("Macro Variation", Range(0,1)) = 0.35
        _WindowGridScale ("Window Pane Scale (xy: width,height)", Vector) = (2.2, 3.0, 0, 0)
        _RainDarken ("Rain Darken", Range(0,1)) = 0.24
        _SnowAmount ("Snow Response", Range(0,1)) = 0.85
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

        // Globals live outside UnityPerMaterial so SRP Batcher stays active across all passes.
        float _ApexBuildingWetness;
        float _ApexBuildingSnow;
        float _ApexBuildingNight;
        float _ApexBuildingQuality;

        CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST;
            float4 _BumpMap_ST;
            float4 _WindowGridScale;
            half4 _BaseColor;
            half4 _GlassTint;
            half _BumpScale;
            half _Metallic;
            half _Smoothness;
            half _VertexColorTint;
            half _SurfaceMode;
            half _GlassLumaMax;
            half _GlassChromaWeight;
            half _GlassSmoothness;
            half _GlassMetallic;
            half _InteriorDepth;
            half _DetailScale;
            half _DetailStrength;
            half _Weathering;
            half _MacroVar;
            half _RainDarken;
            half _SnowAmount;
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

        float BuildHash21(float2 p)
        {
            p = frac(p * float2(127.1, 311.7));
            p += dot(p, p + 34.23);
            return frac(p.x * p.y);
        }

        float BuildNoise2D(float2 p)
        {
            float2 i = floor(p);
            float2 f = frac(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = BuildHash21(i);
            float b = BuildHash21(i + float2(1.0, 0.0));
            float c = BuildHash21(i + float2(0.0, 1.0));
            float d = BuildHash21(i + float2(1.0, 1.0));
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
                half3 macroTint : TEXCOORD6;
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
                half macroNoise = (half)BuildNoise2D(pos.positionWS.xz * 0.055 + float2(2.3, 8.9));
                half floorNoise = (half)BuildNoise2D(float2(pos.positionWS.x * 0.04 + pos.positionWS.z * 0.04, pos.positionWS.y * 0.16));
                half macroVal = 1.0h + (macroNoise - 0.5h) * (0.14h * _MacroVar) + (floorNoise - 0.5h) * (0.06h * _MacroVar);
                half3 macroShift = half3(1.0h + (macroNoise - 0.5h) * 0.06h * _MacroVar, 1.0h, 1.0h - (macroNoise - 0.5h) * 0.06h * _MacroVar);
                output.macroTint = macroShift * macroVal;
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
                half4 baseTex = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, uvBase);
                half3 baseRgb = baseTex.rgb * _BaseColor.rgb;
                half3 vCol = lerp(half3(1.0h, 1.0h, 1.0h), saturate(input.vColor), _VertexColorTint);
                half vLuma = dot(vCol, half3(0.299h, 0.587h, 0.114h));

                // Soft-compress extreme white albedos so sunlit plaster and concrete keep tonal detail under Sunset/Day key light.
                half3 albedo = baseRgb * vCol;
                albedo = min(albedo, 0.74h) + max(albedo - 0.74h, 0.0h) * 0.42h;

                float3 posWS = input.positionWS;
                float3 viewPos = GetCameraPositionWS();
                float dist = distance(posWS, viewPos);
                half3 geoN = normalize(input.normalWS);
                half3 viewDirWS = GetWorldSpaceNormalizeViewDir(posWS);

                // Safe wall UV coordinate projected cleanly for any horizontal wall normal.
                float2 wallCoord = float2(posWS.x + posWS.z, posWS.y);
                if (abs(geoN.x) > abs(geoN.z)) wallCoord.x = posWS.z;
                else wallCoord.x = posWS.x;

                half wallMask = smoothstep(0.62h, 0.35h, abs(geoN.y));
                half baseLuma = dot(baseRgb, half3(0.2126h, 0.7152h, 0.0722h));
                half maxC = max(max(baseRgb.r, baseRgb.g), baseRgb.b);
                half minC = min(min(baseRgb.r, baseRgb.g), baseRgb.b);
                half sat = maxC - minC;

                // Mode classification: 0 Facade, 1 Curtain-Wall Glass, 2 Roof/Stone/Concrete, 3 Painted Steel/Metal
                half glassMask = 0.0h;
                half mullionMetalMask = 0.0h;
                if (_SurfaceMode < 0.5h)
                {
                    half warmGuard = smoothstep(0.14h, 0.02h, max(0.0h, baseRgb.r - baseRgb.b));
                    half darkWin = smoothstep(_GlassLumaMax + 0.08h, _GlassLumaMax - 0.10h, baseLuma) * smoothstep(0.36h, 0.14h, sat) * warmGuard;
                    half coolGlass = _GlassChromaWeight * smoothstep(0.015h, 0.075h, baseRgb.b - baseRgb.r) * smoothstep(0.68h, 0.40h, baseLuma);
                    glassMask = saturate(max(darkWin, coolGlass)) * wallMask;
                }
                else if (_SurfaceMode < 1.5h)
                {
                    half frameCheck = step(baseLuma, 0.21h) * step(sat, 0.09h);
                    mullionMetalMask = frameCheck * wallMask;
                    glassMask = (1.0h - frameCheck) * wallMask;
                }

                // Normal assembly: linear GLB normal map (when bound) + procedural architectural grain/mullion relief.
                half3 litN = geoN;
                #if defined(_NORMALMAP)
                    half3 nTS = SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, TRANSFORM_TEX(input.uv, _BumpMap)).xyz * 2.0h - 1.0h;
                    nTS.xy *= _BumpScale;
                    nTS.z = max(nTS.z, 0.20h);
                    nTS = normalize(nTS);
                    litN = PerturbNormalCotangent(posWS, geoN, uvBase, nTS);
                #endif

                half quality = saturate((half)_ApexBuildingQuality);
                half detailFade = (1.0h - (half)smoothstep(22.0, 145.0, dist)) * _DetailStrength;
                half grainVal = 0.5h;
                half gx = ddx(baseLuma);
                half gy = ddy(baseLuma);
                if (quality > 0.1h && detailFade > 0.01h)
                {
                    float gScale = _SurfaceMode > 1.5h ? 1.35 * (float)_DetailScale : 1.75 * (float)_DetailScale;
                    float2 gCoord = abs(geoN.y) > 0.55h ? posWS.xz : wallCoord;
                    float g1 = BuildNoise2D(gCoord * gScale);
                    float g2 = BuildNoise2D(gCoord * (gScale * 3.1) + float2(4.7, 9.2));
                    grainVal = (half)(g1 * 0.65 + g2 * 0.35);

                    // Screen-space luma bevels bring out brick courses, spandrels, and window frames even without normal maps.
                    half3 camR = UNITY_MATRIX_V[0].xyz;
                    half3 camU = UNITY_MATRIX_V[1].xyz;
                    half bevelWeight = lerp(1.0h, 0.25h, glassMask) * detailFade;
                    half grainSlope = (grainVal - 0.5h) * (_SurfaceMode > 2.5h ? 0.14h : 0.32h) * detailFade * (1.0h - glassMask);
                    litN = normalize(litN + camR * (-gx * 2.2h * bevelWeight + grainSlope) + camU * (-gy * 2.2h * bevelWeight - grainSlope * 0.6h));
                }

                // Macro variation across neighboring walls/blocks + subtle architectural streak weathering & overhang AO.
                albedo *= lerp(half3(1, 1, 1), input.macroTint, 1.0h - glassMask * 0.72h);

                half verticalStreak = quality > 0.1h ? (half)BuildNoise2D(float2(wallCoord.x * 0.42, posWS.y * 0.09)) : 0.5h;
                half overhangAo = smoothstep(-0.65h, 0.08h, geoN.y);
                half creviceAo = lerp(0.84h, 1.0h, grainVal);
                half weatheringMask = lerp(1.0h - (0.09h * verticalStreak * _Weathering), 1.0h, glassMask);
                albedo *= weatheringMask * lerp(1.0h, 0.90h + 0.10h * grainVal, _DetailStrength * (1.0h - glassMask));

                // Glass per-pane normal warp and recessed 2D interior parallax room depth + blinds on Desktop / High.
                half paneRand = 0.5h;
                if (glassMask > 0.02h && quality > 0.25h)
                {
                    float2 gridUV = wallCoord / max(_WindowGridScale.xy, float2(0.5, 0.5));
                    float2 cellId = floor(gridUV);
                    float2 cellF = frac(gridUV);
                    paneRand = (half)BuildHash21(cellId);
                    half paneRand2 = (half)BuildHash21(cellId + float2(11.3, 5.7));

                    // Slight per-pane glass flex (~2 deg) so neighbouring curtain-wall bays reflect sky clouds differently.
                    half warpFade = 1.0h - (half)smoothstep(80.0, 420.0, dist);
                    half3 tangentX = normalize(cross(half3(0, 1, 0), geoN) + half3(1e-4h, 0, 0));
                    half3 paneN = normalize(geoN + tangentX * ((paneRand - 0.5h) * 0.07h) + half3(0, 1, 0) * ((paneRand2 - 0.5h) * 0.05h));
                    litN = normalize(lerp(litN, paneN, glassMask * 0.85h * warpFade * quality));

                    // Fake interior parallax box: recessed ceiling slab, vertical Venetian blind depth, and room shade.
                    if (_InteriorDepth > 0.01h)
                    {
                        half depthFade = (1.0h - (half)smoothstep(45.0, 260.0, dist)) * glassMask * _InteriorDepth * quality;
                        half2 parOffset = half2(dot(viewDirWS, tangentX), viewDirWS.y) * 0.38h;
                        half2 roomUV = saturate(cellF - parOffset);
                        half blinds = 0.82h + 0.18h * (half)sin(roomUV.y * 38.0);
                        half roomSlab = smoothstep(0.08h, 0.35h, roomUV.y) * smoothstep(0.96h, 0.72h, roomUV.y);
                        half3 roomTint = lerp(half3(0.08h, 0.10h, 0.13h), half3(0.18h, 0.19h, 0.21h), paneRand2) * blinds * lerp(0.55h, 1.0h, roomSlab);
                        albedo = lerp(albedo, lerp(albedo * 0.65h, roomTint * 1.15h, 0.55h), depthFade);
                    }
                }

                // Base PBR roughness/metallic per archetype separated between glazing, frames, and masonry/metal.
                half masonrySmooth = saturate(_Smoothness + (grainVal - 0.5h) * 0.12h * _DetailStrength);
                half smoothVal = masonrySmooth;
                half metalVal = _Metallic;

                if (glassMask > 0.01h)
                {
                    albedo = lerp(albedo, albedo * _GlassTint.rgb, glassMask * 0.45h);
                    smoothVal = lerp(smoothVal, _GlassSmoothness, glassMask);
                    metalVal = lerp(metalVal, _GlassMetallic, glassMask);
                }
                if (mullionMetalMask > 0.01h)
                {
                    smoothVal = lerp(smoothVal, 0.50h, mullionMetalMask);
                    metalVal = lerp(metalVal, 0.62h, mullionMetalMask);
                }

                // Weathering response: Rain wet walls & roofs, Snow accumulation on roofs & ledges, Night matte control.
                half wetness = saturate((half)_ApexBuildingWetness);
                if (wetness > 0.001h)
                {
                    half porous = 1.0h - saturate(glassMask + mullionMetalMask * 0.6h);
                    half roofWet = smoothstep(0.35h, 0.85h, geoN.y);
                    half wallWetStreak = saturate(verticalStreak * 1.35h - 0.25h) * wallMask;
                    albedo *= lerp(1.0h, 1.0h - _RainDarken * (0.65h + 0.35h * roofWet), wetness * porous);
                    half wetSmoothBoost = (0.28h * roofWet + 0.18h * wallWetStreak + 0.08h) * wetness * porous;
                    smoothVal = saturate(max(smoothVal, smoothVal + wetSmoothBoost));
                    smoothVal = lerp(smoothVal, 0.96h, glassMask * wetness);
                }

                half snowFrac = saturate((half)_ApexBuildingSnow) * _SnowAmount;
                if (snowFrac > 0.001h)
                {
                    half roofCap = smoothstep(0.36h, 0.78h, geoN.y);
                    half snowVar = 0.80h + 0.25h * (half)BuildNoise2D(posWS.xz * 0.22);
                    half snowMask = saturate(snowFrac * roofCap * snowVar);
                    albedo = lerp(albedo, half3(0.86h, 0.90h, 0.95h), snowMask);
                    smoothVal = lerp(smoothVal, 0.36h, snowMask);
                    metalVal = lerp(metalVal, 0.0h, snowMask);
                }

                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN) && !defined(_SURFACE_TYPE_TRANSPARENT)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(posWS);
                #endif

                SurfaceData surface = (SurfaceData)0;
                surface.albedo = albedo;
                surface.alpha = 1.0h;
                surface.metallic = saturate(metalVal);
                surface.smoothness = saturate(smoothVal);
                surface.occlusion = lerp(0.58h, 1.0h, vLuma) * lerp(0.68h, 1.0h, overhangAo) * lerp(1.0h, creviceAo, _Weathering);
                surface.normalTS = half3(0, 0, 1);
                surface.emission = half3(0, 0, 0);

                InputData lighting = (InputData)0;
                lighting.positionWS = posWS;
                lighting.normalWS = litN;
                lighting.viewDirectionWS = viewDirWS;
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

                // December 11 2026 night pass. At full Night (not Singapore's 0.34 sunset) the default reflection is the
                // car's floodlight cube, lamp banks at track height. Tower glass mirrored those banks pane by pane (the
                // per-pane warp above), a white checkerboard high over the circuit where no floodlight faces it. Glass
                // keeps under a fifth of it; the night Fresnel tint below stays.
                half nightFull = saturate(((half)_ApexBuildingNight - 0.5h) * 2.0h);
                surface.occlusion *= lerp(1.0h, 0.18h, glassMask * nightFull);

                half4 color = UniversalFragmentPBR(lighting, surface);

                // Subtle grazing sky/sunset Fresnel boost on architectural glass without brightening matte masonry.
                if (glassMask > 0.02h)
                {
                    half nightMix = saturate((half)_ApexBuildingNight);
                    half fresnel = pow(saturate(1.0h - saturate(dot(litN, viewDirWS))), 4.0h);
                    half sunsetFactor = 1.0h - smoothstep(0.08h, 0.35h, _MainLightPosition.y);
                    half3 fresnelTint = lerp(half3(0.10h, 0.13h, 0.18h), half3(0.22h, 0.15h, 0.09h), sunsetFactor * (1.0h - nightMix));
                    color.rgb += fresnelTint * fresnel * glassMask * (0.65h + 0.35h * paneRand) * (1.0h - 0.55h * nightMix);
                }

                // Floodlights aim at the track: a facade takes their spill near street level and falls dark above the
                // fixtures (about 10 to 25 m over the road), where only its own lit windows (the additive overlay drawn
                // after this pass) and the sky glow remain. Before, every storey was lit alike: daylight under a night
                // sky. The camera stands for the road height (chase and cockpit views sit 1 to 3 m above it).
                if (nightFull > 0.001h)
                {
                    float aboveRoad = posWS.y - (_WorldSpaceCameraPos.y - 2.0);
                    color.rgb *= lerp(1.0h, 0.24h, (half)smoothstep(8.0, 28.0, aboveRoad) * nightFull);
                }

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
