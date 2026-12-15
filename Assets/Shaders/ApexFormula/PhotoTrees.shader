Shader "ApexFormula/PhotoTrees"
{
    // December 10 2026 (photo trees, SilverstoneGP first). Alpha-tested photo cards, camera-facing billboards and
    // re-textured ribbons from one 4096 atlas. One crown normal per tree from a ray-plane point, so every card of a
    // tree shades the same at the same pixel. One atlas fetch, one SampleSH, one shadow lookup per pixel.
    // No ShadowCaster pass (the trees cast no real-time shadow; contact and sun decals stand in). No _BaseMap,
    // _MainTex or baseColorTexture property, so F1ForestEnhancer, F1CircuitPBRManager and F1BuildingEnhancer skip it.
    // Alpha test is always on. The keyword list is MobileFoliage's ForwardLit list; no local or run-time keywords.
    Properties
    {
        [NoScaleOffset] _PhotoAtlas ("Photo atlas", 2D) = "white" {}
        _Cutoff ("Alpha cutoff", Range(0,1)) = 0.42
        [HideInInspector] _AlphaToMask ("Alpha to coverage", Float) = 0
        _FarAlphaBoost ("Far alpha boost", Range(0,1)) = 0.10
        _EdgeFade ("Edge-on card fade", Range(0,1)) = 1
    }
    SubShader
    {
        Tags { "RenderType"="TransparentCutout" "Queue"="AlphaTest" "RenderPipeline"="UniversalPipeline" }
        Cull Off
        HLSLINCLUDE
        #ifndef _ALPHATEST_ON
            #define _ALPHATEST_ON 1
        #endif
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
        TEXTURE2D(_PhotoAtlas); SAMPLER(sampler_PhotoAtlas);
        // Globals kept outside UnityPerMaterial so SRP Batcher state remains intact.
        // Set by F1ForestEnhancer.ApplyBreeze for every circuit (shared with MobileFoliage).
        float _ApexFoliageWind;
        float _ApexFoliageWetness;
        float _ApexFoliageSnow;
        float _ApexFoliageNight;
        float4 _ApexWindDirection;
        // Set by F1PhotoTreesRuntime per weather (spec section 7).
        // x SkyGain, y SunGain, z SunChroma, w Through.
        float4 _ApexPhotoTreeLight;
        // x ShadeCool, y UpLean, z Wrap.
        float4 _ApexPhotoTreeLight2;
        CBUFFER_START(UnityPerMaterial)
            half _Cutoff, _AlphaToMask, _FarAlphaBoost, _EdgeFade;
        CBUFFER_END

        struct Attributes
        {
            float4 positionOS : POSITION;   // billboards store the pivot
            float3 normalOS : NORMAL;       // card plane normal; (0,1,0) for billboards; ribbon normal
            half4 color : COLOR;            // rgb tint; a = sway weight
            float2 uv0 : TEXCOORD0;         // atlas UV
            float4 uv1 : TEXCOORD1;         // xyz crown centre minus vertex position; w horizontal crown radius
            float4 uv2 : TEXCOORD2;         // xy billboard corner offset (m); z vertical crown radius; w kind
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };

        // What the shared vertex function hands each pass (not an interpolator struct).
        struct PhotoTreeVertexData
        {
            float4 positionCS;
            float3 positionWS;
            float3 crownWS;     // crown centre C, world space, before wind
            half3 cardNormalWS; // stored normal in world space
            half4 color;
            float2 uv;
            float2 radii;       // x Rh, y Rv
            float kind;         // 0 tree card, 1 billboard, 2 ribbon, 3 shrub card
        };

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

        // Kind tests on the interpolated kind (constant over a triangle). Float compares only.
        bool PhotoTreeIsBillboard(float kind) { return abs(kind - 1.0) < 0.5; }
        bool PhotoTreeIsRibbon(float kind) { return abs(kind - 2.0) < 0.5; }
        bool PhotoTreeIsCard(float kind) { return kind < 0.5 || kind > 2.5; }   // kinds 0 and 3

        // Light globals with a safe default if the runtime has not set them yet (all zero = never set).
        float4 PhotoTreeLight()
        {
            return any(_ApexPhotoTreeLight != 0.0) ? _ApexPhotoTreeLight : float4(1.0, 1.0, 1.0, 0.30);
        }
        float4 PhotoTreeLight2()
        {
            return any(_ApexPhotoTreeLight2 != 0.0) ? _ApexPhotoTreeLight2 : float4(0.5, 0.25, 0.5, 0.0);
        }

        // The one shared vertex function: billboard expansion and wind. Used by ForwardLit, DepthOnly and DepthNormals.
        PhotoTreeVertexData PhotoTreeVertex(Attributes input)
        {
            PhotoTreeVertexData o = (PhotoTreeVertexData)0;
            float kind = input.uv2.w;
            float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
            // Crown centre C = vertex position + uv1.xyz (billboards: pivot + offset, before the corner expansion).
            float3 crownWS = TransformObjectToWorld(input.positionOS.xyz + input.uv1.xyz);
            if (PhotoTreeIsBillboard(kind))
            {
                float2 toCam = GetCameraPositionWS().xz - positionWS.xz;
                float2 h = toCam * rsqrt(max(dot(toCam, toCam), 1e-8));
                float3 right = float3(h.y, 0.0, -h.x);
                positionWS += right * input.uv2.x + float3(0.0, 1.0, 0.0) * input.uv2.y;
            }
            // Wind: .5 x FoliageWind(C, 1) x colour.a for cards (billboards carry a = 0); FoliageWind(P, 1) for ribbons.
            float3 windAt = PhotoTreeIsRibbon(kind) ? positionWS : crownWS;
            positionWS += 0.5 * FoliageWind(windAt, 1.0h) * (float)input.color.a;

            o.positionWS = positionWS;
            o.positionCS = TransformWorldToHClip(positionWS);
            o.crownWS = crownWS;
            o.cardNormalWS = (half3)TransformObjectToWorldNormal(input.normalOS);
            o.color = input.color;
            o.uv = input.uv0;
            o.radii = float2(input.uv1.w, input.uv2.z);
            o.kind = kind;
            return o;
        }

        // Fixed per-pixel interleaved gradient noise (not time-varying).
        half PhotoTreeIGN(float2 pixel)
        {
            return (half)frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
        }

        // (1) and (2): boosted atlas alpha and the edge-on cutoff. Shared by all three passes.
        half PhotoTreeBoostedAlpha(half atlasAlpha, float dist)
        {
            return atlasAlpha * (1.0h + _FarAlphaBoost * (half)saturate((dist - 40.0) / 160.0));
        }
        half PhotoTreeCutoff(half3 cardNormalWS, half3 viewDirWS, float kind)
        {
            half cutoff = _Cutoff;
            if (PhotoTreeIsCard(kind))
            {
                half facing = abs(dot(normalize(cardNormalWS), viewDirWS));
                cutoff = lerp(_Cutoff, 1.0h, _EdgeFade * (1.0h - smoothstep(0.12h, 0.35h, facing)));
            }
            return cutoff;
        }

        // (5) Crown normal. Kinds 0, 1, 3: from the point X where the pixel's view ray meets the plane through C that
        // faces the camera, so all cards of one tree give the same normal at the same pixel. Ribbons: the stored
        // normal with its horizontal part turned toward the camera. Both plus UpLean. r is the crown radius fraction.
        half3 PhotoTreeNormal(float3 positionWS, float3 crownWS, half3 cardNormalWS, float2 radii, float kind, out float r)
        {
            float3 camPos = GetCameraPositionWS();
            float3 up = float3(0.0, 1.0, 0.0);
            half upLean = (half)PhotoTreeLight2().y;
            r = 0.0;
            float3 N;
            if (PhotoTreeIsRibbon(kind))
            {
                float3 sn = normalize((float3)cardNormalWS);
                float2 hz = sn.xz;
                if (dot(hz, camPos.xz - positionWS.xz) < 0.0) hz = -hz;
                N = float3(hz.x, sn.y, hz.y);
            }
            else
            {
                float2 toCam = camPos.xz - crownWS.xz;
                float2 nh = toCam * rsqrt(max(dot(toCam, toCam), 1e-8));
                float3 n = float3(nh.x, 0.0, nh.y);
                float3 right = float3(n.z, 0.0, -n.x);
                float3 rayDir = normalize(positionWS - camPos);
                float denom = min(dot(rayDir, n), -1e-3);
                float t = dot(crownWS - camPos, n) / denom;
                float3 X = camPos + rayDir * t;
                float u = dot(X - crownWS, right) / max(radii.x, 1e-3);
                float v = (X.y - crownWS.y) / max(radii.y, 1e-3);
                r = sqrt(u * u + v * v);
                float3 Ne = normalize(right * u + up * v + n * (sqrt(saturate(1.0 - r * r)) + 0.15));
                float3 Nt = normalize(n + right * clamp(u, -1.0, 1.0) * 0.6 + up * 0.1);
                N = normalize(lerp(Ne, Nt, saturate((-0.9 - v) / 0.3)));
            }
            return (half3)normalize(N + up * upLean);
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
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float4 uvRadii : TEXCOORD0;          // xy atlas uv, z Rh, w Rv
                float4 positionWSKind : TEXCOORD1;   // xyz world position, w kind
                float3 crownWS : TEXCOORD2;
                half3 cardNormalWS : TEXCOORD3;
                half3 tint : TEXCOORD4;
                half4 fogAndVertexLight : TEXCOORD5;
                float4 shadowCoord : TEXCOORD6;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                PhotoTreeVertexData d = PhotoTreeVertex(input);
                output.positionCS = d.positionCS;
                output.uvRadii = float4(d.uv, d.radii);
                output.positionWSKind = float4(d.positionWS, d.kind);
                output.crownWS = d.crownWS;
                output.cardNormalWS = d.cardNormalWS;
                output.tint = d.color.rgb;
                // Additional lights per vertex only (Forward+ adds none), on the crown normal at this vertex.
                float rV;
                half3 vertexN = PhotoTreeNormal(d.positionWS, d.crownWS, d.cardNormalWS, d.radii, d.kind, rV);
                output.fogAndVertexLight = half4(ComputeFogFactor(d.positionCS.z), VertexLighting(d.positionWS, vertexN));
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
                    output.shadowCoord = ComputeScreenPos(d.positionCS);
                #else
                    output.shadowCoord = float4(0, 0, 0, 0);
                #endif
                return output;
            }
            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float3 positionWS = input.positionWSKind.xyz;
                float kind = input.positionWSKind.w;
                float3 toCamera = GetCameraPositionWS() - positionWS;
                float dist = length(toCamera);
                half3 viewDirWS = (half3)(toCamera / max(dist, 1e-4));

                half4 atlas = SAMPLE_TEXTURE2D(_PhotoAtlas, sampler_PhotoAtlas, input.uvRadii.xy);
                // (1) Alpha boost, (2) edge-on fade, (3) coverage.
                half a = PhotoTreeBoostedAlpha(atlas.a, dist);
                half cutoff = PhotoTreeCutoff(input.cardNormalWS, viewDirWS, kind);
                half alpha = 1.0h;
                if (_AlphaToMask > 0.5h)
                {
                    alpha = saturate((a - cutoff) / max(fwidth(a), 0.0001h) + 0.5h + (PhotoTreeIGN(input.positionCS.xy) - 0.5h) * 0.25h);
                    clip(alpha - 0.01h);
                }
                else clip(a - cutoff);

                // (5) Crown normal.
                float r;
                half3 N = PhotoTreeNormal(positionWS, input.crownWS, input.cardNormalWS, input.uvRadii.zw, kind, r);
                half3 normal = N;
                half3 canopy = N;
                half canopyAo = 1.0h;   // no baked canopy AO on photo cards

                // (4) Albedo, rain, snow.
                half4 albedo = half4(atlas.rgb * input.tint, alpha);
                half wetness = saturate((half)_ApexFoliageWetness);
                if (wetness > 0.001h)
                {
                    half luma = dot(albedo.rgb, half3(0.2126h, 0.7152h, 0.0722h));
                    half3 sat = lerp(half3(luma, luma, luma), albedo.rgb, 1.15h);
                    albedo.rgb = lerp(albedo.rgb, sat * 0.74h, wetness);
                }
                half snowFrac = saturate((half)_ApexFoliageSnow);
                if (snowFrac > 0.001h)
                {
                    half patchSnow = 0.78h + 0.32h * (half)FoliageNoise2D(positionWS.xz * 0.28 + float2(3.1, 5.7));
                    half snowMask = saturate(snowFrac * patchSnow * smoothstep(0.45h, 0.88h, N.y)) * 0.74h;
                    albedo.rgb = lerp(albedo.rgb, half3(0.84h, 0.88h, 0.94h), snowMask);
                }

                // (6) Light. One shadow fetch.
                #if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
                    float4 shadowCoord = input.shadowCoord;
                #else
                    float4 shadowCoord = TransformWorldToShadowCoord(positionWS);
                #endif
                float4 light1 = PhotoTreeLight();
                float4 light2 = PhotoTreeLight2();
                half skyGain = (half)light1.x;
                half sunGain = (half)light1.y;
                half sunChroma = (half)light1.z;
                half throughGain = (half)light1.w;
                half shadeCool = (half)light2.x;
                half wrapAmt = (half)light2.z;

                // Still one shadow fetch. The positionWS overload adds URP's shadow-distance fade (as on the grass and
                // ground), so a shadow on the crowns fades out at 60 m (phone) or 160 m (desktop) instead of ending in a
                // hard line. No shadow mask or cookie keyword is compiled, so nothing else changes.
                Light s = GetMainLight(shadowCoord, positionWS, half4(1.0h, 1.0h, 1.0h, 1.0h));
                half3 L = s.direction;
                half sunLuma = dot(s.color, half3(0.2126h, 0.7152h, 0.0722h));
                // distanceAttenuation is 1 unless the renderer is culled from the light (URP culling mask).
                half3 sunC = lerp(half3(sunLuma, sunLuma, sunLuma), (half3)s.color, sunChroma) * sunGain * (half)s.distanceAttenuation;
                half sh = s.shadowAttenuation;
                half wrap = saturate((dot(N, L) + wrapAmt) / (1.0h + wrapAmt));
                half3 sky = SampleSH(N) * skyGain * lerp(half3(1.0h, 1.0h, 1.0h), half3(0.90h, 0.97h, 1.12h), shadeCool * (1.0h - wrap * sh));
                #if defined(_SCREEN_SPACE_OCCLUSION)
                    AmbientOcclusionFactor ao = GetScreenSpaceAmbientOcclusion(GetNormalizedScreenSpaceUV(input.positionCS));
                    sky *= ao.indirectAmbientOcclusion;
                #endif
                half3 through = half3(0.0h, 0.0h, 0.0h);
                if (!PhotoTreeIsRibbon(kind))
                {
                    half backView = pow(saturate(dot(-viewDirWS, L)), 4.0h);
                    // Leaves only (lead fix, December 10): graded leaves are green (linear g/r about 1.4), bark and the
                    // birch stem are grey-brown or white (g/r at most about 1), so the trunk no longer glows like the
                    // leaf rim when the low sun is behind the tree.
                    half leafy = smoothstep(1.02h, 1.20h, albedo.g / max(albedo.r, 0.004h));
                    through = half3(0.85h, 1.10h, 0.45h) * sunC * sh * throughGain * saturate(-dot(N, L)) * backView
                            * (half)smoothstep(0.55, 1.0, r) * leafy;
                }
                half4 color = half4(albedo.rgb * (sky + sunC * sh * wrap + through + input.fogAndVertexLight.yzw), alpha);

                // Night: MobileFoliage's night glow (its lines 356-363), with canopy = normal = N.
                InputData lighting = (InputData)0;
                lighting.viewDirectionWS = viewDirWS;
                lighting.fogCoord = input.fogAndVertexLight.x;
                half nightMix = saturate((half)_ApexFoliageNight);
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
                float4 positionWSKind : TEXCOORD1;
                half3 cardNormalWS : TEXCOORD2;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            DepthVaryings DepthVert(Attributes input)
            {
                DepthVaryings output = (DepthVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                PhotoTreeVertexData d = PhotoTreeVertex(input);
                output.positionCS = d.positionCS;
                output.uv = d.uv;
                output.positionWSKind = float4(d.positionWS, d.kind);
                output.cardNormalWS = d.cardNormalWS;
                return output;
            }
            half4 DepthFrag(DepthVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                float3 toCamera = GetCameraPositionWS() - input.positionWSKind.xyz;
                float dist = length(toCamera);
                half3 viewDirWS = (half3)(toCamera / max(dist, 1e-4));
                half a = PhotoTreeBoostedAlpha(SAMPLE_TEXTURE2D(_PhotoAtlas, sampler_PhotoAtlas, input.uv).a, dist);
                clip(a - PhotoTreeCutoff(input.cardNormalWS, viewDirWS, input.positionWSKind.w));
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
                float4 uvRadii : TEXCOORD0;
                float4 positionWSKind : TEXCOORD1;
                float3 crownWS : TEXCOORD2;
                half3 cardNormalWS : TEXCOORD3;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };
            NormVaryings NormVert(Attributes input)
            {
                NormVaryings output = (NormVaryings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                PhotoTreeVertexData d = PhotoTreeVertex(input);
                output.positionCS = d.positionCS;
                output.uvRadii = float4(d.uv, d.radii);
                output.positionWSKind = float4(d.positionWS, d.kind);
                output.crownWS = d.crownWS;
                output.cardNormalWS = d.cardNormalWS;
                return output;
            }
            half4 NormFrag(NormVaryings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);
                float3 positionWS = input.positionWSKind.xyz;
                float kind = input.positionWSKind.w;
                float3 toCamera = GetCameraPositionWS() - positionWS;
                float dist = length(toCamera);
                half3 viewDirWS = (half3)(toCamera / max(dist, 1e-4));
                half a = PhotoTreeBoostedAlpha(SAMPLE_TEXTURE2D(_PhotoAtlas, sampler_PhotoAtlas, input.uvRadii.xy).a, dist);
                clip(a - PhotoTreeCutoff(input.cardNormalWS, viewDirWS, kind));
                float r;
                half3 N = PhotoTreeNormal(positionWS, input.crownWS, input.cardNormalWS, input.uvRadii.zw, kind, r);
                return half4(N, 0.0h);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
