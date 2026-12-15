using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using ApexFormula.DubaiCircuit;

namespace ApexFormula.Editor
{
    [InitializeOnLoad]
    public static class DubaiCircuitPreviewSetup
    {
        private const string GlbAssetPath = "Assets/Models/Circuits/DubaiCircuit/dubai_circuit.glb";
        private const string TexDirPath = "Assets/Models/Circuits/DubaiCircuit/MobileTextures";
        private const string RoadLayersDirPath = "Assets/Resources/ApexFormula/Graphics/RoadLayers";
        private const string RouteJsonPath = "Assets/Resources/ApexFormula/Circuits/Routes/DubaiCircuit.json";
        private const string ScenePath = "Assets/Scenes/DubaiCircuit.unity";
        private const string ProfileAssetPath = "Assets/Settings/DubaiCircuitTwilightProfile.asset";
        private const string SkyboxAssetPath = "Assets/Settings/DubaiCircuitTwilightSky.mat";
        private const string MaterialsDirPath = "Assets/Materials/DubaiCircuit";
        private const string SceneVersionPath = "Assets/Settings/DubaiCircuitSceneVersion.txt";
        private const string TargetSceneVersion = "2";
        private const float LapLengthMeters = 5271.2f;

        static DubaiCircuitPreviewSetup()
        {
            EditorApplication.delayCall += AutoBuildIfNeeded;
        }

        private static void AutoBuildIfNeeded()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) return;
            if (AssetDatabase.LoadAssetAtPath<GameObject>(GlbAssetPath) == null) return;

            string currentVer = File.Exists(SceneVersionPath) ? File.ReadAllText(SceneVersionPath).Trim() : "";
            if (!File.Exists(ScenePath) || currentVer != TargetSceneVersion)
            {
                BuildAndOpenPreviewScene();
                RunSafetyAudit();
            }
        }

        [Serializable]
        private class RouteRoles
        {
            public Vec3[] routePoints;
            public Vec3 gridPosition;
            public Vec3 gridForward;
            public float gridSlotSpacing = 8f;
            public float gridHalfWidth = 2.3f;
            public string[] roadMaterials;
            public string[] groundMaterials;
            public string[] barrierMaterials;
            public string[] ignoreMaterials;
        }

        [Serializable]
        private struct Vec3
        {
            public float x, y, z;
            public Vector3 ToV3() => new Vector3(x, y, z);
        }

        [MenuItem("ApexFormula/Dubai Circuit/Build & Open Preview Scene")]
        public static void BuildAndOpenPreviewScene()
        {
            ConfigureTextures();

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(GlbAssetPath);
            if (prefab == null)
            {
                Debug.LogError($"[DubaiCircuit] Could not load GLB prefab at {GlbAssetPath}. Ensure glTFast is imported.");
                return;
            }

            var root = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            root.name = "DubaiCircuit";
            root.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);

            var roles = LoadRouteRoles();
            Material canopyMat = ApplyProductionShadersAndColliders(root, roles);
            SetupAbuDhabiTwilightAtmosphere();
            CreateInspectionCameras();

            var gizmoHost = new GameObject("DubaiCircuit_Gizmos");
            gizmoHost.AddComponent<DubaiCircuitRouteGizmo>();
            var shaderGlobals = gizmoHost.AddComponent<DubaiCircuitShaderGlobals>();
            shaderGlobals.hotelCanopyMaterial = canopyMat;

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath) ?? "Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            RegisterSceneInBuildSettings(ScenePath);

            Directory.CreateDirectory(Path.GetDirectoryName(SceneVersionPath) ?? "Assets/Settings");
            File.WriteAllText(SceneVersionPath, TargetSceneVersion);

            if (SceneView.lastActiveSceneView != null)
            {
                SceneView.lastActiveSceneView.LookAt(
                    new Vector3(15f, 4f, 0f),
                    Quaternion.Euler(18f, 75f, 0f),
                    95f);
            }

            Debug.Log("[DubaiCircuit] Photorealistic preview scene (v" + TargetSceneVersion + ") built and saved to " + ScenePath);
        }

        private static void RegisterSceneInBuildSettings(string scenePath)
        {
            var list = new List<EditorBuildSettingsScene>
            {
                new EditorBuildSettingsScene(scenePath, true)
            };
            foreach (var existing in EditorBuildSettings.scenes)
            {
                if (!string.Equals(existing.path, scenePath, StringComparison.OrdinalIgnoreCase))
                {
                    list.Add(existing);
                }
            }
            EditorBuildSettings.scenes = list.ToArray();
        }

        private static void ConfigureTextures()
        {
            bool changed = false;

            if (Directory.Exists(TexDirPath))
            {
                foreach (var f in Directory.GetFiles(TexDirPath, "*.png", SearchOption.TopDirectoryOnly))
                {
                    string assetPath = f.Replace("\\", "/");
                    var imp = AssetImporter.GetAtPath(assetPath) as TextureImporter;
                    if (imp == null) continue;
                    string name = Path.GetFileName(assetPath).ToLowerInvariant();
                    bool isSrgb = name.StartsWith("srgb_");
                    int targetMax = name.Contains("_2k") ? 2048 : 1024;
                    bool preserveCov = name.Contains("foliage") || name.Contains("crowd") || name.Contains("fence");
                    int targetAniso = (name.Contains("asphalt") || name.Contains("kerb") || name.Contains("runoff") ||
                                       name.Contains("banner") || name.Contains("brake") || name.Contains("pit_sign") ||
                                       name.Contains("garage") || name.Contains("facade") || name.Contains("hotel") ||
                                       name.Contains("pitdecals") || name.Contains("grid_marks")) ? 8 : 2;

                    bool needs = imp.sRGBTexture != isSrgb ||
                                 imp.textureType != TextureImporterType.Default ||
                                 imp.maxTextureSize != targetMax ||
                                 imp.mipMapsPreserveCoverage != preserveCov ||
                                 imp.anisoLevel != targetAniso;
                    if (needs)
                    {
                        imp.textureType = TextureImporterType.Default;
                        imp.sRGBTexture = isSrgb;
                        imp.maxTextureSize = targetMax;
                        imp.mipmapEnabled = true;
                        imp.mipMapsPreserveCoverage = preserveCov;
                        if (preserveCov) imp.alphaTestReferenceValue = 0.5f;
                        imp.anisoLevel = targetAniso;
                        imp.SaveAndReimport();
                        changed = true;
                    }
                }
            }

            if (Directory.Exists(RoadLayersDirPath))
            {
                foreach (var f in Directory.GetFiles(RoadLayersDirPath, "*.png", SearchOption.TopDirectoryOnly))
                {
                    string assetPath = f.Replace("\\", "/");
                    var imp = AssetImporter.GetAtPath(assetPath) as TextureImporter;
                    if (imp == null) continue;
                    string name = Path.GetFileName(assetPath).ToLowerInvariant();

                    // ApexRoadSurface / ApexTrackSurface use UnpackNormalScale on _RoadMicroN & _BumpMap -> must be NormalMap!
                    bool isNormalMap = name.Contains("_normal");
                    bool isSrgb = !isNormalMap && (name.Contains("grassmacro") || name.Contains("backdrop_detail"));
                    TextureImporterType targetType = isNormalMap ? TextureImporterType.NormalMap : TextureImporterType.Default;
                    TextureWrapMode wrapU = name.Contains("_lap") ? TextureWrapMode.Clamp : TextureWrapMode.Repeat;
                    int targetMax = name.Contains("_lap") ? 8192 : 2048;

                    bool needs = imp.textureType != targetType ||
                                 imp.sRGBTexture != isSrgb ||
                                 imp.wrapModeU != wrapU ||
                                 imp.maxTextureSize < targetMax;
                    if (needs)
                    {
                        imp.textureType = targetType;
                        imp.sRGBTexture = isSrgb;
                        imp.wrapModeU = wrapU;
                        imp.wrapModeV = TextureWrapMode.Repeat;
                        imp.maxTextureSize = targetMax;
                        imp.mipmapEnabled = true;
                        imp.anisoLevel = 8;
                        imp.SaveAndReimport();
                        changed = true;
                    }
                }
            }

            if (changed) AssetDatabase.Refresh();
        }

        private static RouteRoles LoadRouteRoles()
        {
            if (!File.Exists(RouteJsonPath)) return null;
            return JsonUtility.FromJson<RouteRoles>(File.ReadAllText(RouteJsonPath));
        }

        private static Texture2D Tex(string relPath) => AssetDatabase.LoadAssetAtPath<Texture2D>(relPath);
        private static Texture2D MobTex(string file) => Tex($"{TexDirPath}/{file}");
        private static Texture2D LayerTex(string file) => Tex($"{RoadLayersDirPath}/{file}");

        private static Material CreateOrLoadMatAsset(string matName, Shader shader)
        {
            Directory.CreateDirectory(MaterialsDirPath);
            string path = $"{MaterialsDirPath}/{matName}.mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat == null)
            {
                mat = new Material(shader);
                mat.name = matName;
                AssetDatabase.CreateAsset(mat, path);
            }
            else if (mat.shader != shader)
            {
                mat.shader = shader;
            }
            return mat;
        }

        private static Material ApplyProductionShadersAndColliders(GameObject root, RouteRoles roles)
        {
            var roadSet = new HashSet<string>(roles?.roadMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);
            var groundSet = new HashSet<string>(roles?.groundMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);
            var barrierSet = new HashSet<string>(roles?.barrierMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);

            Shader shRoad = Shader.Find("ApexFormula/RoadSurface");
            Shader shTrack = Shader.Find("ApexFormula/TrackSurface");
            Shader shBld = Shader.Find("ApexFormula/ApexBuilding");
            Shader shCrowd = Shader.Find("ApexFormula/MobileCrowd");
            Shader shFoliage = Shader.Find("ApexFormula/MobileFoliage");
            Shader shBark = Shader.Find("ApexFormula/MobileBark");
            Shader shGrass = Shader.Find("ApexFormula/MobileGrass");
            Shader shWater = Shader.Find("ApexFormula/MobileWater");
            Shader shBackdrop = Shader.Find("ApexFormula/BackdropTerrain");
            Shader shUrpLit = Shader.Find("Universal Render Pipeline/Lit");

            Texture2D roadLap = LayerTex("DubaiCircuit_lap.png");
            Texture2D roadMicro = LayerTex("RoadMicro_a.png");
            Texture2D roadMicroN = LayerTex("RoadMicro_normal.png");
            Texture2D roadMid = LayerTex("RoadMid.png");
            Texture2D grimeMap = LayerTex("Grime.png");
            Texture2D grassMacro = LayerTex("GrassMacro.png");
            Texture2D backdropDetail = LayerTex("DubaiCircuit_backdrop_detail.png");

            Vector4 dustColor = new Vector4(0.295f, 0.265f, 0.215f, 1f);
            var upgradedMats = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);
            Material canopyMat = null;

            Material UpgradeMaterial(Material src)
            {
                if (src == null) return null;
                string mn = src.name;
                if (upgradedMats.TryGetValue(mn, out Material cached)) return cached;

                Texture baseTex = src.HasProperty("baseColorTexture") ? src.GetTexture("baseColorTexture")
                                : (src.HasProperty("_BaseMap") ? src.GetTexture("_BaseMap") : null);
                Texture bumpTex = src.HasProperty("normalTexture") ? src.GetTexture("normalTexture")
                                : (src.HasProperty("_BumpMap") ? src.GetTexture("_BumpMap") : null);
                Color baseCol = src.HasProperty("baseColorFactor") ? src.GetColor("baseColorFactor")
                              : (src.HasProperty("_BaseColor") ? src.GetColor("_BaseColor") : Color.white);

                Material mat = src;

                // 1. Road & Runoff Asphalt -> ApexFormula/RoadSurface
                if ((mn == "Dubai_Asphalt" || mn == "Dubai_PitLane" || mn == "Dubai_RunOff" || mn == "Dubai_RunOffStripe" || mn == "Dubai_StreetAsphalt") && shRoad != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shRoad);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetTexture("_RoadMicro", roadMicro);
                    mat.SetTexture("_RoadMicroN", roadMicroN);
                    mat.SetTexture("_RoadMid", roadMid);
                    mat.SetTexture("_RoadLap", roadLap);
                    mat.SetFloat("_LapV", 8.0f / LapLengthMeters);
                    mat.SetFloat("_MicroTile", 2.0f);
                    mat.SetFloat("_MicroTile2", 7.34f);
                    mat.SetFloat("_MidTile", 6.0f);
                    mat.SetFloat("_Smoothness", mn == "Dubai_Asphalt" ? 0.22f : 0.18f);
                    mat.SetFloat("_DetailNormalMapScale", 0.90f);
                    mat.SetFloat("_RoadGain", 1.02f);
                    mat.SetVector("_DustColor", dustColor);
                    mat.EnableKeyword("_APEX_HQ");
                    if (mn == "Dubai_Asphalt") mat.EnableKeyword("_APEX_LAP");
                    else mat.DisableKeyword("_APEX_LAP");
                }
                // 2. Kerbs & Barriers -> ApexFormula/TrackSurface
                else if ((mn == "Dubai_Kerb" || mn == "Dubai_ConcreteBarrier" || mn == "Dubai_Tyres" || mn == "Dubai_TunnelWall" || mn == "Dubai_Armco") && shTrack != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shTrack);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    string prefix = mn == "Dubai_Kerb" ? "kerb" : (mn == "Dubai_ConcreteBarrier" ? "wall" : (mn == "Dubai_Tyres" ? "foam" : (mn == "Dubai_TunnelWall" ? "tunnel" : "armco")));
                    mat.SetTexture("_BumpMap", LayerTex($"DubaiCircuit_{prefix}_normal.png") ?? bumpTex);
                    mat.SetTexture("_MaskMap", LayerTex($"DubaiCircuit_{prefix}_mask.png"));
                    mat.SetTexture("_GrimeMap", grimeMap);
                    mat.SetTexture("_RoadLap", roadLap);
                    mat.SetFloat("_BaseTileV", 1.0f);
                    mat.SetFloat("_LapV", 2.0f / LapLengthMeters);
                    mat.SetFloat("_GrimeTile", 3.7f);
                    mat.SetFloat("_GrimeAmount", 0.28f);
                    mat.SetFloat("_KerbRubber", mn == "Dubai_Kerb" ? 0.55f : 0.0f);
                    mat.SetFloat("_Smoothness", mn == "Dubai_Kerb" ? 0.42f : 0.26f);
                    if (mn == "Dubai_Kerb") mat.EnableKeyword("_APEX_KERB");
                    else mat.DisableKeyword("_APEX_KERB");
                }
                // 3. Buildings, Grandstand Frames, Pit Garages, Roofs, Steel Landmarks -> ApexFormula/ApexBuilding
                else if ((mn.Contains("Facade") || mn.Contains("Bld") || mn.Contains("Roof") || mn.Contains("PitGarage") ||
                          mn.Contains("LmHotelGlass") || mn.Contains("LmGoldTower") || mn.Contains("LmWhiteSteel") ||
                          mn.Contains("LmDarkSteel") || mn.Contains("LmCrimsonRoof") || mn.Contains("P2StandFrame") ||
                          mn.Contains("GrandstandSeats") || mn.Contains("CanopyWhite") || mn == "Dubai_Concrete" ||
                          mn == "Dubai_Pavement" || mn == "Dubai_TunnelCeiling" || mn == "Dubai_BannerBack") && shBld != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBld);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", baseCol);
                    if (bumpTex != null)
                    {
                        mat.SetTexture("_BumpMap", bumpTex);
                        mat.SetFloat("_BumpScale", 1.1f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    else
                    {
                        mat.DisableKeyword("_NORMALMAP");
                    }

                    int mode = (mn.Contains("Glass") || mn.Contains("GoldTower")) ? 1
                             : ((mn.Contains("Steel") || mn.Contains("StandFrame") || mn.Contains("Crimson") || mn.Contains("CanopyWhite") || mn.Contains("BannerBack")) ? 3
                             : ((mn.Contains("Roof") || mn.Contains("Concrete") || mn.Contains("Pavement") || mn.Contains("Seats") || mn.Contains("Ceiling")) ? 2 : 0));
                    mat.SetFloat("_SurfaceMode", mode);
                    mat.SetFloat("_Metallic", mode == 3 ? 0.42f : 0.0f);
                    mat.SetFloat("_Smoothness", mode == 3 ? 0.52f : 0.20f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_GlassSmoothness", 0.92f);
                    mat.SetFloat("_GlassMetallic", 0.35f);
                    mat.SetFloat("_InteriorDepth", 0.72f);
                    mat.SetFloat("_DetailStrength", 0.55f);
                    mat.SetFloat("_Weathering", 0.38f);
                    mat.SetFloat("_MacroVar", 0.42f);
                    mat.SetFloat("_Cull", mn == "Dubai_CanopyWhite" ? 0f : 2f);
                }
                // 4. Audience Crowd -> ApexFormula/MobileCrowd
                else if (mn == "Dubai_P2Crowd" && shCrowd != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shCrowd);
                    mat.SetTexture("_BaseMap", MobTex("srgb_dubai_crowd_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetFloat("_Cutoff", 0.48f);
                    mat.SetFloat("_UpBlend", 0.38f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_MotionScale", 0.85f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 5. Palm Foliage -> ApexFormula/MobileFoliage
                else if (mn == "Dubai_VegFoliage" && shFoliage != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shFoliage);
                    mat.SetTexture("_BaseMap", MobTex("srgb_dubai_veg_foliage_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetFloat("_Cutoff", 0.45f);
                    mat.SetFloat("_UpBlend", 0.45f);
                    mat.SetFloat("_Translucency", 0.35f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_CanopyFill", 0.85f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 6. Palm Bark -> ApexFormula/MobileBark
                else if (mn == "Dubai_VegBark" && shBark != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBark);
                    mat.SetTexture("_BaseMap", MobTex("srgb_dubai_veg_bark_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    Texture2D barkN = MobTex("linear_dubai_veg_bark_n_2k.png");
                    if (barkN != null)
                    {
                        mat.SetTexture("_BumpMap", barkN);
                        mat.SetFloat("_BumpScale", 1.6f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    mat.SetFloat("_BarkLift", 1.35f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetColor("_MossTint", new Color(0.28f, 0.25f, 0.18f, 1.0f));
                }
                // 7. Golf Turf / Abu Dhabi Hill Grass -> ApexFormula/MobileGrass
                else if (mn == "Dubai_Grass" && shGrass != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shGrass);
                    mat.SetTexture("_BaseMap", MobTex("srgb_dubai_grass.png") ?? baseTex);
                    mat.SetTexture("_BumpMap", MobTex("linear_dubai_grass_n.png"));
                    mat.SetTexture("_MacroMap", grassMacro);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetFloat("_BumpScale", 1.25f);
                    mat.SetFloat("_StripeStrength", 0.04f);
                    mat.SetFloat("_DryStrength", 0.35f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                }
                // 8. Marina & Gulf Water -> ApexFormula/MobileWater
                else if (mn == "Dubai_Sea" && shWater != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shWater);
                    mat.SetTexture("_WaveMap", MobTex("linear_dubai_water_n.png"));
                    mat.SetVector("_WaveTiling", new Vector4(14f, 37f, 0f, 0f));
                    mat.SetColor("_DeepColor", new Color(0.014f, 0.085f, 0.115f, 1.0f));
                    mat.SetColor("_ShallowColor", new Color(0.032f, 0.22f, 0.24f, 1.0f));
                    mat.SetFloat("_ReflectionStrength", 1.05f);
                    mat.SetFloat("_SunGlint", 18.0f);
                    mat.SetFloat("_SunSharpness", 700.0f);
                }
                // 9. Desert Sand & Horizon Backdrop -> ApexFormula/BackdropTerrain
                else if ((mn == "Dubai_Sand" || mn == "Dubai_BackdropTerrain") && shBackdrop != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBackdrop);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetTexture("_DetailMap", backdropDetail);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetVector("_DetailSize", mn == "Dubai_Sand" ? new Vector4(10f, 65f, 380f, 0f) : new Vector4(24f, 150f, 800f, 0f));
                    mat.SetFloat("_DetailStrength", mn == "Dubai_Sand" ? 0.55f : 0.70f);
                    mat.SetColor("_RockColor", new Color(0.76f, 0.70f, 0.58f, 1.0f));
                    mat.SetFloat("_RockAmount", 0.55f);
                    mat.SetColor("_ScrubColor", new Color(0.28f, 0.29f, 0.19f, 1.0f));
                    mat.SetFloat("_ScrubAmount", mn == "Dubai_Sand" ? 0.10f : 0.32f);
                    mat.SetFloat("_VertexTint", mn == "Dubai_Sand" ? 1.0f : 0.0f);
                }
                // 10. Illuminated Emissive Signs / Hotel Canopy LED / Screens (with _EmissionMap so contrast stays crisp!)
                else if (mn == "Dubai_LmCanopyLED" || mn == "Dubai_LampHead" || mn == "Dubai_StartLight" ||
                         mn == "Dubai_PropVideoScreen" || mn == "Dubai_PropFlagPanel" || mn == "Dubai_Banner" || mn == "Dubai_BridgeBanner")
                {
                    if (shUrpLit != null)
                    {
                        mat = CreateOrLoadMatAsset(mn, shUrpLit);
                        mat.SetTexture("_BaseMap", baseTex);
                        mat.SetColor("_BaseColor", baseCol);
                        if (bumpTex != null)
                        {
                            mat.SetTexture("_BumpMap", bumpTex);
                            mat.EnableKeyword("_NORMALMAP");
                        }
                        mat.SetFloat("_Smoothness", mn == "Dubai_LmCanopyLED" ? 0.78f
                            : ((mn == "Dubai_PropVideoScreen" || mn == "Dubai_PropFlagPanel") ? 0.72f : 0.32f));
                        mat.SetFloat("_Cull", mn == "Dubai_LmCanopyLED" ? 0f : 2f);
                    }
                    mat.EnableKeyword("_EMISSION");
                    if (baseTex != null && mat.HasProperty("_EmissionMap"))
                        mat.SetTexture("_EmissionMap", baseTex);

                    if (mn == "Dubai_LmCanopyLED")
                    {
                        mat.SetColor("_EmissionColor", new Color(0.30f, 0.72f, 1.15f) * 1.45f);
                        canopyMat = mat;
                    }
                    else if (mn == "Dubai_LampHead")
                        mat.SetColor("_EmissionColor", new Color(1.0f, 0.94f, 0.78f) * 2.5f);
                    else if (mn == "Dubai_StartLight")
                        mat.SetColor("_EmissionColor", new Color(1.0f, 0.14f, 0.14f) * 2.4f);
                    else if (mn == "Dubai_PropVideoScreen" || mn == "Dubai_PropFlagPanel")
                        mat.SetColor("_EmissionColor", Color.white * 1.35f);
                    else
                        mat.SetColor("_EmissionColor", Color.white * 0.26f);
                }

                EditorUtility.SetDirty(mat);
                upgradedMats[mn] = mat;
                return mat;
            }

            int collidersAdded = 0;
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            {
                var mr = mf.GetComponent<MeshRenderer>();
                if (mr == null || mf.sharedMesh == null) continue;

                var mats = mr.sharedMaterials;
                bool needsCollider = false;
                bool castShadows = false;
                for (int i = 0; i < mats.Length; i++)
                {
                    var m = mats[i];
                    if (m == null) continue;
                    string mn = m.name;
                    if (roadSet.Contains(mn) || groundSet.Contains(mn) || barrierSet.Contains(mn))
                        needsCollider = true;
                    if (barrierSet.Contains(mn) || mn.Contains("Facade") || mn.Contains("Bld") || mn.Contains("Hotel") ||
                        mn.Contains("Canopy") || mn.Contains("LmWhiteSteel") || mn.Contains("LmGoldTower") ||
                        mn.Contains("LmCrimson") || mn.Contains("PitGarage") || mn.Contains("VegBark") || mn.Contains("Yacht"))
                        castShadows = true;

                    mats[i] = UpgradeMaterial(m);
                }
                mr.sharedMaterials = mats;
                mr.shadowCastingMode = castShadows ? ShadowCastingMode.On : ShadowCastingMode.Off;

                if (needsCollider && mf.GetComponent<MeshCollider>() == null)
                {
                    var mc = mf.gameObject.AddComponent<MeshCollider>();
                    mc.sharedMesh = mf.sharedMesh;
                    collidersAdded++;
                }
            }

            AssetDatabase.SaveAssets();
            Debug.Log($"[DubaiCircuit] Upgraded {upgradedMats.Count} production shaders/materials & assigned {collidersAdded} MeshColliders.");
            return canopyMat;
        }

        private static void SetupAbuDhabiTwilightAtmosphere()
        {
            var sunGo = new GameObject("AbuDhabi_Sunset_DirectionalLight");
            var light = sunGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = new Color(1.0f, 0.80f, 0.56f);
            light.intensity = 2.05f;
            light.shadows = LightShadows.Soft;
            sunGo.transform.rotation = Quaternion.Euler(15f, 242f, 0f);

            // Procedural Abu Dhabi Golden-Hour Skybox
            Directory.CreateDirectory(Path.GetDirectoryName(SkyboxAssetPath) ?? "Assets/Settings");
            var skyMat = AssetDatabase.LoadAssetAtPath<Material>(SkyboxAssetPath);
            Shader shSky = Shader.Find("Skybox/Procedural");
            if (skyMat == null && shSky != null)
            {
                skyMat = new Material(shSky);
                AssetDatabase.CreateAsset(skyMat, SkyboxAssetPath);
            }
            if (skyMat != null)
            {
                skyMat.SetFloat("_SunSize", 0.045f);
                skyMat.SetFloat("_SunSizeConvergence", 6.0f);
                skyMat.SetFloat("_AtmosphereThickness", 1.15f);
                skyMat.SetColor("_SkyTint", new Color(0.34f, 0.50f, 0.78f, 1.0f));
                skyMat.SetColor("_GroundColor", new Color(0.42f, 0.34f, 0.25f, 1.0f));
                skyMat.SetFloat("_Exposure", 1.15f);
                EditorUtility.SetDirty(skyMat);
                RenderSettings.skybox = skyMat;
            }

            RenderSettings.sun = light;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.22f, 0.34f, 0.56f);
            RenderSettings.ambientEquatorColor = new Color(0.50f, 0.42f, 0.38f);
            RenderSettings.ambientGroundColor = new Color(0.20f, 0.17f, 0.14f);
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = new Color(0.36f, 0.40f, 0.52f);
            RenderSettings.fogDensity = 0.00024f;
            DynamicGI.UpdateEnvironment();

            // Environment ReflectionProbe so water & glass curtain walls reflect the twilight sky
            var probeGo = new GameObject("AbuDhabi_ReflectionProbe");
            probeGo.transform.position = new Vector3(0f, 60f, 120f);
            var probe = probeGo.AddComponent<ReflectionProbe>();
            probe.mode = ReflectionProbeMode.Realtime;
            probe.refreshMode = ReflectionProbeRefreshMode.OnAwake;
            probe.timeSlicingMode = ReflectionProbeTimeSlicingMode.NoTimeSlicing;
            probe.resolution = 256;
            probe.size = new Vector3(4500f, 600f, 4500f);

            // URP Post-Process Volume
            Directory.CreateDirectory(Path.GetDirectoryName(ProfileAssetPath) ?? "Assets/Settings");
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfileAssetPath);
            if (profile == null)
            {
                profile = ScriptableObject.CreateInstance<VolumeProfile>();
                AssetDatabase.CreateAsset(profile, ProfileAssetPath);
            }

            if (!profile.TryGet(out Bloom bloom)) bloom = profile.Add<Bloom>(true);
            bloom.threshold.Override(0.95f);
            bloom.intensity.Override(0.45f);

            if (!profile.TryGet(out Tonemapping tm)) tm = profile.Add<Tonemapping>(true);
            tm.mode.Override(TonemappingMode.ACES);

            EditorUtility.SetDirty(profile);
            AssetDatabase.SaveAssets();

            var volGo = new GameObject("Twilight_PostProcess_Volume");
            var vol = volGo.AddComponent<Volume>();
            vol.isGlobal = true;
            vol.sharedProfile = profile;
        }

        private static void CreateInspectionCameras()
        {
            var camRoot = new GameObject("InspectionCameras");
            var views = new (string name, Vector3 pos, Vector3 look)[]
            {
                ("01 Start/Finish & Pit Building", new Vector3(-65f, 18f, -15f), new Vector3(45f, 4f, 0f)),
                ("02 Turn 1 & Pit Exit Tunnel", new Vector3(210f, 24f, 10f), new Vector3(258f, 0f, 52f)),
                ("03 North Hairpin (T5)", new Vector3(-40f, 38f, 895f), new Vector3(-15f, 4f, 965f)),
                ("04 Chicane (T6-T7)", new Vector3(-425f, 28f, -110f), new Vector3(-375f, 3f, -165f)),
                ("05 Marsa Banked (T9)", new Vector3(310f, 36f, -790f), new Vector3(385f, 3f, -720f)),
                ("06 Hotel Bridge (T13-T14)", new Vector3(45f, 24f, -355f), new Vector3(82f, 8f, -265f)),
                ("07 Marina Yachts (T14-T15)", new Vector3(135f, 32f, -325f), new Vector3(235f, 1f, -430f)),
                ("08 Aerial Overview", new Vector3(0f, 1150f, -120f), new Vector3(0f, 0f, 80f)),
            };

            var markers = new Transform[views.Length];
            var names = new string[views.Length];
            for (int i = 0; i < views.Length; i++)
            {
                var markerGo = new GameObject($"View_{i + 1}_{views[i].name}");
                markerGo.transform.SetParent(camRoot.transform);
                markerGo.transform.position = views[i].pos;
                markerGo.transform.LookAt(views[i].look);
                markers[i] = markerGo.transform;
                names[i] = views[i].name;
            }

            var mainCamGo = new GameObject("MainCamera");
            mainCamGo.tag = "MainCamera";
            mainCamGo.transform.SetPositionAndRotation(markers[0].position, markers[0].rotation);

            var cam = mainCamGo.AddComponent<Camera>();
            cam.farClipPlane = 15000f;

            var uac = cam.GetUniversalAdditionalCameraData();
            if (uac != null)
            {
                uac.renderPostProcessing = true;
                uac.antialiasing = AntialiasingMode.FastApproximateAntialiasing;
            }

            var tour = mainCamGo.AddComponent<DubaiCircuitCameraTour>();
            tour.viewpoints = markers;
            tour.viewpointNames = names;
        }

        [MenuItem("ApexFormula/Dubai Circuit/Run Safety & Mobile Budget Audit")]
        public static void RunSafetyAudit()
        {
            var root = GameObject.Find("DubaiCircuit");
            if (root == null)
            {
                Debug.LogError("[DubaiCircuit] Open the DubaiCircuit scene first (ApexFormula/Dubai Circuit/Build & Open Preview Scene).");
                return;
            }
            var roles = LoadRouteRoles();
            var roadSet = new HashSet<string>(roles?.roadMaterials ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);

            int totalTris = 0;
            int nonReadable = 0;
            var matNames = new HashSet<string>();
            foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            {
                var m = mf.sharedMesh;
                if (m == null) continue;
                if (!m.isReadable) nonReadable++;
                totalTris += m.triangles.Length / 3;
                var mr = mf.GetComponent<MeshRenderer>();
                if (mr != null)
                    foreach (var mat in mr.sharedMaterials)
                        if (mat != null) matNames.Add(mat.name);
            }

            int gridHits = 0;
            if (roles != null)
            {
                Vector3 fwd = roles.gridForward.ToV3().normalized;
                Vector3 right = new Vector3(fwd.z, 0f, -fwd.x);
                Vector3 p0 = roles.gridPosition.ToV3();
                for (int slot = 0; slot < 20; slot++)
                {
                    float side = (slot % 2 == 0) ? -roles.gridHalfWidth : roles.gridHalfWidth;
                    Vector3 c = p0 - fwd * (slot * roles.gridSlotSpacing) + right * side;
                    foreach (float df in new[] { -1.8f, 1.8f })
                        foreach (float dr in new[] { -0.95f, 0.95f })
                        {
                            Vector3 probe = c + fwd * df + right * dr + Vector3.up * 3f;
                            if (Physics.Raycast(probe, Vector3.down, out RaycastHit hit, 10f))
                            {
                                var mr = hit.collider.GetComponent<MeshRenderer>();
                                if (mr != null && mr.sharedMaterial != null && roadSet.Contains(mr.sharedMaterial.name))
                                    gridHits++;
                            }
                        }
                }
            }

            Debug.Log($"[DubaiCircuit Audit] Tris={totalTris:N0} (budget <=1,100,000) | Mats={matNames.Count} (<=75) | NonReadable={nonReadable} | GridTyresOnRoad={gridHits}/80");
        }
    }
}
