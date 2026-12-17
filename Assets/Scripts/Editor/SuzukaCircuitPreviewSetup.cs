using System;
using System.Collections.Generic;
using System.IO;
using ApexFormula.Circuits;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

namespace ApexFormula.Editor
{
    /// <summary>
    /// Builds and opens the standalone SuzukaCircuit (Japan GP) preview scene in Assets/Scenes/SuzukaCircuit.unity.
    /// Upgrades imported glTFast materials to production ApexFormula URP shaders backed by real .mat assets,
    /// binds Mie coastal-autumn afternoon lighting & globals, assigns MeshColliders, and configures 10 camera views.
    /// </summary>
    [InitializeOnLoad]
    public static class SuzukaCircuitPreviewSetup
    {
        private const string SceneVersion = "suzuka-v3.1";
        private const string VersionFile = "Library/SuzukaCircuitSceneVersion.txt";

        private const string GlbPath = "Assets/Models/Circuits/SuzukaCircuit/suzuka_circuit.glb";
        private const string ScenePath = "Assets/Scenes/SuzukaCircuit.unity";
        private const string SkyboxAssetPath = "Assets/Settings/SuzukaMieSkybox.mat";
        private const string ProfileAssetPath = "Assets/Settings/SuzukaMieProfile.asset";
        private const string MatFolderPath = "Assets/Materials/SuzukaCircuit";
        private const string RouteJsonPath = "Assets/Resources/ApexFormula/Circuits/Routes/SuzukaCircuit.json";
        private const string PitJsonPath = "Assets/Resources/ApexFormula/Circuits/Pits/SuzukaCircuit.json";
        private const string MobileTexRoot = "Assets/Models/Circuits/SuzukaCircuit/MobileTextures/";
        private const string RoadLayersRoot = "Assets/Resources/ApexFormula/Graphics/RoadLayers/";

        private const float LapLengthMeters = 5802.2f;

        static SuzukaCircuitPreviewSetup()
        {
            EditorApplication.delayCall += EnsureInitialPreviewSceneBuilt;
        }

        private static void EnsureInitialPreviewSceneBuilt()
        {
            if (Application.isBatchMode) return;
            if (!File.Exists(GlbPath)) return;

            string current = File.Exists(VersionFile) ? File.ReadAllText(VersionFile).Trim() : "";
            if (current == SceneVersion && File.Exists(ScenePath)) return;

            File.WriteAllText(VersionFile, SceneVersion);
            BuildAndOpenPreviewScene();
        }

        [Serializable]
        private sealed class Vec3Dto
        {
            public float x;
            public float y;
            public float z;
            public Vector3 ToVector3() => new Vector3(x, y, z);
        }

        [Serializable]
        private sealed class RouteRoleData
        {
            public string[] roadMaterials;
            public string[] groundMaterials;
            public string[] barrierMaterials;
            public Vec3Dto[] routePoints;
            public Vec3Dto gridPosition;
            public Vec3Dto gridForward;
            public float gridHalfWidth = 2.3f;
            public float gridSlotSpacing = 8.0f;
        }

        [Serializable]
        private sealed class PitPathData
        {
            public Vec3Dto[] path;
        }

        [MenuItem("ApexFormula/Suzuka Circuit/Build & Open Preview Scene")]
        public static void BuildAndOpenPreviewScene()
        {
            if (!File.Exists(GlbPath))
            {
                Debug.LogError($"[SuzukaCircuit] Missing circuit GLB at '{GlbPath}'. Run suzuka_build.py --install first.");
                return;
            }

            ConfigureModelImporter(GlbPath);
            ConfigureTextureImporters();
            AssetDatabase.Refresh();

            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(GlbPath);
            if (prefab == null)
            {
                Debug.LogError($"[SuzukaCircuit] Could not load GLB prefab at '{GlbPath}'.");
                return;
            }

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var roles = LoadRouteRoles();

            var instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            instance.name = "SuzukaCircuit";

            UpgradeMaterialsAndAttachColliders(instance, roles);

            var globals = instance.AddComponent<SuzukaCircuitShaderGlobals>();
            globals.lapLengthMeters = LapLengthMeters;
            globals.dustColor = new Color(0.260f, 0.250f, 0.230f, 1.0f);
            globals.roadLapMap = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "SuzukaCircuit_lap.png");
            globals.roadMicro = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMicro_a.png");
            globals.roadMicroN = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMicro_normal.png");
            globals.roadMid = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "RoadMid.png");
            globals.grimeMap = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "Grime.png");
            globals.grassMacro = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "GrassMacro.png");
            globals.backdropDetail = AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + "SuzukaCircuit_backdrop_detail.png");
            globals.ApplyGlobals();

            AttachRouteGizmo(instance, roles);
            SetupMieAtmosphere();
            CreateInspectionCameras();

            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath) ?? "Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.SaveAssets();

            RunSafetyAudit();
            Debug.Log($"[SuzukaCircuit] Built and saved preview scene '{ScenePath}'. Press Play for camera tour (1-9,0 / L / P / F / H).");
        }

        private static void ConfigureModelImporter(string assetPath)
        {
            var importer = AssetImporter.GetAtPath(assetPath);
            if (importer == null) return;

            bool dirty = false;
            var mi = importer as ModelImporter;
            if (mi != null)
            {
                if (!mi.isReadable) { mi.isReadable = true; dirty = true; }
                if (mi.importBlendShapes) { mi.importBlendShapes = false; dirty = true; }
            }
            else
            {
                var so = new SerializedObject(importer);
                var prop = so.FindProperty("isReadable") ?? so.FindProperty("m_IsReadable");
                if (prop != null && !prop.boolValue)
                {
                    prop.boolValue = true;
                    so.ApplyModifiedPropertiesWithoutUndo();
                    dirty = true;
                }
            }

            if (dirty) importer.SaveAndReimport();
        }

        private static void ConfigureTextureImporters()
        {
            if (!Directory.Exists(MobileTexRoot)) return;
            foreach (string file in Directory.GetFiles(MobileTexRoot, "*.png"))
            {
                string ap = file.Replace('\\', '/');
                var ti = AssetImporter.GetAtPath(ap) as TextureImporter;
                if (ti == null) continue;

                bool isNormal = Path.GetFileName(ap).StartsWith("linear_", StringComparison.OrdinalIgnoreCase);
                bool is2k = Path.GetFileName(ap).Contains("_2k", StringComparison.OrdinalIgnoreCase);
                bool isCutout = Path.GetFileName(ap).Contains("crowd", StringComparison.OrdinalIgnoreCase)
                             || Path.GetFileName(ap).Contains("foliage", StringComparison.OrdinalIgnoreCase)
                             || Path.GetFileName(ap).Contains("fence", StringComparison.OrdinalIgnoreCase);

                bool dirty = false;
                if (isNormal && ti.textureType != TextureImporterType.NormalMap)
                {
                    ti.textureType = TextureImporterType.NormalMap;
                    ti.sRGBTexture = false;
                    dirty = true;
                }
                else if (!isNormal && ti.textureType != TextureImporterType.Default)
                {
                    ti.textureType = TextureImporterType.Default;
                    ti.sRGBTexture = true;
                    dirty = true;
                }

                int maxSize = is2k ? 2048 : 1024;
                if (ti.maxTextureSize != maxSize) { ti.maxTextureSize = maxSize; dirty = true; }
                if (isCutout && !ti.mipMapsPreserveCoverage) { ti.mipMapsPreserveCoverage = true; ti.alphaTestReferenceValue = 0.45f; dirty = true; }

                if (dirty) ti.SaveAndReimport();
            }

            if (Directory.Exists(RoadLayersRoot))
            {
                foreach (string file in Directory.GetFiles(RoadLayersRoot, "*.png"))
                {
                    string ap = file.Replace('\\', '/');
                    var ti = AssetImporter.GetAtPath(ap) as TextureImporter;
                    if (ti == null) continue;
                    string fn = Path.GetFileName(ap);
                    bool dirty = false;
                    if (fn.Contains("_lap", StringComparison.OrdinalIgnoreCase))
                    {
                        if (ti.sRGBTexture) { ti.sRGBTexture = false; dirty = true; }
                        if (ti.maxTextureSize != 8192) { ti.maxTextureSize = 8192; dirty = true; }
                        if (ti.textureCompression != TextureImporterCompression.Uncompressed)
                        {
                            ti.textureCompression = TextureImporterCompression.Uncompressed;
                            dirty = true;
                        }
                    }
                    else if (fn.Contains("_normal", StringComparison.OrdinalIgnoreCase) && ti.textureType != TextureImporterType.NormalMap)
                    {
                        ti.textureType = TextureImporterType.NormalMap;
                        ti.sRGBTexture = false;
                        dirty = true;
                    }
                    if (dirty) ti.SaveAndReimport();
                }
            }
        }

        private static RouteRoleData LoadRouteRoles()
        {
            if (!File.Exists(RouteJsonPath)) return null;
            return JsonUtility.FromJson<RouteRoleData>(File.ReadAllText(RouteJsonPath));
        }

        private static void AttachRouteGizmo(GameObject root, RouteRoleData roles)
        {
            var gizmo = root.AddComponent<SuzukaCircuitRouteGizmo>();
            if (roles?.routePoints != null)
            {
                gizmo.routePoints = new Vector3[roles.routePoints.Length];
                for (int i = 0; i < roles.routePoints.Length; i++)
                    gizmo.routePoints[i] = roles.routePoints[i].ToVector3();
            }
            if (File.Exists(PitJsonPath))
            {
                var pit = JsonUtility.FromJson<PitPathData>(File.ReadAllText(PitJsonPath));
                if (pit?.path != null)
                {
                    gizmo.pitPoints = new Vector3[pit.path.Length];
                    for (int i = 0; i < pit.path.Length; i++)
                        gizmo.pitPoints[i] = pit.path[i].ToVector3();
                }
            }
        }

        private static Material CreateOrLoadMatAsset(string matName, Shader shader)
        {
            Directory.CreateDirectory(MatFolderPath);
            string assetPath = $"{MatFolderPath}/{matName}.mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
            if (mat == null)
            {
                mat = new Material(shader) { name = matName };
                AssetDatabase.CreateAsset(mat, assetPath);
            }
            else if (mat.shader != shader)
            {
                mat.shader = shader;
            }
            return mat;
        }

        private static void UpgradeMaterialsAndAttachColliders(GameObject root, RouteRoleData roles)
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

            Texture2D LayerTex(string name) => AssetDatabase.LoadAssetAtPath<Texture2D>(RoadLayersRoot + name);
            Texture2D MobTex(string name) => AssetDatabase.LoadAssetAtPath<Texture2D>(MobileTexRoot + name);

            Texture2D roadLap = LayerTex("SuzukaCircuit_lap.png");
            Texture2D roadMicro = LayerTex("RoadMicro_a.png");
            Texture2D roadMicroN = LayerTex("RoadMicro_normal.png");
            Texture2D roadMid = LayerTex("RoadMid.png");
            Texture2D grimeMap = LayerTex("Grime.png");
            Texture2D grassMacro = LayerTex("GrassMacro.png");
            Texture2D backdropDetail = LayerTex("SuzukaCircuit_backdrop_detail.png");
            Vector4 dustColor = new Vector4(0.260f, 0.250f, 0.230f, 1.0f);

            var upgradedMats = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);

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

                // 1. Road, Runoff, Astroturf, Pit & Local Roads -> ApexFormula/RoadSurface
                if ((mn == "Suzuka_Asphalt" || mn == "Suzuka_PitLane" || mn == "Suzuka_RunOff" || mn == "Suzuka_RunOffStripe" || mn == "Suzuka_StreetAsphalt") && shRoad != null)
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
                    mat.SetFloat("_Smoothness", mn == "Suzuka_Asphalt" ? 0.22f : 0.18f);
                    mat.SetFloat("_DetailNormalMapScale", 0.90f);
                    mat.SetFloat("_RoadGain", 0.98f);
                    mat.SetVector("_DustColor", dustColor);
                    mat.EnableKeyword("_APEX_HQ");
                    if (mn == "Suzuka_Asphalt") mat.EnableKeyword("_APEX_LAP");
                    else mat.DisableKeyword("_APEX_LAP");
                }
                // 2. Red-White Kerbs, Sausage Kerbs, Concrete Barriers, Tunnel Walls, Tyre Walls & Armco -> ApexFormula/TrackSurface
                else if ((mn == "Suzuka_Kerb" || mn == "Suzuka_SausageKerb" || mn == "Suzuka_ConcreteBarrier" || mn == "Suzuka_TunnelWall" || mn == "Suzuka_Tyres" || mn == "Suzuka_Armco") && shTrack != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shTrack);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    string prefix = (mn == "Suzuka_Kerb" || mn == "Suzuka_SausageKerb") ? "kerb"
                                  : (mn == "Suzuka_ConcreteBarrier" ? "wall"
                                  : (mn == "Suzuka_TunnelWall" ? "tunnel"
                                  : (mn == "Suzuka_Tyres" ? "foam" : "armco")));
                    mat.SetTexture("_BumpMap", LayerTex($"SuzukaCircuit_{prefix}_normal.png") ?? bumpTex);
                    mat.SetTexture("_MaskMap", LayerTex($"SuzukaCircuit_{prefix}_mask.png"));
                    mat.SetTexture("_GrimeMap", grimeMap);
                    mat.SetTexture("_RoadLap", roadLap);
                    mat.SetFloat("_BaseTileV", 1.0f);
                    mat.SetFloat("_LapV", 2.0f / LapLengthMeters);
                    mat.SetFloat("_GrimeTile", 3.7f);
                    mat.SetFloat("_GrimeAmount", 0.28f);
                    mat.SetFloat("_KerbRubber", (mn == "Suzuka_Kerb" || mn == "Suzuka_SausageKerb") ? 0.55f : 0.0f);
                    mat.SetFloat("_Smoothness", (mn == "Suzuka_Kerb" || mn == "Suzuka_SausageKerb") ? 0.42f : 0.26f);
                    if (mn == "Suzuka_Kerb" || mn == "Suzuka_SausageKerb") mat.EnableKeyword("_APEX_KERB");
                    else mat.DisableKeyword("_APEX_KERB");
                }
                // 3. Japanese Architecture, Tile Roofs, Glass, Steel, Ferris Gondolas, Pit Garages, Gravel, Trucks -> ApexFormula/ApexBuilding
                else if ((mn.Contains("Facade") || mn.Contains("Bld") || mn.Contains("Roof") || mn.Contains("PitGarage") ||
                          mn.Contains("Tile") || mn.Contains("Canopy") || mn.Contains("LmWhiteSteel") || mn.Contains("LmDarkSteel") ||
                          mn.Contains("LmRedAccent") || mn.Contains("FerrisGondola") || mn.Contains("GrandstandSeats") ||
                          mn == "Suzuka_Concrete" || mn == "Suzuka_Pavement" || mn == "Suzuka_Gravel" ||
                          mn == "Suzuka_BannerBack" || mn == "Suzuka_TruckLivery") && shBld != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBld);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetColor("_BaseColor", baseCol);
                    Texture2D resolvedBump = bumpTex as Texture2D;
                    if (mn == "Suzuka_Gravel") resolvedBump = MobTex("linear_suzuka_gravel_n.png") ?? resolvedBump;
                    if (resolvedBump != null)
                    {
                        mat.SetTexture("_BumpMap", resolvedBump);
                        mat.SetFloat("_BumpScale", 1.15f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    else
                    {
                        mat.DisableKeyword("_NORMALMAP");
                    }

                    int mode = mn.Contains("Glass") ? 1
                             : ((mn.Contains("Steel") || mn.Contains("RedAccent") || mn.Contains("FerrisGondola") || mn.Contains("BannerBack") || mn.Contains("TruckLivery") || mn.Contains("FacadeTrim")) ? 3
                             : ((mn.Contains("Roof") || mn.Contains("Tile") || mn.Contains("Concrete") || mn.Contains("Gravel") || mn.Contains("Seats")) ? 2 : 0));
                    mat.SetFloat("_SurfaceMode", mode);
                    mat.SetFloat("_Metallic", mode == 3 ? 0.40f : 0.0f);
                    mat.SetFloat("_Smoothness", mode == 3 ? 0.52f : 0.22f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_GlassSmoothness", 0.90f);
                    mat.SetFloat("_GlassMetallic", 0.35f);
                    mat.SetFloat("_InteriorDepth", 0.70f);
                    mat.SetFloat("_DetailStrength", 0.55f);
                    mat.SetFloat("_Weathering", 0.38f);
                    mat.SetFloat("_MacroVar", 0.45f);
                    mat.SetFloat("_Cull", (mn.Contains("Canopy") || mn.Contains("GrandstandSeats")) ? 0f : 2f);
                }
                // 4. Grandstand Crowd -> ApexFormula/MobileCrowd
                else if (mn == "Suzuka_P2Crowd" && shCrowd != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shCrowd);
                    mat.SetTexture("_BaseMap", MobTex("srgb_suzuka_crowd_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetFloat("_Cutoff", 0.48f);
                    mat.SetFloat("_UpBlend", 0.38f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_MotionScale", 0.85f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 5. Mie Woodland Foliage -> ApexFormula/MobileFoliage
                else if (mn == "Suzuka_VegFoliage" && shFoliage != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shFoliage);
                    mat.SetTexture("_BaseMap", MobTex("srgb_suzuka_veg_foliage_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", new Color(1.04f, 1.06f, 0.98f, 1.0f));
                    mat.SetFloat("_Cutoff", 0.45f);
                    mat.SetFloat("_UpBlend", 0.40f);
                    mat.SetFloat("_Translucency", 0.52f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetFloat("_BackFaceNormalFlip", 0.0f);
                    mat.SetFloat("_CanopyFill", 0.92f);
                    mat.SetFloat("_AlphaToMask", 1.0f);
                    mat.SetFloat("_Cull", 0.0f);
                }
                // 6. Woodland Tree Bark -> ApexFormula/MobileBark
                else if (mn == "Suzuka_VegBark" && shBark != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBark);
                    mat.SetTexture("_BaseMap", MobTex("srgb_suzuka_veg_bark_2k.png") ?? baseTex);
                    mat.SetColor("_BaseColor", Color.white);
                    Texture2D barkN = MobTex("linear_suzuka_veg_bark_n_2k.png");
                    if (barkN != null)
                    {
                        mat.SetTexture("_BumpMap", barkN);
                        mat.SetFloat("_BumpScale", 1.6f);
                        mat.EnableKeyword("_NORMALMAP");
                    }
                    mat.SetFloat("_BarkLift", 1.32f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                    mat.SetColor("_MossTint", new Color(0.20f, 0.28f, 0.15f, 1.0f));
                }
                // 7. Mie Meadow Lawn & Forest Floor -> ApexFormula/MobileGrass (sunlit Japanese lawn greens)
                else if ((mn == "Suzuka_Grass" || mn == "Suzuka_ForestFloor") && shGrass != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shGrass);
                    string baseName = mn == "Suzuka_ForestFloor" ? "srgb_suzuka_forest_floor.png" : "srgb_suzuka_grass.png";
                    mat.SetTexture("_BaseMap", MobTex(baseName) ?? baseTex);
                    mat.SetTexture("_BumpMap", MobTex("linear_suzuka_grass_n.png"));
                    mat.SetTexture("_MacroMap", grassMacro);
                    mat.SetColor("_BaseColor", mn == "Suzuka_ForestFloor" ? new Color(0.92f, 1.08f, 0.84f, 1.0f) : new Color(1.16f, 1.22f, 1.04f, 1.0f));
                    mat.SetFloat("_BumpScale", 1.25f);
                    mat.SetFloat("_StripeStrength", mn == "Suzuka_Grass" ? 0.06f : 0.0f);
                    mat.SetFloat("_DryStrength", mn == "Suzuka_Grass" ? 0.14f : 0.12f);
                    mat.SetFloat("_VertexColorTint", 1.0f);
                }
                // 8. Ponds & Creeks -> ApexFormula/MobileWater
                else if (mn == "Suzuka_Water" && shWater != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shWater);
                    mat.SetTexture("_WaveMap", MobTex("linear_suzuka_water_n.png"));
                    mat.SetVector("_WaveTiling", new Vector4(18f, 42f, 0f, 0f));
                    mat.SetColor("_DeepColor", new Color(0.06f, 0.16f, 0.22f, 1.0f));
                    mat.SetColor("_ShallowColor", new Color(0.12f, 0.28f, 0.34f, 1.0f));
                    mat.SetFloat("_ReflectionStrength", 0.72f);
                    mat.SetFloat("_SunGlint", 12.0f);
                    mat.SetFloat("_SunSharpness", 550.0f);
                }
                // 9. Mie Hills & Ise Bay Backdrop -> ApexFormula/BackdropTerrain
                else if (mn == "Suzuka_BackdropTerrain" && shBackdrop != null)
                {
                    mat = CreateOrLoadMatAsset(mn, shBackdrop);
                    mat.SetTexture("_BaseMap", baseTex);
                    mat.SetTexture("_DetailMap", backdropDetail);
                    mat.SetColor("_BaseColor", Color.white);
                    mat.SetVector("_DetailSize", new Vector4(24f, 150f, 800f, 0f));
                    mat.SetFloat("_DetailStrength", 0.62f);
                    mat.SetColor("_RockColor", new Color(0.32f, 0.33f, 0.30f, 1.0f));
                    mat.SetFloat("_RockAmount", 0.38f);
                    mat.SetColor("_ScrubColor", new Color(0.11f, 0.22f, 0.11f, 1.0f));
                    mat.SetFloat("_ScrubAmount", 0.72f);
                    mat.SetFloat("_VertexTint", 0.0f);
                }
                // 10. Leader Tower LEDs, Ferris Glow Rim, Signage, Jumbotrons, Start Lights, Brake Boards, Marshals
                else if (mn == "Suzuka_LeaderTower" || mn == "Suzuka_FerrisGlow" || mn == "Suzuka_LampHead" || mn == "Suzuka_StartLight" ||
                         mn == "Suzuka_PropVideoScreen" || mn == "Suzuka_PropFlagPanel" || mn == "Suzuka_Banner" ||
                         mn == "Suzuka_BridgeBanner" || mn == "Suzuka_BrakeBoard" || mn == "Suzuka_PitSign80" ||
                         mn == "Suzuka_PitAttenuator" || mn == "Suzuka_PropPitStand")
                {
                    if (shUrpLit != null)
                    {
                        mat = CreateOrLoadMatAsset(mn, shUrpLit);
                        mat.SetTexture("_BaseMap", baseTex);
                        mat.SetColor("_BaseColor", baseCol);
                        if (bumpTex != null) { mat.SetTexture("_BumpMap", bumpTex); mat.EnableKeyword("_NORMALMAP"); }
                        mat.SetFloat("_Smoothness", (mn == "Suzuka_LeaderTower" || mn == "Suzuka_PropVideoScreen" || mn == "Suzuka_PropFlagPanel" || mn == "Suzuka_FerrisGlow") ? 0.72f : 0.30f);
                    }
                    mat.EnableKeyword("_EMISSION");
                    if (baseTex != null && mat.HasProperty("_EmissionMap")) mat.SetTexture("_EmissionMap", baseTex);

                    if (mn == "Suzuka_FerrisGlow") mat.SetColor("_EmissionColor", new Color(1.0f, 0.28f, 0.25f) * 2.2f);
                    else if (mn == "Suzuka_LeaderTower") mat.SetColor("_EmissionColor", Color.white * 1.35f);
                    else if (mn == "Suzuka_LampHead") mat.SetColor("_EmissionColor", new Color(1.0f, 0.94f, 0.80f) * 2.2f);
                    else if (mn == "Suzuka_StartLight") mat.SetColor("_EmissionColor", new Color(1.0f, 0.12f, 0.12f) * 2.4f);
                    else if (mn == "Suzuka_PropVideoScreen" || mn == "Suzuka_PropFlagPanel") mat.SetColor("_EmissionColor", Color.white * 1.30f);
                    else mat.SetColor("_EmissionColor", Color.white * 0.22f);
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
                    if (barrierSet.Contains(mn) || mn.Contains("Facade") || mn.Contains("Bld") ||
                        mn.Contains("Canopy") || mn.Contains("Steel") || mn.Contains("Ferris") ||
                        mn.Contains("PitGarage") || mn.Contains("VegBark") || mn.Contains("Bridge") || mn.Contains("Truck") ||
                        mn == "Suzuka_Concrete" || mn == "Suzuka_GrandstandSeats")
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
            Debug.Log($"[SuzukaCircuit] Upgraded {upgradedMats.Count} production shaders/materials & assigned {collidersAdded} MeshColliders.");
        }

        private static void SetupMieAtmosphere()
        {
            var sunGo = new GameObject("Mie_Sun_DirectionalLight");
            var light = sunGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = new Color(1.0f, 0.95f, 0.86f);
            light.intensity = 2.75f;
            light.shadows = LightShadows.Soft;
            sunGo.transform.rotation = Quaternion.Euler(38f, 198f, 0f);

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
                skyMat.SetFloat("_SunSize", 0.040f);
                skyMat.SetFloat("_SunSizeConvergence", 5.5f);
                skyMat.SetFloat("_AtmosphereThickness", 0.92f);
                skyMat.SetColor("_SkyTint", new Color(0.42f, 0.57f, 0.80f, 1.0f));
                skyMat.SetColor("_GroundColor", new Color(0.24f, 0.28f, 0.22f, 1.0f));
                skyMat.SetFloat("_Exposure", 1.12f);
                EditorUtility.SetDirty(skyMat);
                RenderSettings.skybox = skyMat;
            }

            RenderSettings.sun = light;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.40f, 0.52f, 0.68f);
            RenderSettings.ambientEquatorColor = new Color(0.48f, 0.52f, 0.46f);
            RenderSettings.ambientGroundColor = new Color(0.20f, 0.24f, 0.18f);
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = new Color(0.50f, 0.56f, 0.62f);
            RenderSettings.fogDensity = 0.00018f;
            DynamicGI.UpdateEnvironment();

            var probeGo = new GameObject("Suzuka_Mie_ReflectionProbe");
            probeGo.transform.position = new Vector3(-650f, 80f, 50f);
            var probe = probeGo.AddComponent<ReflectionProbe>();
            probe.mode = ReflectionProbeMode.Realtime;
            probe.refreshMode = ReflectionProbeRefreshMode.OnAwake;
            probe.timeSlicingMode = ReflectionProbeTimeSlicingMode.NoTimeSlicing;
            probe.resolution = 256;
            probe.size = new Vector3(5000f, 700f, 5000f);

            Directory.CreateDirectory(Path.GetDirectoryName(ProfileAssetPath) ?? "Assets/Settings");
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfileAssetPath);
            if (profile == null)
            {
                profile = ScriptableObject.CreateInstance<VolumeProfile>();
                AssetDatabase.CreateAsset(profile, ProfileAssetPath);
            }
            if (!profile.TryGet(out Bloom bloom)) bloom = profile.Add<Bloom>(true);
            bloom.threshold.Override(0.95f);
            bloom.intensity.Override(0.35f);
            if (!profile.TryGet(out Tonemapping tm)) tm = profile.Add<Tonemapping>(true);
            tm.mode.Override(TonemappingMode.ACES);
            EditorUtility.SetDirty(profile);
            AssetDatabase.SaveAssets();

            var volGo = new GameObject("Suzuka_PostProcess_Volume");
            var vol = volGo.AddComponent<Volume>();
            vol.isGlobal = true;
            vol.sharedProfile = profile;
        }

        private static void CreateInspectionCameras()
        {
            var camRoot = new GameObject("InspectionCameras");
            var views = new (string name, Vector3 pos, Vector3 look)[]
            {
                ("1. Start/Finish & Pit Complex", new Vector3(-52.8f, 37.2f, 88.7f), new Vector3(42.1f, 23.3f, -43.0f)),
                ("2. Figure-8 Crossover", new Vector3(-853.8f, 37.0f, 18.9f), new Vector3(-862.7f, 36.8f, 63.5f)),
                ("3. Ferris Wheel & Chicane", new Vector3(-380.0f, 49.5f, 276.0f), new Vector3(-135.0f, 62.0f, 282.0f)),
                ("4. S-Curves & Dunlop", new Vector3(78.6f, 32.7f, -283.8f), new Vector3(-100.4f, 22.0f, -142.3f)),
                ("5. Turn 1-2 First Curve", new Vector3(249.9f, 23.2f, -286.4f), new Vector3(296.9f, 9.3f, -447.1f)),
                ("6. Degner 1-2 & Underpass", new Vector3(-784.7f, 45.9f, -8.0f), new Vector3(-862.5f, 33.7f, 63.0f)),
                ("7. Hairpin Turn 11", new Vector3(-833.0f, 64.1f, 368.7f), new Vector3(-882.7f, 45.5f, 423.0f)),
                ("8. Spoon Curve", new Vector3(-1443.8f, 70.8f, 534.6f), new Vector3(-1649.4f, 49.0f, 515.9f)),
                ("9. 130R Approach", new Vector3(-905.6f, 55.7f, 53.2f), new Vector3(-753.6f, 38.9f, 66.5f)),
                ("10. Suzuka Aerial Overview", new Vector3(-680.0f, 1180.0f, -680.0f), new Vector3(-680.0f, 35.0f, 40.0f)),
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
            cam.farClipPlane = 18000f;

            var uac = cam.GetUniversalAdditionalCameraData();
            if (uac != null)
            {
                uac.renderPostProcessing = true;
                uac.antialiasing = AntialiasingMode.FastApproximateAntialiasing;
            }

            var tour = mainCamGo.AddComponent<SuzukaCircuitCameraTour>();
            tour.viewpoints = markers;
            tour.viewpointNames = names;
        }

        [MenuItem("ApexFormula/Suzuka Circuit/Run Safety & Mobile Budget Audit")]
        public static void RunSafetyAudit()
        {
            var root = GameObject.Find("SuzukaCircuit");
            if (root == null)
            {
                Debug.LogError("[SuzukaCircuit] Open SuzukaCircuit.unity first (ApexFormula/Suzuka Circuit/Build & Open Preview Scene).");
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
            if (roles != null && roles.gridPosition != null && roles.gridForward != null)
            {
                Physics.SyncTransforms();
                Vector3 p0 = roles.gridPosition.ToVector3();
                Vector3 fwd = roles.gridForward.ToVector3().normalized;
                Vector3 right = new Vector3(fwd.z, 0f, -fwd.x);
                for (int slot = 0; slot < 20; slot++)
                {
                    float side = (slot % 2 == 0) ? -roles.gridHalfWidth : roles.gridHalfWidth;
                    Vector3 c = p0 - fwd * (slot * roles.gridSlotSpacing) + right * side;
                    foreach (float df in new[] { -1.8f, 1.8f })
                    foreach (float dr in new[] { -0.95f, 0.95f })
                    {
                        Vector3 q = c + fwd * df + right * dr + Vector3.up * 15.0f;
                        if (Physics.Raycast(q, Vector3.down, out RaycastHit hit, 30.0f))
                        {
                            var mr = hit.collider.GetComponent<MeshRenderer>();
                            if (mr != null && mr.sharedMaterials.Length > 0)
                            {
                                Material hitMat = mr.sharedMaterials[0];
                                var mfHit = hit.collider.GetComponent<MeshFilter>();
                                if (mfHit != null && mfHit.sharedMesh != null && hit.triangleIndex >= 0)
                                {
                                    int triCursor = 0;
                                    for (int sm = 0; sm < mfHit.sharedMesh.subMeshCount; sm++)
                                    {
                                        int smTris = (int)(mfHit.sharedMesh.GetIndexCount(sm) / 3);
                                        if (hit.triangleIndex < triCursor + smTris && sm < mr.sharedMaterials.Length && mr.sharedMaterials[sm] != null)
                                        {
                                            hitMat = mr.sharedMaterials[sm];
                                            break;
                                        }
                                        triCursor += smTris;
                                    }
                                }
                                if (hitMat != null && roadSet.Contains(hitMat.name.Replace(" (Instance)", "")))
                                    gridHits++;
                            }
                        }
                    }
                }
            }

            Debug.Log($"[SuzukaCircuit Audit] Tris={totalTris:N0} (limit 1,050,000) | Mats={matNames.Count} (limit 70) | NonReadable={nonReadable} | GridTyresOnRoad={gridHits}/80");
        }
    }
}
