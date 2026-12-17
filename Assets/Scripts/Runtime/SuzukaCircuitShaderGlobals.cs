using UnityEngine;

namespace ApexFormula.Circuits
{
    /// <summary>
    /// Binds SuzukaCircuit global shader uniforms (lap wear map, Mie sun, dust tint, canopies).
    /// Runs in both Edit Mode and Play Mode so preview lighting and shader layers stay synced.
    /// </summary>
    [ExecuteAlways]
    public sealed class SuzukaCircuitShaderGlobals : MonoBehaviour
    {
        public float lapLengthMeters = 5802.2f;
        public Color dustColor = new Color(0.260f, 0.250f, 0.230f, 1.0f);
        public Texture2D roadLapMap;
        public Texture2D roadMicro;
        public Texture2D roadMicroN;
        public Texture2D roadMid;
        public Texture2D grimeMap;
        public Texture2D grassMacro;
        public Texture2D backdropDetail;

        private static readonly int IdRoadLap = Shader.PropertyToID("_RoadLap");
        private static readonly int IdRoadMicro = Shader.PropertyToID("_RoadMicro");
        private static readonly int IdRoadMicroN = Shader.PropertyToID("_RoadMicroN");
        private static readonly int IdRoadMid = Shader.PropertyToID("_RoadMid");
        private static readonly int IdGrimeMap = Shader.PropertyToID("_GrimeMap");
        private static readonly int IdGrassMacro = Shader.PropertyToID("_GrassMacro");
        private static readonly int IdBackdropDetail = Shader.PropertyToID("_DetailMap");
        private static readonly int IdLapLength = Shader.PropertyToID("_LapLength");
        private static readonly int IdLapV = Shader.PropertyToID("_LapV");
        private static readonly int IdDustColor = Shader.PropertyToID("_DustColor");
        private static readonly int IdSunDir = Shader.PropertyToID("_ApexSunDir");

        private static readonly int IdBuildingQuality = Shader.PropertyToID("_ApexBuildingQuality");
        private static readonly int IdBuildingNight = Shader.PropertyToID("_ApexBuildingNight");
        private static readonly int IdBuildingWetness = Shader.PropertyToID("_ApexBuildingWetness");
        private static readonly int IdBuildingSnow = Shader.PropertyToID("_ApexBuildingSnow");
        private static readonly int IdFoliageWind = Shader.PropertyToID("_ApexFoliageWind");
        private static readonly int IdWindDirection = Shader.PropertyToID("_ApexWindDirection");
        private static readonly int IdFoliageWetness = Shader.PropertyToID("_ApexFoliageWetness");
        private static readonly int IdFoliageSnow = Shader.PropertyToID("_ApexFoliageSnow");
        private static readonly int IdFoliageNight = Shader.PropertyToID("_ApexFoliageNight");
        private static readonly int IdFoliageLook = Shader.PropertyToID("_ApexFoliageLook");
        private static readonly int IdFoliageLook2 = Shader.PropertyToID("_ApexFoliageLook2");
        private static readonly int IdGrassLook = Shader.PropertyToID("_ApexGrassLook");
        private static readonly int IdCrowdMotion = Shader.PropertyToID("_ApexCrowdMotion");

        private void OnEnable()
        {
            ApplyGlobals();
        }

        private void OnValidate()
        {
            ApplyGlobals();
        }

        private void Update()
        {
            ApplyGlobals();
        }

        public void ApplyGlobals()
        {
            float safeLap = Mathf.Max(100f, lapLengthMeters);
            Shader.SetGlobalFloat(IdLapLength, safeLap);
            Shader.SetGlobalFloat(IdLapV, 8.0f / safeLap);
            Shader.SetGlobalVector(IdDustColor, dustColor);

            if (roadLapMap != null) Shader.SetGlobalTexture(IdRoadLap, roadLapMap);
            if (roadMicro != null) Shader.SetGlobalTexture(IdRoadMicro, roadMicro);
            if (roadMicroN != null) Shader.SetGlobalTexture(IdRoadMicroN, roadMicroN);
            if (roadMid != null) Shader.SetGlobalTexture(IdRoadMid, roadMid);
            if (grimeMap != null) Shader.SetGlobalTexture(IdGrimeMap, grimeMap);
            if (grassMacro != null) Shader.SetGlobalTexture(IdGrassMacro, grassMacro);
            if (backdropDetail != null) Shader.SetGlobalTexture(IdBackdropDetail, backdropDetail);

            var sun = RenderSettings.sun;
            if (sun != null)
            {
                Vector3 toSun = -sun.transform.forward;
                Shader.SetGlobalVector(IdSunDir, new Vector4(toSun.x, toSun.y, toSun.z, 0f));
            }

            Shader.SetGlobalFloat(IdBuildingQuality, 1.0f);
            Shader.SetGlobalFloat(IdBuildingNight, 0.0f);
            Shader.SetGlobalFloat(IdBuildingWetness, 0.0f);
            Shader.SetGlobalFloat(IdBuildingSnow, 0.0f);

            Shader.SetGlobalFloat(IdFoliageWind, 0.90f);
            Shader.SetGlobalVector(IdWindDirection, new Vector4(0.75f, 0.0f, 0.66f, 0.90f));
            Shader.SetGlobalFloat(IdFoliageWetness, 0.0f);
            Shader.SetGlobalFloat(IdFoliageSnow, 0.0f);
            Shader.SetGlobalFloat(IdFoliageNight, 0.0f);
            Shader.SetGlobalVector(IdFoliageLook, new Vector4(1.0f, 0.78f, 0.76f, 0.44f));
            Shader.SetGlobalVector(IdFoliageLook2, new Vector4(0.65f, 0.0f, 0.0f, 0.0f));
            Shader.SetGlobalVector(IdGrassLook, new Vector4(1.0f, 0.35f, 0.58f, 0.10f));
            Shader.SetGlobalFloat(IdCrowdMotion, 1.0f);
        }
    }
}
