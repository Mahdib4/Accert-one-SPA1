using UnityEngine;

namespace ApexFormula.DubaiCircuit
{
    /// <summary>
    /// Binds global lighting, foliage look, building quality, and crowd animation shader parameters
    /// required by Assets/Shaders/ApexFormula/* in both Edit Mode and Play Mode, and gently cycles
    /// the W Abu Dhabi Hotel LED grid-shell wave color in Play Mode.
    /// </summary>
    [ExecuteAlways]
    public class DubaiCircuitShaderGlobals : MonoBehaviour
    {
        public Material hotelCanopyMaterial;

        private static readonly int PropBuildingQuality = Shader.PropertyToID("_ApexBuildingQuality");
        private static readonly int PropBuildingNight = Shader.PropertyToID("_ApexBuildingNight");
        private static readonly int PropBuildingWetness = Shader.PropertyToID("_ApexBuildingWetness");
        private static readonly int PropBuildingSnow = Shader.PropertyToID("_ApexBuildingSnow");

        private static readonly int PropFoliageWind = Shader.PropertyToID("_ApexFoliageWind");
        private static readonly int PropWindDirection = Shader.PropertyToID("_ApexWindDirection");
        private static readonly int PropFoliageWetness = Shader.PropertyToID("_ApexFoliageWetness");
        private static readonly int PropFoliageSnow = Shader.PropertyToID("_ApexFoliageSnow");
        private static readonly int PropFoliageNight = Shader.PropertyToID("_ApexFoliageNight");
        private static readonly int PropFoliageLook = Shader.PropertyToID("_ApexFoliageLook");
        private static readonly int PropFoliageLook2 = Shader.PropertyToID("_ApexFoliageLook2");

        private static readonly int PropGrassLook = Shader.PropertyToID("_ApexGrassLook");
        private static readonly int PropCrowdMotion = Shader.PropertyToID("_ApexCrowdMotion");
        private static readonly int PropEmissionColor = Shader.PropertyToID("_EmissionColor");

        private void OnEnable()
        {
            ApplyGlobals();
        }

        private void Update()
        {
            ApplyGlobals();

            if (Application.isPlaying && hotelCanopyMaterial != null)
            {
                float t = Time.time * 0.22f;
                Color cyan = new Color(0.18f, 0.80f, 1.05f);
                Color indigo = new Color(0.38f, 0.44f, 1.15f);
                Color violet = new Color(0.88f, 0.26f, 0.92f);
                float u = Mathf.Repeat(t, 3.0f);
                Color c = u < 1f
                    ? Color.Lerp(cyan, indigo, u)
                    : (u < 2f ? Color.Lerp(indigo, violet, u - 1f) : Color.Lerp(violet, cyan, u - 2f));
                hotelCanopyMaterial.SetColor(PropEmissionColor, c * 1.45f);
            }
        }

        private static void ApplyGlobals()
        {
            Shader.SetGlobalFloat(PropBuildingQuality, 1.0f);
            Shader.SetGlobalFloat(PropBuildingNight, 0.22f);
            Shader.SetGlobalFloat(PropBuildingWetness, 0.0f);
            Shader.SetGlobalFloat(PropBuildingSnow, 0.0f);

            Shader.SetGlobalFloat(PropFoliageWind, 0.85f);
            Shader.SetGlobalVector(PropWindDirection, new Vector4(0.8f, 0.0f, 0.6f, 0.9f));
            Shader.SetGlobalFloat(PropFoliageWetness, 0.0f);
            Shader.SetGlobalFloat(PropFoliageSnow, 0.0f);
            Shader.SetGlobalFloat(PropFoliageNight, 0.22f);
            Shader.SetGlobalVector(PropFoliageLook, new Vector4(1.0f, 0.72f, 0.70f, 0.42f));
            Shader.SetGlobalVector(PropFoliageLook2, new Vector4(0.55f, 0.0f, 0.0f, 0.0f));

            Shader.SetGlobalVector(PropGrassLook, new Vector4(1.0f, 0.45f, 0.55f, 0.12f));
            Shader.SetGlobalFloat(PropCrowdMotion, 1.0f);
        }
    }
}
