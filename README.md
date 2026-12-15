# Accert One Tracks — Dubai Circuit (Unity URP)

Mobile-targeted Unity URP track project featuring **Dubai Circuit** (5.27 km layout inspired by Abu Dhabi / Yas Marina GP), complete with ready-to-run Unity assets, custom `ApexFormula/*` mobile shaders, route and pit manifests, and the Python `TrackPipeline` source scripts.

## Included in This Repository
- **`Assets/Models/Circuits/DubaiCircuit/`**: Exported `dubai_circuit.glb`, mobile texture pack (`MobileTextures/`), and road/barrier normal & grime layers (`RoadLayers/`).
- **`Assets/Shaders/ApexFormula/`**: Custom mobile-optimized URP shaders (`ApexBuilding`, `ApexRoadSurface`, `ApexTrackSurface`, `MobileCrowd`, `MobileFoliage`, `MobileBark`, `MobileGrass`, `MobileWater`, `BackdropTerrain`).
- **`Assets/Resources/ApexFormula/Circuits/`**: Route (`Routes/DubaiCircuit.json`), pit boxes (`Pits/DubaiCircuit.json`), and surface manifests (`RoadDetail/`, `RoadLayers/`).
- **`Assets/Scripts/`**: Editor scene builder (`Editor/DubaiCircuitPreviewSetup.cs`) and runtime shader/atmosphere controller (`Runtime/DubaiCircuitShaderGlobals.cs`).
- **`Packages/` & `ProjectSettings/`**: Unity URP packages and project configuration.
- **`TrackPipeline/`**: Python track generation, texture baking, grounding/UV QA, and manifest installation scripts plus `SourceData/DubaiCircuit/` inputs.

## Previewing in Unity
1. Open the project folder in Unity (configured for Unity 6 / URP).
2. Open `Assets/Scenes/DubaiCircuit.unity`, or run **`ApexFormula > Dubai Circuit > Build & Open Preview Scene`** from the Unity top menu bar to configure materials, lighting, reflection probes, and colliders.

## Rebuilding Track Geometry via TrackPipeline (Optional)
Generated `Assets/` are already committed and ready to run in Unity. To regenerate `dubai_circuit.glb` and textures from `TrackPipeline`:
1. Clone the shared resource repository into `TrackPipeline/Resources`:
   ```bash
   git clone https://github.com/cleverfox-77/Resources TrackPipeline/Resources
   ```
2. Create a Python virtual environment and install dependencies (`numpy`, `scipy`, `shapely`, `Pillow`, `matplotlib`).
3. Build and install into `Assets/`:
   ```bash
   python TrackPipeline/dubai_build.py --install --pit-boxes Assets/Resources/ApexFormula/Circuits/Pits/DubaiCircuit.json
   python TrackPipeline/dubai_install_manifests.py
   ```
