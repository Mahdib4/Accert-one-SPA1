"""Suzuka Circuit (SuzukaCircuit, Japan) material contract.

Roles (F1ImportedCircuitDefinition):
  road    = drivable track surface & Suzuka Red-White kerbs (Road collider + track limits)
  ground  = runoff, green astroturf strips, gravel traps, pit lane, meadow grass, forest floor, concrete
  barrier = armco guardrails, concrete barriers, tunnel retaining walls, tyre/Tecpro walls
  ignore  = buildings, grandstands, canopies, Ferris Wheel, fences, banners, trees, water, trucks, backdrop

Strict substring hygiene:
  - Never put 'road' inside kerb or barrier material names
  - Never put 'stone' inside foliage/bark material names
  - Explicitly list Suzuka_StreetAsphalt in groundMaterials
  - Never put 'fia' inside any material name
  - Every texture > 1024 px includes '_2k' (max 2048 px)
"""

MATERIALS = {
    # Track & ground
    'Suzuka_Asphalt': dict(base='srgb_suzuka_track_asphalt.png', normal='linear_suzuka_asphalt_n.png', roughness=0.84, role='road'),
    'Suzuka_Kerb': dict(base='srgb_suzuka_kerb.png', normal=None, roughness=0.58, role='road'),
    'Suzuka_SausageKerb': dict(base='srgb_suzuka_sausage_kerb.png', normal=None, roughness=0.52, role='road'),
    'Suzuka_PitLane': dict(base='srgb_suzuka_pit_asphalt.png', normal='linear_suzuka_asphalt_n.png', roughness=0.84, role='ground', tile=6.0),
    'Suzuka_PitDecals': dict(base='srgb_suzuka_pitdecals.png', alpha='BLEND', roughness=0.72, role='ignore'),
    'Suzuka_RunOff': dict(base='srgb_suzuka_runoff_dark.png', normal='linear_suzuka_asphalt_n.png', roughness=0.82, role='ground', tile=8.0),
    'Suzuka_RunOffStripe': dict(base='srgb_suzuka_runoff_stripe.png', normal='linear_suzuka_grass_n.png', roughness=0.78, role='ground', tile=4.0),
    'Suzuka_Gravel': dict(base='srgb_suzuka_gravel.png', normal='linear_suzuka_gravel_n.png', roughness=0.95, role='ground', tile=6.0),
    'Suzuka_StreetAsphalt': dict(base='srgb_suzuka_street_asphalt.png', normal='linear_suzuka_asphalt_n.png', roughness=0.86, role='ground', tile=6.0),
    'Suzuka_Concrete': dict(base='srgb_suzuka_concrete.png', normal='linear_suzuka_pavement_n.png', roughness=0.86, role='ground', tile=6.0),
    'Suzuka_Pavement': dict(base='srgb_suzuka_pavement.png', normal='linear_suzuka_pavement_n.png', roughness=0.82, role='ground', tile=4.0),
    'Suzuka_Grass': dict(base='srgb_suzuka_grass.png', normal='linear_suzuka_grass_n.png', roughness=0.92, role='ground', tile=8.0),
    'Suzuka_ForestFloor': dict(base='srgb_suzuka_forest_floor.png', normal='linear_suzuka_forest_floor_n.png', roughness=0.94, role='ground', tile=12.0),
    'Suzuka_StartLine': dict(base='srgb_suzuka_startline.png', roughness=0.68, role='ignore'),
    'Suzuka_PropGridMarks': dict(base='srgb_suzuka_grid_marks.png', alpha='BLEND', roughness=0.72, role='ignore'),

    # Suzuka creeks & Motopia ponds
    'Suzuka_Water': dict(base='srgb_suzuka_water.png', normal='linear_suzuka_water_n.png', color=(1, 1, 1, 1), metallic=0.0, roughness=0.08, role='ignore', tile=18.0),

    # Barriers, Crossover Underpass walls & catch fences
    'Suzuka_ConcreteBarrier': dict(base='srgb_suzuka_barrier_concrete.png', roughness=0.84, role='barrier'),
    'Suzuka_TunnelWall': dict(base='srgb_suzuka_tunnel_wall.png', normal='linear_suzuka_pavement_n.png', roughness=0.84, role='barrier'),
    'Suzuka_Armco': dict(base='srgb_suzuka_armco.png', metallic=0.72, roughness=0.38, role='barrier'),
    'Suzuka_Tyres': dict(base='srgb_suzuka_block_barrier.png', roughness=0.84, role='barrier'),
    'Suzuka_BarrierPost': dict(base=None, color=(0.56, 0.58, 0.61, 1.0), metallic=0.74, roughness=0.44, role='ignore'),
    'Suzuka_FencePost': dict(base=None, color=(0.16, 0.17, 0.19, 1.0), metallic=0.40, roughness=0.56, role='ignore'),
    'Suzuka_Fence': dict(base='srgb_suzuka_fence.png', metallic=0.58, roughness=0.48, alpha='MASK', cutoff=0.5, double=True, role='ignore'),
    'Suzuka_Banner': dict(base='srgb_suzuka_banners.png', roughness=0.60, double=False, role='ignore'),
    'Suzuka_BannerBack': dict(base=None, color=(0.13, 0.14, 0.16, 1.0), metallic=0.35, roughness=0.55, role='ignore'),
    'Suzuka_BridgeBanner': dict(base='srgb_suzuka_bridge_banners.png', roughness=0.58, role='ignore'),

    # Pit complex & trackside micro-props
    'Suzuka_PitGarage': dict(base='srgb_suzuka_pit_garage_2k.png', normal='linear_suzuka_pit_garage_n_2k.png', roughness=0.64, role='ignore'),
    'Suzuka_PitAttenuator': dict(base='srgb_suzuka_pit_attenuator.png', roughness=0.65, role='ignore'),
    'Suzuka_PitSign80': dict(base='srgb_suzuka_pit_sign_80.png', roughness=0.55, role='ignore'),
    'Suzuka_TrackKit': dict(base='srgb_suzuka_trackkit.png', roughness=0.62, role='ignore'),
    'Suzuka_BrakeBoard': dict(base='srgb_suzuka_brake_boards.png', roughness=0.60, role='ignore'),
    'Suzuka_PropVideoScreen': dict(base='srgb_suzuka_video_screen.png', emissive=(0.85, 0.90, 1.0), roughness=0.25, role='ignore'),
    'Suzuka_PropFlagPanel': dict(base='srgb_suzuka_flag_panel.png', emissive=(0.35, 1.0, 0.45), roughness=0.25, role='ignore'),
    'Suzuka_PropPitStand': dict(base='srgb_suzuka_pit_stand.png', roughness=0.45, role='ignore'),

    # Japanese Architecture, Grandstands, Ferris Wheel & Crowds
    'Suzuka_FacadeTrim': dict(base='srgb_suzuka_facade_trim_2k.png', normal='linear_suzuka_facade_trim_n_2k.png', roughness=0.70, role='ignore'),
    'Suzuka_FacadeModern': dict(base='srgb_suzuka_facade_modern_2k.png', normal='linear_suzuka_facade_modern_n_2k.png', roughness=0.62, role='ignore'),
    'Suzuka_FacadePanel': dict(base='srgb_suzuka_facade_panel_2k.png', normal='linear_suzuka_facade_panel_n_2k.png', roughness=0.74, role='ignore'),
    'Suzuka_TileRoof': dict(base='srgb_suzuka_tile_roof.png', normal='linear_suzuka_tile_roof_n.png', roughness=0.74, role='ignore'),
    'Suzuka_RoofMembrane': dict(base='srgb_suzuka_roof_membrane.png', normal='linear_suzuka_roof_membrane_n.png', roughness=0.84, role='ignore'),
    'Suzuka_BldGlass': dict(base='srgb_suzuka_tower_glass.png', normal='linear_suzuka_tower_glass_n.png', metallic=0.48, roughness=0.16, role='ignore'),
    'Suzuka_GrandstandSeats': dict(base='srgb_suzuka_grandstand_seats.png', roughness=0.78, role='ignore'),
    'Suzuka_P2Crowd': dict(base='srgb_suzuka_crowd_2k.png', alpha='MASK', cutoff=0.48, double=True, roughness=0.88, role='ignore'),
    'Suzuka_P2StandFrame': dict(base=None, color=(0.82, 0.84, 0.88, 1.0), metallic=0.45, roughness=0.42, role='ignore'),
    'Suzuka_CanopyWhite': dict(base='srgb_suzuka_roof_membrane.png', normal='linear_suzuka_roof_membrane_n.png', color=(0.94, 0.95, 0.97, 1.0), metallic=0.12, roughness=0.44, double=True, role='ignore'),

    # Ferris Wheel, Landmarks & Team Transporters
    'Suzuka_LmWhiteSteel': dict(base=None, color=(0.90, 0.91, 0.93, 1.0), metallic=0.38, roughness=0.36, role='ignore'),
    'Suzuka_LmDarkSteel': dict(base=None, color=(0.15, 0.17, 0.21, 1.0), metallic=0.55, roughness=0.42, role='ignore'),
    'Suzuka_LmRedAccent': dict(base=None, color=(0.82, 0.12, 0.14, 1.0), metallic=0.32, roughness=0.34, role='ignore'),
    'Suzuka_FerrisGondola': dict(base='srgb_suzuka_ferris_gondola.png', roughness=0.36, metallic=0.22, role='ignore'),
    'Suzuka_FerrisGlow': dict(base=None, color=(1.0, 0.32, 0.28, 1.0), emissive=(1.0, 0.35, 0.30), roughness=0.25, role='ignore'),
    'Suzuka_LampHead': dict(base=None, color=(1.0, 0.97, 0.88, 1.0), emissive=(1.0, 0.94, 0.80), roughness=0.25, role='ignore'),
    'Suzuka_StartLight': dict(base=None, color=(0.95, 0.14, 0.14, 1.0), emissive=(0.95, 0.14, 0.14), roughness=0.25, role='ignore'),
    'Suzuka_LeaderTower': dict(base='srgb_suzuka_leader_tower.png', emissive=(0.92, 0.94, 0.96), roughness=0.26, role='ignore'),
    'Suzuka_TruckLivery': dict(base='srgb_suzuka_truck_livery.png', roughness=0.38, metallic=0.15, role='ignore'),

    # Mie temperate cedar/maple/oak trees & Suzuka hills horizon backdrop
    'Suzuka_VegFoliage': dict(base='srgb_suzuka_veg_foliage_2k.png', alpha='MASK', cutoff=0.42, double=True, roughness=0.88, role='ignore'),
    'Suzuka_VegBark': dict(base='srgb_suzuka_veg_bark_2k.png', normal='linear_suzuka_veg_bark_n_2k.png', roughness=0.92, role='ignore'),
    'Suzuka_BackdropTerrain': dict(base='srgb_suzuka_backdrop_woods.png', roughness=0.95, role='ignore'),
}
