"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) material contract.

Roles (F1ImportedCircuitDefinition):
  road    = drivable track surface & Belgian red-yellow kerbs (Road collider + track limits)
  ground  = runoff, gravel traps, pit lane, meadow grass, forest floor, concrete (Ground collider)
  barrier = armco guardrails, concrete barriers, tyre/Tecpro walls (Barrier collider)
  ignore  = visual-only buildings, grandstands, canopies, fences, banners, trees, creek water, trucks, backdrop

Strict substring hygiene:
  - Never put 'road' inside kerb or barrier material names
  - Never put 'stone' inside foliage/bark material names
  - Explicitly list Spa_StreetAsphalt in groundMaterials
  - Never put 'fia' inside any material name
  - Every texture > 1024 px includes '_2k' (max 2048 px)
"""

MATERIALS = {
    # Track & ground
    'Spa_Asphalt': dict(base='srgb_spa_track_asphalt.png', normal='linear_spa_asphalt_n.png', roughness=0.84, role='road'),
    'Spa_Kerb': dict(base='srgb_spa_kerb.png', normal=None, roughness=0.60, role='road'),
    'Spa_PitLane': dict(base='srgb_spa_pit_asphalt.png', normal='linear_spa_asphalt_n.png', roughness=0.84, role='ground', tile=6.0),
    'Spa_PitDecals': dict(base='srgb_spa_pitdecals.png', alpha='BLEND', roughness=0.72, role='ignore'),
    'Spa_RunOff': dict(base='srgb_spa_runoff_dark.png', normal='linear_spa_asphalt_n.png', roughness=0.82, role='ground', tile=8.0),
    'Spa_RunOffStripe': dict(base='srgb_spa_runoff_stripe.png', normal='linear_spa_asphalt_n.png', roughness=0.80, role='ground', tile=4.0),
    'Spa_Gravel': dict(base='srgb_spa_gravel.png', normal='linear_spa_gravel_n.png', roughness=0.95, role='ground', tile=6.0),
    'Spa_StreetAsphalt': dict(base='srgb_spa_street_asphalt.png', normal='linear_spa_asphalt_n.png', roughness=0.86, role='ground', tile=6.0),
    'Spa_Concrete': dict(base='srgb_spa_concrete.png', normal='linear_spa_pavement_n.png', roughness=0.88, role='ground', tile=6.0),
    'Spa_Pavement': dict(base='srgb_spa_pavement.png', normal='linear_spa_pavement_n.png', roughness=0.82, role='ground', tile=4.0),
    'Spa_Grass': dict(base='srgb_spa_grass.png', normal='linear_spa_grass_n.png', roughness=0.92, role='ground', tile=8.0),
    'Spa_ForestFloor': dict(base='srgb_spa_forest_floor.png', normal='linear_spa_forest_floor_n.png', roughness=0.94, role='ground', tile=12.0),
    'Spa_StartLine': dict(base='srgb_spa_startline.png', roughness=0.68, role='ignore'),
    'Spa_PropGridMarks': dict(base='srgb_spa_grid_marks.png', alpha='BLEND', roughness=0.72, role='ignore'),

    # Eau Rouge / Le Rohon creek water
    'Spa_Water': dict(base='srgb_spa_water.png', normal='linear_spa_water_n.png', color=(1, 1, 1, 1), metallic=0.0, roughness=0.08, role='ignore', tile=18.0),

    # Barriers & catch fences
    'Spa_ConcreteBarrier': dict(base='srgb_spa_barrier_concrete.png', roughness=0.85, role='barrier'),
    'Spa_Armco': dict(base='srgb_spa_armco.png', metallic=0.72, roughness=0.38, role='barrier'),
    'Spa_Tyres': dict(base='srgb_spa_block_barrier.png', roughness=0.84, role='barrier'),
    'Spa_BarrierPost': dict(base=None, color=(0.56, 0.58, 0.61, 1.0), metallic=0.74, roughness=0.44, role='ignore'),
    'Spa_FencePost': dict(base=None, color=(0.16, 0.17, 0.19, 1.0), metallic=0.40, roughness=0.56, role='ignore'),
    'Spa_Fence': dict(base='srgb_spa_fence.png', metallic=0.58, roughness=0.48, alpha='MASK', cutoff=0.5, double=True, role='ignore'),
    'Spa_Banner': dict(base='srgb_spa_banners.png', roughness=0.60, double=False, role='ignore'),
    'Spa_BannerBack': dict(base=None, color=(0.13, 0.14, 0.16, 1.0), metallic=0.35, roughness=0.55, role='ignore'),
    'Spa_BridgeBanner': dict(base='srgb_spa_bridge_banners.png', roughness=0.58, role='ignore'),

    # Pit complex & trackside micro-props
    'Spa_PitGarage': dict(base='srgb_spa_pit_garage_2k.png', normal='linear_spa_pit_garage_n_2k.png', roughness=0.64, role='ignore'),
    'Spa_PitAttenuator': dict(base='srgb_spa_pit_attenuator.png', roughness=0.65, role='ignore'),
    'Spa_PitSign80': dict(base='srgb_spa_pit_sign_80.png', roughness=0.55, role='ignore'),
    'Spa_TrackKit': dict(base='srgb_spa_trackkit.png', roughness=0.62, role='ignore'),
    'Spa_BrakeBoard': dict(base='srgb_spa_brake_boards.png', roughness=0.60, role='ignore'),
    'Spa_PropVideoScreen': dict(base='srgb_spa_video_screen.png', emissive=(0.85, 0.90, 1.0), roughness=0.25, role='ignore'),
    'Spa_PropFlagPanel': dict(base='srgb_spa_flag_panel.png', emissive=(0.35, 1.0, 0.45), roughness=0.25, role='ignore'),
    'Spa_PropPitStand': dict(base='srgb_spa_pit_stand.png', roughness=0.45, role='ignore'),

    # Buildings, Belgian Ardennes heritage masonry, Raidillon canopy, crowds & grandstands
    'Spa_FacadeTrim': dict(base='srgb_spa_facade_trim_2k.png', normal='linear_spa_facade_trim_n_2k.png', roughness=0.72, role='ignore'),
    'Spa_FacadeModern': dict(base='srgb_spa_facade_modern_2k.png', normal='linear_spa_facade_modern_n_2k.png', roughness=0.66, role='ignore'),
    'Spa_FacadeEndurance': dict(base='srgb_spa_facade_endurance_2k.png', normal='linear_spa_facade_endurance_n_2k.png', roughness=0.78, role='ignore'),
    'Spa_QuarryWall': dict(base='srgb_spa_facade_quarry_2k.png', normal='linear_spa_facade_quarry_n_2k.png', roughness=0.80, role='ignore'),
    'Spa_SlateRoof': dict(base='srgb_spa_slate_roof.png', normal='linear_spa_slate_roof_n.png', roughness=0.76, role='ignore'),
    'Spa_RoofMembrane': dict(base='srgb_spa_roof_membrane.png', normal='linear_spa_roof_membrane_n.png', roughness=0.84, role='ignore'),
    'Spa_Timber': dict(base='srgb_spa_timber.png', normal='linear_spa_timber_n.png', roughness=0.72, role='ignore'),
    'Spa_BldGlass': dict(base='srgb_spa_tower_glass.png', normal='linear_spa_tower_glass_n.png', metallic=0.48, roughness=0.16, role='ignore'),
    'Spa_GrandstandSeats': dict(base='srgb_spa_grandstand_seats.png', roughness=0.78, role='ignore'),
    'Spa_P2Crowd': dict(base='srgb_spa_crowd_2k.png', alpha='MASK', cutoff=0.48, double=True, roughness=0.88, role='ignore'),
    'Spa_P2StandFrame': dict(base=None, color=(0.78, 0.80, 0.84, 1.0), metallic=0.45, roughness=0.42, role='ignore'),
    'Spa_CanopyDark': dict(base='srgb_spa_roof_membrane.png', normal='linear_spa_roof_membrane_n.png', color=(0.24, 0.26, 0.30, 1.0), metallic=0.18, roughness=0.48, double=True, role='ignore'),

    # Landmarks & Paddock Team Transporters
    'Spa_LmWhiteSteel': dict(base=None, color=(0.88, 0.89, 0.91, 1.0), metallic=0.35, roughness=0.38, role='ignore'),
    'Spa_LmDarkSteel': dict(base=None, color=(0.14, 0.16, 0.19, 1.0), metallic=0.55, roughness=0.42, role='ignore'),
    'Spa_LmRedAccent': dict(base=None, color=(0.76, 0.11, 0.14, 1.0), metallic=0.30, roughness=0.34, role='ignore'),
    'Spa_LampHead': dict(base=None, color=(1.0, 0.97, 0.88, 1.0), emissive=(1.0, 0.94, 0.80), roughness=0.25, role='ignore'),
    'Spa_StartLight': dict(base=None, color=(0.95, 0.14, 0.14, 1.0), emissive=(0.95, 0.14, 0.14), roughness=0.25, role='ignore'),
    'Spa_TruckLivery': dict(base='srgb_spa_truck_livery.png', roughness=0.38, metallic=0.15, role='ignore'),

    # Ardennes temperate trees & woodland horizon backdrop
    'Spa_VegFoliage': dict(base='srgb_spa_veg_foliage_2k.png', alpha='MASK', cutoff=0.42, double=True, roughness=0.88, role='ignore'),
    'Spa_VegBark': dict(base='srgb_spa_veg_bark_2k.png', normal='linear_spa_veg_bark_n_2k.png', roughness=0.92, role='ignore'),
    'Spa_BackdropTerrain': dict(base='srgb_spa_backdrop_woods.png', roughness=0.95, role='ignore'),
}
