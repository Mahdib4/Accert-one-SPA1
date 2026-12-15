"""Dubai Circuit (Abu Dhabi / Yas Marina GP) material contract.

Roles (F1ImportedCircuitDefinition):
  road    = drivable track surface & kerbs (Road collider + track limits)
  ground  = runoff, pit lane, desert sand, grass, concrete (Ground collider)
  barrier = concrete barriers, armco, tyres/tecpro, tunnel walls (Barrier collider)
  ignore  = visual-only buildings, landmarks, canopies, fences, banners, trees, water, yachts, props, backdrop

Strict substring hygiene:
  - Never put 'road' inside kerb or barrier material names
  - Never put 'stone' inside foliage/bark material names
  - Explicitly list Dubai_StreetAsphalt in groundMaterials
  - Every texture > 1024 px includes '_2k' (max 2048 px)
"""

MATERIALS = {
    # Track & ground
    'Dubai_Asphalt': dict(base='srgb_dubai_track_asphalt.png', normal='linear_dubai_asphalt_n.png', roughness=0.82, role='road'),
    'Dubai_Kerb': dict(base='srgb_dubai_kerb.png', normal=None, roughness=0.58, role='road'),
    'Dubai_PitLane': dict(base='srgb_dubai_pit_asphalt.png', normal='linear_dubai_asphalt_n.png', roughness=0.84, role='ground', tile=6.0),
    'Dubai_PitDecals': dict(base='srgb_dubai_pitdecals.png', alpha='BLEND', roughness=0.72, role='ignore'),
    'Dubai_RunOff': dict(base='srgb_dubai_runoff_blue.png', normal='linear_dubai_asphalt_n.png', roughness=0.82, role='ground', tile=8.0),
    'Dubai_RunOffStripe': dict(base='srgb_dubai_runoff_stripe.png', normal='linear_dubai_asphalt_n.png', roughness=0.80, role='ground', tile=4.0),
    'Dubai_StreetAsphalt': dict(base='srgb_dubai_street_asphalt.png', normal='linear_dubai_asphalt_n.png', roughness=0.86, role='ground', tile=6.0),
    'Dubai_Concrete': dict(base='srgb_dubai_concrete.png', normal='linear_dubai_pavement_n.png', roughness=0.88, role='ground', tile=6.0),
    'Dubai_Pavement': dict(base='srgb_dubai_pavement.png', normal='linear_dubai_pavement_n.png', roughness=0.82, role='ground', tile=4.0),
    'Dubai_Grass': dict(base='srgb_dubai_grass.png', normal='linear_dubai_grass_n.png', roughness=0.92, role='ground', tile=8.0),
    'Dubai_Sand': dict(base='srgb_dubai_sand.png', normal='linear_dubai_sand_n.png', roughness=0.95, role='ground', tile=14.0),
    'Dubai_StartLine': dict(base='srgb_dubai_startline.png', roughness=0.68, role='ignore'),
    'Dubai_PropGridMarks': dict(base='srgb_dubai_grid_marks.png', alpha='BLEND', roughness=0.72, role='ignore'),

    # Marina water
    'Dubai_Sea': dict(base='srgb_dubai_water.png', normal='linear_dubai_water_n.png', color=(1, 1, 1, 1), metallic=0.0, roughness=0.06, role='ignore', tile=24.0),

    # Barriers & catch fences
    'Dubai_ConcreteBarrier': dict(base='srgb_dubai_barrier_concrete.png', roughness=0.85, role='barrier'),
    'Dubai_Armco': dict(base='srgb_dubai_armco.png', metallic=0.72, roughness=0.38, role='barrier'),
    'Dubai_Tyres': dict(base='srgb_dubai_block_barrier.png', roughness=0.84, role='barrier'),
    'Dubai_TunnelWall': dict(base='srgb_dubai_tunnel_wall.png', roughness=0.72, role='barrier'),
    'Dubai_TunnelCeiling': dict(base='srgb_dubai_concrete.png', roughness=0.90, role='ignore'),
    'Dubai_BarrierPost': dict(base=None, color=(0.64, 0.66, 0.68, 1.0), metallic=0.72, roughness=0.42, role='ignore'),
    'Dubai_FencePost': dict(base=None, color=(0.15, 0.16, 0.18, 1.0), metallic=0.38, roughness=0.58, role='ignore'),
    'Dubai_Fence': dict(base='srgb_dubai_fence.png', metallic=0.58, roughness=0.48, alpha='MASK', cutoff=0.5, double=True, role='ignore'),
    'Dubai_Banner': dict(base='srgb_dubai_banners.png', roughness=0.62, double=False, role='ignore'),
    'Dubai_BannerBack': dict(base=None, color=(0.14, 0.15, 0.17, 1.0), metallic=0.35, roughness=0.55, role='ignore'),
    'Dubai_BridgeBanner': dict(base='srgb_dubai_bridge_banners.png', roughness=0.58, role='ignore'),

    # Pit complex & trackside micro-props
    'Dubai_PitGarage': dict(base='srgb_dubai_pit_garage_2k.png', normal='linear_dubai_pit_garage_n_2k.png', roughness=0.64, role='ignore'),
    'Dubai_PitAttenuator': dict(base='srgb_dubai_pit_attenuator.png', roughness=0.65, role='ignore'),
    'Dubai_PitSign80': dict(base='srgb_dubai_pit_sign_80.png', roughness=0.55, role='ignore'),
    'Dubai_TrackKit': dict(base='srgb_dubai_trackkit.png', roughness=0.62, role='ignore'),
    'Dubai_BrakeBoard': dict(base='srgb_dubai_brake_boards.png', roughness=0.60, role='ignore'),
    'Dubai_PropVideoScreen': dict(base='srgb_dubai_video_screen.png', emissive=(0.85, 0.90, 1.0), roughness=0.25, role='ignore'),
    'Dubai_PropFlagPanel': dict(base='srgb_dubai_fia_panel.png', emissive=(0.35, 1.0, 0.45), roughness=0.25, role='ignore'),
    'Dubai_PropPitStand': dict(base='srgb_dubai_pit_stand.png', roughness=0.45, role='ignore'),

    # Buildings, grandstands, crowds & iconic Abu Dhabi landmarks (all richly textured!)
    'Dubai_FacadeTrim': dict(base='srgb_dubai_facade_trim_2k.png', normal='linear_dubai_facade_trim_n_2k.png', roughness=0.72, role='ignore'),
    'Dubai_FacadeModern': dict(base='srgb_dubai_facade_modern_2k.png', normal='linear_dubai_facade_modern_n_2k.png', roughness=0.66, role='ignore'),
    'Dubai_FacadeLimestone': dict(base='srgb_dubai_facade_limestone_2k.png', normal='linear_dubai_facade_limestone_n_2k.png', roughness=0.78, role='ignore'),
    'Dubai_RoofMembrane': dict(base='srgb_dubai_roof_membrane.png', normal='linear_dubai_roof_membrane_n.png', roughness=0.84, role='ignore'),
    'Dubai_BldLight': dict(base='srgb_dubai_facade_modern_2k.png', normal='linear_dubai_facade_modern_n_2k.png', roughness=0.68, role='ignore'),
    'Dubai_BldSandstone': dict(base='srgb_dubai_facade_limestone_2k.png', normal='linear_dubai_facade_limestone_n_2k.png', roughness=0.78, role='ignore'),
    'Dubai_BldGlass': dict(base='srgb_dubai_tower_glass.png', normal='linear_dubai_tower_glass_n.png', metallic=0.48, roughness=0.16, role='ignore'),
    'Dubai_RoofLight': dict(base='srgb_dubai_roof_membrane.png', normal='linear_dubai_roof_membrane_n.png', roughness=0.80, role='ignore'),
    'Dubai_GrandstandSeats': dict(base='srgb_dubai_grandstand_seats.png', roughness=0.78, role='ignore'),
    'Dubai_P2Crowd': dict(base='srgb_dubai_crowd_2k.png', alpha='MASK', cutoff=0.48, double=True, roughness=0.88, role='ignore'),
    'Dubai_P2StandFrame': dict(base=None, color=(0.86, 0.88, 0.90, 1.0), metallic=0.45, roughness=0.40, role='ignore'),
    'Dubai_CanopyWhite': dict(base='srgb_dubai_canopy_ptfe.png', normal='linear_dubai_canopy_ptfe_n.png', metallic=0.06, roughness=0.46, double=True, role='ignore'),

    # Hero landmarks
    'Dubai_LmWhiteSteel': dict(base=None, color=(0.90, 0.91, 0.93, 1.0), metallic=0.35, roughness=0.38, role='ignore'),
    'Dubai_LmDarkSteel': dict(base=None, color=(0.14, 0.16, 0.19, 1.0), metallic=0.55, roughness=0.44, role='ignore'),
    'Dubai_LmHotelGlass': dict(base='srgb_dubai_hotel_glass_2k.png', normal='linear_dubai_hotel_glass_n_2k.png', metallic=0.52, roughness=0.15, role='ignore'),
    'Dubai_LmCanopyLED': dict(base='srgb_dubai_hotel_canopy_2k.png', normal='linear_dubai_hotel_canopy_n_2k.png', metallic=0.28, roughness=0.20, emissive=(0.35, 0.62, 0.95), double=True, role='ignore'),
    'Dubai_LmGoldTower': dict(base='srgb_dubai_tower_glass.png', normal='linear_dubai_tower_glass_n.png', color=(0.96, 0.84, 0.56, 1.0), metallic=0.60, roughness=0.18, role='ignore'),
    'Dubai_LmCrimsonRoof': dict(base=None, color=(0.76, 0.11, 0.14, 1.0), metallic=0.35, roughness=0.32, role='ignore'),
    'Dubai_LampHead': dict(base=None, color=(1.0, 0.97, 0.88, 1.0), emissive=(1.0, 0.94, 0.80), roughness=0.25, role='ignore'),
    'Dubai_StartLight': dict(base=None, color=(0.95, 0.14, 0.14, 1.0), emissive=(0.95, 0.14, 0.14), roughness=0.25, role='ignore'),

    # Yachts & timber quay decks
    'Dubai_P2YachtGloss': dict(base='srgb_dubai_yacht_2k.png', metallic=0.12, roughness=0.22, role='ignore'),
    'Dubai_P2YachtMatte': dict(base='srgb_dubai_yacht_2k.png', metallic=0.05, roughness=0.68, role='ignore'),
    'Dubai_P2YachtRail': dict(base='srgb_dubai_yacht_2k.png', metallic=0.75, roughness=0.28, role='ignore'),

    # Vegetation (MobileFoliage + MobileBark compatible)
    'Dubai_VegFoliage': dict(base='srgb_dubai_veg_foliage_2k.png', alpha='MASK', cutoff=0.45, double=True, roughness=0.78, role='ignore'),
    'Dubai_VegBark': dict(base='srgb_dubai_veg_bark_2k.png', normal='linear_dubai_veg_bark_n_2k.png', roughness=0.90, role='ignore'),

    # Outer desert/gulf backdrop
    'Dubai_BackdropTerrain': dict(base='srgb_dubai_backdrop_terrain.png', roughness=0.96, role='ignore'),
}
