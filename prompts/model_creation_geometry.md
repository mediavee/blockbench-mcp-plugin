### Build clean silhouettes first, then pack UVs and bake studio pixel art

- Establish three scale tiers (primary silhouette, secondary structural forms, tertiary rivets/trim/accents) rather than stacking uniform cubes.
- Keep bone pivots at physical joints (hips, shoulders, neck, hinges) rather than `[0, 0, 0]`.
- Avoid coplanar overlapping faces (Z-fighting): offset recessed panels or armor layers by at least `0.05` units or use `inflate`.
- After blocking out geometry, run `pack_uv_atlas` and `paint_model_procedural` (with studio recipes, 1px edge highlights, ASCII glyphs for focal details, and 3D `ao` baking) for crisp, non-overlapping pixel art.
- For Bedrock `.geo.json` imports, you can also use `from_geo_json` to import directly into Blockbench.
