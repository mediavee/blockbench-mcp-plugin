### Build authentic Minecraft silhouettes first, then pack UVs and bake studio pixel art

- **Zero mixels & Minecraft soul**: Use whole-integer cube dimensions (`1 px = 1 unit`, `texel_density: 1`) and bold, chunky Mojang/Vanilla+ proportions (hero torso, expressive head/brow/eyes, sturdy limbs with clear negative space) rather than generic stacked boxes or fractional sub-unit strips.
- Establish three scale tiers (primary silhouette, secondary structural forms, tertiary rivets/trim/accents) with clean `15° / 22.5° / 45°` tilts where needed.
- Keep bone pivots at physical joints (hips, shoulders, neck, hinges) rather than `[0, 0, 0]`.
- Avoid coplanar overlapping faces (Z-fighting): offset recessed panels or armor layers by at least `0.05` units or use `inflate`.
- After blocking out geometry, run `pack_uv_atlas` and `paint_model_procedural` (with studio recipes, gravity-aware weathering on top/crevice faces, restrained 1px edge highlights, ASCII glyphs for expressive eyes/runes, and 3D `ao` baking) for crisp, non-overlapping Minecraft pixel art.
- For Bedrock `.geo.json` imports, you can also use `from_geo_json` to import directly into Blockbench.
