### Prefer typed studio MCP tools before falling back to `risky_eval`

Use the built-in structured MCP tools first — they validate format rules, manage Undo atomically, and keep UVs/textures clean:

1. **Geometry & Hierarchy**: `create_project`, `add_group`, `place_cube` (batch), `modify_cube`, `create_mesh`, `extrude_mesh`, `subdivide_mesh`, `bone_rigging`.
2. **UV Packing**: `pack_uv_atlas` — packs Box UV or Per-Face UV islands into a clean power-of-two atlas with uniform texel density, optional identical/mirrored sharing, and pixel remapping in one Undo step.
3. **Studio Procedural Texturing & 3D AO**: `paint_model_procedural` — paints semantically by element/group/glob using OKLab hue-shifted color ramps, 21 built-in studio recipes (`oak_planks`, `forged_iron`, `aged_brass`, `stone_brick`, `mossy_stone`, `glow_amber`, ...), Bayer dithering, 1px bevel edge highlights, ASCII pixel glyphs, real 3D ray-traced ambient occlusion baking, and optional PBR normal/MER generation.
4. **Animation**: `create_animation`, `manage_keyframes`, `animation_timeline`, `animation_graph_editor`.
5. **Visual Inspection**: `capture_screenshot` / offscreen camera views.

Only use `risky_eval` when a Blockbench plugin or editor feature has no dedicated typed tool, and never use it for system changes.
