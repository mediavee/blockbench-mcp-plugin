/**
 * Built-in MCP resources providing concise, studio-grade 3D craft knowledge on demand
 * without bloating tool schemas or initial instructions.
 *
 * @module
 */

import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { buildHueShiftedRamp, PALETTE_ALIASES, PATTERN_KINDS, RECIPES } from "@/lib/texturing";

const CRAFT_WORKFLOW_GUIDE = `# Studio 3D Craft Workflow (Headless Blockbench)

Follow this fast loop to produce studio-grade models in minimal tool calls:

1. **Choose format & scale**:
   - \`java_block\`: blocks/items (-16..32, origin centered at [8, 0, 8], group rotation forbidden).
   - \`bedrock\` / \`geckolib_model\`: articulated mobs, props, blocks with bones (origin at [0, 0, 0], front is -Z).
   - \`free\`: generic 3D with arbitrary meshes, lathe profiles, sweeps, and PBR.
2. **Authentic Minecraft Silhouette, Proportions & Zero-Mixel Grid**:
   - Give every character, creature, prop, or block an unmistakable **Minecraft / Minecraft Dungeons / Vanilla+ feel** tailored to its archetype:
     - **Humanoids & NPCs**: anchor on classic Minecraft proportions (\`8×8×8\` head, \`8×12×4\` torso, \`4×12×4\` arms/legs, \`~32u\` tall; scale cleanly for agile scouts vs heavy brutes/bosses) so torsos stay athletic and heads never feel oversized/chibi.
     - **Creatures, bosses & props**: use bold, expressive proportions with clear negative space and a clean three-tier scale hierarchy (primary mass, secondary structural forms on clean \`15° / 22.5° / 45°\` tilts, tertiary accents).
   - **Second-layer clothing & hair via \`inflate\` (\`0.25–0.5\`)**: build jackets, tunics, sleeves, hoods, scarves, boots, gloves, and hair fringes as thin Minecraft second-layer shells using \`inflate: 0.25–0.5\` over the base limb/torso cube — avoid wrapping every limb in bulky \`1–2u\` bricks that turn silhouettes into puffy toys. Reserve thick \`1–2u\` plates for genuinely heavy pauldrons, buckles, helmets, or shields.
   - **Flat \`0\`-thickness alpha planes + pixel-art restraint**: use \`0\`-thickness planes (\`from[axis] === to[axis]\`) and crisp pixel-art texture detail for thin shapes (blades, feathers, cloak hems, brows, foliage, straps, filigree) instead of stair-stepping \`1×1\` voxel lumps.
   - **Zero mixels (strict pixel grid)**: keep solid cube sizes to whole integers (\`[8, 8, 8]\`, \`[8, 12, 4]\`, \`[4, 12, 4]\`) and default to **\`texel_density: 1\`** (16 px per Minecraft block) so every texel has identical real-world size. Avoid fractional solid dimensions (\`1.3\`, \`0.7\`) that cause warped mixels.
   - Build only the left half (\`*_l\`), then use \`mirror\` for guaranteed mathematical symmetry.
   - Use \`add_stack\`, \`add_profile\` (lathe), \`add_sweep\` (with \`rig: true\` for tails/horns), \`duplicate\` (linear or \`full_circle: true\` radial rings), and \`attach\` (flush or \`seat: 0.25\` contact) instead of manual coordinate math.
3. **Rig, pivots & clean joints**:
   - Place every bone pivot at its physical joint using \`auto_pivot\` (\`rule: "joint"\`) or \`attach { auto_pivot: true }\`. Never leave a head or limb pivoted at \`[0, 0, 0]\`.
   - Seat adjacent two-segment limb bones (shoulders, elbows, hips, knees) cleanly together without leaving puppet-like gaps — the geometry and animation gates automatically allow natural direct parent-child joint seating, \`inflate\` clothing seams, and rotational limb bends while still catching real collisions.
4. **UV layout & texel density**:
   - Pack UVs cleanly with \`layout_uv\` (inside \`bbmodel_edit\` or \`bbmodel_layout_uv\`). Enable \`share: { identical: true, mirrored: true }\` to keep atlas compact and texel density uniform.
5. **Procedural studio pixel art + 3D AO**:
   - Paint semantically by target/group/glob with \`bbmodel_paint\`: layer \`material\` recipes, \`edge\` bevel highlights/shadows, \`pixels\` ASCII glyphs for eyes/runes/locks, \`light\` for top-left readability, and \`ao\` for real 3D ray-traced crevice shading.
6. **Animate cleanly**:
   - Use \`set_keyframes\` with named easing presets (\`ease_in_out\`, \`overshoot\`, \`snap\`), \`mirror_animation { phase_offset: 0.5 }\` for contralateral walk/run cycles, \`cycle_wave\` for breathing/bobbing, \`follow_through\` for tails/ears, and \`close_loop\` for seamless loops.
7. **Validate & critique**:
   - Run \`bbmodel_validate\` (catches Z-fighting, OBB interpenetration, floating parts, UV/transparent-texel defects, rig pivots) and \`bbmodel_review\` (0-100 score + prioritized fixes).
8. **Visual inspection**:
   - Run \`bbmodel_contact_sheet\` (1 labeled 6-view grid + 16/32/64px icon strip), \`bbmodel_uv_map\` (zero-GPU atlas audit), diagnostic \`bbmodel_render\` (\`silhouette\`, \`value\`, \`wireframe\`, \`texel_density\`, \`rig\`), and \`bbmodel_filmstrip\` for animations.
`;

const PIXEL_ART_GUIDE = `# Studio Pixel-Art & Procedural Texturing Guide

## Core Visual Taste Rules (Minecraft / Vanilla+ Craft)
- **Zero mixels & 1:1 grid**: Prefer \`texel_density: 1\` with integer cube dimensions so every pixel aligns with Minecraft's 16px-per-block world scale.
- **Hue-shifted ramps (Jappa style)**: Never shade toward pure black or white. Built-in recipes and \`palette\` specs shift shadows cooler (blue-violet) and highlights warmer (golden yellow) in perceptual OKLab space.
- **Restrained, gravity-aware weathering**: Keep surfaces calm and readable. Apply \`moss_clusters\` / \`cracks\` selectively where gravity or age places them (top faces \`faces: ["up"]\`, bases, shoulders) — never scatter bright speckles across every vertical face like military camo.
- **Value contrast without blown highlights**: Separate adjacent materials clearly (e.g., dark forged iron vs warm wood vs glowing eyes). Do NOT stack strong \`edge\` + high-strength \`light\` on bright recipes like \`gold_trim\` — keep \`light.strength <= 0.3\` or target darker base materials so highlights stay rich rather than pure white. Verify with \`bbmodel_render { mode: "value" }\`.
- **1px top-left edge bevel + 3D AO**: Add an \`edge\` layer (\`highlight: 1, shadow: 1, sides: "all"\`) and an \`ao\` layer (\`strength: 0.65, mode: "palette_step"\`) so overhangs and joints pop under flat Minecraft \`game\` lighting.
- **Expressive focal pixels**: Use \`pixels\` ASCII glyphs with \`align: "center"\` for iconic Minecraft faces (deep brows, glowing 2px eyes, nose/jaw shadow, carved runes, locks) — stays upright regardless of UV flip or rotation.
- **Emissive cores**: Glow recipes (\`glow_amber\`, \`glow_cyan\`, \`glow_emerald\`) are automatically protected from AO darkening and populate the emissive channel when \`generate_pbr: true\`.

## Built-in Studio Material Recipes (${Object.keys(RECIPES).length})
${Object.keys(RECIPES)
  .sort()
  .map((name) => `- \`${name}\``)
  .join("\n")}

Read \`bbmodel://palettes\` for the full hex ramps and palette aliases.
`;

const ANIMATION_GUIDE = `# Blockbench 5.0 Animation Craft Guide

- **Sign convention (5.0)**: Bone rotations are Euler ZYX degrees added to rest pose; position is model units; scale is multiplier.
- **Pivots first**: Run \`auto_pivot { rule: "joint" }\` before keying so limbs swing cleanly around hips/shoulders without detaching or sinking.
- **Fast authoring ops in \`bbmodel_edit\`**:
  - \`set_keyframes\`: batch multiple bones/channels with easing presets (\`linear\`, \`ease_in\`, \`ease_out\`, \`ease_in_out\`, \`overshoot\`, \`snap\`) that emit exact cubic Bezier handles.
  - \`mirror_animation\`: mirror \`leg_l\` → \`leg_r\` with \`phase_offset: 0.5\` for alternating walk/trot cycles.
  - \`cycle_wave\`: smooth sine/cosine/triangle waves as \`catmullrom\` keys or live \`molang\` expressions.
  - \`follow_through\`: propagate delayed secondary motion down chains like \`["tail_1", "tail_2", "tail_3"]\`.
  - \`close_loop\`: guarantee matching start/end poses for \`loop: "loop"\` clips.
- **Expressive weight & swing**: Use bold, readable Minecraft motion arcs (e.g., \`25-35°\` limb swings for heavy golems/mobs, subtle torso counter-lean and head stabilization, clear bounce on stride) rather than stiff \`±10°\` micro-ticks.
- **Verification**:
  - \`bbmodel_validate_animations\` checks exact Bezier + Molang trajectories for \`ground_sink\`, OBB \`detachment\`, \`loop_continuity\`, and \`animated_interpenetration\`.
  - \`bbmodel_filmstrip\` renders 6-12 evenly spaced animation frames in one labeled contact strip with fixed framing.
`;

function palettesJson(): string {
  const recipes = Object.fromEntries(
    Object.entries(RECIPES)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, recipe]) => [
        name,
        {
          description: recipe.description,
          grain: recipe.grain,
          palettes: Object.fromEntries(
            Object.entries(recipe.palettes).map(([key, spec]) => [
              key,
              {
                base: spec.base,
                colors: buildHueShiftedRamp(spec.base, spec.steps, spec.ramp),
                physical: spec.physical,
              },
            ]),
          ),
        },
      ]),
  );
  return JSON.stringify({ recipes, aliases: PALETTE_ALIASES, patterns: PATTERN_KINDS }, null, 2);
}

/** Registers studio craft guides and palette references as MCP resources. */
export function registerHeadlessResources(server: McpServer): void {
  const registerText = (name: string, uri: string, title: string, description: string, mimeType: string, body: () => string): void => {
    server.registerResource(name, uri, { title, description, mimeType }, async () => ({
      contents: [{ uri, mimeType, text: body() }],
    }));
  };

  registerText(
    "craft-workflow",
    "bbmodel://guides/craft-workflow",
    "Studio 3D Craft Workflow",
    "8-step workflow for building studio-grade Blockbench models in minimal tool calls.",
    "text/markdown",
    () => CRAFT_WORKFLOW_GUIDE,
  );
  registerText(
    "pixel-art-guide",
    "bbmodel://guides/pixel-art",
    "Pixel-Art & Procedural Texturing Guide",
    "Hue-shifting, value contrast, 3D AO baking, glyph placement, and the 21 studio material recipes.",
    "text/markdown",
    () => PIXEL_ART_GUIDE,
  );
  registerText(
    "animation-guide",
    "bbmodel://guides/animation",
    "Animation Craft Guide",
    "Pivots, 5.0 sign conventions, easing presets, contralateral mirroring, follow-through, Molang, and loop validation.",
    "text/markdown",
    () => ANIMATION_GUIDE,
  );
  registerText(
    "studio-palettes",
    "bbmodel://palettes",
    "Studio Palettes & Recipes Catalog",
    "Machine-readable catalog of all built-in OKLab hue-shifted material recipes, hex ramps, physical properties, and pattern names.",
    "application/json",
    palettesJson,
  );
}
