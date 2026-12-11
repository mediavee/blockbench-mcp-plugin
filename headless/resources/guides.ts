/**
 * Built-in MCP resources providing concise, studio-grade 3D craft knowledge on demand
 * without bloating tool schemas or initial instructions.
 *
 * @module
 */

import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { buildHueShiftedRamp, PALETTE_ALIASES, PATTERN_KINDS, RECIPES } from "@/lib/texturing";

const CRAFT_WORKFLOW_GUIDE = `# Studio 3D Craft Workflow (Headless Blockbench)

1. **Format & coordinate system**:
   - \`java_block\`: blocks/items (\`-16..32\`, center \`[8, 0, 8]\`, no group rotation).
   - \`bedrock\` / \`geckolib_model\`: articulated mobs, bosses, props (origin \`[0, 0, 0]\`, grounded at \`y = 0\`, front \`-Z\`).
   - \`free\`: arbitrary meshes, lathes, sweeps, and PBR.

2. **Proportions, Layering & Zero-Mixel Grid**:
   - **Archetype proportions**: for humanoids/NPCs, anchor on Minecraft's readable proportions (\`8×8×8\` head, \`8×12×4\` torso, \`4×12×4\` limbs, \`~32u\` tall; scale cleanly for brutes or towering bosses) so heads never look chibi. For creatures/bosses/props, build strong primary/secondary/tertiary mass hierarchy with \`15° / 22.5° / 45°\` structural tilts.
   - **Second-layer clothing via \`inflate\` (\`0.25–0.5\`)**: build jackets, tunics, sleeves, hoods, scarves, cuffs, boots, and hair fringes as \`inflate\` shells over base limbs/torso (vary slightly across overlapping layers, e.g. \`0.25\` vs \`0.45\`, to avoid Z-fighting). Reserve thick \`1–2u+\` plates for heavy pauldrons, shields, crowns, and weapons.
   - **Flat \`0\`-thickness alpha planes vs solid weapons**: use \`0\`-thickness alpha planes for genuinely paper-thin shapes (wing membranes, feathers, frayed cloak/tunic hems, foliage, decals, brow wisps). Give **weapons and props** (swords, axes, bows, staves) at least a \`1u\` solid core (optionally paired with \`0\`-thickness bevel/edge accents) so they read clearly from both front and profile.
   - **Zero mixels**: keep solid cube sizes to whole integers with **\`texel_density: 1\`** (16 px/block).
   - **Fast modeling ops**: build left side (\`*_l\`) then \`mirror\`; use \`add_stack\`, \`add_profile\`, \`add_sweep\` (\`rig: true\`), \`duplicate\` (linear/radial), and \`attach\`.

3. **Socketed Joints & Centered Pivots (NO Empty Joint Gaps!)**:
   - **Emboîter / telescope direct parent-child limbs**: overlap each articulated child bone **15–35% of limb thickness** inside its parent socket (e.g., \`1–2u\` on a \`4u\` arm/leg, \`3–5u\` on a \`12u\` boss arm or dragon neck/tail) with the inner segment stepped down \`1u\` or inset by \`0.05u\` (or \`inflate: -0.02\`) so side faces never Z-fight.
   - **Center pivots inside the joint volume** (shoulder/hip/elbow/knee/vertebra core) — do NOT leave flush \`0u\` seams or push elbow/knee pivots onto outer front/back faces like door hinges (that opens ugly triangles of empty air when limbs bend).
   - The geometry and animation gates natively allow scale-proportional direct parent-child socket overlap and rotational bends while still catching non-adjacent collisions (arm↔torso, leg↔leg, weapon↔body) and deep translations.

4. **UVs & Procedural Pixel Art**:
   - Pack UVs with \`layout_uv\` (\`share: { identical: true, mirrored: true }\`, \`texel_density: 1\`).
   - Paint semantically with \`bbmodel_paint\` (\`material\` recipes, \`edge\` bevels, centered \`pixels\` ASCII glyphs, \`light\`, 3D ray-traced \`ao\`, optional \`generate_pbr: true\`).

5. **Animate, Validate & Visually Inspect**:
   - Author clips with \`set_keyframes\` (named easings), \`mirror_animation\`, \`cycle_wave\`, \`follow_through\`, and \`close_loop\`.
   - Run \`bbmodel_validate\`, \`bbmodel_validate_animations\`, and \`bbmodel_review\`.
   - Visually inspect \`bbmodel_contact_sheet\` (\`game\` lighting + \`icon_scales\`), \`bbmodel_uv_map\`, \`bbmodel_filmstrip\`, and \`silhouette\` / \`value\` diagnostics — iterate on any boxy, floating, or crushed-dark areas.
`;

const PIXEL_ART_GUIDE = `# Studio Pixel-Art & Procedural Texturing Guide

- **Zero mixels**: prefer \`texel_density: 1\` with integer cube dimensions (16 px/block).
- **Hue-shifted ramps (Jappa style)**: never shade toward pure black/white; built-in recipes and \`palette\` specs shift shadows cooler and highlights warmer in OKLab.
- **Readable value contrast (avoid crushed darks)**: separate adjacent materials clearly (dark armor vs mid-tone leather vs warm metal/emissive accents). Avoid crushing >65% of pixels into near-black under Minecraft \`game\` lighting, and keep \`light.strength <= 0.3\` on bright metals (\`gold_trim\`) so highlights don't blow out. Verify with \`bbmodel_render { mode: "value" }\`.
- **Restrained gravity-aware weathering**: place moss, grime, or cracks selectively (top faces \`faces: ["up"]\`, boots, bases, shoulders) — never noisy camo across every face.
- **1px bevels + 3D AO**: combine \`edge\` (\`highlight: 1, shadow: 1\`) and \`ao\` (\`strength: 0.55..0.65, mode: "palette_step"\`) so overhangs and armor seams read crisply in flat \`game\` lighting.
- **Expressive focal pixels**: use \`pixels\` ASCII glyphs with \`align: "center"\` for eyes, brows, runes, and clasps (stays upright regardless of UV flip).
- **Emissives**: \`glow_amber\`, \`glow_cyan\`, and \`glow_emerald\` resist AO darkening and populate the PBR emissive channel when \`generate_pbr: true\`.

## Built-in Studio Material Recipes (${Object.keys(RECIPES).length})
${Object.keys(RECIPES)
  .sort()
  .map((name) => `- \`${name}\``)
  .join("\n")}

Read \`bbmodel://palettes\` for full hex ramps and palette aliases.
`;

const ANIMATION_GUIDE = `# Blockbench 5.0 Animation Craft Guide

- **Sign convention (5.0)**: bone rotations are Euler ZYX degrees added to rest pose; position is model units; scale is multiplier.
- **Centered joint pivots & socketed chains**: place elbow, knee, shoulder, hip, neck, and tail pivots inside the overlapping joint socket so 80–110° bends stay solid with zero empty air wedges.
- **Fast ops in \`bbmodel_edit\`**:
  - \`set_keyframes\`: batch bones/channels with easing presets (\`linear\`, \`ease_in\`, \`ease_out\`, \`ease_in_out\`, \`overshoot\`, \`snap\`).
  - \`mirror_animation\`: mirror \`leg_l\` → \`leg_r\` with \`phase_offset: 0.5\` for walk/run cycles.
  - \`cycle_wave\`: smooth waves (\`catmullrom\` or \`molang\`) for breathing/hovering.
  - \`follow_through\`: delayed secondary motion along chains (\`tail_1..tail_n\`, \`cloak_upper..cloak_lower\`).
  - \`close_loop\`: exact start/end continuity for \`loop: "loop"\` clips.
- **Weight & grounding**: use bold readable arcs (\`25–40°\` limb swings, torso counter-twist, stride bounce). On seated or kneeling clips, verify the actual hips/feet rest on \`y = 0\` (not just a hanging cloak hem keeping \`min_y = 0\`).
- **Verification**: run \`bbmodel_validate_animations\` (checks Bezier + Molang \`ground_sink\`, OBB \`detachment\`, \`loop_continuity\`, \`animated_interpenetration\`) and inspect \`bbmodel_filmstrip\`.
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
