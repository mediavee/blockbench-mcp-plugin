# Blockbench MCP: headless mode

The desktop plugin drives the Blockbench app, so every tool call runs on the editor's single thread against the one active project. Only one agent can work at a time, and the user has to wait while it does.

Headless mode is a separate MCP server that works on `.bbmodel` files directly, without Blockbench. It speaks MCP over stdio. Each agent can start its own server process, so several agents can build, check and render models at the same time while you keep using Blockbench.

## Running it

Run it straight from GitHub. Nothing needs to be cloned or installed first.

```bash
# With Bun
bunx github:jasonjgardner/blockbench-mcp-plugin --root ./models

# With Node (the launcher installs its own Bun, so only Node is needed)
npx -y github:jasonjgardner/blockbench-mcp-plugin --root ./models
```

Add `#<branch, tag or commit>` to pin a version, for example `github:jasonjgardner/blockbench-mcp-plugin#<commit>`. Headless mode ships from 1.9 onward; older tags do not include it.

`--root` is required and may be repeated. Paths in tool calls are resolved against the first root, and the server refuses paths outside every root, including through symbolic links.

### MCP client configuration

Register it as a stdio server:

```json
{
  "mcpServers": {
    "blockbench-headless": {
      "command": "bunx",
      "args": ["github:jasonjgardner/blockbench-mcp-plugin", "--root", "/path/to/models"]
    }
  }
}
```

With Node, use `"command": "npx"` and `"args": ["-y", "github:jasonjgardner/blockbench-mcp-plugin", "--root", "/path/to/models"]`. On Windows, clients that cannot start `.cmd` shims need `"command": "cmd"` with `"/c", "npx", ...` in front of the arguments.

Claude Code:

```bash
claude mcp add blockbench-headless -- bunx github:jasonjgardner/blockbench-mcp-plugin --root /path/to/models
```

Pass `--help` for every option.

### From a checkout

When working on the server itself:

```bash
bun install
bun run headless --root ./models
bun run build:headless   # bundles to dist/headless/blockbench-mcp-headless.js
```

Agents without an MCP connection, such as subagents or shell scripts, can call one tool through `headless/call.ts`. It starts the server, calls the tool, prints the result and exits. Arguments can be inline JSON or `@file.json`.

```bash
bun run headless/call.ts --root ./models --list
bun run headless/call.ts --root ./models bbmodel_edit @ops.json
```

## Tools

| Tool | What it does |
|---|---|
| `bbmodel_info`, `bbmodel_outline`, `bbmodel_find_elements`, `bbmodel_get_node`, `bbmodel_list_textures`, `bbmodel_list_animations` | Read a model file |
| `bbmodel_sample_pose` | Evaluate an animation at a time and report bone positions and bounds |
| `bbmodel_create`, `bbmodel_edit`, `bbmodel_add_texture` | Create a model, apply an incremental atomic batch of up to 500 edits, embed a PNG. Covers groups, cubes (`from`+`to` or `center`+`size`), face UVs, textures, PBR materials, animations & Bezier/Molang keyframes, locators, particles, and high-velocity craft ops: `mirror`, `duplicate` (linear/radial arrays), `attach` (flush/seated contact), `auto_pivot`, `add_stack`, `add_profile` (lathe), `add_sweep` (spline tubes & auto-rigged chains), `layout_uv`, `set_keyframes` (with easing presets), `mirror_animation`, `cycle_wave`, `follow_through`, and `close_loop`. |
| `bbmodel_layout_uv`, `bbmodel_paint` | Deterministic UV atlas packer (Box UV & MaxRects Per-Face with identical/mirrored island sharing, power-of-two growth, and pixel remapping) + 3D-aware procedural pixel-art engine (OKLab hue-shifted color ramps, 21 curated studio material recipes, Bayer 4×4 dithering, coherent patterns, 1px bevel highlights, ASCII pixel glyphs, real 3D ray-traced ambient occlusion baking, and optional PBR normal/MER synthesis). |
| Meshes (`bbmodel_edit` operations) | `add_mesh` from vertices and faces, `add_mesh_primitive` (Blockbench's Add Mesh shapes, same geometry and UVs), `edit_mesh` (set, move, delete and transform vertices; add, delete and flip faces; merge by distance, extrude, subdivide, loop cut) and `map_mesh_uv` (Blockbench's Auto UV, axis projections or explicit UVs). Meshes are allowed in the Generic (`free`) format only. |
| `bbmodel_particle_effect`, `bbmodel_particle_pack` | Write Bedrock particle effects (the Snowstorm format) from presets or design knobs next to a model, and deliver the effects a model uses to a resource pack with the client entity `particle_effects` map |
| `bbmodel_validate`, `bbmodel_validate_animations`, `bbmodel_review` | Exact OBB/SAT geometry gates (outliner, unlisted, slivers, block limits, floating, interpenetration, bidirectional mirror + pivots, coplanar `z_fighting` via Sutherland-Hodgman, `uv_texture` incl. transparent-texel & texel-density audit, `rig_sanity`, plus `self_test` defect injection). Exact cubic Bezier & sandboxed Molang animation validation (`ground_sink`, OBB `detachment`, `loop_continuity`, `animated_interpenetration`). Art-director critique `bbmodel_review` (0–100 score, S–F grade, cube-stack & palette contrast heuristics, top 10 prioritized fixes). |
| `bbmodel_convert_legacy` | Writes a copy Blockbench 4.x can open |
| `bbmodel_export_bedrock_geometry` | Compiles Bedrock `.geo.json` with the same conventions as Blockbench's exporter |
| `bbmodel_export_bedrock_animation` | Compiles Bedrock animation JSON (including `effects`/particles, Bezier baking, and collision-safe snapping) |
| `bbmodel_export_java_block`, `bbmodel_import_java_block` | Java Edition block/item model `.json` out and in, ported from Blockbench's Java Block/Item codec |
| `bbmodel_export_modded_entity` | Java entity model class from Blockbench's Modded Entity templates (Forge 1.7–1.17+, Fabric Yarn) |
| `bbmodel_render`, `bbmodel_contact_sheet`, `bbmodel_filmstrip`, `bbmodel_uv_map` | Single-load pooled WebGPU rendering with LRU model/GPU caching and live Molang evaluation: stills with free camera angles/`focus`/`isolate`/world grid, labeled single-image composite contact sheets with 16/32/64px icon-scale strips, fixed-frame animation filmstrips, 6 visual diagnostic modes (`silhouette`, `value`, `wireframe`, `uv_checker`, `texel_density`, `rig`), and instant zero-GPU UV atlas map inspection. |
| Craft MCP Resources | `bbmodel://guides/craft-workflow`, `bbmodel://guides/pixel-art`, `bbmodel://guides/animation`, `bbmodel://palettes` — on-demand studio craft guides and OKLab recipe catalogs. |
| `bbmodel_web_url` | Link that opens a model in the Blockbench web app with the file inside the URL |
| `bbmodel_share_url` | Public short link (`https://blckbn.ch/<id>`) from Blockbench's model sharing service, as File > Share makes |
| `blockbench_launch` | Start the Blockbench desktop app, optionally opening a file, and wait for its MCP plugin if asked |

## Behavior

**Several agents on one file.** Every read returns a `revision`. Pass it as `expected_revision` when you write. If another agent changed the file in the meantime, the write is refused instead of silently overwriting their work. Writes go to a temporary file and are renamed into place, so readers never see half a file. Writers wait for each other through a lock file, which another process takes over as abandoned after 30 s; if that happens to an edit that is still running, the edit is refused instead of overwriting the other process's work. Retry it, in smaller batches if needed. The takeover itself is not atomic, so two processes taking over the same abandoned lock at the same moment can still collide; the checks narrow that window but do not close it.

**Format rules.** `bbmodel_edit` refuses a batch when the nodes it adds or changes break the model format's limits, the way Blockbench's editor would: meshes only in `free` models; `java_block` cubes inside -16..32 with the rotations their `java_block_version` allows and no group rotation; forced box UV and whole-number sizes where a format requires them. Nothing is written, and the error says how to fix each element. Softer problems come back as `format_warnings`. Files that already break a rule stay editable, because only touched nodes are checked.

**Opening a model in the web app.** Every tool that writes a model returns a `web_app` field, and `bbmodel_web_url` makes one for any file. The links use the web app's `loaddata` parameter, so the model travels inside the URL after the `#` and never reaches a server. Texture paths from your machine are left out. Because embedded textures make URLs long, the field has tiers:

- `url` opens the complete model, when it is 8,000 characters or shorter (`--web-url-inline-max`).
- `geometry_url` opens the model without its texture images, when `url` is too long but this fits. Otherwise `geometry_length` gives its length, and `bbmodel_web_url` with that `inline_max` returns it.
- `launcher` is a local `.html` page that forwards to the complete model's URL, written when that URL is under about 2 MB, the limit of Chromium browsers (`--web-url-max`). Open its `file_url` in Chrome or Edge.
- Past that limit, `note` points to `blockbench_launch` instead.

Pass `--no-web-links` to leave these out of write results, or `--web-app-url` to use another copy of the web app.

**Sharing a public link.** `bbmodel_share_url` uploads the model to Blockbench's sharing service, the same request Blockbench's File > Share dialog sends (`js/io/share.ts`), and returns `url`, `id` and `expires`. Anyone with the link can open and download the model until it expires. `expire` takes the dialog's choices (`10m`, `1h`, `1d`, `2d`, `1w`, `2w`; default `2d`). Textures go up as the images embedded in the model or the workspace PNGs they link to; local paths are left out. `thumbnail: true` renders a 640×480 preview first, with the render engine. The service refuses models over its size limit with HTTP 413, which the tool reports as an error; no link is returned for a failed upload.

**Launching the desktop app.** `blockbench_launch` starts Blockbench with a workspace file as its last argument; if Blockbench is already running, the file opens as a new tab. The app is found from `--blockbench <path>`, then `BLOCKBENCH_PATH`, then `blockbench` on `PATH`, then the standard install folders. With `wait_for_mcp_ms`, the tool waits until the desktop plugin's MCP server answers (`--blockbench-mcp-url`), so an agent can go on to drive the app through the plugin.

**Rendering.** The render tools use a built-in WebGPU renderer (a trimmed port of bb-render, in `render/engine`). It needs Node 23.6 or newer with npm, and a GPU, because Bun cannot load its WebGPU module yet. The first render installs `three`, `three-blockbench` and Dawn (about 130 MB) into a per-user cache folder (`%LOCALAPPDATA%\blockbench-mcp-headless` on Windows, `~/.cache/blockbench-mcp-headless` elsewhere); set `BB_RENDER_HOME` or pass `--render-home <dir>` to move it. It renders stills with PNG textures only. Textures come from the images embedded in the model, or from PNGs the model links to inside the workspace; a texture linked to a file outside the roots is not read and renders without its image, with a warning in the result. The full bb-render (video, path tracing, glTF/USD) can be used instead with `--bb-render <path to dist/cli.js>` or `BB_RENDER_CLI`. Every other tool works without any of this.

## Limits

- Blockbench does not reload a file that changed on disk. Reopen it after headless edits, and do not edit the same file in both at once.
- Element types other than cubes, meshes, groups and locators are kept intact but cannot be edited. Particles cannot be rendered headlessly; open the model in Blockbench to preview them.
- The animation checks sample numeric keyframes only. Bezier curves are sampled as straight lines, and channels with Molang expressions are skipped. Both are listed in the result.
- Written models get the same `ai_used` and `ai_agents` fields the plugin adds. Pass `--no-ai-disclosure` to turn this off.
- Normal maps for free-format models use the OpenGL convention (green up). Blockbench flips the green channel only for Bedrock formats.
