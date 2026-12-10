/**
 * Builds the headless MCP server: `.bbmodel` tools and studio craft resources
 * that run in Bun without Blockbench.
 *
 * Why this exists: the desktop plugin runs every tool on Blockbench's single
 * renderer thread against the one active project, so parallel agents contend
 * for the same editor and block the user. The headless server works on files
 * instead. Each agent can start its own process (stdio), and several processes
 * can share a workspace because writes are atomic and guarded by revisions.
 *
 * @module
 */

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { VERSION } from "@/lib/constants";
import { registerHeadlessResources } from "./resources/guides";
import type { IHeadlessContext, IRegistrableTool } from "./tool";
import { appTools } from "./tools/app";
import { convertTools } from "./tools/convert";
import { editTools } from "./tools/edit";
import { inspectTools } from "./tools/inspect";
import { paintTools } from "./tools/paint";
import { particleTools } from "./tools/particle";
import { renderTools } from "./tools/render";
import { reviewTools } from "./tools/review";
import { validateTools } from "./tools/validate";

/** Server name reported to clients. */
export const HEADLESS_SERVER_NAME = "blockbench-mcp-headless";

/** Every headless tool, in listing order. */
export const HEADLESS_TOOLS: readonly IRegistrableTool[] = [
  ...inspectTools,
  ...validateTools,
  ...reviewTools,
  ...editTools,
  ...paintTools,
  ...particleTools,
  ...convertTools,
  ...renderTools,
  ...appTools,
];

const INSTRUCTIONS = [
  "Edits, textures, validates, critiques and renders Blockbench .bbmodel files directly on disk without Blockbench, so parallel agents work at full speed.",
  "Studio loop: 1) bbmodel_create (or bbmodel_info); 2) bbmodel_edit in compact atomic batches using primary/secondary/tertiary mass hierarchy, mirror, duplicate (linear/radial), attach, auto_pivot, add_stack/add_profile/add_sweep, and layout_uv; 3) bbmodel_paint with studio recipes, hue-shifted ramps, edge bevels, ASCII pixel glyphs, and 3D ray-traced AO; 4) animate with set_keyframes (easing presets), mirror_animation, cycle_wave, follow_through, close_loop; 5) bbmodel_validate + bbmodel_validate_animations + bbmodel_review; 6) inspect with bbmodel_contact_sheet (labeled grid + icon scales), bbmodel_uv_map (zero-GPU), bbmodel_filmstrip, and diagnostic modes (silhouette, value, wireframe, uv_checker, texel_density, rig).",
  "Read MCP resources bbmodel://guides/craft-workflow, bbmodel://guides/pixel-art, bbmodel://guides/animation, and bbmodel://palettes for craft rules and recipe catalogs.",
  "Pass revision as expected_revision on writes so concurrent edits never collide. Write results carry web_app links (put web_app.url or launcher.file_url in your reply); bbmodel_share_url creates a short public blckbn.ch link; blockbench_launch opens the file in Blockbench desktop.",
].join(" ");

/**
 * Creates a server with every headless tool and craft resource registered.
 *
 * @param makeContext - Receives the server so the context can read the connected client's name.
 */
export function createHeadlessServer(makeContext: (server: McpServer) => IHeadlessContext): McpServer {
  const server = new McpServer(
    { name: HEADLESS_SERVER_NAME, version: VERSION },
    { instructions: INSTRUCTIONS, capabilities: { tools: {}, resources: {} } },
  );
  const context = makeContext(server);
  HEADLESS_TOOLS.forEach((tool) => tool.register(server, context));
  registerHeadlessResources(server);
  return server;
}
