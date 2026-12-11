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
  "Headless Blockbench .bbmodel editor, procedural painter, validator, critic, and WebGPU renderer operating directly on disk.",
  "Read MCP resources bbmodel://guides/craft-workflow, bbmodel://guides/pixel-art, bbmodel://guides/animation, and bbmodel://palettes before building models.",
  "Batch mutations atomically with bbmodel_edit (pass revision as expected_revision), validate with bbmodel_validate + bbmodel_validate_animations + bbmodel_review, and inspect visually via bbmodel_contact_sheet / bbmodel_filmstrip / bbmodel_uv_map.",
  "Write results carry web_app links (include web_app.url or launcher.file_url in replies); bbmodel_share_url creates a short blckbn.ch link; blockbench_launch opens Blockbench desktop.",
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
