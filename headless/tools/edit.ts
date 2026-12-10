/**
 * Write tools: create a model, apply a batch of edits, and embed a texture.
 *
 * All edits go through {@link applyOperations} inside one locked
 * read-modify-write cycle, so a batch lands completely or not at all. Each
 * result returns the new revision; pass it as `expected_revision` on the next
 * write to detect edits by other agents in between.
 *
 * @module
 */

import { z } from "zod";
import { VERSION } from "@/lib/constants";
import { webAppField } from "../app/web-link";
import { enforceFormat } from "../edit/format-guard";
import { applyOperations, operationSchema, stampAiUsage } from "../edit/operations";
import { decodePngDataUrl, pngDataUrl, pngSize } from "../document/png";
import { bbmodelSchema, type IBBModel, PBR_CHANNELS } from "../document/schema";
import { defineTool, fileParam, type IHeadlessContext, type IRegistrableTool, revisionParam } from "../tool";

/** Blockbench formats that default to box UV. */
const BOX_UV_FORMATS = new Set(["bedrock", "bedrock_old", "modded_entity", "optifine_entity", "geckolib_model", "skin"]);

/**
 * Builds an empty 5.0 document with the root fields Blockbench writes.
 *
 * @param format - Blockbench format ID, such as `free`, `bedrock`, `java_block` or `geckolib_model`.
 */
export function emptyModel(format: string, name: string, boxUv: boolean, resolution: { width: number; height: number }): IBBModel {
  return bbmodelSchema.parse({
    meta: { format_version: "5.0", model_format: format, box_uv: boxUv },
    name,
    model_identifier: "",
    visible_box: [1, 1, 0],
    variable_placeholders: "",
    variable_placeholder_buttons: [],
    timeline_setups: [],
    unhandled_root_fields: {},
    resolution,
    elements: [],
    groups: [],
    outliner: [],
    textures: [],
  });
}

const stamp = (doc: IBBModel, context: IHeadlessContext): IBBModel => (context.aiDisclosure ? stampAiUsage(doc, context.clientName()) : doc);

const createTool = defineTool({
  name: "bbmodel_create",
  title: "Create Model",
  description: "Creates a new, empty .bbmodel file (format 5.0). Build it up with bbmodel_edit. Refuses to replace an existing file unless overwrite is true.",
  parameters: {
    file: fileParam,
    format: z.string().default("free").describe("Blockbench format ID: free, bedrock, bedrock_block, java_block, geckolib_model, modded_entity, ..."),
    name: z.string().default(""),
    box_uv: z.boolean().optional().describe("Defaults to true for entity formats (bedrock, geckolib_model, modded_entity, ...) and false otherwise."),
    resolution: z.object({ width: z.number().int().positive(), height: z.number().int().positive() }).default({ width: 16, height: 16 }),
    overwrite: z.boolean().default(false),
  },
  readOnly: false,
  destructive: true,
  async execute({ file, format, name, box_uv, resolution, overwrite }, context) {
    const doc = stamp(emptyModel(format, name, box_uv ?? BOX_UV_FORMATS.has(format), resolution), context);
    const { path, revision } = await context.store.create(file, doc, overwrite);
    return { path, revision, format, box_uv: doc.meta.box_uv, created_by: `blockbench-mcp-headless ${VERSION}`, ...(await webAppField(doc, path, context.webApp)) };
  },
});

const OPERATIONS_HELP = [
  "Applies operations in order as one atomic write. Errors report their position; format violations reject the batch.",
  "Outliner: add_group, add_cube (from+to or center+size), update_node, remove_node, add_locator.",
  "Craft & symmetry: mirror, duplicate (linear/radial array), attach (flush/seated contact), auto_pivot, add_stack, add_profile (lathe), add_sweep (tube/rigged chain), layout_uv.",
  "Materials & textures: add_material, update_material, add_texture, update_texture, assign_texture.",
  "Animation: add_animation, remove_animation, set_keyframe, set_keyframes (batch + easing), remove_keyframe, mirror_animation, cycle_wave, follow_through, close_loop, set_particle_keyframe, remove_particle_keyframe.",
  "Meshes (free format): add_mesh, add_mesh_primitive, edit_mesh, map_mesh_uv.",
  "Project: set_model_properties. Nodes accept UUIDs or exact names; rotations are degrees (Euler ZYX).",
].join(" ");

const editTool = defineTool({
  name: "bbmodel_edit",
  title: "Edit Model",
  description: OPERATIONS_HELP,
  parameters: {
    file: fileParam,
    expected_revision: revisionParam,
    operations: z.array(operationSchema).min(1).max(500),
  },
  readOnly: false,
  // Operations delete nodes, animations and keyframes, and replace geometry, UVs and images.
  destructive: true,
  async execute({ file, expected_revision, operations }, context) {
    const written = await context.store.update(file, expected_revision, ({ doc }) => {
      const { doc: edited, results, touchedUuids } = applyOperations(doc, operations);
      const warnings = enforceFormat(doc, edited, touchedUuids);
      const stamped = stamp(edited, context);
      return { doc: stamped, result: { results, doc: stamped, warnings } };
    });
    return {
      path: written.path,
      revision: written.revision,
      results: written.result.results,
      notes: written.notes,
      ...(written.result.warnings.length > 0 ? { format_warnings: written.result.warnings } : {}),
      ...(await webAppField(written.result.doc, written.path, context.webApp)),
    };
  },
});

const addTextureTool = defineTool({
  name: "bbmodel_add_texture",
  title: "Add Texture",
  description:
    "Embeds a PNG into a .bbmodel file as a new texture, from a PNG file inside the workspace or a PNG data URL. Optionally puts it in a PBR material channel (create the material first with bbmodel_edit add_material) and assigns it to every face of some cubes or groups. Assign only color textures to faces; normal, height and MER textures reach the faces through their material.",
  parameters: {
    file: fileParam,
    expected_revision: revisionParam,
    image: z.string().min(1).describe("Path to a .png file inside the workspace, or a data:image/png;base64 URL."),
    name: z.string().optional().describe("Defaults to the PNG file name."),
    material: z.string().min(1).optional().describe("PBR material (UUID or name) to put the texture in."),
    channel: z.enum(PBR_CHANNELS).optional().describe("Channel inside the material: color, normal, height or mer (R metal, G emissive, B roughness). Defaults to color."),
    wrap_mode: z.enum(["limited", "repeat"]).optional().describe("repeat tiles the image on faces whose UVs exceed it."),
    render_mode: z.enum(["default", "emissive", "additive", "layered"]).optional().describe("emissive makes the texture glow (signs, light panels)."),
    assign_to: z.array(z.string().min(1)).default([]).describe("Cubes or groups (UUID or name) whose faces should use the texture."),
  },
  readOnly: false,
  // assign_to replaces the textures those faces had.
  destructive: true,
  async execute({ file, expected_revision, image, name, material, channel, wrap_mode, render_mode, assign_to }, context) {
    const isDataUrl = image.startsWith("data:");
    const imagePath = isDataUrl ? undefined : context.store.resolvePath(image, [".png"]);
    const bytes = imagePath ? new Uint8Array(await Bun.file(imagePath).arrayBuffer()) : decodePngDataUrl(image);
    const { width, height } = pngSize(bytes);
    const textureName = name ?? imagePath?.split(/[\\/]/).at(-1) ?? "texture.png";
    const uuid = crypto.randomUUID();
    const operations = operationSchema.array().parse([
      { op: "add_texture", name: textureName, source: pngDataUrl(bytes), width, height, uuid, material, channel, wrap_mode, render_mode },
      ...(assign_to.length > 0 ? [{ op: "assign_texture", targets: assign_to, texture: uuid }] : []),
    ]);
    const written = await context.store.update(file, expected_revision, ({ doc }) => {
      const { doc: edited, results } = applyOperations(doc, operations);
      const stamped = stamp(edited, context);
      return { doc: stamped, result: { results, doc: stamped } };
    });
    return {
      path: written.path,
      revision: written.revision,
      texture: { uuid, name: textureName, width, height },
      results: written.result.results,
      ...(await webAppField(written.result.doc, written.path, context.webApp)),
    };
  },
});

/** Write tools. */
export const editTools: readonly IRegistrableTool[] = [createTool, editTool, addTextureTool];
