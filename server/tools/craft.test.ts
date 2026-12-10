import { beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { craftToolDocs, packUvAtlasParameters, paintModelProceduralParameters } from "./craft";
import { loadToolDefinitions, type IToolFixture } from "@/tests/helpers/tool-fixture";
import { useGlobals } from "@/tests/helpers/globals";
import { createUndoHost } from "@/tests/helpers/undo-host";

const CUBE_FACES = ["north", "east", "south", "west", "up", "down"] as const;

interface ICanvasStub {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  getContext(): {
    canvas: { width: number; height: number };
    getImageData(x: number, y: number, w: number, h: number): { data: Uint8ClampedArray; width: number; height: number };
    createImageData(w: number, h: number): { data: Uint8ClampedArray; width: number; height: number };
    putImageData(img: { data: Uint8ClampedArray; width: number; height: number }): void;
  };
  toDataURL(): string;
}

function makeCanvas(width = 16, height = 16): ICanvasStub {
  const state = { width, height, rgba: new Uint8ClampedArray(width * height * 4) };
  return {
    get width() { return state.width; },
    set width(v) { state.width = v; state.rgba = new Uint8ClampedArray(state.width * state.height * 4); },
    get height() { return state.height; },
    set height(v) { state.height = v; state.rgba = new Uint8ClampedArray(state.width * state.height * 4); },
    get rgba() { return state.rgba; },
    getContext() {
      return {
        canvas: state,
        getImageData: (_x, _y, w, h) => ({ data: new Uint8ClampedArray(state.rgba), width: w, height: h }),
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
        putImageData: (img) => {
          state.width = img.width;
          state.height = img.height;
          state.rgba = new Uint8ClampedArray(img.data);
        },
      };
    },
    toDataURL: () => `data:image/png;base64,${Buffer.from(state.rgba).toString("base64")}`,
  };
}

class FakeTexture {
  static get all() { return textures; }
  uuid: string;
  id: string;
  name: string;
  width: number;
  height: number;
  uv_width?: number;
  uv_height?: number;
  group = "";
  pbr_channel = "color";
  source = "";
  img = { complete: true, naturalWidth: 16 };
  canvas: ICanvasStub;

  constructor(opts: { name?: string; width?: number; height?: number; group?: string; pbr_channel?: string } = {}) {
    this.uuid = `tex-${textures.length + 1}`;
    this.id = String(textures.length);
    this.name = opts.name ?? "texture.png";
    this.width = opts.width ?? 16;
    this.height = opts.height ?? 16;
    this.group = opts.group ?? "";
    this.pbr_channel = opts.pbr_channel ?? "color";
    this.canvas = makeCanvas(this.width, this.height);
  }
  getUVWidth() { return this.uv_width ?? project.texture_width; }
  getUVHeight() { return this.uv_height ?? project.texture_height; }
  getActiveCanvas() { return { ctx: this.canvas.getContext() }; }
  fromDataURL(url: string) {
    this.source = url;
    this.img = { complete: true, naturalWidth: this.width };
    return this;
  }
  add() {
    textures.push(this);
    return this;
  }
}

class FakeCube {
  uuid: string;
  name: string;
  from: [number, number, number];
  to: [number, number, number];
  origin: [number, number, number] = [0, 0, 0];
  rotation: [number, number, number] = [0, 0, 0];
  inflate = 0;
  box_uv = false;
  uv_offset: [number, number] = [0, 0];
  mirror_uv = false;
  autouv = 0;
  parent: unknown = "root";
  faces: Record<string, { uv: [number, number, number, number]; rotation: number; texture: string | false | null; getTexture(): FakeTexture | undefined }>;

  constructor(uuid: string, name: string, from: [number, number, number], to: [number, number, number]) {
    this.uuid = uuid;
    this.name = name;
    this.from = from;
    this.to = to;
    this.faces = Object.fromEntries(
      CUBE_FACES.map((face) => [
        face,
        {
          uv: [0, 0, 4, 4] as [number, number, number, number],
          rotation: 0,
          texture: false as string | false | null,
          getTexture() {
            return textures.find((t) => t.uuid === this.texture);
          },
        },
      ]),
    );
  }
  setUVMode(box: boolean) { this.box_uv = box; }
  applyTexture(tex: FakeTexture) {
    for (const face of Object.values(this.faces)) face.texture = tex.uuid;
  }
}

let tools: IToolFixture;
let cubes: FakeCube[];
let textures: FakeTexture[];
let textureGroups: { uuid: string; is_material: boolean }[];
const project = { name: "crate", texture_width: 16, texture_height: 16, box_uv: false };
let undoLabels: string[];
let lastAspects: Record<string, unknown> | undefined;
let initEditTextureCount = 0;
let canvasUpdates: number;

const undo = createUndoHost({
  snapshot: () => cubes.map((c) => ({ uuid: c.uuid, box_uv: c.box_uv, uv_offset: [...c.uv_offset] })),
  restore: () => {},
});

useGlobals(() => ({
  Condition: () => true,
  Project: project,
  Format: { id: "free", optional_box_uv: true, box_uv_float_size: false },
  Cube: { get all() { return cubes; } },
  Mesh: { all: [] },
  Texture: FakeTexture,
  TextureGroup: class {
    static get all() { return textureGroups; }
    uuid = `mat-${textureGroups.length + 1}`;
    is_material = true;
    constructor(public opts: Record<string, unknown>) {}
    add() {
      textureGroups.push(this);
      return this;
    }
  },
  Undo: {
    initEdit: (aspects: Record<string, unknown>) => {
      lastAspects = aspects;
      initEditTextureCount = Array.isArray(aspects.textures) ? aspects.textures.length : 0;
      return undo.initEdit();
    },
    cancelEdit: (revert?: boolean) => undo.cancelEdit(revert),
    finishEdit(label: string) {
      undoLabels.push(label);
      undo.finishEdit(label);
    },
  },
  Canvas: { updateAll: () => { canvasUpdates++; } },
  UVEditor: { loadData: () => {} },
  document: { createElement: () => makeCanvas(16, 16) },
}));

beforeAll(async () => {
  tools = await loadToolDefinitions({ entries: ["server/tools/craft.ts"], register: ["registerCraftTools"] });
});

beforeEach(() => {
  undo.reset();
  undoLabels = [];
  canvasUpdates = 0;
  Object.assign(project, { name: "crate", texture_width: 16, texture_height: 16, box_uv: false });
  textures = [];
  textureGroups = [];
  initEditTextureCount = 0;
  cubes = [
    new FakeCube("c1", "base", [-4, 0, -4], [4, 6, 4]),
    new FakeCube("c2", "lid", [-4, 6, -4], [4, 8, 4]),
  ];
});

describe("desktop craft tools", () => {
  test("exports global-free schemas matching craftToolDocs", () => {
    expect(craftToolDocs.map((d) => d.name)).toEqual(["pack_uv_atlas", "paint_model_procedural"]);
    expect(packUvAtlasParameters.parse({}).mode).toBe("auto");
    expect(paintModelProceduralParameters.parse({ layers: [{ op: "material", targets: ["*"], recipe: "oak_planks" }] }).seed).toBe(1);
  });

  test("pack_uv_atlas packs overlapping faces into a non-overlapping power-of-two atlas in one undo step", async () => {
    const result = (await tools.call("pack_uv_atlas", { mode: "per_face", padding: 1 })) as { content: { type: string; text: string }[] };
    const parsed = JSON.parse(result.content[0]!.text) as {
      width: number;
      height: number;
      islands: number;
      utilization: number;
    };
    expect(parsed.width).toBeGreaterThanOrEqual(16);
    expect(parsed.height).toBeGreaterThanOrEqual(16);
    expect(parsed.islands).toBe(12);
    expect(parsed.utilization).toBeGreaterThan(0);
    expect(project.texture_width).toBe(parsed.width);
    expect(undoLabels).toEqual(["Agent packed UV atlas"]);
    expect(canvasUpdates).toBe(1);
  });

  test("paint_model_procedural packs, paints studio materials + 3D AO, and optionally generates PBR maps", async () => {
    const result = (await tools.call("paint_model_procedural", {
      layers: [
        { op: "material", targets: ["base"], recipe: "oak_planks" },
        { op: "material", targets: ["lid"], recipe: "forged_iron" },
        { op: "edge", targets: ["*"], highlight: 1, shadow: 1 },
        { op: "ao", strength: 0.7, samples: 8 },
      ],
      generate_pbr: true,
    })) as { content: { type: string; text: string }[] };
    const parsed = JSON.parse(result.content[0]!.text) as {
      texture: { created: boolean; name: string; width: number };
      colors_used: number;
      faces_painted: number;
      pbr_generated: boolean;
    };
    expect(parsed.texture.created).toBe(true);
    expect(parsed.colors_used).toBeGreaterThan(4);
    expect(parsed.faces_painted).toBe(12);
    expect(parsed.pbr_generated).toBe(true);
    // Color texture + normal + MER created and attached.
    expect(textures.length).toBe(3);
    expect((lastAspects?.textures as unknown[]).length).toBe(3);
    expect((lastAspects?.texture_groups as unknown[]).length).toBe(1);
    expect(textures[0]!.source.startsWith("data:image/png;base64,")).toBe(true);
    expect(undoLabels).toEqual(["Agent painted procedural texture"]);
    expect(canvasUpdates).toBe(1);

    // Repainting with base: "clear" & generate_pbr: true reuses the PBR group + maps and snapshots all 3 textures BEFORE Undo.initEdit!
    const prevWidth = textures[0]!.width;
    const repaint = (await tools.call("paint_model_procedural", {
      base: "clear",
      auto_layout_uv: false,
      layers: [{ op: "material", targets: ["*"], recipe: "stone_brick" }],
      generate_pbr: true,
    })) as { content: { type: string; text: string }[] };
    const reparsed = JSON.parse(repaint.content[0]!.text) as { texture: { width: number } };
    expect(reparsed.texture.width).toBe(prevWidth);
    expect(textures.length).toBe(3);
    expect(textureGroups.length).toBe(1);
    expect(initEditTextureCount).toBe(3);
  });
});
