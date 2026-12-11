/**
 * Defect injectors and the differential self-test for geometry gates.
 *
 * Each gate gets an injector that plants the defect the gate exists to catch
 * into a copy of the real model. A gate that reports no more violations on the
 * damaged copy than on the original has lost its discriminating power on this
 * asset, and its green result means nothing.
 *
 * Injectors pick their victim from the model itself (never a hard-coded name)
 * and report when a defect cannot be planted, for example no two groups to
 * interpenetrate.
 *
 * @module
 */

import { type IBBModel, type ICube, type IGroup, isCube, type Vec3 } from "../document/schema";
import { ancestorsOf, detachNode, groupRef, indexModel, insertNode, nodeName } from "../document/tree";
import { aabbSize } from "../geometry/bounds";
import { elementObbs } from "../geometry/obb";
import {
  DEFAULT_GEOMETRY_OPTIONS,
  type GeometryGateId,
  type IGeometryGateOptions,
  isNodeActive,
  materialOf,
  mirrorName,
  runGeometryGates,
  sideOf,
} from "./geometry";

/** A planted defect, or the reason none could be planted. */
export type Injection = { doc: IBBModel; victim: string; description: string } | { impossible: string };

/** Self-test verdict for one gate. */
export interface ISelfTestResult {
  gate: GeometryGateId;
  /** True when the gate reported more violations on the damaged copy. */
  discriminates: boolean | null;
  clean_violations: number;
  injected_violations: number;
  injected?: string;
  impossible?: string;
}

const shiftCube = (cube: ICube, delta: Vec3): ICube => ({
  ...cube,
  from: [cube.from[0] + delta[0], cube.from[1] + delta[1], cube.from[2] + delta[2]],
  to: [cube.to[0] + delta[0], cube.to[1] + delta[1], cube.to[2] + delta[2]],
  origin: [cube.origin[0] + delta[0], cube.origin[1] + delta[1], cube.origin[2] + delta[2]],
});

const replaceCube = (doc: IBBModel, replacement: ICube): IBBModel => ({
  ...doc,
  elements: doc.elements.map((element) => (element.uuid === replacement.uuid ? replacement : element)),
});

const activeCubes = (doc: IBBModel, includeHidden: boolean): ICube[] => {
  const index = indexModel(doc);
  return doc.elements.filter(isCube).filter((cube) => isNodeActive(index, cube.uuid, includeHidden));
};

const INJECTORS: Readonly<Record<GeometryGateId, (doc: IBBModel, options: IGeometryGateOptions) => Injection>> = {
  outliner: (doc) => ({
    doc: { ...doc, outliner: [...doc.outliner, crypto.randomUUID()] },
    victim: "(outliner)",
    description: "added a reference to a node that does not exist",
  }),
  unlisted_nodes: (doc, options) => {
    const [victim] = activeCubes(doc, options.includeHidden);
    if (!victim) return { impossible: "The model has no placed cube." };
    return {
      doc: { ...doc, outliner: detachNode(doc.outliner, victim.uuid).outliner },
      victim: victim.name,
      description: "removed it from the outliner",
    };
  },
  degenerate: (doc, options) => {
    const [victim] = activeCubes(doc, options.includeHidden);
    if (!victim) return { impossible: "The model has no placed cube." };
    const thin: ICube = { ...victim, to: [victim.to[0], victim.from[1] + options.minThickness / 4, victim.to[2]] };
    return { doc: replaceCube(doc, thin), victim: victim.name, description: `made it ${options.minThickness / 4} units thick` };
  },
  block_limits: (doc, options) => {
    const [victim] = activeCubes(doc, options.includeHidden);
    if (!victim) return { impossible: "The model has no placed cube." };
    if (options.blockLimits === "none") return { impossible: "block_limits is disabled." };
    return { doc: replaceCube(doc, shiftCube(victim, [0, 200, 0])), victim: victim.name, description: "moved it 200 units up" };
  },
  floating: (doc, options) => {
    const free = new Set(options.freeElements);
    const cubes = activeCubes(doc, options.includeHidden);
    const victim = cubes.find((cube) => !free.has(cube.name));
    if (!victim || cubes.length < 2) return { impossible: "Needs at least two placed cubes." };
    return { doc: replaceCube(doc, shiftCube(victim, [0, 1000, 0])), victim: victim.name, description: "moved it 1000 units away" };
  },
  interpenetration: (doc, options) => {
    const index = indexModel(doc);
    const obbs = elementObbs(doc, index, undefined, (el) => isNodeActive(index, el.uuid, options.includeHidden));
    const cubes = activeCubes(doc, options.includeHidden).filter(
      (cube) =>
        !cube.rotation?.some((value) => value !== 0) &&
        ancestorsOf(index, cube.uuid).every((id) => (index.groups.get(id)?.rotation ?? [0, 0, 0]).every((value) => value === 0)),
    );
    const thick = cubes.filter((cube) => {
      const obb = obbs.get(cube.uuid);
      return obb ? Math.min(...aabbSize(obb.aabb)) > options.interpenetrationDepth : false;
    });
    const groupOf = (cube: ICube): string | null => ancestorsOf(index, cube.uuid)[0] ?? null;
    const matDiffers = (a: ICube, b: ICube): boolean =>
      options.materialKey === "none" || materialOf(a, options.materialKey) !== materialOf(b, options.materialKey);
    const pair = thick.flatMap((host) =>
      cubes.filter((mover) => groupOf(mover) !== groupOf(host) && matDiffers(mover, host)).map((mover) => ({ host, mover })),
    )[0];
    if (!pair) return { impossible: "Needs two unrotated cubes in different groups (with distinct materials if material_key is set), one thicker than the penetration depth." };
    const moved: ICube = { ...pair.mover, from: [...pair.host.from], to: [...pair.host.to], origin: [...pair.host.origin] };
    return { doc: replaceCube(doc, moved), victim: pair.mover.name, description: `moved it inside ${pair.host.name}` };
  },
  mirror: (doc, options) => {
    const index = indexModel(doc);
    const excluded = new Set(options.asymmetric);
    const victim = activeCubes(doc, options.includeHidden).find((cube) => {
      const ids = [cube.uuid, ...ancestorsOf(index, cube.uuid)];
      if (ids.some((id) => excluded.has(nodeName(index, id)))) return false;
      return ids.some((id) => sideOf(nodeName(index, id)) !== undefined);
    });
    if (!victim) return { impossible: "No placed cube has a left/right name or sits under a left/right group." };
    return {
      doc: replaceCube(doc, shiftCube(victim, [2, 0, 0])),
      victim: victim.name,
      description: `shifted it 2 units on x (its mirror is ${mirrorName(victim.name)})`,
    };
  },
  z_fighting: (doc, options) => {
    const index = indexModel(doc);
    const victim = activeCubes(doc, options.includeHidden).find((cube) => {
      const inflate = cube.inflate ?? 0;
      const sx = Math.abs(cube.to[0] - cube.from[0]) + 2 * inflate;
      const sy = Math.abs(cube.to[1] - cube.from[1]) + 2 * inflate;
      const sz = Math.abs(cube.to[2] - cube.from[2]) + 2 * inflate;
      const faceAreas: readonly [string, number][] = [
        ["north", sx * sy],
        ["south", sx * sy],
        ["east", sy * sz],
        ["west", sy * sz],
        ["up", sx * sz],
        ["down", sx * sz],
      ];
      // Victim must have at least one visible (non-null texture) face with area > 0.05 so duplicating it creates real Z-fighting.
      return faceAreas.some(([face, area]) => area > 0.05 && cube.faces[face]?.texture !== null);
    });
    if (!victim) return { impossible: "The model has no placed cube with a visible face of sufficient area." };
    const cloneUuid = crypto.randomUUID();
    const clone: ICube = {
      ...victim,
      uuid: cloneUuid,
      name: `${victim.name}_zfight_clone`,
      faces: Object.fromEntries(
        Object.entries(victim.faces).map(([k, f]) => [k, { ...f, texture: f.texture === null ? undefined : f.texture }]),
      ),
    };
    const parent = index.placement.get(victim.uuid)?.parent ?? null;
    return {
      doc: {
        ...doc,
        elements: [...doc.elements, clone],
        outliner: insertNode(doc.outliner, parent, cloneUuid),
      },
      victim: victim.name,
      description: `duplicated it in place as ${clone.name} to create coplanar Z-fighting faces`,
    };
  },
  uv_texture: (doc, options) => {
    const victim = activeCubes(doc, options.includeHidden).find((cube) => {
      const inflate = cube.inflate ?? 0;
      const sx = Math.abs(cube.to[0] - cube.from[0]) + 2 * inflate;
      const sy = Math.abs(cube.to[1] - cube.from[1]) + 2 * inflate;
      return sx > 1e-4 && sy > 1e-4;
    });
    if (!victim) return { impossible: "The model has no placed cube with a non-degenerate north face." };
    const existingNorth = victim.faces.north ?? { uv: [0, 0, 1, 1] as [number, number, number, number] };
    const broken: ICube = {
      ...victim,
      faces: {
        ...victim.faces,
        north: { ...existingNorth, texture: 9999 },
      },
    };
    return {
      doc: replaceCube(doc, broken),
      victim: victim.name,
      description: "pointed its north face at missing texture index 9999",
    };
  },
  rig_sanity: (doc) => {
    const emptyUuid = crypto.randomUUID();
    const emptyGroup: IGroup = {
      uuid: emptyUuid,
      name: "injected_empty_group",
      origin: [0, 0, 0],
      rotation: [0, 0, 0],
    };
    return {
      doc: {
        ...doc,
        groups: [...doc.groups, emptyGroup],
        outliner: [...doc.outliner, groupRef(emptyUuid)],
      },
      victim: emptyGroup.name,
      description: "added an empty group with no geometry or locators",
    };
  },
};

/**
 * Plants one defect.
 *
 * @returns The damaged copy, or why the defect cannot be planted on this model.
 */
export function injectDefect(doc: IBBModel, gate: GeometryGateId, options: Partial<IGeometryGateOptions> = {}): Injection {
  return INJECTORS[gate](doc, { ...DEFAULT_GEOMETRY_OPTIONS, ...options });
}

/**
 * Runs each gate on the model and on a copy with that gate's defect planted.
 *
 * @returns One verdict per gate; `discriminates: null` when no defect could be planted.
 */
export function selfTestGeometryGates(doc: IBBModel, options: Partial<IGeometryGateOptions>, gates: readonly GeometryGateId[]): ISelfTestResult[] {
  return gates.map((gate) => {
    const count = (model: IBBModel): number => runGeometryGates(model, options, [gate])[0]?.violations.length ?? 0;
    const clean = count(doc);
    const injection = injectDefect(doc, gate, options);
    if ("impossible" in injection) return { gate, discriminates: null, clean_violations: clean, injected_violations: clean, impossible: injection.impossible };
    const injected = count(injection.doc);
    return {
      gate,
      discriminates: injected > clean,
      clean_violations: clean,
      injected_violations: injected,
      injected: `${injection.victim}: ${injection.description}`,
    };
  });
}
