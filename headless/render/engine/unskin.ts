import { Bone, Matrix4, Mesh, SkinnedMesh, type BufferAttribute, type InterleavedBufferAttribute, type Object3D } from "three";

/**
 * The single bone that drives every vertex of `mesh`, or undefined when the mesh is truly
 * weighted across several bones.
 */
export function rigidBoneIndex(skinIndex: ArrayLike<number>, skinWeight: ArrayLike<number>, itemSize: number): number | undefined {
  const vertexCount = Math.floor(skinIndex.length / itemSize);
  if (vertexCount === 0) return undefined;
  let firstBone: number | undefined;

  for (let v = 0; v < vertexCount; v++) {
    const base = v * itemSize;
    let dominant: number | undefined;
    for (let slot = 0; slot < itemSize; slot++) {
      const weight = skinWeight[base + slot] ?? 0;
      if (weight <= 1e-6) continue;
      if (dominant !== undefined || Math.abs(weight - 1) >= 1e-4) return undefined;
      dominant = skinIndex[base + slot];
    }
    if (dominant === undefined) return undefined;
    if (firstBone === undefined) firstBone = dominant;
    else if (dominant !== firstBone) return undefined;
  }
  return firstBone;
}

type SkinAttribute = BufferAttribute | InterleavedBufferAttribute;

/** A draw range within an indexed geometry, as in `BufferGeometry.groups`. */
export interface IDrawGroup {
  start: number;
  count: number;
  materialIndex?: number | undefined;
}

/**
 * Merges back-to-back draw groups that use the same material in O(G) time.
 *
 * Blockbench cubes are built with one group per face, so a cube whose six faces share a texture
 * costs six draw calls. Merging contiguous same-material ranges draws it once, with identical output.
 */
export function mergeDrawGroups(groups: readonly IDrawGroup[]): IDrawGroup[] {
  const merged: IDrawGroup[] = [];
  for (let i = 0; i < groups.length; i++) {
    const group = groups[i]!;
    const last = merged.length > 0 ? merged[merged.length - 1] : undefined;
    if (last !== undefined && last.materialIndex === group.materialIndex && last.start + last.count === group.start) {
      last.count += group.count;
    } else {
      merged.push({ start: group.start, count: group.count, materialIndex: group.materialIndex });
    }
  }
  return merged;
}

/** Finds the owning group bone name for an element bone (skipping `three-blockbench`'s `__pivot` wrapper). */
function resolveGroupBone(bone: Bone): Bone {
  if (bone.name.endsWith("__pivot") && bone.parent instanceof Bone) return bone.parent;
  return bone;
}

/**
 * Replaces rigidly skinned meshes with plain meshes parented to their bone.
 *
 * three-blockbench builds every cube as a SkinnedMesh bound with weight 1 to its own pivot bone,
 * all sharing one skeleton. The WebGPU renderer then uploads the full bone-matrix array once per
 * mesh per pass, so a 459-cube model spends about a second per frame on uniform uploads. A rigid
 * mesh is equivalent to a plain mesh under its bone with geometry moved into bone space
 * (`boneInverse × bindMatrix`), which the scene graph animates for free.
 *
 * Preserves element UUID/name and owning bone metadata on `mesh.userData` (`elementUuid`,
 * `elementName`, `boneName`, `boneUuid`) so `focus` and `isolate` can target any cube, mesh, or group.
 *
 * @returns how many meshes were converted.
 */
export function unskinRigidMeshes(root: Object3D): number {
  const skinned: SkinnedMesh[] = [];
  root.updateMatrixWorld(true);
  root.traverse((object) => {
    if (object instanceof SkinnedMesh) skinned.push(object);
  });

  let converted = 0;
  for (const mesh of skinned) {
    const elementUuid = typeof mesh.userData.blockbenchUUID === "string" ? mesh.userData.blockbenchUUID : undefined;
    const skinIndex = mesh.geometry.getAttribute("skinIndex") as SkinAttribute | undefined;
    const skinWeight = mesh.geometry.getAttribute("skinWeight") as SkinAttribute | undefined;
    if (skinIndex === undefined || skinWeight === undefined || mesh.parent === null) {
      mesh.userData = { ...mesh.userData, elementUuid, elementName: mesh.name };
      continue;
    }

    const total = skinIndex.count * skinIndex.itemSize;
    const itemSize = skinIndex.itemSize;
    const indexArray = new Float32Array(total);
    const weightArray = new Float32Array(total);
    for (let v = 0; v < skinIndex.count; v++) {
      const base = v * itemSize;
      for (let s = 0; s < itemSize; s++) {
        indexArray[base + s] = skinIndex.getComponent(v, s);
        weightArray[base + s] = skinWeight.getComponent(v, s);
      }
    }

    const boneIndex = rigidBoneIndex(indexArray, weightArray, itemSize);
    const bone = boneIndex === undefined ? undefined : mesh.skeleton.bones[boneIndex];
    const boneInverse = boneIndex === undefined ? undefined : mesh.skeleton.boneInverses[boneIndex];
    if (bone === undefined || boneInverse === undefined) {
      mesh.userData = { ...mesh.userData, elementUuid, elementName: mesh.name };
      continue;
    }

    const toBoneSpace = new Matrix4().multiplyMatrices(boneInverse, mesh.bindMatrix);
    const geometry = mesh.geometry.clone();
    geometry.deleteAttribute("skinIndex");
    geometry.deleteAttribute("skinWeight");
    geometry.applyMatrix4(toBoneSpace);
    const groups = mergeDrawGroups(geometry.groups);
    geometry.clearGroups();
    for (const group of groups) {
      geometry.addGroup(group.start, group.count, group.materialIndex);
    }

    const groupBone = resolveGroupBone(bone);
    const replacement = new Mesh(geometry, mesh.material);
    replacement.name = mesh.name;
    replacement.userData = {
      ...mesh.userData,
      elementUuid: elementUuid ?? mesh.userData.elementUuid,
      elementName: mesh.name,
      boneName: groupBone.name,
      boneUuid: typeof groupBone.userData.blockbenchUUID === "string" ? groupBone.userData.blockbenchUUID : undefined,
    };
    replacement.castShadow = mesh.castShadow;
    replacement.receiveShadow = mesh.receiveShadow;
    replacement.renderOrder = mesh.renderOrder;
    replacement.visible = mesh.visible;
    bone.add(replacement);
    mesh.parent.remove(mesh);
    mesh.geometry.dispose();
    converted += 1;
  }
  return converted;
}
