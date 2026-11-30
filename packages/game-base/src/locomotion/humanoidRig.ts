import { mat4, type Model3DComponent, quat, type Realm3D } from '@galfus/engine';
import { createFetchAssetLoader, type GameAssetLoader } from '../assetLoader';
import { clamp } from './mathUtils';
import type { GalfusRigExtras, RigProportions, SourceRigMeta } from './types';

export interface RigModelInstance {
  readonly rootEntityId: number;
  getEntityByName(name: string): number | undefined;
}

export const DEFAULT_CHARACTER_HEIGHT = 1.7;
export const MIN_CHARACTER_HEIGHT = 1.2;
export const MAX_CHARACTER_HEIGHT = 2.2;

const DEFAULT_PROPORTIONS: RigProportions = {
  hipHeight: 0.98,
  legLength: 0.84,
  armLength: 0.53,
  ankleHeight: 0.075,
  totalHeight: DEFAULT_CHARACTER_HEIGHT,
};

const TMP_Q0 = quat.create();
const TMP_Q1 = quat.create();
const TMP_Q2 = quat.create();
const TMP_Q3 = quat.create();
const TMP_MAT = mat4.create();

function quatMul(
  out: Float32Array,
  oOff: number,
  a: Float32Array | readonly number[],
  aOff: number,
  b: Float32Array | readonly number[],
  bOff: number,
): void {
  const ax = a[aOff]!;
  const ay = a[aOff + 1]!;
  const az = a[aOff + 2]!;
  const aw = a[aOff + 3]!;
  const bx = b[bOff]!;
  const by = b[bOff + 1]!;
  const bz = b[bOff + 2]!;
  const bw = b[bOff + 3]!;
  out[oOff] = aw * bx + ax * bw + ay * bz - az * by;
  out[oOff + 1] = aw * by - ax * bz + ay * bw + az * bx;
  out[oOff + 2] = aw * bz + ax * by - ay * bx + az * bw;
  out[oOff + 3] = aw * bw - ax * bx - ay * by - az * bz;
}

function quatConj(
  out: Float32Array,
  oOff: number,
  a: Float32Array | readonly number[],
  aOff: number,
): void {
  out[oOff] = -a[aOff]!;
  out[oOff + 1] = -a[aOff + 1]!;
  out[oOff + 2] = -a[aOff + 2]!;
  out[oOff + 3] = a[aOff + 3]!;
}

function quatRotateVec3(
  q: readonly number[] | Float32Array,
  vx: number,
  vy: number,
  vz: number,
): [number, number, number] {
  const qx = q[0]!;
  const qy = q[1]!;
  const qz = q[2]!;
  const qw = q[3]!;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

/**
 * Parses only the JSON header chunk of a normalized .glb binary to extract precomputed
 * `gltf.extras.galfusRig` metadata (100% browser- & Bun-compatible via DataView + TextDecoder).
 */
export function parseGlbRigExtras(bytes: Uint8Array): GalfusRigExtras | null {
  if (bytes.byteLength < 20) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  // 'glTF' magic = 0x46546C67 LE
  if (view.getUint32(0, true) !== 0x46546c67) return null;
  const jsonLen = view.getUint32(12, true);
  if (bytes.byteLength < 20 + jsonLen) return null;
  const jsonStr = new TextDecoder('utf-8').decode(bytes.subarray(20, 20 + jsonLen));
  const gltf = JSON.parse(jsonStr) as { extras?: { galfusRig?: GalfusRigExtras } };
  return gltf.extras?.galfusRig ?? null;
}

/** Reads `gltf.extras.galfusRig` metadata from a normalized .glb file using any GameAssetLoader. */
export async function readGlbRigExtras(
  glbPath: string,
  loader: GameAssetLoader = createFetchAssetLoader(),
): Promise<GalfusRigExtras | null> {
  const bytes = await loader.readBinary(glbPath);
  return parseGlbRigExtras(bytes);
}

/**
 * Normalized Humanoid Character Rig Binder (zero-allocation per frame).
 *
 * Connects the isolated canonical locomotion system (65 normalized bone names) to any
 * normalized .glb character via:
 * - Direct fast-path when T-Pose bone axes already match the neural rig (zero overhead).
 * - T-Pose Delta Retargeting when rest bone axes differ (e.g. A-Pose legs, Rigify, VRoid, Mesh2Motion).
 * - Automatic hip-height & limb-length scaling from precomputed `extras.galfusRig.proportions`.
 */
export class HumanoidRig {
  readonly realm3d: Realm3D;
  readonly instance: RigModelInstance;
  readonly rootModel: Model3DComponent;
  readonly hipsModel: Model3DComponent;
  readonly proportions: RigProportions;
  readonly profile: string;
  readonly fastPath: boolean;
  readonly hipScale: number;

  private _targetHeight: number;
  private _visualScale = 1.0;
  private _visible = true;

  private readonly _sourceRig?: SourceRigMeta;
  private readonly _jointNames: readonly string[];
  private readonly _jointModels: Array<Model3DComponent | undefined>;
  private readonly _spineIndices: number[] = [];

  // Precomputed transform from rootModel down to hips's parent (works with Armature, _rootJoint, Sketchfab wrappers, etc.)
  private readonly _hipsParentLocalMat = mat4.create();

  // Retargeting buffers (zero GC allocations)
  private readonly _srcWorldQuats: Float32Array;
  private readonly _tgtWorldQuats: Float32Array;
  private readonly _tgtRestWorldQuats: Float32Array;
  private readonly _interParentQuats: Float32Array;
  private readonly _hasInterParent: Uint8Array;
  private readonly _hasTgtRest: Uint8Array;
  private readonly _topoOrder: Int32Array;

  private readonly _tgtHipsParentPos: [number, number, number];
  private readonly _tgtHipsParentRot: [number, number, number, number];
  private readonly _tgtHipsParentRotInv = new Float32Array(4);
  private readonly _tgtHipsParentScale: [number, number, number];

  constructor(
    realm3d: Realm3D,
    instance: RigModelInstance,
    canonicalJointNames: readonly string[],
    _hipsJointIndex: number,
    sourceRig?: SourceRigMeta,
    extras?: GalfusRigExtras | null,
  ) {
    this.realm3d = realm3d;
    this.instance = instance;
    this._jointNames = canonicalJointNames;
    this._sourceRig = sourceRig;

    const root = realm3d.world.getComponent<Model3DComponent>(instance.rootEntityId, 'Model3D');
    const hips = this.resolveBoneModel('hips');
    if (!root || !hips) {
      throw new Error(
        'HumanoidRig: character GLB must be normalized with a canonical "hips" bone.',
      );
    }
    this.rootModel = root;
    this.hipsModel = hips;

    this.proportions = extras?.proportions ?? DEFAULT_PROPORTIONS;
    this.profile = extras?.profile ?? 'unknown';
    this.fastPath = extras ? extras.fastPath : true;

    const srcHipH = sourceRig?.restHipsHeightM ?? DEFAULT_PROPORTIONS.hipHeight;
    this.hipScale = srcHipH > 0.1 ? this.proportions.hipHeight / srcHipH : 1.0;

    this._targetHeight = clamp(
      this.proportions.totalHeight,
      MIN_CHARACTER_HEIGHT,
      MAX_CHARACTER_HEIGHT,
    );
    this._visualScale =
      this.proportions.totalHeight > 0.1 ? this._targetHeight / this.proportions.totalHeight : 1.0;

    this._tgtHipsParentPos = extras?.hipsParentWorldPos ?? [0, 0, 0];
    this._tgtHipsParentRot = extras?.hipsParentWorldRot ?? [0, 0, 0, 1];
    this._tgtHipsParentScale = extras?.hipsParentWorldScale ?? [1, 1, 1];
    quatConj(this._tgtHipsParentRotInv, 0, this._tgtHipsParentRot, 0);

    // Precompute rootModel -> hipsParent matrix directly from gltf.extras.galfusRig (zero hierarchy traversal!)
    mat4.fromRotationTranslationScale(
      this._hipsParentLocalMat,
      this._tgtHipsParentRot,
      this._tgtHipsParentPos,
      this._tgtHipsParentScale,
    );

    const nj = canonicalJointNames.length;
    this._jointModels = canonicalJointNames.map((name) => this.resolveBoneModel(name));
    for (const spineName of ['spine', 'spine1', 'spine2']) {
      const idx = canonicalJointNames.indexOf(spineName);
      if (idx >= 0) this._spineIndices.push(idx);
    }

    this._srcWorldQuats = new Float32Array(nj * 4);
    this._tgtWorldQuats = new Float32Array(nj * 4);
    this._tgtRestWorldQuats = new Float32Array(nj * 4);
    this._interParentQuats = new Float32Array(nj * 4);
    this._hasInterParent = new Uint8Array(nj);
    this._hasTgtRest = new Uint8Array(nj);

    for (let j = 0; j < nj; j++) {
      const name = canonicalJointNames[j]!;
      const rwq = extras?.restWorldQuats?.[name];
      if (rwq) {
        this._tgtRestWorldQuats[j * 4] = rwq[0];
        this._tgtRestWorldQuats[j * 4 + 1] = rwq[1];
        this._tgtRestWorldQuats[j * 4 + 2] = rwq[2];
        this._tgtRestWorldQuats[j * 4 + 3] = rwq[3];
        this._hasTgtRest[j] = 1;
      } else {
        this._tgtRestWorldQuats[j * 4 + 3] = 1;
      }

      const ipq = extras?.intermediateParentQuats?.[name];
      if (ipq) {
        this._interParentQuats[j * 4] = ipq[0];
        this._interParentQuats[j * 4 + 1] = ipq[1];
        this._interParentQuats[j * 4 + 2] = ipq[2];
        this._interParentQuats[j * 4 + 3] = ipq[3];
        this._hasInterParent[j] = 1;
      } else {
        this._interParentQuats[j * 4 + 3] = 1;
      }
    }

    // Build topological order (parents before children) for retargeting pass
    this._topoOrder = new Int32Array(nj);
    const parentIdx = sourceRig?.parentIndices;
    if (parentIdx && parentIdx.length === nj) {
      const visited = new Uint8Array(nj);
      let cursor = 0;
      const visit = (j: number) => {
        if (visited[j]) return;
        const p = parentIdx[j]!;
        if (p >= 0 && !visited[p]) visit(p);
        visited[j] = 1;
        this._topoOrder[cursor++] = j;
      };
      for (let j = 0; j < nj; j++) visit(j);
    } else {
      for (let j = 0; j < nj; j++) this._topoOrder[j] = j;
    }
  }

  static async fromGlb(
    realm3d: Realm3D,
    instance: RigModelInstance,
    glbSource: string | Uint8Array,
    canonicalJointNames: readonly string[],
    hipsJointIndex: number,
    sourceRig?: SourceRigMeta,
    loader: GameAssetLoader = createFetchAssetLoader(),
    sourceLabel?: string,
  ): Promise<HumanoidRig> {
    const extras =
      typeof glbSource === 'string'
        ? await readGlbRigExtras(glbSource, loader)
        : parseGlbRigExtras(glbSource);
    const rig = new HumanoidRig(
      realm3d,
      instance,
      canonicalJointNames,
      hipsJointIndex,
      sourceRig,
      extras,
    );
    const mapped = rig._jointModels.filter(Boolean).length;
    const label = sourceLabel ?? (typeof glbSource === 'string' ? glbSource : 'memory.glb');
    console.log(
      `[HumanoidRig] Bound ${label} | profile=${rig.profile} | bones=${mapped}/${canonicalJointNames.length} | ` +
        `hip=${rig.proportions.hipHeight.toFixed(2)}m (scale=${rig.hipScale.toFixed(2)}x) | fastPath=${rig.fastPath}`,
    );
    return rig;
  }

  resolveBoneModel(canonicalName: string): Model3DComponent | undefined {
    const eid = this.instance.getEntityByName(canonicalName);
    return eid !== undefined
      ? this.realm3d.world.getComponent<Model3DComponent>(eid, 'Model3D')
      : undefined;
  }

  /** Effective character height in meters (customizable within [MIN_CHARACTER_HEIGHT, MAX_CHARACTER_HEIGHT]). */
  get targetHeight(): number {
    return this._targetHeight;
  }

  /** Uniform scale applied to rootModel to reach targetHeight from the GLB's normalized totalHeight. */
  get visualScale(): number {
    return this._visualScale;
  }

  /** Sets a customizable character height in meters, clamped to [1.20m, 2.20m]. */
  setTargetHeight(meters: number): number {
    this._targetHeight = clamp(meters, MIN_CHARACTER_HEIGHT, MAX_CHARACTER_HEIGHT);
    this._visualScale =
      this.proportions.totalHeight > 0.1 ? this._targetHeight / this.proportions.totalHeight : 1.0;
    if (this._visible) {
      this.rootModel.setScale(this._visualScale, this._visualScale, this._visualScale);
    }
    return this._targetHeight;
  }

  /** Shows or hides this character while preserving its customizable height scale. */
  setVisible(visible: boolean): void {
    this._visible = visible;
    if (visible) {
      this.rootModel.setScale(this._visualScale, this._visualScale, this._visualScale);
    } else {
      this.rootModel.setScale(0, 0, 0);
    }
  }

  /** Computes the world matrix of `hips` without assuming an 'Armature' node name. */
  computeHipsWorldMatrix(out: Parameters<typeof mat4.multiply>[0]): void {
    mat4.multiply(TMP_MAT, this.rootModel.localMatrix, this._hipsParentLocalMat);
    mat4.multiply(out, TMP_MAT, this.hipsModel.localMatrix);
  }

  /**
   * Applies a canonical pose (hipsPos + 65 jointQuats) to the bound character,
   * automatically scaling hips translation and applying T-Pose Delta Retargeting when needed.
   */
  applyCanonicalPose(
    hipsPos: Float32Array,
    jointQuats: Float32Array,
    leanRoll = 0,
    accelPitch = 0,
    torsoTwist = 0,
  ): void {
    const nj = this._jointNames.length;
    const hasSpineExtra =
      Math.abs(leanRoll) > 1e-4 || Math.abs(accelPitch) > 1e-4 || Math.abs(torsoTwist) > 1e-4;

    if (this.fastPath || !this._sourceRig) {
      // Fast-path: identical T-Pose bone axes (zero retargeting overhead!)
      // Compensate for any Armature/parent scale ratio so hips height is never double-scaled
      const sScl = this._sourceRig?.hipsParentWorldScale ?? this._tgtHipsParentScale;
      const tScl = this._tgtHipsParentScale;
      const sx = this.hipScale * (Math.abs(tScl[0]) > 1e-6 ? sScl[0] / tScl[0] : 1);
      const sy = this.hipScale * (Math.abs(tScl[1]) > 1e-6 ? sScl[1] / tScl[1] : 1);
      const sz = this.hipScale * (Math.abs(tScl[2]) > 1e-6 ? sScl[2] / tScl[2] : 1);
      this.hipsModel.setPosition(hipsPos[0]! * sx, hipsPos[1]! * sy, hipsPos[2]! * sz);

      for (let j = 0; j < nj; j++) {
        const m = this._jointModels[j];
        if (!m) continue;
        const o = j * 4;
        let qx = jointQuats[o]!;
        let qy = jointQuats[o + 1]!;
        let qz = jointQuats[o + 2]!;
        let qw = jointQuats[o + 3]!;

        const spineRank = hasSpineExtra ? this._spineIndices.indexOf(j) : -1;
        if (spineRank >= 0) {
          [qx, qy, qz, qw] = this.applySpineExtra(
            qx,
            qy,
            qz,
            qw,
            spineRank,
            leanRoll,
            accelPitch,
            torsoTwist,
          );
        }
        m.setRotation(qx, qy, qz, qw);
      }
      return;
    }

    // Full T-Pose Delta Retargeting (handles A-Pose legs, Rigify, VRoid, Mesh2Motion, cm->m rigs!)
    const src = this._sourceRig;
    const parentIndices = src.parentIndices;
    const srcRestWorld = src.restWorldQuats;

    // 1. Scale hips position in model-world meters and transform into target hips parent's local space
    const sScl = src.hipsParentWorldScale;
    const [whx, why, whz] = quatRotateVec3(
      src.hipsParentWorldRot,
      hipsPos[0]! * sScl[0],
      hipsPos[1]! * sScl[1],
      hipsPos[2]! * sScl[2],
    );
    const dx = whx * this.hipScale - this._tgtHipsParentPos[0];
    const dy = why * this.hipScale - this._tgtHipsParentPos[1];
    const dz = whz * this.hipScale - this._tgtHipsParentPos[2];
    const [lhx, lhy, lhz] = quatRotateVec3(this._tgtHipsParentRotInv, dx, dy, dz);
    const tScl = this._tgtHipsParentScale;
    this.hipsModel.setPosition(
      lhx / (Math.abs(tScl[0]) > 1e-6 ? tScl[0] : 1),
      lhy / (Math.abs(tScl[1]) > 1e-6 ? tScl[1] : 1),
      lhz / (Math.abs(tScl[2]) > 1e-6 ? tScl[2] : 1),
    );

    // 2. Retarget each joint rotation in topological order (parent before child)
    for (let ti = 0; ti < nj; ti++) {
      const j = this._topoOrder[ti]!;
      const o = j * 4;
      const p = parentIndices[j]!;

      let qx = jointQuats[o]!;
      let qy = jointQuats[o + 1]!;
      let qz = jointQuats[o + 2]!;
      let qw = jointQuats[o + 3]!;

      const spineRank = hasSpineExtra ? this._spineIndices.indexOf(j) : -1;
      if (spineRank >= 0) {
        [qx, qy, qz, qw] = this.applySpineExtra(
          qx,
          qy,
          qz,
          qw,
          spineRank,
          leanRoll,
          accelPitch,
          torsoTwist,
        );
      }
      TMP_Q0[0] = qx;
      TMP_Q0[1] = qy;
      TMP_Q0[2] = qz;
      TMP_Q0[3] = qw;

      // Q_src_world[j] = Q_src_world[parent] * Q_src_local[j]
      if (p < 0) {
        quatMul(this._srcWorldQuats, o, src.hipsParentWorldRot, 0, TMP_Q0, 0);
      } else {
        quatMul(this._srcWorldQuats, o, this._srcWorldQuats, p * 4, TMP_Q0, 0);
      }

      if (!this._hasTgtRest[j]) {
        // Unmapped optional bone (e.g. missing finger): carry parent world rot
        if (p < 0) {
          this._tgtWorldQuats[o] = this._tgtHipsParentRot[0];
          this._tgtWorldQuats[o + 1] = this._tgtHipsParentRot[1];
          this._tgtWorldQuats[o + 2] = this._tgtHipsParentRot[2];
          this._tgtWorldQuats[o + 3] = this._tgtHipsParentRot[3];
        } else {
          this._tgtWorldQuats[o] = this._tgtWorldQuats[p * 4]!;
          this._tgtWorldQuats[o + 1] = this._tgtWorldQuats[p * 4 + 1]!;
          this._tgtWorldQuats[o + 2] = this._tgtWorldQuats[p * 4 + 2]!;
          this._tgtWorldQuats[o + 3] = this._tgtWorldQuats[p * 4 + 3]!;
        }
        continue;
      }

      // Q_delta_world = Q_src_world[j] * inv(Q_src_rest_world[j])
      quatConj(TMP_Q1, 0, srcRestWorld, o);
      quatMul(TMP_Q2, 0, this._srcWorldQuats, o, TMP_Q1, 0);

      // Q_tgt_world[j] = Q_delta_world * Q_tgt_rest_world[j]
      quatMul(this._tgtWorldQuats, o, TMP_Q2, 0, this._tgtRestWorldQuats, o);

      // Q_tgt_local[j] = inv(Q_actual_parent_world) * Q_tgt_world[j]
      // where Q_actual_parent_world = Q_tgt_world[parent] * Q_inter[j] accounts for any unmapped
      // intermediate nodes (e.g. Rigify palm.01.L, VRChat Hand 2.L, twist bones)!
      if (p < 0) {
        quatMul(TMP_Q3, 0, this._tgtHipsParentRotInv, 0, this._tgtWorldQuats, o);
      } else if (this._hasInterParent[j]) {
        quatMul(TMP_Q2, 0, this._tgtWorldQuats, p * 4, this._interParentQuats, o);
        quatConj(TMP_Q1, 0, TMP_Q2, 0);
        quatMul(TMP_Q3, 0, TMP_Q1, 0, this._tgtWorldQuats, o);
      } else {
        quatConj(TMP_Q1, 0, this._tgtWorldQuats, p * 4);
        quatMul(TMP_Q3, 0, TMP_Q1, 0, this._tgtWorldQuats, o);
      }

      const m = this._jointModels[j];
      if (m) {
        const len = Math.hypot(TMP_Q3[0]!, TMP_Q3[1]!, TMP_Q3[2]!, TMP_Q3[3]!) || 1;
        m.setRotation(TMP_Q3[0]! / len, TMP_Q3[1]! / len, TMP_Q3[2]! / len, TMP_Q3[3]! / len);
      }
    }
  }

  private applySpineExtra(
    qx: number,
    qy: number,
    qz: number,
    qw: number,
    spineRank: number,
    leanRoll: number,
    accelPitch: number,
    torsoTwist: number,
  ): [number, number, number, number] {
    const w = spineRank === 0 ? 0.3 : 0.35;
    const sYaw = torsoTwist * w;
    const sRoll = leanRoll * 0.35 * w;
    const sPitch = accelPitch * 0.45 * w;
    const sy = Math.sin(sYaw * 0.5);
    const cy = Math.cos(sYaw * 0.5);
    const sr = Math.sin(sRoll * 0.5);
    const cr = Math.cos(sRoll * 0.5);
    const sp = Math.sin(sPitch * 0.5);
    const cp = Math.cos(sPitch * 0.5);
    const rpx = cr * sp;
    const rpy = sr * sp;
    const rpz = sr * cp;
    const rpw = cr * cp;
    const dx = cy * rpx + sy * rpz;
    const dy = cy * rpy + sy * rpw;
    const dz = cy * rpz - sy * rpx;
    const dw = cy * rpw - sy * rpy;
    const fx = dw * qx + dx * qw + dy * qz - dz * qy;
    const fy = dw * qy - dx * qz + dy * qw + dz * qx;
    const fz = dw * qz + dx * qy - dy * qx + dz * qw;
    const fw = dw * qw - dx * qx - dy * qy - dz * qz;
    const invLen = 1 / (Math.hypot(fx, fy, fz, fw) || 1);
    return [fx * invLen, fy * invLen, fz * invLen, fw * invLen];
  }
}
