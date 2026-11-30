import { mat4, type Model3DComponent, quat, vec3 } from '@galfus/engine';
import type { HumanoidRig } from './humanoidRig';
import { clamp, expAlpha, moveTowards, smoothstep } from './mathUtils';

type Vec3Tuple = [number, number, number];

export interface DebugIkPoint {
  x: number;
  y: number;
  z: number;
  active: boolean;
}

export interface DebugBodyJoint {
  pos: [number, number, number];
  rot: [number, number, number, number];
}

export interface DebugBodySample {
  hips: DebugBodyJoint;
  chest: DebugBodyJoint;
  head: DebugBodyJoint;
  leftHand: DebugBodyJoint;
  rightHand: DebugBodyJoint;
  leftFoot: DebugBodyJoint;
  rightFoot: DebugBodyJoint;
}

export interface LimbIkTarget {
  x: number;
  y: number;
  z: number;
  /** Blend weight 0..1 (0 = keep animated pose, 1 = full IK lock on target). */
  weight: number;
}

export interface ClimbSurfaceAlignment {
  /** Point on the wall/ledge surface plane. */
  planeX: number;
  planeZ: number;
  /** Outward surface normal (pointing away from wall toward character). */
  nx: number;
  nz: number;
  /** Optional target wrist Y height (for ledge hang/shimmy/hop) so hands lock directly to topY regardless of rig proportions. */
  targetHandY?: number;
  /** Minimum clearance (meters) from wall surface to closest forward body joint (knees, chest, hips, head). */
  minClearance: number;
  /** Whether to pull body closer when hands are too far from the wall plane. */
  pullTowardWall: boolean;
}

export interface ClimbIkTargets {
  leftHand: LimbIkTarget;
  rightHand: LimbIkTarget;
  leftFoot: LimbIkTarget;
  rightFoot: LimbIkTarget;
  /** Outward surface normal (pointing away from wall/ladder toward character's back). */
  wallNormalX: number;
  wallNormalZ: number;
  /** World-Y spine twist (rad) toward the reaching hand. */
  spineTwist: number;
  /** Lateral torso roll (rad) around wall-facing axis for pulling/support tension. */
  spineRoll: number;
  /** Forward/back torso pitch (rad) around wall tangent for pull-in vs drop tension. */
  spinePitch: number;
  /** How much knees flare outward (0.28 = natural on ladder, 0.48 = open climbing stance on rock wall). */
  kneeFlare: number;
}

interface LegChain {
  name: 'left' | 'right';
  upLeg: Model3DComponent;
  leg: Model3DComponent;
  foot: Model3DComponent;
  locked: boolean;
  lockWeight: number;
  lockPos: Vec3Tuple;
  smoothTerrainDeltaY: number;
}

interface ArmChain {
  name: 'left' | 'right';
  shoulder?: Model3DComponent;
  arm: Model3DComponent;
  foreArm: Model3DComponent;
  hand: Model3DComponent;
}

const TMP_MAT_HIPS = mat4.create();
const TMP_MAT_UP = mat4.create();
const TMP_MAT_KNEE = mat4.create();
const TMP_MAT_FOOT = mat4.create();
const TMP_MAT_CHAIN = mat4.create();
const TMP_MAT_CHAIN_NEXT = mat4.create();
const TMP_MAT_SHOULDER = mat4.create();

const TMP_HIP_POS = vec3.create();
const TMP_KNEE_POS = vec3.create();
const TMP_FOOT_POS = vec3.create();

const TMP_Q_PARENT_WORLD = quat.create();
const TMP_Q_PARENT_INV = quat.create();
const TMP_Q_UP_LOCAL = quat.create();
const TMP_Q_KNEE_LOCAL = quat.create();
const TMP_Q_DELTA_WORLD = quat.create();
const TMP_Q_DELTA_LOCAL = quat.create();
const TMP_Q_OUT = quat.create();

/** Shortest-arc quaternion rotating unit vector `from` onto unit vector `to`, clamped to maxAngleRad. */
function quatFromToClamped(
  out: Float32Array,
  fx: number,
  fy: number,
  fz: number,
  tx: number,
  ty: number,
  tz: number,
  maxAngleRad: number
): void {
  const dot = clamp(fx * tx + fy * ty + fz * tz, -1, 1);
  const fullAngle = Math.acos(dot);
  if (fullAngle < 1e-5) {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    out[3] = 1;
    return;
  }

  let ax = fy * tz - fz * ty;
  let ay = fz * tx - fx * tz;
  let az = fx * ty - fy * tx;
  const aLen = Math.hypot(ax, ay, az);
  if (aLen < 1e-6) {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    out[3] = 1;
    return;
  }
  ax /= aLen;
  ay /= aLen;
  az /= aLen;

  const angle = Math.min(fullAngle, maxAngleRad);
  const half = angle * 0.5;
  const s = Math.sin(half);
  out[0] = ax * s;
  out[1] = ay * s;
  out[2] = az * s;
  out[3] = Math.cos(half);
}

/**
 * Safe Anatomical Two-Bone Leg IK + Foot Locking solver (orangeduck/Motion-Matching style).
 *
 * Uses the character's anatomical forward vector (+Z) as the knee bend pole so the knee
 * ALWAYS bends forward (never backwards or into a high kick), caps maximum IK correction angle,
 * and smoothly releases foot locks during high-speed flight phases.
 */
export class FootIkSolver {
  enabled = true;
  private _rig!: HumanoidRig;
  private _legs: LegChain[] = [];
  private _arms: ArmChain[] = [];
  private _spineChain: Model3DComponent[] = [];
  private _neckChain: Model3DComponent[] = [];
  private _ankleHeight = 0.078;
  private _pelvisOffsetY = 0;
  private _climbAlignY = 0;
  private _climbAlignN = 0;

  // Procedural Turn-In-Place foot stepper state (zero GC allocations)
  private readonly _turnFeet = [
    { pinned: false, sx: 0, sy: 0, sz: 0, tx: 0, ty: 0, tz: 0, cx: 0, cy: 0, cz: 0, swingT: 1, swingDur: 0.17 },
    { pinned: false, sx: 0, sy: 0, sz: 0, tx: 0, ty: 0, tz: 0, cx: 0, cy: 0, cz: 0, swingT: 1, swingDur: 0.17 }
  ];
  private _turnIkWeight = 0;
  private _turnLastStepIdx = 1;

  /** Latest active IK control points (hands & feet) for optional 3D debug gizmos (zero GC allocations). */
  readonly debugIkTargets: {
    leftHand: DebugIkPoint;
    rightHand: DebugIkPoint;
    leftFoot: DebugIkPoint;
    rightFoot: DebugIkPoint;
  } = {
    leftHand: { x: 0, y: 0, z: 0, active: false },
    rightHand: { x: 0, y: 0, z: 0, active: false },
    leftFoot: { x: 0, y: 0, z: 0, active: false },
    rightFoot: { x: 0, y: 0, z: 0, active: false }
  };

  constructor(rig: HumanoidRig) {
    this.bindRig(rig);
  }

  /** Currently bound HumanoidRig (for height & proportion queries). */
  get rig(): HumanoidRig {
    return this._rig;
  }

  /** Binds (or rebinds at runtime) this IK solver to any normalized HumanoidRig. */
  bindRig(rig: HumanoidRig): void {
    this._rig = rig;
    this._ankleHeight = rig.proportions.ankleHeight;
    this._legs = [];
    this._arms = [];
    this._spineChain = [];
    this._neckChain = [];
    this._pelvisOffsetY = 0;

    const getModel = (name: string) => rig.resolveBoneModel(name);

    const legSpecs: Array<{ name: 'left' | 'right'; up: string; leg: string; foot: string }> = [
      { name: 'left', up: 'leftUpperLeg', leg: 'leftLowerLeg', foot: 'leftFoot' },
      { name: 'right', up: 'rightUpperLeg', leg: 'rightLowerLeg', foot: 'rightFoot' }
    ];
    for (const s of legSpecs) {
      const upLeg = getModel(s.up);
      const leg = getModel(s.leg);
      const foot = getModel(s.foot);
      if (upLeg && leg && foot) {
        this._legs.push({
          name: s.name,
          upLeg,
          leg,
          foot,
          locked: false,
          lockWeight: 0,
          lockPos: [0, this._ankleHeight, 0],
          smoothTerrainDeltaY: 0
        });
      }
    }

    for (const name of ['spine', 'spine1', 'spine2']) {
      const m = getModel(name);
      if (m) this._spineChain.push(m);
    }
    for (const name of ['neck', 'head']) {
      const m = getModel(name);
      if (m) this._neckChain.push(m);
    }

    const armSpecs: Array<{
      name: 'left' | 'right';
      shoulder: string;
      arm: string;
      foreArm: string;
      hand: string;
    }> = [
      { name: 'left', shoulder: 'leftShoulder', arm: 'leftUpperArm', foreArm: 'leftLowerArm', hand: 'leftHand' },
      { name: 'right', shoulder: 'rightShoulder', arm: 'rightUpperArm', foreArm: 'rightLowerArm', hand: 'rightHand' }
    ];
    for (const s of armSpecs) {
      const shoulder = getModel(s.shoulder);
      const arm = getModel(s.arm);
      const foreArm = getModel(s.foreArm);
      const hand = getModel(s.hand);
      if (arm && foreArm && hand) {
        this._arms.push({ name: s.name, shoulder, arm, foreArm, hand });
      }
    }
  }

  /**
   * Computes real-time world-space Y heights of both feet and both hands using the current
   * skeleton local matrices (zero GC allocations). Used for accurate foot-or-hand touchdown detection.
   */
  getLimbWorldHeights(): { minFootY: number; minHandY: number } {
    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);

    let minFootY = Infinity;
    for (const leg of this._legs) {
      mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, leg.upLeg.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, leg.leg.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, leg.foot.localMatrix);
      const fy = TMP_MAT_FOOT[13]!;
      if (fy < minFootY) minFootY = fy;
    }

    TMP_MAT_CHAIN.set(TMP_MAT_HIPS);
    for (const m of this._spineChain) {
      mat4.multiply(TMP_MAT_CHAIN_NEXT, TMP_MAT_CHAIN, m.localMatrix);
      TMP_MAT_CHAIN.set(TMP_MAT_CHAIN_NEXT);
    }

    let minHandY = Infinity;
    for (const arm of this._arms) {
      if (arm.shoulder) {
        mat4.multiply(TMP_MAT_SHOULDER, TMP_MAT_CHAIN, arm.shoulder.localMatrix);
      } else {
        TMP_MAT_SHOULDER.set(TMP_MAT_CHAIN);
      }
      mat4.multiply(TMP_MAT_UP, TMP_MAT_SHOULDER, arm.arm.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, arm.foreArm.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, arm.hand.localMatrix);
      const hy = TMP_MAT_FOOT[13]!;
      if (hy < minHandY) minHandY = hy;
    }

    return { minFootY, minHandY };
  }

  /**
   * Samples current world-space transforms of key body segments (hips, chest, head, hands, feet)
   * for optional 3D collider debug gizmos (zero GC allocations; only call when gizmos are enabled).
   */
  sampleBodyJoints(out: DebugBodySample): void {
    const write = (dst: DebugBodyJoint, mat: Parameters<typeof mat4.getTranslation>[1]) => {
      mat4.getTranslation(TMP_FOOT_POS, mat);
      mat4.getRotation(TMP_Q_OUT, mat);
      quat.normalize(TMP_Q_OUT, TMP_Q_OUT);
      dst.pos[0] = TMP_FOOT_POS[0]!;
      dst.pos[1] = TMP_FOOT_POS[1]!;
      dst.pos[2] = TMP_FOOT_POS[2]!;
      dst.rot[0] = TMP_Q_OUT[0]!;
      dst.rot[1] = TMP_Q_OUT[1]!;
      dst.rot[2] = TMP_Q_OUT[2]!;
      dst.rot[3] = TMP_Q_OUT[3]!;
    };

    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);
    write(out.hips, TMP_MAT_HIPS);

    for (const leg of this._legs) {
      mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, leg.upLeg.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, leg.leg.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, leg.foot.localMatrix);
      write(leg.name === 'left' ? out.leftFoot : out.rightFoot, TMP_MAT_FOOT);
    }

    TMP_MAT_CHAIN.set(TMP_MAT_HIPS);
    for (const m of this._spineChain) {
      mat4.multiply(TMP_MAT_CHAIN_NEXT, TMP_MAT_CHAIN, m.localMatrix);
      TMP_MAT_CHAIN.set(TMP_MAT_CHAIN_NEXT);
    }
    write(out.chest, TMP_MAT_CHAIN);

    TMP_MAT_UP.set(TMP_MAT_CHAIN);
    for (const m of this._neckChain) {
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, m.localMatrix);
      TMP_MAT_UP.set(TMP_MAT_KNEE);
    }
    write(out.head, TMP_MAT_UP);

    for (const arm of this._arms) {
      if (arm.shoulder) {
        mat4.multiply(TMP_MAT_SHOULDER, TMP_MAT_CHAIN, arm.shoulder.localMatrix);
      } else {
        TMP_MAT_SHOULDER.set(TMP_MAT_CHAIN);
      }
      mat4.multiply(TMP_MAT_UP, TMP_MAT_SHOULDER, arm.arm.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, arm.foreArm.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, arm.hand.localMatrix);
      write(arm.name === 'left' ? out.leftHand : out.rightHand, TMP_MAT_FOOT);
    }
  }

  resetLocks(): void {
    for (const leg of this._legs) {
      leg.locked = false;
      leg.lockWeight = 0;
      leg.smoothTerrainDeltaY = 0;
    }
    this._pelvisOffsetY = 0;
    this._climbAlignY = 0;
    this._climbAlignN = 0;
    this.resetTurnInPlace();
  }

  /** True while procedural Turn-In-Place foot-stepping IK is active or settling back to idle. */
  get isTurnInPlaceActive(): boolean {
    return this._turnIkWeight > 0.01;
  }

  resetTurnInPlace(): void {
    this._turnIkWeight = 0;
    for (const tf of this._turnFeet) {
      tf.pinned = false;
      tf.swingT = 1;
    }
  }

  /**
   * Pure Procedural Foot-IK Turn-In-Place on top of Standing Idle (zero GC allocations).
   *
   * Pins both feet to their real world floor positions while the hips rotate underneath the aimed torso,
   * then steps left/right feet alternately in crisp low arcs (7.5cm lift) to catch up to the rotated stance!
   */
  solveTurnInPlace(
    dt: number,
    active: boolean,
    turnDir: number,
    getGroundHeight: (x: number, z: number) => number
  ): void {
    if (!this.enabled || this._legs.length < 2) {
      this.resetTurnInPlace();
      return;
    }

    this.debugIkTargets.leftHand.active = false;
    this.debugIkTargets.rightHand.active = false;
    this.debugIkTargets.leftFoot.active = false;
    this.debugIkTargets.rightFoot.active = false;

    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);

    const fwdX = this._rig.rootModel.localMatrix[8]!;
    const fwdY = this._rig.rootModel.localMatrix[9]!;
    const fwdZ = this._rig.rootModel.localMatrix[10]!;

    // 1. Sample current rotated Standing Idle ankle world positions for both legs
    const animX: [number, number] = [0, 0];
    const animY: [number, number] = [0, 0];
    const animZ: [number, number] = [0, 0];
    for (let i = 0; i < 2; i++) {
      const chain = this._legs[i]!;
      mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, chain.upLeg.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, chain.leg.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, chain.foot.localMatrix);
      animX[i] = TMP_MAT_FOOT[12]!;
      animZ[i] = TMP_MAT_FOOT[14]!;
      animY[i] = getGroundHeight(animX[i]!, animZ[i]!) + this._ankleHeight;
    }

    // 2. Pin feet on entry
    if (active) {
      this._turnIkWeight = moveTowards(this._turnIkWeight, 1.0, 14.0 * dt);
      for (let i = 0; i < 2; i++) {
        const tf = this._turnFeet[i]!;
        if (!tf.pinned) {
          tf.pinned = true;
          tf.sx = tf.tx = tf.cx = animX[i]!;
          tf.sy = tf.ty = tf.cy = animY[i]!;
          tf.sz = tf.tz = tf.cz = animZ[i]!;
          tf.swingT = 1;
        }
      }
    }

    const anySwinging = this._turnFeet[0]!.swingT < 1 || this._turnFeet[1]!.swingT < 1;

    // 3. Trigger alternating crisp pivot steps when a pinned foot lags behind its rotated idle stance
    if (!anySwinging && this._turnFeet[0]!.pinned && this._turnFeet[1]!.pinned) {
      const d0 = Math.hypot(animX[0] - this._turnFeet[0]!.cx, animZ[0] - this._turnFeet[0]!.cz);
      const d1 = Math.hypot(animX[1] - this._turnFeet[1]!.cx, animZ[1] - this._turnFeet[1]!.cz);
      const threshold = active ? 0.065 : 0.025;

      let stepIdx = -1;
      if (d0 > threshold && d1 > threshold) {
        // Both feet need to catch up -> strictly alternate left <-> right
        stepIdx = this._turnLastStepIdx === 0 ? 1 : 0;
      } else if (d0 > threshold) {
        stepIdx = 0;
      } else if (d1 > threshold) {
        stepIdx = 1;
      } else if (active && Math.abs(turnDir) > 0 && Math.max(d0, d1) > 0.04) {
        stepIdx = d0 >= d1 ? 0 : 1;
      }

      if (stepIdx >= 0) {
        const tf = this._turnFeet[stepIdx]!;
        tf.sx = tf.cx;
        tf.sy = tf.cy;
        tf.sz = tf.cz;
        tf.tx = animX[stepIdx]!;
        tf.ty = animY[stepIdx]!;
        tf.tz = animZ[stepIdx]!;
        tf.swingT = 0;
        tf.swingDur = active ? 0.165 : 0.145;
        this._turnLastStepIdx = stepIdx;
      } else if (!active) {
        // Both feet settled cleanly into final rotated stance -> fade IK smoothly out
        this._turnIkWeight = moveTowards(this._turnIkWeight, 0.0, 8.0 * dt);
        if (this._turnIkWeight <= 0.01) {
          this.resetTurnInPlace();
          return;
        }
      }
    }

    // 4. Advance active foot step arc and solve Two-Bone Leg IK for both legs
    const w = this._turnIkWeight;
    for (let i = 0; i < 2; i++) {
      const chain = this._legs[i]!;
      const tf = this._turnFeet[i]!;
      if (tf.swingT < 1) {
        // Track moving target smoothly while foot is mid-air so fast spins land right on the rotated slot
        tf.tx = animX[i]!;
        tf.ty = animY[i]!;
        tf.tz = animZ[i]!;
        tf.swingT = Math.min(1, tf.swingT + dt / Math.max(0.06, tf.swingDur));
        const s = smoothstep(0, 1, tf.swingT);
        const lift = Math.sin(s * Math.PI) * 0.075;
        tf.cx = tf.sx + (tf.tx - tf.sx) * s;
        tf.cy = tf.sy + (tf.ty - tf.sy) * s + lift;
        tf.cz = tf.sz + (tf.tz - tf.sz) * s;
      } else {
        // Planted foot stays rock-solid on the floor surface
        tf.cy = getGroundHeight(tf.cx, tf.cz) + this._ankleHeight;
      }

      const tgtX = animX[i]! + (tf.cx - animX[i]!) * w;
      const tgtY = animY[i]! + (tf.cy - animY[i]!) * w;
      const tgtZ = animZ[i]! + (tf.cz - animZ[i]!) * w;

      const dbgFoot = chain.name === 'left' ? this.debugIkTargets.leftFoot : this.debugIkTargets.rightFoot;
      dbgFoot.x = tgtX;
      dbgFoot.y = tgtY;
      dbgFoot.z = tgtZ;
      dbgFoot.active = true;

      this.solveTwoBoneJoints(
        TMP_MAT_HIPS,
        chain.upLeg,
        chain.leg,
        chain.foot,
        tgtX,
        tgtY,
        tgtZ,
        fwdX,
        fwdY,
        fwdZ,
        1.0,
        1.15,
        1.65
      );
    }
  }

  /**
   * Rig-agnostic, skeleton-driven surface alignment for climbing & ledge hanging (zero GC allocations).
   *
   * Instead of relying on hardcoded character offsets (which break on rigs with different arm/leg/head
   * proportions), measures the ACTUAL posed world positions of hands, knees, hips, chest, and head:
   * - Shifts root vertically so wrists lock directly to `targetHandY` (ledge topY).
   * - Shifts root along the outward wall normal so no knee, chest, hips, or head ever clips into the wall,
   *   while pulling in comfortably on ledges so arms stay within natural reach.
   */
  alignRootToClimbSurface(align: ClimbSurfaceAlignment, dt: number): void {
    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);

    const px = align.planeX;
    const pz = align.planeZ;
    const nx = align.nx;
    const nz = align.nz;

    const distToPlane = (m: Parameters<typeof mat4.getTranslation>[1]) =>
      (m[12]! - px) * nx + (m[14]! - pz) * nz;

    // 1. Track closest body surface to the wall plane (joint distance minus anatomical skin radius)
    let minBodyD = distToPlane(TMP_MAT_HIPS) - 0.075; // pelvis front radius

    for (const leg of this._legs) {
      mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, leg.upLeg.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, leg.leg.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, leg.foot.localMatrix);

      const kneeD = distToPlane(TMP_MAT_KNEE) - 0.045; // kneecap radius
      if (kneeD < minBodyD) minBodyD = kneeD;

      // Check both ankle and actual 3D toe tip (projected along foot's +Y bone axis) so feet never clip the wall
      const ankleD = distToPlane(TMP_MAT_FOOT) - 0.04;
      if (ankleD < minBodyD) minBodyD = ankleD;

      const fyX = TMP_MAT_FOOT[4]!;
      const fyY = TMP_MAT_FOOT[5]!;
      const fyZ = TMP_MAT_FOOT[6]!;
      const fyLen = Math.hypot(fyX, fyY, fyZ) || 1;
      const toeX = TMP_MAT_FOOT[12]! + (fyX / fyLen) * 0.13;
      const toeZ = TMP_MAT_FOOT[14]! + (fyZ / fyLen) * 0.13;
      const toeD = (toeX - px) * nx + (toeZ - pz) * nz - 0.025;
      if (toeD < minBodyD) minBodyD = toeD;
    }

    TMP_MAT_CHAIN.set(TMP_MAT_HIPS);
    for (const m of this._spineChain) {
      mat4.multiply(TMP_MAT_CHAIN_NEXT, TMP_MAT_CHAIN, m.localMatrix);
      TMP_MAT_CHAIN.set(TMP_MAT_CHAIN_NEXT);
    }
    const chestD = distToPlane(TMP_MAT_CHAIN) - 0.095; // chest front radius
    if (chestD < minBodyD) minBodyD = chestD;

    TMP_MAT_UP.set(TMP_MAT_CHAIN);
    for (const m of this._neckChain) {
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, m.localMatrix);
      TMP_MAT_UP.set(TMP_MAT_KNEE);
    }
    const headD = distToPlane(TMP_MAT_UP) - 0.1; // face/head front radius
    if (headD < minBodyD) minBodyD = headD;

    // 2. Measure actual posed wrists (highest/gripping hand Y so shimmying never lifts the body, plus wall distance)
    let maxHandY = -Infinity;
    let handDSum = 0;
    let handCount = 0;
    for (const arm of this._arms) {
      if (arm.shoulder) {
        mat4.multiply(TMP_MAT_SHOULDER, TMP_MAT_CHAIN, arm.shoulder.localMatrix);
      } else {
        TMP_MAT_SHOULDER.set(TMP_MAT_CHAIN);
      }
      mat4.multiply(TMP_MAT_UP, TMP_MAT_SHOULDER, arm.arm.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, arm.foreArm.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, arm.hand.localMatrix);
      const hy = TMP_MAT_FOOT[13]!;
      if (hy > maxHandY) maxHandY = hy;
      handDSum += distToPlane(TMP_MAT_FOOT);
      handCount++;
    }

    // 3. Compute desired vertical shift (anchored on gripping/highest wrist) & normal shift (clearance + reach)
    let targetShiftY = 0;
    if (align.targetHandY !== undefined && handCount > 0) {
      targetShiftY = clamp(align.targetHandY - maxHandY, -0.55, 0.55);
    }

    let targetShiftN = 0;
    if (minBodyD < align.minClearance) {
      // Push outward along wall normal so no knee/chest/head clips into the wall
      targetShiftN = clamp(align.minClearance - minBodyD, 0, 0.55);
    } else if (align.pullTowardWall && handCount > 0) {
      // Pull inward up to available skin clearance so hands sit snugly over the ledge edge
      const avgHandD = handDSum / handCount;
      const desiredPull = Math.max(0, avgHandD - 0.01);
      const maxSafePull = Math.max(0, minBodyD - align.minClearance);
      targetShiftN = -clamp(Math.min(desiredPull, maxSafePull), 0, 0.45);
    }

    // Smooth rapidly so clip transitions never pop while locking tight within ~2-3 frames
    const aY = expAlpha(28, dt);
    const aN = expAlpha(24, dt);
    this._climbAlignY += (targetShiftY - this._climbAlignY) * aY;
    this._climbAlignN += (targetShiftN - this._climbAlignN) * aN;

    if (Math.abs(this._climbAlignY) > 1e-4 || Math.abs(this._climbAlignN) > 1e-4) {
      const rx = this._rig.rootModel.localMatrix[12]!;
      const ry = this._rig.rootModel.localMatrix[13]!;
      const rz = this._rig.rootModel.localMatrix[14]!;
      this._rig.rootModel.setPosition(
        rx + nx * this._climbAlignN,
        ry + this._climbAlignY,
        rz + nz * this._climbAlignN
      );
    }
  }

  solve(
    dt: number,
    leftContact: boolean,
    rightContact: boolean,
    getGroundHeight: (x: number, z: number) => number = () => 0,
    rootY = 0,
    enableTerrainAdapt = false
  ): void {
    if (!this.enabled) {
      this.resetLocks();
      this.debugIkTargets.leftHand.active = false;
      this.debugIkTargets.rightHand.active = false;
      this.debugIkTargets.leftFoot.active = false;
      this.debugIkTargets.rightFoot.active = false;
      return;
    }

    this.debugIkTargets.leftHand.active = false;
    this.debugIkTargets.rightHand.active = false;
    this.debugIkTargets.leftFoot.active = false;
    this.debugIkTargets.rightFoot.active = false;

    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);

    // 1. Pelvis height adaptation for stairs & slopes:
    //    Drop the root smoothly toward the lowest foot's ground surface so the lower leg never stretches,
    //    while the upper leg's two-bone IK bends cleanly onto the higher step/slope!
    let targetPelvisOffset = 0;
    if (enableTerrainAdapt && this._legs.length > 0) {
      let minDelta = 0;
      for (const chain of this._legs) {
        mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, chain.upLeg.localMatrix);
        mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, chain.leg.localMatrix);
        mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, chain.foot.localMatrix);
        mat4.getTranslation(TMP_FOOT_POS, TMP_MAT_FOOT);
        const footGround = getGroundHeight(TMP_FOOT_POS[0]!, TMP_FOOT_POS[2]!);
        const delta = footGround - rootY;
        if (delta < minDelta) minDelta = delta;
      }
      targetPelvisOffset = clamp(minDelta, -0.34, 0);
    }
    this._pelvisOffsetY += (targetPelvisOffset - this._pelvisOffsetY) * expAlpha(14, dt);

    if (Math.abs(this._pelvisOffsetY) > 0.002) {
      const rx = this._rig.rootModel.localMatrix[12]!;
      const rz = this._rig.rootModel.localMatrix[14]!;
      this._rig.rootModel.setPosition(rx, rootY + this._pelvisOffsetY, rz);
      this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);
    }

    // Character anatomical forward (+Z column of rootMatrix) for guaranteed forward knee bend
    const fwdX = this._rig.rootModel.localMatrix[8]!;
    const fwdY = this._rig.rootModel.localMatrix[9]!;
    const fwdZ = this._rig.rootModel.localMatrix[10]!;

    for (const chain of this._legs) {
      const inContact = chain.name === 'left' ? leftContact : rightContact;

      mat4.multiply(TMP_MAT_UP, TMP_MAT_HIPS, chain.upLeg.localMatrix);
      mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, chain.leg.localMatrix);
      mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, chain.foot.localMatrix);

      mat4.getTranslation(TMP_HIP_POS, TMP_MAT_UP);
      mat4.getTranslation(TMP_KNEE_POS, TMP_MAT_KNEE);
      mat4.getTranslation(TMP_FOOT_POS, TMP_MAT_FOOT);

      const fx = TMP_FOOT_POS[0]!;
      const fy = TMP_FOOT_POS[1]!;
      const fz = TMP_FOOT_POS[2]!;
      const rawGround = getGroundHeight(fx, fz);
      const groundY = rawGround + this._ankleHeight;

      if (inContact && fy < groundY + 0.18) {
        if (!chain.locked) {
          chain.locked = true;
          chain.lockPos[0] = fx;
          chain.lockPos[1] = groundY;
          chain.lockPos[2] = fz;
        } else {
          chain.lockPos[1] = getGroundHeight(chain.lockPos[0], chain.lockPos[2]) + this._ankleHeight;
          // Limit max lock offset from animated foot to 18cm so leg never over-stretches
          const distFromAnim = Math.hypot(fx - chain.lockPos[0], fz - chain.lockPos[2]);
          if (distFromAnim > 0.18) {
            const pull = (distFromAnim - 0.18) / distFromAnim;
            chain.lockPos[0] += (fx - chain.lockPos[0]) * pull;
            chain.lockPos[2] += (fz - chain.lockPos[2]) * pull;
          }
        }
        chain.lockWeight = moveTowards(chain.lockWeight, 1.0, 12.0 * dt);
      } else {
        chain.locked = false;
        chain.lockWeight = moveTowards(chain.lockWeight, 0.0, 12.0 * dt);
      }

      const w = chain.lockWeight;
      const desiredDeltaY = enableTerrainAdapt ? rawGround - (rootY + this._pelvisOffsetY) : 0;
      chain.smoothTerrainDeltaY += (desiredDeltaY - chain.smoothTerrainDeltaY) * expAlpha(18, dt);

      const unevenTerrain =
        enableTerrainAdapt &&
        (Math.abs(chain.smoothTerrainDeltaY) > 0.01 || Math.abs(this._pelvisOffsetY) > 0.01);

      if (w < 0.02 && !unevenTerrain) {
        continue;
      }

      const tgtX = w >= 0.02 ? fx + (chain.lockPos[0] - fx) * w : fx;
      const tgtZ = w >= 0.02 ? fz + (chain.lockPos[2] - fz) * w : fz;
      const surfaceY = getGroundHeight(tgtX, tgtZ);
      const minY = surfaceY + this._ankleHeight;

      // Shift the animated foot vertically by the smoothed terrain height difference
      // so feet plant cleanly ON TOP of every stair step and ramp surface!
      const terrainY = fy + chain.smoothTerrainDeltaY;
      const baseTgtY = unevenTerrain ? terrainY : fy;
      const tgtY = Math.max(minY, baseTgtY + (chain.lockPos[1] - baseTgtY) * w);

      const dbgFoot = chain.name === 'left' ? this.debugIkTargets.leftFoot : this.debugIkTargets.rightFoot;
      dbgFoot.x = tgtX;
      dbgFoot.y = tgtY;
      dbgFoot.z = tgtZ;
      dbgFoot.active = true;

      if (Math.hypot(tgtX - fx, tgtY - fy, tgtZ - fz) < 0.003) {
        continue;
      }

      // Allow full anatomical knee/hip bend on stairs & slopes (up to ~72 deg hip / ~106 deg knee),
      // while keeping tighter limits on flat ground foot-locking.
      const maxHip = unevenTerrain ? 1.25 : 0.45;
      const maxKnee = unevenTerrain ? 1.85 : 0.55;
      this.solveTwoBoneJoints(
        TMP_MAT_HIPS,
        chain.upLeg,
        chain.leg,
        chain.foot,
        tgtX,
        tgtY,
        tgtZ,
        fwdX,
        fwdY,
        fwdZ,
        1.0,
        maxHip,
        maxKnee
      );
    }
  }

  /**
   * Full-body 4-limb Two-Bone IK solver for procedural climbing (ladders, rock walls, ledges & mantles).
   * Anchors hands and feet directly to real 3D geometry points with anatomical knee/elbow pole vectors
   * and optional subtle spine twist toward the reaching hand (zero GC allocations).
   */
  solveClimbLimbs(targets: ClimbIkTargets): void {
    const copyDbg = (dst: DebugIkPoint, src: LimbIkTarget) => {
      dst.x = src.x;
      dst.y = src.y;
      dst.z = src.z;
      dst.active = this.enabled && src.weight >= 0.02;
    };
    copyDbg(this.debugIkTargets.leftHand, targets.leftHand);
    copyDbg(this.debugIkTargets.rightHand, targets.rightHand);
    copyDbg(this.debugIkTargets.leftFoot, targets.leftFoot);
    copyDbg(this.debugIkTargets.rightFoot, targets.rightFoot);

    if (!this.enabled) return;

    this._rig.computeHipsWorldMatrix(TMP_MAT_HIPS);

    const wallNx = targets.wallNormalX;
    const wallNz = targets.wallNormalZ;
    // Facing into the wall = -normal; right-hand tangent = fwd x up = (+wallNz, 0, -wallNx)
    const fwdX = -wallNx;
    const fwdZ = -wallNz;
    const rightX = wallNz;
    const rightZ = -wallNx;

    // 1. Legs: knees bend forward & outward (higher kneeFlare on rock wall keeps knees completely clear of wall)
    const flare = clamp(targets.kneeFlare, 0.2, 0.85);
    const kneeFwd = Math.sqrt(Math.max(0.05, 1 - flare * flare));
    for (const chain of this._legs) {
      const tgt = chain.name === 'left' ? targets.leftFoot : targets.rightFoot;
      if (tgt.weight < 0.01) continue;
      const side = chain.name === 'left' ? -1 : 1;
      const poleX = fwdX * kneeFwd + side * rightX * flare;
      const poleY = -0.18;
      const poleZ = fwdZ * kneeFwd + side * rightZ * flare;
      this.solveTwoBoneJoints(
        TMP_MAT_HIPS,
        chain.upLeg,
        chain.leg,
        chain.foot,
        tgt.x,
        tgt.y,
        tgt.z,
        poleX,
        poleY,
        poleZ,
        tgt.weight,
        2.1,
        2.3
      );
    }

    // 2. Walk Spine -> Spine1 -> Spine2 (applying organic torso turbulence: twist + pull roll + tension pitch)
    TMP_MAT_CHAIN.set(TMP_MAT_HIPS);
    const twist = clamp(targets.spineTwist, -0.32, 0.32);
    const roll = clamp(targets.spineRoll, -0.22, 0.22);
    const pitch = clamp(targets.spinePitch, -0.18, 0.18);
    const hasTorsoMotion =
      Math.abs(twist) > 0.002 || Math.abs(roll) > 0.002 || Math.abs(pitch) > 0.002;

    for (let i = 0; i < this._spineChain.length; i++) {
      const m = this._spineChain[i]!;
      if (hasTorsoMotion && (i === 0 || i === 1)) {
        // Distribute 45% to Spine and 55% to Spine1 for smooth S-curve body tension
        const frac = i === 0 ? 0.45 : 0.55;
        const halfY = twist * frac * 0.5;
        const halfR = roll * frac * 0.5;
        const halfP = pitch * frac * 0.5;

        // Build combined world-space delta quaternion: qYaw * qRoll(around fwd) * qPitch(around right)
        // Small-angle exact axis-angle composition using temp quats
        TMP_Q_DELTA_WORLD[0] = 0;
        TMP_Q_DELTA_WORLD[1] = Math.sin(halfY);
        TMP_Q_DELTA_WORLD[2] = 0;
        TMP_Q_DELTA_WORLD[3] = Math.cos(halfY);

        if (Math.abs(halfR) > 1e-4) {
          const sr = Math.sin(halfR);
          TMP_Q_DELTA_LOCAL[0] = fwdX * sr;
          TMP_Q_DELTA_LOCAL[1] = 0;
          TMP_Q_DELTA_LOCAL[2] = fwdZ * sr;
          TMP_Q_DELTA_LOCAL[3] = Math.cos(halfR);
          quat.multiply(TMP_Q_DELTA_WORLD, TMP_Q_DELTA_WORLD, TMP_Q_DELTA_LOCAL);
        }
        if (Math.abs(halfP) > 1e-4) {
          const sp = Math.sin(halfP);
          TMP_Q_DELTA_LOCAL[0] = rightX * sp;
          TMP_Q_DELTA_LOCAL[1] = 0;
          TMP_Q_DELTA_LOCAL[2] = rightZ * sp;
          TMP_Q_DELTA_LOCAL[3] = Math.cos(halfP);
          quat.multiply(TMP_Q_DELTA_WORLD, TMP_Q_DELTA_WORLD, TMP_Q_DELTA_LOCAL);
        }

        mat4.getRotation(TMP_Q_PARENT_WORLD, TMP_MAT_CHAIN);
        quat.normalize(TMP_Q_PARENT_WORLD, TMP_Q_PARENT_WORLD);
        quat.invert(TMP_Q_PARENT_INV, TMP_Q_PARENT_WORLD);
        mat4.getRotation(TMP_Q_UP_LOCAL, m.localMatrix);
        quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_INV, TMP_Q_DELTA_WORLD);
        quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_WORLD);
        quat.multiply(TMP_Q_OUT, TMP_Q_DELTA_LOCAL, TMP_Q_UP_LOCAL);
        quat.normalize(TMP_Q_OUT, TMP_Q_OUT);
        m.setRotation(TMP_Q_OUT[0]!, TMP_Q_OUT[1]!, TMP_Q_OUT[2]!, TMP_Q_OUT[3]!);
      }
      mat4.multiply(TMP_MAT_CHAIN_NEXT, TMP_MAT_CHAIN, m.localMatrix);
      TMP_MAT_CHAIN.set(TMP_MAT_CHAIN_NEXT);
    }

    // 3. Arms: elbows point downward, away from wall (+normal), and outward (+side) per human kinesiology
    for (const arm of this._arms) {
      const tgt = arm.name === 'left' ? targets.leftHand : targets.rightHand;
      if (tgt.weight < 0.01) continue;
      if (arm.shoulder) {
        mat4.multiply(TMP_MAT_SHOULDER, TMP_MAT_CHAIN, arm.shoulder.localMatrix);
      } else {
        TMP_MAT_SHOULDER.set(TMP_MAT_CHAIN);
      }
      const side = arm.name === 'left' ? -1 : 1;
      const poleX = wallNx * 0.45 + side * rightX * 0.45;
      const poleY = -0.76;
      const poleZ = wallNz * 0.45 + side * rightZ * 0.45;
      this.solveTwoBoneJoints(
        TMP_MAT_SHOULDER,
        arm.arm,
        arm.foreArm,
        arm.hand,
        tgt.x,
        tgt.y,
        tgt.z,
        poleX,
        poleY,
        poleZ,
        tgt.weight,
        2.35,
        2.45
      );
    }
  }

  private solveTwoBoneJoints(
    parentWorldMat: Parameters<typeof mat4.multiply>[1],
    upperJoint: Model3DComponent,
    midJoint: Model3DComponent,
    endJoint: Model3DComponent,
    rawTgtX: number,
    rawTgtY: number,
    rawTgtZ: number,
    poleDirX: number,
    poleDirY: number,
    poleDirZ: number,
    weight: number,
    maxUpperAngle: number,
    maxMidAngle: number
  ): void {
    mat4.multiply(TMP_MAT_UP, parentWorldMat, upperJoint.localMatrix);
    mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, midJoint.localMatrix);
    mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, endJoint.localMatrix);

    mat4.getTranslation(TMP_HIP_POS, TMP_MAT_UP);
    mat4.getTranslation(TMP_KNEE_POS, TMP_MAT_KNEE);
    mat4.getTranslation(TMP_FOOT_POS, TMP_MAT_FOOT);

    const hx = TMP_HIP_POS[0]!;
    const hy = TMP_HIP_POS[1]!;
    const hz = TMP_HIP_POS[2]!;

    const kx = TMP_KNEE_POS[0]!;
    const ky = TMP_KNEE_POS[1]!;
    const kz = TMP_KNEE_POS[2]!;

    const fx = TMP_FOOT_POS[0]!;
    const fy = TMP_FOOT_POS[1]!;
    const fz = TMP_FOOT_POS[2]!;

    const w = clamp(weight, 0, 1);
    const tgtX = w >= 0.999 ? rawTgtX : fx + (rawTgtX - fx) * w;
    const tgtY = w >= 0.999 ? rawTgtY : fy + (rawTgtY - fy) * w;
    const tgtZ = w >= 0.999 ? rawTgtZ : fz + (rawTgtZ - fz) * w;

    const upperX = kx - hx;
    const upperY = ky - hy;
    const upperZ = kz - hz;
    const lenA = Math.hypot(upperX, upperY, upperZ);

    const lowerX = fx - kx;
    const lowerY = fy - ky;
    const lowerZ = fz - kz;
    const lenB = Math.hypot(lowerX, lowerY, lowerZ);

    if (lenA < 1e-4 || lenB < 1e-4) return;

    const toTgtX = tgtX - hx;
    const toTgtY = tgtY - hy;
    const toTgtZ = tgtZ - hz;
    const rawDist = Math.hypot(toTgtX, toTgtY, toTgtZ);
    const maxReach = (lenA + lenB) * 0.985;
    const minReach = Math.abs(lenA - lenB) + 0.06;
    const dist = clamp(rawDist, minReach, maxReach);
    const invRaw = 1 / (rawDist || 1);
    const dirX = toTgtX * invRaw;
    const dirY = toTgtY * invRaw;
    const dirZ = toTgtZ * invRaw;

    // Orthogonalize pole hint against upper->target direction
    const proj = poleDirX * dirX + poleDirY * dirY + poleDirZ * dirZ;
    let poleX = poleDirX - proj * dirX;
    let poleY = poleDirY - proj * dirY;
    let poleZ = poleDirZ - proj * dirZ;
    const poleLen = Math.hypot(poleX, poleY, poleZ);
    if (poleLen < 1e-4) return;
    poleX /= poleLen;
    poleY /= poleLen;
    poleZ /= poleLen;

    const cosAngleA = clamp((lenA * lenA + dist * dist - lenB * lenB) / (2 * lenA * dist), -1, 1);
    const sinAngleA = Math.sqrt(Math.max(0, 1 - cosAngleA * cosAngleA));

    const newKx = hx + (dirX * cosAngleA + poleX * sinAngleA) * lenA;
    const newKy = hy + (dirY * cosAngleA + poleY * sinAngleA) * lenA;
    const newKz = hz + (dirZ * cosAngleA + poleZ * sinAngleA) * lenA;

    const newFx = hx + dirX * dist;
    const newFy = hy + dirY * dist;
    const newFz = hz + dirZ * dist;

    // 1. Rotate upper joint toward solved mid position
    const invLenA = 1 / lenA;
    quatFromToClamped(
      TMP_Q_DELTA_WORLD,
      upperX * invLenA,
      upperY * invLenA,
      upperZ * invLenA,
      (newKx - hx) * invLenA,
      (newKy - hy) * invLenA,
      (newKz - hz) * invLenA,
      maxUpperAngle
    );

    mat4.getRotation(TMP_Q_PARENT_WORLD, parentWorldMat);
    quat.normalize(TMP_Q_PARENT_WORLD, TMP_Q_PARENT_WORLD);
    quat.invert(TMP_Q_PARENT_INV, TMP_Q_PARENT_WORLD);
    mat4.getRotation(TMP_Q_UP_LOCAL, upperJoint.localMatrix);

    quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_INV, TMP_Q_DELTA_WORLD);
    quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_WORLD);
    quat.multiply(TMP_Q_OUT, TMP_Q_DELTA_LOCAL, TMP_Q_UP_LOCAL);
    quat.normalize(TMP_Q_OUT, TMP_Q_OUT);
    upperJoint.setRotation(TMP_Q_OUT[0]!, TMP_Q_OUT[1]!, TMP_Q_OUT[2]!, TMP_Q_OUT[3]!);

    // 2. Recompute mid & end world positions, then rotate mid joint toward newF
    mat4.multiply(TMP_MAT_UP, parentWorldMat, upperJoint.localMatrix);
    mat4.multiply(TMP_MAT_KNEE, TMP_MAT_UP, midJoint.localMatrix);
    mat4.multiply(TMP_MAT_FOOT, TMP_MAT_KNEE, endJoint.localMatrix);

    mat4.getTranslation(TMP_KNEE_POS, TMP_MAT_KNEE);
    mat4.getTranslation(TMP_FOOT_POS, TMP_MAT_FOOT);

    const curLowerX = TMP_FOOT_POS[0]! - TMP_KNEE_POS[0]!;
    const curLowerY = TMP_FOOT_POS[1]! - TMP_KNEE_POS[1]!;
    const curLowerZ = TMP_FOOT_POS[2]! - TMP_KNEE_POS[2]!;
    const curLowerLen = Math.hypot(curLowerX, curLowerY, curLowerZ) || 1;

    const desLowerX = newFx - TMP_KNEE_POS[0]!;
    const desLowerY = newFy - TMP_KNEE_POS[1]!;
    const desLowerZ = newFz - TMP_KNEE_POS[2]!;
    const desLowerLen = Math.hypot(desLowerX, desLowerY, desLowerZ) || 1;

    quatFromToClamped(
      TMP_Q_DELTA_WORLD,
      curLowerX / curLowerLen,
      curLowerY / curLowerLen,
      curLowerZ / curLowerLen,
      desLowerX / desLowerLen,
      desLowerY / desLowerLen,
      desLowerZ / desLowerLen,
      maxMidAngle
    );

    mat4.getRotation(TMP_Q_PARENT_WORLD, TMP_MAT_UP);
    quat.normalize(TMP_Q_PARENT_WORLD, TMP_Q_PARENT_WORLD);
    quat.invert(TMP_Q_PARENT_INV, TMP_Q_PARENT_WORLD);
    mat4.getRotation(TMP_Q_KNEE_LOCAL, midJoint.localMatrix);

    quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_INV, TMP_Q_DELTA_WORLD);
    quat.multiply(TMP_Q_DELTA_LOCAL, TMP_Q_DELTA_LOCAL, TMP_Q_PARENT_WORLD);
    quat.multiply(TMP_Q_OUT, TMP_Q_DELTA_LOCAL, TMP_Q_KNEE_LOCAL);
    quat.normalize(TMP_Q_OUT, TMP_Q_OUT);
    midJoint.setRotation(TMP_Q_OUT[0]!, TMP_Q_OUT[1]!, TMP_Q_OUT[2]!, TMP_Q_OUT[3]!);
  }
}
