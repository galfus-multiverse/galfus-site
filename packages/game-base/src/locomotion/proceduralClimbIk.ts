import type { ClimbIkTargets, LimbIkTarget } from './footIk';
import { clamp, expAlpha, normalizeAngle, smoothstep } from './mathUtils';
import type { ClimbHold, ClimbWallInfo, LadderInfo, LedgeInfo } from './types';

const enum LimbIdx {
  LH = 0,
  RH = 1,
  LF = 2,
  RF = 3
}

const SIBLING: readonly LimbIdx[] = [LimbIdx.RH, LimbIdx.LH, LimbIdx.RF, LimbIdx.LF];
const SAME_SIDE: readonly LimbIdx[] = [LimbIdx.LF, LimbIdx.RF, LimbIdx.LH, LimbIdx.RH];

// Human gait sequences: ascend (hand -> opp foot), descend (foot -> opp hand), lateral (lead side -> follow side)
const SEQ_ASCEND: readonly LimbIdx[] = [LimbIdx.RH, LimbIdx.LF, LimbIdx.LH, LimbIdx.RF];
const SEQ_DESCEND: readonly LimbIdx[] = [LimbIdx.LF, LimbIdx.RH, LimbIdx.RF, LimbIdx.LH];
const SEQ_RIGHT: readonly LimbIdx[] = [LimbIdx.RH, LimbIdx.RF, LimbIdx.LH, LimbIdx.LF];
const SEQ_LEFT: readonly LimbIdx[] = [LimbIdx.LH, LimbIdx.LF, LimbIdx.RH, LimbIdx.RF];

interface LimbState {
  startX: number;
  startY: number;
  startZ: number;
  targetX: number;
  targetY: number;
  targetZ: number;
  curX: number;
  curY: number;
  curZ: number;
  swingT: number;
  swingDur: number;
  arcOut: number;
  arcSide: number;
  weight: number;
  holdIdx: number;
}

const createLimbState = (): LimbState => ({
  startX: 0,
  startY: 0,
  startZ: 0,
  targetX: 0,
  targetY: 0,
  targetZ: 0,
  curX: 0,
  curY: 0,
  curZ: 0,
  swingT: 1,
  swingDur: 0.2,
  arcOut: 0.12,
  arcSide: 0.035,
  weight: 0,
  holdIdx: -1
});

/** Gently underdamped spring step (zeta ~ 0.58-0.65) for organic pelvis weight & micro-bounce. */
function springStep(
  cur: number,
  vel: number,
  target: number,
  stiffness: number,
  damping: number,
  dt: number
): [number, number] {
  const safeDt = Math.min(dt, 0.033);
  const nextVel = vel + ((target - cur) * stiffness - vel * damping) * safeDt;
  return [cur + nextVel * safeDt, nextVel];
}

/**
 * Gait-First Procedural 4-Limb Climbing IK Planner (zero-allocation per frame).
 *
 * Limbs step first in strict human sequence onto real geometry holds/rungs, while the pelvis
 * follows their weighted centroid via a spring with organic sway, thrust, and torso turbulence.
 */
export class ProceduralClimbIk {
  private readonly _limbs: [LimbState, LimbState, LimbState, LimbState] = [
    createLimbState(),
    createLimbState(),
    createLimbState(),
    createLimbState()
  ];

  readonly targets: ClimbIkTargets = {
    leftHand: { x: 0, y: 0, z: 0, weight: 0 },
    rightHand: { x: 0, y: 0, z: 0, weight: 0 },
    leftFoot: { x: 0, y: 0, z: 0, weight: 0 },
    rightFoot: { x: 0, y: 0, z: 0, weight: 0 },
    wallNormalX: 0,
    wallNormalZ: 1,
    spineTwist: 0,
    spineRoll: 0,
    spinePitch: 0,
    kneeFlare: 0.34
  };

  bodyX = 0;
  bodyY = 0;
  bodyZ = 0;
  bodyYaw = 0;
  bodyAlong = 0;

  private _velAlong = 0;
  private _velY = 0;
  private _velInOut = 0;
  private _curInOut = 0;
  private _targetYaw = 0;
  private _mountTimer = 0;
  private _gaitCursor = 0;
  private _lastSwungLimb: LimbIdx = LimbIdx.RF;

  private _smoothTwist = 0;
  private _smoothRoll = 0;
  private _smoothPitch = 0;
  private _impInOut = 0;
  private _impPitch = 0;
  private _impRoll = 0;

  private _dismountStartX = 0;
  private _ledgeInitialized = false;
  private _dismountStartY = 0;
  private _dismountStartZ = 0;
  private _dismountEndX = 0;
  private _dismountEndY = 0;
  private _dismountEndZ = 0;

  reset(): void {
    for (let i = 0; i < 4; i++) {
      const l = this._limbs[i]!;
      l.swingT = 1;
      l.weight = 0;
      l.holdIdx = -1;
    }
    this._velAlong = 0;
    this._velY = 0;
    this._velInOut = 0;
    this._curInOut = 0;
    this._mountTimer = 0;
    this._gaitCursor = 0;
    this._lastSwungLimb = LimbIdx.RF;
    this._smoothTwist = 0;
    this._smoothRoll = 0;
    this._smoothPitch = 0;
    this._impInOut = 0;
    this._impPitch = 0;
    this._impRoll = 0;
    this._ledgeInitialized = false;
    this.targets.leftHand.weight = 0;
    this.targets.rightHand.weight = 0;
    this.targets.leftFoot.weight = 0;
    this.targets.rightFoot.weight = 0;
    this.targets.spineTwist = 0;
    this.targets.spineRoll = 0;
    this.targets.spinePitch = 0;
    this.targets.kneeFlare = 0.34;
  }

  private plantLimb(idx: LimbIdx, x: number, y: number, z: number, holdIdx: number, weight: number): void {
    const l = this._limbs[idx]!;
    l.startX = l.targetX = l.curX = x;
    l.startY = l.targetY = l.curY = y;
    l.startZ = l.targetZ = l.curZ = z;
    l.swingT = 1;
    l.holdIdx = holdIdx;
    l.weight = weight;
  }

  private startSwing(
    idx: LimbIdx,
    tx: number,
    ty: number,
    tz: number,
    holdIdx: number,
    dur: number,
    arcOut = 0.12,
    arcSide = 0.035
  ): void {
    const l = this._limbs[idx]!;
    l.startX = l.curX;
    l.startY = l.curY;
    l.startZ = l.curZ;
    l.targetX = tx;
    l.targetY = ty;
    l.targetZ = tz;
    l.swingT = 0;
    l.swingDur = dur;
    l.arcOut = arcOut;
    l.arcSide = arcSide;
    l.holdIdx = holdIdx;
    this._lastSwungLimb = idx;
  }

  private initMountBody(
    originX: number,
    originZ: number,
    nx: number,
    nz: number,
    along: number,
    curX: number,
    curY: number,
    curZ: number,
    curYaw: number,
    standoff: number
  ): void {
    const rx = curX - originX;
    const rz = curZ - originZ;
    this.bodyAlong = along;
    this._curInOut = clamp(rx * nx + rz * nz - standoff, -0.25, 0.65);
    this.bodyX = curX;
    this.bodyY = curY;
    this.bodyZ = curZ;
    this.bodyYaw = curYaw;
    this._targetYaw = Math.atan2(-nx, -nz);
    this._mountTimer = 0.24;
    this._gaitCursor = 0;
    this._lastSwungLimb = LimbIdx.RF;
  }

  private writeLimb(dst: LimbIkTarget, src: LimbState, weight = src.weight): void {
    dst.x = src.curX;
    dst.y = src.curY;
    dst.z = src.curZ;
    dst.weight = weight;
  }

  private computeCentroidY(isLadder: boolean): number {
    const lfY = this._limbs[LimbIdx.LF].targetY;
    const rfY = this._limbs[LimbIdx.RF].targetY;
    const avgHandY = (this._limbs[LimbIdx.LH].targetY + this._limbs[LimbIdx.RH].targetY) * 0.5;
    const lowFootY = Math.min(lfY, rfY);
    const avgFootY = (lfY + rfY) * 0.5;
    return isLadder
      ? lowFootY * 0.55 + avgFootY * 0.3 + (avgHandY - 1.48) * 0.15 - 0.16
      : lowFootY * 0.52 + avgFootY * 0.28 + (avgHandY - 1.38) * 0.2 - 0.18;
  }

  private stepLimbsAndPelvis(
    dt: number,
    originX: number,
    originZ: number,
    nx: number,
    nz: number,
    baseStandoff: number,
    minY: number,
    maxY: number,
    minAlong: number,
    maxAlong: number,
    forwardDir: number,
    kneeFlare: number,
    turbulenceGain: number,
    isLadder = false
  ): void {
    const tx = nz;
    const tz = -nx;
    const handFade = expAlpha(13, dt);
    const footFade = expAlpha(8, dt);

    if (this._mountTimer > 0) this._mountTimer = Math.max(0, this._mountTimer - dt);

    for (let i = 0; i < 4; i++) {
      const l = this._limbs[i]!;
      const isHand = i < 2;
      l.weight += (1.0 - l.weight) * (isHand ? handFade : footFade);
      if (l.swingT < 1) {
        const prevT = l.swingT;
        l.swingT = Math.min(1, l.swingT + dt / Math.max(0.06, l.swingDur));
        const s = smoothstep(0, 1, l.swingT);
        const arc = Math.sin(s * Math.PI);
        const sideSign = i & 1 ? 1 : -1;
        const liftY = !isHand && isLadder ? arc * 0.085 : 0;
        l.curX = l.startX + (l.targetX - l.startX) * s + nx * (arc * l.arcOut) + tx * (sideSign * arc * l.arcSide);
        l.curY = l.startY + (l.targetY - l.startY) * s + liftY;
        l.curZ = l.startZ + (l.targetZ - l.startZ) * s + nz * (arc * l.arcOut) + tz * (sideSign * arc * l.arcSide);

        if (prevT < 1 && l.swingT >= 1) {
          const strength = (isHand ? 1.0 : 0.9) * turbulenceGain;
          if (forwardDir > 0.1) {
            this._velY += (isHand ? 0.45 : 0.6) * strength;
            this._velInOut -= 0.18 * strength;
            this._impInOut -= 0.036 * strength;
            this._impPitch += 0.085 * strength;
            this._impRoll += sideSign * 0.085 * strength;
          } else if (forwardDir < -0.1) {
            this._velY -= (isHand ? 0.35 : 0.5) * strength;
            this._velInOut += 0.16 * strength;
            this._impInOut += 0.032 * strength;
            this._impPitch -= 0.075 * strength;
            this._impRoll -= sideSign * 0.07 * strength;
          } else {
            this._impRoll += sideSign * 0.055 * strength;
          }
        }
      } else {
        l.curX = l.targetX;
        l.curY = l.targetY;
        l.curZ = l.targetZ;
      }
    }

    const impDecay = Math.exp(-7.5 * dt);
    this._impInOut *= impDecay;
    this._impPitch *= impDecay;
    this._impRoll *= impDecay;

    const lh = this._limbs[LimbIdx.LH];
    const rh = this._limbs[LimbIdx.RH];
    const lf = this._limbs[LimbIdx.LF];
    const rf = this._limbs[LimbIdx.RF];

    const targetY = clamp(this.computeCentroidY(isLadder), minY, maxY);
    let targetAlong = this.bodyAlong;
    if (isLadder) {
      let sway = 0;
      if (rf.swingT < 1) sway -= 0.075 * Math.sin(rf.swingT * Math.PI);
      if (lf.swingT < 1) sway += 0.075 * Math.sin(lf.swingT * Math.PI);
      targetAlong = clamp(sway + clamp((rf.targetY - lf.targetY) * 0.14, -0.05, 0.05), minAlong, maxAlong);
    } else {
      let sumAlong = 0;
      let sumW = 0;
      for (let i = 0; i < 4; i++) {
        const l = this._limbs[i]!;
        const w = l.swingT >= 1 ? 1.0 : 0.45;
        sumAlong += ((l.targetX - originX) * tx + (l.targetZ - originZ) * tz) * w;
        sumW += w;
      }
      targetAlong = clamp(sumW > 0 ? sumAlong / sumW : this.bodyAlong, minAlong, maxAlong);
    }

    const footSwinging = lf.swingT < 1 || rf.swingT < 1 ? 1 : 0;
    const dirInOut = forwardDir > 0.1 ? -0.02 + footSwinging * 0.025 : forwardDir < -0.1 ? 0.028 : 0;
    const targetInOut = clamp(dirInOut * turbulenceGain + this._impInOut, -0.055, 0.06);

    const isMounting = this._mountTimer > 0;
    [this.bodyY, this._velY] = springStep(
      this.bodyY,
      this._velY,
      targetY,
      isLadder ? 108 : 135,
      isMounting ? 21.0 : isLadder ? 12.2 : 16.0,
      dt
    );
    [this.bodyAlong, this._velAlong] = springStep(
      this.bodyAlong,
      this._velAlong,
      targetAlong,
      isLadder ? 95 : 120,
      isLadder ? 12.0 : 15.5,
      dt
    );
    [this._curInOut, this._velInOut] = springStep(this._curInOut, this._velInOut, targetInOut, 115, 13.5, dt);

    this.bodyYaw = normalizeAngle(this.bodyYaw + normalizeAngle(this._targetYaw - this.bodyYaw) * expAlpha(13, dt));
    const standoff = baseStandoff + this._curInOut;
    this.bodyX = originX + tx * this.bodyAlong + nx * standoff;
    this.bodyZ = originZ + tz * this.bodyAlong + nz * standoff;

    const handDiffY = clamp(rh.curY - lh.curY, -0.45, 0.45);
    const footDiffY = clamp(rf.curY - lf.curY, -0.4, 0.4);
    this._smoothTwist += ((handDiffY * 0.46 - footDiffY * 0.22) * turbulenceGain - this._smoothTwist) * expAlpha(11, dt);

    const swayRoll = isLadder ? -this.bodyAlong * 1.45 : ((lh.curX + rh.curX) * 0.5 - originX) * tx * 0.65;
    this._smoothRoll += (clamp(swayRoll * turbulenceGain + this._impRoll, -0.22, 0.22) - this._smoothRoll) * expAlpha(10, dt);

    const dirPitch = forwardDir > 0.1 ? 0.065 : forwardDir < -0.1 ? -0.06 : 0;
    this._smoothPitch += (clamp(dirPitch * turbulenceGain + this._impPitch, -0.17, 0.17) - this._smoothPitch) * expAlpha(10, dt);

    this.writeLimb(this.targets.leftHand, lh);
    this.writeLimb(this.targets.rightHand, rh);
    this.writeLimb(this.targets.leftFoot, lf);
    this.writeLimb(this.targets.rightFoot, rf);
    this.targets.wallNormalX = nx;
    this.targets.wallNormalZ = nz;
    this.targets.spineTwist = this._smoothTwist;
    this.targets.spineRoll = this._smoothRoll;
    this.targets.spinePitch = this._smoothPitch;
    this.targets.kneeFlare = kneeFlare;
  }

  // --- LADDER ---

  private findNearestRung(rungs: ClimbHold[], desiredY: number): number {
    let bestIdx = 0;
    let bestDist = Math.abs(rungs[0]!.y - desiredY);
    for (let i = 1; i < rungs.length; i++) {
      const d = Math.abs(rungs[i]!.y - desiredY);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  private rungPoint(rung: ClimbHold, sideSign: number, isFoot: boolean): [number, number, number] {
    // LeftHand/RightHand joint = WRIST (fingers sit ~5cm above); LeftFoot/RightFoot = ANKLE (sole/toes ~8cm below & ~10cm forward)
    const lat = sideSign * (isFoot ? 0.14 : 0.19);
    const nOff = isFoot ? 0.105 : 0.045;
    const yOff = isFoot ? 0.075 : -0.045;
    return [rung.x + rung.tx * lat + rung.nx * nOff, rung.y + yOff, rung.z + rung.tz * lat + rung.nz * nOff];
  }

  snapToLadder(lad: LadderInfo, curX: number, curY: number, curZ: number, curYaw: number, standoff: number): void {
    this.reset();
    if (lad.rungs.length === 0) return;

    const maxR = lad.rungs.length - 1;
    // Always reserve 3-4 rungs above the feet for the hands (prevents hands & feet collapsing onto the top rung when mounting from the top!)
    const maxFootBase = Math.max(0, maxR - 4);
    const footBase = Math.min(maxFootBase, this.findNearestRung(lad.rungs, curY + 0.34));
    const handBase = clamp(footBase + 3, 0, Math.max(0, maxR - 1));
    const indices: [number, number, number, number] = [
      clamp(handBase + 1, 0, maxR), // LH
      handBase, // RH
      footBase, // LF
      clamp(footBase + 1, 0, maxR) // RF
    ];
    const chestY = curY + 1.22;

    for (let i = 0; i < 4; i++) {
      const idx = i as LimbIdx;
      const isFoot = i >= 2;
      const side = i & 1 ? 1 : -1;
      const rIdx = indices[i]!;
      const [px, py, pz] = this.rungPoint(lad.rungs[rIdx]!, side, isFoot);
      const sx = curX + lad.tx * (side * (isFoot ? 0.14 : 0.22)) - (isFoot ? 0 : lad.nx * 0.12);
      const sy = isFoot ? curY + 0.08 : chestY;
      const sz = curZ + lad.tz * (side * (isFoot ? 0.14 : 0.22)) - (isFoot ? 0 : lad.nz * 0.12);
      this.plantLimb(idx, sx, sy, sz, rIdx, isFoot ? 0.65 : 0.85);
      this.startSwing(idx, px, py, pz, rIdx, isFoot ? 0.24 + (i & 1) * 0.02 : 0.2 + ((i + 1) & 1) * 0.02, isFoot ? 0.09 : 0.06, 0.02);
    }

    const along = clamp((curX - lad.x) * lad.tx + (curZ - lad.z) * lad.tz, -0.65, 0.65);
    this.initMountBody(lad.x, lad.z, lad.nx, lad.nz, along, curX, curY, curZ, curYaw, standoff);
  }

  updateLadder(dt: number, lad: LadderInfo, forward: number, standoff: number): ClimbIkTargets {
    const rungs = lad.rungs;
    if (rungs.length > 0 && this._mountTimer <= 0 && Math.abs(forward) > 0.15) {
      const dir = forward > 0 ? 1 : -1;
      if (this._limbs[this._lastSwungLimb]!.swingT >= 0.78) {
        const seq = dir > 0 ? SEQ_ASCEND : SEQ_DESCEND;
        const maxFoot = Math.max(this._limbs[LimbIdx.LF].holdIdx, this._limbs[LimbIdx.RF].holdIdx);
        const minHand = Math.min(this._limbs[LimbIdx.LH].holdIdx, this._limbs[LimbIdx.RH].holdIdx);

        for (let attempt = 0; attempt < 4; attempt++) {
          const idx = seq[(this._gaitCursor + attempt) % 4]!;
          const cur = this._limbs[idx]!;
          if (cur.swingT < 1) continue;

          const isHand = idx < 2;
          const side = idx & 1 ? 1 : -1;
          const sib = this._limbs[SIBLING[idx]!]!;

          let nextRung = sib.holdIdx + dir;
          if (nextRung === cur.holdIdx) nextRung = cur.holdIdx + dir;
          nextRung = clamp(nextRung, 0, rungs.length - 1);

          if (isHand && dir > 0 && nextRung > maxFoot + 4) continue;
          if (!isHand && dir > 0 && nextRung > minHand - 2) continue;
          if (!isHand && dir < 0 && nextRung < minHand - 4) continue;
          if (isHand && dir < 0 && nextRung < maxFoot + 2) continue;

          if (nextRung !== cur.holdIdx) {
            const [px, py, pz] = this.rungPoint(rungs[nextRung]!, side, !isHand);
            this.startSwing(idx, px, py, pz, nextRung, isHand ? 0.23 : 0.25, isHand ? 0.11 : 0.16, 0.03);
            this._gaitCursor = (this._gaitCursor + attempt + 1) % 4;
            break;
          }
        }
      }
    }

    this.stepLimbsAndPelvis(dt, lad.x, lad.z, lad.nx, lad.nz, standoff, lad.minY, lad.topY - 1.35, -0.1, 0.1, forward, 0.3, 1.05, true);
    return this.targets;
  }

  // --- CLIMBABLE WALL ---

  private findBestWallHold(
    wall: ClimbWallInfo,
    refAlong: number,
    refY: number,
    idealX: number,
    idealY: number,
    idealZ: number,
    idx: LimbIdx,
    maxRadius: number,
    dyWeight = 1.1,
    siblingLevelWeight = 0.28
  ): { x: number; y: number; z: number; holdIdx: number } {
    const isFoot = idx >= 2;
    const sideSign = idx & 1 ? 1 : -1;
    const siblingLimb = this._limbs[SIBLING[idx]!]!;
    const sameSideLimb = this._limbs[SAME_SIDE[idx]!]!;

    const minY = isFoot ? Math.max(wall.minY - 0.05, refY - 0.45) : refY + 1.15;
    const maxY = isFoot ? refY + 0.62 : Math.min(wall.topY - 0.02, refY + 2.02);
    const maxSideOffset = isFoot ? 0.54 : 0.64;

    const searchPass = (relaxed: boolean): number => {
      let bestIdx = -1;
      let bestScore = relaxed ? maxRadius + 0.45 : maxRadius;
      const rMinY = relaxed ? minY - 0.28 : minY;
      const rMaxY = relaxed ? maxY + 0.25 : maxY;
      const rMaxSide = relaxed ? maxSideOffset + 0.24 : maxSideOffset;

      for (let i = 0; i < wall.holds.length; i++) {
        if (i === siblingLimb.holdIdx || i === sameSideLimb.holdIdx) continue;
        const h = wall.holds[i]!;
        if (h.y < rMinY || h.y > rMaxY) continue;

        const hAlong = (h.x - wall.cx) * wall.tx + (h.z - wall.cz) * wall.tz;
        const sideDist = (hAlong - refAlong) * sideSign;
        if (sideDist < 0.01 || sideDist > rMaxSide) continue;

        if (siblingLimb.weight > 0.1 && Math.hypot(h.x - siblingLimb.targetX, h.y - siblingLimb.targetY, h.z - siblingLimb.targetZ) < 0.2) {
          continue;
        }
        if (!relaxed && sameSideLimb.weight > 0.1) {
          const vertGap = isFoot ? sameSideLimb.targetY - h.y : h.y - sameSideLimb.targetY;
          if (vertGap < 0.72 || vertGap > 1.72) continue;
        }

        const levelPenalty = siblingLimb.weight > 0.1 ? Math.abs(h.y - siblingLimb.targetY) * siblingLevelWeight : 0;
        const score = Math.hypot(h.x - idealX, (h.y - idealY) * dyWeight, h.z - idealZ) + levelPenalty;
        if (score < bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
      return bestIdx;
    };

    let bestIdx = searchPass(false);
    if (bestIdx < 0) bestIdx = searchPass(true);

    if (bestIdx >= 0) {
      const h = wall.holds[bestIdx]!;
      const lat = clamp(sideSign * 0.04, -h.halfW, h.halfW);
      // Offset wrist slightly below hold so FINGERS grip the top; offset ankle back & up so TOES/SOLE stand on hold without clipping wall!
      const nOff = isFoot ? 0.11 : 0.045;
      const yOff = isFoot ? 0.085 : -0.055;
      return { x: h.x + h.tx * lat + h.nx * nOff, y: h.y + yOff, z: h.z + h.tz * lat + h.nz * nOff, holdIdx: bestIdx };
    }

    return {
      x: idealX + wall.nx * (isFoot ? 0.11 : 0.05),
      y: clamp(idealY, Math.max(wall.minY + 0.05, minY), Math.min(wall.topY - 0.04, maxY)),
      z: idealZ + wall.nz * (isFoot ? 0.11 : 0.05),
      holdIdx: -1
    };
  }

  private wallIdealPos(
    wall: ClimbWallInfo,
    along: number,
    posY: number,
    idx: LimbIdx,
    leadForward: number,
    leadRight: number
  ): [number, number, number] {
    const isHand = idx < 2;
    const side = idx & 1 ? 1 : -1;
    const desiredAlong = along + side * (isHand ? 0.24 : 0.18) + leadRight;
    const a = clamp(
      desiredAlong,
      side < 0 ? Math.max(-wall.halfW + 0.12, along - 0.44) : along + 0.08,
      side < 0 ? along - 0.08 : Math.min(wall.halfW - 0.12, along + 0.44)
    );
    const y = clamp(
      posY + (isHand ? 1.64 : 0.26) + leadForward,
      isHand ? posY + 1.28 : Math.max(wall.minY, posY - 0.36),
      isHand ? Math.min(wall.topY - 0.04, posY + 1.94) : posY + 0.54
    );
    return [wall.cx + wall.tx * a + wall.nx * 0.06, y, wall.cz + wall.tz * a + wall.nz * 0.06];
  }

  snapToWall(
    wall: ClimbWallInfo,
    along: number,
    curX: number,
    curY: number,
    curZ: number,
    curYaw: number,
    standoff: number,
    fromLedge = false
  ): void {
    this.reset();
    // Clamp reference height so mounting near the top of the wall ALWAYS places hands on the top hold row
    // and feet ~1.2m below (never feet on the top row above the hips or hands floating above topY!)
    const safeY = clamp(curY, wall.minY, Math.max(wall.minY, wall.topY - 1.85));
    const handStartY = fromLedge ? wall.topY - 0.085 : curY + 1.24;
    const footStartY = fromLedge ? curY + 0.55 : curY + 0.08;
    const ledgeEdgeX = wall.cx + wall.tx * along + wall.nx * 0.02;
    const ledgeEdgeZ = wall.cz + wall.tz * along + wall.nz * 0.02;

    for (let i = 0; i < 4; i++) {
      const idx = i as LimbIdx;
      const isFoot = i >= 2;
      const side = i & 1 ? 1 : -1;
      const [ix, iy, iz] = this.wallIdealPos(wall, along, safeY, idx, 0, 0);
      const hit = this.findBestWallHold(wall, along, safeY, ix, iy, iz, idx, 0.78);
      const baseX = fromLedge && !isFoot ? ledgeEdgeX : curX;
      const baseZ = fromLedge && !isFoot ? ledgeEdgeZ : curZ;
      const sx = baseX + wall.tx * (side * (isFoot ? 0.16 : 0.24));
      const sy = isFoot ? footStartY : handStartY;
      const sz = baseZ + wall.tz * (side * (isFoot ? 0.16 : 0.24));
      const initW = fromLedge ? (isFoot ? 0.2 : 0.92) : isFoot ? 0.65 : 0.85;
      const dur = fromLedge
        ? isFoot
          ? 0.28 + (i & 1) * 0.04
          : 0.24 + (i & 1) * 0.06
        : isFoot
          ? 0.25
          : 0.21;
      this.plantLimb(idx, sx, sy, sz, hit.holdIdx, initW);
      this.startSwing(idx, hit.x, hit.y, hit.z, hit.holdIdx, dur, fromLedge ? 0.1 : 0.08, 0.02);
    }
    this.initMountBody(wall.cx, wall.cz, wall.nx, wall.nz, along, curX, curY, curZ, curYaw, standoff);
    if (fromLedge) this._mountTimer = 0.32;
  }

  updateWall(dt: number, wall: ClimbWallInfo, forward: number, right: number, standoff: number): ClimbIkTargets {
    const hasInput = Math.abs(forward) > 0.15 || Math.abs(right) > 0.15;
    if (hasInput && this._mountTimer <= 0 && this._limbs[this._lastSwungLimb]!.swingT >= 0.72) {
      const isPureLateral = Math.abs(forward) < 0.2 && Math.abs(right) > 0.15;
      const seq = isPureLateral ? (right > 0 ? SEQ_RIGHT : SEQ_LEFT) : forward < -0.15 ? SEQ_DESCEND : SEQ_ASCEND;

      const leadF = isPureLateral ? 0 : clamp(forward, -1, 1) * (forward < 0 ? 0.56 : 0.48);
      const leadR = clamp(right, -1, 1) * (isPureLateral ? 0.58 : 0.42);
      const refAlong = clamp(this.bodyAlong + leadR * 0.52, -wall.halfW + 0.2, wall.halfW - 0.2);
      const refY = isPureLateral ? this.bodyY : clamp(this.bodyY + leadF * 0.48, wall.minY - 0.25, wall.topY - 1.45);
      const dyWeight = isPureLateral ? 2.6 : 1.1;
      const searchRad = isPureLateral ? 0.96 : 0.82;
      const levelW = isPureLateral ? 0.65 : 0.32;

      for (let attempt = 0; attempt < 4; attempt++) {
        const idx = seq[(this._gaitCursor + attempt) % 4]!;
        const cur = this._limbs[idx]!;
        if (cur.swingT < 1) continue;

        const [ix, iy, iz] = this.wallIdealPos(wall, refAlong, refY, idx, leadF * 0.72, leadR * 0.78);
        const sibY = this._limbs[SIBLING[idx]!]!.targetY;
        const targetIdealY = isPureLateral ? (idx < 2 ? Math.max(cur.targetY, refY + 1.62) : (cur.targetY + sibY) * 0.5) : iy;
        const hit = this.findBestWallHold(wall, refAlong, refY, ix, targetIdealY, iz, idx, searchRad, dyWeight, levelW);

        if (Math.hypot(hit.x - cur.targetX, hit.y - cur.targetY, hit.z - cur.targetZ) > 0.12) {
          this.startSwing(idx, hit.x, hit.y, hit.z, hit.holdIdx, 0.21, 0.13, 0.045);
          this._gaitCursor = (this._gaitCursor + attempt + 1) % 4;
          break;
        }
      }
    }

    this.stepLimbsAndPelvis(
      dt,
      wall.cx,
      wall.cz,
      wall.nx,
      wall.nz,
      standoff,
      wall.minY - 0.15,
      wall.topY - 1.45,
      -wall.halfW + 0.2,
      wall.halfW - 0.2,
      forward,
      0.78,
      1.15
    );
    return this.targets;
  }

  getMaxHandY(): number {
    return Math.max(this._limbs[LimbIdx.LH].targetY, this._limbs[LimbIdx.RH].targetY);
  }

  getMinFootY(): number {
    return Math.min(this._limbs[LimbIdx.LF].targetY, this._limbs[LimbIdx.RF].targetY);
  }

  // --- LADDER BOTTOM DISMOUNT ---

  startLadderDismount(lad: LadderInfo): void {
    this._dismountStartX = this.bodyX;
    this._dismountStartY = this.bodyY;
    this._dismountStartZ = this.bodyZ;
    this._dismountEndX = lad.x + lad.nx * 0.58;
    this._dismountEndY = lad.minY;
    this._dismountEndZ = lad.z + lad.nz * 0.58;

    const groundY = lad.minY + 0.08;
    this.startSwing(LimbIdx.LF, this._dismountEndX - lad.tx * 0.14, groundY, this._dismountEndZ - lad.tz * 0.14, -1, 0.18, 0.08, 0.02);
    this.startSwing(LimbIdx.RF, this._dismountEndX + lad.tx * 0.14, groundY, this._dismountEndZ + lad.tz * 0.14, -1, 0.25, 0.08, 0.02);
  }

  updateLadderDismount(dt: number, lad: LadderInfo, progressT: number): ClimbIkTargets {
    const t = clamp(progressT, 0, 1);
    const bodyT = smoothstep(0.05, 0.88, t);
    this.bodyX = this._dismountStartX + (this._dismountEndX - this._dismountStartX) * bodyT;
    this.bodyY = this._dismountStartY + (this._dismountEndY - this._dismountStartY) * bodyT;
    this.bodyZ = this._dismountStartZ + (this._dismountEndZ - this._dismountStartZ) * bodyT;

    for (let i = LimbIdx.LF; i <= LimbIdx.RF; i++) {
      const l = this._limbs[i]!;
      if (l.swingT < 1) {
        l.swingT = Math.min(1, l.swingT + dt / Math.max(0.06, l.swingDur));
        const s = smoothstep(0, 1, l.swingT);
        const arc = Math.sin(s * Math.PI);
        l.curX = l.startX + (l.targetX - l.startX) * s + lad.nx * (arc * l.arcOut);
        l.curY = l.startY + (l.targetY - l.startY) * s + arc * 0.04;
        l.curZ = l.startZ + (l.targetZ - l.startZ) * s + lad.nz * (arc * l.arcOut);
      } else {
        l.curX = l.targetX;
        l.curY = l.targetY;
        l.curZ = l.targetZ;
      }
    }

    const handW = 1.0 - smoothstep(0.38, 0.78, t);
    const footW = 1.0 - smoothstep(0.72, 1.0, t);
    this.writeLimb(this.targets.leftHand, this._limbs[LimbIdx.LH], handW);
    this.writeLimb(this.targets.rightHand, this._limbs[LimbIdx.RH], handW);
    this.writeLimb(this.targets.leftFoot, this._limbs[LimbIdx.LF], footW);
    this.writeLimb(this.targets.rightFoot, this._limbs[LimbIdx.RF], footW);
    this.targets.wallNormalX = lad.nx;
    this.targets.wallNormalZ = lad.nz;
    this.targets.spineTwist = this._smoothTwist * (1 - t);
    this.targets.spineRoll = this._smoothRoll * (1 - t);
    this.targets.spinePitch = this._smoothPitch * (1 - t);
    this.targets.kneeFlare = 0.24;
    return this.targets;
  }

  // --- LEDGE & MANTLE HAND IK ---

  private setHandsOnly(
    edgeX: number,
    edgeZ: number,
    y: number,
    nx: number,
    nz: number,
    tx: number,
    tz: number,
    span: number,
    nOff: number,
    weight: number
  ): ClimbIkTargets {
    this.targets.leftHand.x = edgeX - tx * span + nx * nOff;
    this.targets.leftHand.y = y;
    this.targets.leftHand.z = edgeZ - tz * span + nz * nOff;
    this.targets.leftHand.weight = weight;

    this.targets.rightHand.x = edgeX + tx * span + nx * nOff;
    this.targets.rightHand.y = y;
    this.targets.rightHand.z = edgeZ + tz * span + nz * nOff;
    this.targets.rightHand.weight = weight;

    this.targets.leftFoot.weight = 0;
    this.targets.rightFoot.weight = 0;
    this.targets.wallNormalX = nx;
    this.targets.wallNormalZ = nz;
    this.targets.spineTwist = 0;
    this.targets.spineRoll = 0;
    this.targets.spinePitch = 0;
    this.targets.kneeFlare = 0.34;
    return this.targets;
  }

  updateLedgeHands(
    dt: number,
    ledge: LedgeInfo,
    along: number,
    moveRight: number,
    weight: number,
    charHeight = 1.7
  ): ClimbIkTargets {
    // Unified 4-limb Procedural Ledge Hang & Shimmy IK:
    // Keeps BOTH hands seated solidly ON TOP of the ledge lip (topY + 0.008, nOff = -0.08) and BOTH feet
    // braced flush against the wall (footOffN = 0.155) whether idle OR shimmying left/right!
    const handY = ledge.topY + 0.008;
    const handOffN = -0.08;
    const handSpan = 0.23;
    const footOffN = 0.155;
    const footSpan = 0.16;
    const lfY = ledge.topY - charHeight * 0.72;
    const rfY = ledge.topY - charHeight * 0.65;

    const restCoords = (idx: LimbIdx, alongPos: number): [number, number, number] => {
      const a = clamp(alongPos, -ledge.halfLen, ledge.halfLen);
      const bx = ledge.cx + ledge.tx * a;
      const bz = ledge.cz + ledge.tz * a;
      if (idx === LimbIdx.LH) return [bx + ledge.nx * handOffN, handY, bz + ledge.nz * handOffN];
      if (idx === LimbIdx.RH) return [bx + ledge.nx * handOffN, handY, bz + ledge.nz * handOffN];
      const fy = idx === LimbIdx.LF ? lfY : rfY;
      return [bx + ledge.nx * footOffN, fy, bz + ledge.nz * footOffN];
    };

    if (!this._ledgeInitialized) {
      this._ledgeInitialized = true;
      const initLimb = (idx: LimbIdx, offset: number) => {
        const [x, y, z] = restCoords(idx, along + offset);
        const l = this._limbs[idx]!;
        l.startX = l.targetX = l.curX = x;
        l.startY = l.targetY = l.curY = y;
        l.startZ = l.targetZ = l.curZ = z;
        l.swingT = 1;
        l.weight = weight;
      };
      initLimb(LimbIdx.LH, -handSpan);
      initLimb(LimbIdx.RH, handSpan);
      initLimb(LimbIdx.LF, -footSpan);
      initLimb(LimbIdx.RF, footSpan);
    }

    const moving = Math.abs(moveRight) > 0.12;
    const dir = moveRight >= 0 ? 1 : -1;

    const limbAlong = (idx: LimbIdx): number => {
      const l = this._limbs[idx]!;
      return (l.targetX - ledge.cx) * ledge.tx + (l.targetZ - ledge.cz) * ledge.tz;
    };

    // 1. Hand-over-hand ledge shimmy (or gentle settle back to rest stance when stopped)
    const lh = this._limbs[LimbIdx.LH]!;
    const rh = this._limbs[LimbIdx.RH]!;
    const handSwinging = lh.swingT < 1 || rh.swingT < 1;

    if (!handSwinging) {
      const leadH = dir > 0 ? LimbIdx.RH : LimbIdx.LH;
      const trailH = dir > 0 ? LimbIdx.LH : LimbIdx.RH;
      const leadRest = along + (leadH === LimbIdx.RH ? handSpan : -handSpan);
      const trailRest = along + (trailH === LimbIdx.RH ? handSpan : -handSpan);
      const leadErr = Math.abs(limbAlong(leadH) - leadRest);
      const trailErr = Math.abs(limbAlong(trailH) - trailRest);

      if (moving) {
        if (leadErr > 0.14) {
          const [tx, ty, tz] = restCoords(leadH, leadRest + dir * 0.16);
          this.startSwing(leadH, tx, ty, tz, -1, 0.19, 0.06, 0.02);
        } else if (trailErr > 0.14) {
          const [tx, ty, tz] = restCoords(trailH, trailRest + dir * 0.08);
          this.startSwing(trailH, tx, ty, tz, -1, 0.17, 0.06, 0.02);
        }
      } else {
        if (leadErr > 0.06) {
          const [tx, ty, tz] = restCoords(leadH, leadRest);
          this.startSwing(leadH, tx, ty, tz, -1, 0.16, 0.04, 0.01);
        } else if (trailErr > 0.06) {
          const [tx, ty, tz] = restCoords(trailH, trailRest);
          this.startSwing(trailH, tx, ty, tz, -1, 0.16, 0.04, 0.01);
        }
      }
    }

    // 2. Alternating wall-braced feet
    const lf = this._limbs[LimbIdx.LF]!;
    const rf = this._limbs[LimbIdx.RF]!;
    const footSwinging = lf.swingT < 1 || rf.swingT < 1;

    if (!footSwinging) {
      const leadF = dir > 0 ? LimbIdx.RF : LimbIdx.LF;
      const trailF = dir > 0 ? LimbIdx.LF : LimbIdx.RF;
      const leadRest = along + (leadF === LimbIdx.RF ? footSpan : -footSpan);
      const trailRest = along + (trailF === LimbIdx.RF ? footSpan : -footSpan);
      const leadErr = Math.abs(limbAlong(leadF) - leadRest);
      const trailErr = Math.abs(limbAlong(trailF) - trailRest);

      if (moving) {
        if (leadErr > 0.18) {
          const [tx, ty, tz] = restCoords(leadF, leadRest + dir * 0.14);
          this.startSwing(leadF, tx, ty, tz, -1, 0.2, 0.08, 0.02);
        } else if (trailErr > 0.18) {
          const [tx, ty, tz] = restCoords(trailF, trailRest + dir * 0.08);
          this.startSwing(trailF, tx, ty, tz, -1, 0.18, 0.08, 0.02);
        }
      } else {
        if (leadErr > 0.06) {
          const [tx, ty, tz] = restCoords(leadF, leadRest);
          this.startSwing(leadF, tx, ty, tz, -1, 0.16, 0.05, 0.01);
        } else if (trailErr > 0.06) {
          const [tx, ty, tz] = restCoords(trailF, trailRest);
          this.startSwing(trailF, tx, ty, tz, -1, 0.16, 0.05, 0.01);
        }
      }
    }

    // 3. Advance limb swing arcs
    for (let i = 0; i < 4; i++) {
      const l = this._limbs[i]!;
      const isHand = i <= LimbIdx.RH;
      if (l.swingT < 1) {
        l.swingT = Math.min(1, l.swingT + dt / Math.max(0.06, l.swingDur));
        const s = smoothstep(0, 1, l.swingT);
        const arc = Math.sin(s * Math.PI);
        l.curX = l.startX + (l.targetX - l.startX) * s + ledge.nx * (arc * l.arcOut);
        l.curY = l.startY + (l.targetY - l.startY) * s + (isHand ? arc * 0.055 : arc * 0.035);
        l.curZ = l.startZ + (l.targetZ - l.startZ) * s + ledge.nz * (arc * l.arcOut);
      } else {
        l.curX = l.targetX;
        l.curY = l.targetY;
        l.curZ = l.targetZ;
      }
    }

    // Subtle organic torso sway toward reaching hand
    let desiredTwist = 0;
    let desiredRoll = 0;
    if (lh.swingT < 1) {
      desiredTwist = 0.14;
      desiredRoll = -0.07;
    } else if (rh.swingT < 1) {
      desiredTwist = -0.14;
      desiredRoll = 0.07;
    }
    const ta = expAlpha(12, dt);
    this._smoothTwist += (desiredTwist - this._smoothTwist) * ta;
    this._smoothRoll += (desiredRoll - this._smoothRoll) * ta;

    this.writeLimb(this.targets.leftHand, lh, weight);
    this.writeLimb(this.targets.rightHand, rh, weight);
    this.writeLimb(this.targets.leftFoot, lf, weight * 0.88);
    this.writeLimb(this.targets.rightFoot, rf, weight * 0.88);
    this.targets.wallNormalX = ledge.nx;
    this.targets.wallNormalZ = ledge.nz;
    this.targets.spineTwist = this._smoothTwist;
    this.targets.spineRoll = this._smoothRoll;
    this.targets.spinePitch = 0;
    this.targets.kneeFlare = 0.42;
    return this.targets;
  }

  updateMantleHands(
    edgeX: number,
    edgeZ: number,
    topY: number,
    nx: number,
    nz: number,
    progressT: number
  ): ClimbIkTargets {
    const inward = -0.06 - smoothstep(0.15, 0.5, progressT) * 0.12;
    const weight = 1.0 - smoothstep(0.42, 0.68, progressT);
    return this.setHandsOnly(edgeX, edgeZ, topY + 0.035, nx, nz, nz, -nx, 0.25, inward, weight);
  }
}
