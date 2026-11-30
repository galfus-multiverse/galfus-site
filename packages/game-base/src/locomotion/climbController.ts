import type { ActionClipLibrary } from './actionClipPlayer';
import type { ClimbIkTargets, ClimbSurfaceAlignment } from './footIk';
import { clamp, smoothstep } from './mathUtils';
import { ProceduralClimbIk } from './proceduralClimbIk';
import type { ClimbWallInfo, LadderInfo, LedgeInfo, LocomotionWorldQuery } from './types';

export type ClimbMode =
  | 'none'
  | 'ledge_grab'
  | 'ledge_idle'
  | 'ledge_shimmy'
  | 'ledge_hop'
  | 'ledge_mantle'
  | 'wall_climb'
  | 'ladder_climb'
  | 'ladder_dismount';

export interface ClimbUpdateInput {
  dt: number;
  forward: number; // +1 = W, -1 = S
  right: number; // +1 = D, -1 = A
  jumpPressed: boolean;
  interactPressed: boolean; // E
  dropPressed: boolean; // C
  isGrounded: boolean;
  posX: number;
  posY: number;
  posZ: number;
  velY: number;
  yaw: number;
  /** Active character height in meters (scales initial grab/mantle anchors proportionally). */
  charHeight?: number;
}

export interface ClimbUpdateResult {
  active: boolean;
  mode: ClimbMode;
  posX: number;
  posY: number;
  posZ: number;
  yaw: number;
  clipName: string;
  clipTime: number;
  /** True when transitioning into a new clip/mode and PoseInertializer should fire. */
  transitioned: boolean;
  /** Optional real-time 4-limb IK targets anchored directly onto geometry holds/rungs/ledges. */
  ikTargets?: ClimbIkTargets;
  /** Optional skeleton-driven surface alignment (hands-to-ledge Y + knee/torso wall clearance). */
  surfaceAlign?: ClimbSurfaceAlignment;
  /** Non-null on the exact frame the character exits climbing into grounded or airborne state. */
  exit?: {
    grounded: boolean;
    vx: number;
    vy: number;
    vz: number;
  };
}

// Nominal standoffs (refined every frame by skeleton-driven ClimbSurfaceAlignment)
const LEDGE_STANDOFF = 0.42;
const WALL_STANDOFF = 0.28;
const LADDER_STANDOFF = 0.33;

/**
 * Self-contained Parkour & Climbing Controller managing:
 * - Platform Ledge Grab, Shimmy, Lateral Hop & Mantle (Braced Hang To Crouch + Hand IK)
 * - Free Climbable Wall (360-degree Procedural 4-Limb IK on real holds + Auto-Mantle)
 * - Vertical Ladders (Procedural 4-Limb IK on real rungs + Auto-Mantle)
 */
export class ClimbController {
  private readonly _arena: LocomotionWorldQuery;
  private readonly _clips: ActionClipLibrary;
  private readonly _procIk = new ProceduralClimbIk();

  private _mode: ClimbMode = 'none';
  private _clipName = '';
  private _clipTime = 0;
  private _dropCooldown = 0;

  // Active anchor references
  private _ledge: LedgeInfo | null = null;
  private _wall: ClimbWallInfo | null = null;
  private _ladder: LadderInfo | null = null;
  private _along = 0;

  // Mantle & Hop interpolation state
  private _startX = 0;
  private _startY = 0;
  private _startZ = 0;
  private _endX = 0;
  private _endY = 0;
  private _endZ = 0;
  private _mantleEdgeX = 0;
  private _mantleEdgeZ = 0;
  private _mantleTopY = 0;
  private _mantleNx = 0;
  private _mantleNz = 1;
  private _hopDir = 1;
  private _hopStartAlong = 0;
  private _posX = 0;
  private _posY = 0;
  private _posZ = 0;
  private _yaw = 0;
  private _charHeight = 1.7;
  private _activeIkTargets: ClimbIkTargets | undefined = undefined;
  private _activeSurfaceAlign: ClimbSurfaceAlignment | undefined = undefined;

  constructor(arena: LocomotionWorldQuery, clips: ActionClipLibrary) {
    this._arena = arena;
    this._clips = clips;
  }

  get active(): boolean {
    return this._mode !== 'none';
  }

  get mode(): ClimbMode {
    return this._mode;
  }

  private setClip(mode: ClimbMode, clipName: string, resetTime = true): boolean {
    const changed = this._mode !== mode || this._clipName !== clipName;
    this._mode = mode;
    this._clipName = clipName;
    if (resetTime || changed) this._clipTime = 0;
    return changed;
  }

  private syncFromProcIk(targets: ClimbIkTargets = this._procIk.targets): void {
    this._posX = this._procIk.bodyX;
    this._posY = this._procIk.bodyY;
    this._posZ = this._procIk.bodyZ;
    this._yaw = this._procIk.bodyYaw;
    this._activeIkTargets = targets;
  }

  private clearAnchors(): void {
    this._ledge = null;
    this._wall = null;
    this._ladder = null;
    this._activeIkTargets = undefined;
    this._activeSurfaceAlign = undefined;
    this._procIk.reset();
  }

  private exitTo(grounded: boolean, vx = 0, vy = 0, vz = 0, cooldown = 0.48): ClimbUpdateResult {
    this._mode = 'none';
    this._clipName = '';
    this._clipTime = 0;
    this._dropCooldown = cooldown;
    this.clearAnchors();
    return {
      active: false,
      mode: 'none',
      posX: this._posX,
      posY: this._posY,
      posZ: this._posZ,
      yaw: this._yaw,
      clipName: '',
      clipTime: 0,
      transitioned: true,
      exit: { grounded, vx, vy, vz },
    };
  }

  private startMantle(topY: number, nx: number, nz: number, edgeX: number, edgeZ: number): boolean {
    this._startX = this._posX;
    this._startY = topY - this._charHeight * 1.1;
    this._startZ = this._posZ;
    this._endX = edgeX - nx * 0.65;
    this._endY = topY;
    this._endZ = edgeZ - nz * 0.65;
    this._mantleEdgeX = edgeX;
    this._mantleEdgeZ = edgeZ;
    this._mantleTopY = topY;
    this._mantleNx = nx;
    this._mantleNz = nz;
    this._activeSurfaceAlign = undefined;
    this._activeIkTargets = this._procIk.updateMantleHands(edgeX, edgeZ, topY, nx, nz, 0);
    return this.setClip('ledge_mantle', 'Braced Hang To Crouch', true);
  }

  update(inp: ClimbUpdateInput): ClimbUpdateResult {
    const { dt } = inp;
    if (inp.charHeight !== undefined && inp.charHeight > 0.5) {
      this._charHeight = inp.charHeight;
    }
    if (this._dropCooldown > 0) {
      this._dropCooldown = Math.max(0, this._dropCooldown - dt);
    }

    // 1. If not currently climbing, check for auto-grab (airborne) or manual grab (E on ground)
    if (this._mode === 'none') {
      const grabbed = this.tryAcquireGrab(inp);
      if (!grabbed) {
        return {
          active: false,
          mode: 'none',
          posX: inp.posX,
          posY: inp.posY,
          posZ: inp.posZ,
          yaw: inp.yaw,
          clipName: '',
          clipTime: 0,
          transitioned: false,
        };
      }
      return this.result(true);
    }

    // 2. Active climbing / hanging state machine
    switch (this._mode) {
      case 'ledge_grab':
      case 'ledge_idle':
      case 'ledge_shimmy':
      case 'ledge_hop':
        return this.updateLedge(inp);
      case 'ledge_mantle':
        return this.updateMantle(inp);
      case 'wall_climb':
        return this.updateClimbWall(inp);
      case 'ladder_climb':
        return this.updateLadder(inp);
      case 'ladder_dismount':
        return this.updateLadderDismount(inp);
      default:
        return this.exitTo(false);
    }
  }

  private tryAcquireGrab(inp: ClimbUpdateInput): boolean {
    if (this._dropCooldown > 0) return false;
    const { posX, posY, posZ, velY, isGrounded, interactPressed } = inp;
    const airGrabAllowed = !isGrounded && velY < 3.0;
    if (!airGrabAllowed && !interactPressed) return false;

    const approxHandY = posY + this._charHeight * 1.06;

    // 1. Vertical Ladder (E on ground or airborne near ladder)
    const ladHit = this._arena.findLadder(posX, posY, posZ, 0.95);
    if (ladHit) {
      this.clearAnchors();
      this._ladder = ladHit;
      this.setClip('ladder_climb', 'Climb Base Pose', true);
      this._procIk.snapToLadder(ladHit, posX, posY, posZ, inp.yaw, LADDER_STANDOFF);
      this.syncFromProcIk();
      this._activeSurfaceAlign = {
        planeX: ladHit.x,
        planeZ: ladHit.z,
        nx: ladHit.nx,
        nz: ladHit.nz,
        minClearance: 0.02,
        pullTowardWall: false,
      };
      return true;
    }

    // 2. Climbable Rock Wall (E on ground or airborne near holds; defer to ledge grab if jumping right at top edge)
    const wallHit = this._arena.findClimbWall(posX, posY, posZ, 0.95);
    if (wallHit && approxHandY < wallHit.wall.topY - 0.35) {
      const { wall, along } = wallHit;
      this.clearAnchors();
      this._wall = wall;
      this._along = along;
      this.setClip('wall_climb', 'Climb Base Pose', true);
      this._procIk.snapToWall(wall, along, posX, posY, posZ, inp.yaw, WALL_STANDOFF);
      this.syncFromProcIk();
      this._activeSurfaceAlign = {
        planeX: wall.cx + wall.tx * along,
        planeZ: wall.cz + wall.tz * along,
        nx: wall.nx,
        nz: wall.nz,
        minClearance: 0.02,
        pullTowardWall: false,
      };
      return true;
    }

    // 3. Platform Ledge Grab (airborne or E near low ledge)
    const ledgeHit = this._arena.findLedge(posX, approxHandY, posZ, 0.95);
    if (ledgeHit) {
      const { ledge, along } = ledgeHit;
      this.clearAnchors();
      this._ledge = ledge;
      this._along = along;
      this._posX = ledge.cx + ledge.tx * along + ledge.nx * LEDGE_STANDOFF;
      this._posY = ledge.topY - this._charHeight * 1.12;
      this._posZ = ledge.cz + ledge.tz * along + ledge.nz * LEDGE_STANDOFF;
      this._yaw = Math.atan2(-ledge.nx, -ledge.nz);
      this._activeSurfaceAlign = {
        planeX: ledge.cx + ledge.tx * along,
        planeZ: ledge.cz + ledge.tz * along,
        nx: ledge.nx,
        nz: ledge.nz,
        targetHandY: ledge.topY + 0.008,
        minClearance: 0.015,
        pullTowardWall: true,
      };
      this.setClip(
        'ledge_grab',
        isGrounded ? 'Idle To Braced Wall Hang' : 'Jumping To Wall Hanging',
        true,
      );
      return true;
    }

    return false;
  }

  private updateLedge(inp: ClimbUpdateInput): ClimbUpdateResult {
    const l = this._ledge;
    if (!l) return this.exitTo(false);
    const { dt, forward, right, jumpPressed, dropPressed } = inp;
    let transitioned = false;

    // Drop off with C
    if (dropPressed) {
      return this.exitTo(false, l.nx * 1.2, -0.5, l.nz * 1.2);
    }

    // Pressing S while hanging on a ledge: if there is a climbable wall right below, transition seamlessly
    // into wall_climb to climb down instead of dropping! Otherwise drop off.
    if (this._mode !== 'ledge_grab' && forward < -0.5) {
      const wallBelow = this._arena.findClimbWall(this._posX, this._posY, this._posZ, 1.0);
      if (wallBelow) {
        const { wall, along } = wallBelow;
        this.clearAnchors();
        this._wall = wall;
        this._along = along;
        this.setClip('wall_climb', 'Climb Base Pose', true);
        this._procIk.snapToWall(wall, along, this._posX, this._posY, this._posZ, this._yaw, WALL_STANDOFF, true);
        this.syncFromProcIk();
        this._activeSurfaceAlign = {
          planeX: wall.cx + wall.tx * along,
          planeZ: wall.cz + wall.tz * along,
          nx: wall.nx,
          nz: wall.nz,
          minClearance: 0.02,
          pullTowardWall: false,
        };
        return this.result(true);
      }
      return this.exitTo(false, l.nx * 1.2, -0.5, l.nz * 1.2);
    }

    // Keep skeleton-driven surface alignment active across ALL ledge states (grab, idle, shimmy, hop)
    this._activeSurfaceAlign = {
      planeX: l.cx + l.tx * this._along,
      planeZ: l.cz + l.tz * this._along,
      nx: l.nx,
      nz: l.nz,
      targetHandY: l.topY + 0.008,
      minClearance: 0.015,
      pullTowardWall: true,
    };

    // Initial grab transition clip
    if (this._mode === 'ledge_grab') {
      this._clipTime += dt * 1.45;
      const dur = this._clips.getClip(this._clipName)?.duration ?? 0.9;
      if (this._clipTime >= dur * 0.85) {
        transitioned = this.setClip('ledge_idle', 'Wall Hanging Idle', true);
      }
      return this.result(transitioned);
    }

    // Lateral Hop in progress
    if (this._mode === 'ledge_hop') {
      this._clipTime += dt * 1.35;
      const dur = this._clips.getClip(this._clipName)?.duration ?? 1.4;
      const p = clamp(this._clipTime / Math.max(0.2, dur * 0.82), 0, 1);
      const targetAlong = clamp(this._hopStartAlong + this._hopDir * 1.05, -l.halfLen, l.halfLen);
      this._along = this._hopStartAlong + (targetAlong - this._hopStartAlong) * smoothstep(0, 1, p);
      this._posX = l.cx + l.tx * this._along + l.nx * LEDGE_STANDOFF;
      this._posZ = l.cz + l.tz * this._along + l.nz * LEDGE_STANDOFF;
      if (this._clipTime >= dur * 0.82) {
        transitioned = this.setClip('ledge_idle', 'Wall Hanging Idle', true);
      }
      return this.result(transitioned);
    }

    // Mantle up onto the platform (W or Space without sideways input)
    if (forward > 0.5 || (jumpPressed && Math.abs(right) < 0.25)) {
      const edgeX = l.cx + l.tx * this._along;
      const edgeZ = l.cz + l.tz * this._along;
      transitioned = this.startMantle(l.topY, l.nx, l.nz, edgeX, edgeZ);
      return this.result(transitioned);
    }

    // Lateral Hop (Space + A/D)
    if (jumpPressed && Math.abs(right) >= 0.25) {
      this._hopDir = right > 0 ? 1 : -1;
      this._hopStartAlong = this._along;
      const clip = this._hopDir > 0 ? 'Braced Wall Hang Hop Right' : 'Braced Wall Hang Hop Left';
      transitioned = this.setClip('ledge_hop', clip, true);
      return this.result(transitioned);
    }

    // Procedural 4-Limb Ledge Hang & Shimmy Left / Right (A / D):
    // Keeps 'Wall Hanging Idle' as base pose while hands step hand-over-hand ON TOP of the ledge lip
    // and feet step alternately against the wall surface (zero height drift, zero air-floating hands!)
    if (Math.abs(right) > 0.15) {
      const shimmySpd = 1.18;
      this._along = clamp(this._along + right * shimmySpd * dt, -l.halfLen, l.halfLen);
      this._posX = l.cx + l.tx * this._along + l.nx * LEDGE_STANDOFF;
      this._posZ = l.cz + l.tz * this._along + l.nz * LEDGE_STANDOFF;
      this._mode = 'ledge_shimmy';
      if (this._clipName !== 'Wall Hanging Idle') {
        transitioned = this.setClip('ledge_shimmy', 'Wall Hanging Idle', true);
      } else {
        this._clipTime += dt;
      }
      this._activeIkTargets = this._procIk.updateLedgeHands(dt, l, this._along, right, 0.94, this._charHeight);
    } else {
      if (this._mode !== 'ledge_idle') {
        this._mode = 'ledge_idle';
        if (this._clipName !== 'Wall Hanging Idle') {
          transitioned = this.setClip('ledge_idle', 'Wall Hanging Idle', true);
        }
      } else {
        this._clipTime += dt;
      }
      this._activeIkTargets = this._procIk.updateLedgeHands(dt, l, this._along, 0, 0.94, this._charHeight);
    }

    return this.result(transitioned);
  }

  private updateMantle(inp: ClimbUpdateInput): ClimbUpdateResult {
    this._clipTime += inp.dt * 1.15;
    const dur = this._clips.getClip('Braced Hang To Crouch')?.duration ?? 1.13;
    const t = clamp(this._clipTime / Math.max(0.2, dur), 0, 1);

    // Keep hands planted flush on the top ledge surface (topY) throughout the push-up phase
    // via both root trajectory AND real-time Hand IK!
    const ty = smoothstep(0.18, 0.94, t);
    const th = smoothstep(0.28, 0.92, t);
    this._posX = this._startX + (this._endX - this._startX) * th;
    this._posY = this._startY + (this._endY - this._startY) * ty;
    this._posZ = this._startZ + (this._endZ - this._startZ) * th;
    this._activeIkTargets = this._procIk.updateMantleHands(
      this._mantleEdgeX,
      this._mantleEdgeZ,
      this._mantleTopY,
      this._mantleNx,
      this._mantleNz,
      t,
    );

    if (t >= 0.98) {
      this._posX = this._endX;
      this._posY = this._endY;
      this._posZ = this._endZ;
      return this.exitTo(true, 0, 0, 0, 0.25);
    }
    return this.result(false);
  }

  private updateClimbWall(inp: ClimbUpdateInput): ClimbUpdateResult {
    const w = this._wall;
    if (!w) return this.exitTo(false);
    const { dt, forward, right, jumpPressed, dropPressed } = inp;

    if (dropPressed) {
      return this.exitTo(false, w.nx * 1.5, 0, w.nz * 1.5);
    }
    if (jumpPressed) {
      // Kick off away from the climbable wall
      return this.exitTo(false, w.nx * 4.5, 6.8, w.nz * 4.5);
    }

    // Gait-first 360-degree wall climbing: limbs move to real holds first, pelvis follows centroid via spring!
    const moveF = Math.abs(forward) > 0.15 ? forward : 0;
    const moveR = Math.abs(right) > 0.15 ? right : 0;
    const mag = Math.hypot(moveF, moveR);
    const normF = mag > 1 ? moveF / mag : moveF;
    const normR = mag > 1 ? moveR / mag : moveR;

    this.syncFromProcIk(this._procIk.updateWall(dt, w, normF, normR, WALL_STANDOFF));
    this._along = this._procIk.bodyAlong;
    this._activeSurfaceAlign = {
      planeX: w.cx + w.tx * this._along,
      planeZ: w.cz + w.tz * this._along,
      nx: w.nx,
      nz: w.nz,
      minClearance: 0.02,
      pullTowardWall: false,
    };

    // Auto-mantle when hands reach the top hold row (top row sits at ~topY - 0.41m) and player holds W
    if (normF > 0 && this._procIk.getMaxHandY() >= w.topY - 0.55 && this._posY >= w.topY - 2.35) {
      const edgeX = w.cx + w.tx * this._along;
      const edgeZ = w.cz + w.tz * this._along;
      const transitioned = this.startMantle(w.topY, w.nx, w.nz, edgeX, edgeZ);
      return this.result(transitioned);
    }
    if (normF < 0 && this._procIk.getMinFootY() <= w.minY + 0.35 && this._posY <= 0.35) {
      this._posY = 0;
      return this.exitTo(true, 0, 0, 0, 0.35);
    }
    return this.result(false);
  }

  private updateLadder(inp: ClimbUpdateInput): ClimbUpdateResult {
    const lad = this._ladder;
    if (!lad) return this.exitTo(false);
    const { dt, forward, jumpPressed, dropPressed } = inp;

    if (dropPressed) {
      return this.exitTo(false, lad.nx * 1.4, 0, lad.nz * 1.4);
    }
    if (jumpPressed) {
      return this.exitTo(false, lad.nx * 3.8, 6.4, lad.nz * 3.8);
    }

    const moveF = Math.abs(forward) > 0.15 ? forward : 0;
    this.syncFromProcIk(this._procIk.updateLadder(dt, lad, moveF, LADDER_STANDOFF));
    this._activeSurfaceAlign = {
      planeX: lad.x,
      planeZ: lad.z,
      nx: lad.nx,
      nz: lad.nz,
      minClearance: 0.02,
      pullTowardWall: false,
    };

    // Trigger top mantle once hands reach the top rung and body catches up
    if (
      moveF > 0 &&
      this._procIk.getMaxHandY() >= lad.topY - 0.25 &&
      this._posY >= lad.topY - 1.75
    ) {
      const transitioned = this.startMantle(lad.topY, lad.nx, lad.nz, lad.x, lad.z);
      return this.result(transitioned);
    }
    // Smooth animated step-off onto the ground at the bottom of the ladder
    if (
      moveF < 0 &&
      this._procIk.getMinFootY() <= lad.minY + 0.42 &&
      this._posY <= lad.minY + 0.28
    ) {
      this._procIk.startLadderDismount(lad);
      this.setClip('ladder_dismount', 'Climb Base Pose', true);
      this._activeSurfaceAlign = undefined;
      this._activeIkTargets = this._procIk.updateLadderDismount(dt, lad, 0);
      return this.result(false);
    }
    return this.result(false);
  }

  private updateLadderDismount(inp: ClimbUpdateInput): ClimbUpdateResult {
    const lad = this._ladder;
    if (!lad) return this.exitTo(true, 0, 0, 0, 0.3);
    this._clipTime += inp.dt;
    const t = clamp(this._clipTime / 0.36, 0, 1);

    this.syncFromProcIk(this._procIk.updateLadderDismount(inp.dt, lad, t));
    if (t >= 1) {
      this._posY = lad.minY;
      return this.exitTo(true, 0, 0, 0, 0.38);
    }
    return this.result(false);
  }

  private result(transitioned: boolean): ClimbUpdateResult {
    return {
      active: true,
      mode: this._mode,
      posX: this._posX,
      posY: this._posY,
      posZ: this._posZ,
      yaw: this._yaw,
      clipName: this._clipName,
      clipTime: this._clipTime,
      transitioned,
      ikTargets: this._activeIkTargets,
      surfaceAlign: this._activeSurfaceAlign,
    };
  }
}
