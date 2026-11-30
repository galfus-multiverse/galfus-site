import type { ActionClipLibrary } from './actionClipPlayer';
import { ClimbController } from './climbController';
import type { FootIkSolver } from './footIk';
import type { HumanoidRig } from './humanoidRig';
import { PoseInertializer } from './inertializer';
import {
  clamp,
  expAlpha,
  moveTowards,
  nlerpQuatAt,
  normalizeAngle,
  smoothstep,
  TWO_PI
} from './mathUtils';
import type { MotionNeuralModels } from './mlp';
import type { LocomotionWorldQuery } from './types';

export type ControlMode = 'direct' | 'beacon';

export interface MotionMatcherInput {
  /** World-space desired direction/movement when in 'direct' mode, or beacon velocity in 'beacon' mode. */
  moveX: number;
  moveZ: number;
  cameraForwardYaw: number;
  run: boolean;
  sprint: boolean;
  strafeMode: boolean;
  controlMode: ControlMode;
  jumpPressed?: boolean;
  dodgePressed?: boolean;
  interactPressed?: boolean;
  dropPressed?: boolean;
  climbUp?: number;
  climbRight?: number;
}

export type AirState =
  | 'grounded'
  | 'jump'
  | 'running_jump'
  | 'big_jump'
  | 'fall'
  | 'land_soft'
  | 'land_roll'
  | 'land_hard'
  | 'dodge';

export interface NeuralMotionSnapshot {
  speed: number;
  inferenceMs: number;
  phaseDeg: number;
  leftContact: boolean;
  rightContact: boolean;
  footIkEnabled: boolean;
  controlMode: ControlMode;
  strafeMode: boolean;
  airState: AirState;
  climbState: string;
}

const TRAJ_TIMES = [0.2, 0.4, 0.6];

/** Continuous distance -> speed curve for Beacon Chase, capped cleanly by the active gait maxSpeed. */
function beaconChaseSpeed(dist: number, maxSpeed: number): number {
  if (dist <= 0.3) return 0;
  let spd: number;
  if (dist < 1.2) {
    spd = 1.85 * smoothstep(0.3, 1.2, dist);
  } else if (dist < 2.8) {
    spd = 1.85 + (5.2 - 1.85) * smoothstep(1.2, 2.8, dist);
  } else {
    spd = 5.2 + (12.0 - 5.2) * smoothstep(2.8, 6.2, dist);
  }
  return Math.min(maxSpeed, spd);
}

/**
 * Maps world forward speed [0..12 m/s] into PhaseNet's trained domain [0..6.4 m/s]:
 *   0..1.85 m/s -> Walking (0..1.85)
 *   1.85..4.2 m/s -> Slow Run (1.85..4.1)
 *   4.2..7.0+ m/s -> Fast Run (4.1..6.4, full Fast Run pose from 7.0 m/s up to 12.0 m/s!)
 */
function mapForwardSpeedToNeural(worldSpeed: number): number {
  if (worldSpeed <= 1.85) return Math.max(0, worldSpeed);
  if (worldSpeed <= 4.2) {
    return 1.85 + ((worldSpeed - 1.85) / (4.2 - 1.85)) * (4.1 - 1.85);
  }
  return Math.min(6.4, 4.1 + ((worldSpeed - 4.2) / (7.0 - 4.2)) * (6.4 - 4.1));
}

/**
 * Phase-Conditioned Neural Locomotion Controller (AI4Animation / PFNN-inspired)
 * + Safe Anatomical Two-Bone Foot IK.
 *
 * Uses an explicit unit-circle phase clock (sin(phi), cos(phi)) advanced by the network's
 * predicted phase frequency omega, giving zero autoregressive drift, continuous speed/direction
 * interpolation, and single-pass ~0.15ms inference!
 */
export class NeuralMotionMatcher {
  private readonly _models: MotionNeuralModels;
  private readonly _actionClips?: ActionClipLibrary;
  private readonly _climb?: ClimbController;
  private readonly _getGroundHeight: (x: number, z: number, currentY: number) => number;
  private readonly _resolveWallCollisions?: (
    x: number,
    z: number,
    y: number,
    vx: number,
    vz: number
  ) => [number, number, number, number];
  private _rig: HumanoidRig;
  private readonly _thighIndices: Set<number>;
  private readonly _kneeIndices: Set<number>;
  private readonly _armIndices: Set<number>;
  private readonly _inertializer: PoseInertializer;
  private readonly _footIk: FootIkSolver;
  private readonly _onSnapshot?: (snapshot: NeuralMotionSnapshot) => void;
  private readonly _numJoints: number;

  // Neural I/O scratch buffers (zero GC allocation per frame)
  private readonly _inputNorm: Float32Array;
  private readonly _outputNorm: Float32Array;
  private readonly _hipsPos = new Float32Array(3);
  private readonly _jointQuats: Float32Array;
  private readonly _idleQuats: Float32Array;
  // Inertialized + smoothed pose output buffers (eliminates snaps & high-frequency vibration)
  private readonly _inertHips = new Float32Array(3);
  private readonly _inertQuats: Float32Array;
  private readonly _smoothHips = new Float32Array(3);
  private readonly _smoothQuats: Float32Array;
  // Smoothed neural conditioning inputs & regime hysteresis (prevents boundary oscillation)
  private _smoothLocalVx = 0;
  private _smoothLocalVz = 0;
  private readonly _smoothTraj = new Float32Array(6);
  private _smoothOmega = 0;
  private _smoothStrideScale = 1.0;
  private _lockedRegime: 'forward' | 'backward' | 'strafe' = 'forward';
  private _wasMoving = false;
  private _turnInPlaceDir = 0;

  // Phase clock & metrics
  private _phase = 0; // radians [0, 2pi)
  private _hudTimer = 0;
  private _lastInferenceMs = 0;
  private _leftContact = true;
  private _rightContact = true;

  // World state
  private _posX = 0;
  private _posY = 0;
  private _posZ = 0;
  private _velX = 0;
  private _velY = 0;
  private _velZ = 0;
  private _isGrounded = true;
  private _jumpStartY = 0;
  private _airState: AirState = 'grounded';
  private _actionClipName = '';
  private _actionTime = 0;
  private _actionSpeed = 1.0;
  private _jumpCooldown = 0;
  private _dodgeCooldown = 0;
  private _consumedDodge = false;
  private _consumedJump = false;
  private _dodgeDirX = 0;
  private _dodgeDirZ = 1;
  private _dodgePeakSpeed = 7.4;
  private _dodgeDuration = 0.9;
  private readonly _gravity = 21.0;
  private _yaw = 0;
  private _lean = 0;
  private _pitch = 0;
  private _torsoTwist = 0;
  private _angularVelocity = 0;
  private _beaconX = 0;
  private _beaconZ = 0;

  readonly trajectoryWorld: [number, number][] = [
    [0, 0],
    [0, 0],
    [0, 0]
  ];

  constructor(
    rig: HumanoidRig,
    models: MotionNeuralModels,
    footIk: FootIkSolver,
    onSnapshot?: (snapshot: NeuralMotionSnapshot) => void,
    actionClips?: ActionClipLibrary,
    world?: LocomotionWorldQuery
  ) {
    this._rig = rig;
    this._models = models;
    this._actionClips = actionClips;
    this._climb = world && actionClips ? new ClimbController(world, actionClips) : undefined;
    this._getGroundHeight = world?.getGroundHeight ?? (() => 0);
    this._resolveWallCollisions = world?.resolveWallCollisions;
    this._footIk = footIk;
    this._onSnapshot = onSnapshot;
    this._numJoints = models.manifest.numJoints;

    const resolveSet = (names: string[]) =>
      new Set(names.map((n) => models.manifest.jointNames.indexOf(n)).filter((i) => i >= 0));
    this._thighIndices = resolveSet(['leftUpperLeg', 'rightUpperLeg']);
    this._kneeIndices = resolveSet(['leftLowerLeg', 'rightLowerLeg']);
    this._armIndices = resolveSet(['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm']);

    this._inertializer = new PoseInertializer(this._numJoints);
    this._inputNorm = new Float32Array(models.manifest.inputDim);
    this._outputNorm = new Float32Array(models.manifest.outputDim);
    this._jointQuats = new Float32Array(this._numJoints * 4);
    this._idleQuats = new Float32Array(this._numJoints * 4);
    this._inertQuats = new Float32Array(this._numJoints * 4);
    this._smoothQuats = new Float32Array(this._numJoints * 4);

    // Initialize in Standing Idle pose and cache it as the Stride Warping neutral reference
    this.evaluatePhaseNet(0, 0, 0, this._smoothTraj);
    this._idleQuats.set(this._jointQuats);
    this._inertHips.set(this._hipsPos);
    this._inertQuats.set(this._jointQuats);
    this._smoothHips.set(this._hipsPos);
    this._smoothQuats.set(this._jointQuats);
    this.applyPoseToSkeleton(this._smoothHips, this._smoothQuats);
  }

  /** Hot-swaps the bound character rig at runtime while preserving position, velocity & pose state! */
  bindRig(rig: HumanoidRig): void {
    this._rig = rig;
    this._footIk.bindRig(rig);
    const sy = Math.sin(this._yaw * 0.5);
    const cy = Math.cos(this._yaw * 0.5);
    const vs = this._rig.visualScale;
    this._rig.rootModel.setTRS([this._posX, this._posY, this._posZ], [0, sy, 0, cy], [vs, vs, vs]);
    this.applyPoseToSkeleton(this._smoothHips, this._smoothQuats);
  }

  get position(): [number, number, number] {
    if (this._climb?.active) {
      const m = this._rig.rootModel.localMatrix;
      return [m[12]!, m[13]!, m[14]!];
    }
    return [this._posX, this._posY, this._posZ];
  }

  get airState(): AirState {
    return this._airState;
  }

  /** True if the last update() tick consumed a buffered dodgePressed input. */
  get consumedDodge(): boolean {
    return this._consumedDodge;
  }

  /** True if the last update() tick consumed a buffered jumpPressed input. */
  get consumedJump(): boolean {
    return this._consumedJump;
  }

  get yaw(): number {
    return this._yaw;
  }

  get beaconPosition(): [number, number, number] {
    return [this._beaconX, 0, this._beaconZ];
  }

  setBeaconPosition(x: number, z: number): void {
    this._beaconX = clamp(x, -26, 26);
    this._beaconZ = clamp(z, -26, 26);
  }

  private enterAirState(next: AirState, clipName = '', speedScale = 1.0): void {
    this._airState = next;
    this._actionClipName = clipName;
    this._actionTime = 0;
    this._actionSpeed = speedScale;
    // Sample frame 0 of target clip (or keep current PhaseNet pose if returning to grounded)
    // and trigger C1-smooth PoseInertializer transition!
    if (clipName && this._actionClips) {
      this._actionClips.sample(clipName, 0, this._hipsPos, this._jointQuats);
    }
    this._inertializer.triggerTransition(
      this._smoothHips,
      this._smoothQuats,
      this._hipsPos,
      this._jointQuats
    );
  }

  update(dt: number, input: MotionMatcherInput): void {
    this._consumedDodge = false;
    this._consumedJump = false;
    if (dt <= 0) return;

    // 0. Parkour & Climbing Controller (Ledges, Climbable Wall, Vertical Ladders)
    if (this._climb && this._actionClips) {
      const wasClimbing = this._climb.active;
      const prevMode = this._climb.mode;
      const res = this._climb.update({
        dt,
        forward: input.climbUp ?? 0,
        right: input.climbRight ?? 0,
        jumpPressed: Boolean(input.jumpPressed),
        interactPressed: Boolean(input.interactPressed),
        dropPressed: Boolean(input.dropPressed),
        isGrounded: this._isGrounded,
        posX: this._posX,
        posY: this._posY,
        posZ: this._posZ,
        velY: this._velY,
        yaw: this._yaw,
        charHeight: this._rig.targetHeight
      });

      if (input.jumpPressed && wasClimbing && (res.mode !== prevMode || Boolean(res.exit))) {
        this._consumedJump = true;
      }

      if (res.active) {
        const t0 = performance.now();
        this._posX = res.posX;
        this._posY = res.posY;
        this._posZ = res.posZ;
        this._yaw = res.yaw;
        this._velX = 0;
        this._velY = 0;
        this._velZ = 0;
        this._lean = 0;
        this._pitch = 0;
        this._angularVelocity = 0;
        this._isGrounded = false;
        this._airState = 'grounded';
        this._beaconX = this._posX;
        this._beaconZ = this._posZ;
        for (let i = 0; i < 3; i++) {
          this.trajectoryWorld[i]![0] = this._posX;
          this.trajectoryWorld[i]![1] = this._posZ;
        }

        this._actionClips.sample(res.clipName, res.clipTime, this._hipsPos, this._jointQuats);
        this._leftContact = false;
        this._rightContact = false;
        this._lastInferenceMs = performance.now() - t0;

        if (res.transitioned) {
          this._inertializer.triggerTransition(
            this._smoothHips,
            this._smoothQuats,
            this._hipsPos,
            this._jointQuats
          );
        }

        this._inertializer.updateAndApply(
          dt,
          0.09,
          this._hipsPos,
          this._jointQuats,
          this._inertHips,
          this._inertQuats
        );
        const poseAlpha = expAlpha(18, dt);
        for (let i = 0; i < 3; i++) {
          this._smoothHips[i] =
            this._smoothHips[i]! + (this._inertHips[i]! - this._smoothHips[i]!) * poseAlpha;
        }
        for (let j = 0; j < this._numJoints; j++) {
          const o = j * 4;
          nlerpQuatAt(this._smoothQuats, o, this._inertQuats, o, poseAlpha, this._smoothQuats, o);
        }

        const sy = Math.sin(this._yaw * 0.5);
        const cy = Math.cos(this._yaw * 0.5);
        const vs = this._rig.visualScale;
        this._rig.rootModel.setTRS([this._posX, this._posY, this._posZ], [0, sy, 0, cy], [vs, vs, vs]);
        this.applyPoseToSkeleton(this._smoothHips, this._smoothQuats);
        if (res.surfaceAlign) {
          this._footIk.alignRootToClimbSurface(res.surfaceAlign, dt);
        }
        if (res.ikTargets) {
          this._footIk.solveClimbLimbs(res.ikTargets);
        } else {
          this._footIk.solve(
            dt,
            false,
            false,
            (fx, fz) => this._getGroundHeight(fx, fz, this._posY + 0.45),
            this._posY,
            false
          );
        }

        this._hudTimer += dt;
        if (this._hudTimer >= 0.08) {
          this._hudTimer = 0;
          this._onSnapshot?.({
            speed: 0,
            inferenceMs: this._lastInferenceMs,
            phaseDeg: (this._phase * 180) / Math.PI,
            leftContact: false,
            rightContact: false,
            footIkEnabled: this._footIk.enabled,
            controlMode: input.controlMode,
            strafeMode: input.strafeMode,
            airState: this._airState,
            climbState: res.mode.toUpperCase()
          });
        }
        return;
      }

      if (res.exit) {
        this._footIk.resetLocks();
        this._posX = res.posX;
        this._posY = res.posY;
        this._posZ = res.posZ;
        this._yaw = res.yaw;
        this._velX = res.exit.vx;
        this._velY = res.exit.vy;
        this._velZ = res.exit.vz;
        this._beaconX = this._posX;
        this._beaconZ = this._posZ;
        this._isGrounded = res.exit.grounded;
        this._jumpStartY = this._posY;
        if (res.exit.grounded) {
          this._airState = 'grounded';
          this._smoothLocalVx = 0;
          this._smoothLocalVz = 0;
          this._smoothTraj.fill(0);
          this.evaluatePhaseNet(this._phase, 0, 0, this._smoothTraj);
          this._inertializer.triggerTransition(
            this._smoothHips,
            this._smoothQuats,
            this._hipsPos,
            this._jointQuats
          );
        } else {
          this.enterAirState('fall', 'Falling Idle', 1.0);
        }
      }
    }

    // 1. Desired velocity from Beacon Chase or Direct WASD
    let desiredVx = 0;
    let desiredVz = 0;
    const maxSpeed = input.sprint ? 12.0 : input.run ? 5.2 : 1.85;

    const inputLen = Math.hypot(input.moveX, input.moveZ);
    const hasInput = inputLen > 0.05;
    const inDirX = hasInput ? input.moveX / inputLen : 0;
    const inDirZ = hasInput ? input.moveZ / inputLen : 0;

    if (input.controlMode === 'beacon') {
      if (hasInput) {
        const beaconSpeed = input.sprint ? 22.0 : input.run ? 14.5 : 8.5;
        let bx = this._beaconX + inDirX * beaconSpeed * dt;
        let bz = this._beaconZ + inDirZ * beaconSpeed * dt;

        // When steering sharply against the current beacon offset, bleed off stale lead
        // so direction changes are instantaneous and agile instead of dragging an old beacon!
        let offX = bx - this._posX;
        let offZ = bz - this._posZ;
        const offDist = Math.hypot(offX, offZ);
        if (offDist > 0.25) {
          const align = (offX * inDirX + offZ * inDirZ) / offDist;
          if (align < 0.35) {
            const bleed = expAlpha(8.5, dt);
            offX *= 1 - bleed;
            offZ *= 1 - bleed;
          }
          // Dynamic max lead matched to active gait (Walk 1.35m | Slow Run 2.85m | Sprint 6.2m)
          const maxLead = input.sprint ? 6.2 : input.run ? 2.85 : 1.35;
          const clampedDist = Math.hypot(offX, offZ);
          if (clampedDist > maxLead) {
            const s = maxLead / clampedDist;
            offX *= s;
            offZ *= s;
          }
          bx = this._posX + offX;
          bz = this._posZ + offZ;
        }

        this._beaconX = clamp(bx, -26, 26);
        this._beaconZ = clamp(bz, -26, 26);
      } else if (!this._isGrounded || this._airState !== 'grounded') {
        // Releasing movement keys while airborne or during landing/roll zeros the beacon intention
        this._beaconX = this._posX;
        this._beaconZ = this._posZ;
      } else {
        // Releasing movement keys on the ground quickly retracts the beacon back to the character
        // so she decelerates cleanly in ~1 step instead of running far on her own!
        const retract = expAlpha(10.0, dt);
        this._beaconX += (this._posX - this._beaconX) * retract;
        this._beaconZ += (this._posZ - this._beaconZ) * retract;
      }

      const toX = this._beaconX - this._posX;
      const toZ = this._beaconZ - this._posZ;
      const dist = Math.hypot(toX, toZ);
      const chaseSpeed = beaconChaseSpeed(dist, maxSpeed);
      if (chaseSpeed > 0.05 && dist > 1e-4) {
        desiredVx = (toX / dist) * chaseSpeed;
        desiredVz = (toZ / dist) * chaseSpeed;
      }
    } else {
      if (hasInput) {
        desiredVx = inDirX * maxSpeed;
        desiredVz = inDirZ * maxSpeed;
        this._beaconX = this._posX + inDirX * Math.min(2.8, maxSpeed * 0.55);
        this._beaconZ = this._posZ + inDirZ * Math.min(2.8, maxSpeed * 0.55);
      } else {
        this._beaconX = this._posX;
        this._beaconZ = this._posZ;
      }
    }

    // 2. Smooth speed-dependent facing yaw & banking lean
    const desiredSpd = Math.hypot(desiredVx, desiredVz);
    const currentSpd = Math.hypot(this._velX, this._velZ);
    const turnRefSpd = Math.max(desiredSpd, currentSpd);
    // Continuous max turn rate: nimble at walk (8.0 rad/s) -> tight athletic at slow run (5.6) -> agile curve at 12 m/s sprint (3.6)
    let freeMaxTurn = 8.0;
    if (turnRefSpd > 5.2) {
      const tFast = Math.min(1, (turnRefSpd - 5.2) / (12.0 - 5.2));
      freeMaxTurn = 5.6 + (3.6 - 5.6) * tFast;
    } else if (turnRefSpd > 1.85) {
      const tSlow = Math.min(1, (turnRefSpd - 1.85) / (5.2 - 1.85));
      freeMaxTurn = 8.0 + (5.6 - 8.0) * tSlow;
    }

    let lockedRegime: 'forward' | 'backward' | 'strafe' = 'forward';
    let turnInPlaceActive = false;

    if (input.strafeMode) {
      // Hysteresis deadbands for Forward / Backward / Pure Strafe regimes so boundary angles never vibrate
      const camCos = Math.cos(input.cameraForwardYaw);
      const camSin = Math.sin(input.cameraForwardYaw);
      const camFwdSpd = desiredVx * camSin + desiredVz * camCos;
      const camSideSpd = Math.abs(desiredVx * camCos - desiredVz * camSin);

      if (desiredSpd <= 0.15) {
        lockedRegime = 'forward';
      } else if (
        this._lockedRegime === 'backward' &&
        camFwdSpd < 0.1 &&
        Math.abs(camFwdSpd) >= camSideSpd * 0.3
      ) {
        lockedRegime = 'backward';
      } else if (
        this._lockedRegime === 'forward' &&
        camFwdSpd > -0.1 &&
        camFwdSpd >= camSideSpd * 0.3
      ) {
        lockedRegime = 'forward';
      } else if (camFwdSpd < -0.35 && Math.abs(camFwdSpd) >= camSideSpd * 0.55) {
        lockedRegime = 'backward';
      } else if (camFwdSpd > 0.35 && camFwdSpd >= camSideSpd * 0.55) {
        lockedRegime = 'forward';
      } else {
        lockedRegime = 'strafe';
      }

      let targetYaw = input.cameraForwardYaw;
      let desiredTorsoTwist = 0;
      const isIdleLocked =
        this._isGrounded &&
        this._airState === 'grounded' &&
        desiredSpd <= 0.15 &&
        currentSpd < 0.28;

      if (desiredSpd > 0.15) {
        this._turnInPlaceDir = 0;
        const moveYaw = Math.atan2(desiredVx, desiredVz);
        if (lockedRegime === 'forward') {
          // Align FRONT with forward/diagonal travel direction (clamped to +/-48 deg) -> pure Forward gait!
          const fwdOffset = Math.max(
            -0.84,
            Math.min(0.84, normalizeAngle(moveYaw - input.cameraForwardYaw))
          );
          targetYaw = normalizeAngle(input.cameraForwardYaw + fwdOffset);
        } else if (lockedRegime === 'backward') {
          // Align BACK with backward/diagonal travel direction (clamped to +/-48 deg) -> pure Backward gait!
          const backAlignedFrontYaw = normalizeAngle(moveYaw + Math.PI);
          const backOffset = Math.max(
            -0.84,
            Math.min(0.84, normalizeAngle(backAlignedFrontYaw - input.cameraForwardYaw))
          );
          targetYaw = normalizeAngle(input.cameraForwardYaw + backOffset);
        } else {
          // Pure lateral strafe: angle hips ~28 deg toward travel direction so legs never collide,
          // and counter-twist the upper spine back toward the locked aim direction!
          const strafeOffset = Math.max(
            -0.48,
            Math.min(0.48, normalizeAngle(moveYaw - input.cameraForwardYaw))
          );
          targetYaw = normalizeAngle(input.cameraForwardYaw + strafeOffset);
          desiredTorsoTwist = -strafeOffset * 0.85;
        }
      } else if (isIdleLocked) {
        // AAA Turn-In-Place:
        // 1. Keep hips planted while torso twists smoothly toward the camera aim up to +/-58 deg.
        // 2. Once aim exceeds 58 deg, trigger in-place pivot stepping so hips & feet step around
        //    underneath the aimed torso until aligned (< 6 deg)!
        const aimDelta = normalizeAngle(input.cameraForwardYaw - this._yaw);
        const TURN_TRIGGER_RAD = 1.01; // ~58 deg
        const TURN_STOP_RAD = 0.1; // ~6 deg
        if (this._turnInPlaceDir === 0) {
          if (Math.abs(aimDelta) > TURN_TRIGGER_RAD) {
            this._turnInPlaceDir = aimDelta > 0 ? 1 : -1;
          }
        } else if (Math.abs(aimDelta) < TURN_STOP_RAD) {
          this._turnInPlaceDir = 0;
        } else if (Math.abs(aimDelta) > 0.35 && Math.sign(aimDelta) !== this._turnInPlaceDir) {
          this._turnInPlaceDir = aimDelta > 0 ? 1 : -1;
        }

        if (this._turnInPlaceDir !== 0) {
          turnInPlaceActive = true;
          targetYaw = input.cameraForwardYaw;
        } else {
          // Planted hips: only upper body twists toward camera!
          targetYaw = this._yaw;
        }
        desiredTorsoTwist = Math.max(-1.05, Math.min(1.05, aimDelta));
      } else {
        this._turnInPlaceDir = 0;
      }
      this._torsoTwist += (desiredTorsoTwist - this._torsoTwist) * expAlpha(isIdleLocked ? 14 : 10, dt);

      // Cap backward speed to Slow Run (4.2 m/s) and pure lateral strafe to 4.5 m/s
      if (lockedRegime === 'backward' && desiredSpd > 4.2) {
        const s = 4.2 / desiredSpd;
        desiredVx *= s;
        desiredVz *= s;
      } else if (lockedRegime === 'strafe' && desiredSpd > 4.5) {
        const s = 4.5 / desiredSpd;
        desiredVx *= s;
        desiredVz *= s;
      }

      if (this._isGrounded && this._airState !== 'dodge') {
        const diff = normalizeAngle(targetYaw - this._yaw);
        const turnRate = turnInPlaceActive
          ? Math.abs(diff) > 1.7
            ? 7.2
            : 4.8
          : 12.5;
        const step = Math.sign(diff) * Math.min(Math.abs(diff), turnRate * dt);
        this._yaw = normalizeAngle(this._yaw + step);
        this._angularVelocity = step / Math.max(1e-4, dt);
        if (turnInPlaceActive) {
          // Re-sync torso twist to remaining delta after hips step so chest stays locked on crosshair!
          const remDelta = normalizeAngle(input.cameraForwardYaw - this._yaw);
          this._torsoTwist = Math.max(-1.05, Math.min(1.05, remDelta));
        }
      } else {
        this._angularVelocity = 0;
      }
    } else if (!this._isGrounded || this._airState === 'dodge') {
      // Freeze facing yaw while airborne or dodging so intention cannot spin the character mid-action
      this._turnInPlaceDir = 0;
      this._angularVelocity = 0;
      this._torsoTwist += (0 - this._torsoTwist) * expAlpha(10, dt);
    } else if (desiredSpd > 0.2) {
      this._turnInPlaceDir = 0;
      this._torsoTwist += (0 - this._torsoTwist) * expAlpha(10, dt);
      const targetYaw = Math.atan2(desiredVx, desiredVz);
      const diff = normalizeAngle(targetYaw - this._yaw);
      const desiredAngVel = Math.max(-freeMaxTurn, Math.min(freeMaxTurn, diff * 9.0));
      this._angularVelocity = moveTowards(this._angularVelocity, desiredAngVel, 24.0 * dt);
      const step = this._angularVelocity * dt;
      if (Math.abs(step) >= Math.abs(diff) && Math.sign(step) === Math.sign(diff)) {
        this._yaw = targetYaw;
        this._angularVelocity = 0;
      } else {
        this._yaw = normalizeAngle(this._yaw + step);
      }
    } else {
      this._turnInPlaceDir = 0;
      this._angularVelocity = moveTowards(this._angularVelocity, 0, 22.0 * dt);
      this._torsoTwist += (0 - this._torsoTwist) * expAlpha(10, dt);
    }

    // 3. Agile world velocity, acceleration, vertical jump/fall physics & position
    const prevVelX = this._velX;
    const prevVelZ = this._velZ;

    // 3a. Tick post-landing & dodge cooldowns
    if (this._isGrounded && this._jumpCooldown > 0) {
      this._jumpCooldown = Math.max(0, this._jumpCooldown - dt);
    }
    if (this._dodgeCooldown > 0) {
      this._dodgeCooldown = Math.max(0, this._dodgeCooldown - dt);
    }

    // 3a-bis. Trigger Dodge / Roll (Ctrl / V) when grounded & ready
    if (
      input.dodgePressed &&
      this._isGrounded &&
      this._actionClips &&
      this._dodgeCooldown <= 0 &&
      (this._airState === 'grounded' || this._airState === 'land_soft')
    ) {
      const curSpd = Math.hypot(this._velX, this._velZ);
      let clipName = 'Stand To Roll';
      let playSpeed = 1.35;
      let peakSpeed = 7.4;
      let dirX = Math.sin(this._yaw);
      let dirZ = Math.cos(this._yaw);

      if (input.strafeMode) {
        // Locked / Aim mode:
        // - Forward & forward-diagonals (W, W+A, W+D): Roll aligned with movement direction
        // - Backward, backward-diagonals (S, S+A, S+D) & neutral: Standing Dodge Backward rotated to match the backward diagonal (+/-48 deg)
        // - Pure lateral (A, D): Standing Dodge Left / Right keeping aim locked
        const cFwdX = Math.sin(input.cameraForwardYaw);
        const cFwdZ = Math.cos(input.cameraForwardYaw);
        const cLeftX = Math.cos(input.cameraForwardYaw);
        const cLeftZ = -Math.sin(input.cameraForwardYaw);
        const inFwd = hasInput ? (input.moveX * cFwdX + input.moveZ * cFwdZ) / inputLen : 0;
        const inLeft = hasInput ? (input.moveX * cLeftX + input.moveZ * cLeftZ) / inputLen : 0;

        this._torsoTwist = 0;

        if (inFwd > 0.35) {
          // Forward or forward-diagonal -> Roll toward movement direction
          const fastRoll = curSpd >= 3.2;
          clipName = fastRoll ? 'Sprinting Forward Roll' : 'Stand To Roll';
          playSpeed = fastRoll ? 1.3 : 1.35;
          peakSpeed = fastRoll ? Math.min(11.8, Math.max(8.8, curSpd * 1.12)) : 7.4;
          dirX = input.moveX / inputLen;
          dirZ = input.moveZ / inputLen;
          this._yaw = Math.atan2(dirX, dirZ);
        } else if (Math.abs(inFwd) <= 0.35 && Math.abs(inLeft) > 0.35) {
          // Pure lateral (A / D) -> Standing Dodge Left / Right
          const isLeft = inLeft > 0;
          clipName = isLeft ? 'Standing Dodge Left' : 'Standing Dodge Right';
          playSpeed = 1.35;
          peakSpeed = 7.6;
          dirX = isLeft ? cLeftX : -cLeftX;
          dirZ = isLeft ? cLeftZ : -cLeftZ;
          this._yaw = input.cameraForwardYaw;
        } else {
          // Neutral, S, or backward-diagonal (S+A / S+D) -> Standing Dodge Backward aligned to the backward diagonal!
          clipName = 'Standing Dodge Backward';
          playSpeed = 1.4;
          peakSpeed = 7.4;
          if (hasInput) {
            dirX = input.moveX / inputLen;
            dirZ = input.moveZ / inputLen;
            const backAlignedFrontYaw = normalizeAngle(Math.atan2(dirX, dirZ) + Math.PI);
            const backOffset = Math.max(
              -0.84,
              Math.min(0.84, normalizeAngle(backAlignedFrontYaw - input.cameraForwardYaw))
            );
            this._yaw = normalizeAngle(input.cameraForwardYaw + backOffset);
          } else {
            dirX = -cFwdX;
            dirZ = -cFwdZ;
            this._yaw = input.cameraForwardYaw;
          }
        }
      } else {
        // Free mode: align immediately with WASD direction (or current facing) and roll!
        if (hasInput) {
          dirX = input.moveX / inputLen;
          dirZ = input.moveZ / inputLen;
          this._yaw = Math.atan2(dirX, dirZ);
        }
        const fastRoll = curSpd >= 3.5;
        clipName = fastRoll ? 'Sprinting Forward Roll' : 'Stand To Roll';
        playSpeed = fastRoll ? 1.3 : 1.35;
        peakSpeed = fastRoll ? Math.min(12.2, Math.max(8.8, curSpd * 1.12)) : 7.4;
      }

      const clipDur = this._actionClips.getClip(clipName)?.duration ?? 1.0;
      this._dodgeDirX = dirX;
      this._dodgeDirZ = dirZ;
      this._dodgePeakSpeed = peakSpeed;
      this._dodgeDuration = clipDur;
      this._dodgeCooldown = clipDur / playSpeed + 0.14;
      this._velX = dirX * peakSpeed * 0.78;
      this._velZ = dirZ * peakSpeed * 0.78;
      this._consumedDodge = true;
      this.enterAirState('dodge', clipName, playSpeed);
    }

    const canJumpFromRecovery =
      this._jumpCooldown <= 0 &&
      this._airState !== 'land_hard' &&
      this._airState !== 'land_roll' &&
      this._airState !== 'dodge';
    if (
      input.jumpPressed &&
      this._isGrounded &&
      this._actionClips &&
      canJumpFromRecovery
    ) {
      this._consumedJump = true;
      const launchSpd = Math.hypot(this._velX, this._velZ);
      const fwdLaunchSpd = this._velX * Math.sin(this._yaw) + this._velZ * Math.cos(this._yaw);
      const isMovingForward =
        !(input.strafeMode && lockedRegime === 'backward') && fwdLaunchSpd > 1.0;

      this._isGrounded = false;
      this._jumpStartY = this._posY;

      if (isMovingForward && launchSpd > 7.5) {
        // High-speed forward Sprint -> acrobatic Big Jump!
        this._velY = 10.6;
        const boost = Math.min(12.5, launchSpd * 1.04) / Math.max(1e-4, launchSpd);
        this._velX *= boost;
        this._velZ *= boost;
        this.enterAirState('big_jump', 'Big Jump', 1.05);
      } else if (isMovingForward && launchSpd >= 2.8) {
        // Forward Running -> athletic Running Jump!
        this._velY = 8.4;
        this.enterAirState('running_jump', 'Running Jump', 1.08);
      } else {
        // Standing, Walking, Strafing, or Running Backward -> crisp vertical Jump (never forward Big Jump)!
        this._velY = 7.6;
        this.enterAirState('jump', 'Jumping', 1.0);
      }
    }

    // 3b. Horizontal velocity update (pure ballistic inertia in air; grounded roll/hard-land/locomotion)
    if (!this._isGrounded) {
      // Pure ballistic trajectory: intention does NOT steer or move the character while airborne!
    } else if (this._airState === 'land_hard') {
      // Heavy impact brakes horizontal movement
      this._velX = moveTowards(this._velX, 0, 20.0 * dt);
      this._velZ = moveTowards(this._velZ, 0, 20.0 * dt);
    } else if (this._airState === 'dodge') {
      // Snappy bell-curve dodge/roll impulse that preserves Sprint/Run momentum when the player keeps moving!
      const t = Math.max(0, Math.min(1, this._actionTime / Math.max(0.2, this._dodgeDuration)));
      const burst = Math.sin(Math.pow(t, 0.72) * Math.PI);
      const isForwardRoll =
        this._actionClipName === 'Sprinting Forward Roll' || this._actionClipName === 'Stand To Roll';
      const carrySpd = isForwardRoll && hasInput ? maxSpeed : 0;
      const bellSpd = this._dodgePeakSpeed * (0.18 + 0.82 * burst);
      const tgtSpd = t > 0.4 ? Math.max(bellSpd, carrySpd) : Math.max(bellSpd, carrySpd * 0.85);
      this._velX = moveTowards(this._velX, this._dodgeDirX * tgtSpd, 32.0 * dt);
      this._velZ = moveTowards(this._velZ, this._dodgeDirZ * tgtSpd, 32.0 * dt);
      // Keep intention beacon ahead in the desired travel direction so Beacon Chase never brakes after a roll
      const beaconLead = hasInput ? Math.min(5.2, maxSpeed * 0.45) : 0.4;
      const bDirX = hasInput && t > 0.45 ? inDirX : this._dodgeDirX;
      const bDirZ = hasInput && t > 0.45 ? inDirZ : this._dodgeDirZ;
      this._beaconX = this._posX + bDirX * beaconLead;
      this._beaconZ = this._posZ + bDirZ * beaconLead;
    } else if (this._airState === 'land_roll') {
      // Parkour roll carries forward momentum smoothly along facing direction
      const rollSpd = this._actionTime < 0.75 ? 5.2 : desiredSpd > 0.1 ? desiredSpd : 0;
      const rollVx = Math.sin(this._yaw) * rollSpd;
      const rollVz = Math.cos(this._yaw) * rollSpd;
      this._velX = moveTowards(this._velX, rollVx, 12.0 * dt);
      this._velZ = moveTowards(this._velZ, rollVz, 12.0 * dt);
    } else {
      // Use natural walk-launch acceleration (7.5 m/s^2) when starting a walk from rest so the root
      // never slides ahead of the first footstep; ramp immediately to 18 m/s^2 for run/sprint!
      const effDesiredSpd = Math.hypot(desiredVx, desiredVz);
      const isWalkStart = effDesiredSpd > 0.1 && effDesiredSpd <= 2.2 && currentSpd < 2.0;
      const accel = effDesiredSpd > 0.1 ? (isWalkStart ? 7.5 : 18.0) : 15.0;
      this._velX = moveTowards(this._velX, desiredVx, accel * dt);
      this._velZ = moveTowards(this._velZ, desiredVz, accel * dt);
    }

    const accelX = (this._velX - prevVelX) / dt;
    const accelZ = (this._velZ - prevVelZ) / dt;
    this._posX = Math.max(-28, Math.min(28, this._posX + this._velX * dt));
    this._posZ = Math.max(-28, Math.min(28, this._posZ + this._velZ * dt));

    // Resolve horizontal wall collisions against elevated platforms (grounded AND airborne)
    let wallBlocked = false;
    if (this._resolveWallCollisions) {
      const preX = this._posX;
      const preZ = this._posZ;
      const [rx, rz, rvx, rvz] = this._resolveWallCollisions(
        this._posX,
        this._posZ,
        this._posY,
        this._velX,
        this._velZ
      );
      this._posX = rx;
      this._posZ = rz;
      this._velX = rvx;
      this._velZ = rvz;
      const pushed = Math.hypot(rx - preX, rz - preZ);
      if (this._isGrounded && pushed > 1e-4) {
        wallBlocked = true;
        // Smoothly pull the intention beacon back toward the character when blocked against a wall
        // so the character stops trying to march into the wall!
        const decayAlpha = 1 - Math.exp(-(hasInput ? 4.5 : 8.5) * dt);
        this._beaconX += (this._posX - this._beaconX) * decayAlpha;
        this._beaconZ += (this._posZ - this._beaconZ) * decayAlpha;
      }
    }
    const speed = Math.hypot(this._velX, this._velZ);

    // 3c. Vertical physics (gravity & grounded ledge step-off; touchdown is finalized after pose update
    //     so both FEET and HANDS world positions can trigger immediate ground contact!)
    if (!this._isGrounded) {
      this._velY -= this._gravity * dt;
      this._posY += this._velY * dt;
    } else {
      const groundY = this._getGroundHeight(this._posX, this._posZ, this._posY);
      if (this._posY - groundY > 0.35 && this._actionClips) {
        // Walked/ran off a platform ledge -> enter Falling Idle!
        this._isGrounded = false;
        this._velY = 0;
        this._jumpStartY = this._posY;
        this.enterAirState('fall', 'Falling Idle', 1.0);
      } else {
        this._posY = moveTowards(this._posY, groundY, 12.0 * dt);
      }
    }

    // 4. Compute local velocity & future trajectory (+0.2s, +0.4s, +0.6s)
    //    Clamped to the network's trained velocity disk (vx in [-3.4, 3.4], vz in [-3.2, 6.4])
    //    so Locked/Strafe mode never extrapolates out-of-distribution.
    const cosY = Math.cos(this._yaw);
    const sinY = Math.sin(this._yaw);
    let localVx = this._velX * cosY - this._velZ * sinY;
    let localVz = this._velX * sinY + this._velZ * cosY;
    if (!input.strafeMode || lockedRegime === 'forward') {
      // Free mode OR Locked forward/forward-diagonal (front aligned within +/-48 deg) -> pure Forward gait!
      localVx = 0;
      localVz = mapForwardSpeedToNeural(speed);
    } else if (lockedRegime === 'backward') {
      // Back is procedurally aligned with the backward diagonal -> feed pure Backward to PhaseNet (no strafe blend)
      localVx = 0;
      localVz = -Math.min(3.2, speed);
    } else {
      // Pure lateral strafe -> feed full-strength Left/Right Strafe to PhaseNet (preserving speed despite hip angle)
      localVx = Math.abs(localVx) > 0.05 ? Math.sign(localVx) * Math.min(3.4, speed) : 0;
      localVz = 0;
    }

    const trajLocal: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    let simX = this._posX;
    let simZ = this._posZ;
    let simVx = this._velX;
    let simVz = this._velZ;
    let prevT = 0;

    for (let ti = 0; ti < 3; ti++) {
      const targetT = TRAJ_TIMES[ti]!;
      const stepDt = targetT - prevT;
      prevT = targetT;

      // In Beacon Chase, predict smooth deceleration as each future trajectory sphere nears the beacon
      let stepDesiredVx = desiredVx;
      let stepDesiredVz = desiredVz;
      if (input.controlMode === 'beacon') {
        const bToX = this._beaconX - simX;
        const bToZ = this._beaconZ - simZ;
        const bDist = Math.hypot(bToX, bToZ);
        const bSpd = beaconChaseSpeed(bDist, maxSpeed);
        if (bSpd > 0.05 && bDist > 1e-4) {
          stepDesiredVx = (bToX / bDist) * bSpd;
          stepDesiredVz = (bToZ / bDist) * bSpd;
        } else {
          stepDesiredVx = 0;
          stepDesiredVz = 0;
        }
      }

      const simAccel = Math.hypot(stepDesiredVx, stepDesiredVz) > 0.1 ? 15.5 : 13.5;
      simVx = moveTowards(simVx, stepDesiredVx, simAccel * stepDt);
      simVz = moveTowards(simVz, stepDesiredVz, simAccel * stepDt);
      simX += simVx * stepDt;
      simZ += simVz * stepDt;
      if (this._resolveWallCollisions) {
        const [wxCol, wzCol, wvx, wvz] = this._resolveWallCollisions(simX, simZ, this._posY, simVx, simVz);
        simX = wxCol;
        simZ = wzCol;
        simVx = wvx;
        simVz = wvz;
      }

      // Smoothly blend the visual yellow trajectory spheres so speed transitions glide cleanly
      const sphereAlpha = 1 - Math.exp(-12.0 * dt);
      this.trajectoryWorld[ti]![0] =
        this.trajectoryWorld[ti]![0]! + (simX - this.trajectoryWorld[ti]![0]!) * sphereAlpha;
      this.trajectoryWorld[ti]![1] =
        this.trajectoryWorld[ti]![1]! + (simZ - this.trajectoryWorld[ti]![1]!) * sphereAlpha;

      const wx = this.trajectoryWorld[ti]![0]! - this._posX;
      const wz = this.trajectoryWorld[ti]![1]! - this._posZ;
      let lx = wx * cosY - wz * sinY;
      let lz = wx * sinY + wz * cosY;
      if (!input.strafeMode || lockedRegime === 'forward') {
        lx = 0;
        lz = mapForwardSpeedToNeural(Math.hypot(wx, wz) / targetT) * targetT;
      } else if (lockedRegime === 'backward') {
        lx = 0;
        lz = -Math.min(3.2 * targetT, Math.hypot(wx, wz));
      } else {
        lx = Math.max(-3.4 * targetT, Math.min(3.4 * targetT, lx));
        lz = 0;
      }
      trajLocal[ti * 2] = lx;
      trajLocal[ti * 2 + 1] = lz;
    }

    // 5. Smooth neural conditioning inputs (glides across the 360-deg velocity disk instead of jumping).
    //    For super-slow walking or quick micro-taps (0.12..1.75 m/s), keep a FULL crisp Walking stride
    //    input (1.75 m/s + matching trajectory) so the feet clearly lift and step instead of dragging,
    //    while groundSyncedOmega scales the step cadence 1:1 to actual floor displacement!
    let condVx = localVx;
    let condVz = localVz;
    const rawLocalSpd = Math.hypot(localVx, localVz);
    const isStoppingToIdle =
      (desiredSpd <= 0.08 && speed < 0.22) || (wallBlocked && speed < 0.25);

    if (isStoppingToIdle) {
      // Only snap to pure (0, 0) Standing Idle once actually nearly stopped (< 0.22 m/s)
      // so quick taps / slow walking never collapse into dragged Standing Idle!
      condVx = 0;
      condVz = 0;
      this._smoothLocalVx = 0;
      this._smoothLocalVz = 0;
      this._smoothTraj.fill(0);
    } else if (rawLocalSpd > 0.1 && rawLocalSpd < 1.75) {
      const targetFloor = 1.75;
      const boost = targetFloor / rawLocalSpd;
      condVx *= boost;
      condVz *= boost;
      for (let i = 0; i < 6; i++) {
        trajLocal[i] = trajLocal[i]! * boost;
      }
    }

    if (!isStoppingToIdle) {
      // Fast conditioning catch-up when launching out of Idle so the first step lifts immediately without dragging;
      // smoother 6.5/s glide between running gears (Walk <-> Slow Run <-> Sprint)
      const condRate = !this._wasMoving && (desiredSpd > 0.08 || speed > 0.12) ? 18.0 : 6.5;
      const condAlpha = 1 - Math.exp(-condRate * dt);
      this._smoothLocalVx += (condVx - this._smoothLocalVx) * condAlpha;
      this._smoothLocalVz += (condVz - this._smoothLocalVz) * condAlpha;
      for (let i = 0; i < 6; i++) {
        this._smoothTraj[i] = this._smoothTraj[i]! + (trajLocal[i]! - this._smoothTraj[i]!) * condAlpha;
      }
    }

    // 6. Pose generation: ActionClipLibrary when airborne/landing, PhaseNet when grounded!
    const t0 = performance.now();
    if (this._airState !== 'grounded' && this._actionClips) {
      this._actionTime += dt * this._actionSpeed;
      const finished = this._actionClips.sample(
        this._actionClipName,
        this._actionTime,
        this._hipsPos,
        this._jointQuats
      );
      this._leftContact = false;
      this._rightContact = false;
      this._lastInferenceMs = performance.now() - t0;

      if (
        (this._airState === 'jump' ||
          this._airState === 'running_jump' ||
          this._airState === 'big_jump') &&
        (finished || (this._airState === 'jump' && this._velY < -3.0))
      ) {
        this.enterAirState('fall', 'Falling Idle', 1.0);
      } else if (this._airState === 'land_soft') {
        if (finished || (desiredSpd > 1.2 && this._actionTime > 0.22)) {
          this.evaluatePhaseNet(this._phase, this._smoothLocalVx, this._smoothLocalVz, this._smoothTraj);
          this.enterAirState('grounded');
        }
      } else if (this._airState === 'land_roll') {
        if (finished || (desiredSpd > 1.2 && this._actionTime > 0.92)) {
          this.evaluatePhaseNet(this._phase, this._smoothLocalVx, this._smoothLocalVz, this._smoothTraj);
          this.enterAirState('grounded');
        }
      } else if (this._airState === 'dodge') {
        const dodgeT = this._actionTime / Math.max(0.2, this._dodgeDuration);
        const exitT =
          this._actionClipName === 'Sprinting Forward Roll' && hasInput && (input.sprint || input.run)
            ? 0.68
            : 0.84;
        if (finished || ((hasInput || desiredSpd > 1.2) && dodgeT >= exitT)) {
          if (hasInput && this._actionClipName === 'Sprinting Forward Roll') {
            this._smoothLocalVz = Math.max(this._smoothLocalVz, Math.min(6.4, speed));
          }
          this.evaluatePhaseNet(this._phase, this._smoothLocalVx, this._smoothLocalVz, this._smoothTraj);
          this.enterAirState('grounded');
        }
      } else if (this._airState === 'land_hard') {
        if (finished || (desiredSpd > 1.2 && this._actionTime > 1.05)) {
          this.evaluatePhaseNet(this._phase, this._smoothLocalVx, this._smoothLocalVz, this._smoothTraj);
          this.enterAirState('grounded');
        }
      }
    } else {
      const rawOmega = this.evaluatePhaseNet(
        this._phase,
        this._smoothLocalVx,
        this._smoothLocalVz,
        this._smoothTraj
      );
      this._lastInferenceMs = performance.now() - t0;

      // Stride Warping (speed-proportional step length):
      // - Slow walk (0.15..1.85 m/s): smoothly shorten stride amplitude (0.42 -> 1.00) while keeping crisp knee lift!
      // - High-speed sprint (7.0..12.0 m/s): open stride slightly wider (1.00 -> 1.18) for explosive sprints!
      let targetStrideScale = 1.0;
      if (!isStoppingToIdle && speed > 0.08) {
        if (speed < 1.85) {
          const tWalk = Math.max(0, Math.min(1, (speed - 0.15) / (1.85 - 0.15)));
          targetStrideScale = 0.42 + 0.58 * tWalk;
        } else if (speed > 7.0) {
          const tSprint = Math.max(0, Math.min(1, (speed - 7.0) / (12.0 - 7.0)));
          targetStrideScale = 1.0 + 0.18 * tSprint;
        }
      }
      this._smoothStrideScale += (targetStrideScale - this._smoothStrideScale) * (1 - Math.exp(-10.0 * dt));

      if (!isStoppingToIdle && Math.abs(this._smoothStrideScale - 1.0) > 0.005) {
        const s = this._smoothStrideScale;
        const kneeS = Math.min(1.12, 0.68 + 0.32 * s);
        const armS = 0.25 + 0.75 * s;
        for (let j = 0; j < this._numJoints; j++) {
          let scale = 1.0;
          if (this._thighIndices.has(j)) scale = s;
          else if (this._kneeIndices.has(j)) scale = kneeS;
          else if (this._armIndices.has(j)) scale = armS;
          else continue;
          const o = j * 4;
          nlerpQuatAt(this._idleQuats, o, this._jointQuats, o, scale, this._jointQuats, o);
        }
      }

      // Trigger critically-damped PoseInertializer on discrete regime switches (Idle <-> Move, Forward <-> Strafe <-> Backward)
      // so limbs transition C1-smoothly without ever snapping!
      const isMovingNow = !isStoppingToIdle && (desiredSpd > 0.12 || speed > 0.25);
      const justStartedMoving = isMovingNow && !this._wasMoving;
      if (
        lockedRegime !== this._lockedRegime ||
        isMovingNow !== this._wasMoving
      ) {
        this._inertializer.triggerTransition(
          this._smoothHips,
          this._smoothQuats,
          this._hipsPos,
          this._jointQuats
        );
        this._lockedRegime = lockedRegime;
        this._wasMoving = isMovingNow;
      }

      // Ground-synced phase cadence: scale stride angular speed directly to actual ground displacement
      // and warped stride length so footsteps match the floor 1:1 at every speed!
      const smoothSpeed = Math.hypot(this._smoothLocalVx, this._smoothLocalVz);
      let targetOmega = 0.85; // Natural Standing Idle breathing cadence
      if (!isStoppingToIdle && speed > 0.08 && smoothSpeed > 0.15) {
        // Stride length per full 2pi cycle tracks Stride Warping directly:
        // Slow Walk (~0.54m..1.28m) -> Slow Run (~2.55m at 5.2 m/s) -> Sprint (~3.85m at 12 m/s)
        let strideLengthM = 1.28 * this._smoothStrideScale;
        if (speed > 5.2) {
          const tSprint = Math.min(1, (speed - 5.2) / (12.0 - 5.2));
          strideLengthM = 2.55 + (3.85 - 2.55) * tSprint;
        } else if (speed >= 1.85) {
          const tJog = Math.min(1, (speed - 1.85) / (5.2 - 1.85));
          strideLengthM = 1.28 + (2.55 - 1.28) * tJog;
        }
        const groundSyncedOmega = (speed / Math.max(0.45, strideLengthM)) * TWO_PI;
        if (speed < 1.4) {
          // Pure 1:1 ground-synced slow walk cadence matching the shortened stride length
          targetOmega = Math.max(2.2, groundSyncedOmega);
        } else {
          // Blend 80% exact ground-synced omega + 20% boosted neural omega for agile, crisp footwork
          const blendedOmega = groundSyncedOmega * 0.8 + rawOmega * 1.25 * 0.2;
          targetOmega = Math.max(3.6, Math.min(21.5, blendedOmega));
        }
      }
      if (justStartedMoving && targetOmega > this._smoothOmega) {
        // Prime stride cadence immediately on launch so the first step never drags behind ground speed
        this._smoothOmega = Math.max(this._smoothOmega, targetOmega * 0.85);
      }
      this._smoothOmega += (targetOmega - this._smoothOmega) * Math.min(1, 14.0 * dt);
      this._phase = (this._phase + this._smoothOmega * dt) % TWO_PI;
    }

    // 7. Apply PoseInertializer (snappy 0.08s in motion, smooth 0.11s when settling into Idle) + low-pass filter
    this._inertializer.updateAndApply(
      dt,
      isStoppingToIdle ? 0.11 : 0.08,
      this._hipsPos,
      this._jointQuats,
      this._inertHips,
      this._inertQuats
    );

    const poseAlpha = expAlpha(18, dt);
    for (let i = 0; i < 3; i++) {
      this._smoothHips[i] = this._smoothHips[i]! + (this._inertHips[i]! - this._smoothHips[i]!) * poseAlpha;
    }
    for (let j = 0; j < this._numJoints; j++) {
      const o = j * 4;
      nlerpQuatAt(this._smoothQuats, o, this._inertQuats, o, poseAlpha, this._smoothQuats, o);
    }

    // 8. Apply root transform with curve banking (roll) + acceleration pitch lean + skeleton + Foot IK
    const allowProceduralTilt = this._airState === 'grounded';
    let targetLean = 0;
    if (allowProceduralTilt && !input.strafeMode && speed > 0.8) {
      // Speed factor: 0 at <=0.8 m/s -> ~0.09 at Walk -> ~0.39 at Slow Run -> 1.0 at 12 m/s Sprint
      const speedNorm = Math.max(0, Math.min(1, (speed - 0.8) / (12.0 - 0.8)));
      // Max banking angle grows with speed: ~3 deg (walk) -> ~12 deg (slow run) -> ~25 deg (12 m/s sprint)
      const maxLeanForSpeed = 0.44 * Math.pow(speedNorm, 0.9);
      // Normalized turn tightness [-1, 1] relative to the current speed's max turn rate
      const rawTurnRatio = Math.max(-1, Math.min(1, this._angularVelocity / Math.max(0.5, freeMaxTurn)));
      const shapedTurn = Math.sign(rawTurnRatio) * Math.pow(Math.abs(rawTurnRatio), 0.85);
      targetLean = -shapedTurn * maxLeanForSpeed;
    } else if (allowProceduralTilt && input.strafeMode && speed > 0.8) {
      // Subtle lateral lean into strafe/diagonal movement in Locked mode (up to ~6 deg)
      const localSideAccel = accelX * cosY - accelZ * sinY;
      const sideSignal = Math.max(-1, Math.min(1, localVx / 3.4 + (localSideAccel / 18.0) * 0.35));
      targetLean = -sideSignal * 0.105;
    }
    const leanRate = Math.abs(targetLean) > Math.abs(this._lean) ? 7.0 : 5.0;
    this._lean += (targetLean - this._lean) * (1 - Math.exp(-leanRate * dt));

    // Subtle, smooth forward/backward pitch lean driven by longitudinal acceleration along facing axis (+Z):
    // accelerating forward -> gentle forward lean (+pitch, up to ~6 deg); braking -> gentle lean back (-pitch, up to ~5.5 deg)
    const localFwdAccel = accelX * sinY + accelZ * cosY;
    const normAccel = Math.max(-1, Math.min(1, localFwdAccel / 18.0));
    const targetPitch = allowProceduralTilt
      ? normAccel >= 0
        ? normAccel * 0.11
        : normAccel * 0.095
      : 0;
    const pitchRate = Math.abs(targetPitch) > Math.abs(this._pitch) ? 4.2 : 3.2;
    this._pitch += (targetPitch - this._pitch) * (1 - Math.exp(-pitchRate * dt));

    // Compose qYaw * qRoll * qPitch
    const sy = Math.sin(this._yaw * 0.5);
    const cy = Math.cos(this._yaw * 0.5);
    const sz = Math.sin(this._lean * 0.5);
    const cz = Math.cos(this._lean * 0.5);
    const sx = Math.sin(this._pitch * 0.5);
    const cx = Math.cos(this._pitch * 0.5);

    const yrX = sy * sz;
    const yrY = sy * cz;
    const yrZ = cy * sz;
    const yrW = cy * cz;

    const vs = this._rig.visualScale;
    this._rig.rootModel.setTRS(
      [this._posX, this._posY, this._posZ],
      [
        yrX * cx + yrW * sx,
        yrY * cx + yrZ * sx,
        yrZ * cx - yrY * sx,
        yrW * cx - yrX * sx
      ],
      [vs, vs, vs]
    );

    this.applyPoseToSkeleton(this._smoothHips, this._smoothQuats);

    // 8b. Real-time Foot OR Hand ground touchdown detection while descending:
    //     In Big Jump (inverted dive), hands reach the ground BEFORE feet/root — catch hand contact
    //     immediately so hands never clip through the floor and transition cleanly into Falling To Roll!
    if (!this._isGrounded && this._velY <= 0) {
      const groundY = this._getGroundHeight(this._posX, this._posZ, this._posY);
      const { minFootY, minHandY } = this._footIk.getLimbWorldHeights();
      const canCheckLimbs = this._actionTime > 0.22 || this._airState === 'fall';
      const handsTouched = canCheckLimbs && minHandY <= groundY + 0.14 && minHandY < minFootY - 0.15;
      const feetTouched = this._posY <= groundY || (canCheckLimbs && minFootY <= groundY + 0.06);

      if (handsTouched || feetTouched) {
        this._posY = groundY;
        this._velY = 0;
        this._isGrounded = true;
        this._rig.rootModel.setTRS(
          [this._posX, this._posY, this._posZ],
          [
            yrX * cx + yrW * sx,
            yrY * cx + yrZ * sx,
            yrZ * cx - yrY * sx,
            yrW * cx - yrX * sx
          ],
          [vs, vs, vs]
        );

        const netDrop = Math.max(0, this._jumpStartY - groundY);
        if (this._actionClips) {
          if (handsTouched) {
            // Hands-first touchdown (inverted Big Jump) -> seamless roll completion + impact cooldown
            this._jumpCooldown = 0.72;
            this.enterAirState('land_roll', 'Falling To Roll', 1.2);
          } else if (netDrop >= 3.2 && speed < 3.5) {
            this._jumpCooldown = 1.05;
            this.enterAirState('land_hard', 'Hard Landing', 1.1);
          } else if (netDrop >= 1.5 && speed >= 2.5) {
            this._jumpCooldown = 0.72;
            this.enterAirState('land_roll', 'Falling To Roll', 1.15);
          } else {
            this._jumpCooldown = 0.28;
            this.enterAirState('land_soft', 'Falling To Landing', 1.15);
          }
        } else {
          this._jumpCooldown = 0.28;
          this._airState = 'grounded';
        }
      }
    }

    // Lock planted foot ONLY during active grounded symmetric Walk speeds (0.08 < speed < 2.35 m/s),
    // while enabling real-time terrain adaptation (stairs & slopes) whenever grounded!
    const allowLock =
      this._airState === 'grounded' && !isStoppingToIdle && speed > 0.08 && speed < 2.35;
    if (
      this._isGrounded &&
      this._airState === 'grounded' &&
      speed < 0.25 &&
      (turnInPlaceActive || this._footIk.isTurnInPlaceActive)
    ) {
      // Pure Procedural Foot-IK Turn-In-Place on top of calm Standing Idle (alternating 7.5cm pivot steps!)
      this._footIk.solveTurnInPlace(
        dt,
        turnInPlaceActive,
        this._turnInPlaceDir,
        (fx, fz) => this._getGroundHeight(fx, fz, this._posY + 0.45)
      );
    } else {
      if (this._footIk.isTurnInPlaceActive) this._footIk.resetTurnInPlace();
      this._footIk.solve(
        dt,
        allowLock && this._leftContact,
        allowLock && this._rightContact,
        (fx, fz) => this._getGroundHeight(fx, fz, this._posY + 0.45),
        this._posY,
        this._airState === 'grounded'
      );
    }

    // 9. Report HUD snapshot (~12 Hz)
    this._hudTimer += dt;
    if (this._hudTimer >= 0.08) {
      this._hudTimer = 0;
      this._onSnapshot?.({
        speed,
        inferenceMs: this._lastInferenceMs,
        phaseDeg: (this._phase * 180) / Math.PI,
        leftContact: this._leftContact,
        rightContact: this._rightContact,
        footIkEnabled: this._footIk.enabled,
        controlMode: input.controlMode,
        strafeMode: input.strafeMode,
        airState: this._airState,
        climbState: ''
      });
    }
  }

  private evaluatePhaseNet(
    phase: number,
    localVx: number,
    localVz: number,
    trajLocal: Float32Array
  ): number {
    const inMean = this._models.inputMean;
    const inStd = this._models.inputStd;

    this._inputNorm[0] = Math.sin(phase);
    this._inputNorm[1] = Math.cos(phase);
    this._inputNorm[2] = (localVx - inMean[2]!) / inStd[2]!;
    this._inputNorm[3] = (localVz - inMean[3]!) / inStd[3]!;
    for (let i = 0; i < 6; i++) {
      this._inputNorm[4 + i] = (trajLocal[i]! - inMean[4 + i]!) / inStd[4 + i]!;
    }

    this._models.phaseNet.forward(this._inputNorm, this._outputNorm);

    const outMean = this._models.outputMean;
    const outStd = this._models.outputStd;

    this._hipsPos[0] = this._outputNorm[0]! * outStd[0]! + outMean[0]!;
    this._hipsPos[1] = this._outputNorm[1]! * outStd[1]! + outMean[1]!;
    this._hipsPos[2] = this._outputNorm[2]! * outStd[2]! + outMean[2]!;

    const nj = this._numJoints;
    for (let j = 0; j < nj; j++) {
      const src = 3 + j * 4;
      const dst = j * 4;
      const x = this._outputNorm[src]! * outStd[src]! + outMean[src]!;
      const y = this._outputNorm[src + 1]! * outStd[src + 1]! + outMean[src + 1]!;
      const z = this._outputNorm[src + 2]! * outStd[src + 2]! + outMean[src + 2]!;
      const w = this._outputNorm[src + 3]! * outStd[src + 3]! + outMean[src + 3]!;
      const invLen = 1 / (Math.hypot(x, y, z, w) || 1);
      this._jointQuats[dst] = x * invLen;
      this._jointQuats[dst + 1] = y * invLen;
      this._jointQuats[dst + 2] = z * invLen;
      this._jointQuats[dst + 3] = w * invLen;
    }

    const cOff = 3 + nj * 4;
    const lc = this._outputNorm[cOff]! * outStd[cOff]! + outMean[cOff]!;
    const rc = this._outputNorm[cOff + 1]! * outStd[cOff + 1]! + outMean[cOff + 1]!;
    const omega = this._outputNorm[cOff + 2]! * outStd[cOff + 2]! + outMean[cOff + 2]!;

    this._leftContact = lc > 0.5;
    this._rightContact = rc > 0.5;
    return omega;
  }

  private applyPoseToSkeleton(hipsPos: Float32Array, jointQuats: Float32Array): void {
    this._rig.applyCanonicalPose(hipsPos, jointQuats, this._lean, this._pitch, this._torsoTwist);
  }
}
