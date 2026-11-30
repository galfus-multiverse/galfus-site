/**
 * Critically-damped spring Inertialization for skeleton poses.
 *
 * Instead of overlapping multiple animation clips on a jump between frames,
 * Inertialization captures the instantaneous pose delta (oldPose - newPose)
 * and smoothly decays that offset to zero with a critically-damped spring.
 */

const LN2 = Math.LN2;

function halflifeToDamping(halflife: number): number {
  return (4 * LN2) / Math.max(1e-5, halflife);
}

/** In-place critically-damped spring decay (zero heap allocations per frame). */
function springDecayInPlace(
  offsets: Float32Array,
  vels: Float32Array,
  idx: number,
  halflife: number,
  dt: number
): number {
  const x = offsets[idx]!;
  const v = vels[idx]!;
  const y = halflifeToDamping(halflife) * 0.5;
  const j1 = v + x * y;
  const eydt = Math.exp(-y * dt);
  const nextX = eydt * (x + j1 * dt);
  offsets[idx] = nextX;
  vels[idx] = eydt * (v - j1 * y * dt);
  return nextX;
}

/** Convert unit quaternion (x,y,z,w) to scaled axis-angle rotation vector [rx, ry, rz]. */
function quatToScaledAxis(
  x: number,
  y: number,
  z: number,
  w: number,
  out: Float32Array,
  offset: number
): void {
  if (w < 0) {
    x = -x;
    y = -y;
    z = -z;
    w = -w;
  }
  const sinHalf = Math.hypot(x, y, z);
  if (sinHalf < 1e-6) {
    out[offset] = 2 * x;
    out[offset + 1] = 2 * y;
    out[offset + 2] = 2 * z;
    return;
  }
  const angle = 2 * Math.atan2(sinHalf, w);
  const s = angle / sinHalf;
  out[offset] = x * s;
  out[offset + 1] = y * s;
  out[offset + 2] = z * s;
}

/** Multiply exp(0.5 * axisAngle) * qTarget and write unit quaternion to out[outOff..outOff+3]. */
function applyAxisAngleOffsetToQuat(
  rx: number,
  ry: number,
  rz: number,
  tx: number,
  ty: number,
  tz: number,
  tw: number,
  out: Float32Array,
  outOff: number
): void {
  const angle = Math.hypot(rx, ry, rz);
  let ox = 0;
  let oy = 0;
  let oz = 0;
  let ow = 1;
  if (angle > 1e-6) {
    const half = angle * 0.5;
    const s = Math.sin(half) / angle;
    ox = rx * s;
    oy = ry * s;
    oz = rz * s;
    ow = Math.cos(half);
  }

  // q = offset * target
  const x = ow * tx + ox * tw + oy * tz - oz * ty;
  const y = ow * ty - ox * tz + oy * tw + oz * tx;
  const z = ow * tz + ox * ty - oy * tx + oz * tw;
  const w = ow * tw - ox * tx - oy * ty - oz * tz;
  const invLen = 1 / (Math.hypot(x, y, z, w) || 1);

  out[outOff] = x * invLen;
  out[outOff + 1] = y * invLen;
  out[outOff + 2] = z * invLen;
  out[outOff + 3] = w * invLen;
}

export class PoseInertializer {
  readonly numJoints: number;
  private readonly _hipsOffset = new Float32Array(3);
  private readonly _hipsVel = new Float32Array(3);
  private readonly _rotOffset: Float32Array;
  private readonly _rotVel: Float32Array;
  private readonly _tmpAxis = new Float32Array(3);

  constructor(numJoints: number) {
    this.numJoints = numJoints;
    this._rotOffset = new Float32Array(numJoints * 3);
    this._rotVel = new Float32Array(numJoints * 3);
  }

  /**
   * Captures the pose discontinuity when jumping from `prevPose` to `nextPose`.
   */
  triggerTransition(
    prevHips: Float32Array,
    prevQuats: Float32Array,
    nextHips: Float32Array,
    nextQuats: Float32Array
  ): void {
    for (let i = 0; i < 3; i++) {
      this._hipsOffset[i] = prevHips[i]! - nextHips[i]!;
      this._hipsVel[i] = 0;
    }

    for (let j = 0; j < this.numJoints; j++) {
      const q = j * 4;
      const r = j * 3;

      const px = prevQuats[q]!;
      const py = prevQuats[q + 1]!;
      const pz = prevQuats[q + 2]!;
      const pw = prevQuats[q + 3]!;

      // inv(next) = (-nx, -ny, -nz, nw)
      const nx = -nextQuats[q]!;
      const ny = -nextQuats[q + 1]!;
      const nz = -nextQuats[q + 2]!;
      const nw = nextQuats[q + 3]!;

      // delta = prev * inv(next)
      const dx = pw * nx + px * nw + py * nz - pz * ny;
      const dy = pw * ny - px * nz + py * nw + pz * nx;
      const dz = pw * nz + px * ny - py * nx + pz * nw;
      const dw = pw * nw - px * nx - py * ny - pz * nz;

      quatToScaledAxis(dx, dy, dz, dw, this._tmpAxis, 0);
      this._rotOffset[r] = this._tmpAxis[0]!;
      this._rotOffset[r + 1] = this._tmpAxis[1]!;
      this._rotOffset[r + 2] = this._tmpAxis[2]!;
      this._rotVel[r] = 0;
      this._rotVel[r + 1] = 0;
      this._rotVel[r + 2] = 0;
    }
  }

  /**
   * Decays offsets and applies them onto (targetHips, targetQuats) -> (outHips, outQuats).
   */
  updateAndApply(
    dt: number,
    halflife: number,
    targetHips: Float32Array,
    targetQuats: Float32Array,
    outHips: Float32Array,
    outQuats: Float32Array
  ): void {
    for (let i = 0; i < 3; i++) {
      const nx = springDecayInPlace(this._hipsOffset, this._hipsVel, i, halflife, dt);
      outHips[i] = targetHips[i]! + nx;
    }

    for (let j = 0; j < this.numJoints; j++) {
      const r = j * 3;
      const q = j * 4;

      const rx = springDecayInPlace(this._rotOffset, this._rotVel, r, halflife, dt);
      const ry = springDecayInPlace(this._rotOffset, this._rotVel, r + 1, halflife, dt);
      const rz = springDecayInPlace(this._rotOffset, this._rotVel, r + 2, halflife, dt);

      applyAxisAngleOffsetToQuat(
        rx,
        ry,
        rz,
        targetQuats[q]!,
        targetQuats[q + 1]!,
        targetQuats[q + 2]!,
        targetQuats[q + 3]!,
        outQuats,
        q
      );
    }
  }
}
