export const TWO_PI = Math.PI * 2;

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function moveTowards(current: number, target: number, maxDelta: number): number {
  if (Math.abs(target - current) <= maxDelta) return target;
  return current + Math.sign(target - current) * maxDelta;
}

export function normalizeAngle(rad: number): number {
  let a = rad;
  while (a > Math.PI) a -= TWO_PI;
  while (a < -Math.PI) a += TWO_PI;
  return a;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-5, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Frame-rate independent exponential smoothing factor: 1 - exp(-rate * dt). */
export function expAlpha(rate: number, dt: number): number {
  return 1 - Math.exp(-rate * dt);
}

/**
 * Hemisphere-safe normalized linear interpolation (nlerp) between quaternion `a[aOff..+3]`
 * and `b[bOff..+3]` with weight `t` (also supports slight extrapolation like Stride Warping),
 * writing the normalized result into `out[outOff..+3]` with zero heap allocations.
 */
export function nlerpQuatAt(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  t: number,
  out: Float32Array,
  outOff: number
): void {
  const ax = a[aOff]!;
  const ay = a[aOff + 1]!;
  const az = a[aOff + 2]!;
  const aw = a[aOff + 3]!;

  let bx = b[bOff]!;
  let by = b[bOff + 1]!;
  let bz = b[bOff + 2]!;
  let bw = b[bOff + 3]!;

  if (ax * bx + ay * by + az * bz + aw * bw < 0) {
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }

  const rx = ax + (bx - ax) * t;
  const ry = ay + (by - ay) * t;
  const rz = az + (bz - az) * t;
  const rw = aw + (bw - aw) * t;
  const invLen = 1 / (Math.hypot(rx, ry, rz, rw) || 1);

  out[outOff] = rx * invLen;
  out[outOff + 1] = ry * invLen;
  out[outOff + 2] = rz * invLen;
  out[outOff + 3] = rw * invLen;
}
