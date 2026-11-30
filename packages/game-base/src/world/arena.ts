import { quat, type Realm3D } from '@galfus/engine';
import {
  type ClimbHold,
  type ClimbWallInfo,
  clamp,
  type LadderInfo,
  type LedgeInfo,
  type LocomotionWorldQuery
} from '../locomotion';

export type { ClimbHold, ClimbWallInfo, LadderInfo, LedgeInfo };

interface Platform {
  x: number;
  z: number;
  halfW: number;
  halfD: number;
  topY: number;
}

interface Ramp {
  x: number;
  halfW: number;
  zLow: number;
  zHigh: number;
  topY: number;
}

export interface ParkourArena extends LocomotionWorldQuery {
  readonly ledges: readonly LedgeInfo[];
  readonly climbWalls: readonly ClimbWallInfo[];
  readonly ladders: readonly LadderInfo[];
}

/**
 * Builds the 3D floor grid, stepped parkour platforms, central staircase, sloped ramps,
 * climbable rock wall, and vertical ladders.
 */
export function createParkourArena(realm3d: Realm3D): ParkourArena {
  const floorMat = realm3d.createMaterial({ baseColor: [0.12, 0.14, 0.19, 1.0], metallic: 0.08, roughness: 0.88 }).materialId;
  const tileMat = realm3d.createMaterial({ baseColor: [0.17, 0.2, 0.28, 1.0], metallic: 0.1, roughness: 0.8 }).materialId;
  const platMat = realm3d.createMaterial({ baseColor: [0.22, 0.27, 0.38, 1.0], metallic: 0.15, roughness: 0.65 }).materialId;
  const platTopMat = realm3d.createMaterial({ baseColor: [0.28, 0.48, 0.56, 1.0], metallic: 0.2, roughness: 0.45 }).materialId;
  const stairMat = realm3d.createMaterial({ baseColor: [0.3, 0.36, 0.46, 1.0], metallic: 0.12, roughness: 0.6 }).materialId;
  const rampMat = realm3d.createMaterial({ baseColor: [0.26, 0.4, 0.5, 1.0], metallic: 0.18, roughness: 0.5 }).materialId;
  const holdMat = realm3d.createMaterial({ baseColor: [0.95, 0.55, 0.18, 1.0], metallic: 0.1, roughness: 0.55 }).materialId;
  const ladderMat = realm3d.createMaterial({ baseColor: [0.85, 0.72, 0.25, 1.0], metallic: 0.55, roughness: 0.35 }).materialId;

  realm3d.createCube(1, floorMat, { position: [0, -0.5, 0], scale: [64, 1, 64] });
  for (let gx = -24; gx <= 24; gx += 6) {
    for (let gz = -24; gz <= 24; gz += 6) {
      if ((Math.abs(gx + gz) / 6) % 2 === 0) {
        realm3d.createCube(1, tileMat, { position: [gx, 0.005, gz], scale: [2.8, 0.01, 2.8] });
      }
    }
  }

  const platforms: Platform[] = [
    { x: 6, z: -4, halfW: 2.4, halfD: 2.4, topY: 1.3 },
    { x: 6, z: -11, halfW: 2.8, halfD: 2.8, topY: 2.6 },
    { x: -6, z: -4, halfW: 2.4, halfD: 2.4, topY: 2.2 },
    { x: -6, z: -11, halfW: 3.0, halfD: 3.0, topY: 4.4 },
    { x: 0, z: -11.4, halfW: 1.8, halfD: 1.6, topY: 1.76 }
  ];

  const stairSteps: Platform[] = [];
  for (let i = 0; i < 8; i++) {
    stairSteps.push({
      x: 0,
      z: -6.44 - (i + 0.5) * 0.42,
      halfW: 1.5,
      halfD: 0.21,
      topY: (i + 1) * 0.22
    });
  }

  const ramps: Ramp[] = [
    { x: 6, halfW: 1.5, zLow: 3.4, zHigh: -1.6, topY: 1.3 },
    { x: -6, halfW: 1.5, zLow: 4.2, zHigh: -1.6, topY: 2.2 }
  ];

  for (const p of platforms) {
    realm3d.createCube(1, platMat, {
      position: [p.x, p.topY * 0.5, p.z],
      scale: [p.halfW * 2, p.topY, p.halfD * 2]
    });
    realm3d.createCube(1, platTopMat, {
      position: [p.x, p.topY + 0.015, p.z],
      scale: [p.halfW * 2 - 0.12, 0.03, p.halfD * 2 - 0.12]
    });
  }

  for (const s of stairSteps) {
    realm3d.createCube(1, stairMat, {
      position: [s.x, s.topY * 0.5, s.z],
      scale: [s.halfW * 2, s.topY, s.halfD * 2]
    });
    realm3d.createCube(1, platTopMat, {
      position: [s.x, s.topY + 0.01, s.z],
      scale: [s.halfW * 2 - 0.06, 0.02, s.halfD * 2 - 0.04]
    });
  }

  for (const r of ramps) {
    const run = Math.abs(r.zLow - r.zHigh);
    const slopeLen = Math.hypot(run, r.topY);
    const qRamp = quat.create();
    quat.setAxisAngle(qRamp, [1, 0, 0], Math.atan2(r.topY, run));
    const thickness = 0.18;
    realm3d.createCube(1, rampMat, {
      position: [r.x, r.topY * 0.5 - thickness * 0.5, (r.zLow + r.zHigh) * 0.5],
      rotation: [qRamp[0], qRamp[1], qRamp[2], qRamp[3]],
      scale: [r.halfW * 2, thickness, slopeLen]
    });
  }

  // --- 1. Auto-generate Grabbable Ledges along all 4 top edges of every platform ---
  // Facing wall = (-nx, 0, -nz); right-hand tangent = fwd x up = (+nz, 0, -nx)
  const ledges: LedgeInfo[] = [];
  for (const p of platforms) {
    if (p.topY < 1.2) continue;
    // +Z face (front, facing camera)
    ledges.push({ cx: p.x, cz: p.z + p.halfD, topY: p.topY, nx: 0, nz: 1, tx: 1, tz: 0, halfLen: p.halfW - 0.25 });
    // -Z face (back)
    ledges.push({ cx: p.x, cz: p.z - p.halfD, topY: p.topY, nx: 0, nz: -1, tx: -1, tz: 0, halfLen: p.halfW - 0.25 });
    // +X face (right)
    ledges.push({ cx: p.x + p.halfW, cz: p.z, topY: p.topY, nx: 1, nz: 0, tx: 0, tz: -1, halfLen: p.halfD - 0.25 });
    // -X face (left)
    ledges.push({ cx: p.x - p.halfW, cz: p.z, topY: p.topY, nx: -1, nz: 0, tx: 0, tz: 1, halfLen: p.halfD - 0.25 });
  }

  // --- 2. Climbable Rock Wall on the front (+Z) face of the tall 4.4m tower (x=-6, z=-8.0) ---
  const climbWalls: ClimbWallInfo[] = [
    { cx: -6, cz: -8.0, minY: 0.2, topY: 4.4, nx: 0, nz: 1, tx: 1, tz: 0, halfW: 2.5, holds: [] }
  ];
  for (const w of climbWalls) {
    // Visual climbing holds arranged in a natural staggered climbing-wall grid (also registered as real IK holds)
    for (let row = 0; row < 9; row++) {
      const hy = 0.42 + row * 0.45;
      if (hy > w.topY - 0.32) continue;
      for (let col = -4; col <= 4; col++) {
        const offset = (row % 2) * 0.28 - 0.14;
        const hx = w.cx + col * 0.56 + offset;
        if (Math.abs(hx - w.cx) > w.halfW - 0.15) continue;
        realm3d.createCube(1, holdMat, {
          position: [hx, hy, w.cz + 0.06],
          scale: [0.22, 0.1, 0.12]
        });
        w.holds.push({
          x: hx,
          y: hy + 0.04,
          z: w.cz + 0.09,
          nx: w.nx,
          nz: w.nz,
          tx: w.tx,
          tz: w.tz,
          halfW: 0.08
        });
      }
    }
  }

  // --- 3. Vertical Ladders (Escadas de Mão) ---
  // Ladder A: right (+X) face of 2.6m platform (x=8.85, z=-11)
  // Ladder B: left (-X) face of 4.4m tower (x=-9.05, z=-11)
  const ladders: LadderInfo[] = [
    { x: 8.85, z: -11, minY: 0, topY: 2.6, nx: 1, nz: 0, tx: 0, tz: -1, rungs: [] },
    { x: -9.05, z: -11, minY: 0, topY: 4.4, nx: -1, nz: 0, tx: 0, tz: 1, rungs: [] }
  ];
  for (const lad of ladders) {
    const h = lad.topY - lad.minY;
    const midY = lad.minY + h * 0.5;
    // Two vertical side rails (spaced +/-0.26m along tangent)
    for (const side of [-0.26, 0.26]) {
      realm3d.createCube(1, ladderMat, {
        position: [lad.x + lad.nx * 0.04 + lad.tx * side, midY, lad.z + lad.nz * 0.04 + lad.tz * side],
        scale: [0.06, h + 0.2, 0.06]
      });
    }
    // Horizontal rungs every 0.36m (registered as real IK holds)
    for (let ry = lad.minY + 0.3; ry <= lad.topY - 0.1; ry += 0.36) {
      const rx = lad.x + lad.nx * 0.06;
      const rz = lad.z + lad.nz * 0.06;
      realm3d.createCube(1, ladderMat, {
        position: [rx, ry, rz],
        scale: [0.05, 0.05, 0.54]
      });
      lad.rungs.push({
        x: rx,
        y: ry,
        z: rz,
        nx: lad.nx,
        nz: lad.nz,
        tx: lad.tx,
        tz: lad.tz,
        halfW: 0.22
      });
    }
  }

  const allStepBoxes = [...platforms, ...stairSteps];

  const getGroundHeight = (x: number, z: number, currentY: number): number => {
    let bestY = 0;
    for (const p of allStepBoxes) {
      if (
        Math.abs(x - p.x) <= p.halfW &&
        Math.abs(z - p.z) <= p.halfD &&
        currentY >= p.topY - 0.45 &&
        p.topY > bestY
      ) {
        bestY = p.topY;
      }
    }
    for (const r of ramps) {
      const zMin = Math.min(r.zLow, r.zHigh);
      const zMax = Math.max(r.zLow, r.zHigh);
      if (Math.abs(x - r.x) <= r.halfW && z >= zMin - 0.15 && z <= zMax + 0.15) {
        const t = clamp((r.zLow - z) / (r.zLow - r.zHigh), 0, 1);
        const ry = t * r.topY;
        if (currentY >= ry - 0.45 && ry > bestY) {
          bestY = ry;
        }
      }
    }
    return bestY;
  };

  const resolveWallCollisions = (
    x: number,
    z: number,
    y: number,
    vx: number,
    vz: number
  ): [number, number, number, number] => {
    const r = 0.38;
    let cx = x;
    let cz = z;
    let cvx = vx;
    let cvz = vz;
    for (const p of platforms) {
      if (y >= p.topY - 0.35) continue;
      let onConnectingRamp = false;
      for (const ramp of ramps) {
        if (
          Math.abs(cx - ramp.x) <= ramp.halfW - 0.1 &&
          Math.abs(cz - ramp.zHigh) <= 0.6 &&
          Math.abs(ramp.topY - p.topY) < 0.2 &&
          y >= ramp.topY - 0.55
        ) {
          onConnectingRamp = true;
          break;
        }
      }
      if (onConnectingRamp) continue;

      const dx = cx - p.x;
      const dz = cz - p.z;
      const ox = p.halfW + r - Math.abs(dx);
      const oz = p.halfD + r - Math.abs(dz);
      if (ox > 0 && oz > 0) {
        if (ox < oz) {
          const sx = dx >= 0 ? 1 : -1;
          cx += sx * ox;
          if (cvx * sx < 0) cvx = 0;
        } else {
          const sz = dz >= 0 ? 1 : -1;
          cz += sz * oz;
          if (cvz * sz < 0) cvz = 0;
        }
      }
    }
    return [cx, cz, cvx, cvz];
  };

  const findLedge = (x: number, handY: number, z: number, maxDist = 0.9) => {
    let best: { ledge: LedgeInfo; along: number; score: number } | null = null;
    for (const l of ledges) {
      const dy = Math.abs(handY - l.topY);
      if (dy > 0.65) continue;
      const rx = x - l.cx;
      const rz = z - l.cz;
      const perp = rx * l.nx + rz * l.nz;
      if (perp < 0.05 || perp > maxDist) continue;
      const along = rx * l.tx + rz * l.tz;
      if (Math.abs(along) > l.halfLen) continue;
      const score = perp + dy * 1.4;
      if (!best || score < best.score) {
        best = { ledge: l, along, score };
      }
    }
    return best ? { ledge: best.ledge, along: best.along } : null;
  };

  const findClimbWall = (x: number, y: number, z: number, maxDist = 0.95) => {
    for (const w of climbWalls) {
      if (y < w.minY - 0.4 || y > w.topY - 0.5) continue;
      const rx = x - w.cx;
      const rz = z - w.cz;
      const perp = rx * w.nx + rz * w.nz;
      if (perp < 0.05 || perp > maxDist) continue;
      const along = rx * w.tx + rz * w.tz;
      if (Math.abs(along) > w.halfW) continue;
      return { wall: w, along };
    }
    return null;
  };

  const findLadder = (x: number, y: number, z: number, maxDist = 0.95) => {
    for (const lad of ladders) {
      if (y < lad.minY - 0.3 || y > lad.topY - 0.25) continue;
      const d = Math.hypot(x - lad.x, z - lad.z);
      if (d <= maxDist) return lad;
    }
    return null;
  };

  return {
    ledges,
    climbWalls,
    ladders,
    getGroundHeight,
    resolveWallCollisions,
    findLedge,
    findClimbWall,
    findLadder
  };
}
