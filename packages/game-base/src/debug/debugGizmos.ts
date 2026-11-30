import { type Model3DComponent, quat, type Realm3D } from '@galfus/engine';
import type { DebugBodySample, FootIkSolver } from '../locomotion';
import type { ParkourArena } from '../world/arena';

interface WireEdge {
  model: Model3DComponent;
  ox: number;
  oy: number;
  oz: number;
  axis: 0 | 1 | 2;
}

class WireframeBox {
  private readonly _edges: WireEdge[] = [];
  private readonly _thickness: number;

  constructor(realm3d: Realm3D, materialId: number, thickness = 0.012) {
    this._thickness = thickness;
    const specs: Array<[number, number, number, 0 | 1 | 2]> = [
      [0, -0.5, -0.5, 0],
      [0, -0.5, 0.5, 0],
      [0, 0.5, -0.5, 0],
      [0, 0.5, 0.5, 0],
      [-0.5, 0, -0.5, 1],
      [0.5, 0, -0.5, 1],
      [-0.5, 0, 0.5, 1],
      [0.5, 0, 0.5, 1],
      [-0.5, -0.5, 0, 2],
      [0.5, -0.5, 0, 2],
      [-0.5, 0.5, 0, 2],
      [0.5, 0.5, 0, 2]
    ];

    for (const [ox, oy, oz, axis] of specs) {
      const c = realm3d.createCube(1, materialId, { position: [0, -100, 0], scale: [0, 0, 0] });
      const model = realm3d.world.getComponent<Model3DComponent>(c.entityId, 'Model3D');
      if (model) this._edges.push({ model, ox, oy, oz, axis });
    }
  }

  hide(): void {
    for (const e of this._edges) e.model.setScale(0, 0, 0);
  }

  setPose(
    cx: number,
    cy: number,
    cz: number,
    qx: number,
    qy: number,
    qz: number,
    qw: number,
    sx: number,
    sy: number,
    sz: number
  ): void {
    const t = this._thickness;
    for (const e of this._edges) {
      const lx = e.ox * sx;
      const ly = e.oy * sy;
      const lz = e.oz * sz;
      const tx = 2 * (qy * lz - qz * ly);
      const ty = 2 * (qz * lx - qx * lz);
      const tz = 2 * (qx * ly - qy * lx);
      const wx = cx + lx + qw * tx + (qy * tz - qz * ty);
      const wy = cy + ly + qw * ty + (qz * tx - qx * tz);
      const wz = cz + lz + qw * tz + (qx * ty - qy * tx);

      const ex = e.axis === 0 ? sx : t;
      const ey = e.axis === 1 ? sy : t;
      const ez = e.axis === 2 ? sz : t;
      e.model.setTRS([wx, wy, wz], [qx, qy, qz, qw], [ex, ey, ez]);
    }
  }
}

interface StaticGizmoItem {
  model: Model3DComponent;
  scale: [number, number, number];
}

interface StaticBoxItem {
  box: WireframeBox;
  cx: number;
  cy: number;
  cz: number;
  rot: [number, number, number, number];
  sx: number;
  sy: number;
  sz: number;
}

const TMP_YAW_Q = quat.create();

/**
 * Toggleable 3D Debug Gizmo Visualizer (zero-allocation per frame):
 * - Locomotion intention beacon (cyan) + 3 future trajectory spheres (yellow).
 * - 4 color-coded IK target spheres (LH cyan-green, RH sky-blue, LF yellow, RF orange).
 * - Wireframe character wall-collision bounding box (green) + body-part collider boxes (pink/lilac).
 * - Static arena climbing gizmos: ladder volumes & rung anchor dots, climb-wall volume & hold dots,
 *   and grabbable platform ledge lines.
 */
export class DebugGizmoOverlay {
  enabled = false;

  // Locomotion intention beacon + 3 future trajectory points
  private readonly _beaconModel?: Model3DComponent;
  private readonly _trajModels: Array<Model3DComponent | undefined> = [];

  // 4 IK alignment control point spheres
  private readonly _lhModel?: Model3DComponent;
  private readonly _rhModel?: Model3DComponent;
  private readonly _lfModel?: Model3DComponent;
  private readonly _rfModel?: Model3DComponent;

  // Character colliders
  private readonly _rootBox: WireframeBox;
  private readonly _hipsBox: WireframeBox;
  private readonly _chestBox: WireframeBox;
  private readonly _headBox: WireframeBox;
  private readonly _lhBox: WireframeBox;
  private readonly _rhBox: WireframeBox;
  private readonly _lfBox: WireframeBox;
  private readonly _rfBox: WireframeBox;

  // Static arena climbing gizmos (only toggled on enable/disable -> 0 per-frame cost)
  private readonly _staticItems: StaticGizmoItem[] = [];
  private readonly _staticBoxes: StaticBoxItem[] = [];

  private readonly _bodySample: DebugBodySample = {
    hips: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    chest: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    head: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    leftHand: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    rightHand: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    leftFoot: { pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    rightFoot: { pos: [0, 0, 0], rot: [0, 0, 0, 1] }
  };

  private _wasEnabled = false;

  constructor(realm3d: Realm3D, arena: ParkourArena) {
    const makeMat = (r: number, g: number, b: number) =>
      realm3d.createMaterial({ baseColor: [r, g, b, 1.0], metallic: 0.05, roughness: 0.3 }).materialId;

    const beaconMat = makeMat(0.15, 0.9, 0.8);
    const trajMat = makeMat(1.0, 0.82, 0.2);

    const lhMat = makeMat(0.12, 0.96, 0.7);
    const rhMat = makeMat(0.2, 0.72, 1.0);
    const lfMat = makeMat(1.0, 0.88, 0.14);
    const rfMat = makeMat(1.0, 0.48, 0.1);

    const rootColMat = makeMat(0.25, 1.0, 0.45);
    const torsoColMat = makeMat(0.95, 0.32, 0.55);
    const limbColMat = makeMat(0.85, 0.55, 1.0);

    const ladderGizmoMat = makeMat(1.0, 0.92, 0.25);
    const wallGizmoMat = makeMat(1.0, 0.42, 0.12);
    const ledgeGizmoMat = makeMat(0.2, 0.92, 1.0);

    const makeSphere = (radius: number, matId: number) => {
      const s = realm3d.createSphere(radius, 10, 14, matId, { position: [0, -100, 0], scale: [0, 0, 0] });
      return realm3d.world.getComponent<Model3DComponent>(s.entityId, 'Model3D');
    };

    // Locomotion beacon + 3 trajectory spheres
    this._beaconModel = makeSphere(0.16, beaconMat);
    for (let i = 0; i < 3; i++) {
      this._trajModels.push(makeSphere(0.08, trajMat));
    }

    // 4 IK spheres
    this._lhModel = makeSphere(0.052, lhMat);
    this._rhModel = makeSphere(0.052, rhMat);
    this._lfModel = makeSphere(0.056, lfMat);
    this._rfModel = makeSphere(0.056, rfMat);

    // Character wireframe colliders
    this._rootBox = new WireframeBox(realm3d, rootColMat, 0.012);
    this._hipsBox = new WireframeBox(realm3d, torsoColMat, 0.009);
    this._chestBox = new WireframeBox(realm3d, torsoColMat, 0.009);
    this._headBox = new WireframeBox(realm3d, torsoColMat, 0.008);
    this._lhBox = new WireframeBox(realm3d, limbColMat, 0.007);
    this._rhBox = new WireframeBox(realm3d, limbColMat, 0.007);
    this._lfBox = new WireframeBox(realm3d, limbColMat, 0.007);
    this._rfBox = new WireframeBox(realm3d, limbColMat, 0.007);

    // Static arena gizmos: Ladders (wireframe volume + left/right rung anchor points)
    for (const lad of arena.ladders) {
      const h = lad.topY - lad.minY;
      const yaw = Math.atan2(-lad.nx, -lad.nz);
      const q = quat.create();
      quat.setAxisAngle(q, [0, 1, 0], yaw);
      this._staticBoxes.push({
        box: new WireframeBox(realm3d, ladderGizmoMat, 0.014),
        cx: lad.x + lad.nx * 0.14,
        cy: lad.minY + h * 0.5,
        cz: lad.z + lad.nz * 0.14,
        rot: [q[0]!, q[1]!, q[2]!, q[3]!],
        sx: 0.62,
        sy: h,
        sz: 0.34
      });
      for (const r of lad.rungs) {
        for (const side of [-0.18, 0.18]) {
          const s = realm3d.createSphere(0.026, 6, 8, ladderGizmoMat, {
            position: [r.x + r.tx * side + r.nx * 0.045, r.y + 0.015, r.z + r.tz * side + r.nz * 0.045],
            scale: [0, 0, 0]
          });
          const m = realm3d.world.getComponent<Model3DComponent>(s.entityId, 'Model3D');
          if (m) this._staticItems.push({ model: m, scale: [1, 1, 1] });
        }
      }
    }

    // Static arena gizmos: Climbable Walls (wireframe climbable zone + real hold anchor dots)
    for (const w of arena.climbWalls) {
      const h = w.topY - w.minY;
      const yaw = Math.atan2(-w.nx, -w.nz);
      const q = quat.create();
      quat.setAxisAngle(q, [0, 1, 0], yaw);
      this._staticBoxes.push({
        box: new WireframeBox(realm3d, wallGizmoMat, 0.016),
        cx: w.cx + w.nx * 0.12,
        cy: w.minY + h * 0.5,
        cz: w.cz + w.nz * 0.12,
        rot: [q[0]!, q[1]!, q[2]!, q[3]!],
        sx: w.halfW * 2,
        sy: h,
        sz: 0.24
      });
      for (const hold of w.holds) {
        const s = realm3d.createSphere(0.032, 6, 8, wallGizmoMat, {
          position: [hold.x + hold.nx * 0.04, hold.y + 0.015, hold.z + hold.nz * 0.04],
          scale: [0, 0, 0]
        });
        const m = realm3d.world.getComponent<Model3DComponent>(s.entityId, 'Model3D');
        if (m) this._staticItems.push({ model: m, scale: [1, 1, 1] });
      }
    }

    // Static arena gizmos: Grabbable Ledge bars along platform top edges
    for (const l of arena.ledges) {
      const yaw = Math.atan2(-l.nx, -l.nz);
      const q = quat.create();
      quat.setAxisAngle(q, [0, 1, 0], yaw);
      const bar = realm3d.createCube(1, ledgeGizmoMat, {
        position: [l.cx + l.nx * 0.02, l.topY + 0.025, l.cz + l.nz * 0.02],
        rotation: [q[0]!, q[1]!, q[2]!, q[3]!],
        scale: [0, 0, 0]
      });
      const m = realm3d.world.getComponent<Model3DComponent>(bar.entityId, 'Model3D');
      if (m) this._staticItems.push({ model: m, scale: [l.halfLen * 2, 0.022, 0.022] });
    }
  }

  private setStaticVisible(visible: boolean): void {
    for (const item of this._staticItems) {
      if (visible) {
        item.model.setScale(item.scale[0], item.scale[1], item.scale[2]);
      } else {
        item.model.setScale(0, 0, 0);
      }
    }
    for (const b of this._staticBoxes) {
      if (visible) {
        b.box.setPose(b.cx, b.cy, b.cz, b.rot[0], b.rot[1], b.rot[2], b.rot[3], b.sx, b.sy, b.sz);
      } else {
        b.box.hide();
      }
    }
  }

  private hideAll(): void {
    this._beaconModel?.setScale(0, 0, 0);
    for (const m of this._trajModels) m?.setScale(0, 0, 0);
    this._lhModel?.setScale(0, 0, 0);
    this._rhModel?.setScale(0, 0, 0);
    this._lfModel?.setScale(0, 0, 0);
    this._rfModel?.setScale(0, 0, 0);
    this._rootBox.hide();
    this._hipsBox.hide();
    this._chestBox.hide();
    this._headBox.hide();
    this._lhBox.hide();
    this._rhBox.hide();
    this._lfBox.hide();
    this._rfBox.hide();
    this.setStaticVisible(false);
  }

  update(
    footIk: FootIkSolver,
    charX: number,
    charY: number,
    charZ: number,
    charYaw: number,
    beaconX: number,
    beaconZ: number,
    trajectoryWorld: ReadonlyArray<readonly [number, number]>,
    getGroundHeight: (x: number, z: number, currentY: number) => number
  ): void {
    if (!this.enabled) {
      if (this._wasEnabled) {
        this.hideAll();
        this._wasEnabled = false;
      }
      return;
    }
    if (!this._wasEnabled) {
      this.setStaticVisible(true);
      this._wasEnabled = true;
    }

    // 1. Locomotion intention beacon + 3 future trajectory spheres
    const beaconGroundY = getGroundHeight(beaconX, beaconZ, charY + 1.5);
    this._beaconModel?.setTRS([beaconX, beaconGroundY + 0.16, beaconZ], [0, 0, 0, 1], [1, 1, 1]);
    for (let i = 0; i < 3; i++) {
      const pt = trajectoryWorld[i];
      const m = this._trajModels[i];
      if (pt && m) {
        const ty = getGroundHeight(pt[0], pt[1], charY + 0.6);
        m.setTRS([pt[0], ty + 0.08, pt[1]], [0, 0, 0, 1], [1, 1, 1]);
      }
    }

    // 2. 4 IK alignment control point spheres
    const dbg = footIk.debugIkTargets;
    const placeSphere = (m: Model3DComponent | undefined, p: { x: number; y: number; z: number; active: boolean }) => {
      if (!m) return;
      if (p.active) {
        m.setTRS([p.x, p.y, p.z], [0, 0, 0, 1], [1, 1, 1]);
      } else {
        m.setScale(0, 0, 0);
      }
    };
    placeSphere(this._lhModel, dbg.leftHand);
    placeSphere(this._rhModel, dbg.rightHand);
    placeSphere(this._lfModel, dbg.leftFoot);
    placeSphere(this._rfModel, dbg.rightFoot);

    // 3. Character main collision bounding box (scales dynamically with customizable character height)
    const charH = footIk.rig.targetHeight;
    const hScale = charH / 1.78;
    quat.setAxisAngle(TMP_YAW_Q, [0, 1, 0], charYaw);
    this._rootBox.setPose(
      charX,
      charY + charH * 0.5,
      charZ,
      TMP_YAW_Q[0]!,
      TMP_YAW_Q[1]!,
      TMP_YAW_Q[2]!,
      TMP_YAW_Q[3]!,
      0.76 * hScale,
      charH,
      0.76 * hScale
    );

    // 4. Body-part collider boxes tracking real skeleton joints (with bone-local center offsets for hands/feet/head)
    footIk.sampleBodyJoints(this._bodySample);
    const b = this._bodySample;
    const placeLocalBox = (
      box: WireframeBox,
      j: { pos: [number, number, number]; rot: [number, number, number, number] },
      offY: number,
      sx: number,
      sy: number,
      sz: number
    ) => {
      const [qx, qy, qz, qw] = j.rot;
      // Rotate local (0, offY, 0) by joint quaternion to center box along bone length (wrist->fingers, ankle->toes)
      const wx = j.pos[0] + 2 * (qx * qy - qw * qz) * offY;
      const wy = j.pos[1] + (1 - 2 * (qx * qx + qz * qz)) * offY;
      const wz = j.pos[2] + 2 * (qy * qz + qw * qx) * offY;
      box.setPose(wx, wy, wz, qx, qy, qz, qw, sx, sy, sz);
    };

    // Static head collider span from rig T-Pose proportions (never fluctuates with crouch/hang/roll animations!)
    const props = footIk.rig.proportions;
    const rawHeadSpan =
      props.headHeight !== undefined ? Math.max(0.2, props.totalHeight - props.headHeight) : 0.24;
    const headSpan = rawHeadSpan * footIk.rig.visualScale;
    placeLocalBox(this._hipsBox, b.hips, 0.02 * hScale, 0.32 * hScale, 0.22 * hScale, 0.22 * hScale);
    placeLocalBox(this._chestBox, b.chest, 0.08 * hScale, 0.36 * hScale, 0.34 * hScale, 0.22 * hScale);
    placeLocalBox(this._headBox, b.head, headSpan * 0.5, headSpan * 0.85, headSpan, headSpan * 0.88);
    placeLocalBox(this._lhBox, b.leftHand, 0.07 * hScale, 0.09 * hScale, 0.15 * hScale, 0.06 * hScale);
    placeLocalBox(this._rhBox, b.rightHand, 0.07 * hScale, 0.09 * hScale, 0.15 * hScale, 0.06 * hScale);
    placeLocalBox(this._lfBox, b.leftFoot, 0.07 * hScale, 0.1 * hScale, 0.22 * hScale, 0.09 * hScale);
    placeLocalBox(this._rfBox, b.rightFoot, 0.07 * hScale, 0.1 * hScale, 0.22 * hScale, 0.09 * hScale);
  }
}
