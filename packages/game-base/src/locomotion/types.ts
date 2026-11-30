/** A real 3D climbing anchor point (ladder rung or wall hold) for IK hands & feet. */
export interface ClimbHold {
  x: number;
  y: number;
  z: number;
  /** Outward surface normal (character climbs on +normal side). */
  nx: number;
  nz: number;
  /** Right-hand tangent along the hold when facing -normal. */
  tx: number;
  tz: number;
  /** Usable half-width along tangent for left/right limb separation. */
  halfW: number;
}

/** A horizontal grabbable ledge along one edge of a platform. */
export interface LedgeInfo {
  cx: number;
  cz: number;
  topY: number;
  nx: number;
  nz: number;
  tx: number;
  tz: number;
  halfLen: number;
}

/** A vertical climbable wall surface (360-degree IK climbing + auto-mantle at topY). */
export interface ClimbWallInfo {
  cx: number;
  cz: number;
  minY: number;
  topY: number;
  nx: number;
  nz: number;
  tx: number;
  tz: number;
  halfW: number;
  holds: ClimbHold[];
}

/** A vertical ladder with side rails and rungs. */
export interface LadderInfo {
  x: number;
  z: number;
  minY: number;
  topY: number;
  nx: number;
  nz: number;
  tx: number;
  tz: number;
  rungs: ClimbHold[];
}

/** Abstract world-query interface consumed by the isolated locomotion module. */
export interface LocomotionWorldQuery {
  getGroundHeight: (x: number, z: number, currentY: number) => number;
  resolveWallCollisions: (
    x: number,
    z: number,
    y: number,
    vx: number,
    vz: number
  ) => [number, number, number, number];
  findLedge: (x: number, handY: number, z: number, maxDist?: number) => { ledge: LedgeInfo; along: number } | null;
  findClimbWall: (x: number, y: number, z: number, maxDist?: number) => { wall: ClimbWallInfo; along: number } | null;
  findLadder: (x: number, y: number, z: number, maxDist?: number) => LadderInfo | null;
}

/** Precomputed anatomical proportions embedded by scripts/normalize-character.py. */
export interface RigProportions {
  hipHeight: number;
  legLength: number;
  armLength: number;
  ankleHeight: number;
  totalHeight: number;
  headHeight?: number;
}

/** Precomputed GLB extras.galfusRig metadata written by scripts/normalize-character.py. */
export interface GalfusRigExtras {
  version: number;
  profile: string;
  mappedCount: number;
  fastPath: boolean;
  proportions: RigProportions;
  hipsParentWorldPos: [number, number, number];
  hipsParentWorldRot: [number, number, number, number];
  hipsParentWorldScale: [number, number, number];
  restWorldQuats: Record<string, [number, number, number, number]>;
  /** Optional cumulative rest rotation of unmapped nodes between a canonical bone and its canonical parent (e.g. palm/metacarpal/twist). */
  intermediateParentQuats?: Record<string, [number, number, number, number]>;
}

/** Canonical T-Pose reference exported by scripts/build-motion-assets.py into motion-nn.json. */
export interface SourceRigMeta {
  parentIndices: number[];
  restWorldQuats: number[];
  restHipsHeightM: number;
  hipsParentWorldRot: [number, number, number, number];
  hipsParentWorldScale: [number, number, number];
}
