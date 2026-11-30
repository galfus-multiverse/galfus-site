import { createFetchAssetLoader, type GameAssetLoader } from '../assetLoader';
import { nlerpQuatAt } from './mathUtils';

export interface ActionClipInfo {
  name: string;
  startFrame: number;
  frameCount: number;
  duration: number;
  loop: boolean;
}

export interface ActionClipManifest {
  version: number;
  fps: number;
  numFrames: number;
  numJoints: number;
  hipsJointIndex: number;
  jointNames: string[];
  clips: ActionClipInfo[];
  layout: {
    hipsPos: { byteOffset: number; length: number };
    jointQuats: { byteOffset: number; length: number };
  };
}

/**
 * Zero-allocation binary pose sampler for airborne & landing action clips
 * (Jumping, Running Jump, Big Jump, Falling Idle, Soft/Roll/Hard Landings).
 *
 * Outputs poses in the exact same (hipsPos[3], jointQuats[numJoints*4]) buffer
 * format as PhaseNet so transitions go directly through PoseInertializer.
 */
export class ActionClipLibrary {
  readonly manifest: ActionClipManifest;
  readonly hipsPos: Float32Array;
  readonly jointQuats: Float32Array;
  private readonly _byName = new Map<string, ActionClipInfo>();

  private constructor(
    manifest: ActionClipManifest,
    hipsPos: Float32Array,
    jointQuats: Float32Array
  ) {
    this.manifest = manifest;
    this.hipsPos = hipsPos;
    this.jointQuats = jointQuats;
    for (const c of manifest.clips) {
      this._byName.set(c.name, c);
    }
  }

  static async load(
    jsonPath: string,
    binPath: string,
    loader: GameAssetLoader = createFetchAssetLoader()
  ): Promise<ActionClipLibrary> {
    const [jsonText, binBytes] = await Promise.all([loader.readText(jsonPath), loader.readBinary(binPath)]);
    const manifest = JSON.parse(jsonText) as ActionClipManifest;
    const ab = binBytes.buffer.slice(
      binBytes.byteOffset,
      binBytes.byteOffset + binBytes.byteLength
    ) as ArrayBuffer;

    const hipsPos = new Float32Array(
      ab,
      manifest.layout.hipsPos.byteOffset,
      manifest.layout.hipsPos.length
    );
    const jointQuats = new Float32Array(
      ab,
      manifest.layout.jointQuats.byteOffset,
      manifest.layout.jointQuats.length
    );

    return new ActionClipLibrary(manifest, hipsPos, jointQuats);
  }

  getClip(name: string): ActionClipInfo | undefined {
    return this._byName.get(name);
  }

  /**
   * Sample a clip at `timeSec` into `outHips` (len 3) and `outQuats` (len numJoints*4).
   * Returns `true` if a non-looping clip has reached its end.
   */
  sample(
    clipName: string,
    timeSec: number,
    outHips: Float32Array,
    outQuats: Float32Array
  ): boolean {
    const clip = this._byName.get(clipName);
    if (!clip) return true;

    const fps = this.manifest.fps;
    const fc = clip.frameCount;
    const maxF = fc - 1;
    let framePos = timeSec * fps;
    let finished = false;

    if (clip.loop) {
      // Modulo supporting both forward and reverse playback (e.g. descending ladders/ropes)
      framePos = ((framePos % fc) + fc) % fc;
    } else if (framePos <= 0) {
      framePos = 0;
    } else if (framePos >= maxF) {
      framePos = maxF;
      finished = true;
    }

    const i0 = Math.floor(framePos) % fc;
    const i1 = clip.loop ? (i0 + 1) % fc : Math.min(maxF, i0 + 1);
    const alpha = framePos - Math.floor(framePos);
    const invA = 1 - alpha;

    const f0 = clip.startFrame + i0;
    const f1 = clip.startFrame + i1;

    // Linear interpolate hipsPos
    const h0 = f0 * 3;
    const h1 = f1 * 3;
    outHips[0] = this.hipsPos[h0]! * invA + this.hipsPos[h1]! * alpha;
    outHips[1] = this.hipsPos[h0 + 1]! * invA + this.hipsPos[h1 + 1]! * alpha;
    outHips[2] = this.hipsPos[h0 + 2]! * invA + this.hipsPos[h1 + 2]! * alpha;

    // Hemisphere-safe nlerp for all joint quaternions
    const nj = this.manifest.numJoints;
    const qBase0 = f0 * nj * 4;
    const qBase1 = f1 * nj * 4;
    for (let j = 0; j < nj; j++) {
      const o = j * 4;
      nlerpQuatAt(this.jointQuats, qBase0 + o, this.jointQuats, qBase1 + o, alpha, outQuats, o);
    }

    return finished;
  }
}
