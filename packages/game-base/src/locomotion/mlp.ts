import { createFetchAssetLoader, type GameAssetLoader } from '../assetLoader';
import type { SourceRigMeta } from './types';

export interface MlpLayerDesc {
  inDim: number;
  outDim: number;
  wOffset: number;
  wLength: number;
  bOffset: number;
  bLength: number;
}

export interface PhaseNetManifest {
  version: number;
  architecture: 'phase-conditioned-mlp';
  fps: number;
  numJoints: number;
  inputDim: number;
  outputDim: number;
  hipsJointIndex: number;
  leftFootJointIndex: number;
  rightFootJointIndex: number;
  jointNames: string[];
  sourceRig?: SourceRigMeta;
  inputMean: number[];
  inputStd: number[];
  outputMean: number[];
  outputStd: number[];
  layers: MlpLayerDesc[];
}

interface CompiledLayer {
  inDim: number;
  outDim: number;
  weights: Float32Array; // [outDim, inDim] row-major
  biases: Float32Array; // [outDim]
  outBuf: Float32Array;
}

/**
 * Zero-allocation Float32Array MLP forward-pass engine (ELU hidden activations, linear output).
 */
export class FastMlp {
  private readonly _layers: CompiledLayer[];
  readonly inputDim: number;
  readonly outputDim: number;

  constructor(descs: MlpLayerDesc[], binBuf: ArrayBuffer) {
    this._layers = descs.map((d) => ({
      inDim: d.inDim,
      outDim: d.outDim,
      weights: new Float32Array(binBuf, d.wOffset, d.wLength),
      biases: new Float32Array(binBuf, d.bOffset, d.bLength),
      outBuf: new Float32Array(d.outDim)
    }));
    this.inputDim = this._layers[0]!.inDim;
    this.outputDim = this._layers[this._layers.length - 1]!.outDim;
  }

  forward(input: Float32Array, output?: Float32Array): Float32Array {
    let cur = input;
    const lastIdx = this._layers.length - 1;

    for (let li = 0; li <= lastIdx; li++) {
      const layer = this._layers[li]!;
      const { inDim, outDim, weights, biases } = layer;
      const dst = li === lastIdx && output ? output : layer.outBuf;
      const applyElu = li < lastIdx;

      for (let o = 0; o < outDim; o++) {
        let sum = biases[o]!;
        const wRow = o * inDim;
        for (let i = 0; i < inDim; i++) {
          sum += weights[wRow + i]! * cur[i]!;
        }
        dst[o] = applyElu && sum < 0 ? Math.exp(sum) - 1 : sum;
      }
      cur = dst;
    }

    return cur;
  }
}

export class MotionNeuralModels {
  readonly manifest: PhaseNetManifest;
  readonly phaseNet: FastMlp;

  readonly inputMean: Float32Array;
  readonly inputStd: Float32Array;
  readonly outputMean: Float32Array;
  readonly outputStd: Float32Array;

  constructor(manifest: PhaseNetManifest, binBuf: ArrayBuffer) {
    this.manifest = manifest;
    this.phaseNet = new FastMlp(manifest.layers, binBuf);
    this.inputMean = new Float32Array(manifest.inputMean);
    this.inputStd = new Float32Array(manifest.inputStd);
    this.outputMean = new Float32Array(manifest.outputMean);
    this.outputStd = new Float32Array(manifest.outputStd);
  }

  static async load(
    jsonPath = 'assets/neural/motion-nn.json',
    binPath = 'assets/neural/motion-nn.bin',
    loader: GameAssetLoader = createFetchAssetLoader()
  ): Promise<MotionNeuralModels> {
    const [jsonText, binBytes] = await Promise.all([loader.readText(jsonPath), loader.readBinary(binPath)]);
    const manifest = JSON.parse(jsonText) as PhaseNetManifest;
    const ab = binBytes.buffer.slice(
      binBytes.byteOffset,
      binBytes.byteOffset + binBytes.byteLength
    ) as ArrayBuffer;
    return new MotionNeuralModels(manifest, ab);
  }
}
