/**
 * @packageDocumentation
 * Canonical numeric validation bounds shared between server preset persistence
 * and client preset editors.
 */

/**
 * Inclusive numeric range constraint for a preset field.
 */
export interface NumericFieldBound {
  /** Minimum permitted value, inclusive. */
  readonly min: number;
  /** Maximum permitted value, inclusive. */
  readonly max: number;
  /** Whether the field must be an integer. */
  readonly integer?: boolean;
}

/**
 * Shared numeric bounds for {@link import("./types").ModelLoadConfig} fields.
 */
export const LOAD_PRESET_BOUNDS = {
  specDraftNMax: { integer: true, min: 1, max: 1024 },
  specDraftNMin: { integer: true, min: 0, max: 1024 },
  specDraftPMin: { min: 0, max: 1 },
  contextSize: { integer: true, min: 1, max: 16_777_216 },
  gpuLayers: { integer: true, min: -1, max: 10_000 },
  fitTargetMib: { integer: true, min: 0, max: 1_048_576 },
  nCpuFfn: { integer: true, min: 0, max: 10_000 },
  nCpuMoe: { integer: true, min: 0, max: 10_000 },
  moeCacheMib: { integer: true, min: 0, max: 1_048_576 },
  moeCacheCpuShare: { min: 0, max: 1 },
  loraScale: { min: -10, max: 10 },
  threads: { integer: true, min: -1, max: 512 },
  threadsBatch: { integer: true, min: -1, max: 512 },
  batchSize: { integer: true, min: 1, max: 1_048_576 },
  microBatchSize: { integer: true, min: 1, max: 1_048_576 },
  ropeFreqBase: { min: 0, max: 10_000_000 },
  ropeFreqScale: { min: 0, max: 1000 },
  cacheReuse: { integer: true, min: 0, max: 1_048_576 },
  cacheRamMib: { integer: true, min: -1, max: 1_048_576 },
  contextCheckpoints: { integer: true, min: 0, max: 4096 },
  mainGpu: { integer: true, min: 0, max: 256 },
  logLevel: { integer: true, min: 0, max: 10 },
  seedOverride: { integer: true, min: -1, max: 2_147_483_647 },
  imageMaxTokens: { integer: true, min: 1, max: 1_048_576 },
  imageMinTokens: { integer: true, min: 1, max: 1_048_576 },
  videoFps: { min: 0.1, max: 30 },
} as const satisfies Record<string, NumericFieldBound>;

/**
 * Shared numeric bounds for {@link import("./types").InferencePreset} fields.
 */
export const INFERENCE_PRESET_BOUNDS = {
  topNSigma: { min: -1, max: 10 },
  dryBase: { min: 0, max: 100 },
  dryAllowedLength: { integer: true, min: 0, max: 4096 },
  dryPenaltyLastN: { integer: true, min: 0, max: 1_048_576 },
  mirostatTau: { min: 0, max: 100 },
  mirostatEta: { min: 0, max: 10 },
  dynaTempRange: { min: 0, max: 10 },
  dynaTempExponent: { min: 0, max: 10 },
  maxTokens: { integer: true, min: -1, max: 16_777_216 },
  seed: { integer: true, min: -1, max: 2_147_483_647 },
  reasoningBudget: { integer: true, min: -1, max: 1_048_576 },
} as const satisfies Record<string, NumericFieldBound>;
