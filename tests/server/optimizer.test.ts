/**
 * @packageDocumentation
 * Tests for the optimizer logic that suggests load configuration values.
 */

import { describe, expect, it } from "bun:test";
import type { GgufDisplayMetadata, HardwareInfo } from "@shared/types";
import {
  analyzeAndOptimizeLoadConfig,
  estimateKvCacheBytes,
  optimizeLoadConfig,
} from "../../src/server/optimizer";
import { ggufDisplayMetadata } from "../fixtures";

describe("optimizer", () => {
  const mockHardware: HardwareInfo = {
    cpuThreads: 16,
    totalRamBytes: 32 * 1024 * 1024 * 1024,
    gpus: [
      {
        name: "NVIDIA RTX 4090",
        vramBytes: 24 * 1024 * 1024 * 1024,
        backend: "cuda",
      },
    ],
  };

  const mockMeta: GgufDisplayMetadata = ggufDisplayMetadata({
    architecture: "llama",
    name: "Llama 3 8B",
    fileSizeBytes: 5 * 1024 * 1024 * 1024,
    blockCount: 32,
    contextLength: 8192,
    embeddingLength: 4096,
    attentionHeadCount: 32,
  });

  it("suggests full offload (-1) with lossless f16 KV when abundant VRAM fits native 8k context", () => {
    const config = optimizeLoadConfig(mockHardware, mockMeta);
    expect(config.gpuLayers).toBe(-1);
    expect(config.fit).toBe("off");
    expect(config.kvCacheTypeK).toBe("f16");
    expect(config.kvCacheTypeV).toBe("f16");
    expect(config.contextSize).toBe(8192);
  });

  it("suggests partial offload for giant model", () => {
    const giantMeta: GgufDisplayMetadata = {
      ...mockMeta,
      fileSizeBytes: 100 * 1024 * 1024 * 1024, // 100GB
      blockCount: 80,
    };
    // Layer weights are inflated by 1.1 and a 4096-token KV reserve is taken
    // before layers are counted, so this offload stays well under a full fit.
    const config = optimizeLoadConfig(mockHardware, giantMeta);
    expect(config.gpuLayers).toBeLessThan(18);
    expect(config.gpuLayers).toBeGreaterThan(0);
  });

  it("suggests 0 layers if no GPU", () => {
    const cpuOnly: HardwareInfo = { ...mockHardware, gpus: [] };
    const config = optimizeLoadConfig(cpuOnly, mockMeta);
    expect(config.gpuLayers).toBe(0);
    expect(config.threads).toBe(8); // Math.min(16-1, 8)
    expect(config.contextSize).toBeGreaterThan(4096);
  });

  it("stays conservative for unconfirmed WMI-only GPU entries", () => {
    const descriptiveOnlyGpu: HardwareInfo = {
      ...mockHardware,
      gpus: [
        {
          name: "NVIDIA GeForce RTX 4090",
          vramBytes: 24 * 1024 * 1024 * 1024,
          backend: "unknown",
        },
      ],
    };

    const config = optimizeLoadConfig(descriptiveOnlyGpu, mockMeta);
    expect(config.gpuLayers).toBe(0);
    expect(config.flashAttn).toBe("off");
    expect(config.batchSize).toBe(512);
    expect(config.microBatchSize).toBe(128);
  });

  it("raises ubatch to fit the default vision image-token budget", () => {
    const visionMeta: GgufDisplayMetadata = {
      ...mockMeta,
      architecture: "gemma4",
      hasVisionEncoder: true,
      hasAudioEncoder: false,
    };
    const config = optimizeLoadConfig(mockHardware, visionMeta);
    expect(config.imageMaxTokens).toBe(560);
    expect(config.imageMinTokens).toBe(70);
    expect(config.microBatchSize).toBe(560);
    expect((config.batchSize ?? 0) >= (config.microBatchSize ?? 0)).toBe(true);
  });

  it("does not raise ubatch for non-Gemma vision models", () => {
    const visionMeta: GgufDisplayMetadata = {
      ...mockMeta,
      architecture: "qwen3vl",
      hasVisionEncoder: true,
      hasAudioEncoder: false,
    };
    const config = optimizeLoadConfig(mockHardware, visionMeta);
    expect(config.imageMaxTokens).toBe(560);
    expect(config.imageMinTokens).toBe(70);
    expect(config.microBatchSize).toBe(512);
  });

  it("handles Grouped Query Attention architectures successfully saving VRAM", () => {
    const gqaMeta: GgufDisplayMetadata = {
      ...mockMeta,
      attentionHeadCount: 32,
      attentionHeadCountKv: 8, // GQA
    };

    const gqaConfig = optimizeLoadConfig(mockHardware, gqaMeta);
    const regularConfig = optimizeLoadConfig(mockHardware, mockMeta);

    // On a 4090 both configs saturate the model's native 8192 context window and offload all layers.
    expect(gqaConfig.contextSize).toBe(8192);
    expect(gqaConfig.gpuLayers).toBe(-1);
    expect(regularConfig.contextSize).toBe(8192);
    expect(regularConfig.gpuLayers).toBe(-1);

    // Leave enough KV-cache headroom that GQA and MHA land in different context brackets.
    // GQA uses 1/4th the KV cache of MHA, unlocking much longer context without hitting an artificial 32k ceiling.
    const constrainedGpu: HardwareInfo = {
      ...mockHardware,
      gpus: [{ name: "Potato", vramBytes: 6 * 1024 * 1024 * 1024, backend: "cuda" }],
    };
    const compactWeights: Pick<GgufDisplayMetadata, "fileSizeBytes" | "contextLength"> = {
      fileSizeBytes: 1 * 1024 * 1024 * 1024,
      contextLength: 100000,
    };
    const tinyGqaConfig = optimizeLoadConfig(constrainedGpu, { ...gqaMeta, ...compactWeights });
    const tinyMhaConfig = optimizeLoadConfig(constrainedGpu, { ...mockMeta, ...compactWeights });

    expect(tinyGqaConfig.contextSize ?? 0).toBeGreaterThanOrEqual(32768);
    expect(tinyMhaConfig.contextSize ?? 0).toBeGreaterThanOrEqual(8192);
    expect(tinyGqaConfig.contextSize ?? 0).toBeGreaterThan(tinyMhaConfig.contextSize ?? 0);
  });

  it("clamps contextSize below 2048 under tight headroom and never exceeds model contextLength", () => {
    const tinyContextModel: GgufDisplayMetadata = {
      ...mockMeta,
      contextLength: 1024,
    };
    const smallCtxConfig = optimizeLoadConfig(mockHardware, tinyContextModel);
    expect(smallCtxConfig.contextSize).toBeLessThanOrEqual(1024);

    const tightCpuHost: HardwareInfo = {
      cpuThreads: 8,
      totalRamBytes: 7.2 * 1024 * 1024 * 1024,
      gpus: [],
    };
    const tightConfig = optimizeLoadConfig(tightCpuHost, {
      ...mockMeta,
      fileSizeBytes: 5 * 1024 * 1024 * 1024,
      contextLength: 8192,
    });
    expect(tightConfig.contextSize).toBeLessThan(2048);
    expect(tightConfig.contextSize).toBeGreaterThanOrEqual(512);
  });

  it("uses explicit attentionKeyLength and attentionValueLength when sizing KV cache", () => {
    const constrainedGpu: HardwareInfo = {
      ...mockHardware,
      gpus: [{ name: "Mid GPU", vramBytes: 6 * 1024 * 1024 * 1024, backend: "cuda" }],
    };
    const standardMeta: GgufDisplayMetadata = {
      ...mockMeta,
      fileSizeBytes: 1 * 1024 * 1024 * 1024,
      contextLength: 65536,
      attentionHeadCount: 32,
      attentionHeadCountKv: 32,
    };
    const wideHeadMeta: GgufDisplayMetadata = {
      ...standardMeta,
      attentionKeyLength: 512,
      attentionValueLength: 512,
    };
    const standardConfig = optimizeLoadConfig(constrainedGpu, standardMeta);
    const wideConfig = optimizeLoadConfig(constrainedGpu, wideHeadMeta);
    expect(wideConfig.contextSize ?? 0).toBeLessThan(standardConfig.contextSize ?? 0);
  });

  it("keeps mlock disabled on Linux regardless of RAM, and enables it on Windows only when CPU weights have wide RAM headroom", () => {
    const cpuOnlyLowRam: HardwareInfo = {
      ...mockHardware,
      gpus: [],
      totalRamBytes: 8 * 1024 * 1024 * 1024,
    };
    expect(optimizeLoadConfig(cpuOnlyLowRam, mockMeta, { platform: "linux" }).mlock).toBe(false);
    expect(optimizeLoadConfig(cpuOnlyLowRam, mockMeta, { platform: "win32" }).mlock).toBe(false);

    const cpuOnlyHighRam: HardwareInfo = {
      ...mockHardware,
      gpus: [],
      totalRamBytes: 32 * 1024 * 1024 * 1024,
    };
    // Linux always disables mlock due to 64 KB default RLIMIT_MEMLOCK.
    expect(optimizeLoadConfig(cpuOnlyHighRam, mockMeta, { platform: "linux" }).mlock).toBe(false);
    // Windows locks CPU-resident weights when abundant free RAM remains.
    expect(optimizeLoadConfig(cpuOnlyHighRam, mockMeta, { platform: "win32" }).mlock).toBe(true);
    // Full GPU offload never enables mlock on any platform.
    expect(optimizeLoadConfig(mockHardware, mockMeta, { platform: "win32" }).mlock).toBe(false);
  });

  it("suggests gpuLayers auto with --fit on and tuned --fit-target when an MoE model exceeds VRAM", () => {
    const midGpu: HardwareInfo = {
      cpuThreads: 8,
      totalRamBytes: 24 * 1024 * 1024 * 1024,
      gpus: [
        {
          name: "NVIDIA GTX 1660 Ti",
          vramBytes: 6 * 1024 * 1024 * 1024,
          backend: "cuda",
        },
      ],
    };
    const moeMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 26B-A4B",
      fileSizeBytes: 13.5 * 1024 * 1024 * 1024,
      blockCount: 30,
      expertCount: 128,
      expertUsedCount: 8,
      contextLength: 262144,
      embeddingLength: 2816,
      attentionHeadCount: 16,
      attentionHeadCountKv: 8,
    });

    const config = optimizeLoadConfig(midGpu, moeMeta, { platform: "linux" });
    expect(config.gpuLayers).toBe("auto");
    expect(config.fit).toBe("on");
    expect(config.fitTargetMib).toBe(384);
    expect(config.cpuMoe).toBe(false);
    expect(config.nCpuMoe).toBe(0);
    expect(config.kvCacheTypeK).toBe("q8_0");
    expect(config.kvCacheTypeV).toBe("q8_0");
    expect(config.flashAttn).toBe("on");
    expect(config.batchSize).toBe(2048);
    expect(config.mlock).toBe(false);

    // When the same MoE model fits completely in a 24 GiB GPU, offload all layers directly.
    const fullVramConfig = optimizeLoadConfig(mockHardware, moeMeta);
    expect(fullVramConfig.gpuLayers).toBe(-1);
  });

  it("accounts for hybrid SWA and shared_kv_layers when sizing Gemma 4 KV cache and unlocks longer context", () => {
    const gemma4DenseMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 12B",
      fileSizeBytes: 8.2 * 1024 * 1024 * 1024,
      blockCount: 42,
      contextLength: 131072,
      embeddingLength: 3840,
      attentionHeadCount: 16,
      attentionHeadCountKv: 8,
      attentionKeyLength: 512,
      attentionValueLength: 512,
      attentionKeyLengthSwa: 256,
      attentionValueLengthSwa: 256,
      slidingWindowSize: 1024,
      fullAttentionLayerCount: 7,
      swaLayerCount: 35,
      kvFullKeyDimsPerToken: 7 * 2 * 512,
      kvFullValueDimsPerToken: 7 * 2 * 512,
      kvSwaKeyDimsPerToken: 35 * 8 * 256,
      kvSwaValueDimsPerToken: 35 * 8 * 256,
    });

    const boundedKv = estimateKvCacheBytes(gemma4DenseMeta, 65536, "q8_0", "q8_0", {
      microBatchSize: 512,
      swaFull: false,
    });
    const fullSwaKv = estimateKvCacheBytes(gemma4DenseMeta, 65536, "q8_0", "q8_0", {
      microBatchSize: 512,
      swaFull: true,
    });
    expect(boundedKv).toBeLessThan(fullSwaKv * 0.2);

    const gpu12Gb: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 32 * 1024 * 1024 * 1024,
      gpus: [
        {
          name: "NVIDIA RTX 3060 12GB",
          vramBytes: 12 * 1024 * 1024 * 1024,
          freeVramBytes: 11.4 * 1024 * 1024 * 1024,
          backend: "cuda",
        },
      ],
    };

    const result = analyzeAndOptimizeLoadConfig(gpu12Gb, gemma4DenseMeta);
    expect(result.strategy).toBe("full_gpu");
    expect(result.config.gpuLayers).toBe(-1);
    expect(result.config.contextSize ?? 0).toBeGreaterThanOrEqual(32768);
  });

  it("uses --n-cpu-ffn to keep all attention and KV on GPU for dense models that slightly exceed VRAM", () => {
    const GIB = 1024 * 1024 * 1024;
    const perLayer = Array.from({ length: 40 }, () => ({
      attentionBytes: 0.09 * GIB, // 3.6 GiB total
      denseFfnBytes: 0.34 * GIB, // 13.6 GiB total
      moeExpertBytes: 0,
    }));
    const dense31bMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 31B",
      fileSizeBytes: 18.4 * GIB,
      blockCount: 40,
      contextLength: 131072,
      embeddingLength: 5120,
      attentionHeadCount: 32,
      attentionHeadCountKv: 8,
      slidingWindowSize: 1024,
      fullAttentionLayerCount: 8,
      swaLayerCount: 32,
      kvFullKeyDimsPerToken: 8 * 4 * 512,
      kvFullValueDimsPerToken: 8 * 4 * 512,
      kvSwaKeyDimsPerToken: 32 * 8 * 256,
      kvSwaValueDimsPerToken: 32 * 8 * 256,
      tensorBreakdown: {
        totalBytes: 18.4 * GIB,
        nonLayerBytes: 1.2 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 3.6 * GIB,
        denseFfnBytes: 13.6 * GIB,
        moeExpertBytes: 0,
        perLayer,
      },
    });
    const gpu16Gb: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 64 * GIB,
      availableRamBytes: 50 * GIB,
      gpus: [
        {
          name: "NVIDIA RTX 4080",
          vramBytes: 16 * GIB,
          freeVramBytes: 15.2 * GIB,
          backend: "cuda",
        },
      ],
    };

    const result = analyzeAndOptimizeLoadConfig(gpu16Gb, dense31bMeta);
    expect(result.strategy).toBe("dense_n_cpu_ffn");
    expect(result.usedExactTensorLayout).toBe(true);
    expect(result.config.gpuLayers).toBe(-1);
    expect(result.config.fit).toBe("off");
    expect(result.config.nCpuFfn ?? 0).toBeGreaterThan(0);
    expect(result.config.nCpuFfn ?? 0).toBeLessThan(40);
    expect(result.config.contextSize ?? 0).toBeGreaterThanOrEqual(8192);
  });

  it("uses explicit MoE offload (--n-cpu-moe or --cpu-moe + --moe-cache-mib) in max_speed mode without conflicting flags", () => {
    const GIB = 1024 * 1024 * 1024;
    const perLayer = Array.from({ length: 30 }, () => ({
      attentionBytes: 0.04 * GIB,
      denseFfnBytes: 0.02 * GIB,
      moeExpertBytes: 0.4 * GIB, // 12 GiB experts
    }));
    const moeMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 26B-A4B",
      fileSizeBytes: 14.4 * GIB,
      blockCount: 30,
      expertCount: 128,
      expertUsedCount: 8,
      contextLength: 131072,
      embeddingLength: 2816,
      attentionHeadCount: 16,
      attentionHeadCountKv: 8,
      slidingWindowSize: 1024,
      fullAttentionLayerCount: 5,
      swaLayerCount: 25,
      kvFullKeyDimsPerToken: 5 * 2 * 512,
      kvFullValueDimsPerToken: 5 * 2 * 512,
      kvSwaKeyDimsPerToken: 25 * 8 * 256,
      kvSwaValueDimsPerToken: 25 * 8 * 256,
      tensorBreakdown: {
        totalBytes: 14.4 * GIB,
        nonLayerBytes: 0.6 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 1.2 * GIB,
        denseFfnBytes: 0.6 * GIB,
        moeExpertBytes: 12 * GIB,
        perLayer,
      },
    });
    const gpu12Gb: HardwareInfo = {
      cpuThreads: 24,
      cpuPhysicalCores: 16,
      cpuPerformanceCores: 8,
      totalRamBytes: 32 * GIB,
      availableRamBytes: 24 * GIB,
      gpus: [
        {
          name: "NVIDIA RTX 4070",
          vramBytes: 12 * GIB,
          freeVramBytes: 11.2 * GIB,
          backend: "cuda",
        },
      ],
    };

    const speedResult = analyzeAndOptimizeLoadConfig(gpu12Gb, moeMeta, { goal: "max_speed" });
    expect(speedResult.strategy).toBe("moe_explicit_offload");
    expect(speedResult.config.gpuLayers).toBe(-1);
    expect(speedResult.config.fit).toBe("off");
    // Mutual exclusivity invariant: never both cpuMoe=true and nCpuMoe>0.
    expect(Boolean(speedResult.config.cpuMoe) && (speedResult.config.nCpuMoe ?? 0) > 0).toBe(false);
    expect(speedResult.config.nCpuMoe ?? 0).toBeGreaterThan(0);
    expect(speedResult.config.nCpuMoe ?? 0).toBeLessThan(30);
    // Hybrid CPU: decode pinned to 8 P-cores, prompt prefill uses all 16 physical cores.
    expect(speedResult.config.threads).toBe(8);
    expect(speedResult.config.threadsBatch).toBe(16);

    // Balanced goal uses --fit on with tuned --fit-target.
    const balancedResult = analyzeAndOptimizeLoadConfig(gpu12Gb, moeMeta, { goal: "balanced" });
    expect(balancedResult.strategy).toBe("moe_auto_fit");
    expect(balancedResult.config.gpuLayers).toBe("auto");
    expect(balancedResult.config.fit).toBe("on");
    expect(balancedResult.config.fitTargetMib).toBe(512);
  });

  it("caps --cache-ram on tight host RAM, splits multi-GPU VRAM proportionally, and reports mmproj tradeoff", () => {
    const GIB = 1024 * 1024 * 1024;
    const tightHost: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 16 * GIB,
      availableRamBytes: 11 * GIB,
      gpus: [
        { name: "RTX 3060 #0", vramBytes: 12 * GIB, freeVramBytes: 9 * GIB, backend: "cuda" },
        { name: "RTX 3060 #1", vramBytes: 12 * GIB, freeVramBytes: 12 * GIB, backend: "cuda" },
      ],
    };

    const multiResult = analyzeAndOptimizeLoadConfig(tightHost, {
      ...mockMeta,
      fileSizeBytes: 8 * GIB,
      contextLength: 65536,
    });
    expect(multiResult.config.tensorSplit).toHaveLength(2);
    expect(
      (multiResult.config.tensorSplit?.[1] ?? 0) > (multiResult.config.tensorSplit?.[0] ?? 0),
    ).toBe(true);
    // With 11 GiB available RAM, --cache-ram should be capped below default 8192 MiB.
    expect(multiResult.config.cacheRamMib).toBeDefined();
    expect(multiResult.config.cacheRamMib ?? 8192).toBeLessThan(8192);

    // Constrained single GPU with large mmproj triggers concrete mmprojTradeoff banner.
    const constrainedVisionGpu: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 32 * GIB,
      availableRamBytes: 24 * GIB,
      gpus: [{ name: "RTX 3060", vramBytes: 8 * GIB, freeVramBytes: 7.4 * GIB, backend: "cuda" }],
    };
    const visionResult = analyzeAndOptimizeLoadConfig(
      constrainedVisionGpu,
      { ...mockMeta, fileSizeBytes: 5.5 * GIB, contextLength: 32768, hasVisionEncoder: true },
      { mmprojBytes: 1.3 * GIB, loadMmproj: true },
    );
    expect(visionResult.mmprojTradeoff).toBeDefined();
    expect(visionResult.mmprojTradeoff?.mmprojBytes).toBe(1.3 * GIB);
    expect(visionResult.mmprojTradeoff?.summary).toContain("vision/audio projector");
  });

  it("honors explicit targetContextSize and warns on memory shortfall", () => {
    const GIB = 1024 * 1024 * 1024;
    const gpu12Gb: HardwareInfo = {
      cpuThreads: 8,
      totalRamBytes: 32 * GIB,
      gpus: [{ name: "RTX 3060", vramBytes: 12 * GIB, backend: "cuda" }],
    };
    const meta32k = { ...mockMeta, fileSizeBytes: 4 * GIB, contextLength: 32768 };

    const exactTarget = analyzeAndOptimizeLoadConfig(gpu12Gb, meta32k, {
      targetContextSize: 16384,
    });
    expect(exactTarget.config.contextSize).toBe(16384);

    // Impossible target context on tiny 4 GiB GPU + 3.6 GiB model produces a shortfall warning.
    const tinyGpu: HardwareInfo = {
      cpuThreads: 8,
      totalRamBytes: 6 * GIB,
      availableRamBytes: 4.5 * GIB,
      gpus: [],
    };
    const shortfall = analyzeAndOptimizeLoadConfig(
      tinyGpu,
      { ...mockMeta, fileSizeBytes: 4 * GIB, contextLength: 131072 },
      { targetContextSize: 65536 },
    );
    expect(shortfall.config.contextSize ?? 0).toBeLessThan(65536);
    expect(shortfall.explanations.some((e) => e.kind === "warning")).toBe(true);
  });

  it("keeps suggested fields clean, preserves user vision budgets, clears stale fields, and clamps batchSize to contextSize", () => {
    const GIB = 1024 * 1024 * 1024;
    // Dense text-only model with stale MoE/cache/noKvOffload/tensorSplit fields on currentConfig.
    const denseWithStale = analyzeAndOptimizeLoadConfig(mockHardware, mockMeta, {
      loadMmproj: true,
      currentConfig: {
        loadMmproj: true,
        noKvOffload: true,
        fitTargetMib: 384,
        cacheRamMib: 1024,
        tensorSplit: [50, 50],
        threadsBatch: -1,
      },
    });
    expect(denseWithStale.config.loadMmproj).toBeUndefined();
    expect(denseWithStale.config.cpuMoe).toBeUndefined();
    expect(denseWithStale.config.nCpuMoe).toBeUndefined();
    expect(denseWithStale.config.moeCacheMib).toBeUndefined();
    expect(denseWithStale.config.noKvOffload).toBe(false);
    expect(denseWithStale.config.threadsBatch).toBe(denseWithStale.config.threads);
    expect(denseWithStale.clearFields).toEqual(
      expect.arrayContaining(["fitTargetMib", "cacheRamMib", "tensorSplit"]),
    );

    // Gemma 4 vision model preserves user's chosen 1120 imageMaxTokens and floors ubatch to 1120.
    const gemmaVisionMeta: GgufDisplayMetadata = {
      ...mockMeta,
      architecture: "gemma4",
      hasVisionEncoder: true,
      contextLength: 32768,
    };
    const visionResult = analyzeAndOptimizeLoadConfig(mockHardware, gemmaVisionMeta, {
      mmprojBytes: 0.8 * GIB,
      loadMmproj: true,
      currentConfig: { imageMaxTokens: 1120, imageMinTokens: 140 },
    });
    expect(visionResult.config.imageMaxTokens).toBe(1120);
    expect(visionResult.config.imageMinTokens).toBe(140);
    expect(visionResult.config.microBatchSize).toBe(1120);

    // Native context cap warning when requested target exceeds model contextLength.
    const capped = analyzeAndOptimizeLoadConfig(mockHardware, mockMeta, {
      targetContextSize: 65536,
    });
    expect(capped.config.contextSize).toBe(8192);
    expect(
      capped.explanations.some((e) => e.kind === "warning" && e.summary.includes("native 8k")),
    ).toBe(true);

    // Small native context never gets a larger batchSize than contextSize.
    const tinyCtx = analyzeAndOptimizeLoadConfig(mockHardware, {
      ...mockMeta,
      contextLength: 1024,
    });
    expect(tinyCtx.config.contextSize).toBe(1024);
    expect(tinyCtx.config.batchSize).toBeLessThanOrEqual(1024);
    expect(tinyCtx.config.microBatchSize).toBeLessThanOrEqual(tinyCtx.config.batchSize ?? 1024);
  });
});
