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

  it("uses contiguous dense_auto_fit (--n-gpu-layers auto --fit on) for giant dense models", () => {
    const giantMeta: GgufDisplayMetadata = {
      ...mockMeta,
      fileSizeBytes: 100 * 1024 * 1024 * 1024, // 100GB
      blockCount: 80,
    };
    const result = analyzeAndOptimizeLoadConfig(mockHardware, giantMeta);
    expect(result.strategy).toBe("dense_auto_fit");
    expect(result.config.gpuLayers).toBe("auto");
    expect(result.config.fit).toBe("on");
    expect(result.config.nCpuFfn).toBe(0);
    expect(result.budget.vramWeightsBytes).toBeGreaterThan(0);
    expect(result.budget.ramWeightsBytes).toBeGreaterThan(result.budget.vramWeightsBytes);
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
    // F16 KV on CPU uses llama-server's default `auto` Flash Attention and 1024/256 batching on ample RAM.
    expect(config.flashAttn).toBe("auto");
    expect(config.batchSize).toBe(1024);
    expect(config.microBatchSize).toBe(256);

    // Tight host RAM (< 6 GiB available) steps CPU batching down to 512 / 128.
    const tightCpuOnly: HardwareInfo = {
      cpuThreads: 8,
      cpuPhysicalCores: 4,
      totalRamBytes: 8 * 1024 * 1024 * 1024,
      availableRamBytes: 5 * 1024 * 1024 * 1024,
      gpus: [],
    };
    const tightCpuConfig = optimizeLoadConfig(tightCpuOnly, mockMeta);
    expect(tightCpuConfig.batchSize).toBe(512);
    expect(tightCpuConfig.microBatchSize).toBe(128);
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

    expect(tinyGqaConfig.contextSize ?? 0).toBeGreaterThanOrEqual(24576);
    expect(tinyGqaConfig.kvCacheTypeK).toBe("f16");
    expect(tinyGqaConfig.kvCacheTypeV).toBe("f16");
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
    expect(config.fitTargetMib).toBe(512);
    expect(config.cpuMoe).toBe(false);
    expect(config.nCpuMoe).toBe(0);
    expect(config.kvCacheTypeK).toBe("q8_0");
    expect(config.kvCacheTypeV).toBe("q8_0");
    expect(config.flashAttn).toBe("on");
    expect(config.batchSize).toBe(2048);
    expect(config.mlock).toBe(false);
    expect(config.noMmap).toBe(false);

    // On Windows 6 GiB GPU, balanced MoE uses --fit-target 512 MiB (reclaiming 512 MiB for extra
    // GPU layers while keeping a 512 MiB WDDM safety margin after weights, KV, and compute).
    const winConfig = optimizeLoadConfig(midGpu, moeMeta, { platform: "win32" });
    expect(winConfig.gpuLayers).toBe("auto");
    expect(winConfig.fit).toBe("on");
    expect(winConfig.fitTargetMib).toBe(512);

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

  it("uses --n-cpu-ffn only for narrow dense overflows (<= 8 layers) and switches to dense_auto_fit for larger spills", () => {
    const GIB = 1024 * 1024 * 1024;
    // Narrow overflow: 15.8 GiB model on 16 GiB GPU (15.2 GiB free) -> only ~6 FFN layers spill.
    const narrowPerLayer = Array.from({ length: 40 }, () => ({
      attentionBytes: 0.08 * GIB, // 3.2 GiB total
      denseFfnBytes: 0.29 * GIB, // 11.6 GiB total
      moeExpertBytes: 0,
    }));
    const narrowDenseMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 27B Narrow Overflow",
      fileSizeBytes: 15.8 * GIB,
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
        totalBytes: 15.8 * GIB,
        nonLayerBytes: 1.0 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 3.2 * GIB,
        denseFfnBytes: 11.6 * GIB,
        moeExpertBytes: 0,
        perLayer: narrowPerLayer,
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

    const narrowResult = analyzeAndOptimizeLoadConfig(gpu16Gb, narrowDenseMeta, {
      platform: "linux",
    });
    expect(narrowResult.strategy).toBe("dense_n_cpu_ffn");
    expect(narrowResult.usedExactTensorLayout).toBe(true);
    expect(narrowResult.config.gpuLayers).toBe(-1);
    expect(narrowResult.config.fit).toBe("off");
    expect(narrowResult.config.nCpuFfn ?? 0).toBeGreaterThan(0);
    expect(narrowResult.config.nCpuFfn ?? 0).toBeLessThanOrEqual(8);
    expect(narrowResult.config.contextSize ?? 0).toBeGreaterThanOrEqual(8192);

    // Wide overflow: Gemma 4 12B (6.5 GiB, 48 layers) on 6 GiB GTX 1660 Ti (5.38 GiB free).
    // Must NOT emit --n-cpu-ffn 26 (26 GPU<->CPU sync barriers/token); must use dense_auto_fit.
    const gemma12bPerLayer = Array.from({ length: 48 }, () => ({
      attentionBytes: (1.26 / 48) * GIB,
      denseFfnBytes: (4.47 / 48) * GIB,
      moeExpertBytes: 0,
    }));
    const gemma12bMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 12B Q4_0",
      fileSizeBytes: 6.52 * GIB,
      blockCount: 48,
      contextLength: 262144,
      embeddingLength: 3840,
      attentionHeadCount: 16,
      attentionHeadCountKv: 8,
      slidingWindowSize: 1024,
      fullAttentionLayerCount: 8,
      swaLayerCount: 40,
      kvFullKeyDimsPerToken: 4096,
      kvFullValueDimsPerToken: 4096,
      kvSwaKeyDimsPerToken: 81920,
      kvSwaValueDimsPerToken: 81920,
      tensorBreakdown: {
        totalBytes: 6.5 * GIB,
        nonLayerBytes: 0.77 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 1.26 * GIB,
        denseFfnBytes: 4.47 * GIB,
        moeExpertBytes: 0,
        perLayer: gemma12bPerLayer,
      },
    });
    const gpu6Gb: HardwareInfo = {
      cpuThreads: 8,
      cpuPhysicalCores: 4,
      totalRamBytes: 24 * GIB,
      availableRamBytes: 18 * GIB,
      gpus: [
        {
          name: "NVIDIA GeForce GTX 1660 Ti",
          vramBytes: 6 * GIB,
          freeVramBytes: 5.38 * GIB,
          backend: "cuda",
        },
      ],
    };
    const wideResult = analyzeAndOptimizeLoadConfig(gpu6Gb, gemma12bMeta, {
      goal: "balanced",
      platform: "win32",
    });
    expect(wideResult.strategy).toBe("dense_auto_fit");
    expect(wideResult.config.gpuLayers).toBe("auto");
    expect(wideResult.config.fit).toBe("on");
    expect(wideResult.config.fitTargetMib).toBe(512);
    expect(wideResult.config.nCpuFfn).toBe(0);
    expect(wideResult.config.contextSize).toBeLessThanOrEqual(8192);
    expect(
      wideResult.explanations.some((e) => e.summary.includes("dense weights must stream")),
    ).toBe(true);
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

    // Balanced goal uses --fit on with consistent per-device --fit-target (768 MiB on 12 GiB).
    const balancedLinux = analyzeAndOptimizeLoadConfig(gpu12Gb, moeMeta, {
      goal: "balanced",
      platform: "linux",
    });
    expect(balancedLinux.strategy).toBe("moe_auto_fit");
    expect(balancedLinux.config.gpuLayers).toBe("auto");
    expect(balancedLinux.config.fit).toBe("on");
    expect(balancedLinux.config.fitTargetMib).toBe(768);

    const balancedWin = analyzeAndOptimizeLoadConfig(gpu12Gb, moeMeta, {
      goal: "balanced",
      platform: "win32",
    });
    expect(balancedWin.strategy).toBe("moe_auto_fit");
    expect(balancedWin.config.fit).toBe("on");
    expect(balancedWin.config.fitTargetMib).toBe(768);
    expect(speedResult.config.moeCacheCpuShare).toBe(0);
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

  it("enforces real-world llama.cpp invariants across OSes, multi-GPU --fit, symmetric KV, and Windows MoE loading", () => {
    const GIB = 1024 * 1024 * 1024;
    const perLayer = Array.from({ length: 30 }, () => ({
      attentionBytes: 0.04 * GIB,
      denseFfnBytes: 0.02 * GIB,
      moeExpertBytes: 0.45 * GIB, // 13.5 GiB routed experts
    }));
    const gemma26bMeta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "gemma4",
      name: "Gemma 4 26B-A4B",
      fileSizeBytes: 15.9 * GIB,
      blockCount: 30,
      expertCount: 128,
      expertUsedCount: 8,
      contextLength: 262144,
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
        totalBytes: 15.9 * GIB,
        nonLayerBytes: 0.6 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 1.2 * GIB,
        denseFfnBytes: 0.6 * GIB,
        moeExpertBytes: 13.5 * GIB,
        perLayer,
      },
    });

    // 1. Windows 4C/8T + 24 GiB RAM (14.6 GiB free) + GTX 1660 Ti 6 GiB (5.26 GiB free)
    const winMidPc: HardwareInfo = {
      cpuThreads: 8,
      cpuPhysicalCores: 4,
      totalRamBytes: 23.94 * GIB,
      availableRamBytes: 14.58 * GIB,
      gpus: [
        {
          name: "NVIDIA GeForce GTX 1660 Ti",
          vramBytes: 6 * GIB,
          freeVramBytes: 5.26 * GIB,
          backend: "cuda",
        },
      ],
    };

    const winBalanced = analyzeAndOptimizeLoadConfig(winMidPc, gemma26bMeta, {
      goal: "balanced",
      platform: "win32",
    });
    expect(winBalanced.strategy).toBe("moe_auto_fit");
    expect(winBalanced.config.gpuLayers).toBe("auto");
    expect(winBalanced.config.fit).toBe("on");
    // Windows 6 GiB balanced uses --fit-target 512 MiB (safe WDDM floor, reclaiming 512 MiB).
    expect(winBalanced.config.fitTargetMib).toBe(512);
    // Uses all 4 physical cores (not 3).
    expect(winBalanced.config.threads).toBe(4);
    expect(winBalanced.config.threadsBatch).toBe(4);
    // Tight 6 GiB GPU caps balanced spilling MoE context at 16k so VRAM stays available for experts.
    expect(winBalanced.config.contextSize).toBeLessThanOrEqual(16384);
    // Symmetric KV cache only (never mixed q8_0/q4_0) with flashAttn on.
    expect(winBalanced.config.kvCacheTypeK).toBe(winBalanced.config.kvCacheTypeV);
    expect(winBalanced.config.flashAttn).toBe("on");
    // Moderate Windows RAM headroom (~2–3 GiB left): disables mmap (--load-mode none) without hard VirtualLock.
    expect(winBalanced.config.mlock).toBe(false);
    expect(winBalanced.config.noMmap).toBe(true);
    // Preserves a small lazy prompt cache instead of dropping straight to 0.
    expect(winBalanced.config.cacheRamMib ?? 0).toBeGreaterThanOrEqual(512);

    const winSpeed = analyzeAndOptimizeLoadConfig(winMidPc, gemma26bMeta, {
      goal: "max_speed",
      platform: "win32",
    });
    expect(winSpeed.strategy).toBe("moe_explicit_offload");
    expect(winSpeed.config.fit).toBe("off");
    expect(winSpeed.config.contextSize).toBeLessThanOrEqual(8192);
    expect(winSpeed.config.kvCacheTypeK).toBe(winSpeed.config.kvCacheTypeV);
    expect(winSpeed.config.moeCacheCpuShare).toBe(0);
    // Never enables a tiny < 10% thrashing MoE cache.
    expect(winSpeed.config.moeCacheMib).toBe(0);

    const winMaxCtx = analyzeAndOptimizeLoadConfig(winMidPc, gemma26bMeta, {
      goal: "max_context",
      platform: "win32",
    });
    expect(winMaxCtx.strategy).toBe("moe_auto_fit");
    expect(winMaxCtx.config.fit).toBe("on");
    expect(winMaxCtx.config.fitTargetMib).toBe(512);
    // Stops at Q8_0 once coherent long context (>= 16k) fits; never auto-degrades to Q4_0.
    expect(winMaxCtx.config.kvCacheTypeK).toBe("q8_0");
    expect(winMaxCtx.config.kvCacheTypeV).toBe("q8_0");
    expect(winMaxCtx.config.contextSize ?? 0).toBeGreaterThan(winBalanced.config.contextSize ?? 0);

    // 2. Multi-GPU + --fit on NEVER passes --tensor-split (would abort llama_params_fit) and clears stale split.
    const dualGpu: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 64 * GIB,
      availableRamBytes: 48 * GIB,
      gpus: [
        { name: "RTX 3060 #0", vramBytes: 6 * GIB, freeVramBytes: 5.5 * GIB, backend: "cuda" },
        { name: "RTX 3060 #1", vramBytes: 6 * GIB, freeVramBytes: 5.5 * GIB, backend: "cuda" },
      ],
    };
    const multiGpuFit = analyzeAndOptimizeLoadConfig(dualGpu, gemma26bMeta, {
      goal: "balanced",
      platform: "linux",
      currentConfig: { tensorSplit: [50, 50] },
    });
    expect(multiGpuFit.config.fit).toBe("on");
    expect(multiGpuFit.config.tensorSplit).toBeUndefined();
    expect(multiGpuFit.clearFields).toContain("tensorSplit");

    // 3. Apple Silicon unified Metal never enables mlock, noMmap, or redundant moeCacheMib.
    const appleSilicon: HardwareInfo = {
      cpuThreads: 12,
      cpuPhysicalCores: 12,
      cpuPerformanceCores: 6,
      totalRamBytes: 16 * GIB,
      availableRamBytes: 12 * GIB,
      gpus: [
        { name: "Apple M3 Pro", vramBytes: 12 * GIB, freeVramBytes: 10.8 * GIB, backend: "metal" },
      ],
    };
    const macMoe = analyzeAndOptimizeLoadConfig(appleSilicon, gemma26bMeta, {
      goal: "max_speed",
      platform: "darwin",
    });
    expect(macMoe.config.mlock).toBe(false);
    expect(macMoe.config.noMmap).toBe(false);
    expect(macMoe.config.moeCacheMib).toBe(0);

    // 4. Vulkan never enables moeCacheMib (avoids device buffer-limit crashes).
    const vulkanGpu: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 32 * GIB,
      availableRamBytes: 24 * GIB,
      gpus: [
        { name: "Radeon RX 7600", vramBytes: 8 * GIB, freeVramBytes: 7.4 * GIB, backend: "vulkan" },
      ],
    };
    const vulkanSpeed = analyzeAndOptimizeLoadConfig(vulkanGpu, gemma26bMeta, {
      goal: "max_speed",
      platform: "linux",
    });
    expect(vulkanSpeed.config.moeCacheMib).toBe(0);

    // 5. CPU-only with quantized KV always enables flashAttn "on" (required by llama-server for quantized V cache).
    const cpuMaxCtxHost: HardwareInfo = {
      cpuThreads: 16,
      cpuPhysicalCores: 8,
      totalRamBytes: 12 * GIB,
      availableRamBytes: 8 * GIB,
      gpus: [],
    };
    const cpuMaxCtx = analyzeAndOptimizeLoadConfig(
      cpuMaxCtxHost,
      { ...mockMeta, fileSizeBytes: 5 * GIB, contextLength: 131072 },
      { goal: "max_context", platform: "linux" },
    );
    expect(cpuMaxCtx.strategy).toBe("cpu_only");
    expect(cpuMaxCtx.config.kvCacheTypeK).toBe(cpuMaxCtx.config.kvCacheTypeV);
    if (cpuMaxCtx.config.kvCacheTypeV !== "f16") {
      expect(cpuMaxCtx.config.flashAttn).toBe("on");
    }

    // 6. Full GPU offload caps host threads to <= 8 to avoid idle spin-polling worker overhead.
    const highCoreHost: HardwareInfo = {
      cpuThreads: 64,
      cpuPhysicalCores: 32,
      totalRamBytes: 64 * GIB,
      availableRamBytes: 48 * GIB,
      gpus: [
        { name: "NVIDIA RTX 4090", vramBytes: 24 * GIB, freeVramBytes: 23 * GIB, backend: "cuda" },
      ],
    };
    const fullGpuHighCore = analyzeAndOptimizeLoadConfig(highCoreHost, mockMeta, {
      platform: "win32",
    });
    expect(fullGpuHighCore.strategy).toBe("full_gpu");
    expect(fullGpuHighCore.config.threads).toBe(8);
    expect(fullGpuHighCore.config.mlock).toBe(false);
    expect(fullGpuHighCore.config.noMmap).toBe(false);

    // 7. Qwen 3.5 4B hybrid SSM (3.22 GiB, 8 attention + 24 DeltaNet layers) on 6 GiB GPU:
    // Balanced and Max Speed keep lossless F16 KV, Max Context reaches 64k Q8_0 (never Q4_0),
    // and explicit huge target forcing Q4_0 emits a quality warning.
    const qwen35Meta: GgufDisplayMetadata = ggufDisplayMetadata({
      architecture: "qwen35",
      name: "Palette RP 4B",
      fileSizeBytes: 3.23 * GIB,
      blockCount: 32,
      contextLength: 262144,
      embeddingLength: 2560,
      attentionHeadCount: 16,
      attentionHeadCountKv: 4,
      attentionKeyLength: 256,
      attentionValueLength: 256,
      fullAttentionLayerCount: 8,
      swaLayerCount: 0,
      recurrentLayerCount: 24,
      recurrentStateBytes: 53 * 1024 * 1024,
      kvFullKeyDimsPerToken: 8192,
      kvFullValueDimsPerToken: 8192,
      kvSwaKeyDimsPerToken: 0,
      kvSwaValueDimsPerToken: 0,
      tensorBreakdown: {
        totalBytes: 3.22 * GIB,
        nonLayerBytes: 0.49 * GIB,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 1.0 * GIB,
        denseFfnBytes: 1.73 * GIB,
        moeExpertBytes: 0,
      },
    });
    const qwenBalanced = analyzeAndOptimizeLoadConfig(winMidPc, qwen35Meta, {
      goal: "balanced",
      platform: "win32",
    });
    expect(qwenBalanced.strategy).toBe("full_gpu");
    expect(qwenBalanced.config.kvCacheTypeK).toBe("f16");
    expect(qwenBalanced.config.kvCacheTypeV).toBe("f16");
    expect(qwenBalanced.config.contextSize).toBeGreaterThanOrEqual(32768);
    expect(
      qwenBalanced.explanations.some((e) => e.detail?.includes("24 recurrent/SSM layers")),
    ).toBe(true);

    const qwenSpeed = analyzeAndOptimizeLoadConfig(winMidPc, qwen35Meta, {
      goal: "max_speed",
      platform: "win32",
    });
    expect(qwenSpeed.strategy).toBe("full_gpu");
    expect(qwenSpeed.config.kvCacheTypeK).toBe("f16");
    expect(qwenSpeed.config.kvCacheTypeV).toBe("f16");
    expect(qwenSpeed.config.contextSize).toBe(16384);

    const qwenMaxCtx = analyzeAndOptimizeLoadConfig(winMidPc, qwen35Meta, {
      goal: "max_context",
      platform: "win32",
    });
    expect(qwenMaxCtx.strategy).toBe("full_gpu");
    expect(qwenMaxCtx.config.kvCacheTypeK).toBe("q8_0");
    expect(qwenMaxCtx.config.kvCacheTypeV).toBe("q8_0");
    expect(qwenMaxCtx.config.contextSize).toBeGreaterThanOrEqual(49152);
    expect(qwenMaxCtx.config.contextSize ?? 0).toBeGreaterThan(
      qwenBalanced.config.contextSize ?? 0,
    );

    const qwenExplicitQ4 = analyzeAndOptimizeLoadConfig(winMidPc, qwen35Meta, {
      goal: "max_context",
      targetContextSize: 98304,
      platform: "win32",
    });
    expect(qwenExplicitQ4.strategy).toBe("full_gpu");
    expect(qwenExplicitQ4.config.kvCacheTypeK).toBe("q4_0");
    expect(
      qwenExplicitQ4.explanations.some(
        (e) => e.kind === "warning" && e.summary.includes("4-bit (Q4_0)"),
      ),
    ).toBe(true);
  });
});
