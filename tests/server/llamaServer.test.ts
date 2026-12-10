/**
 * @packageDocumentation
 * Tests for llama-server command line argument construction and lifecycle.
 */

import { describe, expect, it, spyOn } from "bun:test";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import * as ggufReader from "../../src/server/ggufReader";
import {
  applyLoadedLoraScales,
  buildArgs,
  clearBootLogs,
  consumeLogs,
  getBootLogs,
  getBootLogTotal,
  getServerStatus,
  isLoadStalled,
  LoadCancelledError,
  loadModel,
  probeHealthEndpoint,
  pushBootLog,
  requestUnloadModel,
  resolveChatTemplateForSpawn,
} from "../../src/server/llamaServer";
import { getAppDataDir } from "../../src/server/persistence/db";
import { GEMMA4_FOLLOWUP_THOUGHT_MARKER } from "../../src/shared/gemma4ChatTemplate";
import { formatLlamaServerCommand } from "../../src/shared/llamaArgs";
import type { ModelLoadConfig } from "../../src/shared/types";

const baseConfig: ModelLoadConfig = {
  modelPath: "/models/model.gguf",
  contextSize: 4096,
  contextShift: false,
  gpuLayers: 33,
  threads: 4,
  batchSize: 512,
  microBatchSize: 128,
  ropeScaling: "none",
  ropeFreqBase: 10000,
  ropeFreqScale: 1.0,
  kvCacheTypeK: "f16",
  kvCacheTypeV: "f16",
  mlock: true,
  noMmap: false,
  contBatching: true,
  flashAttn: "on",
  swaFull: false,
  noKvOffload: false,
  cacheReuse: 0,
  contextCheckpoints: 32,
};

describe("llamaServer", () => {
  it("buildArgs constructs correct flags array", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
    };

    const args = buildArgs(config, 12345);

    expect(args).toContain("--model");
    expect(args[args.indexOf("--model") + 1]).toBe("/models/model.gguf");

    expect(args).toContain("--port");
    expect(args[args.indexOf("--port") + 1]).toBe("12345");

    expect(args).toContain("--n-gpu-layers");
    expect(args[args.indexOf("--n-gpu-layers") + 1]).toBe("33");
    const allLayers = buildArgs({ ...config, gpuLayers: -1 }, 12345);
    expect(allLayers[allLayers.indexOf("--n-gpu-layers") + 1]).toBe("all");
    const explicitAllLayers = buildArgs({ ...config, gpuLayers: "all" }, 12345);
    expect(explicitAllLayers[explicitAllLayers.indexOf("--n-gpu-layers") + 1]).toBe("all");
    const autoLayers = buildArgs({ ...config, gpuLayers: "auto" }, 12345);
    expect(autoLayers[autoLayers.indexOf("--n-gpu-layers") + 1]).toBe("auto");
    expect(args).not.toContain("--fit");
    expect(args).not.toContain("--cpu-moe");
    expect(args).not.toContain("--n-cpu-moe");
    expect(args).not.toContain("--moe-cache-mib");
    expect(args).not.toContain("--moe-cache-cpu-share");

    expect(args).toContain("--load-mode");
    expect(args[args.indexOf("--load-mode") + 1]).toBe("mmap+mlock");
    expect(args).not.toContain("--mlock");
    expect(args).not.toContain("--no-mmap");
    expect(args).toContain("--parallel");
    expect(args[args.indexOf("--parallel") + 1]).toBe("1");
    expect(args).toContain("--no-webui");
    expect(args).not.toContain("--webui");
    expect(args).not.toContain("--jinja");
    expect(args).not.toContain("--reasoning");
    expect(args).toContain("--cont-batching");
    expect(args).toContain("--flash-attn");
    expect(args[args.indexOf("--flash-attn") + 1]).toBe("on");

    expect(args).toContain("--kv-offload");
    expect(args).toContain("--cache-reuse");
    expect(args[args.indexOf("--cache-reuse") + 1]).toBe("0");
    expect(args).toContain("--ctx-checkpoints");
    expect(args[args.indexOf("--ctx-checkpoints") + 1]).toBe("32");
    expect(args).not.toContain("--chat-template-file");
    expect(args).toContain("--media-path");
    expect(args[args.indexOf("--media-path") + 1]).toBe(path.join(getAppDataDir(), "attachments"));
  });

  it("adds optional arguments when provided", () => {
    const config: Partial<ModelLoadConfig> = {
      modelPath: "/test",
      mainGpu: 1,
      tensorSplit: [0.3, 0.7],
      numa: "distribute",
      logLevel: 3,
      seedOverride: 42,
    };

    const args = buildArgs(config as ModelLoadConfig, 8080);

    expect(args).toContain("--main-gpu");
    expect(args[args.indexOf("--main-gpu") + 1]).toBe("1");

    expect(args).toContain("--tensor-split");
    expect(args[args.indexOf("--tensor-split") + 1]).toBe("0.3,0.7");

    expect(args).toContain("--numa");
    expect(args[args.indexOf("--numa") + 1]).toBe("distribute");

    expect(args).toContain("--log-verbosity");
    expect(args[args.indexOf("--log-verbosity") + 1]).toBe("3");

    expect(args).toContain("--seed");
    expect(args[args.indexOf("--seed") + 1]).toBe("42");
  });

  it("adds speculative decoding flags when configured", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      specType: "draft-mtp",
      specDraftNMax: 12,
      specDraftNMin: 2,
      specDraftPMin: 0.85,
    };

    const args = buildArgs(config, 8080);

    expect(args).toContain("--spec-type");
    expect(args[args.indexOf("--spec-type") + 1]).toBe("draft-mtp");
    expect(args).toContain("--spec-draft-n-max");
    expect(args[args.indexOf("--spec-draft-n-max") + 1]).toBe("12");
    expect(args).toContain("--spec-draft-n-min");
    expect(args[args.indexOf("--spec-draft-n-min") + 1]).toBe("2");
    expect(args).toContain("--spec-draft-p-min");
    expect(args[args.indexOf("--spec-draft-p-min") + 1]).toBe("0.85");
  });

  it("adds draft model path for draft-mtp attached assistants", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      specType: "draft-mtp",
      specDraftModelPath: "/models/gemma4-assistant.gguf",
      specDraftNMax: 4,
    };

    const args = buildArgs(config, 8080);

    expect(args[args.indexOf("--spec-type") + 1]).toBe("draft-mtp");
    expect(args).toContain("--spec-draft-model");
    expect(args[args.indexOf("--spec-draft-model") + 1]).toBe("/models/gemma4-assistant.gguf");
  });

  it("adds draft model path for draft-simple mode", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      specType: "draft-simple",
      specDraftModelPath: "/models/draft.gguf",
      specDraftNMax: 8,
    };

    const args = buildArgs(config, 8080);

    expect(args).toContain("--spec-type");
    expect(args[args.indexOf("--spec-type") + 1]).toBe("draft-simple");
    expect(args).toContain("--spec-draft-model");
    expect(args[args.indexOf("--spec-draft-model") + 1]).toBe("/models/draft.gguf");
  });

  it("adds --spec-type for DFlash, DSpark, and Eagle3 draft companions", () => {
    const cases = [
      { specType: "draft-dflash", draftPath: "/models/model-dflash.gguf" },
      { specType: "draft-dspark", draftPath: "/models/model-dspark.gguf" },
      { specType: "draft-eagle3", draftPath: "/models/model-eagle3.gguf" },
    ] as const;

    for (const testCase of cases) {
      const args = buildArgs(
        {
          ...baseConfig,
          specType: testCase.specType,
          specDraftModelPath: testCase.draftPath,
        },
        8080,
      );
      expect(args[args.indexOf("--spec-type") + 1]).toBe(testCase.specType);
      expect(args[args.indexOf("--spec-draft-model") + 1]).toBe(testCase.draftPath);
    }
  });

  it("emits --fit and MoE offloading flags cleanly without redundant cache share", () => {
    const cpuMoeArgs = buildArgs(
      {
        ...baseConfig,
        gpuLayers: -1,
        fit: "off",
        cpuMoe: true,
        nCpuMoe: 12,
        moeCacheMib: 2048,
        moeCacheCpuShare: 0.9,
      },
      8080,
    );
    expect(cpuMoeArgs[cpuMoeArgs.indexOf("--fit") + 1]).toBe("off");
    expect(cpuMoeArgs).toContain("--cpu-moe");
    expect(cpuMoeArgs).not.toContain("--n-cpu-moe");
    expect(cpuMoeArgs[cpuMoeArgs.indexOf("--moe-cache-mib") + 1]).toBe("2048");
    expect(cpuMoeArgs[cpuMoeArgs.indexOf("--moe-cache-cpu-share") + 1]).toBe("0.9");

    const partialMoeArgs = buildArgs(
      {
        ...baseConfig,
        gpuLayers: -1,
        fit: "on",
        cpuMoe: false,
        nCpuMoe: 24,
        moeCacheMib: 0,
        moeCacheCpuShare: 0.9,
      },
      8080,
    );
    expect(partialMoeArgs[partialMoeArgs.indexOf("--fit") + 1]).toBe("on");
    expect(partialMoeArgs).not.toContain("--cpu-moe");
    expect(partialMoeArgs[partialMoeArgs.indexOf("--n-cpu-moe") + 1]).toBe("24");
    expect(partialMoeArgs).not.toContain("--moe-cache-mib");
    expect(partialMoeArgs).not.toContain("--moe-cache-cpu-share");
  });

  it("emits --lora with comma-separated paths and uses --lora-init-without-apply for custom scales", () => {
    const unitScaleArgs = buildArgs(
      {
        ...baseConfig,
        loraAdapters: [
          { path: "D:\\Models\\sompoa.gguf", scale: 1, enabled: true },
          { path: "D:\\Models\\disabled.gguf", scale: 0.5, enabled: false },
        ],
      },
      8080,
    );
    expect(unitScaleArgs[unitScaleArgs.indexOf("--lora") + 1]).toBe("D:\\Models\\sompoa.gguf");
    expect(unitScaleArgs).not.toContain("--lora-scaled");
    expect(unitScaleArgs).not.toContain("--lora-init-without-apply");

    const customScaleArgs = buildArgs(
      {
        ...baseConfig,
        loraAdapters: [
          { path: "D:\\Models\\sompoa.gguf", scale: 0.8, enabled: true },
          { path: "D:\\Models\\gutenberg.gguf", scale: 0.4, enabled: true },
        ],
      },
      8080,
    );
    expect(customScaleArgs[customScaleArgs.indexOf("--lora") + 1]).toBe(
      "D:\\Models\\sompoa.gguf,D:\\Models\\gutenberg.gguf",
    );
    expect(customScaleArgs).toContain("--lora-init-without-apply");
    expect(customScaleArgs).not.toContain("--lora-scaled");
  });

  it("applyLoadedLoraScales reads loaded adapter IDs and posts exact configured scales", async () => {
    const originalFetch = globalThis.fetch;
    let postedBody: unknown = null;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.endsWith("/lora-adapters") && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify([
            { id: 0, path: "d:/models/sompoa.gguf", scale: 0 },
            { id: 1, path: "d:/models/gutenberg.gguf", scale: 0 },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/lora-adapters") && init?.method === "POST") {
        postedBody = JSON.parse(String(init.body));
        return new Response("{}", { status: 200 });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    try {
      await applyLoadedLoraScales(18080, [
        { path: "D:\\Models\\sompoa.gguf", scale: 0.75, enabled: true },
        { path: "D:\\Models\\gutenberg.gguf", scale: 0.35, enabled: true },
      ]);
      expect(postedBody).toEqual([
        { id: 0, scale: 0.75 },
        { id: 1, scale: 0.35 },
      ]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("handles loadMmproj false, cacheRamMib, and CLI command formatting", () => {
    const withProjector = buildArgs(
      {
        ...baseConfig,
        mmProjPath: "D:\\My Models\\mmproj.gguf",
        loadMmproj: true,
        cacheRamMib: 1024,
      },
      8080,
    );
    expect(withProjector[withProjector.indexOf("--mmproj") + 1]).toBe("D:\\My Models\\mmproj.gguf");
    expect(withProjector[withProjector.indexOf("--cache-ram") + 1]).toBe("1024");

    const withoutProjector = buildArgs(
      {
        ...baseConfig,
        mmProjPath: "D:\\My Models\\mmproj.gguf",
        loadMmproj: false,
        cacheRamMib: 0,
      },
      8080,
    );
    expect(withoutProjector).not.toContain("--mmproj");
    expect(withoutProjector[withoutProjector.indexOf("--cache-ram") + 1]).toBe("0");

    const unlimitedCache = buildArgs({ ...baseConfig, cacheRamMib: -1 }, 8080);
    expect(unlimitedCache[unlimitedCache.indexOf("--cache-ram") + 1]).toBe("-1");
    expect(buildArgs(baseConfig, 8080)).not.toContain("--cache-ram");

    const formatted = formatLlamaServerCommand(withProjector);
    expect(formatted).toContain('"D:\\My Models\\mmproj.gguf"');
    expect(formatted).toContain("--cache-ram 1024");
  });

  it("emits --fit-target, --n-cpu-ffn, and --slot-save-path according to load config", () => {
    const tuned = buildArgs(
      {
        ...baseConfig,
        gpuLayers: "auto",
        fit: "on",
        fitTargetMib: 384,
        nCpuFfn: 8,
        slotCacheEnabled: true,
      },
      8080,
    );
    expect(tuned[tuned.indexOf("--fit-target") + 1]).toBe("384");
    expect(tuned[tuned.indexOf("--n-cpu-ffn") + 1]).toBe("8");
    expect(tuned[tuned.indexOf("--slot-save-path") + 1]).toBe(
      path.join(getAppDataDir(), "slot-cache"),
    );

    const fitOffAndNoSlot = buildArgs(
      {
        ...baseConfig,
        fit: "off",
        fitTargetMib: 384,
        nCpuFfn: 0,
        slotCacheEnabled: false,
      },
      8080,
    );
    expect(fitOffAndNoSlot).not.toContain("--fit-target");
    expect(fitOffAndNoSlot).not.toContain("--n-cpu-ffn");
    expect(fitOffAndNoSlot).not.toContain("--slot-save-path");

    // Omitting slotCacheEnabled or gpuLayers must match llama-server defaults (disabled / auto).
    expect(buildArgs(baseConfig, 8080)).not.toContain("--slot-save-path");
    const omittedGpuLayers = buildArgs(
      { ...baseConfig, gpuLayers: undefined as unknown as ModelLoadConfig["gpuLayers"] },
      8080,
    );
    expect(omittedGpuLayers[omittedGpuLayers.indexOf("--n-gpu-layers") + 1]).toBe("auto");
  });

  it("omits speculative decoding flags when mode is off", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      specType: "off",
    };

    const args = buildArgs(config, 8080);

    expect(args).not.toContain("--spec-type");
    expect(args).not.toContain("--spec-draft-n-max");
    expect(args).not.toContain("--spec-draft-model");
  });

  it("adds image-max-tokens and default image-min-tokens without inflating non-Gemma ubatch", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      gpuLayers: 0,
      threads: 1,
      batchSize: 1,
      microBatchSize: 1,
      ropeFreqBase: 0,
      ropeFreqScale: 0,
      mlock: false,
      contBatching: false,
      flashAttn: "off",
      noKvOffload: true,
      imageMaxTokens: 560,
    };

    const args = buildArgs(config, 8080, "qwen3vl");

    expect(args).toContain("--image-min-tokens");
    expect(args[args.indexOf("--image-min-tokens") + 1]).toBe("70");
    expect(args).toContain("--image-max-tokens");
    expect(args[args.indexOf("--image-max-tokens") + 1]).toBe("560");
    expect(args[args.indexOf("--ubatch-size") + 1]).toBe("1");
  });

  it("raises Gemma 4 ubatch to n_tokens only when a vision projector is actively loaded", () => {
    const withVision: ModelLoadConfig = {
      ...baseConfig,
      mmProjPath: "/models/gemma4-mmproj.gguf",
      batchSize: 512,
      microBatchSize: 128,
      imageMaxTokens: 560,
    };

    const args = buildArgs(withVision, 8080, "gemma4");

    expect(args[args.indexOf("--ubatch-size") + 1]).toBe("560");
    expect(Number(args[args.indexOf("--batch-size") + 1])).toBeGreaterThanOrEqual(560);
    expect(args).toContain("--image-min-tokens");
    expect(args[args.indexOf("--image-min-tokens") + 1]).toBe("70");
    expect(args).toContain("--reasoning");
    expect(args[args.indexOf("--reasoning") + 1]).toBe("on");

    // Text-only Gemma 4 (no mmProjPath or loadMmproj: false) keeps its configured ubatch untouched.
    const textOnly = buildArgs(
      { ...baseConfig, batchSize: 2048, microBatchSize: 512, imageMaxTokens: 560 },
      8080,
      "gemma4",
    );
    expect(textOnly[textOnly.indexOf("--ubatch-size") + 1]).toBe("512");

    const disabledVision = buildArgs(
      { ...withVision, loadMmproj: false, batchSize: 2048, microBatchSize: 512 },
      8080,
      "gemma4",
    );
    expect(disabledVision[disabledVision.indexOf("--ubatch-size") + 1]).toBe("512");
  });

  it("patches Gemma 4 load-preset Jinja so follow-up turns open thought", async () => {
    const template = `{%- set enable_thinking = enable_thinking | default(false) -%}
{{- '<|think|>' -}}
{{- '<|channel>thought' -}}
{%- if add_generation_prompt -%}
{{- '<|turn>model\\n' -}}
{%- endif -%}`;
    const resolved = await resolveChatTemplateForSpawn(
      { ...baseConfig, chatTemplateContent: template },
      "gemma4",
    );
    expect(resolved).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);
    expect(resolved).toContain("{%- if enable_thinking -%}");
  });

  it("strips mismatched empty-thought prefills for Gemma 4 edge checkpoints while preserving them for 12B/26B/31B", async () => {
    const template31B = `{%- set enable_thinking = enable_thinking | default(false) -%}
{{- '<|think|>' -}}
{{- '<|channel>thought' -}}
{%- if add_generation_prompt -%}
  {{- '<|turn>model\\n' -}}
  {%- if not enable_thinking -%}
    {{- '<|channel>thought\\n<channel|>' -}}
  {%- endif -%}
{%- endif -%}`;

    const forEdge = await resolveChatTemplateForSpawn(
      { ...baseConfig, chatTemplateContent: template31B },
      "gemma4",
      null,
      true,
    );
    expect(forEdge).not.toContain("<|channel>thought\\n<channel|>");
    expect(forEdge).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);

    const forDense = await resolveChatTemplateForSpawn(
      { ...baseConfig, chatTemplateContent: template31B },
      "gemma4",
      null,
      false,
    );
    expect(forDense).toContain("<|channel>thought\\n<channel|>");
    expect(forDense).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);

    // When no override is set and the GGUF header has not been pre-parsed,
    // edge detection comes from the GGUF metadata parse itself.
    const spy = spyOn(ggufReader, "parseGgufMetadata").mockResolvedValue({
      architecture: "gemma4",
      name: "gemma-4-e4b",
      fileSizeBytes: 1,
      contextLength: 131072,
      embeddingLength: 2560,
      attentionHeadCount: 8,
      attentionHeadCountKv: 2,
      perLayerInputEmbeddingLength: 256,
      sharedKvLayers: 18,
      blockCount: 42,
      feedForwardLength: 10240,
      quantType: "Q4_0",
      hasVisionEncoder: false,
      hasAudioEncoder: false,
      hasToolCalling: false,
      isDraftModel: false,
      defaultTemperature: undefined,
      defaultTopK: undefined,
      defaultTopP: undefined,
      defaultMinP: undefined,
      defaultRepeatPenalty: undefined,
      chatTemplate: template31B,
    });
    try {
      const { chatTemplateContent: _template, ...configWithoutTemplate } = baseConfig;
      const fromEdgeGguf = await resolveChatTemplateForSpawn(
        { ...configWithoutTemplate, modelPath: "gemma-e4b.gguf" },
        "gemma4",
      );
      expect(fromEdgeGguf).not.toContain("<|channel>thought\\n<channel|>");
      expect(fromEdgeGguf).toContain(GEMMA4_FOLLOWUP_THOUGHT_MARKER);
    } finally {
      spy.mockRestore();
    }
  });

  it("does not patch non-Gemma chat template overrides", async () => {
    const template = "{%- if add_generation_prompt -%}{{ bos_token }}{%- endif -%}";
    const resolved = await resolveChatTemplateForSpawn(
      { ...baseConfig, chatTemplateContent: template },
      "qwen3",
    );
    expect(resolved).toBe(template);
  });

  it("reads a Gemma 4 GGUF template once when the header was already parsed", async () => {
    const template = "{%- if add_generation_prompt -%}{{ bos_token }}{%- endif -%}";
    const spy = spyOn(ggufReader, "parseGgufMetadata").mockResolvedValue({
      architecture: "gemma4",
      name: "gemma",
      fileSizeBytes: 1,
      contextLength: 4096,
      embeddingLength: 1,
      attentionHeadCount: 1,
      attentionHeadCountKv: 1,
      blockCount: 1,
      feedForwardLength: 1,
      quantType: "Q4",
      hasVisionEncoder: false,
      hasAudioEncoder: false,
      hasToolCalling: false,
      isDraftModel: false,
      defaultTemperature: undefined,
      defaultTopK: undefined,
      defaultTopP: undefined,
      defaultMinP: undefined,
      defaultRepeatPenalty: undefined,
      chatTemplate: template,
    });
    try {
      const { chatTemplateContent: _template, ...configWithoutTemplate } = baseConfig;
      const fromHeader = await resolveChatTemplateForSpawn(
        { ...configWithoutTemplate, modelPath: "gemma.gguf" },
        "gemma4",
        template,
      );
      expect(fromHeader).toContain(template);
      expect(spy).not.toHaveBeenCalled();

      await resolveChatTemplateForSpawn(
        { ...configWithoutTemplate, modelPath: "gemma.gguf" },
        "gemma4",
      );
      expect(spy).toHaveBeenCalledTimes(1);
    } finally {
      spy.mockRestore();
    }
  });

  it("emits an explicit image-min-tokens override alongside image-max-tokens", () => {
    const withBoth: ModelLoadConfig = {
      ...baseConfig,
      imageMaxTokens: 560,
      imageMinTokens: 70,
    };
    const withMinOnly: ModelLoadConfig = {
      ...baseConfig,
      imageMinTokens: 70,
    };

    const bothArgs = buildArgs(withBoth, 8080);
    const minOnlyArgs = buildArgs(withMinOnly, 8080);

    expect(bothArgs).toContain("--image-min-tokens");
    expect(bothArgs[bothArgs.indexOf("--image-min-tokens") + 1]).toBe("70");
    expect(minOnlyArgs).not.toContain("--image-min-tokens");
    expect(minOnlyArgs).not.toContain("--image-max-tokens");
  });

  it("does not emit image-min-tokens when no image budget is configured", () => {
    const config: ModelLoadConfig = {
      ...baseConfig,
      gpuLayers: 0,
      threads: 1,
      batchSize: 1,
      microBatchSize: 1,
      ropeFreqBase: 0,
      ropeFreqScale: 0,
      mlock: false,
      contBatching: false,
      flashAttn: "off",
      noKvOffload: true,
    };

    const args = buildArgs(config, 8080);

    expect(args).not.toContain("--image-min-tokens");
    expect(args).not.toContain("--image-max-tokens");
    expect(args[args.indexOf("--ubatch-size") + 1]).toBe("1");
  });

  it("emits --video-fps from the load config, defaulting to llama-server's 4 fps", () => {
    const defaultArgs = buildArgs(baseConfig, 8080);
    expect(defaultArgs).toContain("--video-fps");
    expect(defaultArgs[defaultArgs.indexOf("--video-fps") + 1]).toBe("4");

    const customArgs = buildArgs({ ...baseConfig, videoFps: 1.5 }, 8080);
    expect(customArgs[customArgs.indexOf("--video-fps") + 1]).toBe("1.5");
  });

  it("rejects invalid llama-server port ranges before spawning", async () => {
    await expect(loadModel(baseConfig, "/missing/llama-server", 13000, 12000)).rejects.toThrow(
      "minimum exceeds maximum",
    );
  });

  it("resets status to idle when load fails after status is set to loading", async () => {
    const dummyBin = path.join(os.tmpdir(), `llamaforge-dummy-bin-${Date.now()}`);
    await Bun.write(dummyBin, "not-an-executable");
    if (process.platform !== "win32") {
      await fs.chmod(dummyBin, 0o755);
    }
    const writeSpy = spyOn(Bun, "write").mockRejectedValue(new Error("disk full"));
    try {
      await expect(
        loadModel(
          { ...baseConfig, chatTemplateContent: "{{ bos_token }}" },
          dummyBin,
          18000,
          18010,
        ),
      ).rejects.toThrow("disk full");
      expect(getServerStatus().status).toBe("idle");
    } finally {
      writeSpy.mockRestore();
      await fs.unlink(dummyBin).catch(() => undefined);
    }
  });

  it("keeps counting boot logs after the ring buffer is full", () => {
    clearBootLogs();
    try {
      for (let index = 0; index < 1000; index += 1) {
        pushBootLog(`boot ${index}`);
      }
      expect(getBootLogs()).toHaveLength(1000);
      expect(getBootLogTotal()).toBe(1000);

      pushBootLog("boot past the cap");
      expect(getBootLogs()).toHaveLength(1000);
      expect(getBootLogs()).toContain("boot past the cap");
      expect(getBootLogTotal()).toBe(1001);
    } finally {
      clearBootLogs();
    }
  });

  it("treats the stall boundaries as still healthy", () => {
    const quietFailMs = 3 * 60 * 1000;
    const startedAt = 1_000_000;

    expect(
      isLoadStalled({
        now: startedAt + 60_000,
        startedAt,
        lastProgressAt: startedAt - quietFailMs - 1,
        quietFailMs,
      }),
    ).toBe(false);

    expect(
      isLoadStalled({
        now: startedAt + 60_001,
        startedAt,
        lastProgressAt: startedAt - quietFailMs,
        quietFailMs,
      }),
    ).toBe(true);

    const now = startedAt + 5 * 60 * 1000;
    expect(
      isLoadStalled({
        now,
        startedAt,
        lastProgressAt: now - quietFailMs,
        quietFailMs,
      }),
    ).toBe(false);
    expect(
      isLoadStalled({
        now: now + 1,
        startedAt,
        lastProgressAt: now - quietFailMs,
        quietFailMs,
      }),
    ).toBe(true);
  });

  it("records a final log line that has no trailing newline", async () => {
    clearBootLogs();
    try {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new TextEncoder().encode("partial line without newline"));
          controller.close();
        },
      });
      await consumeLogs(stream, "info");
      expect(getBootLogs()).toContain("partial line without newline");
      expect(getBootLogTotal()).toBe(1);
    } finally {
      clearBootLogs();
    }
  });

  it("closes a health probe when the server never writes", async () => {
    let closed = false;
    const server = Bun.listen({
      hostname: "127.0.0.1",
      port: 0,
      socket: {
        open() {},
        data() {},
        close() {
          closed = true;
        },
      },
    });
    try {
      const started = Date.now();
      const healthy = await probeHealthEndpoint(server.port);
      expect(healthy).toBe(false);
      expect(Date.now() - started).toBeLessThan(2_000);
      const deadline = Date.now() + 500;
      while (!closed && Date.now() < deadline) {
        await Bun.sleep(10);
      }
      expect(closed).toBe(true);
    } finally {
      server.stop(true);
    }
  });

  it("returns a cancelled error when unload interrupts a load", async () => {
    const script = path.join(os.tmpdir(), `llamaforge-sleep-${Date.now()}.cmd`);
    await Bun.write(script, "@echo off\r\nping -n 30 127.0.0.1 >nul\r\n");
    const pending = loadModel({ ...baseConfig, modelPath: script }, script, 19100, 19120);
    const deadline = Date.now() + 4000;
    while (getServerStatus().status !== "loading" && Date.now() < deadline) {
      await Bun.sleep(10);
    }
    await requestUnloadModel();
    await expect(pending).rejects.toBeInstanceOf(LoadCancelledError);
    expect(getServerStatus().status).toBe("idle");
    await Bun.file(script)
      .delete()
      .catch(() => undefined);
  }, 20000);

  it("resolves health probes immediately once a valid JSON ok payload arrives on keep-alive sockets", async () => {
    const server = Bun.listen({
      hostname: "127.0.0.1",
      port: 0,
      socket: {
        open() {},
        data(socket) {
          const body = JSON.stringify({ status: "ok" });
          // Intentionally keep the socket open after writing HTTP/1.1 200 OK.
          socket.write(
            `HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n${body}`,
          );
        },
      },
    });
    try {
      const started = Date.now();
      const healthy = await probeHealthEndpoint(server.port);
      expect(healthy).toBe(true);
      expect(Date.now() - started).toBeLessThan(500);
    } finally {
      server.stop(true);
    }
  });

  it("rejects HTTP 200 health probes whose body is not llama-server status ok JSON", async () => {
    const nonJsonServer = Bun.listen({
      hostname: "127.0.0.1",
      port: 0,
      socket: {
        open() {},
        data(socket) {
          socket.write("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK");
        },
      },
    });
    const loadingServer = Bun.listen({
      hostname: "127.0.0.1",
      port: 0,
      socket: {
        open() {},
        data(socket) {
          const body = JSON.stringify({ status: "loading model" });
          socket.write(
            `HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n${body}`,
          );
        },
      },
    });
    try {
      expect(await probeHealthEndpoint(nonJsonServer.port)).toBe(false);
      expect(await probeHealthEndpoint(loadingServer.port)).toBe(false);
    } finally {
      nonJsonServer.stop(true);
      loadingServer.stop(true);
    }
  });

  it("bounds buffer growth in consumeLogs for newline-free streams", async () => {
    clearBootLogs();
    try {
      const hugeChunk = "x".repeat(70_000);
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(hugeChunk));
          controller.close();
        },
      });
      await consumeLogs(stream, "info");
      expect(getBootLogTotal()).toBeGreaterThanOrEqual(2);
    } finally {
      clearBootLogs();
    }
  });

  it("maps application logLevel to llama-server verbosity flags unless overridden on the preset", () => {
    const baseWithoutOverride: ModelLoadConfig = { ...baseConfig };
    delete baseWithoutOverride.logLevel;

    expect(buildArgs(baseWithoutOverride, 8080, undefined, "off")).toEqual(
      expect.arrayContaining(["--log-verbosity", "1"]),
    );
    expect(buildArgs(baseWithoutOverride, 8080, undefined, "error")).toEqual(
      expect.arrayContaining(["--log-verbosity", "1"]),
    );
    expect(buildArgs(baseWithoutOverride, 8080, undefined, "warn")).toEqual(
      expect.arrayContaining(["--log-verbosity", "2"]),
    );
    expect(buildArgs(baseWithoutOverride, 8080, undefined, "info")).toEqual(
      expect.arrayContaining(["--log-verbosity", "3"]),
    );
    expect(buildArgs(baseWithoutOverride, 8080, undefined, "debug")).toEqual(
      expect.arrayContaining(["--log-verbosity", "5"]),
    );
    const verboseArgs = buildArgs(baseWithoutOverride, 8080, undefined, "verbose");
    expect(verboseArgs).toContain("--log-verbose");
    expect(verboseArgs).not.toContain("--log-verbosity");

    // Explicit per-preset numeric override wins over appLogLevel.
    const overrideArgs = buildArgs({ ...baseWithoutOverride, logLevel: 4 }, 8080, undefined, "off");
    expect(overrideArgs).toContain("--log-verbosity");
    expect(overrideArgs[overrideArgs.indexOf("--log-verbosity") + 1]).toBe("4");
  });
});
