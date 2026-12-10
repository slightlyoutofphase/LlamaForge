/**
 * @packageDocumentation
 * Tests for GGUF metadata parsing and edge case handling.
 */

import { describe, expect, it, mock } from "bun:test";
import { gguf as readGgufFile } from "@huggingface/gguf";

const readRealGguf = readGgufFile;

// Fixture paths stay synthetic. Any other path, including a real projector
// opened by another file in this process, uses the library's own parser.
mock.module("@huggingface/gguf", () => {
  return {
    gguf: async (filePath: string, options?: { allowLocalFile?: boolean }) => {
      if (filePath === "fail.gguf") throw new Error("Parse failed");
      if (filePath === "mmproj-flags.gguf") {
        return {
          metadata: {
            "general.architecture": "clip",
            "clip.has_vision_encoder": true,
            "clip.has_audio_encoder": 1,
          },
        };
      }
      if (filePath === "audio-only-mmproj.gguf") {
        return {
          metadata: {
            "general.architecture": "clip",
            "clip.has_vision_encoder": false,
            "clip.has_audio_encoder": true,
            "clip.projector_type": "audio",
          },
        };
      }
      if (filePath === "clip-projector.gguf") {
        return {
          metadata: {
            "general.architecture": "clip",
            "clip.projector_type": "gemma4",
          },
        };
      }
      if (filePath === "temp_new.gguf") {
        return {
          metadata: {
            "general.architecture": "llama",
            "general.sampling.temp": 0.8,
          },
        };
      }
      if (filePath === "tools-template.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.name": "Tool Model",
            "tokenizer.chat_template":
              "{%- if tools %}{% for tool in tools %}{{ tool.function.name }}{% endfor %}{% endif %}{% for message in messages %}{% if message.tool_calls %}{{ message.tool_calls }}{% endif %}{{ message.content }}{% endfor %}",
          },
        };
      }
      if (filePath === "gemma4-e4b.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.name": "Gemma 4 E4B",
            "gemma4.embedding_length_per_layer_input": 256,
            "gemma4.attention.shared_kv_layers": 18,
          },
        };
      }
      if (filePath === "gemma4-12b.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.name": "Gemma 4 12B",
            "gemma4.embedding_length_per_layer_input": 0,
            "gemma4.attention.shared_kv_layers": 0,
            "gemma4.expert_count": 0,
          },
        };
      }
      if (filePath === "gemma4-26b-moe.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.name": "Gemma 4 26B-A4B",
            "gemma4.block_count": 30,
            "gemma4.expert_count": 128,
            "gemma4.expert_used_count": 8,
          },
        };
      }
      if (filePath === "gemma4-swa-tensors.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.name": "Gemma 4 SWA Test",
            "gemma4.context_length": 131072,
            "gemma4.block_count": 6,
            "gemma4.embedding_length": 2048,
            "gemma4.attention.head_count": 8,
            "gemma4.attention.head_count_kv": 4,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256,
            "gemma4.attention.sliding_window": 1024,
            "gemma4.attention.sliding_window_pattern": [true, true, false, true, true, false],
            "gemma4.attention.shared_kv_layers": 2,
          },
          tensorInfos: [
            { name: "token_embd.weight", n_dims: 2, shape: [2048n, 256000n], dtype: 1, offset: 0n },
            {
              name: "per_layer_token_embd.weight",
              n_dims: 2,
              shape: [256n, 256000n],
              dtype: 8,
              offset: 100n,
            },
            {
              name: "blk.0.attn_q.weight",
              n_dims: 2,
              shape: [2048n, 2048n],
              dtype: 8,
              offset: 200n,
            },
            {
              name: "blk.0.ffn_gate.weight",
              n_dims: 2,
              shape: [2048n, 8192n],
              dtype: 12,
              offset: 300n,
            },
            {
              name: "blk.1.ffn_gate_exps.weight",
              n_dims: 3,
              shape: [2048n, 2048n, 8n],
              dtype: 12,
              offset: 400n,
            },
          ],
        };
      }
      if (filePath === "gemma4-sompoa-lora.gguf") {
        return {
          metadata: {
            "general.architecture": "gemma4",
            "general.type": "adapter",
            "adapter.type": "lora",
            "general.name": "Gemma 4 26B A4B SOMPOA LoRA",
            "general.base_model.0.name": "Gemma 4 26B A4B",
          },
        };
      }
      if (filePath === "hybrid-array.gguf") {
        return {
          metadata: {
            "general.architecture": "nemotron_h",
            "general.name": "Hybrid Array Model",
            "nemotron_h.context_length": 32768,
            "nemotron_h.block_count": 4,
            "nemotron_h.attention.head_count": 32,
            "nemotron_h.attention.head_count_kv": [8, 0, 8, 0],
            "nemotron_h.attention.key_length": 256,
            "nemotron_h.attention.value_length": 128,
            "nemotron_h.feed_forward_length": [8192, 4096, 8192, 4096],
          },
        };
      }
      if (filePath === "qwen35-hybrid-ssm.gguf") {
        return {
          metadata: {
            "general.architecture": "qwen35",
            "general.name": "Qwen 3.5 4B Hybrid",
            "qwen35.context_length": 262144,
            "qwen35.block_count": 32,
            "qwen35.embedding_length": 2560,
            "qwen35.attention.head_count": 16,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256,
            "qwen35.ssm.conv_kernel": 4,
            "qwen35.ssm.state_size": 128,
            "qwen35.ssm.inner_size": 4096,
            "qwen35.full_attention_interval": 4,
          },
          tensorInfos: Array.from({ length: 32 }, (_, idx) =>
            (idx + 1) % 4 === 0
              ? { name: `blk.${idx}.attn_k.weight`, shape: [1024n, 2560n], dtype: 14, offset: 0n }
              : { name: `blk.${idx}.ssm_a`, shape: [32n], dtype: 0, offset: 0n },
          ),
        };
      }
      if (filePath === "qwen35-hybrid-ssm-meta-only.gguf") {
        return {
          metadata: {
            "general.architecture": "qwen35",
            "general.name": "Qwen 3.5 4B Meta Only",
            "qwen35.context_length": 262144,
            "qwen35.block_count": 32,
            "qwen35.embedding_length": 2560,
            "qwen35.attention.head_count": 16,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256,
            "qwen35.ssm.conv_kernel": 4,
            "qwen35.ssm.state_size": 128,
            "qwen35.ssm.inner_size": 4096,
            "qwen35.full_attention_interval": 4,
          },
        };
      }
      if (filePath === "test.gguf") {
        return {
          metadata: {
            "general.architecture": "llama",
            "general.name": "Test Model",
            "general.file_type": 1,
            "general.sampling.temperature": 0.7,
            "llama.context_length": 4096,
            "llama.block_count": 24,
            "tokenizer.chat_template":
              "{% for message in messages %}{{ message.role }}: {{ message.content }}{% endfor %}",
          },
        };
      }
      return readRealGguf(filePath, options);
    },
  };
});

import {
  computeGgufTensorBytes,
  describeGgufQuantization,
  mergeGgufTensorBreakdowns,
  parseGgufMetadata,
} from "../../src/server/ggufReader";

describe("ggufReader", () => {
  it("successfully parses mock metadata", async () => {
    const meta = await parseGgufMetadata("test.gguf");
    expect(meta.architecture).toBe("llama");
    expect(meta.name).toBe("Test Model");
    expect(meta.contextLength).toBe(4096);
    expect(meta.blockCount).toBe(24);
    expect(meta.defaultTemperature).toBe(0.7);
    expect(meta.chatTemplate).toContain("message.role");
    expect(meta.hasToolCalling).toBe(false);
  });

  it("sets hasToolCalling from a Jinja template that describes tools and tool_calls", async () => {
    const meta = await parseGgufMetadata("tools-template.gguf");
    expect(meta.hasToolCalling).toBe(true);
  });

  it("successfully parses general.sampling.temp fallback", async () => {
    const meta = await parseGgufMetadata("temp_new.gguf");
    expect(meta.defaultTemperature).toBe(0.8);
  });

  it("reads clip.has_vision_encoder and clip.has_audio_encoder from companion mmproj headers", async () => {
    const meta = await parseGgufMetadata("mmproj-flags.gguf");
    expect(meta.hasVisionEncoder).toBe(true);
    expect(meta.hasAudioEncoder).toBe(true);
  });

  it("keeps an explicit clip.has_vision_encoder false even when the architecture is clip", async () => {
    const meta = await parseGgufMetadata("audio-only-mmproj.gguf");
    expect(meta.hasVisionEncoder).toBe(false);
    expect(meta.hasAudioEncoder).toBe(true);
  });

  it("falls back to architecture and projector type only when encoder flags are absent", async () => {
    const meta = await parseGgufMetadata("clip-projector.gguf");
    expect(meta.hasVisionEncoder).toBe(true);
    expect(meta.hasAudioEncoder).toBe(false);
  });

  it("uses llama.cpp file-type names for the corrected quantization ids", () => {
    expect(describeGgufQuantization(7)).toBe("Q8_0");
    expect(describeGgufQuantization(8)).toBe("Q5_0");
    expect(describeGgufQuantization(9)).toBe("Q5_1");
    expect(describeGgufQuantization(27)).toBe("IQ3_M");
    expect(describeGgufQuantization(28)).toBe("IQ2_S");
    expect(describeGgufQuantization(30)).toBe("IQ4_XS");
    expect(describeGgufQuantization(32)).toBe("BF16");
    expect(describeGgufQuantization(6)).toBe("TYPE_6");
  });

  it("throws on failure", async () => {
    await expect(parseGgufMetadata("fail.gguf")).rejects.toThrow("Parse failed");
  });

  it("parses per-layer array metadata and explicit key/value head lengths", async () => {
    const meta = await parseGgufMetadata("hybrid-array.gguf");
    expect(meta.attentionHeadCountKv).toBe(4);
    expect(meta.attentionKeyLength).toBe(256);
    expect(meta.attentionValueLength).toBe(128);
    expect(meta.feedForwardLength).toBe(6144);
  });

  it("reads Gemma 4 per-layer input embedding and shared-KV counts only when positive", async () => {
    const edge = await parseGgufMetadata("gemma4-e4b.gguf");
    expect(edge.perLayerInputEmbeddingLength).toBe(256);
    expect(edge.sharedKvLayers).toBe(18);

    const dense = await parseGgufMetadata("gemma4-12b.gguf");
    expect(dense.perLayerInputEmbeddingLength).toBeUndefined();
    expect(dense.sharedKvLayers).toBeUndefined();
    expect(dense.expertCount).toBeUndefined();
    expect(dense.expertUsedCount).toBeUndefined();

    const moe = await parseGgufMetadata("gemma4-26b-moe.gguf");
    expect(moe.expertCount).toBe(128);
    expect(moe.expertUsedCount).toBe(8);
    expect(moe.isLoraAdapter).toBeUndefined();

    const lora = await parseGgufMetadata("gemma4-sompoa-lora.gguf");
    expect(lora.isLoraAdapter).toBe(true);
    expect(lora.architecture).toBe("gemma4");
    expect(lora.name).toBe("Gemma 4 26B A4B SOMPOA LoRA");
    expect(lora.baseModelName).toBe("Gemma 4 26B A4B");
  });

  it("rejects remote URI schemes instead of allowing outbound HTTP requests", async () => {
    await expect(parseGgufMetadata("https://example.com/model.gguf")).rejects.toThrow(
      /Remote GGUF URIs are not permitted/,
    );
    await expect(parseGgufMetadata("http://127.0.0.1:8080/model.gguf")).rejects.toThrow(
      /Remote GGUF URIs are not permitted/,
    );
  });

  it("extracts exact SWA/shared-KV geometry and categorized tensor byte breakdowns", async () => {
    const meta = await parseGgufMetadata("gemma4-swa-tensors.gguf");
    // 6 blocks total minus 2 shared KV layers at the end -> first 4 blocks allocate KV:
    // pattern[0..3] = [true, true, false, true] -> 1 full-attention layer, 3 SWA layers.
    expect(meta.slidingWindowSize).toBe(1024);
    expect(meta.sharedKvLayers).toBe(2);
    expect(meta.fullAttentionLayerCount).toBe(1);
    expect(meta.swaLayerCount).toBe(3);
    expect(meta.attentionKeyLengthSwa).toBe(256);
    expect(meta.attentionValueLengthSwa).toBe(256);
    expect(meta.kvFullKeyDimsPerToken).toBe(1 * 4 * 512);
    expect(meta.kvSwaKeyDimsPerToken).toBe(3 * 4 * 256);

    expect(meta.tensorBreakdown).toBeDefined();
    expect(meta.tensorBreakdown?.perLayerEmbeddingBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.nonLayerBytes).toBeGreaterThan(
      meta.tensorBreakdown?.perLayerEmbeddingBytes ?? 0,
    );
    expect(meta.tensorBreakdown?.attentionBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.denseFfnBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.moeExpertBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.perLayer).toHaveLength(6);
    expect(meta.tensorBreakdown?.perLayer?.[0]?.attentionBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.perLayer?.[0]?.denseFfnBytes).toBeGreaterThan(0);
    expect(meta.tensorBreakdown?.perLayer?.[1]?.moeExpertBytes).toBeGreaterThan(0);
  });

  it("computes exact GGML tensor byte sizes and merges split-shard breakdowns", () => {
    // Q8_0: 34 bytes per 32 elements -> 1024 elements = 32 * 34 = 1088 bytes
    expect(computeGgufTensorBytes({ shape: [1024n], dtype: 8 })).toBe(1088);
    // Q4_K: 144 bytes per 256 elements -> 256 * 16 = 4096 elements = 16 * 144 = 2304 bytes
    expect(computeGgufTensorBytes({ shape: [256n, 16n], dtype: 12 })).toBe(2304);
    // Unknown future dtype falls back to offset delta
    expect(computeGgufTensorBytes({ shape: [1024n], dtype: 999 as never }, 4096)).toBe(4096);

    const merged = mergeGgufTensorBreakdowns([
      {
        totalBytes: 1000,
        nonLayerBytes: 400,
        perLayerEmbeddingBytes: 100,
        attentionBytes: 200,
        denseFfnBytes: 300,
        moeExpertBytes: 100,
        perLayer: [
          { attentionBytes: 200, denseFfnBytes: 300, moeExpertBytes: 0 },
          { attentionBytes: 0, denseFfnBytes: 0, moeExpertBytes: 100 },
        ],
      },
      {
        totalBytes: 900,
        nonLayerBytes: 100,
        perLayerEmbeddingBytes: 0,
        attentionBytes: 250,
        denseFfnBytes: 250,
        moeExpertBytes: 300,
        perLayer: [
          { attentionBytes: 0, denseFfnBytes: 0, moeExpertBytes: 0 },
          { attentionBytes: 250, denseFfnBytes: 250, moeExpertBytes: 300 },
        ],
      },
    ]);
    expect(merged?.totalBytes).toBe(1900);
    expect(merged?.nonLayerBytes).toBe(500);
    expect(merged?.perLayerEmbeddingBytes).toBe(100);
    expect(merged?.moeExpertBytes).toBe(400);
    expect(merged?.perLayer?.[1]).toEqual({
      attentionBytes: 250,
      denseFfnBytes: 250,
      moeExpertBytes: 400,
    });
  });

  it("detects Qwen 3.5 hybrid SSM/DeltaNet recurrent layers from both tensors and full_attention_interval metadata", async () => {
    const withTensors = await parseGgufMetadata("qwen35-hybrid-ssm.gguf");
    expect(withTensors.fullAttentionLayerCount).toBe(8);
    expect(withTensors.swaLayerCount).toBe(0);
    expect(withTensors.recurrentLayerCount).toBe(24);
    expect(withTensors.recurrentStateBytes ?? 0).toBeGreaterThan(40 * 1024 * 1024);
    expect(withTensors.kvFullKeyDimsPerToken).toBe(8 * 4 * 256);
    expect(withTensors.kvFullValueDimsPerToken).toBe(8 * 4 * 256);
    expect(withTensors.kvGeometryVersion).toBeGreaterThanOrEqual(2);

    const metaOnly = await parseGgufMetadata("qwen35-hybrid-ssm-meta-only.gguf");
    expect(metaOnly.fullAttentionLayerCount).toBe(8);
    expect(metaOnly.recurrentLayerCount).toBe(24);
    expect(metaOnly.kvFullKeyDimsPerToken).toBe(8 * 4 * 256);
  });
});
