/**
 * @packageDocumentation
 * Tests for multimodal encoder token budget calculation, WAV/JPEG header parsing,
 * cache key invalidation, and stale-budget zeroing on unsent attachments.
 */

import { describe, expect, it } from "bun:test";
import type { ChatMessage } from "@shared/types";
import {
  assignOutgoingVirBudgets,
  type MediaBudgetFactors,
  readRasterSize,
  readWavDurationSeconds,
  sumMessageVirBudget,
  videoEncoderTokens,
  virBudgetCacheKey,
} from "../../src/server/mediaBudget";

function makeBaseFactors(overrides: Partial<MediaBudgetFactors> = {}): MediaBudgetFactors {
  return {
    mmprojPath: "/models/mmproj.gguf",
    mmprojMtime: 1000,
    imageMinTokens: 70,
    imageMaxTokens: 560,
    videoFps: 1,
    patchSize: 14,
    mergeSize: 1,
    temporalMerge: 1,
    audioSampleRate: 16_000,
    audioHopLength: 320,
    architecture: "qwen2vl",
    hasVisionEncoder: true,
    hasAudioEncoder: true,
    includeVideoAudio: true,
    ...overrides,
  };
}

function makeWav(options: {
  audioFormat?: number;
  channels?: number;
  sampleRate?: number;
  bitsPerSample?: number;
  dataBytes?: number;
  dataBeforeFmt?: boolean;
}): Uint8Array {
  const audioFormat = options.audioFormat ?? 1;
  const channels = options.channels ?? 1;
  const sampleRate = options.sampleRate ?? 16_000;
  const bitsPerSample = options.bitsPerSample ?? 16;
  const dataBytes = options.dataBytes ?? 32_000;

  const fmtChunk = new Uint8Array(24);
  const fmtView = new DataView(fmtChunk.buffer);
  fmtChunk.set([0x66, 0x6d, 0x74, 0x20], 0); // "fmt "
  fmtView.setUint32(4, 16, true);
  fmtView.setUint16(8, audioFormat, true);
  fmtView.setUint16(10, channels, true);
  fmtView.setUint32(12, sampleRate, true);
  fmtView.setUint32(16, (sampleRate * channels * bitsPerSample) / 8, true);
  fmtView.setUint16(20, (channels * bitsPerSample) / 8, true);
  fmtView.setUint16(22, bitsPerSample, true);

  const dataPayloadLen = options.dataBeforeFmt ? dataBytes : 0;
  const dataChunk = new Uint8Array(8 + dataPayloadLen);
  const dataView = new DataView(dataChunk.buffer);
  dataChunk.set([0x64, 0x61, 0x74, 0x61], 0); // "data"
  dataView.setUint32(4, dataBytes, true);

  const total = new Uint8Array(12 + fmtChunk.length + dataChunk.length);
  total.set([0x52, 0x49, 0x46, 0x46], 0); // "RIFF"
  new DataView(total.buffer).setUint32(4, total.length - 8, true);
  total.set([0x57, 0x41, 0x56, 0x45], 8); // "WAVE"
  if (options.dataBeforeFmt) {
    total.set(dataChunk, 12);
    total.set(fmtChunk, 12 + dataChunk.length);
  } else {
    total.set(fmtChunk, 12);
    total.set(dataChunk, 12 + fmtChunk.length);
  }
  return total;
}

describe("mediaBudget", () => {
  it("zeroes stale virBudget on unsent attachments and disabled extracted video audio", async () => {
    const messages: ChatMessage[] = [
      {
        id: "m1",
        chatId: "c1",
        role: "user",
        content: "check",
        rawContent: "check",
        position: 1,
        createdAt: Date.now(),
        attachments: [
          {
            id: "img1",
            messageId: "m1",
            mimeType: "image/png",
            filePath: "attachments/c1/m1/pic.png",
            fileName: "pic.png",
            createdAt: Date.now(),
            virBudget: 560,
          },
          {
            id: "aud1",
            messageId: "m1",
            mimeType: "audio/wav",
            filePath: "attachments/c1/m1/clip.extracted-audio.wav",
            fileName: "clip.extracted-audio.wav",
            createdAt: Date.now(),
            virBudget: 400,
          },
        ],
      },
    ];

    await assignOutgoingVirBudgets(
      messages,
      makeBaseFactors({
        hasVisionEncoder: false,
        hasAudioEncoder: true,
        includeVideoAudio: false,
      }),
    );

    const firstMessage = messages[0];
    expect(firstMessage).toBeDefined();
    expect(firstMessage?.attachments?.[0]?.virBudget).toBe(0);
    expect(firstMessage?.attachments?.[1]?.virBudget).toBe(0);
    if (!firstMessage) throw new Error("expected first message");
    expect(sumMessageVirBudget(firstMessage)).toBe(0);
  });

  it("includes architecture and encoder rates in virBudgetCacheKey", () => {
    const base = virBudgetCacheKey(makeBaseFactors());
    expect(virBudgetCacheKey(makeBaseFactors({ architecture: "lfm3" }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ patchSize: 16 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ mergeSize: 2 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ audioSampleRate: 24_000 }))).not.toBe(base);
    expect(virBudgetCacheKey(makeBaseFactors({ audioHopLength: 160 }))).not.toBe(base);
  });

  it("handles truncated fmt chunks, compressed WAV formats, and data-before-fmt ordering safely", () => {
    // Truncated fmt chunk whose offset + 24 exceeds buffer length must return null, not throw RangeError.
    const truncated = new Uint8Array(44);
    truncated.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
    truncated.set([0x57, 0x41, 0x56, 0x45], 8); // WAVE
    truncated.set([0x4a, 0x55, 0x4e, 0x4b], 12); // JUNK (8 bytes header + 8 bytes body = 16 -> offset 28)
    new DataView(truncated.buffer).setUint32(16, 8, true);
    truncated.set([0x66, 0x6d, 0x74, 0x20], 28); // fmt at offset 28 (28 + 16 = 44 <= 44, but 28 + 24 = 52 > 44)
    new DataView(truncated.buffer).setUint32(32, 16, true);
    expect(readWavDurationSeconds(truncated)).toBeNull();

    // Non-PCM / non-IEEE-float WAV (e.g., ADPCM format 2) returns null so ffprobe measures it.
    expect(readWavDurationSeconds(makeWav({ audioFormat: 2 }))).toBeNull();

    // Valid PCM WAV where data chunk appears before fmt chunk still computes exact duration.
    const reordered = makeWav({
      audioFormat: 1,
      channels: 1,
      sampleRate: 1000,
      bitsPerSample: 16,
      dataBytes: 4000,
      dataBeforeFmt: true,
    });
    expect(readWavDurationSeconds(reordered)).toBe(2);
  });

  it("parses JPEG dimensions even with 0xFF fill bytes before markers", () => {
    const jpeg = new Uint8Array([
      0xff,
      0xd8, // SOI
      0xff,
      0xff,
      0xff,
      0xc0, // fill bytes + SOF0
      0x00,
      0x11, // length = 17
      0x08, // precision
      0x02,
      0x00, // height = 512
      0x03,
      0x20, // width = 800
      0x03,
      0x01,
      0x11,
      0x00,
      0x02,
      0x11,
      0x00,
      0x03,
      0x11,
      0x00,
    ]);
    expect(readRasterSize(jpeg)).toEqual({ width: 800, height: 512 });
  });

  it("counts at least 1 frame for short non-zero duration videos", () => {
    const tokens = videoEncoderTokens(0.2, 640, 480, 0, makeBaseFactors({ videoFps: 1 }));
    expect(tokens).toBeGreaterThan(0);
    expect(videoEncoderTokens(0, 640, 480, 0, makeBaseFactors({ videoFps: 1 }))).toBe(0);
  });

  it("guards streamed 0xFFFFFFFF WAV chunk lengths and gates lfm3 audio tokens on hasAudioEncoder", () => {
    const streamedWav = makeWav({ dataBytes: 0xffffffff });
    expect(readWavDurationSeconds(streamedWav, streamedWav.length)).toBeNull();

    const oversizedDataWav = makeWav({ dataBytes: 999_999 });
    expect(readWavDurationSeconds(oversizedDataWav, oversizedDataWav.length)).toBeNull();

    const lfmWithAudio = videoEncoderTokens(
      10,
      640,
      480,
      10,
      makeBaseFactors({ architecture: "lfm3", hasAudioEncoder: true }),
    );
    const lfmWithoutAudio = videoEncoderTokens(
      10,
      640,
      480,
      10,
      makeBaseFactors({ architecture: "lfm3", hasAudioEncoder: false }),
    );
    expect(lfmWithAudio).toBeGreaterThan(lfmWithoutAudio);
  });
});
