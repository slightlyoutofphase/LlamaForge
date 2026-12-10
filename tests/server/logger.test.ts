/**
 * @packageDocumentation
 * Tests for backend logger level gating, terminal formatting of multimodal request
 * summaries (ensuring Bun's default inspect depth never collapses content arrays),
 * and WebSocket log serialization.
 */

import { afterEach, describe, expect, it, spyOn } from "bun:test";
import {
  summarizeContentPartTypes,
  summarizeRequestMessages,
} from "../../src/server/inference/promptPreparation";
import {
  logDebug,
  logInfo,
  logVerbose,
  setConfiguredLogLevel,
  setSilent,
  shouldEmitLog,
} from "../../src/server/logger";
import * as wsHub from "../../src/server/wsHub";

describe("server logger and request message formatting", () => {
  afterEach(() => {
    setSilent(true);
    setConfiguredLogLevel("off");
  });

  it("formats multimodal request summaries as flat strings so Bun.inspect never prints [Array ...]", () => {
    const messages = [
      { role: "system", content: "You are helpful." },
      {
        role: "user",
        content: [
          { type: "input_audio", input_audio: { url: "file://clip.wav" } },
          { type: "input_video", input_video: { url: "file://clip.mp4" } },
          { type: "text", text: "describe what can be heard and seen" },
        ],
      },
      { role: "assistant", content: [] },
    ];

    expect(summarizeContentPartTypes(messages[0]?.content)).toBe("text");
    expect(summarizeContentPartTypes(messages[1]?.content)).toEqual([
      "input_audio",
      "input_video",
      "text",
    ]);

    const summary = summarizeRequestMessages(messages);
    expect(summary).toEqual([
      { role: "system", content: "text" },
      { role: "user", content: "input_audio, input_video, text" },
      { role: "assistant", content: "(empty)" },
    ]);

    // Verify Bun's default console.debug inspection depth (depth = 2) renders the full
    // modality list instead of collapsing nested arrays to "[Array ...]".
    const inspected = Bun.inspect({
      endpoint: "http://127.0.0.1:8080/v1/chat/completions",
      promptTokensCount: 12696,
      ctxSize: 32768,
      messagesCount: summary.length,
      messages: summary,
    });
    expect(inspected).toContain('content: "input_audio, input_video, text"');
    expect(inspected).not.toContain("[Array");
  });

  it("gates log emission by configured level and formats WebSocket log payloads", () => {
    const debugSpy = spyOn(console, "debug").mockImplementation(() => {});
    const infoSpy = spyOn(console, "log").mockImplementation(() => {});
    const broadcastSpy = spyOn(wsHub, "broadcastLog").mockImplementation(() => {});

    try {
      setSilent(false);
      setConfiguredLogLevel("debug");
      expect(shouldEmitLog("info")).toBe(true);
      expect(shouldEmitLog("server")).toBe(true);
      expect(shouldEmitLog("debug")).toBe(true);
      expect(shouldEmitLog("verbose")).toBe(false);

      setConfiguredLogLevel("info");
      expect(shouldEmitLog("server")).toBe(true);
      expect(shouldEmitLog("debug")).toBe(false);

      setConfiguredLogLevel("warn");
      expect(shouldEmitLog("server")).toBe(false);
      expect(shouldEmitLog("warn")).toBe(true);

      setConfiguredLogLevel("debug");

      logVerbose("Should not emit at debug", { hidden: true });
      expect(debugSpy).not.toHaveBeenCalled();
      expect(broadcastSpy).not.toHaveBeenCalled();

      logDebug("Constructed inference request", {
        messages: summarizeRequestMessages([
          {
            role: "user",
            content: [
              { type: "input_video", input_video: { url: "file://v.mp4" } },
              { type: "text", text: "hi" },
            ],
          },
        ]),
      });
      expect(debugSpy).toHaveBeenCalledTimes(1);
      expect(broadcastSpy).toHaveBeenCalledWith(
        "debug",
        expect.stringContaining('"content":"input_video, text"'),
      );

      setConfiguredLogLevel("verbose");
      expect(shouldEmitLog("verbose")).toBe(true);
      logVerbose("Active inference settings", { temp: 0.7 });
      expect(debugSpy).toHaveBeenCalledTimes(2);
      expect(broadcastSpy).toHaveBeenLastCalledWith("debug", expect.stringContaining('"temp":0.7'));

      logInfo("Prompt prepared", { tokens: 123 });
      expect(infoSpy).toHaveBeenCalledTimes(1);
    } finally {
      debugSpy.mockRestore();
      infoSpy.mockRestore();
      broadcastSpy.mockRestore();
    }
  });
});
