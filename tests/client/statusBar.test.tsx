/**
 * @packageDocumentation
 * Tests for status-bar context occupancy display across chat and generation states.
 */

import { afterEach, describe, expect, it } from "bun:test";
import { act, cleanup, render, screen } from "@testing-library/react";
import { resolveContextDisplay, StatusBar } from "../../src/client/components/StatusBar";
import { useAppStore } from "../../src/client/store";
import { createDefaultLoadConfig } from "../../src/shared/defaults";
import type { ModelLoadConfig } from "../../src/shared/types";

const loaded: ModelLoadConfig = { ...createDefaultLoadConfig("/m.gguf"), contextSize: 8192 };

describe("resolveContextDisplay", () => {
  it("uses the selected conversation occupancy when idle", () => {
    const result = resolveContextDisplay(
      { usedTokens: 321, contextSize: 4096 },
      null,
      loaded,
      false,
    );
    expect(result.used).toBe(321);
    expect(result.total).toBe(8192);
  });

  it("tracks live prefill progress before the first predicted token arrives", () => {
    const result = resolveContextDisplay(
      { usedTokens: 0, contextSize: 32768 },
      {
        promptTokens: 12696,
        promptProgressProcessed: 4096,
        promptProgressTotal: 12696,
        contextSize: 32768,
      },
      { ...loaded, contextSize: 32768 },
      true,
    );
    expect(result.used).toBe(4096);
    expect(result.total).toBe(32768);
  });

  it("tracks prompt plus predicted tokens during live generation", () => {
    const result = resolveContextDisplay(
      { usedTokens: 10, contextSize: 8192 },
      { promptTokens: 400, totalPredicted: 25, contextSize: 8192 },
      loaded,
      true,
    );
    expect(result.used).toBe(425);
    expect(result.total).toBe(8192);
  });

  it("falls back to contextUsage and generationStats.contextSize while streaming", () => {
    const result = resolveContextDisplay(
      { usedTokens: 300, contextSize: 4096 },
      { totalPredicted: 12, contextSize: 4096 },
      null,
      true,
    );
    expect(result.used).toBe(312);
    expect(result.total).toBe(4096);
  });

  it("clears to zero used when no chat is measured", () => {
    const result = resolveContextDisplay(null, null, null, false);
    expect(result.used).toBe(0);
    expect(result.total).toBeNull();
  });
});

describe("StatusBar live updates", () => {
  afterEach(() => {
    cleanup();
    useAppStore.setState({
      currentChatId: null,
      contextUsage: null,
      generationStats: null,
      loadedConfig: null,
      isGenerating: false,
      serverStatus: "idle",
      processUsage: null,
    });
  });

  it("renders live context occupancy climbing through prefill, generation, and idle", () => {
    useAppStore.setState({
      currentChatId: "chat-live",
      contextUsage: { usedTokens: 0, contextSize: 32768 },
      loadedConfig: { ...createDefaultLoadConfig("/m.gguf"), contextSize: 32768 },
      serverStatus: "running",
      isGenerating: true,
      generationStats: {
        tokensCached: 0,
        promptTokens: 12696,
        tokensEvaluated: 12696,
        promptProgressProcessed: 4096,
        promptProgressTotal: 12696,
        contextSize: 32768,
      },
    });

    render(<StatusBar />);
    expect(screen.getByTestId("status-bar").textContent).toContain("Context: 4,096 / 32,768");

    act(() => {
      useAppStore.setState({
        generationStats: {
          tokensCached: 0,
          promptTokens: 12696,
          tokensEvaluated: 12696,
          totalPredicted: 42,
          contextSize: 32768,
        },
      });
    });
    expect(screen.getByTestId("status-bar").textContent).toContain("Context: 12,738 / 32,768");

    act(() => {
      useAppStore.setState({
        isGenerating: false,
        contextUsage: { usedTokens: 13000, contextSize: 32768 },
      });
    });
    expect(screen.getByTestId("status-bar").textContent).toContain("Context: 13,000 / 32,768");
  });
});
