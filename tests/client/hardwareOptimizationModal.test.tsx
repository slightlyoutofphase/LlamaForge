/**
 * @packageDocumentation
 * Tests for the hardware optimization modal apply, cancel, and error paths.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { HardwareOptimizationModal } from "../../src/client/components/preset/HardwareOptimizationModal";
import { useAppStore } from "../../src/client/store";
import { asFetch } from "../fixtures";

describe("HardwareOptimizationModal", () => {
  let queryClient: QueryClient;
  let originalFetch: typeof globalThis.fetch;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    useAppStore.setState({
      hardware: {
        cpuThreads: 16,
        totalRamBytes: 32 * 1024 * 1024 * 1024,
        gpus: [
          {
            name: "NVIDIA RTX 4090",
            vramBytes: 24 * 1024 * 1024 * 1024,
            backend: "cuda",
          },
        ],
      },
    });
  });

  afterEach(() => {
    queryClient.clear();
    cleanup();
    globalThis.fetch = originalFetch;
    mock.restore();
  });

  it("shows heuristic suggestions and applies the optimized load config", async () => {
    const onApply = mock();
    const onClose = mock();
    globalThis.fetch = asFetch(
      mock((input) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("/api/hardware/optimize")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                gpuLayers: 32,
                contextSize: 8192,
                threads: 8,
                mlock: true,
                kvCacheTypeK: "q8_0",
              }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            ),
          );
        }
        return Promise.resolve(new Response("not found", { status: 404 }));
      }),
    );

    await act(async () => {
      render(
        <QueryClientProvider client={queryClient}>
          <HardwareOptimizationModal
            modelPath="/models/qwen.gguf"
            onApply={onApply}
            onClose={onClose}
          />
        </QueryClientProvider>,
      );
    });

    expect(await screen.findByText("Offloading 32 layers to GPU.")).toBeTruthy();
    expect(screen.getByText("Optimized context size to 8192 based on memory.")).toBeTruthy();
    expect(screen.getByText("Set 8 parallel threads for optimal CPU utilization.")).toBeTruthy();
    expect(screen.getByText("Enabling mlock to prevent memory swapping.")).toBeTruthy();
    expect(screen.getByText("Using 8-bit quantized KV cache to save memory.")).toBeTruthy();
    expect(screen.getByText("16 Logical Threads Available")).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /apply settings/i }));
    });
    expect(onApply).toHaveBeenCalledWith({
      gpuLayers: 32,
      contextSize: 8192,
      threads: 8,
      mlock: true,
      kvCacheTypeK: "q8_0",
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /cancel/i }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("surfaces a failed optimization request", async () => {
    globalThis.fetch = asFetch(
      mock((input) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("/api/hardware/optimize")) {
          return Promise.resolve(new Response("nope", { status: 500 }));
        }
        return Promise.resolve(new Response("not found", { status: 404 }));
      }),
    );

    await act(async () => {
      render(
        <QueryClientProvider client={queryClient}>
          <HardwareOptimizationModal
            modelPath="/models/qwen.gguf"
            onApply={() => {}}
            onClose={() => {}}
          />
        </QueryClientProvider>,
      );
    });

    expect(await screen.findByText("nope")).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: /apply settings/i }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it("shows model-path guidance without issuing a POST when modelPath is blank and dismisses on Escape", async () => {
    const fetchSpy = mock(() => Promise.resolve(new Response("{}", { status: 200 })));
    globalThis.fetch = asFetch(fetchSpy);
    const onClose = mock();

    await act(async () => {
      render(
        <QueryClientProvider client={queryClient}>
          <HardwareOptimizationModal modelPath="   " onApply={() => {}} onClose={onClose} />
        </QueryClientProvider>,
      );
    });

    expect(fetchSpy).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog")).toBeTruthy();
    expect(
      screen.getByText(/Enter a primary GGUF model path before running hardware optimization/i),
    ).toBeTruthy();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("aborts in-flight optimization requests on unmount", async () => {
    let capturedSignal: AbortSignal | undefined;
    globalThis.fetch = asFetch(
      mock((_input, init) => {
        capturedSignal = init?.signal ?? undefined;
        return new Promise<Response>(() => undefined);
      }),
    );

    let view: ReturnType<typeof render> | undefined;
    await act(async () => {
      view = render(
        <QueryClientProvider client={queryClient}>
          <HardwareOptimizationModal
            modelPath="/models/slow.gguf"
            onApply={() => {}}
            onClose={() => {}}
          />
        </QueryClientProvider>,
      );
    });

    expect(capturedSignal?.aborted).toBe(false);
    await act(async () => {
      view?.unmount();
    });
    expect(capturedSignal?.aborted).toBe(true);
  });

  it("describes full GPU offload (-1 and all), auto-fit, CPU-only, and MoE suggestions accurately", async () => {
    const cases: Array<{
      config: Record<string, unknown>;
      gpus: Array<{ name: string; vramBytes: number; backend: "cuda" | "unknown" }>;
      expected: string[];
      forbidden?: string[];
    }> = [
      {
        config: { gpuLayers: -1, contextSize: 8192 },
        gpus: [{ name: "NVIDIA RTX 4090", vramBytes: 24 * 1024 ** 3, backend: "cuda" }],
        expected: ["Offloading all layers to GPU."],
        forbidden: ["Running on CPU (insufficient VRAM)."],
      },
      {
        config: { gpuLayers: "all", cpuMoe: true, moeCacheMib: 2048, fit: "off" },
        gpus: [{ name: "NVIDIA GTX 1660 Ti", vramBytes: 6 * 1024 ** 3, backend: "cuda" }],
        expected: [
          "Offloading all layers to GPU.",
          "Keeping all MoE expert weights on CPU (--cpu-moe).",
          "Allocating 2048 MiB GPU cache for CPU-offloaded MoE experts.",
          "Disabling llama-server memory auto-fit (--fit off).",
        ],
      },
      {
        config: { gpuLayers: "auto", kvCacheTypeK: "q8_0" },
        gpus: [{ name: "NVIDIA GTX 1660 Ti", vramBytes: 6 * 1024 ** 3, backend: "cuda" }],
        expected: ["Auto-fitting GPU layers and MoE placement (--n-gpu-layers auto)."],
      },
      {
        config: { gpuLayers: 0 },
        gpus: [{ name: "NVIDIA GTX 1660 Ti", vramBytes: 6 * 1024 ** 3, backend: "cuda" }],
        expected: ["Running on CPU (insufficient VRAM)."],
      },
      {
        config: { gpuLayers: 0 },
        gpus: [],
        expected: ["Running on CPU (no supported GPU detected)."],
      },
    ];

    for (const testCase of cases) {
      cleanup();
      useAppStore.setState({
        hardware: {
          cpuThreads: 8,
          totalRamBytes: 24 * 1024 ** 3,
          gpus: testCase.gpus,
        },
      });
      globalThis.fetch = asFetch(
        mock(() =>
          Promise.resolve(
            new Response(JSON.stringify(testCase.config), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            }),
          ),
        ),
      );

      await act(async () => {
        render(
          <QueryClientProvider client={queryClient}>
            <HardwareOptimizationModal
              modelPath="/models/gemma4.gguf"
              onApply={() => {}}
              onClose={() => {}}
            />
          </QueryClientProvider>,
        );
      });

      for (const line of testCase.expected) {
        expect(await screen.findByText(line)).toBeTruthy();
      }
      for (const line of testCase.forbidden ?? []) {
        expect(screen.queryByText(line)).toBeNull();
      }
    }
  });

  it("supports goal switching, target context changes, mmproj tradeoff previews, and selective field apply", async () => {
    const GIB = 1024 * 1024 * 1024;
    const onApply = mock();
    const receivedBodies: Array<Record<string, unknown>> = [];

    globalThis.fetch = asFetch(
      mock((_input, init) => {
        const parsed = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
        receivedBodies.push(parsed);
        const goal = String(parsed["goal"] ?? "balanced");
        const loadMmproj = parsed["loadMmproj"] !== false;
        const ctx =
          typeof parsed["targetContextSize"] === "number"
            ? parsed["targetContextSize"]
            : goal === "max_context"
              ? 65536
              : loadMmproj
                ? 16384
                : 32768;

        return Promise.resolve(
          new Response(
            JSON.stringify({
              config: {
                gpuLayers: -1,
                contextSize: ctx,
                threads: 8,
                kvCacheTypeK: goal === "max_context" ? "q4_0" : "q8_0",
                kvCacheTypeV: goal === "max_context" ? "q4_0" : "q8_0",
                ...(parsed["loadMmproj"] !== undefined ? { loadMmproj } : {}),
              },
              goal,
              strategy: "full_gpu",
              budget: {
                vramBudgetBytes: 11 * GIB,
                vramTotalBytes: 12 * GIB,
                vramWeightsBytes: 7 * GIB,
                vramKvCacheBytes: 1.5 * GIB,
                vramCompanionBytes: loadMmproj ? 1.1 * GIB : 0,
                vramComputeBytes: 0.4 * GIB,
                vramReserveBytes: 0.4 * GIB,
                ramTotalBytes: 32 * GIB,
                ramAvailableBytes: 24 * GIB,
                ramWeightsBytes: 0,
                ramKvCacheBytes: 0,
                ramPromptCacheBytes: 2 * GIB,
              },
              explanations: [
                {
                  field: "gpuLayers",
                  summary: `Full GPU offload with ${ctx} context.`,
                  kind: "change",
                },
              ],
              hardware: {
                totalRamBytes: 32 * GIB,
                availableRamBytes: 24 * GIB,
                cpuThreads: 24,
                cpuPhysicalCores: 16,
                cpuPerformanceCores: 8,
                gpus: [
                  {
                    name: "NVIDIA RTX 4070",
                    vramBytes: 12 * GIB,
                    freeVramBytes: 11 * GIB,
                    backend: "cuda",
                  },
                ],
              },
              usedExactTensorLayout: true,
              ...(loadMmproj
                ? {
                    mmprojTradeoff: {
                      mmprojBytes: 1.1 * GIB,
                      summary:
                        "Disabling the 1.10 GiB vision/audio projector unlocks 16k → 32k context.",
                    },
                  }
                : {}),
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }),
    );

    await act(async () => {
      render(
        <QueryClientProvider client={queryClient}>
          <HardwareOptimizationModal
            modelPath="/models/gemma4-12b.gguf"
            currentConfig={{ gpuLayers: "auto", contextSize: 4096, threads: 4, loadMmproj: true }}
            hasMmproj
            onApply={onApply}
            onClose={() => {}}
          />
        </QueryClientProvider>,
      );
    });

    expect(await screen.findByText("Full GPU Offload")).toBeTruthy();
    expect(screen.getByText("Exact GGUF tensor layout")).toBeTruthy();
    expect(screen.getByText("16 Physical (8P) / 24 Logical")).toBeTruthy();
    expect(screen.getByText(/Disabling the 1\.10 GiB vision\/audio projector/i)).toBeTruthy();

    // Switch goal to Max Context
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Max Context" }));
    });
    expect(await screen.findByText("Full GPU offload with 65536 context.")).toBeTruthy();
    expect(receivedBodies.at(-1)?.["goal"]).toBe("max_context");

    // Change Target Context dropdown to 32k
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Target context size"), {
        target: { value: "32768" },
      });
    });
    expect(await screen.findByText("Full GPU offload with 32768 context.")).toBeTruthy();
    expect(receivedBodies.at(-1)?.["targetContextSize"]).toBe(32768);

    // Click "Preview text-only" on the mmproj tradeoff banner
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /preview text-only/i }));
    });
    expect(receivedBodies.at(-1)?.["loadMmproj"]).toBe(false);

    // Uncheck Decode Threads (-t) before applying so it is omitted from onApply payload
    const threadsCheckbox = screen.getByLabelText(/Decode Threads/i) as HTMLInputElement;
    expect(threadsCheckbox.checked).toBe(true);
    await act(async () => {
      fireEvent.click(threadsCheckbox);
    });
    expect(threadsCheckbox.checked).toBe(false);

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /apply settings/i }));
    });

    expect(onApply).toHaveBeenCalledTimes(1);
    const applied = onApply.mock.calls[0]?.[0] as Record<string, unknown>;
    expect(applied["gpuLayers"]).toBe(-1);
    expect(applied["contextSize"]).toBe(32768);
    expect(applied["loadMmproj"]).toBe(false);
    expect("threads" in applied).toBe(false);
  });
});
