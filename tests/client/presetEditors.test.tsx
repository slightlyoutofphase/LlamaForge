/**
 * @packageDocumentation
 * Tests for preset editor components and their form interactions.
 */

import { EditorView } from "@codemirror/view";
import { afterEach, beforeAll, beforeEach, describe, expect, it, spyOn } from "bun:test";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { queryKeys } from "../../src/client/queries";
import { useAppStore } from "../../src/client/store";
import { useUiStore } from "../../src/client/uiStore";
import { asFetch, ggufDisplayMetadata } from "../fixtures";

let InferencePresetEditor: typeof import("../../src/client/components/preset/InferencePresetEditor").InferencePresetEditor;
let LoadPresetEditor: typeof import("../../src/client/components/preset/LoadPresetEditor").LoadPresetEditor;
let SystemPresetEditor: typeof import("../../src/client/components/preset/SystemPresetEditor").SystemPresetEditor;

let queryClient: QueryClient;

/**
 * Fixture: A sample inference preset for testing.
 */
const mockInferencePreset = {
  id: "test-inf-id",
  name: "Test Inference",
  isDefault: true,
  temperature: 0.8,
  topK: 40,
  topP: 0.95,
  minP: 0.05,
  repeatPenalty: 1.1,
  maxTokens: -1,
  stopStrings: [],
  toolCallsEnabled: false,
  tools: [],
  structuredOutput: { enabled: false, schema: {} },
};

/**
 * Fixture: A sample system preset for testing.
 */
const mockSystemPreset = {
  id: "test-sys-id",
  name: "Test System",
  isDefault: true,
  content: "You are a helpful assistant.",
};

/**
 * Fixture: A sample load preset for testing.
 */
const mockLoadPreset = {
  id: "test-load-id",
  name: "Test Load",
  modelPath: "/models/test.gguf",
  isDefault: true,
  isReadonly: false,
  thinkingTagOverride: {
    openTag: "<think>",
    closeTag: "</think>",
    enableToken: "<|think|>",
  },
  config: {
    modelPath: "/models/test.gguf",
    contextSize: 2048,
    gpuLayers: 10,
    threads: 4,
    flashAttn: "on",
  },
};

describe("Preset Editors Integration", () => {
  beforeAll(async () => {
    const inferenceModule =
      await import("../../src/client/components/preset/InferencePresetEditor");
    InferencePresetEditor = inferenceModule.InferencePresetEditor;
    const loadModule = await import("../../src/client/components/preset/LoadPresetEditor");
    LoadPresetEditor = loadModule.LoadPresetEditor;
    const systemModule = await import("../../src/client/components/preset/SystemPresetEditor");
    SystemPresetEditor = systemModule.SystemPresetEditor;
  });

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
        mutations: { retry: false },
      },
    });

    queryClient.setQueryData(queryKeys.presetsInference(), [mockInferencePreset]);
    queryClient.setQueryData(queryKeys.presetsLoad(), [mockLoadPreset]);
    queryClient.setQueryData(queryKeys.presetsSystem(), [mockSystemPreset]);
    queryClient.setQueryData(queryKeys.loras(), []);
    queryClient.setQueryData(queryKeys.tools(), {
      tools: [
        {
          name: "get_datetime",
          description: "Get the current date and time in ISO format.",
          parameters: { type: "object", properties: {} },
          source: "builtin",
          fileName: "get_datetime.ts",
        },
        {
          name: "calculate",
          description: "Perform basic mathematical calculations.",
          parameters: {
            type: "object",
            properties: { expression: { type: "string" } },
            required: ["expression"],
          },
          source: "builtin",
          fileName: "calculate.ts",
        },
        {
          name: "echo_text",
          description: "Return the provided text unchanged.",
          parameters: {
            type: "object",
            properties: { text: { type: "string" } },
            required: ["text"],
          },
          source: "user",
          fileName: "echo_text.ts",
        },
      ],
      directories: ["/repo/tools"],
    });

    useUiStore.setState({
      rightPanelView: null,
      activePresetId: null,
      isConsoleVisible: false,
    });

    useAppStore.setState({
      models: [
        {
          publisher: "test",
          modelName: "test-model",
          primaryPath: "/models/test.gguf",
          metadata: { name: "test-model", chatTemplate: "test-template" } as any,
        },
      ],
      loadedModel: null,
      loadedConfig: null,
      serverStatus: "idle",
    });
  });

  afterEach(() => {
    cleanup();
    queryClient.clear();
  });

  it("InferencePresetEditor: renders sampling parameters and handles changes", async () => {
    useUiStore.setState({ activePresetId: "test-inf-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Inference (Default)")).toBeDefined();

    const tempSlider = screen.getByLabelText(/Temperature/i);
    expect((tempSlider as HTMLInputElement).value).toBe("0.8");

    fireEvent.change(tempSlider, { target: { value: "1.2" } });
    expect(screen.getByText("1.20")).toBeDefined();
    expect(screen.queryByLabelText(/Preserve Thinking/i)).toBeNull();
  });

  it("InferencePresetEditor: lists built-in and user TypeScript tools for execution", async () => {
    useUiStore.setState({ activePresetId: "test-inf-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Inference (Default)")).toBeDefined();

    fireEvent.click(screen.getByLabelText("Tools (Function Calling)"));
    expect(screen.getByText("echo_text")).toBeDefined();
    expect(screen.getByText("get_datetime")).toBeDefined();
    expect(screen.getByText("User")).toBeDefined();
    expect(screen.queryByText(/not executed/i)).toBeNull();
    expect(screen.queryByText(/Only built-in tools are executed/i)).toBeNull();

    fireEvent.click(screen.getByLabelText(/echo_text/i));
    expect((screen.getByLabelText(/echo_text/i) as HTMLInputElement).checked).toBe(true);
  });

  it("InferencePresetEditor: greys out tools when the loaded chat template cannot call them", async () => {
    useUiStore.setState({ activePresetId: "test-inf-id" });
    useAppStore.setState({
      serverStatus: "running",
      loadedModel: {
        publisher: "test",
        modelName: "plain",
        primaryPath: "/models/plain.gguf",
        metadata: {
          architecture: "llama",
          name: "plain",
          fileSizeBytes: 1,
          contextLength: 4096,
          embeddingLength: undefined,
          attentionHeadCount: undefined,
          attentionHeadCountKv: undefined,
          blockCount: undefined,
          feedForwardLength: undefined,
          quantType: undefined,
          hasVisionEncoder: false,
          hasAudioEncoder: false,
          hasToolCalling: false,
          isDraftModel: false,
          defaultTemperature: undefined,
          defaultTopK: undefined,
          defaultTopP: undefined,
          defaultMinP: undefined,
          defaultRepeatPenalty: undefined,
          chatTemplate: "{{ bos_token }}{{ message.content }}",
        },
      },
      loadedConfig: {
        modelPath: "/models/plain.gguf",
        contextSize: 4096,
      } as any,
    });

    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Inference (Default)")).toBeDefined();
    const toggle = screen.getByLabelText("Tools (Function Calling)") as HTMLInputElement;
    expect(toggle.disabled).toBe(true);
    expect(screen.getByText(/does not describe tools/i)).toBeDefined();
  });

  it("LoadPresetEditor: renders accordion sections and model config", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();

    expect(screen.getAllByText(/GPU Layers/i)).toBeDefined();
    const gpuInput = screen.getByLabelText(/GPU Layers/i);
    expect((gpuInput as HTMLInputElement).value).toBe("10");

    const imageBudgetSelect = screen.getByLabelText(/VIR max tokens/i);
    expect((imageBudgetSelect as HTMLSelectElement).value).toBe("560");
    const imageMinInput = screen.getByLabelText(/VIR min tokens/i);
    expect((imageMinInput as HTMLInputElement).value).toBe("70");
    const videoFpsInput = screen.getByLabelText(/Video FPS/i);
    expect((videoFpsInput as HTMLInputElement).value).toBe("4");

    fireEvent.click(screen.getByRole("button", { name: "Memory & KV Cache" }));
    const flashAttnSelect = screen.getByLabelText(/Flash Attention/i);
    expect((flashAttnSelect as HTMLSelectElement).value).toBe("on");

    expect(screen.getByText("Jinja Chat Template")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Thinking Tag Override" }));
    expect(screen.getByLabelText("Open Tag")).toBeDefined();
    expect(screen.getByRole("button", { name: /Detect from architecture/i })).toBeDefined();
  });

  it("InferencePresetEditor: close button returns to settings panel", async () => {
    useUiStore.setState({ rightPanelView: "inferencePreset", activePresetId: "test-inf-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );

    const closeButton = document.querySelector(".lucide-x")?.closest("button") as HTMLButtonElement;
    expect(closeButton).toBeTruthy();
    fireEvent.click(closeButton);

    expect(useUiStore.getState().rightPanelView).toBe("settings");
  });

  it("LoadPresetEditor: close button returns to settings panel", async () => {
    useUiStore.setState({ rightPanelView: "loadPreset", activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    const closeButton = document.querySelector(".lucide-x")?.closest("button") as HTMLButtonElement;
    expect(closeButton).toBeTruthy();
    fireEvent.click(closeButton);

    expect(useUiStore.getState().rightPanelView).toBe("settings");
  });

  it("SystemPresetEditor: close button returns to settings panel", async () => {
    useUiStore.setState({ rightPanelView: "systemPreset", activePresetId: null });

    render(
      <QueryClientProvider client={queryClient}>
        <SystemPresetEditor />
      </QueryClientProvider>,
    );

    const closeButton = document.querySelector(".lucide-x")?.closest("button") as HTMLButtonElement;
    expect(closeButton).toBeTruthy();
    fireEvent.click(closeButton);

    expect(useUiStore.getState().rightPanelView).toBe("settings");
  });

  it("LoadPresetEditor: preserve thinking is disabled when this preset's template does not support it", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();

    const preserveCheckbox = screen.getByLabelText(/Preserve Thinking/i) as HTMLInputElement;
    expect(preserveCheckbox.disabled).toBe(true);
    expect(screen.getByText(/does not support preserve_thinking/i)).toBeDefined();
  });

  it("LoadPresetEditor: preserve thinking is enabled from the GGUF template without loading a model", async () => {
    useAppStore.setState({
      models: [
        {
          publisher: "test",
          modelName: "test-model",
          primaryPath: "/models/test.gguf",
          metadata: {
            name: "test-model",
            chatTemplate: "{%- set preserve_thinking = preserve_thinking | default(false) -%}",
          } as any,
        },
      ],
      loadedModel: null,
      loadedConfig: null,
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();

    const preserveCheckbox = screen.getByLabelText(/Preserve Thinking/i) as HTMLInputElement;
    expect(preserveCheckbox.disabled).toBe(false);
    expect(screen.getByText(/Applies on the next generation/i)).toBeDefined();
  });

  it("LoadPresetEditor: preserve thinking can be toggled from a pasted jinja override before load", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), [
      {
        ...mockLoadPreset,
        chatTemplateOverride:
          "{%- set preserve_thinking = preserve_thinking | default(false) -%}{{ bos_token }}",
      },
    ]);
    useAppStore.setState({
      loadedModel: null,
      loadedConfig: null,
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();
    const preserveCheckbox = screen.getByLabelText(/Preserve Thinking/i) as HTMLInputElement;
    expect(preserveCheckbox.disabled).toBe(false);
    expect(preserveCheckbox.checked).toBe(false);

    fireEvent.click(preserveCheckbox);
    expect(preserveCheckbox.checked).toBe(true);

    fireEvent.click(preserveCheckbox);
    expect(preserveCheckbox.checked).toBe(false);
  });

  it("LoadPresetEditor: Reset Default then Save clears the template and stays clean", async () => {
    const saved = {
      ...mockLoadPreset,
      chatTemplateOverride: "custom jinja",
    };
    queryClient.setQueryData(queryKeys.presetsLoad(), [saved]);
    useUiStore.setState({ activePresetId: "test-load-id" });
    const cleared = { ...mockLoadPreset, preserveThinking: false };
    let putBody: { chatTemplateOverride?: string | null } | undefined;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/load/") && init?.method === "PUT") {
        putBody = JSON.parse(String(init.body)) as { chatTemplateOverride?: string | null };
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/presets/load")) {
        return new Response(JSON.stringify([cleared]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });
    const confirmSpy = spyOn(window, "confirm").mockReturnValue(false);

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );
      expect(await screen.findByText("Test Load (Default)")).toBeDefined();
      fireEvent.click(screen.getByText("Reset Default"));
      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      expect(await screen.findByText("Saved.")).toBeDefined();
      await waitFor(() => {
        expect(putBody?.chatTemplateOverride).toBeNull();
      });
      const deleteButton = screen.getByTitle("Delete");
      const closeButton = deleteButton.nextElementSibling;
      expect(closeButton).toBeInstanceOf(HTMLButtonElement);
      fireEvent.click(closeButton as HTMLButtonElement);
      expect(confirmSpy).not.toHaveBeenCalled();
    } finally {
      confirmSpy.mockRestore();
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: shows the server validation message when a save is rejected", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/load/") && init?.method === "PUT") {
        return new Response(JSON.stringify({ error: "contextSize must be >= 1" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );
      expect(await screen.findByText("Test Load (Default)")).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      expect(await screen.findByText("contextSize must be >= 1")).toBeDefined();
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: enables MTP for a gemma4-assistant companion without listing the draft GGUF", async () => {
    useAppStore.setState({
      models: [
        {
          publisher: "FadedRedStar",
          modelName: "gemma-4-12B-it-qat-q4_0-heretic-GGUF",
          primaryPath: "/models/test.gguf",
          draftModelPath: "/models/gemma-4-12b-qat-it-assistant-Q4_0_Q4emb.gguf",
          draftSpecType: "draft-mtp",
          metadata: ggufDisplayMetadata({ name: "test-model", architecture: "gemma4" }),
        },
      ],
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Speculative Decoding" }));

    const specType = screen.getByLabelText(/^Mode$/) as HTMLSelectElement;
    const mtpOption = screen.getByRole("option", {
      name: /MTP \(assistant companion found\)/,
    }) as HTMLOptionElement;
    expect(mtpOption.disabled).toBe(false);
    expect(screen.getByLabelText(/Draft Model Path/i)).toBeDefined();
    expect(screen.getByText(/Auto-detected MTP assistant/i)).toBeDefined();
    expect(screen.getByText(/gemma-4-12b-qat-it-assistant-Q4_0_Q4emb\.gguf/i)).toBeDefined();

    fireEvent.change(specType, { target: { value: "draft-mtp" } });
    expect(specType.value).toBe("draft-mtp");
    expect((screen.getByLabelText(/Draft Model Path/i) as HTMLInputElement).value).toBe(
      "/models/gemma-4-12b-qat-it-assistant-Q4_0_Q4emb.gguf",
    );

    fireEvent.change(specType, { target: { value: "draft-simple" } });
    expect(specType.value).toBe("draft-simple");
    expect(
      screen.getByText(
        /The auto-detected companion is a Gemma MTP assistant and must be loaded with MTP, not Draft Model/i,
      ),
    ).toBeDefined();
  });

  it("LoadPresetEditor: enables DFlash, DSpark, and Eagle3 for matching scanned companions", async () => {
    const cases = [
      {
        specType: "draft-dflash" as const,
        label: "DFlash",
        draftPath: "/models/model-dflash.gguf",
        optionName: /DFlash \(companion found\)/,
        warning:
          /The auto-detected companion is a DFlash and must be loaded with DFlash, not Draft Model/i,
        autoDetected: /Auto-detected DFlash companion/i,
      },
      {
        specType: "draft-dspark" as const,
        label: "DSpark",
        draftPath: "/models/model-dspark.gguf",
        optionName: /DSpark \(companion found\)/,
        warning:
          /The auto-detected companion is a DSpark and must be loaded with DSpark, not Draft Model/i,
        autoDetected: /Auto-detected DSpark companion/i,
      },
      {
        specType: "draft-eagle3" as const,
        label: "Eagle3",
        draftPath: "/models/model-eagle3.gguf",
        optionName: /Eagle3 \(companion found\)/,
        warning:
          /The auto-detected companion is an Eagle3 and must be loaded with Eagle3, not Draft Model/i,
        autoDetected: /Auto-detected Eagle3 companion/i,
      },
    ];

    for (const testCase of cases) {
      cleanup();
      queryClient.setQueryData(queryKeys.presetsLoad(), [mockLoadPreset]);
      useAppStore.setState({
        models: [
          {
            publisher: "test",
            modelName: "test-model",
            primaryPath: "/models/test.gguf",
            draftModelPath: testCase.draftPath,
            draftSpecType: testCase.specType,
            metadata: ggufDisplayMetadata({ name: "test-model", architecture: "llama" }),
          },
        ],
      });
      useUiStore.setState({ activePresetId: "test-load-id" });

      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );

      expect(await screen.findByText("Test Load (Default)")).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: "Speculative Decoding" }));

      const specType = screen.getByLabelText(/^Mode$/) as HTMLSelectElement;
      const specializedOption = screen.getByRole("option", {
        name: testCase.optionName,
      }) as HTMLOptionElement;
      expect(specializedOption.disabled).toBe(false);
      expect(screen.getByText(testCase.autoDetected)).toBeDefined();
      for (const other of cases) {
        if (other.specType === testCase.specType) continue;
        expect(
          (
            screen.getByRole("option", {
              name: new RegExp(`${other.label} \\(no ${other.label} model found\\)`),
            }) as HTMLOptionElement
          ).disabled,
        ).toBe(true);
      }

      fireEvent.change(specType, { target: { value: testCase.specType } });
      expect(specType.value).toBe(testCase.specType);
      expect((screen.getByLabelText(/Draft Model Path/i) as HTMLInputElement).value).toBe(
        testCase.draftPath,
      );

      fireEvent.change(specType, { target: { value: "draft-simple" } });
      expect(specType.value).toBe("draft-simple");
      expect(screen.getByText(testCase.warning)).toBeDefined();
    }
  });

  it("LoadPresetEditor: lets the user select Draft Model and set a path without a scanned companion", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Speculative Decoding" }));

    const specType = screen.getByLabelText(/^Mode$/) as HTMLSelectElement;
    const draftOption = screen.getByRole("option", {
      name: /Draft Model \(set path below\)/,
    }) as HTMLOptionElement;
    expect(draftOption.disabled).toBe(false);

    fireEvent.change(specType, { target: { value: "draft-simple" } });
    expect(specType.value).toBe("draft-simple");

    const pathInput = screen.getByLabelText(/Draft Model Path/i) as HTMLInputElement;
    fireEvent.change(pathInput, { target: { value: "/models/custom-assistant.gguf" } });
    expect(pathInput.value).toBe("/models/custom-assistant.gguf");
    expect(specType.value).toBe("draft-simple");

    expect(
      (screen.getByRole("option", { name: /MTP \(no MTP model found\)/ }) as HTMLOptionElement)
        .disabled,
    ).toBe(true);
    expect(
      (
        screen.getByRole("option", {
          name: /DFlash \(no DFlash model found\)/,
        }) as HTMLOptionElement
      ).disabled,
    ).toBe(true);
    expect(
      (
        screen.getByRole("option", {
          name: /DSpark \(no DSpark model found\)/,
        }) as HTMLOptionElement
      ).disabled,
    ).toBe(true);
    expect(
      (
        screen.getByRole("option", {
          name: /Eagle3 \(no Eagle3 model found\)/,
        }) as HTMLOptionElement
      ).disabled,
    ).toBe(true);
  });

  it("InferencePresetEditor: copies settings from another model and keeps this preset's name", async () => {
    queryClient.setQueryData(queryKeys.presetsInference(), [
      { ...mockInferencePreset, sourceModelPath: "/models/finetune-b.gguf" },
      {
        ...mockInferencePreset,
        id: "other-inf",
        name: "FineTune A",
        sourceModelPath: "/models/finetune-a.gguf",
        isDefault: false,
        temperature: 0.15,
        topK: 12,
      },
    ]);
    useAppStore.setState({
      loadedModel: {
        publisher: "test",
        modelName: "FineTune B",
        primaryPath: "/models/finetune-b.gguf",
      },
      serverStatus: "idle",
    });
    useUiStore.setState({ activePresetId: "test-inf-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );

    const switcher = (await screen.findByRole("combobox", {
      name: "Inference preset",
    })) as HTMLSelectElement;
    const switcherNames = [...switcher.options].map((option) => option.textContent ?? "");
    expect(switcherNames.some((name) => name.includes("Test Inference"))).toBe(true);
    expect(switcherNames.some((name) => name.includes("FineTune A"))).toBe(false);

    const copyFrom = screen.getByLabelText("Copy from") as HTMLSelectElement;
    expect([...copyFrom.options].some((option) => option.textContent?.includes("FineTune A"))).toBe(
      true,
    );

    fireEvent.change(copyFrom, { target: { value: "other-inf" } });
    expect((screen.getByLabelText(/Temperature/i) as HTMLInputElement).value).toBe("0.15");
    expect((screen.getByLabelText("Preset Name") as HTMLInputElement).value).toBe("Test Inference");
  });

  it("LoadPresetEditor: copies settings from another model and keeps this preset's paths", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), [
      mockLoadPreset,
      {
        ...mockLoadPreset,
        id: "other-load",
        name: "FineTune A Load",
        modelPath: "/models/finetune-a.gguf",
        isDefault: false,
        config: {
          ...mockLoadPreset.config,
          modelPath: "/models/finetune-a.gguf",
          mmProjPath: "/models/finetune-a.mmproj",
          specDraftModelPath: "/models/finetune-a-draft.gguf",
          gpuLayers: 40,
        },
      },
    ]);
    useAppStore.setState({
      loadedModel: {
        publisher: "test",
        modelName: "test-model",
        primaryPath: "/models/test.gguf",
      },
      serverStatus: "idle",
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    const switcher = (await screen.findByRole("combobox", {
      name: "Load preset",
    })) as HTMLSelectElement;
    const switcherNames = [...switcher.options].map((option) => option.textContent ?? "");
    expect(switcherNames.some((name) => name.includes("Test Load"))).toBe(true);
    expect(switcherNames.some((name) => name.includes("FineTune A Load"))).toBe(false);

    const copyFrom = screen.getByLabelText("Copy from") as HTMLSelectElement;
    fireEvent.change(copyFrom, { target: { value: "other-load" } });

    expect((screen.getByLabelText(/GPU Layers/i) as HTMLInputElement).value).toBe("40");
    expect((screen.getByLabelText(/Primary Model Path/i) as HTMLInputElement).value).toBe(
      "/models/test.gguf",
    );
    expect((screen.getByLabelText(/MMProj Path/i) as HTMLInputElement).value).toBe("");
    expect((screen.getByLabelText("Preset Name") as HTMLInputElement).value).toBe("Test Load");
  });

  it("LoadPresetEditor: keeps MTP until models are loaded and the companion is missing", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), [
      {
        ...mockLoadPreset,
        config: { ...mockLoadPreset.config, specType: "draft-mtp" },
      },
    ]);
    useAppStore.setState({ models: [], loadedModel: null, loadedConfig: null });
    useUiStore.setState({ activePresetId: "test-load-id" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Speculative Decoding" }));
    const mode = (await screen.findByLabelText("Mode")) as HTMLSelectElement;
    expect(mode.value).toBe("draft-mtp");

    act(() => {
      useAppStore.setState({
        models: [
          {
            publisher: "test",
            modelName: "test-model",
            primaryPath: "/models/test.gguf",
            metadata: { name: "test-model" } as any,
          },
        ],
      });
    });
    await waitFor(() => {
      expect((screen.getByLabelText("Mode") as HTMLSelectElement).value).toBe("off");
    });
  });

  it("InferencePresetEditor: blocks save on invalid schema and restores a cleared number", async () => {
    useUiStore.setState({ activePresetId: "test-inf-id" });
    render(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );
    expect(await screen.findByText("Test Inference (Default)")).toBeDefined();

    const base = screen.getByLabelText("Base") as HTMLInputElement;
    expect(base.value).toBe("1.75");
    fireEvent.change(base, { target: { value: "" } });
    fireEvent.blur(base);
    expect(base.value).toBe("1.75");

    fireEvent.click(screen.getByLabelText("Structured Output"));
    const editorRoot = document.querySelector(".cm-editor");
    if (!(editorRoot instanceof HTMLElement)) {
      throw new Error("expected the schema editor");
    }
    const view = EditorView.findFromDOM(editorRoot);
    if (!view) throw new Error("expected a CodeMirror view");
    act(() => {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: "{" },
      });
    });
    const fieldset = editorRoot.closest("fieldset");
    if (!fieldset) throw new Error("expected the schema fieldset");
    fireEvent.blur(fieldset);
    fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(await screen.findByText("Fix the JSON schema before saving.")).toBeDefined();
  });

  it("SystemPresetEditor: applying an empty name shows the same message as Save", async () => {
    useAppStore.setState({ currentChatId: "chat-1" });
    useUiStore.setState({ activePresetId: "test-sys-id" });
    render(
      <QueryClientProvider client={queryClient}>
        <SystemPresetEditor />
      </QueryClientProvider>,
    );
    const name = (await screen.findByLabelText("Preset Name")) as HTMLInputElement;
    fireEvent.change(name, { target: { value: "   " } });
    fireEvent.click(screen.getByRole("button", { name: /Use in Active Chat/i }));
    expect(await screen.findByText("Preset name cannot be empty.")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(screen.getByText("Preset name cannot be empty.")).toBeDefined();
  });

  it("InferencePresetEditor: merges uncommitted JSON schema on save without blurring and hides Mirostat controls when undefined", async () => {
    queryClient.setQueryData(queryKeys.presetsInference(), [
      {
        ...mockInferencePreset,
        temperature: 0.72,
        mirostat: undefined,
      },
    ]);
    useUiStore.setState({ rightPanelView: "inferencePreset", activePresetId: "test-inf-id" });

    let putBody:
      { structuredOutput?: { enabled: boolean; schema: Record<string, unknown> } } | undefined;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/inference/") && init?.method === "PUT") {
        putBody = JSON.parse(String(init.body));
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });
    const confirmSpy = spyOn(window, "confirm").mockReturnValue(false);

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <InferencePresetEditor />
        </QueryClientProvider>,
      );

      expect(await screen.findByText("Test Inference (Default)")).toBeDefined();
      expect(screen.queryByLabelText("Tau")).toBeNull();
      expect(screen.queryByLabelText("Eta")).toBeNull();

      // Unsnapped GGUF temperature (0.72 -> snapped 0.70) must not trigger false dirty confirm on close
      fireEvent.click(screen.getByRole("button", { name: "Close inference preset editor" }));
      expect(confirmSpy).not.toHaveBeenCalled();

      // Re-open and test Mirostat 2 visibility + uncommitted schema save
      act(() => {
        useUiStore.setState({ rightPanelView: "inferencePreset", activePresetId: "test-inf-id" });
      });
      fireEvent.change(screen.getByLabelText("Mirostat Version"), { target: { value: "2" } });
      expect(screen.getByLabelText("Tau")).toBeDefined();
      expect(screen.getByLabelText("Eta")).toBeDefined();

      // Reject negative dryBase via shared INFERENCE_PRESET_BOUNDS
      const dryBase = screen.getByLabelText("Base") as HTMLInputElement;
      fireEvent.focus(dryBase);
      fireEvent.change(dryBase, { target: { value: "-5" } });
      fireEvent.blur(dryBase);
      expect(dryBase.value).toBe("1.75");

      // Type valid schema into CodeMirror and save immediately WITHOUT blurring
      fireEvent.click(screen.getByLabelText("Structured Output"));
      const editorRoot = document.querySelector(".cm-editor");
      if (!(editorRoot instanceof HTMLElement)) throw new Error("expected the schema editor");
      const view = EditorView.findFromDOM(editorRoot);
      if (!view) throw new Error("expected a CodeMirror view");
      act(() => {
        view.dispatch({
          changes: { from: 0, to: view.state.doc.length, insert: '{"type":"object"}' },
        });
      });

      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      expect(await screen.findByText("Saved.")).toBeDefined();
      expect(putBody?.structuredOutput).toEqual({
        enabled: true,
        schema: { type: "object" },
      });
    } finally {
      confirmSpy.mockRestore();
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: skips specType mutation on readonly presets, preserves collapsed invalid tensorSplit, and allows gpuLayers > 99", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), [
      {
        ...mockLoadPreset,
        id: "readonly-load",
        name: "Readonly Preset",
        isReadonly: true,
        config: { ...mockLoadPreset.config, specType: "draft-mtp" },
      },
      {
        ...mockLoadPreset,
        id: "editable-load",
        name: "Editable Preset",
        isReadonly: false,
        config: { ...mockLoadPreset.config, gpuLayers: 120 },
      },
    ]);
    useUiStore.setState({ activePresetId: "readonly-load" });

    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByDisplayValue("Readonly Preset")).toBeDefined();
    expect((screen.getByLabelText("Mode") as HTMLSelectElement).value).toBe("draft-mtp");

    // Switch to editable preset
    fireEvent.change(screen.getByRole("combobox", { name: "Load preset" }), {
      target: { value: "editable-load" },
    });
    expect(await screen.findByDisplayValue("Editable Preset")).toBeDefined();

    // Supports > 99 GPU layers without clamping to 99
    const gpuInput = screen.getByLabelText(/GPU Layers/i) as HTMLInputElement;
    expect(gpuInput.value).toBe("120");
    fireEvent.focus(gpuInput);
    fireEvent.change(gpuInput, { target: { value: "160" } });
    fireEvent.blur(gpuInput);
    expect(gpuInput.value).toBe("160");

    // Open Advanced accordion, enter invalid tensor split, blur, then collapse accordion -> Save must remain blocked
    const advButton = screen.getByRole("button", { name: /Advanced/i });
    fireEvent.click(advButton);
    const tensorInput = screen.getByLabelText(/Tensor Split/i) as HTMLInputElement;
    fireEvent.focus(tensorInput);
    fireEvent.change(tensorInput, { target: { value: "3,,1" } });
    fireEvent.blur(tensorInput);
    fireEvent.click(advButton);

    fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(await screen.findByText("Fix the highlighted field before saving.")).toBeDefined();
  });

  it("SystemPresetEditor: confirms unsaved edits before creating a new preset and stays put on create failure", async () => {
    useUiStore.setState({ rightPanelView: "systemPreset", activePresetId: "test-sys-id" });
    const confirmSpy = spyOn(window, "confirm").mockReturnValue(false);
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/system") && init?.method === "POST") {
        return new Response(JSON.stringify({ error: "Create denied" }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <SystemPresetEditor />
        </QueryClientProvider>,
      );

      const name = (await screen.findByLabelText("Preset Name")) as HTMLInputElement;
      fireEvent.change(name, { target: { value: "Dirty Name" } });
      fireEvent.click(screen.getByTitle("Create New"));
      expect(confirmSpy).toHaveBeenCalledTimes(1);
      expect(useUiStore.getState().activePresetId).toBe("test-sys-id");

      confirmSpy.mockReturnValue(true);
      fireEvent.click(screen.getByTitle("Create New"));
      expect(await screen.findByText("Create denied")).toBeDefined();
      expect(useUiStore.getState().activePresetId).toBe("test-sys-id");
    } finally {
      confirmSpy.mockRestore();
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor and InferencePresetEditor offer Create New on empty lists and validate blank names (M21, A4)", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), []);
    queryClient.setQueryData(queryKeys.presetsInference(), []);
    useUiStore.setState({ rightPanelView: "loadPreset", activePresetId: null });

    const view = render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );
    expect(screen.getByRole("button", { name: /Create New Load Preset/i })).toBeTruthy();

    view.rerender(
      <QueryClientProvider client={queryClient}>
        <InferencePresetEditor />
      </QueryClientProvider>,
    );
    expect(screen.getByRole("button", { name: /Create New Inference Preset/i })).toBeTruthy();

    // Validate blank preset names in LoadPresetEditor and InferencePresetEditor.
    await act(async () => {
      queryClient.setQueryData(queryKeys.presetsLoad(), [mockLoadPreset]);
      useUiStore.setState({ rightPanelView: "loadPreset", activePresetId: "test-load-id" });
      view.rerender(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );
    });
    const loadName = (await screen.findByLabelText("Preset Name")) as HTMLInputElement;
    fireEvent.change(loadName, { target: { value: "   " } });
    fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(await screen.findByText("Preset name cannot be empty.")).toBeTruthy();
  });

  it("LoadPresetEditor does not dirty a saved preset on open when unavailable specType normalizes to off (M21)", async () => {
    queryClient.setQueryData(queryKeys.presetsLoad(), [
      {
        ...mockLoadPreset,
        config: { ...mockLoadPreset.config, specType: "draft-mtp" },
      },
    ]);
    useAppStore.setState({
      models: [
        {
          publisher: "test",
          modelName: "test-model",
          primaryPath: "/models/test.gguf",
          metadata: { name: "test-model" } as any,
        },
      ],
    });
    useUiStore.setState({ rightPanelView: "loadPreset", activePresetId: "test-load-id" });
    const confirmSpy = spyOn(window, "confirm").mockReturnValue(false);

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );
      expect(await screen.findByDisplayValue("Test Load")).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Close load preset editor" }));
      expect(confirmSpy).not.toHaveBeenCalled();
    } finally {
      confirmSpy.mockRestore();
    }
  });

  it("LoadPresetEditor: configures GPU layers auto/all/manual, --fit, and MoE offloading controls", async () => {
    let savedConfig: Record<string, unknown> | null = null;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/load/") && init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as { config?: Record<string, unknown> };
        savedConfig = body.config ?? null;
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    useAppStore.setState({
      models: [
        {
          publisher: "google",
          modelName: "gemma-4-26B-A4B",
          primaryPath: "/models/test.gguf",
          metadata: ggufDisplayMetadata({
            name: "Gemma 4 26B-A4B",
            architecture: "gemma4",
            blockCount: 30,
            expertCount: 128,
            expertUsedCount: 8,
          }),
        },
      ],
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );

      expect(await screen.findByText("Test Load (Default)")).toBeDefined();

      // Switch GPU layers to Auto, then toggle --fit off to see the inline warning.
      fireEvent.click(screen.getByRole("button", { name: "Auto" }));
      expect(screen.getByText(/Delegates layer and MoE expert placement/i)).toBeDefined();

      const fitSelect = screen.getByLabelText(/Memory Auto-Fit/i) as HTMLSelectElement;
      fireEvent.change(fitSelect, { target: { value: "off" } });
      expect(fitSelect.value).toBe("off");
      expect(screen.getByText(/Memory Auto-Fit \(`--fit`\) is off/i)).toBeDefined();

      // Switch to All (-1), then configure MoE Offloading.
      fireEvent.click(screen.getByRole("button", { name: "All" }));
      expect((screen.getByLabelText(/GPU Layers/i) as HTMLInputElement).value).toBe("-1");

      fireEvent.click(screen.getByRole("button", { name: "MoE Offloading" }));
      expect(
        screen.getByText(/MoE model detected: 128 experts, 8 active\/token across 30 layers/i),
      ).toBeDefined();

      const moeMode = screen.getByLabelText(/MoE Expert Placement/i) as HTMLSelectElement;
      fireEvent.change(moeMode, { target: { value: "n-cpu-moe" } });
      const nCpuMoeInput = screen.getByLabelText(/CPU MoE Layers/i) as HTMLInputElement;
      expect(nCpuMoeInput.value).toBe("26");
      fireEvent.change(nCpuMoeInput, { target: { value: "24" } });
      fireEvent.blur(nCpuMoeInput);

      const cacheShareSlider = screen.getByLabelText(/Cache Miss CPU Share/i) as HTMLInputElement;
      expect(cacheShareSlider.disabled).toBe(true);

      const cacheMibInput = screen.getByLabelText(/MoE GPU Cache MiB/i) as HTMLInputElement;
      fireEvent.change(cacheMibInput, { target: { value: "2048" } });
      fireEvent.blur(cacheMibInput);
      expect(cacheShareSlider.disabled).toBe(false);
      fireEvent.change(cacheShareSlider, { target: { value: "0.9" } });

      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      expect(await screen.findByText("Saved.")).toBeDefined();
      await waitFor(() => {
        expect(savedConfig?.["gpuLayers"]).toBe(-1);
        expect(savedConfig?.["fit"]).toBe("off");
        expect(savedConfig?.["cpuMoe"]).toBe(false);
        expect(savedConfig?.["nCpuMoe"]).toBe(24);
        expect(savedConfig?.["moeCacheMib"]).toBe(2048);
        expect(savedConfig?.["moeCacheCpuShare"]).toBe(0.9);
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: attaches detected and custom LoRA adapters with scales and warns on architecture mismatch", async () => {
    let savedConfig: Record<string, unknown> | null = null;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/load/") && init?.method === "PUT") {
        const body = JSON.parse(String(init.body)) as { config?: Record<string, unknown> };
        savedConfig = body.config ?? null;
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    queryClient.setQueryData(queryKeys.loras(), [
      {
        path: "D:\\Models\\gemma-4-sompoa-lora.gguf",
        name: "SOMPOA Heresy LoRA",
        architecture: "gemma4",
        fileSizeBytes: 48 * 1024 * 1024,
        baseModelName: "Gemma 4 26B A4B",
      },
      {
        path: "D:\\Models\\llama-rp-lora.gguf",
        name: "Llama RP LoRA",
        architecture: "llama",
        fileSizeBytes: 32 * 1024 * 1024,
      },
    ]);
    useAppStore.setState({
      models: [
        {
          publisher: "google",
          modelName: "gemma-4-26B-A4B",
          primaryPath: "/models/test.gguf",
          metadata: ggufDisplayMetadata({
            name: "Gemma 4 26B-A4B",
            architecture: "gemma4",
          }),
        },
      ],
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );

      expect(await screen.findByText("Test Load (Default)")).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: "LoRA Adapters" }));

      const detectedSelect = screen.getByLabelText(
        "Add detected LoRA adapter",
      ) as HTMLSelectElement;
      fireEvent.change(detectedSelect, {
        target: { value: "D:\\Models\\gemma-4-sompoa-lora.gguf" },
      });
      expect((screen.getByLabelText("LoRA adapter 1 path") as HTMLInputElement).value).toBe(
        "D:\\Models\\gemma-4-sompoa-lora.gguf",
      );

      const scaleInput = screen.getByLabelText("LoRA adapter 1 scale") as HTMLInputElement;
      fireEvent.change(scaleInput, { target: { value: "0.8" } });
      fireEvent.blur(scaleInput);

      // Adding a mismatched-architecture LoRA displays a warning, and removing clears it.
      fireEvent.change(detectedSelect, { target: { value: "D:\\Models\\llama-rp-lora.gguf" } });
      expect(
        screen.getByText(/Adapter architecture \(llama\) differs from this model \(gemma4\)/i),
      ).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: "Remove LoRA adapter 2" }));
      expect(screen.queryByLabelText("LoRA adapter 2 path")).toBeNull();

      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      expect(await screen.findByText("Saved.")).toBeDefined();
      await waitFor(() => {
        expect(savedConfig?.["loraAdapters"]).toEqual([
          { path: "D:\\Models\\gemma-4-sompoa-lora.gguf", scale: 0.8, enabled: true },
        ]);
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: toggles loadMmproj, sets cacheRamMib, previews CLI args, and triggers Save & Reload", async () => {
    const originalFetch = globalThis.fetch;
    const originalLoadModel = useAppStore.getState().loadModel;
    let reloadedReq: Record<string, unknown> | null = null;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/load/") && init?.method === "PUT") {
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } });
    });

    const activeModel = {
      publisher: "google",
      modelName: "gemma-4-26B-A4B",
      primaryPath: "/models/test.gguf",
      mmProjPath: "/models/mmproj-BF16.gguf",
      metadata: ggufDisplayMetadata({
        name: "Gemma 4 26B-A4B",
        architecture: "gemma4",
        hasVisionEncoder: true,
      }),
    };
    useAppStore.setState({
      models: [activeModel],
      loadedModel: activeModel,
      loadedConfig: { ...mockLoadPreset.config, presetId: "test-load-id" } as any,
      serverStatus: "running",
      messages: [],
      currentChatMediaSummary: null,
      loadModel: (async (req: unknown) => {
        reloadedReq = req as Record<string, unknown>;
        return true;
      }) as typeof originalLoadModel,
    });
    useUiStore.setState({ activePresetId: "test-load-id" });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <LoadPresetEditor />
        </QueryClientProvider>,
      );

      expect(await screen.findByText("Test Load (Default)")).toBeDefined();
      const mmprojToggle = screen.getByLabelText(
        /Load Vision\/Audio Projector/i,
      ) as HTMLInputElement;
      expect(mmprojToggle.checked).toBe(true);
      fireEvent.click(mmprojToggle);
      expect(mmprojToggle.checked).toBe(false);

      fireEvent.click(screen.getByRole("button", { name: "Memory & KV Cache" }));
      const cacheRamInput = screen.getByLabelText(/RAM Prompt Cache MiB/i) as HTMLInputElement;
      fireEvent.change(cacheRamInput, { target: { value: "1024" } });
      fireEvent.blur(cacheRamInput);

      fireEvent.click(screen.getByRole("button", { name: "Effective CLI Command" }));
      const cliPreview = screen.getByTestId("effective-cli-preview").textContent ?? "";
      expect(cliPreview).toContain("--cache-ram 1024");
      expect(cliPreview).not.toContain("--mmproj");

      const reloadBtn = screen.getByRole("button", { name: /Save & Reload/i });
      fireEvent.click(reloadBtn);
      await waitFor(() => {
        expect(reloadedReq?.["loadMmproj"]).toBe(false);
        expect(reloadedReq?.["cacheRamMib"]).toBe(1024);
        expect(reloadedReq?.["mmProjPath"]).toBeUndefined();
      });
    } finally {
      useAppStore.setState({ loadModel: originalLoadModel });
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: exposes --fit-target, --n-cpu-ffn, and Disk KV Slot Cache controls", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });
    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );
    expect(await screen.findByText("Test Load (Default)")).toBeDefined();

    const fitTargetInput = screen.getByLabelText(/Auto-Fit VRAM Margin MiB/i) as HTMLInputElement;
    fireEvent.change(fitTargetInput, { target: { value: "384" } });
    fireEvent.blur(fitTargetInput);

    const nCpuFfnInput = screen.getByLabelText(/Dense CPU FFN Layers/i) as HTMLInputElement;
    fireEvent.change(nCpuFfnInput, { target: { value: "6" } });
    fireEvent.blur(nCpuFfnInput);

    fireEvent.click(screen.getByRole("button", { name: "Memory & KV Cache" }));
    const slotCacheToggle = screen.getByLabelText(/Disk KV Slot Cache/i) as HTMLInputElement;
    expect(slotCacheToggle.checked).toBe(false);
    fireEvent.click(slotCacheToggle);
    expect(slotCacheToggle.checked).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Effective CLI Command" }));
    const preview = screen.getByTestId("effective-cli-preview").textContent ?? "";
    expect(preview).toContain("--fit-target 384");
    expect(preview).toContain("--n-cpu-ffn 6");
  });

  it("InferencePresetEditor: edits Top-N-Sigma, custom sampler order, and Thinking Token Budget", async () => {
    useUiStore.setState({ activePresetId: "test-inf-id" });
    let savedBody: Record<string, unknown> | null = null;
    const originalFetch = globalThis.fetch;
    globalThis.fetch = asFetch(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/presets/inference/") && init?.method === "PUT") {
        savedBody = JSON.parse(String(init.body)) as Record<string, unknown>;
        return new Response(JSON.stringify({ success: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify([mockInferencePreset]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    try {
      render(
        <QueryClientProvider client={queryClient}>
          <InferencePresetEditor />
        </QueryClientProvider>,
      );

      const topNSigmaInput = screen.getByLabelText(/Top-N-Sigma/i) as HTMLInputElement;
      fireEvent.change(topNSigmaInput, { target: { value: "1.25" } });
      fireEvent.blur(topNSigmaInput);

      fireEvent.click(screen.getByRole("button", { name: "Move stage min_p up" }));

      const budgetInput = screen.getByLabelText(/Thinking Token Budget/i) as HTMLInputElement;
      fireEvent.change(budgetInput, { target: { value: "1024" } });
      fireEvent.blur(budgetInput);

      const wrapUpInput = (await screen.findByLabelText(
        /Budget Wrap-Up Message/i,
      )) as HTMLInputElement;
      fireEvent.change(wrapUpInput, { target: { value: "Answer now." } });

      fireEvent.click(screen.getByRole("button", { name: /Save Changes/i }));
      await waitFor(() => {
        expect(savedBody).not.toBeNull();
      });
      const body = savedBody as Record<string, unknown> | null;
      if (!body) throw new Error("expected saved inference payload");
      expect(body["topNSigma"]).toBe(1.25);
      expect(body["reasoningBudget"]).toBe(1024);
      expect(body["reasoningBudgetMessage"]).toBe("Answer now.");
      expect(Array.isArray(body["samplers"])).toBe(true);
      const savedSamplers = body["samplers"] as string[];
      expect(savedSamplers.indexOf("min_p")).toBeLessThan(savedSamplers.indexOf("top_p"));
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("LoadPresetEditor: keeps focus on custom LoRA path input while typing", async () => {
    useUiStore.setState({ activePresetId: "test-load-id" });
    render(
      <QueryClientProvider client={queryClient}>
        <LoadPresetEditor />
      </QueryClientProvider>,
    );

    expect(await screen.findByText("Test Load (Default)")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "LoRA Adapters" }));
    fireEvent.click(screen.getByRole("button", { name: /Custom/i }));

    const pathInput = screen.getByLabelText("LoRA adapter 1 path") as HTMLInputElement;
    pathInput.focus();
    expect(document.activeElement).toBe(pathInput);

    fireEvent.change(pathInput, { target: { value: "/models/a" } });
    fireEvent.change(pathInput, { target: { value: "/models/adapter.gguf" } });
    expect(screen.getByLabelText("LoRA adapter 1 path")).toBe(pathInput);
    expect(document.activeElement).toBe(pathInput);
    expect(pathInput.value).toBe("/models/adapter.gguf");
  });
});
