/**
 * @packageDocumentation
 * Tests for the settings panel and application configuration flows.
 */

import { afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useAppStore } from "../../src/client/store";

const mockSettings = {
  llamaServerPath: "/usr/bin/llama-server",
  modelsPath: "/home/user/models",
  theme: "dark",
  autonameEnabled: true,
  fontSize: 16,
  serverPort: 11435,
  lastLoadConfig: { modelPath: "/models/loaded.gguf", contextSize: 8192 },
};

let settingsSnapshot = mockSettings;

describe("SettingsPanel", () => {
  let SettingsPanel: typeof import("../../src/client/SettingsPanel").SettingsPanel;
  let updateSettingsMutate: ReturnType<typeof mock>;

  beforeEach(async () => {
    updateSettingsMutate = mock().mockImplementation(async (_data, options) => {
      if (options?.onSuccess) {
        options.onSuccess();
      }
      return undefined;
    });

    settingsSnapshot = { ...mockSettings, lastLoadConfig: mockSettings.lastLoadConfig };
    await mock.module("../../src/client/queries", () => ({
      useSettings: () => ({ data: settingsSnapshot, isLoading: false }),
      useUpdateSettings: () => ({ mutate: updateSettingsMutate, isPending: false }),
    }));

    useAppStore.setState({
      fetchModels: mock().mockResolvedValue(undefined),
      rescanModels: mock().mockResolvedValue(undefined),
    });

    const imported = await import("../../src/client/SettingsPanel");
    SettingsPanel = imported.SettingsPanel;
  });

  afterEach(() => {
    cleanup();
    mock.restore();
  });

  it("renders settings fields with initial values", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    expect(await screen.findByDisplayValue("/usr/bin/llama-server")).toBeDefined();
    expect(screen.getByDisplayValue("/home/user/models")).toBeDefined();
    expect((screen.getByLabelText("Autoname Chats") as HTMLInputElement).checked).toBe(true);
    expect(
      (screen.getByLabelText("Reload Last Used Model Automatically") as HTMLInputElement).checked,
    ).toBe(false);
    expect((screen.getByLabelText("Include Audio From Videos") as HTMLInputElement).checked).toBe(
      false,
    );

    const fontSizeInput = screen.getByRole("slider");
    expect((fontSizeInput as HTMLInputElement).value).toBe("16");
  });

  it("handles input changes and auto-saves after debounce", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/new/path" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect((llamaInput as HTMLInputElement).value).toBe("/new/path");

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ llamaServerPath: "/new/path" }),
      expect.anything(),
    );
    const payload = updateSettingsMutate.mock.calls[0]?.[0] as Record<string, unknown>;
    expect(payload["lastLoadConfig"]).toBeUndefined();
    expect(payload["modelsPath"]).toBeUndefined();
  });

  it("keeps text typed while a settings refetch arrives", async () => {
    let view: ReturnType<typeof render> | undefined;
    await act(async () => {
      view = render(<SettingsPanel />);
    });
    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/typed-during-save" } });
    });
    settingsSnapshot = { ...settingsSnapshot, llamaServerPath: "/from-server" };
    await act(async () => {
      view?.rerender(<SettingsPanel />);
    });
    expect((llamaInput as HTMLInputElement).value).toBe("/typed-during-save");
  });

  it("saves the server port only after blur", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });
    const portInput = await screen.findByLabelText("Bun Server Port");
    await act(async () => {
      fireEvent.change(portInput, { target: { value: "1" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(updateSettingsMutate).not.toHaveBeenCalled();

    await act(async () => {
      fireEvent.blur(portInput);
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ serverPort: 1 }),
      expect.anything(),
    );
  });

  it("saves a models path on blur instead of on each keystroke", async () => {
    const fetchModelsSpy = mock().mockResolvedValue(undefined);
    useAppStore.setState({ fetchModels: fetchModelsSpy });

    await act(async () => {
      render(<SettingsPanel />);
    });

    const modelsInput = await screen.findByDisplayValue("/home/user/models");
    await act(async () => {
      fireEvent.change(modelsInput, { target: { value: "/new/models" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });

    expect(updateSettingsMutate).not.toHaveBeenCalled();
    expect(fetchModelsSpy).not.toHaveBeenCalled();

    await act(async () => {
      fireEvent.blur(modelsInput);
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      { modelsPath: "/new/models" },
      expect.anything(),
    );
    expect(fetchModelsSpy).toHaveBeenCalled();
  });

  it("does not rescan models for unrelated settings changes", async () => {
    const fetchModelsSpy = mock().mockResolvedValue(undefined);
    useAppStore.setState({ fetchModels: fetchModelsSpy });

    await act(async () => {
      render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/different/path" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });

    expect(fetchModelsSpy).not.toHaveBeenCalled();
  });

  it("saves includeVideoAudio when the video audio toggle is changed", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const toggle = screen.getByLabelText("Include Audio From Videos") as HTMLInputElement;
    expect(toggle.checked).toBe(false);

    await act(async () => {
      fireEvent.click(toggle);
      await new Promise((resolve) => setTimeout(resolve, 300));
    });

    expect(toggle.checked).toBe(true);
    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ includeVideoAudio: true }),
      expect.anything(),
    );
  });

  it("keeps freeform numeric fields local until they become valid numbers", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const serverPortInput = screen.getByLabelText("Bun Server Port") as HTMLInputElement;

    await act(async () => {
      fireEvent.change(serverPortInput, { target: { value: "" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });

    expect(serverPortInput.value).toBe("");
    expect(updateSettingsMutate).not.toHaveBeenCalled();

    await act(async () => {
      fireEvent.change(serverPortInput, { target: { value: "12001" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(updateSettingsMutate).not.toHaveBeenCalled();

    await act(async () => {
      fireEvent.blur(serverPortInput);
      await new Promise((resolve) => setTimeout(resolve, 300));
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ serverPort: 12001 }),
      expect.anything(),
    );
  });

  it("renders text inputs for llama-server and models paths", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    expect(screen.getByLabelText(/llama-server path/i)).toBeDefined();
    expect(screen.getByLabelText(/models root directory/i)).toBeDefined();
  });

  it("accepts a typed llama-server path", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/opt/bin/llama-server" } });
    });
    expect(await screen.findByDisplayValue("/opt/bin/llama-server")).toBeDefined();
  });

  it("accepts a typed models path", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const modelsInput = await screen.findByDisplayValue("/home/user/models");
    await act(async () => {
      fireEvent.change(modelsInput, { target: { value: "/data/models" } });
    });
    expect(await screen.findByDisplayValue("/data/models")).toBeDefined();
  });

  it("saves settings and triggers rescanModels when rescan button is clicked with a changed path", async () => {
    const rescanModelsSpy = mock().mockResolvedValue(undefined);
    useAppStore.setState({ rescanModels: rescanModelsSpy });

    await act(async () => {
      render(<SettingsPanel />);
    });

    const modelsInput = await screen.findByDisplayValue("/home/user/models");
    await act(async () => {
      fireEvent.change(modelsInput, { target: { value: "/updated/models" } });
    });

    const rescanButton = screen.getByRole("button", { name: /rescan models/i });
    expect(rescanButton).toBeDefined();

    await act(async () => {
      fireEvent.click(rescanButton);
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ modelsPath: "/updated/models" }),
      expect.anything(),
    );
    expect(rescanModelsSpy).toHaveBeenCalled();
  });

  it("rescan models button has active press visual feedback classes", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    const rescanButton = screen.getByRole("button", { name: /rescan models/i });
    expect(rescanButton.className).toContain("active:");
  });

  it("exposes optional binary path fields as text inputs", async () => {
    await act(async () => {
      render(<SettingsPanel />);
    });

    expect(screen.getByLabelText(/nvidia-smi path/i)).toBeDefined();
    expect(screen.getByLabelText(/rocm-smi path/i)).toBeDefined();
    expect(screen.getByLabelText(/sysctl path/i)).toBeDefined();
    expect(screen.getByLabelText(/system_profiler path/i)).toBeDefined();
    expect(screen.getByLabelText(/powershell path/i)).toBeDefined();
    expect(screen.queryByRole("button", { name: /browse for/i })).toBeNull();
  });

  it("flushes pending autosave changes immediately when unmounted within 250ms", async () => {
    let view: ReturnType<typeof render> | undefined;
    await act(async () => {
      view = render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/flushed/on/unmount" } });
    });
    expect(updateSettingsMutate).not.toHaveBeenCalled();

    await act(async () => {
      view?.unmount();
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ llamaServerPath: "/flushed/on/unmount" }),
      expect.anything(),
    );
  });

  it("flushes pending non-path autosave edits before rescanning models", async () => {
    const rescanModelsSpy = mock().mockResolvedValue(undefined);
    useAppStore.setState({ rescanModels: rescanModelsSpy });

    await act(async () => {
      render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    const modelsInput = screen.getByDisplayValue("/home/user/models");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/fast/llama-server" } });
      fireEvent.change(modelsInput, { target: { value: "/fast/models" } });
      fireEvent.click(screen.getByRole("button", { name: /rescan models/i }));
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ llamaServerPath: "/fast/llama-server" }),
      expect.anything(),
    );
    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ modelsPath: "/fast/models" }),
      expect.anything(),
    );
    expect(rescanModelsSpy).toHaveBeenCalledTimes(1);
  });

  it("flushes a NumberDraftInput edit immediately when unmounted right after blur (H10)", async () => {
    let view: ReturnType<typeof render> | undefined;
    await act(async () => {
      view = render(<SettingsPanel />);
    });

    const portInput = await screen.findByLabelText("Bun Server Port");
    await act(async () => {
      fireEvent.focus(portInput);
      fireEvent.change(portInput, { target: { value: "12345" } });
      fireEvent.blur(portInput);
      view?.unmount();
    });

    expect(updateSettingsMutate).toHaveBeenCalledWith(
      expect.objectContaining({ serverPort: 12345 }),
      expect.anything(),
    );
  });

  it("serializes concurrent autosave PUTs and allows Retry recovery after failure (H10)", async () => {
    const pendingCallbacks: Array<{ onSuccess?: () => void; onError?: (err: Error) => void }> = [];
    updateSettingsMutate.mockImplementation((_data, options) => {
      pendingCallbacks.push(options ?? {});
    });

    await act(async () => {
      render(<SettingsPanel />);
    });

    const llamaInput = await screen.findByDisplayValue("/usr/bin/llama-server");
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/first/path" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(updateSettingsMutate).toHaveBeenCalledTimes(1);

    // Second edit triggers while the first PUT is still in flight — must wait for the first to finish.
    await act(async () => {
      fireEvent.change(llamaInput, { target: { value: "/second/path" } });
      await new Promise((resolve) => setTimeout(resolve, 300));
    });
    expect(updateSettingsMutate).toHaveBeenCalledTimes(1);

    // Completing the first PUT dispatches the queued second diff.
    await act(async () => {
      pendingCallbacks[0]?.onSuccess?.();
    });
    expect(updateSettingsMutate).toHaveBeenCalledTimes(2);
    expect(updateSettingsMutate.mock.calls[1]?.[0]).toEqual(
      expect.objectContaining({ llamaServerPath: "/second/path" }),
    );

    // Failing the second PUT displays the error and Retry button, which retries cleanly.
    await act(async () => {
      pendingCallbacks[1]?.onError?.(new Error("Disk full"));
    });
    expect(screen.getByText("Disk full")).toBeTruthy();

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    });
    expect(updateSettingsMutate).toHaveBeenCalledTimes(3);
    await act(async () => {
      pendingCallbacks[2]?.onSuccess?.();
    });
    expect(screen.getByText("Changes save automatically.")).toBeTruthy();
  });
});
