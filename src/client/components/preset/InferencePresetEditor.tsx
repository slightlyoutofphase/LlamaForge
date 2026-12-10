/**
 * @packageDocumentation
 * Sidebar panel for editing inference presets (sampling, dynamic penalties, structured output, and tools).
 */

import { json } from "@codemirror/lang-json";
import CodeMirror from "@uiw/react-codemirror";
import { ArrowDown, ArrowUp, Plus, RotateCcw, Save } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { createDefaultInferenceSampling } from "../../../shared/defaults";
import { INFERENCE_PRESET_BOUNDS } from "../../../shared/presetBounds";
import {
  allocateUniqueName,
  duplicatePresetName,
  presetMenuLabels,
} from "../../../shared/presetNames";
import { copyInferencePresetSettings, presetAppliesToModel } from "../../../shared/presetScope";
import { chatTemplateSupportsToolCalling } from "../../../shared/templateCapabilities";
import { toStoredToolDefinition } from "../../../shared/toolModule";
import {
  DEFAULT_SAMPLER_ORDER,
  type AvailableTool,
  type InferencePreset,
  type SamplerName,
  type ToolDefinition,
} from "../../../shared/types";
import {
  useAvailableTools,
  useCreateInferencePreset,
  useDeleteInferencePreset,
  useInferencePresets,
  useUpdateInferencePreset,
} from "../../queries";
import {
  confirmDiscardUnsaved,
  formatStopStrings,
  NumberDraftInput,
  ParsedTextDraftInput,
  parseSequenceBreakers,
  parseStopStrings,
  PresetSaveStatus,
  presetDraftIsDirty,
} from "../DraftInputs";
import { useAppStore } from "../../store";
import { useUiStore } from "../../uiStore";
import { useResolvedTheme } from "../../useResolvedTheme";
import { PresetEditorHeader } from "./PresetEditorHeader";
import { usePresetEditorState } from "./usePresetEditorState";

/** Stable CodeMirror extension list for the JSON schema editor. */
const JSON_EDITOR_EXTENSIONS = [json()];

/**
 * Parses the structured-output schema editor text.
 *
 * @param text - Current schema draft.
 * @returns The object schema, or the inline error to show.
 */
function readSchemaDraft(
  text: string,
): { ok: true; schema: Record<string, unknown> } | { ok: false; error: string } {
  try {
    const parsed: unknown = JSON.parse(text);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return { ok: false, error: "JSON schema must be an object." };
    }
    return { ok: true, schema: parsed as Record<string, unknown> };
  } catch {
    return { ok: false, error: "JSON schema must be valid JSON." };
  }
}

type CatalogTool = ToolDefinition & {
  source?: AvailableTool["source"];
};

/** Slider steps in the inference editor. Values are snapped before they are saved. */
const INFERENCE_SLIDER_STEPS: Partial<Record<keyof InferencePreset, number>> = {
  temperature: 0.05,
  topP: 0.05,
  minP: 0.01,
  topK: 1,
  typicalP: 0.05,
  repeatPenalty: 0.05,
  presencePenalty: 0.1,
  frequencyPenalty: 0.1,
  dryMultiplier: 0.1,
  xtcProbability: 0.05,
  xtcThreshold: 0.01,
};

/**
 * Moves one sampling value onto its slider step.
 *
 * GGUF metadata stores these as float32. The raw value is not a valid position
 * for the range input, so the browser rewrites it and the draft looks unsaved.
 *
 * @param value - Stored sampling value.
 * @param step - Slider step for that field.
 * @returns The nearest step, without binary residue.
 */
function snapSliderValue(value: number, step: number): number {
  const snapped = Math.round(value / step) * step;
  const decimals = (step.toString().split(".")[1] ?? "").length;
  return Number(snapped.toFixed(decimals));
}

/**
 * Snaps inference slider fields onto the steps the editor can actually display.
 *
 * @param preset - Draft about to be shown or saved.
 * @returns A copy with slider fields quantized.
 */
function snapInferenceSliders<T extends Partial<InferencePreset>>(preset: T): T {
  const next: T = { ...preset };
  for (const [key, step] of Object.entries(INFERENCE_SLIDER_STEPS)) {
    if (!step) continue;
    const current = next[key as keyof T];
    if (typeof current !== "number" || !Number.isFinite(current)) continue;
    (next as Record<string, unknown>)[key] = snapSliderValue(current, step);
  }
  return next;
}

/**
 * Merges the live tool catalog with tools already stored on the inference preset.
 * Discovered tools win so descriptions stay current; preset-only entries remain listed.
 *
 * @param available - Tools reported by the server, if loaded.
 * @param presetTools - Tools currently enabled on the edited preset.
 * @returns Unique tools in catalog order, then leftover preset tools.
 */
function catalogTools(
  available: AvailableTool[] | undefined,
  presetTools: ToolDefinition[],
): CatalogTool[] {
  const byName = new Map<string, CatalogTool>();
  for (const tool of available ?? []) {
    byName.set(tool.name, tool);
  }
  for (const tool of presetTools) {
    if (!byName.has(tool.name)) {
      byName.set(tool.name, tool);
    }
  }
  return [...byName.values()];
}

/**
 * Component for managing and editing inference presets.
 * Includes sliders for sampling params, a JSON editor for structured output, tool toggles, and lifecycle actions (new, duplicate, copy from, delete).
 *
 * @returns React functional component.
 */
export function InferencePresetEditor() {
  const codeMirrorTheme = useResolvedTheme();
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const activePresetId = useUiStore((s) => s.activePresetId);
  const { data: presets } = useInferencePresets();
  const { data: toolsCatalog, isPending: toolsPending, isError: toolsError } = useAvailableTools();
  const loadedModel = useAppStore((s) => s.loadedModel);
  const loadedConfig = useAppStore((s) => s.loadedConfig);
  const serverStatus = useAppStore((s) => s.serverStatus);
  const [schemaDraft, setSchemaDraft] = useState("{}");
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [fieldValid, setFieldValid] = useState(true);
  const createMut = useCreateInferencePreset();
  const updateMut = useUpdateInferencePreset();
  const deleteMut = useDeleteInferencePreset();

  const activePreset = presets?.find((p) => p.id === activePresetId) || presets?.[0];
  const listedPresets = useMemo(
    () =>
      (presets ?? []).filter((preset) => {
        if (preset.id === activePreset?.id) return true;
        if (!loadedModel?.primaryPath) return true;
        return presetAppliesToModel(preset.sourceModelPath, loadedModel.primaryPath);
      }),
    [activePreset?.id, loadedModel?.primaryPath, presets],
  );
  const copySources = useMemo(
    () =>
      (presets ?? [])
        .filter((preset) => preset.id !== activePreset?.id)
        .slice()
        .sort((a, b) => a.name.localeCompare(b.name)),
    [activePreset?.id, presets],
  );

  const {
    localState,
    setLocalState,
    saveMessage,
    saveError,
    normalizedBaseline,
    isDirtyNow,
    requestPresetChange,
    validateAndAllocateName,
    recordPendingSave,
    reportSaveSuccess,
    reportSaveError,
  } = usePresetEditorState<InferencePreset>({
    activePreset,
    presets,
    panelView: "inferencePreset",
    normalizeBaseline: snapInferenceSliders,
    extraDirty: !fieldValid || Boolean(schemaError),
  });

  /**
   * Computes whether either the preset draft or an enabled structured-output JSON
   * schema draft has unsaved changes. Evaluated lazily on navigation/new/close so
   * typing into CodeMirror never parses and compares JSON on every keystroke.
   *
   * @returns `true` when unsaved edits exist.
   */
  const isEditorDirtyNow = (): boolean => {
    if (isDirtyNow()) return true;
    if (!localState?.structuredOutput?.enabled) return false;
    const parsed = readSchemaDraft(schemaDraft);
    if (!parsed.ok) return true;
    return presetDraftIsDirty(parsed.schema, normalizedBaseline?.structuredOutput?.schema ?? {});
  };

  // biome-ignore lint/correctness/useExhaustiveDependencies: reset the schema editor when switching presets, not on every local keystroke
  useEffect(() => {
    setSchemaDraft(
      localState?.structuredOutput?.schema
        ? JSON.stringify(localState.structuredOutput.schema, null, 2)
        : "{}",
    );
    setSchemaError(null);
  }, [localState?.id, localState?.structuredOutput?.schema]);

  const isMutating = createMut.isPending || updateMut.isPending || deleteMut.isPending;
  const listedLabels = useMemo(() => presetMenuLabels(listedPresets), [listedPresets]);
  const copyLabels = useMemo(() => presetMenuLabels(copySources), [copySources]);
  const toolsSupported = useMemo(
    () =>
      serverStatus !== "running" ||
      !loadedModel ||
      chatTemplateSupportsToolCalling(
        loadedConfig?.chatTemplateContent,
        loadedModel.metadata?.chatTemplate,
        loadedModel.metadata?.hasToolCalling,
      ),
    [loadedConfig?.chatTemplateContent, loadedModel, serverStatus],
  );
  const mergedCatalogTools = useMemo(
    () => catalogTools(toolsCatalog?.tools, localState?.tools ?? []),
    [localState?.tools, toolsCatalog?.tools],
  );
  const enabledToolNameSet = useMemo(
    () => new Set((localState?.tools ?? []).map((entry) => entry.name)),
    [localState?.tools],
  );
  const samplerChainDisplay = useMemo(() => {
    const activeOrder: SamplerName[] = localState?.samplers
      ? [...localState.samplers]
      : [...DEFAULT_SAMPLER_ORDER];
    const activeIndexBySampler = new Map<SamplerName, number>();
    for (let idx = 0; idx < activeOrder.length; idx++) {
      const item = activeOrder[idx];
      if (item !== undefined) activeIndexBySampler.set(item, idx);
    }
    const inactive = DEFAULT_SAMPLER_ORDER.filter((s) => !activeIndexBySampler.has(s));
    const orderedDisplay: SamplerName[] = [...activeOrder, ...inactive];
    return { activeOrder, activeIndexBySampler, orderedDisplay };
  }, [localState?.samplers]);

  /**
   * Creates a brand-new inference preset with default sampling values.
   *
   * @returns No return value.
   */
  const handleNew = () => {
    if (isMutating || !confirmDiscardUnsaved(isEditorDirtyNow())) return;
    const newPreset: InferencePreset = {
      id: crypto.randomUUID(),
      name: allocateUniqueName(
        "New Inference Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      isDefault: false,
      ...createDefaultInferenceSampling(),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("inferencePreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Create failed."),
    });
  };

  if (!localState) {
    return (
      <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-96 shadow-xl overflow-hidden shrink-0">
        <PresetEditorHeader
          title="Inference Preset"
          selectAriaLabel="Inference preset"
          closeAriaLabel="Close inference preset editor"
          options={listedPresets}
          labels={listedLabels}
          selectedId={activePreset?.id || ""}
          hasSelection={false}
          isMutating={isMutating}
          hideDelete
          onSelectPreset={(nextId) => requestPresetChange(nextId)}
          onNew={handleNew}
          onDuplicate={() => {}}
          onDelete={() => {}}
          onClose={() => requestPresetChange(null)}
        />
        <div className="flex-1 p-6 flex flex-col items-center justify-center gap-4 text-center text-sm text-[var(--color-text-muted)]">
          <p>No inference presets available.</p>
          <button
            type="button"
            onClick={handleNew}
            disabled={isMutating}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-[var(--color-accent)] text-white text-xs font-semibold hover:opacity-90 disabled:opacity-50">
            <Plus size={14} /> Create New Inference Preset
          </button>
          <PresetSaveStatus message={saveMessage} error={saveError} />
        </div>
      </div>
    );
  }

  const toolsEnableLocked = !toolsSupported && !localState.toolCallsEnabled;

  /**
   * Updates a single inference preset field within local editor state.
   *
   * @param k - Field name to update.
   * @param v - New field value.
   * @returns No return value.
   */
  const updateField = <K extends keyof InferencePreset>(k: K, v: InferencePreset[K]) => {
    setLocalState((prev) => (prev ? { ...prev, [k]: v } : null));
  };

  /**
   * Enables or disables a discovered tool on the current inference preset.
   *
   * @param tool - Tool definition to toggle.
   * @param enabled - Whether the tool should be present in the preset.
   * @returns No return value.
   */
  const toggleTool = (tool: ToolDefinition, enabled: boolean) => {
    setLocalState((prev) => {
      if (!prev) return prev;
      const current = prev.tools ?? [];
      const stored = toStoredToolDefinition(tool);
      if (enabled) {
        if (current.some((entry) => entry.name === stored.name)) return prev;
        return { ...prev, tools: [...current, stored] };
      }
      return { ...prev, tools: current.filter((entry) => entry.name !== stored.name) };
    });
  };

  /**
   * Persists the currently edited inference preset.
   *
   * @returns No return value.
   */
  const handleSave = () => {
    if (!localState.id || isMutating) return;
    let nextState: Partial<InferencePreset> = localState;
    if (localState.structuredOutput?.enabled) {
      const schema = readSchemaDraft(schemaDraft);
      if (!schema.ok) {
        setSchemaError(schema.error);
        reportSaveError(
          new Error("Fix the JSON schema before saving."),
          "Fix the JSON schema before saving.",
        );
        return;
      }
      setSchemaError(null);
      nextState = {
        ...localState,
        structuredOutput: {
          ...localState.structuredOutput,
          enabled: true,
          schema: schema.schema,
        },
      };
    }
    if (!fieldValid) {
      reportSaveError(
        new Error("Fix the highlighted field before saving."),
        "Fix the highlighted field before saving.",
      );
      return;
    }
    const validated = validateAndAllocateName(nextState.name, localState.id);
    if (!validated.ok) {
      reportSaveError(new Error(validated.error), validated.error);
      return;
    }
    const next = snapInferenceSliders({ ...nextState, name: validated.name });
    recordPendingSave(next);
    updateMut.mutate(
      {
        id: localState.id,
        updates: {
          ...next,
          samplers: next.samplers && next.samplers.length > 0 ? next.samplers : null,
          reasoningBudgetMessage: next.reasoningBudgetMessage?.trim()
            ? next.reasoningBudgetMessage.trim()
            : null,
        },
      },
      {
        onSuccess: () => reportSaveSuccess("Saved."),
        onError: (error: unknown) => reportSaveError(error, "Save failed."),
      },
    );
  };

  /**
   * Copies another preset's sampling onto this one, keeping this preset's model binding.
   *
   * @param sourceId - Preset to copy settings from.
   * @returns No return value.
   */
  const handleCopyFrom = (sourceId: string) => {
    if (!localState?.id) return;
    const source = presets?.find((preset) => preset.id === sourceId);
    if (!source) return;
    setLocalState(copyInferencePresetSettings(localState as InferencePreset, source));
  };

  /**
   * Duplicates the current inference preset and opens the clone for editing.
   *
   * @returns No return value.
   */
  const handleDuplicate = () => {
    if (!localState || isMutating) return;
    let sourceState: Partial<InferencePreset> = localState;
    if (localState.structuredOutput?.enabled) {
      const schema = readSchemaDraft(schemaDraft);
      if (!schema.ok) {
        setSchemaError(schema.error);
        reportSaveError(
          new Error("Fix the JSON schema before duplicating."),
          "Fix the JSON schema before duplicating.",
        );
        return;
      }
      sourceState = {
        ...localState,
        structuredOutput: {
          ...localState.structuredOutput,
          enabled: true,
          schema: schema.schema,
        },
      };
    }
    const newPreset: InferencePreset = {
      ...(sourceState as InferencePreset),
      id: crypto.randomUUID(),
      name: duplicatePresetName(
        sourceState.name ?? "Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      isDefault: false,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("inferencePreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Duplicate failed."),
    });
  };

  /**
   * Deletes the currently selected inference preset when it is mutable.
   *
   * @returns No return value.
   */
  const handleDelete = () => {
    if (!localState.id || localState.isDefault || isMutating) return;
    if (!window.confirm(`Delete preset "${localState.name || "this preset"}"?`)) return;
    const nextId = presets?.find((p) => p.id !== localState.id)?.id;
    deleteMut.mutate(localState.id, {
      onSuccess: () => {
        reportSaveSuccess("Deleted.");
        setRightPanelView("inferencePreset", nextId);
      },
      onError: (error: unknown) => reportSaveError(error, "Delete failed."),
    });
  };

  return (
    <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-96 shadow-xl overflow-hidden shrink-0">
      <PresetEditorHeader
        title="Inference Preset"
        selectAriaLabel="Inference preset"
        closeAriaLabel="Close inference preset editor"
        options={listedPresets}
        labels={listedLabels}
        selectedId={activePreset?.id || ""}
        hasSelection
        isMutating={isMutating}
        hideDelete={Boolean(localState.isDefault)}
        copyFrom={{
          id: "inferenceCopyFrom",
          sources: copySources,
          labels: copyLabels,
          disabled: copySources.length === 0,
          title:
            "Copies sampling, tools, and the other settings onto this preset. Its name and model stay put. Save to keep the change.",
          onCopyFrom: handleCopyFrom,
        }}
        onSelectPreset={(nextId) => requestPresetChange(nextId, false, isEditorDirtyNow())}
        onNew={handleNew}
        onDuplicate={handleDuplicate}
        onDelete={handleDelete}
        onClose={() => requestPresetChange(null, true, isEditorDirtyNow())}
      />

      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        <div className="space-y-2">
          <label htmlFor="inferencePresetName" className="text-sm font-medium">
            Preset Name
          </label>
          <input
            id="inferencePresetName"
            type="text"
            value={localState.name || ""}
            onChange={(e) => updateField("name", e.target.value)}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md disabled:opacity-50"
          />
        </div>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
            Sampling
          </h3>

          <div className="space-y-1">
            <label htmlFor="tempRange" className="text-sm font-medium flex justify-between">
              <span>Temperature</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.temperature ?? 0.8).toFixed(2)}
              </span>
            </label>
            <input
              id="tempRange"
              type="range"
              min="0"
              max="2"
              step="0.05"
              value={localState.temperature ?? 0.8}
              onChange={(e) => updateField("temperature", parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="topPRange" className="text-sm font-medium flex justify-between">
              <span>Top-P</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.topP ?? 0.95).toFixed(2)}
              </span>
            </label>
            <input
              id="topPRange"
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={localState.topP ?? 0.95}
              onChange={(e) => updateField("topP", parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="minPRange" className="text-sm font-medium flex justify-between">
              <span>Min-P</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.minP ?? 0.05).toFixed(2)}
              </span>
            </label>
            <input
              id="minPRange"
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={localState.minP ?? 0.05}
              onChange={(e) => updateField("minP", parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="topKRange" className="text-sm font-medium flex justify-between">
              <span>Top-K</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {localState.topK ?? 40}
              </span>
            </label>
            <input
              id="topKRange"
              type="range"
              min="1"
              max="100"
              step="1"
              value={localState.topK ?? 40}
              onChange={(e) => updateField("topK", parseInt(e.target.value, 10))}
              className="w-full"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="typicalPRange" className="text-sm font-medium flex justify-between">
              <span>Typical-P</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.typicalP ?? 1.0).toFixed(2)}
              </span>
            </label>
            <input
              id="typicalPRange"
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={localState.typicalP ?? 1.0}
              onChange={(e) => updateField("typicalP", parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="topNSigmaInput" className="text-sm font-medium flex justify-between">
              <span>Top-N-Sigma (-1 = off)</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.topNSigma ?? -1) > 0 ? (localState.topNSigma ?? -1).toFixed(2) : "off"}
              </span>
            </label>
            <NumberDraftInput
              id="topNSigmaInput"
              min={INFERENCE_PRESET_BOUNDS.topNSigma.min}
              max={INFERENCE_PRESET_BOUNDS.topNSigma.max}
              value={localState.topNSigma ?? -1}
              onCommit={(value) => updateField("topNSigma", value ?? -1)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md font-mono text-xs"
            />
            <p className="text-xs text-[var(--color-text-muted)] leading-tight">
              Keeps tokens within N standard deviations of the top logit (1.0–1.5 works well at
              higher temperatures; -1 disables).
            </p>
          </div>
        </section>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
            Penalties
          </h3>

          <div className="space-y-1">
            <label
              htmlFor="repeatPenaltyRange"
              className="text-sm font-medium flex justify-between">
              <span>Repeat Penalty</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.repeatPenalty ?? 1.1).toFixed(2)}
              </span>
            </label>
            <input
              id="repeatPenaltyRange"
              type="range"
              min="0.5"
              max="2"
              step="0.05"
              value={localState.repeatPenalty ?? 1.1}
              onChange={(e) => updateField("repeatPenalty", parseFloat(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="space-y-1 mt-2">
            <label htmlFor="repeatLastNInput" className="text-sm font-medium flex justify-between">
              <span>Repeat Last N Tokens</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {localState.repeatLastN ?? 64}
              </span>
            </label>
            <NumberDraftInput
              id="repeatLastNInput"
              integer
              min={-1}
              value={localState.repeatLastN ?? 64}
              onCommit={(value) =>
                updateField("repeatLastN", value ?? localState.repeatLastN ?? 64)
              }
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
            />
          </div>

          <div className="grid grid-cols-2 gap-4 mt-4">
            <div className="space-y-1">
              <label
                htmlFor="presencePenaltyRange"
                className="text-sm font-medium flex justify-between">
                <span>Presence</span>
                <span className="text-[var(--color-text-muted)] font-mono">
                  {(localState.presencePenalty ?? 0).toFixed(1)}
                </span>
              </label>
              <input
                id="presencePenaltyRange"
                type="range"
                min="0"
                max="2"
                step="0.1"
                value={localState.presencePenalty ?? 0}
                onChange={(e) => updateField("presencePenalty", parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
            <div className="space-y-1">
              <label
                htmlFor="frequencyPenaltyRange"
                className="text-sm font-medium flex justify-between">
                <span>Frequency</span>
                <span className="text-[var(--color-text-muted)] font-mono">
                  {(localState.frequencyPenalty ?? 0).toFixed(1)}
                </span>
              </label>
              <input
                id="frequencyPenaltyRange"
                type="range"
                min="0"
                max="2"
                step="0.1"
                value={localState.frequencyPenalty ?? 0}
                onChange={(e) => updateField("frequencyPenalty", parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <div className="pt-2 border-t border-[var(--color-border)] mt-4">
            <h4 className="text-xs font-bold text-[var(--color-text-muted)] mb-2 uppercase">
              DRY Penalty
            </h4>

            <div className="space-y-1">
              <label htmlFor="dryMultiplier" className="text-sm font-medium flex justify-between">
                <span>Multiplier</span>
                <span className="text-[var(--color-text-muted)] font-mono">
                  {(localState.dryMultiplier ?? 0.0).toFixed(1)}
                </span>
              </label>
              <input
                id="dryMultiplier"
                type="range"
                min="0"
                max="2"
                step="0.1"
                value={localState.dryMultiplier ?? 0.0}
                onChange={(e) => updateField("dryMultiplier", parseFloat(e.target.value))}
                className="w-full"
              />
            </div>

            <div className="grid grid-cols-2 gap-4 mt-2">
              <div className="space-y-1">
                <label htmlFor="dryBase" className="text-sm font-medium">
                  Base
                </label>
                <NumberDraftInput
                  id="dryBase"
                  min={INFERENCE_PRESET_BOUNDS.dryBase.min}
                  max={INFERENCE_PRESET_BOUNDS.dryBase.max}
                  value={localState.dryBase ?? 1.75}
                  onCommit={(value) => updateField("dryBase", value ?? localState.dryBase ?? 1.75)}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded text-xs"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="dryAllowedLength" className="text-sm font-medium">
                  Allowed Len
                </label>
                <NumberDraftInput
                  id="dryAllowedLength"
                  integer
                  min={INFERENCE_PRESET_BOUNDS.dryAllowedLength.min}
                  max={INFERENCE_PRESET_BOUNDS.dryAllowedLength.max}
                  value={localState.dryAllowedLength ?? 2}
                  onCommit={(value) => updateField("dryAllowedLength", value ?? 2)}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded text-xs"
                />
              </div>
            </div>

            <div className="space-y-1 mt-2">
              <label htmlFor="dryPenaltyLastN" className="text-sm font-medium">
                Penalty Last N
              </label>
              <NumberDraftInput
                id="dryPenaltyLastN"
                integer
                min={INFERENCE_PRESET_BOUNDS.dryPenaltyLastN.min}
                max={INFERENCE_PRESET_BOUNDS.dryPenaltyLastN.max}
                value={localState.dryPenaltyLastN ?? 64}
                onCommit={(value) => updateField("dryPenaltyLastN", value ?? 64)}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded text-xs"
              />
            </div>

            <div className="space-y-1 mt-2">
              <label htmlFor="drySequenceBreakers" className="text-sm font-medium">
                Sequence Breakers (JSON array)
              </label>
              <ParsedTextDraftInput
                key={localState.id}
                id="drySequenceBreakers"
                committedText={JSON.stringify(
                  localState.drySequenceBreakers ?? ["\n", ":", '"', "*"],
                )}
                parse={parseSequenceBreakers}
                onCommit={(value) => updateField("drySequenceBreakers", value)}
                onValidityChange={setFieldValid}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded text-xs font-mono"
              />
            </div>
          </div>
        </section>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
            Dynamic Sampling
          </h3>

          <div className="space-y-2">
            <label htmlFor="mirostatSelect" className="text-sm font-medium">
              Mirostat Version
            </label>
            <select
              id="mirostatSelect"
              value={localState.mirostat ?? 0}
              onChange={(e) => updateField("mirostat", parseInt(e.target.value, 10) as 0 | 1 | 2)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1.5 rounded">
              <option value={0}>Off</option>
              <option value={1}>Version 1</option>
              <option value={2}>Version 2</option>
            </select>
          </div>

          {(localState.mirostat ?? 0) !== 0 && (
            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-1">
                <label htmlFor="mirostatTau" className="text-sm font-medium">
                  Tau
                </label>
                <NumberDraftInput
                  id="mirostatTau"
                  min={INFERENCE_PRESET_BOUNDS.mirostatTau.min}
                  max={INFERENCE_PRESET_BOUNDS.mirostatTau.max}
                  value={localState.mirostatTau ?? 5.0}
                  onCommit={(value) =>
                    updateField("mirostatTau", value ?? localState.mirostatTau ?? 5.0)
                  }
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="mirostatEta" className="text-sm font-medium">
                  Eta
                </label>
                <NumberDraftInput
                  id="mirostatEta"
                  min={INFERENCE_PRESET_BOUNDS.mirostatEta.min}
                  max={INFERENCE_PRESET_BOUNDS.mirostatEta.max}
                  value={localState.mirostatEta ?? 0.1}
                  onCommit={(value) =>
                    updateField("mirostatEta", value ?? localState.mirostatEta ?? 0.1)
                  }
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
                />
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-1">
              <label htmlFor="dynaTempRange" className="text-sm font-medium">
                DynaTemp Range
              </label>
              <NumberDraftInput
                id="dynaTempRange"
                min={INFERENCE_PRESET_BOUNDS.dynaTempRange.min}
                max={INFERENCE_PRESET_BOUNDS.dynaTempRange.max}
                value={localState.dynaTempRange ?? 0.0}
                onCommit={(value) =>
                  updateField("dynaTempRange", value ?? localState.dynaTempRange ?? 0.0)
                }
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              />
            </div>
            <div className="space-y-1">
              <label htmlFor="dynaTempExp" className="text-sm font-medium">
                Exp
              </label>
              <NumberDraftInput
                id="dynaTempExp"
                min={INFERENCE_PRESET_BOUNDS.dynaTempExponent.min}
                max={INFERENCE_PRESET_BOUNDS.dynaTempExponent.max}
                value={localState.dynaTempExponent ?? 1.0}
                onCommit={(value) =>
                  updateField("dynaTempExponent", value ?? localState.dynaTempExponent ?? 1.0)
                }
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              />
            </div>
          </div>

          <div className="pt-2 border-t border-[var(--color-border)] mt-4">
            <h4 className="text-xs font-bold text-[var(--color-text-muted)] mb-2 uppercase">
              XTC Sampler
            </h4>
            <div className="space-y-1">
              <label htmlFor="xtcProbability" className="text-sm font-medium flex justify-between">
                <span>Probability</span>
                <span className="text-[var(--color-text-muted)] font-mono">
                  {(localState.xtcProbability ?? 0.0).toFixed(2)}
                </span>
              </label>
              <input
                id="xtcProbability"
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={localState.xtcProbability ?? 0.0}
                onChange={(e) => updateField("xtcProbability", parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
            <div className="space-y-1 mt-2">
              <label htmlFor="xtcThreshold" className="text-sm font-medium flex justify-between">
                <span>Threshold</span>
                <span className="text-[var(--color-text-muted)] font-mono">
                  {(localState.xtcThreshold ?? 0.1).toFixed(2)}
                </span>
              </label>
              <input
                id="xtcThreshold"
                type="range"
                min="0"
                max="0.5"
                step="0.01"
                value={localState.xtcThreshold ?? 0.1}
                onChange={(e) => updateField("xtcThreshold", parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <div className="pt-2 border-t border-[var(--color-border)] mt-4 space-y-2">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold text-[var(--color-text-muted)] uppercase">
                Sampler Chain Order
              </h4>
              <button
                type="button"
                onClick={() => updateField("samplers", undefined)}
                disabled={!localState.samplers}
                className="flex items-center gap-1 text-[11px] text-[var(--color-text-muted)] hover:text-[var(--color-accent)] disabled:opacity-40"
                title="Reset to llama-server default sampler order">
                <RotateCcw size={11} /> Reset Default
              </button>
            </div>
            <p className="text-xs text-[var(--color-text-muted)] leading-tight">
              {localState.samplers
                ? "Custom sampler order active (unchecked samplers are skipped)."
                : "Using llama-server default order. Toggle or reorder any stage to customize."}
            </p>
            {(() => {
              const { activeOrder, activeIndexBySampler, orderedDisplay } = samplerChainDisplay;
              const commitOrder = (nextActive: SamplerName[]) => {
                if (nextActive.length === 0) return;
                const matchesDefault =
                  nextActive.length === DEFAULT_SAMPLER_ORDER.length &&
                  nextActive.every((item, idx) => item === DEFAULT_SAMPLER_ORDER[idx]);
                updateField("samplers", matchesDefault ? undefined : nextActive);
              };
              return (
                <div className="space-y-1">
                  {orderedDisplay.map((sampler) => {
                    const activeIdx = activeIndexBySampler.get(sampler) ?? -1;
                    const isEnabled = activeIdx !== -1;
                    return (
                      <div
                        key={sampler}
                        className="flex items-center justify-between gap-2 px-2 py-1 rounded border border-[var(--color-border)] bg-[var(--color-bg)] text-xs">
                        <div className="flex items-center gap-2 flex-1 min-w-0">
                          <input
                            type="checkbox"
                            aria-label={`Toggle sampler stage ${sampler === "temperature" ? "temp" : sampler}`}
                            checked={isEnabled}
                            disabled={isEnabled && activeOrder.length <= 1}
                            onChange={(e) => {
                              if (e.target.checked) {
                                commitOrder([...activeOrder, sampler]);
                              } else {
                                commitOrder(activeOrder.filter((s) => s !== sampler));
                              }
                            }}
                            className="accent-[var(--color-accent)] cursor-pointer"
                          />
                          <span
                            className={`font-mono truncate ${
                              isEnabled ? "" : "opacity-50 line-through"
                            }`}>
                            {sampler}
                          </span>
                        </div>
                        {isEnabled && (
                          <div className="flex items-center gap-0.5 shrink-0">
                            <button
                              type="button"
                              aria-label={`Move stage ${sampler === "temperature" ? "temp" : sampler} up`}
                              title={`Move ${sampler} up`}
                              disabled={activeIdx <= 0}
                              onClick={() => {
                                const next = [...activeOrder];
                                const prev = next[activeIdx - 1];
                                const cur = next[activeIdx];
                                if (!prev || !cur) return;
                                next[activeIdx - 1] = cur;
                                next[activeIdx] = prev;
                                commitOrder(next);
                              }}
                              className="p-0.5 rounded hover:bg-[var(--color-surface-elevated)] disabled:opacity-30">
                              <ArrowUp size={12} />
                            </button>
                            <button
                              type="button"
                              aria-label={`Move stage ${sampler === "temperature" ? "temp" : sampler} down`}
                              title={`Move ${sampler} down`}
                              disabled={activeIdx >= activeOrder.length - 1}
                              onClick={() => {
                                const next = [...activeOrder];
                                const nextItem = next[activeIdx + 1];
                                const cur = next[activeIdx];
                                if (!nextItem || !cur) return;
                                next[activeIdx + 1] = cur;
                                next[activeIdx] = nextItem;
                                commitOrder(next);
                              }}
                              className="p-0.5 rounded hover:bg-[var(--color-surface-elevated)] disabled:opacity-30">
                              <ArrowDown size={12} />
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              );
            })()}
          </div>
        </section>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
            Limits
          </h3>

          <div className="space-y-2">
            <label htmlFor="maxTokensInput" className="text-sm font-medium">
              Max Tokens
            </label>
            <NumberDraftInput
              id="maxTokensInput"
              integer
              min={INFERENCE_PRESET_BOUNDS.maxTokens.min}
              max={INFERENCE_PRESET_BOUNDS.maxTokens.max}
              value={localState.maxTokens ?? -1}
              onCommit={(value) => updateField("maxTokens", value ?? -1)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md outline-none focus:border-[var(--color-accent)]"
            />
          </div>

          <div className="space-y-2 mt-4">
            <label htmlFor="seedInput" className="text-sm font-medium">
              Seed (-1 = random)
            </label>
            <NumberDraftInput
              id="seedInput"
              integer
              min={INFERENCE_PRESET_BOUNDS.seed.min}
              max={INFERENCE_PRESET_BOUNDS.seed.max}
              value={localState.seed ?? -1}
              onCommit={(value) => updateField("seed", value ?? -1)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md outline-none focus:border-[var(--color-accent)]"
            />
          </div>

          <div className="space-y-2 mt-4">
            <label htmlFor="stopStringsInput" className="text-sm font-medium">
              Stop Strings (comma-separated)
            </label>
            <ParsedTextDraftInput
              key={localState.id}
              id="stopStringsInput"
              committedText={formatStopStrings(localState.stopStrings)}
              parse={(raw) => ({ ok: true, value: parseStopStrings(raw) })}
              onCommit={(value) => updateField("stopStrings", value)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md outline-none focus:border-[var(--color-accent)]"
            />
          </div>

          <div className="space-y-2 mt-4">
            <label
              htmlFor="contextOverflowPolicy"
              className="text-sm font-medium text-[var(--color-text-primary)]">
              Context Overflow Policy
            </label>
            <p className="text-xs text-[var(--color-text-muted)] leading-tight mb-2">
              Behavior when generated tokens exceed the context window.
              <strong className="block mt-1">
                Note: Rolling Window requires --context-shift enabled in Model Preset.
              </strong>
            </p>
            <select
              id="contextOverflowPolicy"
              value={localState.contextOverflowPolicy || "TruncateMiddle"}
              onChange={(e) =>
                updateField(
                  "contextOverflowPolicy",
                  e.target.value as InferencePreset["contextOverflowPolicy"],
                )
              }
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-2 text-sm rounded-md outline-none focus:border-[var(--color-accent)]">
              <option value="StopAtLimit">Stop At Limit</option>
              <option value="TruncateMiddle">Truncate Middle</option>
              <option value="RollingWindow">Rolling Window</option>
            </select>
          </div>
        </section>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider flex items-center justify-between">
            <label htmlFor="structuredOutputEnabled">Structured Output</label>
            <input
              id="structuredOutputEnabled"
              type="checkbox"
              checked={!!localState.structuredOutput?.enabled}
              onChange={(e) =>
                updateField("structuredOutput", {
                  ...localState.structuredOutput,
                  enabled: e.target.checked,
                  schema: localState.structuredOutput?.schema || {},
                })
              }
              className="accent-[var(--color-accent)]"
            />
          </h3>

          {localState.structuredOutput?.enabled && (
            <fieldset
              className="border border-[var(--color-border)] rounded-md overflow-hidden"
              onBlur={() => {
                const schema = readSchemaDraft(schemaDraft);
                if (!schema.ok) {
                  setSchemaError(schema.error);
                  return;
                }
                setSchemaError(null);
                updateField("structuredOutput", {
                  enabled: true,
                  schema: schema.schema,
                });
              }}>
              <CodeMirror
                value={schemaDraft}
                extensions={JSON_EDITOR_EXTENSIONS}
                theme={codeMirrorTheme}
                onChange={(val) => {
                  setSchemaDraft(val);
                  if (schemaError) {
                    const parsed = readSchemaDraft(val);
                    setSchemaError(parsed.ok ? null : parsed.error);
                  }
                }}
                className="text-xs h-40"
              />
              {schemaError ? (
                <p className="px-2 py-1 text-xs text-[var(--color-error)]" role="alert">
                  {schemaError}
                </p>
              ) : null}
            </fieldset>
          )}
        </section>

        <section className="space-y-4">
          <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider flex items-center justify-between">
            <label
              htmlFor="thinkingEnabled"
              title="Passes enable_thinking = true/false to the Jinja chat template">
              Thinking / CoT
            </label>
            <input
              id="thinkingEnabled"
              type="checkbox"
              checked={localState.thinkingEnabled ?? true}
              onChange={(e) => updateField("thinkingEnabled", e.target.checked)}
              className="accent-[var(--color-accent)]"
            />
          </h3>
          <p className="text-xs text-[var(--color-text-muted)] mt-2">
            Tag parsing is controlled by the active load preset. This toggle only controls whether
            `enable_thinking` is requested on subsequent generations.
          </p>

          <div className="space-y-1.5 pt-2 border-t border-[var(--color-border)]">
            <label
              htmlFor="reasoningBudgetInput"
              className="text-sm font-medium flex justify-between">
              <span>Thinking Token Budget (-1 = unlimited)</span>
              <span className="text-[var(--color-text-muted)] font-mono">
                {(localState.reasoningBudget ?? -1) < 0 ? "∞" : localState.reasoningBudget}
              </span>
            </label>
            <NumberDraftInput
              id="reasoningBudgetInput"
              integer
              min={INFERENCE_PRESET_BOUNDS.reasoningBudget.min}
              max={INFERENCE_PRESET_BOUNDS.reasoningBudget.max}
              value={localState.reasoningBudget ?? -1}
              onCommit={(value) => updateField("reasoningBudget", value ?? -1)}
              disabled={localState.thinkingEnabled === false}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md font-mono text-xs disabled:opacity-40"
            />
            <div className="flex flex-wrap gap-1 pt-0.5">
              {(
                [
                  [-1, "Unlimited"],
                  [0, "0 (Off)"],
                  [512, "512"],
                  [2048, "2048"],
                  [4096, "4096"],
                ] as const
              ).map(([presetVal, label]) => (
                <button
                  key={presetVal}
                  type="button"
                  disabled={localState.thinkingEnabled === false}
                  onClick={() => updateField("reasoningBudget", presetVal)}
                  className={`px-2 py-0.5 rounded border text-[11px] font-mono transition-colors disabled:opacity-40 ${
                    (localState.reasoningBudget ?? -1) === presetVal
                      ? "bg-[var(--color-accent)] text-white border-[var(--color-accent)]"
                      : "bg-[var(--color-bg)] border-[var(--color-border)] text-[var(--color-text-secondary)] hover:border-[var(--color-accent)]"
                  }`}>
                  {label}
                </button>
              ))}
            </div>
            <p className="text-xs text-[var(--color-text-muted)] leading-tight">
              Caps how many reasoning tokens llama-server lets the model spend before closing the
              thought block and answering (`reasoning_budget_tokens`).
            </p>
          </div>

          {localState.thinkingEnabled !== false && (localState.reasoningBudget ?? -1) > 0 && (
            <div className="space-y-1">
              <label htmlFor="reasoningBudgetMessageInput" className="text-sm font-medium">
                Budget Wrap-Up Message (optional)
              </label>
              <input
                id="reasoningBudgetMessageInput"
                type="text"
                value={localState.reasoningBudgetMessage ?? ""}
                onChange={(e) => updateField("reasoningBudgetMessage", e.target.value || undefined)}
                placeholder="Time to summarize my thoughts and answer."
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md text-xs"
              />
              <p className="text-xs text-[var(--color-text-muted)] leading-tight">
                Optional phrase injected before the closing thought tag when the token budget is
                reached.
              </p>
            </div>
          )}
        </section>

        <section className="space-y-4">
          <h3
            className={`text-xs font-bold uppercase tracking-wider flex items-center justify-between ${
              toolsSupported
                ? "text-[var(--color-text-muted)]"
                : "text-[var(--color-text-muted)] opacity-50"
            }`}>
            <label
              htmlFor="toolsEnabled"
              title={
                toolsSupported
                  ? "Send selected tools on /v1/chat/completions when this preset is used"
                  : "The loaded model's chat template does not describe tools or replay tool_calls"
              }>
              Tools (Function Calling)
            </label>
            <input
              id="toolsEnabled"
              type="checkbox"
              checked={!!localState.toolCallsEnabled}
              disabled={toolsEnableLocked}
              onChange={(e) => updateField("toolCallsEnabled", e.target.checked)}
              className="accent-[var(--color-accent)] disabled:cursor-not-allowed"
            />
          </h3>
          {!toolsSupported && (
            <p className="text-xs text-[var(--color-text-muted)] leading-tight">
              The loaded model's Jinja chat template does not describe tools, so llama-server will
              not show them to the model. Load a tool-capable model, or paste a tool-calling
              template on the load preset.
            </p>
          )}

          {localState.toolCallsEnabled && (
            <div className="space-y-3">
              <p className="text-xs text-[var(--color-text-muted)] leading-tight">
                Tools are TypeScript modules executed by the LlamaForge server. Built-ins ship with
                the app. User tools are loaded from the project tools folder and
                ~/.llamaforge/tools. Each file must default-export an object with name, description,
                parameters, and execute.
              </p>
              {toolsPending && (
                <p className="text-xs text-[var(--color-text-muted)]">Loading tools…</p>
              )}
              {toolsError && (
                <p className="text-xs text-red-400">
                  Could not load the tool catalog. Tools already saved on this preset are still
                  listed below.
                </p>
              )}
              {mergedCatalogTools.map((tool) => {
                const enabled = enabledToolNameSet.has(tool.name);
                const inputId = `tool-${tool.name}`;
                return (
                  <label
                    key={tool.name}
                    htmlFor={inputId}
                    className="flex items-start gap-2 text-sm">
                    <input
                      id={inputId}
                      type="checkbox"
                      checked={enabled}
                      onChange={(e) => toggleTool(tool, e.target.checked)}
                      className="mt-1 accent-[var(--color-accent)]"
                    />
                    <span>
                      <span className="font-medium">{tool.name}</span>
                      <span className="ml-2 text-[10px] uppercase tracking-wider text-[var(--color-text-muted)]">
                        {tool.source === "user"
                          ? "User"
                          : tool.source === "builtin"
                            ? "Built-in"
                            : "Saved"}
                      </span>
                      <span className="block text-xs text-[var(--color-text-muted)]">
                        {tool.description}
                      </span>
                    </span>
                  </label>
                );
              })}
            </div>
          )}
        </section>
      </div>

      <div className="p-4 border-t border-[var(--color-border)] bg-[var(--color-surface-elevated)] flex flex-col gap-2">
        <PresetSaveStatus message={saveMessage} error={saveError} />
        <button
          type="button"
          onClick={handleSave}
          disabled={isMutating}
          className="flex-1 flex items-center justify-center gap-2 bg-[var(--color-accent)] text-white p-2 rounded-lg hover:shadow-md active:scale-95 active:shadow-none transition-all disabled:opacity-50">
          <Save size={16} /> Save Changes
        </button>
      </div>
    </div>
  );
}
