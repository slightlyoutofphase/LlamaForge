/**
 * @packageDocumentation
 * Sidebar panel for editing model load presets (llama-server startup flags).
 * Includes hardware optimization, GGUF path selection, and Jinja template overrides.
 */

import { markdown } from "@codemirror/lang-markdown";
import CodeMirror from "@uiw/react-codemirror";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Plus,
  RefreshCw,
  Save,
  Trash2,
  Zap,
} from "lucide-react";
import type React from "react";
import {
  lazy,
  memo,
  Suspense,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useState,
} from "react";
import {
  clampVideoFps,
  createDefaultLoadConfig,
  DEFAULT_VIDEO_FPS,
  isSpecializedDraftSpecType,
  resolveSpecDraftModelPath,
} from "../../../shared/defaults";
import {
  applyImageTokenBatchFloor,
  DEFAULT_IMAGE_MAX_TOKENS,
  DEFAULT_IMAGE_MIN_TOKENS,
  IMAGE_MAX_TOKEN_OPTIONS,
  minUbatchForImageTokens,
} from "../../../shared/imageTokens";
import {
  buildLlamaServerArgs,
  formatLlamaServerCommand,
  needsPostBootLoraScaleApply,
  resolveEnabledLoraAdapters,
} from "../../../shared/llamaArgs";
import { LOAD_PRESET_BOUNDS } from "../../../shared/presetBounds";
import {
  allocateUniqueName,
  duplicatePresetName,
  presetMenuLabels,
} from "../../../shared/presetNames";
import { copyLoadPresetSettings, presetAppliesToModel } from "../../../shared/presetScope";
import {
  analyzeLoadPresetChatTemplate,
  modelPathsMatch,
} from "../../../shared/templateCapabilities";
import { detectThinkingConfig } from "../../../shared/thinkingTags";
import type {
  LoadPreset,
  LoraAdapterConfig,
  MemoryFitMode,
  ModelEntry,
  ModelLoadConfig,
  SpecializedDraftSpecType,
} from "../../../shared/types";
import {
  useCreateLoadPreset,
  useDeleteLoadPreset,
  useDiscoveredLoras,
  useLoadPresets,
  useSettings,
  useUpdateLoadPreset,
} from "../../queries";
import {
  confirmDiscardUnsaved,
  formatTensorSplit,
  NumberDraftInput,
  ParsedTextDraftInput,
  parseTensorSplit,
  PresetSaveStatus,
} from "../DraftInputs";
import { planModelLoad } from "../../loadRequest";
import { useAppStore } from "../../store";
import { useUiStore } from "../../uiStore";
import { useResolvedTheme } from "../../useResolvedTheme";
import { PresetEditorHeader } from "./PresetEditorHeader";
import { usePresetEditorState } from "./usePresetEditorState";

/** Lazily loaded hardware optimization dialog so it is excluded from initial LoadPresetEditor evaluation. */
const HardwareOptimizationModal = lazy(() =>
  import("./HardwareOptimizationModal").then((mod) => ({
    default: mod.HardwareOptimizationModal,
  })),
);

/** Stable CodeMirror extension list for the Jinja chat template editor. */
const MARKDOWN_EXTENSIONS = [markdown()];

function detectThinkingTagOverride(architecture?: string) {
  return detectThinkingConfig(architecture);
}

/**
 * Returns the directory prefix of a model path, handling both POSIX and Windows separators.
 *
 * @param primaryPath - Absolute or relative model file path.
 * @returns Directory prefix including the trailing separator, or an empty string.
 */
function modelDirectoryPrefix(primaryPath: string): string {
  const slash = Math.max(primaryPath.lastIndexOf("/"), primaryPath.lastIndexOf("\\"));
  return slash >= 0 ? primaryPath.slice(0, slash + 1) : "";
}

/**
 * Returns the filename component of a path, handling both POSIX and Windows separators.
 *
 * @param filePath - Absolute or relative file path.
 * @returns The last path segment.
 */
function fileNameFromPath(filePath: string): string {
  const slash = Math.max(filePath.lastIndexOf("/"), filePath.lastIndexOf("\\"));
  return slash >= 0 ? filePath.slice(slash + 1) : filePath;
}

/**
 * Availability of each speculative decoding mode for the selected primary GGUF.
 */
interface SpeculativeDecodingAvailability {
  /** Whether a simple draft companion was scanned (label hint only; Draft Model stays selectable). */
  draftModel: boolean;
  /** Whether MTP (`draft-mtp`) can be selected. */
  mtp: boolean;
  /** Whether DFlash (`draft-dflash`) can be selected. */
  dflash: boolean;
  /** Whether DSpark (`draft-dspark`) can be selected. */
  dspark: boolean;
  /** Whether Eagle3 (`draft-eagle3`) can be selected. */
  eagle3: boolean;
  /** Absolute path of the scanned sidecar, if any. */
  detectedDraftPath: string;
  /** `--spec-type` required by the scanned sidecar, if known. */
  detectedSpecType: ModelEntry["draftSpecType"];
}

/**
 * UI copy for specialized sidecar modes that cannot be loaded as Draft Model.
 */
const SPECIALIZED_SPEC_MODE_COPY: Record<
  SpecializedDraftSpecType,
  { label: string; warning: string; companionKind: string }
> = {
  "draft-mtp": {
    label: "MTP",
    warning:
      "The auto-detected companion is a Gemma MTP assistant and must be loaded with MTP, not Draft Model.",
    companionKind: "MTP assistant",
  },
  "draft-dflash": {
    label: "DFlash",
    warning:
      "The auto-detected companion is a DFlash and must be loaded with DFlash, not Draft Model.",
    companionKind: "DFlash companion",
  },
  "draft-dspark": {
    label: "DSpark",
    warning:
      "The auto-detected companion is a DSpark and must be loaded with DSpark, not Draft Model.",
    companionKind: "DSpark companion",
  },
  "draft-eagle3": {
    label: "Eagle3",
    warning:
      "The auto-detected companion is an Eagle3 and must be loaded with Eagle3, not Draft Model.",
    companionKind: "Eagle3 companion",
  },
};

/**
 * Computes which speculative decoding modes are available for a given model.
 *
 * Draft companions are omitted from the scanned catalog (like mmproj files).
 * Specialized companions (`gemma4-assistant`, DFlash, DSpark, Eagle3) require
 * their matching `--spec-type`, not `draft-simple`.
 *
 * @param model - The primary model entry (may be undefined).
 * @param allModels - Full list of scanned models.
 * @returns Flags indicating which speculative modes the companion supports.
 */
function getSpeculativeDecodingAvailability(
  model: ModelEntry | undefined,
  allModels: ModelEntry[],
): SpeculativeDecodingAvailability {
  if (!model) {
    return {
      draftModel: false,
      mtp: false,
      dflash: false,
      dspark: false,
      eagle3: false,
      detectedDraftPath: "",
      detectedSpecType: undefined,
    };
  }
  const detectedDraftPath = model.draftModelPath?.trim() ?? "";
  const detectedSpecType = model.draftSpecType;
  const hasAttachedCompanion = Boolean(detectedDraftPath);
  const modelDir = modelDirectoryPrefix(model.primaryPath);
  const siblingDraft =
    modelDir.length > 0 &&
    allModels.some(
      (entry) =>
        entry.metadata?.isDraftModel &&
        entry.primaryPath !== model.primaryPath &&
        entry.primaryPath.startsWith(modelDir),
    );
  const hasAttachedSpecialized =
    hasAttachedCompanion && isSpecializedDraftSpecType(detectedSpecType);
  const hasMtpInName = model.modelName?.toLowerCase().includes("mtp") ?? false;
  const hasSimpleDraft =
    (hasAttachedCompanion && detectedSpecType === "draft-simple") ||
    (hasAttachedCompanion && !detectedSpecType) ||
    siblingDraft;
  return {
    draftModel: hasSimpleDraft && !hasAttachedSpecialized,
    mtp: (detectedSpecType === "draft-mtp" && hasAttachedCompanion) || hasMtpInName,
    dflash: detectedSpecType === "draft-dflash" && hasAttachedCompanion,
    dspark: detectedSpecType === "draft-dspark" && hasAttachedCompanion,
    eagle3: detectedSpecType === "draft-eagle3" && hasAttachedCompanion,
    detectedDraftPath,
    detectedSpecType,
  };
}

/**
 * Returns whether the selected speculative mode is valid for the scanned companion.
 *
 * Off and Draft Model are always selectable. Specialized modes require a matching sidecar.
 *
 * @param specType - Currently selected `--spec-type`.
 * @param availability - Companion detection flags for the primary model.
 * @returns `true` when the mode may remain selected.
 */
function isSpecModeAvailable(
  specType: ModelLoadConfig["specType"],
  availability: SpeculativeDecodingAvailability,
): boolean {
  switch (specType) {
    case "draft-mtp":
      return availability.mtp;
    case "draft-dflash":
      return availability.dflash;
    case "draft-dspark":
      return availability.dspark;
    case "draft-eagle3":
      return availability.eagle3;
    default:
      return true;
  }
}

/**
 * Renders a collapsible section used to group preset editor controls.
 *
 * When `renderBody` is supplied, the section body is evaluated and mounted lazily
 * only while expanded, keeping heavy collapsed sections free of render/DOM cost.
 * When `children` is supplied instead, the body stays mounted (hidden via CSS) so
 * validation or background DOM queries remain intact across collapse toggles.
 *
 * @param props - Accordion props including title, content or lazy renderer, and default open state.
 * @returns The rendered accordion section.
 */
function Accordion({
  title,
  children,
  renderBody,
  defaultOpen = false,
}: {
  title: string;
  children?: React.ReactNode;
  renderBody?: () => React.ReactNode;
  defaultOpen?: boolean;
}) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  return (
    <div className="border border-[var(--color-border)] rounded-md overflow-hidden bg-[var(--color-bg)]">
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setIsOpen(!isOpen)}
        className="w-full flex items-center justify-between p-2 text-sm font-semibold bg-[var(--color-surface-elevated)] hover:bg-[var(--color-border)]">
        {title}
        {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
      </button>
      {renderBody ? (
        isOpen ? (
          <div className="p-3 space-y-3">{renderBody()}</div>
        ) : null
      ) : (
        <div className={isOpen ? "p-3 space-y-3" : "hidden"} hidden={!isOpen}>
          {children}
        </div>
      )}
    </div>
  );
}

/**
 * Isolated Save & Reload button leaf subscribed to `isGenerating` and
 * `isWaitingForToolApproval` so streaming status flips never re-render the
 * entire {@link LoadPresetEditor}.
 *
 * @param props - Disabled state, reloading flag, and click callback.
 * @returns The Save & Reload action button.
 */
const SaveAndReloadButton = memo(function SaveAndReloadButton({
  disabled,
  isReloading,
  onClick,
}: {
  disabled: boolean;
  isReloading: boolean;
  onClick: () => void;
}) {
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled || isGenerating || isWaitingForToolApproval}
      title="Save preset changes and reload the active model immediately"
      className="shrink-0 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-[var(--color-accent)] text-[var(--color-accent)] hover:bg-[var(--color-accent)]/10 transition-colors font-medium text-xs disabled:opacity-50">
      <RefreshCw size={14} className={isReloading ? "animate-spin" : ""} />
      {isReloading ? "Reloading…" : "Save & Reload"}
    </button>
  );
});

/**
 * Normalizes a filesystem path into a comparison key matching `modelPathsMatch`.
 *
 * @param filePath - Raw model or adapter path.
 * @returns Lowercased slash-normalized trimmed key.
 */
function normalizedPathKey(filePath: string): string {
  return filePath.trim().replace(/\\/g, "/").toLowerCase();
}

/**
 * Component for managing and editing model load presets.
 * Organized into accordion sections for Core, Batching, Memory, KV Cache, and RoPE.
 *
 * @returns React functional component.
 */
export function LoadPresetEditor() {
  const codeMirrorTheme = useResolvedTheme();
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const activePresetId = useUiStore((s) => s.activePresetId);
  const models = useAppStore((s) => s.models);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const loadedConfig = useAppStore((s) => s.loadedConfig);
  const serverStatus = useAppStore((s) => s.serverStatus);
  const { data: presets } = useLoadPresets();
  const { data: discoveredLoras = [] } = useDiscoveredLoras();
  const { data: appLogLevel } = useSettings((s) => s.logLevel);
  const createMut = useCreateLoadPreset();
  const updateMut = useUpdateLoadPreset();
  const deleteMut = useDeleteLoadPreset();

  const activePreset = presets?.find((p) => p.id === activePresetId) || presets?.[0];
  const listedPresets = useMemo(
    () =>
      (presets ?? []).filter((preset) => {
        if (preset.id === activePreset?.id) return true;
        if (!loadedModel?.primaryPath) return true;
        return presetAppliesToModel(preset.modelPath, loadedModel.primaryPath);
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

  const [showOptimization, setShowOptimization] = useState(false);
  const [fieldValid, setFieldValid] = useState(true);
  const [isReloading, setIsReloading] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);
  const [lastManualGpuLayers, setLastManualGpuLayers] = useState<{
    presetId: string;
    value: number;
  } | null>(null);

  const normalizeSpecModeForModels = useCallback(
    (preset: LoadPreset): LoadPreset => {
      if (preset.isReadonly || models.length === 0) return preset;
      const matching = models.find(
        (m) => m.primaryPath === preset.config.modelPath || m.primaryPath === preset.modelPath,
      );
      if (matching === undefined) return preset;
      const availability = getSpeculativeDecodingAvailability(matching, models);
      const currentType = preset.config.specType ?? "off";
      if (isSpecModeAvailable(currentType, availability)) return preset;
      return {
        ...preset,
        config: { ...preset.config, specType: "off" },
      };
    },
    [models],
  );

  const {
    localState,
    setLocalState,
    saveMessage,
    saveError,
    isDirtyNow,
    requestPresetChange,
    validateAndAllocateName,
    recordPendingSave,
    reportSaveSuccess,
    reportSaveError,
  } = usePresetEditorState<LoadPreset>({
    activePreset,
    presets,
    panelView: "loadPreset",
    normalizeBaseline: normalizeSpecModeForModels,
    extraDirty: !fieldValid,
  });

  const matchingModel = useMemo(
    () =>
      models.find(
        (m) =>
          m.primaryPath === localState?.modelPath ||
          m.primaryPath === localState?.config?.modelPath,
      ),
    [localState?.config?.modelPath, localState?.modelPath, models],
  );

  const specAvailability = useMemo(
    () => getSpeculativeDecodingAvailability(matchingModel, models),
    [matchingModel, models],
  );

  const currentSpecType = localState?.config?.specType;
  useEffect(() => {
    if (!localState?.config || localState.isReadonly || models.length === 0 || !matchingModel) {
      return;
    }
    const currentType = currentSpecType ?? "off";
    if (isSpecModeAvailable(currentType, specAvailability)) return;
    setLocalState((prev) =>
      prev?.config ? { ...prev, config: { ...prev.config, specType: "off" } } : prev,
    );
  }, [
    currentSpecType,
    localState?.config,
    localState?.isReadonly,
    matchingModel,
    models.length,
    setLocalState,
    specAvailability,
  ]);

  const deferredChatTemplateOverride = useDeferredValue(localState?.chatTemplateOverride);
  const templateCapabilities = useMemo(
    () =>
      analyzeLoadPresetChatTemplate(
        deferredChatTemplateOverride,
        matchingModel?.metadata?.chatTemplate,
      ),
    [deferredChatTemplateOverride, matchingModel?.metadata?.chatTemplate],
  );

  const discoveredLoraByPath = useMemo(() => {
    const byPath = new Map<string, (typeof discoveredLoras)[number]>();
    for (const item of discoveredLoras) {
      byPath.set(normalizedPathKey(item.path), item);
    }
    return byPath;
  }, [discoveredLoras]);

  const modelArchLower = matchingModel?.metadata?.architecture?.toLowerCase();
  const configuredLoraAdapters = localState?.config?.loraAdapters;
  const availableDetectedLoras = useMemo(() => {
    const attachedKeys = new Set<string>();
    for (const existing of configuredLoraAdapters ?? []) {
      const key = normalizedPathKey(existing.path);
      if (key) attachedKeys.add(key);
    }
    return discoveredLoras
      .filter((candidate) => !attachedKeys.has(normalizedPathKey(candidate.path)))
      .slice()
      .sort((a, b) => {
        const aMatch =
          Boolean(modelArchLower) &&
          modelArchLower !== "unknown" &&
          a.architecture.toLowerCase() === modelArchLower;
        const bMatch =
          Boolean(modelArchLower) &&
          modelArchLower !== "unknown" &&
          b.architecture.toLowerCase() === modelArchLower;
        if (aMatch !== bMatch) return aMatch ? -1 : 1;
        return a.name.localeCompare(b.name);
      });
  }, [configuredLoraAdapters, discoveredLoras, modelArchLower]);

  const isMutating = createMut.isPending || updateMut.isPending || deleteMut.isPending;
  const listedLabels = useMemo(() => presetMenuLabels(listedPresets), [listedPresets]);
  const copyLabels = useMemo(() => presetMenuLabels(copySources), [copySources]);
  const handleCloseOptimization = useCallback(() => setShowOptimization(false), []);

  /**
   * Creates a new load preset seeded with baseline llama-server defaults.
   *
   * @returns No return value.
   */
  const handleNew = () => {
    if (isMutating || !confirmDiscardUnsaved(isDirtyNow())) return;
    const newPreset: LoadPreset = {
      id: crypto.randomUUID(),
      name: allocateUniqueName(
        "New Load Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      modelPath: "",
      isDefault: false,
      isReadonly: false,
      config: createDefaultLoadConfig(""),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("loadPreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Create failed."),
    });
  };

  if (!localState?.config) {
    return (
      <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-[400px] shadow-xl overflow-hidden shrink-0">
        <PresetEditorHeader
          title="Load Preset"
          selectAriaLabel="Load preset"
          closeAriaLabel="Close load preset editor"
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
          <p>No load presets available.</p>
          <button
            type="button"
            onClick={handleNew}
            disabled={isMutating}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-[var(--color-accent)] text-white text-xs font-semibold hover:opacity-90 disabled:opacity-50">
            <Plus size={14} /> Create New Load Preset
          </button>
          <PresetSaveStatus message={saveMessage} error={saveError} />
        </div>
      </div>
    );
  }

  const defaultTemplate = matchingModel?.metadata?.chatTemplate || "";
  const displayTemplate = localState.chatTemplateOverride ?? defaultTemplate;

  /**
   * Updates a top-level load preset field within local editor state.
   *
   * @param k - Field name to update.
   * @param v - New field value.
   * @returns No return value.
   */
  const updatePresetField = <K extends keyof LoadPreset>(k: K, v: LoadPreset[K]) => {
    setLocalState((prev) => (prev ? { ...prev, [k]: v } : null));
  };

  /**
   * Updates a nested load configuration field within local editor state.
   *
   * @param k - Load config field name to update.
   * @param v - New load config value.
   * @returns No return value.
   */
  const updateConfigField = <K extends keyof ModelLoadConfig>(k: K, v: ModelLoadConfig[K]) => {
    setLocalState((prev) =>
      prev ? { ...prev, config: { ...(prev.config as ModelLoadConfig), [k]: v } } : null,
    );
  };

  /**
   * Applies the optimizer's suggested configuration values to the current preset,
   * clearing any stale optional fields returned in `clearFields`.
   *
   * @param optimizedConfig - Partial load configuration returned by the hardware optimizer.
   * @param clearFields - Optional stale fields to reset back to unset/llama-server defaults.
   * @returns No return value.
   */
  const handleApplyOptimization = (
    optimizedConfig: Partial<ModelLoadConfig>,
    clearFields?: ReadonlyArray<keyof ModelLoadConfig>,
  ) => {
    setLocalState((prev) => {
      if (!prev?.config) return prev;
      const merged = { ...prev.config, ...optimizedConfig } as ModelLoadConfig;
      if (clearFields) {
        const mutable = merged as unknown as Record<string, unknown>;
        for (const key of clearFields) {
          delete mutable[key];
        }
      }
      if (merged.cpuMoe && (merged.nCpuMoe ?? 0) > 0) {
        merged.nCpuMoe = 0;
      }
      const hasVisionProjector = Boolean(
        merged.mmProjPath?.trim() ||
        matchingModel?.mmProjPath ||
        matchingModel?.metadata?.hasVisionEncoder,
      );
      const floored = applyImageTokenBatchFloor(
        merged.batchSize,
        merged.microBatchSize,
        hasVisionProjector && merged.loadMmproj !== false ? merged.imageMaxTokens : undefined,
        matchingModel?.metadata?.architecture,
      );
      return {
        ...prev,
        config: {
          ...merged,
          ...floored,
        },
      };
    });
    setShowOptimization(false);
  };

  /**
   * Validates and normalizes the current load-preset draft before persisting.
   *
   * @returns Normalized preset ready for persistence, or `null` when validation fails.
   */
  const preparePresetForSave = (): LoadPreset | null => {
    if (!localState.id) return null;
    if (!fieldValid) {
      reportSaveError(
        new Error("Fix the highlighted field before saving."),
        "Fix the highlighted field before saving.",
      );
      return null;
    }
    const specNMin = localState.config?.specDraftNMin ?? 0;
    const specNMax = localState.config?.specDraftNMax ?? 8;
    if (specNMin > specNMax) {
      reportSaveError(
        new Error("Min draft tokens cannot exceed max draft tokens."),
        "Min draft tokens cannot exceed max draft tokens.",
      );
      return null;
    }
    const validated = validateAndAllocateName(localState.name, localState.id);
    if (!validated.ok) {
      reportSaveError(new Error(validated.error), validated.error);
      return null;
    }
    const rawLoras = localState.config?.loraAdapters;
    let cleanedLoras: LoraAdapterConfig[] | undefined = rawLoras;
    if (Array.isArray(rawLoras)) {
      cleanedLoras = [];
      for (const adapter of rawLoras) {
        const trimmedPath = adapter.path.trim();
        if (!trimmedPath) {
          reportSaveError(
            new Error(
              "LoRA adapter path cannot be empty. Remove unused adapter rows before saving.",
            ),
            "LoRA adapter path cannot be empty. Remove unused adapter rows before saving.",
          );
          return null;
        }
        if (trimmedPath.includes(",")) {
          reportSaveError(
            new Error(
              'LoRA adapter path cannot contain commas (",") because llama-server separates adapters by comma.',
            ),
            'LoRA adapter path cannot contain commas (",") because llama-server separates adapters by comma.',
          );
          return null;
        }
        if (cleanedLoras.some((existing) => modelPathsMatch(existing.path, trimmedPath))) {
          reportSaveError(
            new Error("Duplicate LoRA adapter paths are not allowed."),
            "Duplicate LoRA adapter paths are not allowed.",
          );
          return null;
        }
        cleanedLoras.push({
          path: trimmedPath,
          scale: Number.isFinite(adapter.scale) ? adapter.scale : 1,
          enabled: adapter.enabled ?? true,
        });
      }
    }
    const liveTemplateCapabilities = analyzeLoadPresetChatTemplate(
      localState.chatTemplateOverride,
      matchingModel?.metadata?.chatTemplate,
    );
    const preserveThinking = liveTemplateCapabilities?.hasPreserveThinking
      ? (localState.preserveThinking ?? liveTemplateCapabilities.preserveThinkingDefault ?? false)
      : false;
    const baseConfig =
      localState.config?.cpuMoe && (localState.config.nCpuMoe ?? 0) > 0
        ? { ...localState.config, nCpuMoe: 0 }
        : localState.config;
    const normalizedConfig =
      baseConfig && cleanedLoras !== undefined
        ? { ...baseConfig, loraAdapters: cleanedLoras }
        : baseConfig;
    return {
      ...(localState as LoadPreset),
      name: validated.name,
      preserveThinking,
      ...(normalizedConfig ? { config: normalizedConfig } : {}),
    };
  };

  const buildLoadSavePayload = (next: LoadPreset) => {
    const rawConfig = next.config as unknown as Record<string, unknown>;
    return {
      ...next,
      chatTemplateOverride: next.chatTemplateOverride ?? null,
      config: {
        ...rawConfig,
        fitTargetMib: next.config.fitTargetMib ?? null,
        cacheRamMib: next.config.cacheRamMib ?? null,
        mainGpu: next.config.mainGpu ?? null,
        logLevel: next.config.logLevel ?? null,
        tensorSplit:
          next.config.tensorSplit && next.config.tensorSplit.length > 0
            ? next.config.tensorSplit
            : null,
      } as unknown as ModelLoadConfig,
    };
  };

  /**
   * Persists the currently edited load preset.
   *
   * @returns No return value.
   */
  const handleSave = () => {
    if (!localState.id || isMutating || isReloading) return;
    const next = preparePresetForSave();
    if (!next) return;
    recordPendingSave(next);
    updateMut.mutate(
      {
        id: next.id,
        updates: buildLoadSavePayload(next),
      },
      {
        onSuccess: () => reportSaveSuccess("Saved."),
        onError: (error: unknown) => reportSaveError(error, "Save failed."),
      },
    );
  };

  /**
   * Saves the preset and immediately reloads the currently active model with the new flags.
   *
   * @returns A promise resolving once save and reload finish.
   */
  const handleSaveAndReload = async () => {
    const { isGenerating: currentlyGenerating, isWaitingForToolApproval: awaitingApproval } =
      useAppStore.getState();
    if (
      !localState.id ||
      !loadedModel ||
      isReadonly ||
      isMutating ||
      isReloading ||
      currentlyGenerating ||
      awaitingApproval
    ) {
      return;
    }
    const next = preparePresetForSave();
    if (!next) return;
    setIsReloading(true);
    try {
      recordPendingSave(next);
      await updateMut.mutateAsync({
        id: next.id,
        updates: buildLoadSavePayload(next),
      });
      const { messages, currentChatMediaSummary, loadModel } = useAppStore.getState();
      const plan = planModelLoad(loadedModel, next, messages, currentChatMediaSummary);
      if (plan.kind === "guard") {
        reportSaveError(
          new Error(
            "Saved, but the active chat contains vision/audio attachments incompatible with this preset. Start a new chat before reloading.",
          ),
          "Saved, but the active chat contains vision/audio attachments incompatible with this preset. Start a new chat before reloading.",
        );
        return;
      }
      reportSaveSuccess("Saved. Reloading model...");
      const ok = await loadModel(plan.request);
      if (ok) {
        reportSaveSuccess("Saved and reloaded.");
      }
    } catch (error: unknown) {
      reportSaveError(error, "Save & Reload failed.");
    } finally {
      setIsReloading(false);
    }
  };

  /**
   * Copies another preset's load settings onto this one, keeping this preset's model paths.
   *
   * @param sourceId - Preset to copy settings from.
   * @returns No return value.
   */
  const handleCopyFrom = (sourceId: string) => {
    if (!localState?.id || !localState.config || localState.isReadonly) return;
    const source = presets?.find((preset) => preset.id === sourceId);
    if (!source) return;
    setLocalState(copyLoadPresetSettings(localState as LoadPreset, source));
  };

  /**
   * Duplicates the current load preset and opens the clone for editing.
   *
   * @returns No return value.
   */
  const handleDuplicate = () => {
    if (!localState || isMutating) return;
    const newPreset: LoadPreset = {
      ...(localState as LoadPreset),
      id: crypto.randomUUID(),
      name: duplicatePresetName(
        localState.name ?? "Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      isDefault: false,
      isReadonly: false,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("loadPreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Duplicate failed."),
    });
  };

  /**
   * Deletes the currently selected mutable load preset.
   *
   * @returns No return value.
   */
  const handleDelete = () => {
    if (!localState.id || localState.isReadonly || isMutating) return;
    if (!window.confirm(`Delete preset "${localState.name || "this preset"}"?`)) return;
    const nextId = presets?.find((p) => p.id !== localState.id)?.id;
    deleteMut.mutate(localState.id, {
      onSuccess: () => {
        reportSaveSuccess("Deleted.");
        setRightPanelView("loadPreset", nextId);
      },
      onError: (error: unknown) => reportSaveError(error, "Delete failed."),
    });
  };

  const config = localState.config;
  const isReadonly = localState.isReadonly;

  return (
    <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-[400px] shadow-xl overflow-hidden shrink-0">
      <PresetEditorHeader
        title="Load Preset"
        selectAriaLabel="Load preset"
        closeAriaLabel="Close load preset editor"
        options={listedPresets}
        labels={listedLabels}
        selectedId={activePreset?.id || ""}
        hasSelection
        isMutating={isMutating}
        hideDelete={Boolean(isReadonly)}
        copyFrom={{
          id: "loadCopyFrom",
          sources: copySources,
          labels: copyLabels,
          disabled: Boolean(isReadonly) || copySources.length === 0,
          title:
            "Copies load settings onto this preset. Its name, primary GGUF, mmproj, and draft model path stay put. Save to keep the change.",
          onCopyFrom: handleCopyFrom,
        }}
        onSelectPreset={(nextId) => requestPresetChange(nextId)}
        onNew={handleNew}
        onDuplicate={handleDuplicate}
        onDelete={handleDelete}
        onClose={() => requestPresetChange(null)}
      />

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        <div className="space-y-2">
          <label htmlFor="loadPresetName" className="text-sm font-medium">
            Preset Name
          </label>
          <input
            id="loadPresetName"
            type="text"
            value={localState.name || ""}
            onChange={(e) => updatePresetField("name", e.target.value)}
            disabled={isReadonly}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md disabled:opacity-50 text-sm"
          />
        </div>

        <div className="space-y-2">
          <label
            htmlFor="modelPath"
            className="text-sm font-medium"
            title="Path to the primary GGUF model file">
            Primary Model Path (GGUF)
          </label>
          <input
            id="modelPath"
            type="text"
            value={config.modelPath || ""}
            onChange={(e) => {
              updateConfigField("modelPath", e.target.value);
              updatePresetField("modelPath", e.target.value);
            }}
            disabled={isReadonly}
            className="w-full font-mono bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md disabled:opacity-50 text-xs"
          />
        </div>

        <div className="space-y-2">
          <label htmlFor="mmProjPath" className="text-sm font-medium">
            MMProj Path (Optional Vision)
          </label>
          <input
            id="mmProjPath"
            type="text"
            value={config.mmProjPath || ""}
            onChange={(e) => updateConfigField("mmProjPath", e.target.value)}
            disabled={isReadonly}
            placeholder="Auto-detected if blank"
            className="w-full font-mono bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md disabled:opacity-50 text-xs"
          />
        </div>

        <button
          type="button"
          onClick={() => setShowOptimization(true)}
          title={
            !config.modelPath?.trim()
              ? "Enter a primary GGUF model path before optimizing"
              : undefined
          }
          className="w-full flex items-center justify-center gap-2 p-2 border border-[var(--color-accent)] text-[var(--color-accent)] rounded-lg hover:bg-[var(--color-surface-elevated)] transition-all text-sm font-medium disabled:opacity-50"
          disabled={isReadonly || !config.modelPath?.trim()}>
          <Zap size={16} /> Optimize for my hardware
        </button>

        {showOptimization && (
          <Suspense fallback={null}>
            <HardwareOptimizationModal
              modelPath={config.modelPath}
              currentConfig={config}
              hasMmproj={Boolean(config.mmProjPath?.trim() || matchingModel?.mmProjPath)}
              nativeContextLength={matchingModel?.metadata?.contextLength}
              onClose={handleCloseOptimization}
              onApply={handleApplyOptimization}
            />
          </Suspense>
        )}

        <Accordion title="Core Limits" defaultOpen>
          {(() => {
            const rawGpuLayers = config.gpuLayers ?? "auto";
            const gpuLayersMode: "auto" | "all" | "manual" =
              rawGpuLayers === "auto"
                ? "auto"
                : rawGpuLayers === "all" || rawGpuLayers < 0
                  ? "all"
                  : "manual";
            const activePresetIdKey = localState.id ?? "";
            const rememberedManualGpuLayers =
              lastManualGpuLayers?.presetId === activePresetIdKey ? lastManualGpuLayers.value : 0;
            const numericGpuLayers =
              typeof rawGpuLayers === "number"
                ? rawGpuLayers
                : rawGpuLayers === "all"
                  ? -1
                  : rememberedManualGpuLayers;
            const gpuLayersBadge =
              gpuLayersMode === "auto"
                ? "auto"
                : gpuLayersMode === "all"
                  ? "all"
                  : String(numericGpuLayers);
            const modelBlockCount = matchingModel?.metadata?.blockCount;
            const hasManualMoeOverride = Boolean(config.cpuMoe) || (config.nCpuMoe ?? 0) > 0;
            const selectGpuLayersMode = (mode: "auto" | "all" | "manual") => {
              if (typeof rawGpuLayers === "number" && rawGpuLayers >= 0) {
                setLastManualGpuLayers({ presetId: activePresetIdKey, value: rawGpuLayers });
              }
              if (mode === "auto") {
                updateConfigField("gpuLayers", "auto");
              } else if (mode === "all") {
                updateConfigField("gpuLayers", -1);
              } else {
                const nextManual =
                  typeof rawGpuLayers === "number" && rawGpuLayers >= 0
                    ? rawGpuLayers
                    : rememberedManualGpuLayers;
                updateConfigField("gpuLayers", nextManual);
              }
            };
            return (
              <div className="space-y-2">
                <label htmlFor="gpuLayers" className="text-xs font-medium flex justify-between">
                  <span>GPU Layers (--n-gpu-layers)</span>
                  <span className="text-[var(--color-text-muted)] font-mono">{gpuLayersBadge}</span>
                </label>
                <fieldset
                  aria-label="Offload mode"
                  className="grid grid-cols-3 gap-1 text-xs border-0 p-0 m-0 min-w-0">
                  {(
                    [
                      ["auto", "Auto"],
                      ["all", "All"],
                      ["manual", "Manual"],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      id={gpuLayersMode === "auto" && mode === "auto" ? "gpuLayers" : undefined}
                      type="button"
                      aria-pressed={gpuLayersMode === mode}
                      disabled={isReadonly}
                      onClick={() => selectGpuLayersMode(mode)}
                      className={`px-2 py-1 rounded border font-medium transition-colors disabled:opacity-50 ${
                        gpuLayersMode === mode
                          ? "bg-[var(--color-accent)] text-white border-[var(--color-accent)]"
                          : "bg-[var(--color-bg)] border-[var(--color-border)] text-[var(--color-text-secondary)] hover:border-[var(--color-accent)]"
                      }`}>
                      {label}
                    </button>
                  ))}
                </fieldset>
                {gpuLayersMode === "auto" ? (
                  <p className="text-[11px] text-[var(--color-text-muted)]">
                    Delegates layer and MoE expert placement to llama-server&apos;s `--fit` solver.
                  </p>
                ) : (
                  <div className="flex items-center gap-2">
                    <input
                      aria-label="Offload layers slider"
                      type="range"
                      min={LOAD_PRESET_BOUNDS.gpuLayers.min}
                      max={Math.max(128, modelBlockCount ?? 0, numericGpuLayers)}
                      step="1"
                      value={numericGpuLayers}
                      onChange={(e) => {
                        const parsed = parseInt(e.target.value, 10);
                        if (parsed >= 0) {
                          setLastManualGpuLayers({ presetId: activePresetIdKey, value: parsed });
                        }
                        updateConfigField("gpuLayers", parsed);
                      }}
                      disabled={isReadonly}
                      className="flex-1"
                    />
                    <NumberDraftInput
                      id="gpuLayers"
                      integer
                      min={LOAD_PRESET_BOUNDS.gpuLayers.min}
                      max={LOAD_PRESET_BOUNDS.gpuLayers.max}
                      value={numericGpuLayers}
                      onCommit={(value) => {
                        const next = value ?? -1;
                        if (next >= 0) {
                          setLastManualGpuLayers({ presetId: activePresetIdKey, value: next });
                        }
                        updateConfigField("gpuLayers", next);
                      }}
                      disabled={isReadonly}
                      className="w-20 bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-xs text-right"
                    />
                  </div>
                )}
                {gpuLayersMode === "auto" && config.fit === "off" && (
                  <p className="text-[11px] text-amber-400">
                    Memory Auto-Fit (`--fit`) is off. Enable `--fit on` so llama-server can compute
                    automatic layer and MoE placement.
                  </p>
                )}
                {gpuLayersMode === "auto" && hasManualMoeOverride && (
                  <p className="text-[11px] text-amber-400">
                    Manual MoE overrides (`--cpu-moe` / `--n-cpu-moe`) disable llama-server&apos;s
                    `--fit` solver. Switch GPU Layers to All (`-1`) so attention and shared dense
                    layers stay on GPU.
                  </p>
                )}
              </div>
            );
          })()}
          <div className="space-y-1">
            <label htmlFor="memoryFit" className="text-xs font-medium flex justify-between">
              <span>Memory Auto-Fit (--fit)</span>
            </label>
            <select
              id="memoryFit"
              value={config.fit ?? "on"}
              onChange={(e) => updateConfigField("fit", e.target.value as MemoryFitMode)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm">
              <option value="on">on (default)</option>
              <option value="off">off</option>
            </select>
            <p className="text-[11px] text-[var(--color-text-muted)]">
              When on, llama-server adjusts unset offload parameters to fit free VRAM. Turn off to
              enforce exact manual GPU layers and MoE overrides without auto-fitting.
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="fitTargetMib" className="text-xs font-medium flex justify-between">
              <span>Auto-Fit VRAM Margin MiB (--fit-target)</span>
            </label>
            <NumberDraftInput
              id="fitTargetMib"
              integer
              allowEmpty
              min={LOAD_PRESET_BOUNDS.fitTargetMib.min}
              max={LOAD_PRESET_BOUNDS.fitTargetMib.max}
              value={config.fitTargetMib}
              onCommit={(value) => updateConfigField("fitTargetMib", value)}
              disabled={isReadonly || config.fit === "off"}
              placeholder="Default (1024)"
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm disabled:opacity-50"
            />
            <p className="text-[11px] text-[var(--color-text-muted)]">
              Free VRAM safety margin left idle per GPU after weights, KV cache, and compute buffers
              (default 1024 MiB). Lowering to 512 MiB on 6–8 GiB GPUs lets `--n-gpu-layers auto`
              keep more layers in VRAM; avoid going below 512 MiB on Windows display GPUs to prevent
              WDDM Shared GPU Memory spill.
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="nCpuFfn" className="text-xs font-medium flex justify-between">
              <span>Dense CPU FFN Layers (--n-cpu-ffn, 0 = off)</span>
            </label>
            <NumberDraftInput
              id="nCpuFfn"
              integer
              min={LOAD_PRESET_BOUNDS.nCpuFfn.min}
              max={LOAD_PRESET_BOUNDS.nCpuFfn.max}
              value={config.nCpuFfn ?? 0}
              onCommit={(value) => updateConfigField("nCpuFfn", value ?? 0)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
            <p className="text-[11px] text-[var(--color-text-muted)]">
              Keeps dense FFN weights of the first N layers in RAM while keeping attention and KV
              cache on GPU (for dense models; use `--n-cpu-moe` for MoE models).
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="ctxSize" className="text-xs font-medium flex justify-between">
              <span>Context Size (ctx-size)</span>
            </label>
            <NumberDraftInput
              id="ctxSize"
              integer
              min={LOAD_PRESET_BOUNDS.contextSize.min}
              max={LOAD_PRESET_BOUNDS.contextSize.max}
              value={config.contextSize ?? 4096}
              onCommit={(value) => updateConfigField("contextSize", value ?? 4096)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
          </div>
          <div className="space-y-1 flex items-center justify-between">
            <label htmlFor="ctxShift" className="text-xs font-medium flex justify-between">
              <span>Context Shift (--context-shift)</span>
            </label>
            <input
              id="ctxShift"
              type="checkbox"
              checked={config.contextShift ?? false}
              onChange={(e) => updateConfigField("contextShift", e.target.checked)}
              disabled={isReadonly}
              className="mt-1"
            />
          </div>
          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label htmlFor="loadMmproj" className="text-xs font-medium">
                <span>Load Vision/Audio Projector (--mmproj)</span>
              </label>
              <input
                id="loadMmproj"
                type="checkbox"
                checked={config.loadMmproj !== false}
                onChange={(e) => updateConfigField("loadMmproj", e.target.checked)}
                disabled={isReadonly}
                className="accent-[var(--color-accent)]"
              />
            </div>
            <p className="text-[11px] text-[var(--color-text-muted)]">
              {matchingModel?.mmProjPath
                ? config.loadMmproj === false
                  ? `Skipping ${fileNameFromPath(matchingModel.mmProjPath)} to save VRAM (text-only mode).`
                  : `Companion found: ${fileNameFromPath(matchingModel.mmProjPath)}. Uncheck for text-only chats to reclaim VRAM.`
                : "Uncheck to skip loading any paired multimodal projector and save VRAM for text-only chats."}
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="imageMaxTokens" className="text-xs font-medium flex justify-between">
              <span>VIR max tokens (--image-max-tokens)</span>
            </label>
            <select
              id="imageMaxTokens"
              value={config.imageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS}
              onChange={(e) => {
                const imageMaxTokens = parseInt(e.target.value, 10);
                setLocalState((prev) => {
                  if (!prev?.config) return prev;
                  const existing = prev.config;
                  const hasVisionProjector = Boolean(
                    existing.mmProjPath?.trim() ||
                    matchingModel?.mmProjPath ||
                    matchingModel?.metadata?.hasVisionEncoder,
                  );
                  const floored = applyImageTokenBatchFloor(
                    existing.batchSize,
                    existing.microBatchSize,
                    hasVisionProjector && existing.loadMmproj !== false
                      ? imageMaxTokens
                      : undefined,
                    matchingModel?.metadata?.architecture,
                  );
                  const imageMinTokens = Math.min(
                    existing.imageMinTokens ?? DEFAULT_IMAGE_MIN_TOKENS,
                    imageMaxTokens,
                  );
                  return {
                    ...prev,
                    config: { ...existing, imageMaxTokens, imageMinTokens, ...floored },
                  };
                });
              }}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm">
              {IMAGE_MAX_TOKEN_OPTIONS.map((budget) => (
                <option key={budget} value={budget}>
                  {budget}
                </option>
              ))}
            </select>
            <p className="text-[11px] text-[var(--color-text-muted)]">
              Applied at model load as `--image-max-tokens{" "}
              {config.imageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS}` with `--image-min-tokens{" "}
              {config.imageMinTokens ?? DEFAULT_IMAGE_MIN_TOKENS}`. For Gemma 4 only, micro-batch
              (`--ubatch-size`) is raised to at least{" "}
              {minUbatchForImageTokens(config.imageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS)} so
              non-causal vision attention satisfies {"n_ubatch >= n_tokens"}. Other architectures
              keep the configured ubatch.
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="imageMinTokens" className="text-xs font-medium flex justify-between">
              <span>VIR min tokens (--image-min-tokens)</span>
            </label>
            <NumberDraftInput
              id="imageMinTokens"
              integer
              min={LOAD_PRESET_BOUNDS.imageMinTokens.min}
              max={Math.min(
                LOAD_PRESET_BOUNDS.imageMinTokens.max,
                config.imageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS,
              )}
              value={config.imageMinTokens ?? DEFAULT_IMAGE_MIN_TOKENS}
              onCommit={(value) => {
                const maxBudget = config.imageMaxTokens ?? DEFAULT_IMAGE_MAX_TOKENS;
                updateConfigField(
                  "imageMinTokens",
                  Math.max(1, Math.min(value ?? DEFAULT_IMAGE_MIN_TOKENS, maxBudget)),
                );
              }}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="videoFps" className="text-xs font-medium flex justify-between">
              <span>Video FPS (--video-fps)</span>
            </label>
            <NumberDraftInput
              id="videoFps"
              min={LOAD_PRESET_BOUNDS.videoFps.min}
              max={LOAD_PRESET_BOUNDS.videoFps.max}
              value={config.videoFps ?? DEFAULT_VIDEO_FPS}
              onCommit={(value) =>
                updateConfigField("videoFps", clampVideoFps(value ?? DEFAULT_VIDEO_FPS))
              }
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
            <p className="text-[11px] text-[var(--color-text-muted)]">
              Applied at model load as `--video-fps {config.videoFps ?? DEFAULT_VIDEO_FPS}`.
              llama.cpp samples video attachments at this rate (default 4). Higher values send more
              frames and use more context.
            </p>
          </div>
          <div className="space-y-1">
            <label htmlFor="threads" className="text-xs font-medium flex justify-between">
              <span>Threads (-1 = auto)</span>
            </label>
            <NumberDraftInput
              id="threads"
              integer
              min={LOAD_PRESET_BOUNDS.threads.min}
              max={LOAD_PRESET_BOUNDS.threads.max}
              value={config.threads ?? -1}
              onCommit={(value) => updateConfigField("threads", value ?? -1)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="threadsBatch" className="text-xs font-medium flex justify-between">
              <span>Threads Batch (-1 = auto)</span>
            </label>
            <NumberDraftInput
              id="threadsBatch"
              integer
              min={LOAD_PRESET_BOUNDS.threadsBatch.min}
              max={LOAD_PRESET_BOUNDS.threadsBatch.max}
              value={config.threadsBatch ?? config.threads ?? -1}
              onCommit={(value) => updateConfigField("threadsBatch", value ?? -1)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
            />
          </div>
        </Accordion>

        <Accordion
          title="MoE Offloading"
          renderBody={() => {
            const expertCount = matchingModel?.metadata?.expertCount;
            const expertUsedCount = matchingModel?.metadata?.expertUsedCount;
            const blockCount = matchingModel?.metadata?.blockCount;
            const moeOffloadMode: "default" | "cpu-moe" | "n-cpu-moe" = config.cpuMoe
              ? "cpu-moe"
              : (config.nCpuMoe ?? 0) > 0
                ? "n-cpu-moe"
                : "default";
            const moeCacheMib = config.moeCacheMib ?? 0;
            const moeCacheCpuShare = config.moeCacheCpuShare ?? 0;
            const hasManualMoeOverride = moeOffloadMode !== "default";
            const isCpuOnlyLayers = typeof config.gpuLayers === "number" && config.gpuLayers === 0;
            return (
              <div className="space-y-2 text-xs">
                {expertCount && expertCount > 1 && (
                  <p className="text-[11px] text-[var(--color-accent)] bg-[var(--color-accent)]/10 border border-[var(--color-accent)]/20 rounded px-2 py-1.5">
                    MoE model detected: {expertCount} experts
                    {expertUsedCount ? `, ${expertUsedCount} active/token` : ""}
                    {blockCount ? ` across ${blockCount} layers` : ""}.
                  </p>
                )}
                <label htmlFor="moeOffloadMode" className="block font-medium">
                  MoE Expert Placement
                </label>
                <select
                  id="moeOffloadMode"
                  value={moeOffloadMode}
                  onChange={(e) => {
                    const nextMode = e.target.value as "default" | "cpu-moe" | "n-cpu-moe";
                    setLocalState((prev) => {
                      if (!prev?.config) return prev;
                      if (nextMode === "cpu-moe") {
                        return {
                          ...prev,
                          config: { ...prev.config, cpuMoe: true, nCpuMoe: 0 },
                        };
                      }
                      if (nextMode === "n-cpu-moe") {
                        const existing = prev.config.nCpuMoe ?? 0;
                        const defaultLayers =
                          existing > 0
                            ? existing
                            : blockCount && blockCount > 4
                              ? blockCount - 4
                              : 1;
                        return {
                          ...prev,
                          config: { ...prev.config, cpuMoe: false, nCpuMoe: defaultLayers },
                        };
                      }
                      return {
                        ...prev,
                        config: { ...prev.config, cpuMoe: false, nCpuMoe: 0 },
                      };
                    });
                  }}
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                  <option value="default">Default (follow GPU Layers / --fit)</option>
                  <option value="cpu-moe">All experts on CPU (--cpu-moe)</option>
                  <option value="n-cpu-moe">
                    First N layers&apos; experts on CPU (--n-cpu-moe)
                  </option>
                </select>

                {moeOffloadMode === "n-cpu-moe" && (
                  <div className="space-y-1 pt-1">
                    <label htmlFor="nCpuMoe" className="block font-medium">
                      CPU MoE Layers (--n-cpu-moe)
                    </label>
                    <NumberDraftInput
                      id="nCpuMoe"
                      integer
                      min={1}
                      max={LOAD_PRESET_BOUNDS.nCpuMoe.max}
                      value={config.nCpuMoe ?? 1}
                      onCommit={(value) => updateConfigField("nCpuMoe", Math.max(1, value ?? 1))}
                      disabled={isReadonly}
                      className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded font-mono"
                    />
                    <p className="text-[11px] text-[var(--color-text-muted)]">
                      Keeps routed experts for the first N layers in RAM while offloading later
                      layers&apos; experts (and all attention/dense layers) to GPU.
                      {blockCount ? ` Model has ${blockCount} layers.` : ""}
                    </p>
                  </div>
                )}

                {hasManualMoeOverride && isCpuOnlyLayers && (
                  <p className="text-[11px] text-amber-400">
                    GPU Layers is 0 (CPU-only). Set GPU Layers to All (`-1`) so attention,
                    embeddings, and shared dense layers stay on GPU while experts remain in RAM.
                  </p>
                )}

                <div className="space-y-1 pt-2 border-t border-[var(--color-border)]">
                  <label htmlFor="moeCacheMib" className="block font-medium">
                    MoE GPU Cache MiB (--moe-cache-mib, 0 = disabled)
                  </label>
                  <NumberDraftInput
                    id="moeCacheMib"
                    integer
                    min={LOAD_PRESET_BOUNDS.moeCacheMib.min}
                    max={LOAD_PRESET_BOUNDS.moeCacheMib.max}
                    value={moeCacheMib}
                    onCommit={(value) => updateConfigField("moeCacheMib", value ?? 0)}
                    disabled={isReadonly}
                    className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded font-mono"
                  />
                  <p className="text-[11px] text-[var(--color-text-muted)]">
                    Allocates VRAM to cache frequently accessed CPU-offloaded MoE experts.
                  </p>
                </div>

                <div className="space-y-1">
                  <label
                    htmlFor="moeCacheCpuShare"
                    className="text-xs font-medium flex justify-between">
                    <span>Cache Miss CPU Share (--moe-cache-cpu-share)</span>
                    <span className="text-[var(--color-text-muted)] font-mono">
                      {moeCacheCpuShare.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="moeCacheCpuShare"
                    type="range"
                    min={LOAD_PRESET_BOUNDS.moeCacheCpuShare.min}
                    max={LOAD_PRESET_BOUNDS.moeCacheCpuShare.max}
                    step="0.05"
                    value={moeCacheCpuShare}
                    onChange={(e) =>
                      updateConfigField("moeCacheCpuShare", parseFloat(e.target.value))
                    }
                    disabled={isReadonly || moeCacheMib <= 0}
                    className="w-full"
                  />
                  <p className="text-[11px] text-[var(--color-text-muted)]">
                    Share of MoE cache misses computed on CPU instead of uploading to VRAM
                    (0.00–1.00). Higher values (e.g. 0.85–0.95) help on slower PCIe links.
                  </p>
                </div>
              </div>
            );
          }}
        />

        <Accordion
          title="Batching"
          renderBody={() => (
            <div className="space-y-2 text-xs">
              <label htmlFor="batchSize" className="font-medium flex justify-between">
                <span>Batch Size</span>
              </label>
              <NumberDraftInput
                id="batchSize"
                integer
                min={LOAD_PRESET_BOUNDS.batchSize.min}
                max={LOAD_PRESET_BOUNDS.batchSize.max}
                value={config.batchSize ?? 2048}
                onCommit={(value) => updateConfigField("batchSize", value ?? 2048)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded"
              />
              <label htmlFor="microBatchSize" className="font-medium flex justify-between mt-2">
                <span>Micro Batch Size</span>
              </label>
              <NumberDraftInput
                id="microBatchSize"
                integer
                min={LOAD_PRESET_BOUNDS.microBatchSize.min}
                max={LOAD_PRESET_BOUNDS.microBatchSize.max}
                value={config.microBatchSize ?? 512}
                onCommit={(value) => updateConfigField("microBatchSize", value ?? 512)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded"
              />
              <label className="flex items-center gap-2 mt-2">
                <input
                  type="checkbox"
                  checked={config.contBatching ?? true}
                  onChange={(e) => updateConfigField("contBatching", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">Continuous Batching</span>
              </label>
            </div>
          )}
        />

        <Accordion
          title="Memory & KV Cache"
          renderBody={() => (
            <div className="space-y-2 text-xs">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={!!config.mlock}
                  onChange={(e) => updateConfigField("mlock", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">mlock (lock in RAM)</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={!!config.noMmap}
                  onChange={(e) => updateConfigField("noMmap", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">no-mmap (do not memory-map)</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.kvUnified ?? true}
                  onChange={(e) => updateConfigField("kvUnified", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">Unified KV Cache</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.swaFull ?? false}
                  onChange={(e) => updateConfigField("swaFull", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">Full-size SWA</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.noKvOffload ?? false}
                  onChange={(e) => updateConfigField("noKvOffload", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">Disable KV Offload</span>
              </label>

              <label htmlFor="flashAttn" className="block font-medium mt-2">
                Flash Attention
              </label>
              <select
                id="flashAttn"
                value={config.flashAttn ?? "auto"}
                onChange={(e) =>
                  updateConfigField("flashAttn", e.target.value as "on" | "off" | "auto")
                }
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                <option value="on">on</option>
                <option value="off">off</option>
                <option value="auto">auto</option>
              </select>

              <label htmlFor="cacheReuse" className="block font-medium mt-2">
                Cache Reuse (0 = default)
              </label>
              <NumberDraftInput
                id="cacheReuse"
                integer
                min={LOAD_PRESET_BOUNDS.cacheReuse.min}
                max={LOAD_PRESET_BOUNDS.cacheReuse.max}
                value={config.cacheReuse ?? 0}
                onCommit={(value) => updateConfigField("cacheReuse", value ?? 0)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded"
              />

              <label htmlFor="cacheRamMib" className="block font-medium mt-2">
                RAM Prompt Cache MiB (--cache-ram)
              </label>
              <NumberDraftInput
                id="cacheRamMib"
                integer
                allowEmpty
                min={LOAD_PRESET_BOUNDS.cacheRamMib.min}
                max={LOAD_PRESET_BOUNDS.cacheRamMib.max}
                value={config.cacheRamMib}
                onCommit={(value) => updateConfigField("cacheRamMib", value)}
                disabled={isReadonly}
                placeholder="Default (8192)"
                className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded font-mono"
              />
              <p className="text-[11px] text-[var(--color-text-muted)]">
                Max system RAM for prompt checkpoints (-1 = unlimited, 0 = disabled, blank = default
                8192 MiB). Lowering this prevents pagefile swapping when running large MoE models.
              </p>

              <label className="flex items-center gap-2 mt-2">
                <input
                  id="slotCacheEnabled"
                  type="checkbox"
                  checked={config.slotCacheEnabled === true}
                  onChange={(e) => updateConfigField("slotCacheEnabled", e.target.checked)}
                  disabled={isReadonly}
                  className="accent-[var(--color-accent)]"
                />
                <span className="font-medium">Disk KV Slot Cache (--slot-save-path)</span>
              </label>
              <p className="text-[11px] text-[var(--color-text-muted)]">
                Off by default (matches llama-server). When enabled, saves slot 0 KV state to disk
                per chat so switching chats or reloading the same model reuses pre-evaluated prompt
                context instead of re-prefilling.
              </p>

              <label htmlFor="contextCheckpoints" className="block font-medium mt-2">
                Context Checkpoints
              </label>
              <NumberDraftInput
                id="contextCheckpoints"
                integer
                min={LOAD_PRESET_BOUNDS.contextCheckpoints.min}
                max={LOAD_PRESET_BOUNDS.contextCheckpoints.max}
                value={config.contextCheckpoints ?? 32}
                onCommit={(value) => updateConfigField("contextCheckpoints", value ?? 32)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded"
              />

              <div className="mt-2 text-xs border-t border-[var(--color-border)] pt-2 space-y-2">
                <label htmlFor="kvCacheK" className="block font-medium">
                  KV Cache Type (K)
                </label>
                <select
                  id="kvCacheK"
                  value={config.kvCacheTypeK ?? "f16"}
                  onChange={(e) =>
                    updateConfigField(
                      "kvCacheTypeK",
                      e.target.value as ModelLoadConfig["kvCacheTypeK"],
                    )
                  }
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                  <option value="f16">f16</option>
                  <option value="f32">f32</option>
                  <option value="bf16">bf16</option>
                  <option value="q8_0">q8_0</option>
                  <option value="q5_1">q5_1</option>
                  <option value="q5_0">q5_0</option>
                  <option value="q4_1">q4_1</option>
                  <option value="q4_0">q4_0</option>
                  <option value="iq4_nl">iq4_nl</option>
                </select>
                <label htmlFor="kvCacheV" className="block font-medium">
                  KV Cache Type (V)
                </label>
                <select
                  id="kvCacheV"
                  value={config.kvCacheTypeV ?? "f16"}
                  onChange={(e) =>
                    updateConfigField(
                      "kvCacheTypeV",
                      e.target.value as ModelLoadConfig["kvCacheTypeV"],
                    )
                  }
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                  <option value="f16">f16</option>
                  <option value="f32">f32</option>
                  <option value="bf16">bf16</option>
                  <option value="q8_0">q8_0</option>
                  <option value="q5_1">q5_1</option>
                  <option value="q5_0">q5_0</option>
                  <option value="q4_1">q4_1</option>
                  <option value="q4_0">q4_0</option>
                  <option value="iq4_nl">iq4_nl</option>
                </select>
              </div>
            </div>
          )}
        />

        <Accordion
          title="RoPE Scaling"
          renderBody={() => (
            <div className="space-y-2 text-xs">
              <label htmlFor="ropeScaling" className="block font-medium">
                RoPE Scaling
              </label>
              <select
                id="ropeScaling"
                value={config.ropeScaling ?? "none"}
                onChange={(e) =>
                  updateConfigField("ropeScaling", e.target.value as "none" | "linear" | "yarn")
                }
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                <option value="none">none</option>
                <option value="linear">linear</option>
                <option value="yarn">yarn</option>
              </select>
              <label htmlFor="ropeFreqBase" className="block font-medium mt-2">
                RoPE Freq Base
              </label>
              <NumberDraftInput
                id="ropeFreqBase"
                min={LOAD_PRESET_BOUNDS.ropeFreqBase.min}
                max={LOAD_PRESET_BOUNDS.ropeFreqBase.max}
                value={config.ropeFreqBase || 0}
                onCommit={(value) => updateConfigField("ropeFreqBase", value ?? 0)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              />
              <label htmlFor="ropeFreqScale" className="block font-medium mt-2">
                RoPE Freq Scale
              </label>
              <NumberDraftInput
                id="ropeFreqScale"
                min={LOAD_PRESET_BOUNDS.ropeFreqScale.min}
                max={LOAD_PRESET_BOUNDS.ropeFreqScale.max}
                value={config.ropeFreqScale ?? 0}
                onCommit={(value) => updateConfigField("ropeFreqScale", value ?? 0)}
                disabled={isReadonly}
                className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              />
            </div>
          )}
        />

        <Accordion title="Speculative Decoding">
          <div className="space-y-2 text-xs">
            {(() => {
              const availability = specAvailability;
              const currentType = config.specType ?? "off";
              const isInvalidSpecialized = !isSpecModeAvailable(currentType, availability);
              const specializedOptions: {
                value: SpecializedDraftSpecType;
                available: boolean;
                foundHint: string;
                missingHint: string;
              }[] = [
                {
                  value: "draft-mtp",
                  available: availability.mtp,
                  foundHint:
                    availability.detectedSpecType === "draft-mtp"
                      ? " (assistant companion found)"
                      : "",
                  missingHint: " (no MTP model found)",
                },
                {
                  value: "draft-dflash",
                  available: availability.dflash,
                  foundHint: " (companion found)",
                  missingHint: " (no DFlash model found)",
                },
                {
                  value: "draft-dspark",
                  available: availability.dspark,
                  foundHint: " (companion found)",
                  missingHint: " (no DSpark model found)",
                },
                {
                  value: "draft-eagle3",
                  available: availability.eagle3,
                  foundHint: " (companion found)",
                  missingHint: " (no Eagle3 model found)",
                },
              ];
              const detectedWarning =
                currentType === "draft-simple" &&
                isSpecializedDraftSpecType(availability.detectedSpecType)
                  ? SPECIALIZED_SPEC_MODE_COPY[availability.detectedSpecType].warning
                  : undefined;
              const autoDetectedKind = isSpecializedDraftSpecType(availability.detectedSpecType)
                ? SPECIALIZED_SPEC_MODE_COPY[availability.detectedSpecType].companionKind
                : "companion";
              return (
                <>
                  <label htmlFor="specType" className="block font-medium">
                    Mode
                  </label>
                  <select
                    id="specType"
                    value={currentType}
                    onChange={(e) => {
                      const val = e.target.value as ModelLoadConfig["specType"];
                      setLocalState((prev) => {
                        if (!prev?.config) return prev;
                        const next = { ...prev.config, specType: val };
                        const detected = availability.detectedDraftPath;
                        const detectedType = availability.detectedSpecType;
                        if (detected && val === detectedType && !next.specDraftModelPath?.trim()) {
                          next.specDraftModelPath = detected;
                        } else if (
                          val === "draft-simple" &&
                          isSpecializedDraftSpecType(detectedType) &&
                          next.specDraftModelPath === detected
                        ) {
                          next.specDraftModelPath = "";
                        }
                        return { ...prev, config: next };
                      });
                    }}
                    disabled={isReadonly}
                    className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
                    <option value="off">Off</option>
                    {specializedOptions.map((option) => (
                      <option key={option.value} value={option.value} disabled={!option.available}>
                        {SPECIALIZED_SPEC_MODE_COPY[option.value].label}
                        {option.available ? option.foundHint : option.missingHint}
                      </option>
                    ))}
                    <option value="draft-simple">
                      Draft Model
                      {availability.draftModel ? "" : " (set path below)"}
                    </option>
                  </select>
                  {isInvalidSpecialized && (
                    <p className="text-[11px] text-red-400">
                      Selected mode is not available for this model. Switching to Off.
                    </p>
                  )}
                  {detectedWarning && (
                    <p className="text-[11px] text-amber-400">{detectedWarning}</p>
                  )}

                  <div className="space-y-1 pt-2">
                    <label
                      htmlFor="specDraftNMax"
                      className="text-xs font-medium flex justify-between">
                      <span>Max Draft Tokens</span>
                      <span className="text-[var(--color-text-muted)] font-mono">
                        {config.specDraftNMax ?? 8}
                      </span>
                    </label>
                    <input
                      id="specDraftNMax"
                      type="range"
                      min="1"
                      max="16"
                      step="1"
                      value={config.specDraftNMax ?? 8}
                      onChange={(e) => {
                        const nextMax = parseInt(e.target.value, 10);
                        setLocalState((prev) => {
                          if (!prev?.config) return prev;
                          const nextMin = Math.min(prev.config.specDraftNMin ?? 0, nextMax);
                          return {
                            ...prev,
                            config: {
                              ...prev.config,
                              specDraftNMax: nextMax,
                              specDraftNMin: nextMin,
                            },
                          };
                        });
                      }}
                      disabled={isReadonly || currentType === "off"}
                      className="w-full"
                    />
                  </div>

                  <div className="space-y-1">
                    <label
                      htmlFor="specDraftNMin"
                      className="text-xs font-medium flex justify-between">
                      <span>Min Draft Tokens</span>
                      <span className="text-[var(--color-text-muted)] font-mono">
                        {config.specDraftNMin ?? 0}
                      </span>
                    </label>
                    <input
                      id="specDraftNMin"
                      type="range"
                      min="0"
                      max={config.specDraftNMax ?? 8}
                      step="1"
                      value={Math.min(config.specDraftNMin ?? 0, config.specDraftNMax ?? 8)}
                      onChange={(e) => {
                        const maxVal = config.specDraftNMax ?? 8;
                        updateConfigField(
                          "specDraftNMin",
                          Math.min(parseInt(e.target.value, 10), maxVal),
                        );
                      }}
                      disabled={isReadonly || currentType === "off"}
                      className="w-full"
                    />
                  </div>

                  <div className="space-y-1">
                    <label
                      htmlFor="specDraftPMin"
                      className="text-xs font-medium flex justify-between">
                      <span>Draft Probability Min</span>
                      <span className="text-[var(--color-text-muted)] font-mono">
                        {(config.specDraftPMin ?? 0.75).toFixed(2)}
                      </span>
                    </label>
                    <input
                      id="specDraftPMin"
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={config.specDraftPMin ?? 0.75}
                      onChange={(e) =>
                        updateConfigField("specDraftPMin", parseFloat(e.target.value))
                      }
                      disabled={isReadonly || currentType === "off"}
                      className="w-full"
                    />
                  </div>

                  <div className="space-y-1 pt-2">
                    <label htmlFor="specDraftModelPath" className="block font-medium">
                      Draft Model Path
                    </label>
                    <input
                      id="specDraftModelPath"
                      type="text"
                      value={config.specDraftModelPath || ""}
                      onChange={(e) => updateConfigField("specDraftModelPath", e.target.value)}
                      disabled={isReadonly}
                      placeholder={
                        availability.detectedDraftPath || "Absolute path to a draft/assistant GGUF"
                      }
                      className="w-full font-mono bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md disabled:opacity-50 text-xs"
                    />
                    {availability.detectedDraftPath && !config.specDraftModelPath?.trim() && (
                      <p className="text-[11px] text-[var(--color-text-muted)]">
                        Auto-detected {autoDetectedKind}:{" "}
                        {fileNameFromPath(availability.detectedDraftPath)}
                      </p>
                    )}
                  </div>
                </>
              );
            })()}
          </div>
        </Accordion>

        <Accordion
          title="LoRA Adapters"
          renderBody={() => {
            const adapters = config.loraAdapters ?? [];
            const modelArch = modelArchLower;
            const availableDetected = availableDetectedLoras;
            const pathCounts = new Map<string, number>();
            for (const row of adapters) {
              const key = normalizedPathKey(row.path);
              if (key) pathCounts.set(key, (pathCounts.get(key) ?? 0) + 1);
            }
            const updateAdapters = (nextAdapters: LoraAdapterConfig[]) => {
              updateConfigField("loraAdapters", nextAdapters);
            };
            const formatSizeMib = (bytes: number): string => {
              if (!Number.isFinite(bytes) || bytes <= 0) return "";
              return ` (${(bytes / (1024 * 1024)).toFixed(0)} MiB)`;
            };
            return (
              <div className="space-y-3 text-xs">
                <div className="space-y-1.5">
                  <label htmlFor="detectedLoraSelect" className="block font-medium">
                    Detected LoRA Adapters
                  </label>
                  <div className="flex items-center gap-2">
                    <select
                      id="detectedLoraSelect"
                      aria-label="Add detected LoRA adapter"
                      value=""
                      onChange={(e) => {
                        const selectedPath = e.target.value;
                        if (!selectedPath) return;
                        if (adapters.some((a) => modelPathsMatch(a.path, selectedPath))) return;
                        updateAdapters([
                          ...adapters,
                          { path: selectedPath, scale: 1, enabled: true },
                        ]);
                      }}
                      disabled={isReadonly || availableDetected.length === 0}
                      className="flex-1 min-w-0 bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded disabled:opacity-50">
                      <option value="">
                        {availableDetected.length > 0
                          ? "Select a scanned LoRA to add…"
                          : discoveredLoras.length > 0
                            ? "All scanned LoRAs already added"
                            : "No LoRA GGUFs found in models folder"}
                      </option>
                      {availableDetected.map((lora) => {
                        const isArchMatch =
                          Boolean(modelArch) &&
                          modelArch !== "unknown" &&
                          lora.architecture.toLowerCase() === modelArch;
                        return (
                          <option key={lora.path} value={lora.path}>
                            {lora.name} [{lora.architecture}
                            {isArchMatch ? " ✓" : ""}]{formatSizeMib(lora.fileSizeBytes)}
                          </option>
                        );
                      })}
                    </select>
                    <button
                      type="button"
                      disabled={isReadonly}
                      onClick={() =>
                        updateAdapters([...adapters, { path: "", scale: 1, enabled: true }])
                      }
                      className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded border border-[var(--color-border)] bg-[var(--color-surface-elevated)] hover:border-[var(--color-accent)] disabled:opacity-50"
                      title="Add a LoRA adapter by file path">
                      <Plus size={12} /> Custom
                    </button>
                  </div>
                </div>

                {adapters.length === 0 ? (
                  <p className="text-[11px] text-[var(--color-text-muted)]">
                    No LoRA adapters attached. Place LoRA `.gguf` files anywhere in your models
                    folder (they are kept out of the primary model list) or click Custom to enter a
                    path.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {adapters.map((adapter, idx) => {
                      const trimmedPath = adapter.path.trim();
                      const normKey = trimmedPath ? normalizedPathKey(trimmedPath) : "";
                      const discovered = normKey ? discoveredLoraByPath.get(normKey) : undefined;
                      const isDuplicate = normKey.length > 0 && (pathCounts.get(normKey) ?? 0) > 1;
                      const hasComma = trimmedPath.includes(",");
                      const archMismatch =
                        discovered &&
                        modelArch &&
                        modelArch !== "unknown" &&
                        discovered.architecture !== "unknown" &&
                        discovered.architecture.toLowerCase() !== modelArch;
                      const isEnabled = adapter.enabled !== false;
                      const displayLabel =
                        discovered?.name ||
                        (trimmedPath ? fileNameFromPath(trimmedPath) : `Adapter ${idx + 1}`);
                      const sliderScale = Math.min(2, Math.max(-2, adapter.scale));
                      const patchRow = (patch: Partial<LoraAdapterConfig>) => {
                        updateAdapters(
                          adapters.map((row, rowIdx) =>
                            rowIdx === idx ? { ...row, ...patch } : row,
                          ),
                        );
                      };
                      return (
                        <div
                          key={`${localState.id ?? "preset"}-lora-${idx}`}
                          className="p-2 rounded border border-[var(--color-border)] bg-[var(--color-surface-elevated)] space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <label className="flex items-center gap-2 min-w-0">
                              <input
                                type="checkbox"
                                aria-label={`Enable LoRA adapter ${idx + 1}`}
                                checked={isEnabled}
                                onChange={(e) => patchRow({ enabled: e.target.checked })}
                                disabled={isReadonly}
                                className="accent-[var(--color-accent)] shrink-0"
                              />
                              <span
                                className={`font-medium truncate ${!isEnabled ? "opacity-50 line-through" : ""}`}
                                title={displayLabel}>
                                {displayLabel}
                              </span>
                            </label>
                            <button
                              type="button"
                              aria-label={`Remove LoRA adapter ${idx + 1}`}
                              disabled={isReadonly}
                              onClick={() =>
                                updateAdapters(adapters.filter((_, rowIdx) => rowIdx !== idx))
                              }
                              className="p-1 rounded text-[var(--color-text-muted)] hover:text-red-400 disabled:opacity-50"
                              title="Remove adapter">
                              <Trash2 size={13} />
                            </button>
                          </div>

                          <input
                            type="text"
                            aria-label={`LoRA adapter ${idx + 1} path`}
                            value={adapter.path}
                            onChange={(e) => patchRow({ path: e.target.value })}
                            disabled={isReadonly}
                            placeholder="Absolute path to a LoRA .gguf file"
                            className="w-full font-mono bg-[var(--color-bg)] border border-[var(--color-border)] px-2 py-1 rounded disabled:opacity-50 text-xs"
                          />

                          <div className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <label htmlFor={`loraScale-${idx}`} className="font-medium">
                                LoRA adapter {idx + 1} scale
                              </label>
                              <span className="text-[var(--color-text-muted)] font-mono">
                                {adapter.scale.toFixed(2)}
                              </span>
                            </div>
                            <div className="flex items-center gap-2">
                              <input
                                aria-label={`LoRA adapter ${idx + 1} scale slider`}
                                type="range"
                                min="-2"
                                max="2"
                                step="0.05"
                                value={sliderScale}
                                onChange={(e) => patchRow({ scale: parseFloat(e.target.value) })}
                                disabled={isReadonly || !isEnabled}
                                className="flex-1"
                              />
                              <NumberDraftInput
                                id={`loraScale-${idx}`}
                                min={LOAD_PRESET_BOUNDS.loraScale.min}
                                max={LOAD_PRESET_BOUNDS.loraScale.max}
                                value={adapter.scale}
                                onCommit={(value) => patchRow({ scale: value ?? 1 })}
                                disabled={isReadonly || !isEnabled}
                                className="w-20 bg-[var(--color-bg)] border border-[var(--color-border)] rounded px-2 py-0.5 outline-none font-mono text-xs text-right"
                              />
                            </div>
                          </div>

                          {!trimmedPath && (
                            <p className="text-[11px] text-amber-400">
                              Enter a local `.gguf` adapter path or remove this row.
                            </p>
                          )}
                          {hasComma && (
                            <p className="text-[11px] text-red-400">
                              Adapter paths cannot contain commas (`,`) because llama-server uses
                              commas to separate multiple `--lora` paths.
                            </p>
                          )}
                          {isDuplicate && (
                            <p className="text-[11px] text-red-400">
                              Duplicate adapter path—remove one of the duplicates.
                            </p>
                          )}
                          {archMismatch && (
                            <p className="text-[11px] text-amber-400">
                              Adapter architecture ({discovered.architecture}) differs from this
                              model ({modelArch}).
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                <p className="text-[11px] text-[var(--color-text-muted)]">
                  Loaded with `--lora` (exact custom scales are applied via `/lora-adapters` after
                  boot so Windows drive paths work cleanly). For non-QAT LoRAs stacked on a QAT
                  base, scales around `0.70–0.90` are a good starting point.
                </p>
              </div>
            );
          }}
        />

        <Accordion title="Advanced (NUMA, Tensor Split)">
          <div className="space-y-2 text-xs">
            <label htmlFor="numa" className="block font-medium">
              NUMA
            </label>
            <select
              id="numa"
              value={config.numa ?? ""}
              onChange={(e) => {
                const val = e.target.value;
                updateConfigField(
                  "numa",
                  val ? (val as "distribute" | "isolate" | "numactl") : undefined,
                );
              }}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
              <option value="">(disabled)</option>
              <option value="distribute">distribute</option>
              <option value="isolate">isolate</option>
              <option value="numactl">numactl</option>
            </select>
            <label htmlFor="mainGpu" className="block font-medium mt-2">
              Main GPU
            </label>
            <NumberDraftInput
              id="mainGpu"
              integer
              min={LOAD_PRESET_BOUNDS.mainGpu.min}
              max={LOAD_PRESET_BOUNDS.mainGpu.max}
              allowEmpty
              value={config.mainGpu}
              onCommit={(value) => updateConfigField("mainGpu", value)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              placeholder="Default"
            />
            <label htmlFor="tensorSplit" className="block font-medium mt-2">
              Tensor Split (comma-separated)
            </label>
            <ParsedTextDraftInput
              key={localState.id}
              id="tensorSplit"
              committedText={formatTensorSplit(config.tensorSplit)}
              parse={parseTensorSplit}
              onCommit={(value) => updateConfigField("tensorSplit", value)}
              onValidityChange={setFieldValid}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded"
              placeholder="e.g. 3,2"
            />
            <label htmlFor="presetLogLevel" className="block font-medium mt-2">
              llama-server Log Verbosity (--log-verbosity)
            </label>
            <select
              id="presetLogLevel"
              value={config.logLevel !== undefined ? String(config.logLevel) : ""}
              onChange={(e) => {
                const raw = e.target.value;
                updateConfigField("logLevel", raw === "" ? undefined : Number.parseInt(raw, 10));
              }}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] p-1 rounded">
              <option value="">Follow App Log Level (default)</option>
              <option value="0">0 — Generic output only</option>
              <option value="1">1 — Error</option>
              <option value="2">2 — Warning</option>
              <option value="3">3 — Info</option>
              <option value="4">4 — Trace (more info)</option>
              <option value="5">5 — Debug</option>
            </select>
            <label htmlFor="seedOverride" className="block font-medium mt-2">
              Seed Override (-1 = random)
            </label>
            <NumberDraftInput
              id="seedOverride"
              integer
              min={LOAD_PRESET_BOUNDS.seedOverride.min}
              max={LOAD_PRESET_BOUNDS.seedOverride.max}
              value={config.seedOverride ?? -1}
              onCommit={(value) => updateConfigField("seedOverride", value ?? -1)}
              disabled={isReadonly}
              className="w-full bg-[var(--color-bg)] px-2 py-1 border border-[var(--color-border)] rounded"
            />
          </div>
        </Accordion>

        <div className="pt-2">
          <label className="text-sm font-medium mb-2 flex items-center justify-between">
            <span>Jinja Chat Template</span>
            <button
              type="button"
              disabled={isReadonly}
              onClick={() => updatePresetField("chatTemplateOverride", undefined)}
              className="text-xs text-[var(--color-text-muted)] hover:text-[var(--color-accent)] disabled:opacity-50">
              Reset Default
            </button>
          </label>
          <div className="border border-[var(--color-border)] rounded-md overflow-hidden min-h-[120px]">
            <CodeMirror
              value={displayTemplate}
              extensions={MARKDOWN_EXTENSIONS}
              theme={codeMirrorTheme}
              readOnly={!!isReadonly}
              onChange={(val) => updatePresetField("chatTemplateOverride", val)}
              className="text-xs"
              placeholder="Leave blank to use GGUF metadata default"
            />
          </div>
        </div>

        <section className="space-y-2 pt-2">
          <h3
            className={`text-xs font-bold uppercase tracking-wider flex items-center justify-between ${
              templateCapabilities?.hasPreserveThinking
                ? "text-[var(--color-text-muted)]"
                : "text-[var(--color-text-muted)] opacity-50"
            }`}>
            <label
              htmlFor="preserveThinking"
              title="Passes preserve_thinking = true/false to the Jinja chat template">
              Preserve Thinking
            </label>
            <input
              id="preserveThinking"
              type="checkbox"
              disabled={!!isReadonly || !templateCapabilities?.hasPreserveThinking}
              checked={
                localState.preserveThinking ??
                templateCapabilities?.preserveThinkingDefault ??
                false
              }
              onChange={(e) => updatePresetField("preserveThinking", e.target.checked)}
              className="accent-[var(--color-accent)] disabled:opacity-30"
            />
          </h3>
          <p className="text-xs text-[var(--color-text-muted)]">
            {templateCapabilities?.hasPreserveThinking
              ? "Applies on the next generation that uses this load preset. Reloading the model is not required."
              : "This load preset's chat template does not support preserve_thinking. Paste a current Jinja template into the override above to enable this control."}
          </p>
        </section>

        <Accordion
          title="Thinking Tag Override"
          renderBody={() => (
            <div className="space-y-2 text-xs">
              <p className="text-[var(--color-text-muted)]">
                Open and close tags split thinking out of the model stream. Enable Token is sent to
                the chat template as <code>enable_token</code> when set; thinking on/off is still
                the inference preset.
              </p>
              <div>
                <label htmlFor="thinkingOpenTag" className="block font-medium mb-1">
                  Open Tag
                </label>
                <input
                  id="thinkingOpenTag"
                  type="text"
                  value={localState.thinkingTagOverride?.openTag ?? ""}
                  onChange={(e) =>
                    updatePresetField("thinkingTagOverride", {
                      openTag: e.target.value,
                      closeTag:
                        localState.thinkingTagOverride?.closeTag ??
                        detectThinkingTagOverride(matchingModel?.metadata?.architecture).closeTag,
                      enableToken: localState.thinkingTagOverride?.enableToken,
                    })
                  }
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
                  placeholder={
                    detectThinkingTagOverride(matchingModel?.metadata?.architecture).openTag
                  }
                />
              </div>
              <div>
                <label htmlFor="thinkingCloseTag" className="block font-medium mb-1">
                  Close Tag
                </label>
                <input
                  id="thinkingCloseTag"
                  type="text"
                  value={localState.thinkingTagOverride?.closeTag ?? ""}
                  onChange={(e) =>
                    updatePresetField("thinkingTagOverride", {
                      openTag:
                        localState.thinkingTagOverride?.openTag ??
                        detectThinkingTagOverride(matchingModel?.metadata?.architecture).openTag,
                      closeTag: e.target.value,
                      enableToken: localState.thinkingTagOverride?.enableToken,
                    })
                  }
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
                  placeholder={
                    detectThinkingTagOverride(matchingModel?.metadata?.architecture).closeTag
                  }
                />
              </div>
              <div>
                <label htmlFor="thinkingEnableToken" className="block font-medium mb-1">
                  Enable Token
                </label>
                <input
                  id="thinkingEnableToken"
                  type="text"
                  value={localState.thinkingTagOverride?.enableToken ?? ""}
                  onChange={(e) => {
                    const archDefaults = detectThinkingTagOverride(
                      matchingModel?.metadata?.architecture,
                    );
                    const nextEnableToken =
                      e.target.value.length > 0
                        ? e.target.value
                        : archDefaults.enableToken !== undefined
                          ? ""
                          : undefined;
                    updatePresetField("thinkingTagOverride", {
                      openTag: localState.thinkingTagOverride?.openTag ?? archDefaults.openTag,
                      closeTag: localState.thinkingTagOverride?.closeTag ?? archDefaults.closeTag,
                      enableToken: nextEnableToken,
                    });
                  }}
                  disabled={isReadonly}
                  className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] rounded-md px-2 py-1 outline-none font-mono text-sm"
                  placeholder={
                    detectThinkingTagOverride(matchingModel?.metadata?.architecture).enableToken ??
                    "Optional"
                  }
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--color-text-muted)]">
                  Architecture: {matchingModel?.metadata?.architecture || "unknown"}
                </span>
                <button
                  type="button"
                  disabled={isReadonly}
                  onClick={() =>
                    updatePresetField(
                      "thinkingTagOverride",
                      detectThinkingTagOverride(matchingModel?.metadata?.architecture),
                    )
                  }
                  className="text-xs text-[var(--color-text-muted)] hover:text-[var(--color-accent)] disabled:opacity-50">
                  Detect from architecture
                </button>
              </div>
            </div>
          )}
        />

        <Accordion
          title="Effective CLI Command"
          renderBody={() => {
            const previewConfig: ModelLoadConfig = {
              ...createDefaultLoadConfig(config.modelPath || ""),
              ...config,
              modelPath: config.modelPath || matchingModel?.primaryPath || "<model.gguf>",
            };
            if (previewConfig.loadMmproj === false) {
              delete previewConfig.mmProjPath;
            } else if (!previewConfig.mmProjPath && matchingModel?.mmProjPath) {
              previewConfig.mmProjPath = matchingModel.mmProjPath;
            }
            const resolvedPreviewDraft = resolveSpecDraftModelPath(
              previewConfig.specType,
              previewConfig.specDraftModelPath,
              matchingModel?.draftModelPath,
              matchingModel?.draftSpecType,
            );
            if (resolvedPreviewDraft) {
              previewConfig.specDraftModelPath = resolvedPreviewDraft;
            } else if (previewConfig.specType === "off") {
              delete previewConfig.specDraftModelPath;
            }
            const previewArgs = buildLlamaServerArgs(previewConfig, {
              port: 8080,
              architecture: matchingModel?.metadata?.architecture,
              appLogLevel,
            });
            const previewCmd = formatLlamaServerCommand(previewArgs);
            const enabledPreviewLoras = resolveEnabledLoraAdapters(previewConfig);
            const hasCustomLoraScales = needsPostBootLoraScaleApply(enabledPreviewLoras);
            return (
              <div className="space-y-2 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] text-[var(--color-text-muted)]">
                    Exact flags passed to `llama-server` (port, `--media-path`, and optional
                    `--slot-save-path` set at spawn).
                  </span>
                  <button
                    type="button"
                    aria-label="Copy CLI command"
                    onClick={() => {
                      void navigator.clipboard?.writeText(previewCmd).then(() => {
                        setCopiedCli(true);
                        window.setTimeout(() => setCopiedCli(false), 1500);
                      });
                    }}
                    className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded border border-[var(--color-border)] bg-[var(--color-surface-elevated)] hover:border-[var(--color-accent)]">
                    {copiedCli ? <Check size={12} /> : <Copy size={12} />}
                    {copiedCli ? "Copied" : "Copy"}
                  </button>
                </div>
                <pre
                  data-testid="effective-cli-preview"
                  className="p-2 rounded bg-[var(--color-surface-elevated)] border border-[var(--color-border)] font-mono text-[11px] whitespace-pre-wrap break-all select-all text-[var(--color-text-secondary)]">
                  {previewCmd}
                </pre>
                {hasCustomLoraScales && (
                  <p className="text-[11px] text-[var(--color-text-muted)]">
                    Post-boot `POST /lora-adapters` scales:{" "}
                    {enabledPreviewLoras
                      .map((a) => `${fileNameFromPath(a.path)}=${a.scale}`)
                      .join(", ")}
                  </p>
                )}
              </div>
            );
          }}
        />
      </div>

      <div className="p-4 border-t border-[var(--color-border)] bg-[var(--color-surface-elevated)] flex flex-col gap-2">
        <PresetSaveStatus message={saveMessage} error={saveError} />
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleSave}
            disabled={isReadonly || isMutating || isReloading}
            className="flex-1 flex items-center justify-center gap-2 bg-[var(--color-accent)] text-white p-2 rounded-lg hover:shadow-md active:scale-95 active:shadow-none transition-all disabled:opacity-50">
            <Save size={16} /> Save Changes
          </button>
          {serverStatus === "running" &&
            loadedModel &&
            (loadedConfig?.presetId === localState.id ||
              (Boolean(config.modelPath) &&
                modelPathsMatch(loadedModel.primaryPath, config.modelPath))) && (
              <SaveAndReloadButton
                disabled={Boolean(isReadonly) || isMutating || isReloading}
                isReloading={isReloading}
                onClick={() => void handleSaveAndReload()}
              />
            )}
        </div>
      </div>
    </div>
  );
}
