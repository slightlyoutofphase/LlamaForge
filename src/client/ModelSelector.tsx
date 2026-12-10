/**
 * @packageDocumentation
 * Provides an inline model selector for choosing and loading models.
 */

import { clsx } from "clsx";
import { ChevronDown, Cpu, Database, Play, Square } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { modelOptionLabels, presetMenuLabels } from "../shared/presetNames";
import { indexLoadPresetsByModel, pickLoadPresetForModel } from "../shared/presetScope";
import { metadataHasToolCalling } from "../shared/templateCapabilities";
import type { ModelEntry } from "../shared/types";
import { MultimodalGuardModal } from "./components/sidebar/MultimodalGuardModal";
import { useLoadPresets, useSettings } from "./queries";
import { useAppStore } from "./store";
import { useGuardedModelLoad } from "./useGuardedModelLoad";

/**
 * Evaluates a single model against available presets, defaulting to the optimal
 * or first available preset if none are strictly designated.
 *
 * @returns The rendered React element.
 */
export function ModelSelector() {
  const models = useAppStore((s) => s.models);
  const unloadModel = useAppStore((s) => s.unloadModel);
  const serverStatus = useAppStore((s) => s.serverStatus);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const { data: loadPresets, isPending: loadPresetsPending } = useLoadPresets();
  const { data: modelsPath } = useSettings((s) => s.modelsPath);
  const { guardModal, isCreatingChat, requestModelLoad, handleStartNewChat, dismissGuardModal } =
    useGuardedModelLoad();

  const [selectedPresets, setSelectedPresets] = useState<Record<string, string>>(() => {
    try {
      return JSON.parse(localStorage.getItem("lf_selectedLoadPresets") || "{}");
    } catch {
      return {};
    }
  });

  const didMountSelectedPresetsRef = useRef(false);
  useEffect(() => {
    if (!didMountSelectedPresetsRef.current) {
      didMountSelectedPresetsRef.current = true;
      return;
    }
    try {
      localStorage.setItem("lf_selectedLoadPresets", JSON.stringify(selectedPresets));
    } catch {
      // Ignore storage quota / privacy-mode errors.
    }
  }, [selectedPresets]);

  const catalog = useMemo(() => models.filter((model) => !model.metadata?.isDraftModel), [models]);
  const modelCards = useMemo(() => {
    const labelsByPath = modelOptionLabels(catalog);
    const presetIndex = indexLoadPresetsByModel(loadPresets ?? []);
    const globalPresetLabels = presetMenuLabels(presetIndex.globalPresets);
    return catalog.map((model) => {
      const label = labelsByPath.get(model.primaryPath) ?? model.modelName;
      const modelPresets = presetIndex.forModel(model.primaryPath);
      const presetLabels =
        modelPresets === presetIndex.globalPresets
          ? globalPresetLabels
          : presetMenuLabels(modelPresets);
      const hasToolCalling = metadataHasToolCalling(model.metadata);
      const hasMtp = `${label} ${model.modelName}`.toLowerCase().includes("mtp");
      return { model, label, modelPresets, presetLabels, hasToolCalling, hasMtp };
    });
  }, [catalog, loadPresets]);
  const unloadDisabled = isGenerating || isWaitingForToolApproval;

  /**
   * Validates multimodal compatibility and submits a model-load request when the model can be used safely.
   *
   * @param model - Candidate model selected from the registry.
   * @returns A promise that resolves once the guard or load workflow completes.
   */
  const handleLoadGuard = async (model: ModelEntry) => {
    if (serverStatus !== "idle" || isGenerating || isWaitingForToolApproval) return;

    if (loadPresetsPending || loadPresets === undefined) return;
    const preset = pickLoadPresetForModel(
      loadPresets,
      model.primaryPath,
      selectedPresets[model.primaryPath],
    );
    if (!preset) return;

    await requestModelLoad(model, preset);
  };

  /**
   * Unloads the active model when no generation or tool approval is in flight.
   *
   * @returns No return value.
   */
  const handleUnload = () => {
    if (serverStatus !== "running" || unloadDisabled) return;
    void unloadModel();
  };

  return (
    <div className="flex-1 min-w-0 overflow-y-auto p-6 bg-[var(--color-bg)] relative">
      <div className="w-full max-w-full mx-auto space-y-6">
        <div className="flex justify-between items-end pb-4 border-b border-[var(--color-border)]">
          <div>
            <h2 className="text-2xl font-light tracking-tight text-[var(--color-text-primary)]">
              Model Registry
            </h2>
            <p className="text-sm text-[var(--color-text-secondary)] mt-1">
              Select and allocate weights to inference engine.
            </p>
          </div>
          <div className="flex items-center gap-3">
            {serverStatus === "running" && (
              <button
                type="button"
                disabled={unloadDisabled}
                onClick={handleUnload}
                title={
                  unloadDisabled
                    ? "Stop generation before unloading the active model"
                    : "Unload active model"
                }
                className="flex items-center space-x-2 px-4 py-2 bg-red-900/40 text-red-400 rounded-lg hover:bg-red-900/60 transition-colors text-sm font-medium border border-red-900/50 disabled:opacity-40 disabled:cursor-not-allowed">
                <Square size={14} fill="currentColor" />
                <span>Unload Active System</span>
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {modelCards.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-24 text-[var(--color-text-muted)] bg-[var(--color-surface)] border border-[var(--color-border)] rounded-2xl border-dashed">
              <Database size={48} className="opacity-30 mb-4" />
              <p className="text-sm font-mono">
                No localized GGUF structures detected in{" "}
                {modelsPath || "the configured models directory"}
              </p>
            </div>
          ) : (
            modelCards.map(
              ({ model, label, modelPresets, presetLabels, hasToolCalling, hasMtp }) => {
                const isLoaded = loadedModel?.primaryPath === model.primaryPath;
                const selectedPreset = pickLoadPresetForModel(
                  modelPresets,
                  model.primaryPath,
                  selectedPresets[model.primaryPath],
                );

                return (
                  <div
                    key={model.primaryPath}
                    className={clsx(
                      "flex flex-col gap-4 p-5 rounded-2xl border transition-all overflow-hidden w-full min-w-0",
                      isLoaded
                        ? "bg-[var(--color-surface-elevated)] border-[var(--color-accent)] ring-1 ring-[var(--color-accent)]/50"
                        : "bg-[var(--color-surface)] border-[var(--color-border)] hover:border-gray-500",
                    )}>
                    <div className="flex flex-col sm:flex-row items-start sm:items-center gap-4 min-w-0 w-full">
                      <div
                        className={clsx(
                          "p-3 rounded-xl flex-shrink-0",
                          isLoaded
                            ? "bg-[var(--color-accent)] text-white"
                            : "bg-[var(--color-surface-elevated)] text-[var(--color-text-muted)]",
                        )}>
                        <Cpu size={24} />
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 min-w-0 w-full">
                          <h3 className="font-bold text-lg text-[var(--color-text-primary)] truncate min-w-0 max-w-full">
                            {label}
                          </h3>
                          {isLoaded && (
                            <span className="px-2 py-0.5 rounded-full bg-[var(--color-accent)] text-white text-[10px] font-bold uppercase tracking-widest">
                              Active
                            </span>
                          )}
                        </div>

                        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-[var(--color-text-secondary)] font-mono min-w-0">
                          <span className="truncate max-w-full">
                            {model.publisher || "Unknown Publisher"}
                          </span>
                          <span className="text-[var(--color-border)]">•</span>
                          <span className="truncate max-w-full">
                            {model.metadata?.architecture || "Unknown Architecture"}
                          </span>
                          <span className="text-[var(--color-border)]">•</span>
                          <span className="truncate max-w-full">
                            {model.metadata?.fileSizeBytes
                              ? `${(model.metadata.fileSizeBytes / 1024 / 1024 / 1024).toFixed(2)} GB`
                              : "Unknown Size"}
                          </span>
                          {model.metadata?.hasVisionEncoder && (
                            <span className="text-blue-400 truncate max-w-full">
                              VISION ENABLED
                            </span>
                          )}
                          {model.metadata?.hasAudioEncoder && (
                            <span className="text-purple-400 truncate max-w-full">
                              AUDIO ENABLED
                            </span>
                          )}
                          {hasToolCalling && (
                            <span className="text-amber-400 truncate max-w-full">
                              TOOLS ENABLED
                            </span>
                          )}
                          {hasMtp && (
                            <span className="text-green-400 truncate max-w-full">MTP ENABLED</span>
                          )}
                        </div>

                        <div
                          className="mt-2 text-[10px] text-[var(--color-text-muted)] break-all whitespace-pre-wrap"
                          title={model.primaryPath}>
                          {model.primaryPath}
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-col sm:flex-row sm:justify-between gap-3 items-stretch sm:items-center w-full min-w-0">
                      <div className="relative min-w-0 w-full sm:max-w-xl sm:flex-1">
                        <select
                          aria-label={`Load preset for ${label}`}
                          disabled={serverStatus !== "idle" || isLoaded}
                          value={selectedPreset?.id ?? ""}
                          onChange={(e) =>
                            setSelectedPresets((prev) => ({
                              ...prev,
                              [model.primaryPath]: e.target.value,
                            }))
                          }
                          className="w-full min-w-0 appearance-none bg-[var(--color-bg)] border border-[var(--color-border)] text-xs font-medium px-4 py-2 pr-8 rounded-xl disabled:opacity-50 text-[var(--color-text-secondary)] hover:text-[var(--color-text-primary)] outline-none cursor-pointer">
                          {modelPresets.map((p) => (
                            <option
                              key={p.id}
                              value={p.id}
                              title={presetLabels.get(p.id) ?? p.name}>
                              {presetLabels.get(p.id) ?? p.name}
                            </option>
                          ))}
                        </select>
                        <ChevronDown
                          size={14}
                          className="absolute right-3 top-1/2 -translate-y-1/2 text-[var(--color-text-muted)] pointer-events-none"
                        />
                      </div>

                      {loadPresetsPending ? (
                        <span className="inline-flex items-center justify-center w-full sm:w-auto px-6 py-2 text-sm font-bold text-[var(--color-text-muted)]">
                          Loading presets…
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => handleLoadGuard(model)}
                          disabled={
                            serverStatus !== "idle" || isLoaded || selectedPreset === undefined
                          }
                          className={clsx(
                            "inline-flex items-center justify-center w-full sm:w-auto px-6 py-2 rounded-xl font-bold text-sm transition-all",
                            isLoaded
                              ? "bg-[var(--color-accent)]/20 text-[var(--color-accent)] cursor-default"
                              : "bg-[var(--color-accent)] text-white hover:shadow-lg hover:shadow-[var(--color-accent)]/20 active:scale-95 disabled:opacity-30 disabled:cursor-not-allowed",
                          )}
                          title="Load weights">
                          {isLoaded ? (
                            "LOADED"
                          ) : (
                            <div className="flex items-center gap-2">
                              <Play size={14} fill="currentColor" />
                              <span>LOAD</span>
                            </div>
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                );
              },
            )
          )}
        </div>
      </div>
      {guardModal && (
        <MultimodalGuardModal
          onClose={dismissGuardModal}
          onNewChat={handleStartNewChat}
          isNewChatDisabled={isCreatingChat}
          reason={guardModal.reason}
          incompatibleMessages={guardModal.messages}
        />
      )}
    </div>
  );
}
