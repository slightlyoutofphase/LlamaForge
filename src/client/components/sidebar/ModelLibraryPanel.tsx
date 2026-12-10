/**
 * @packageDocumentation
 * Provides the model library panel for browsing and loading GGUF models.
 */

import { modelOptionLabels, presetMenuLabels } from "../../../shared/presetNames";
import { indexLoadPresetsByModel, pickLoadPresetForModel } from "../../../shared/presetScope";
import { metadataHasToolCalling } from "../../../shared/templateCapabilities";
import type { LoadPreset } from "../../../shared/types";
import { clsx } from "clsx";
import {
  Activity,
  Check,
  Cpu,
  HardDrive,
  Layers,
  RefreshCw,
  Search,
  Settings,
  Square,
  X,
} from "lucide-react";
import { memo, useMemo, useState } from "react";
import { useLoadPresets, useSettings } from "../../queries";
import { useAppStore } from "../../store";
import { useUiStore } from "../../uiStore";
import { useGuardedModelLoad } from "../../useGuardedModelLoad";
import { MultimodalGuardModal } from "./MultimodalGuardModal";

/**
 * Sidebar panel displaying available AI models, allowing users to select, load,
 * and clear them from RAM/VRAM.
 *
 * @returns The rendered React element.
 */
export const ModelLibraryPanel = memo(function ModelLibraryPanel() {
  const models = useAppStore((s) => s.models);
  const unloadModel = useAppStore((s) => s.unloadModel);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const serverStatus = useAppStore((s) => s.serverStatus);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const rescanModels = useAppStore((s) => s.rescanModels);
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const { data: loadPresets, isPending: loadPresetsPending } = useLoadPresets();
  const { data: modelsPath } = useSettings((s) => s.modelsPath);
  const [search, setSearch] = useState("");
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const { guardModal, isCreatingChat, requestModelLoad, handleStartNewChat, dismissGuardModal } =
    useGuardedModelLoad({
      onAfterNewChatSwitch: () => setRightPanelView(null),
    });

  const catalog = useMemo(
    () => models.filter((model) => !model.metadata?.isDraftModel && !model.metadata?.isLoraAdapter),
    [models],
  );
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
      const searchable = `${label} ${model.modelName} ${model.primaryPath}`.toLowerCase();
      const hasToolCalling = metadataHasToolCalling(model.metadata);
      const hasMtp = `${label} ${model.modelName}`.toLowerCase().includes("mtp");
      return {
        model,
        label,
        modelPresets,
        presetLabels,
        searchable,
        hasToolCalling,
        hasMtp,
      };
    });
  }, [catalog, loadPresets]);
  const filteredModels = useMemo(() => {
    const query = search.toLowerCase();
    if (!query) return modelCards;
    return modelCards.filter((card) => card.searchable.includes(query));
  }, [modelCards, search]);

  const selectedModel = models.find((m) => m.primaryPath === selectedPath);
  const requestInFlight = isGenerating || isWaitingForToolApproval || serverStatus === "loading";
  const unloadDisabled = isGenerating || isWaitingForToolApproval;

  /**
   * Loads the selected model using the chosen preset after multimodal compatibility checks.
   *
   * @param preset - Load preset to apply to the selected model.
   * @returns No return value.
   */
  const handleLoad = (preset: LoadPreset) => {
    if (!selectedModel || requestInFlight || serverStatus !== "idle" || loadPresetsPending) return;
    void requestModelLoad(selectedModel, preset);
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
    <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-[560px] max-w-full shadow-xl overflow-hidden shrink-0">
      <div className="flex items-center justify-between p-4 border-b border-[var(--color-border)] bg-[var(--color-surface-elevated)]">
        <div>
          <h2 className="font-semibold text-lg flex items-center gap-2">Model Registry</h2>
          <p className="text-[10px] text-[var(--color-text-muted)] uppercase tracking-widest font-bold">
            Local Model Inventory
          </p>
        </div>
        <div className="flex items-center gap-1">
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
              className="flex items-center gap-1.5 px-2.5 py-1.5 mr-1 bg-red-900/40 text-red-400 rounded-lg hover:bg-red-900/60 transition-colors text-xs font-medium border border-red-900/50 disabled:opacity-40 disabled:cursor-not-allowed">
              <Square size={12} fill="currentColor" />
              <span>Unload</span>
            </button>
          )}
          <button
            type="button"
            aria-label="Rescan model directory"
            title="Rescan model directory"
            onClick={() => void rescanModels()}
            className="p-1.5 hover:bg-[var(--color-border)] rounded-lg transition-colors text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]">
            <RefreshCw size={18} />
          </button>
          <button
            type="button"
            aria-label="Close model library"
            onClick={() => setRightPanelView(null)}
            className="p-1.5 hover:bg-[var(--color-border)] rounded-lg transition-colors">
            <X size={18} />
          </button>
        </div>
      </div>

      <div className="p-4 border-b border-[var(--color-border)] bg-[var(--color-bg)]">
        <div className="relative">
          <Search
            size={16}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-[var(--color-text-muted)]"
          />
          <input
            type="text"
            placeholder="Search models..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[var(--color-surface)] border border-[var(--color-border)] rounded-xl pl-10 pr-4 py-2 text-sm focus:border-[var(--color-accent)] outline-none transition-all shadow-inner"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-3 custom-scrollbar">
        {filteredModels.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-[var(--color-text-muted)]">
            <HardDrive size={48} className="opacity-20 mb-4" />
            <p className="text-sm">No models found in the registry.</p>
          </div>
        ) : (
          filteredModels.map(
            ({ model, label, modelPresets, presetLabels, hasToolCalling, hasMtp }) => {
              const isLoaded = loadedModel?.primaryPath === model.primaryPath;
              const isSelected = selectedPath === model.primaryPath;

              return (
                <div key={model.primaryPath} className="space-y-2">
                  <button
                    type="button"
                    className={clsx(
                      "w-full min-w-0 text-left group relative border rounded-2xl p-4 transition-all hover:shadow-md cursor-pointer",
                      isLoaded
                        ? "border-[var(--color-accent)] bg-[var(--color-accent)]/5 shadow-inner"
                        : "border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-text-muted)]",
                      isSelected && !isLoaded && "ring-2 ring-[var(--color-accent)]/30",
                    )}
                    onClick={() => setSelectedPath(isSelected ? null : model.primaryPath)}>
                    <div className="flex items-start justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <div
                          className={clsx(
                            "p-2 rounded-lg transition-colors",
                            isLoaded
                              ? "bg-[var(--color-accent)] text-white"
                              : "bg-[var(--color-surface-elevated)] text-[var(--color-text-muted)] group-hover:text-[var(--color-text-primary)]",
                          )}>
                          <Cpu size={20} />
                        </div>
                        <div>
                          <h3 className="font-semibold text-[var(--color-text-primary)] leading-tight break-words max-w-full">
                            {label}
                          </h3>
                          <div className="flex items-center gap-2 mt-1 flex-wrap min-w-0">
                            <div className="flex items-center gap-1.5 text-[10px] text-[var(--color-text-muted)] font-mono min-w-0 truncate">
                              <span className="bg-[var(--color-surface-elevated)] px-1.5 py-0.5 rounded border border-[var(--color-border)] max-w-full truncate">
                                {model.metadata?.architecture || "Unknown Arch"}
                              </span>
                              <span className="max-w-full truncate">
                                {model.metadata?.fileSizeBytes
                                  ? `${(model.metadata.fileSizeBytes / 1024 / 1024 / 1024).toFixed(2)} GB`
                                  : "Unknown Size"}
                              </span>
                            </div>
                            {model.metadata?.hasVisionEncoder && (
                              <span className="bg-blue-500/10 text-blue-500 text-[9px] font-bold px-1.5 py-0.5 rounded border border-blue-500/20 uppercase tracking-wider max-w-full break-words">
                                Vision
                              </span>
                            )}
                            {model.metadata?.hasAudioEncoder && (
                              <span className="bg-purple-500/10 text-purple-500 text-[9px] font-bold px-1.5 py-0.5 rounded border border-purple-500/20 uppercase tracking-wider max-w-full break-words">
                                Audio
                              </span>
                            )}
                            {hasToolCalling && (
                              <span className="bg-amber-500/10 text-amber-500 text-[9px] font-bold px-1.5 py-0.5 rounded border border-amber-500/20 uppercase tracking-wider max-w-full break-words">
                                Tools
                              </span>
                            )}
                            {hasMtp && (
                              <span className="bg-green-500/10 text-green-500 text-[9px] font-bold px-1.5 py-0.5 rounded border border-green-500/20 uppercase tracking-wider max-w-full break-words">
                                MTP
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                      {isLoaded && (
                        <div className="bg-[var(--color-success)] text-white p-1 rounded-full animate-in fade-in zoom-in duration-300">
                          <Check size={12} />
                        </div>
                      )}
                    </div>

                    <div
                      className="text-[10px] text-[var(--color-text-muted)] font-mono break-all whitespace-pre-wrap"
                      title={model.primaryPath}>
                      {model.primaryPath}
                    </div>
                  </button>

                  {isSelected && (
                    <div className="bg-[var(--color-surface-elevated)] border border-[var(--color-border)] rounded-2xl p-4 shadow-sm animate-in slide-in-from-top-2 duration-200 space-y-4">
                      <div className="grid grid-cols-2 gap-x-4 gap-y-2">
                        <div className="flex items-center gap-2 text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                          <Activity size={12} /> Context Limit
                        </div>
                        <div className="text-xs font-mono text-right">
                          {model.metadata?.contextLength?.toLocaleString() || "Unknown"} tokens
                        </div>

                        <div className="flex items-center gap-2 text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                          <Layers size={12} /> Attention Heads
                        </div>
                        <div className="text-xs font-mono text-right">
                          {model.metadata?.attentionHeadCount || "Unknown"}
                        </div>
                      </div>

                      <div className="space-y-2 pt-2 border-t border-[var(--color-border)]">
                        <div className="flex items-center justify-between">
                          <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                            Load with Preset
                          </div>
                          <button
                            type="button"
                            onClick={() =>
                              setRightPanelView(
                                "loadPreset",
                                pickLoadPresetForModel(modelPresets, model.primaryPath)?.id,
                              )
                            }
                            className="text-[10px] text-[var(--color-accent)] hover:underline font-bold">
                            MANAGE PRESETS
                          </button>
                        </div>
                        {loadPresetsPending ? (
                          <p className="text-xs text-[var(--color-text-muted)]">Loading presets…</p>
                        ) : (
                          <div className="flex flex-wrap gap-2">
                            {modelPresets.map((p) => (
                              <button
                                key={p.id}
                                type="button"
                                disabled={requestInFlight || serverStatus !== "idle" || isLoaded}
                                onClick={() => handleLoad(p)}
                                className="bg-[var(--color-bg)] border border-[var(--color-border)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)] text-xs px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5 disabled:opacity-50">
                                <Settings size={12} />
                                {presetLabels.get(p.id) ?? p.name}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            },
          )
        )}
      </div>

      <div className="p-4 border-t border-[var(--color-border)] bg-[var(--color-surface-elevated)] text-[10px] text-[var(--color-text-muted)] italic">
        Scanned from: {modelsPath || "the configured models directory"}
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
});
