/**
 * @packageDocumentation
 * Sidebar panel for editing global system instructions.
 * Uses CodeMirror with Markdown highlighting.
 */

import { markdown } from "@codemirror/lang-markdown";
import CodeMirror from "@uiw/react-codemirror";
import { Save } from "lucide-react";
import { useMemo } from "react";
import {
  allocateUniqueName,
  duplicatePresetName,
  presetMenuLabels,
} from "../../../shared/presetNames";
import type { SystemPromptPreset } from "../../../shared/types";
import {
  useCreateSystemPreset,
  useDeleteSystemPreset,
  useSystemPresets,
  useUpdateChat,
  useUpdateSystemPreset,
} from "../../queries";
import { useAppStore } from "../../store";
import { useUiStore } from "../../uiStore";
import { useResolvedTheme } from "../../useResolvedTheme";
import { confirmDiscardUnsaved, PresetSaveStatus } from "../DraftInputs";
import { PresetEditorHeader } from "./PresetEditorHeader";
import { usePresetEditorState } from "./usePresetEditorState";

/** Stable CodeMirror extension list for the system prompt Markdown editor. */
const MARKDOWN_EXTENSIONS = [markdown()];

/**
 * Component for managing and editing system prompt presets.
 * Displays a searchable list of presets and a large Markdown editor.
 *
 * @returns React functional component.
 */
export function SystemPresetEditor() {
  const codeMirrorTheme = useResolvedTheme();
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const activePresetId = useUiStore((s) => s.activePresetId);
  const currentChatId = useAppStore((state) => state.currentChatId);
  const { data: presets } = useSystemPresets();
  const createMut = useCreateSystemPreset();
  const updateMut = useUpdateSystemPreset();
  const deleteMut = useDeleteSystemPreset();
  const updateChatMut = useUpdateChat();

  const explicitNone = activePresetId === "";
  const activePreset = explicitNone
    ? undefined
    : activePresetId
      ? presets?.find((p) => p.id === activePresetId)
      : presets?.[0];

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
  } = usePresetEditorState<SystemPromptPreset>({
    activePreset,
    presets,
    panelView: "systemPreset",
  });

  const isMutating =
    createMut.isPending || updateMut.isPending || deleteMut.isPending || updateChatMut.isPending;

  /**
   * Updates a single system preset field within local editor state.
   *
   * @param k - Field name to update.
   * @param v - New field value.
   * @returns No return value.
   */
  const updateField = <K extends keyof SystemPromptPreset>(k: K, v: SystemPromptPreset[K]) => {
    setLocalState((prev) => (prev ? { ...prev, [k]: v } : null));
  };

  /**
   * Applies the current system preset to the active chat and closes the editor.
   *
   * @returns A promise that resolves once the chat has been updated and reloaded.
   */
  const handleApplyToChat = async () => {
    if (isMutating || !currentChatId || !localState?.id) return;
    const validated = validateAndAllocateName(localState.name, localState.id);
    if (!validated.ok) {
      reportSaveError(new Error(validated.error), validated.error);
      return;
    }
    const next = { ...localState, name: validated.name };
    try {
      await updateMut.mutateAsync({ id: localState.id, updates: next });
      recordPendingSave(next);
      await updateChatMut.mutateAsync({
        id: currentChatId,
        updates: { systemPresetId: localState.id },
      });
      useAppStore.getState().patchCurrentChatMetadata({ systemPresetId: localState.id });
      reportSaveSuccess("Saved and applied.");
      setRightPanelView(null);
    } catch (error: unknown) {
      reportSaveError(error, "Could not apply this preset.");
    }
  };

  /**
   * Persists the currently edited system prompt preset.
   *
   * @returns No return value.
   */
  const handleSave = () => {
    if (!localState?.id || isMutating) return;
    const validated = validateAndAllocateName(localState.name, localState.id);
    if (!validated.ok) {
      reportSaveError(new Error(validated.error), validated.error);
      return;
    }
    const next = { ...localState, name: validated.name };
    recordPendingSave(next);
    updateMut.mutate(
      { id: localState.id, updates: next },
      {
        onSuccess: () => reportSaveSuccess("Saved."),
        onError: (error: unknown) => reportSaveError(error, "Save failed."),
      },
    );
  };

  /**
   * Duplicates the current system prompt preset and opens the clone for editing.
   *
   * @returns No return value.
   */
  const handleDuplicate = () => {
    if (!localState || isMutating) return;
    const newPreset: SystemPromptPreset = {
      ...(localState as SystemPromptPreset),
      id: crypto.randomUUID(),
      name: duplicatePresetName(
        localState.name ?? "Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("systemPreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Duplicate failed."),
    });
  };

  /**
   * Creates a new empty system prompt preset.
   *
   * @returns No return value.
   */
  const handleNew = () => {
    if (isMutating || !confirmDiscardUnsaved(isDirtyNow())) return;
    const newPreset: SystemPromptPreset = {
      id: crypto.randomUUID(),
      name: allocateUniqueName(
        "New System Preset",
        (presets ?? []).map((preset) => preset.name),
      ),
      content: "",
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    createMut.mutate(newPreset, {
      onSuccess: () => {
        reportSaveSuccess(null);
        setRightPanelView("systemPreset", newPreset.id);
      },
      onError: (error: unknown) => reportSaveError(error, "Create failed."),
    });
  };

  const systemLabels = useMemo(
    () =>
      presetMenuLabels(
        (presets ?? []).map((preset) => ({
          id: preset.id,
          name: preset.name,
          isDefault: false,
        })),
      ),
    [presets],
  );

  /**
   * Deletes the currently selected system prompt preset.
   *
   * @returns No return value.
   */
  const handleDelete = () => {
    if (!localState?.id || isMutating) return;
    if (!window.confirm(`Delete preset "${localState.name || "this preset"}"?`)) return;
    const nextId = presets?.find((p) => p.id !== localState.id)?.id ?? "";
    deleteMut.mutate(localState.id, {
      onSuccess: () => {
        reportSaveSuccess("Deleted.");
        setRightPanelView("systemPreset", nextId);
      },
      onError: (error: unknown) => reportSaveError(error, "Delete failed."),
    });
  };

  return (
    <div className="flex flex-col h-full bg-[var(--color-surface)] border-l border-[var(--color-border)] w-96 shadow-xl overflow-hidden shrink-0">
      <PresetEditorHeader
        title="System Preset"
        selectAriaLabel="System preset"
        closeAriaLabel="Close system preset editor"
        options={presets ?? []}
        labels={systemLabels}
        selectedId={explicitNone ? "" : activePreset?.id || ""}
        includeNoneOption
        hasSelection={Boolean(localState)}
        isMutating={isMutating}
        elevated
        onSelectPreset={(nextId) => requestPresetChange(nextId)}
        onNew={handleNew}
        onDuplicate={handleDuplicate}
        onDelete={handleDelete}
        onClose={() => requestPresetChange("", true)}
      />

      {!localState ? (
        <div className="flex-1 p-4 flex flex-col items-center justify-center gap-3 text-center text-sm text-[var(--color-text-muted)]">
          <p>No system preset selected.</p>
          <p>Choose a preset above or create a new one.</p>
        </div>
      ) : (
        <div className="flex-1 p-4 flex flex-col space-y-4 overflow-y-auto">
          <div className="space-y-2">
            <label htmlFor="systemPresetName" className="text-sm font-medium">
              Preset Name
            </label>
            <input
              id="systemPresetName"
              type="text"
              value={localState.name || ""}
              onChange={(e) => updateField("name", e.target.value)}
              className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-3 py-1.5 rounded-md"
            />
          </div>

          <div className="flex-1 space-y-2 flex flex-col">
            <label
              htmlFor="systemPromptInput"
              className="text-sm font-medium flex justify-between items-center">
              <span>System Prompt</span>
            </label>
            <div className="border border-[var(--color-border)] rounded-md overflow-hidden flex-1 flex flex-col min-h-[300px]">
              <CodeMirror
                id="systemPromptInput"
                value={localState.content || ""}
                extensions={MARKDOWN_EXTENSIONS}
                theme={codeMirrorTheme}
                onChange={(val) => updateField("content", val)}
                className="text-sm flex-1 h-full"
                height="100%"
              />
            </div>
          </div>
        </div>
      )}

      <div className="p-4 border-t border-[var(--color-border)] bg-[var(--color-surface-elevated)] flex flex-col gap-2">
        <PresetSaveStatus message={saveMessage} error={saveError} />
        {currentChatId && localState && (
          <button
            type="button"
            onClick={handleApplyToChat}
            disabled={isMutating}
            className="w-full flex items-center justify-center gap-2 bg-[#0ea5e9] text-white p-2 rounded-lg hover:shadow-md transition-all font-semibold text-sm disabled:opacity-50">
            Use in Active Chat
          </button>
        )}
        <button
          type="button"
          onClick={handleSave}
          disabled={!localState || isMutating}
          className="w-full flex items-center justify-center gap-2 bg-[var(--color-accent)] text-white p-2 rounded-lg hover:shadow-md active:scale-95 active:shadow-none transition-all font-semibold text-sm disabled:opacity-50">
          <Save size={16} /> Save Changes
        </button>
      </div>
    </div>
  );
}
