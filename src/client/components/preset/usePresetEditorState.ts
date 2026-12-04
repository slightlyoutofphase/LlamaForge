/**
 * @packageDocumentation
 * Shared preset-editor lifecycle hook encapsulating local draft state,
 * server-refresh reconciliation, memoized dirty tracking, name validation,
 * and discard confirmation across Load, Inference, and System preset editors.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { allocateUniqueName, validatePresetName } from "../../../shared/presetNames";
import type { RightPanelView } from "../../uiStore";
import { useUiStore } from "../../uiStore";
import {
  confirmDiscardUnsaved,
  presetDraftIsDirty,
  resolvePresetEditorState,
} from "../DraftInputs";

/**
 * Configuration options for {@link usePresetEditorState}.
 */
export interface UsePresetEditorStateOptions<T extends { id: string; name: string }> {
  /** Currently selected preset from the server query cache, or `undefined` when none is selected. */
  activePreset: T | undefined;
  /** Complete list of presets of this kind (used for unique name allocation). */
  presets: readonly T[] | undefined;
  /** Right-panel view identifier belonging to this preset editor. */
  panelView: Extract<RightPanelView, "loadPreset" | "inferencePreset" | "systemPreset">;
  /** Optional normalization applied consistently to both baseline and loaded draft before dirty comparison. */
  normalizeBaseline?: ((preset: T) => T) | undefined;
  /** Extra dirty flags external to the serialized preset draft (e.g. invalid raw text or schema drafts). */
  extraDirty?: boolean | undefined;
}

/**
 * Manages shared preset-editor draft synchronization, memoized dirty state,
 * navigation guards, and name validation/allocation.
 *
 * @param options - Editor preset inputs and panel target.
 * @returns Draft state, save status controls, and lifecycle helpers.
 */
export function usePresetEditorState<T extends { id: string; name: string }>({
  activePreset,
  presets,
  panelView,
  normalizeBaseline,
  extraDirty = false,
}: UsePresetEditorStateOptions<T>) {
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const [localState, setLocalState] = useState<Partial<T> | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [saveError, setSaveError] = useState(false);
  const pendingSavedJson = useRef<string | null>(null);

  const normalizedBaseline = useMemo(
    () =>
      activePreset
        ? normalizeBaseline
          ? normalizeBaseline(activePreset)
          : activePreset
        : undefined,
    [activePreset, normalizeBaseline],
  );

  useEffect(() => {
    if (!normalizedBaseline) {
      pendingSavedJson.current = null;
      setLocalState(null);
      return;
    }
    setLocalState((prev) => resolvePresetEditorState(prev, normalizedBaseline, pendingSavedJson));
  }, [normalizedBaseline]);

  const draftDirty = useMemo(
    () => presetDraftIsDirty(localState, normalizedBaseline),
    [localState, normalizedBaseline],
  );
  const isDirty = draftDirty || extraDirty;

  /**
   * Validates the edited preset name and allocates a unique name among sibling presets.
   *
   * @param rawName - Current name text entered by the user.
   * @param currentId - Identifier of the preset being saved (excluded from duplicate checks).
   * @returns Either the allocated unique name or a validation error message.
   */
  const validateAndAllocateName = (
    rawName: string | undefined,
    currentId: string,
  ): { ok: true; name: string } | { ok: false; error: string } => {
    const trimmed = (rawName ?? "").trim();
    const nameError = validatePresetName(trimmed);
    if (nameError) {
      return { ok: false, error: nameError };
    }
    const name = allocateUniqueName(
      trimmed,
      (presets ?? []).filter((preset) => preset.id !== currentId).map((preset) => preset.name),
    );
    return { ok: true, name };
  };

  /**
   * Leaves the current preset after confirming when unsaved edits exist.
   *
   * @param nextId - Preset id to open (`""` selects none for system presets; `null` closes the editor).
   * @param close - When `true`, closes the editor back to Settings regardless of `nextId`.
   * @param dirtyOverride - Optional caller-computed dirty flag including editor-specific drafts.
   * @returns No return value.
   */
  const requestPresetChange = (nextId: string | null, close = false, dirtyOverride?: boolean) => {
    if (!confirmDiscardUnsaved(dirtyOverride ?? isDirty)) {
      return;
    }
    setSaveMessage(null);
    if (close || nextId === null) {
      setRightPanelView("settings");
      return;
    }
    setRightPanelView(panelView, nextId);
  };

  /**
   * Records a payload about to be sent to the server so the refetched row adopts cleanly.
   *
   * @param next - Draft snapshot being persisted.
   * @returns No return value.
   */
  const recordPendingSave = (next: Partial<T>) => {
    setLocalState(next);
    pendingSavedJson.current = JSON.stringify(next);
  };

  /**
   * Updates the inline save status strip with a success message.
   *
   * @param message - Message to show, or `null` to clear.
   * @returns No return value.
   */
  const reportSaveSuccess = (message: string | null) => {
    setSaveError(false);
    setSaveMessage(message);
  };

  /**
   * Updates the inline save status strip with an error message.
   *
   * @param error - Thrown error or unknown rejection reason.
   * @param fallback - Default text when `error` is not an `Error` instance.
   * @returns No return value.
   */
  const reportSaveError = (error: unknown, fallback: string) => {
    setSaveError(true);
    setSaveMessage(error instanceof Error ? error.message : fallback);
  };

  return {
    localState,
    setLocalState,
    saveMessage,
    setSaveMessage,
    saveError,
    setSaveError,
    pendingSavedJson,
    normalizedBaseline,
    isDirty,
    requestPresetChange,
    validateAndAllocateName,
    recordPendingSave,
    reportSaveSuccess,
    reportSaveError,
  };
}
