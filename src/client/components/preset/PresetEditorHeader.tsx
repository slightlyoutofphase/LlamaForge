/**
 * @packageDocumentation
 * Shared header toolbar component for Load, Inference, and System preset editors.
 */

import { Copy, Plus, Trash2, X } from "lucide-react";
import { memo } from "react";

/**
 * Minimal preset shape required by {@link PresetEditorHeader}.
 */
export interface PresetHeaderOption {
  /** Unique preset identifier. */
  id: string;
  /** Display name fallback when no disambiguated label is provided. */
  name: string;
}

/**
 * Optional "Copy from" selector configuration shown below the main header row.
 */
export interface PresetCopyFromConfig {
  /** DOM `id` linking the label and select element. */
  id: string;
  /** Candidate source presets that settings can be copied from. */
  sources: readonly PresetHeaderOption[];
  /** Disambiguated display labels keyed by preset id. */
  labels: ReadonlyMap<string, string>;
  /** Whether copying is currently disabled (e.g. readonly preset or empty sources). */
  disabled: boolean;
  /** Tooltip explaining what gets copied and what stays untouched. */
  title: string;
  /** Invoked with the chosen source preset id. */
  onCopyFrom: (sourceId: string) => void;
}

/**
 * Properties for {@link PresetEditorHeader}.
 */
export interface PresetEditorHeaderProps {
  /** Heading displayed at the top of the panel. */
  title: string;
  /** Accessible label for the preset switcher `<select>`. */
  selectAriaLabel?: string | undefined;
  /** Accessible label for the panel close button. */
  closeAriaLabel: string;
  /** Presets listed in the switcher dropdown. */
  options: readonly PresetHeaderOption[];
  /** Disambiguated labels keyed by preset id. */
  labels: ReadonlyMap<string, string>;
  /** Currently selected preset id, or empty string when none is selected. */
  selectedId: string;
  /** When `true`, prepends an explicit `"None"` option with value `""`. */
  includeNoneOption?: boolean | undefined;
  /** Whether a preset is currently loaded in the editor. */
  hasSelection: boolean;
  /** Whether a create/update/delete mutation is currently in flight. */
  isMutating: boolean;
  /** When `true`, omits the Delete button (e.g. readonly or default preset). */
  hideDelete?: boolean | undefined;
  /** Optional elevated header background styling. */
  elevated?: boolean | undefined;
  /** Optional "Copy from" selector row. */
  copyFrom?: PresetCopyFromConfig | undefined;
  /** Called when the user selects a different preset from the dropdown. */
  onSelectPreset: (nextId: string) => void;
  /** Called when the user clicks Create New. */
  onNew: () => void;
  /** Called when the user clicks Duplicate. */
  onDuplicate: () => void;
  /** Called when the user clicks Delete. */
  onDelete: () => void;
  /** Called when the user clicks Close. */
  onClose: () => void;
}

/**
 * Renders the shared preset-editor header bar with preset switcher, lifecycle buttons
 * (New, Duplicate, Delete, Close), and optional Copy-From selector.
 *
 * @param props - Toolbar configuration and action callbacks.
 * @returns The rendered header element.
 */
export const PresetEditorHeader = memo(function PresetEditorHeader({
  title,
  selectAriaLabel,
  closeAriaLabel,
  options,
  labels,
  selectedId,
  includeNoneOption = false,
  hasSelection,
  isMutating,
  hideDelete = false,
  elevated = false,
  copyFrom,
  onSelectPreset,
  onNew,
  onDuplicate,
  onDelete,
  onClose,
}: PresetEditorHeaderProps) {
  return (
    <div
      className={`border-b border-[var(--color-border)] ${elevated ? "bg-[var(--color-surface-elevated)]" : ""}`}>
      <div className="flex items-center justify-between p-4 gap-2">
        <div className="flex flex-col flex-1 min-w-0">
          <h2 className="font-semibold text-lg flex items-center gap-2 truncate">{title}</h2>
          <select
            aria-label={selectAriaLabel ?? title}
            value={selectedId}
            onChange={(e) => onSelectPreset(e.target.value)}
            className="text-xs bg-transparent border-none text-[var(--color-text-muted)] outline-none focus:text-[var(--color-text-primary)] w-full truncate">
            {includeNoneOption && (
              <option value="" className="bg-[var(--color-surface)]">
                None
              </option>
            )}
            {options.map((preset) => (
              <option key={preset.id} value={preset.id} className="bg-[var(--color-surface)]">
                {labels.get(preset.id) ?? preset.name}
              </option>
            ))}
          </select>
        </div>
        <div className="flex gap-1">
          <button
            type="button"
            aria-label="Create New"
            onClick={onNew}
            disabled={isMutating}
            className="p-1 hover:bg-[var(--color-surface-elevated)] rounded-md transition-colors disabled:opacity-50"
            title="Create New">
            <Plus size={16} />
          </button>
          <button
            type="button"
            aria-label="Duplicate"
            onClick={onDuplicate}
            disabled={!hasSelection || isMutating}
            className="p-1 hover:bg-[var(--color-surface-elevated)] rounded-md transition-colors disabled:opacity-50"
            title="Duplicate">
            <Copy size={16} />
          </button>
          {!hideDelete && (
            <button
              type="button"
              aria-label="Delete"
              onClick={onDelete}
              disabled={!hasSelection || isMutating}
              className="p-1 hover:bg-red-900/30 text-red-400 rounded-md transition-colors disabled:opacity-50"
              title="Delete">
              <Trash2 size={16} />
            </button>
          )}
          <button
            type="button"
            aria-label={closeAriaLabel}
            onClick={onClose}
            className="p-1 hover:bg-[var(--color-surface-elevated)] rounded-md transition-colors">
            <X size={18} />
          </button>
        </div>
      </div>

      {copyFrom && (
        <div className="px-4 pb-3">
          <label
            htmlFor={copyFrom.id}
            className="mb-1 block text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-muted)]">
            Copy from
          </label>
          <select
            id={copyFrom.id}
            value=""
            disabled={copyFrom.disabled}
            title={copyFrom.title}
            onChange={(e) => {
              const sourceId = e.target.value;
              if (sourceId) copyFrom.onCopyFrom(sourceId);
            }}
            className="w-full bg-[var(--color-bg)] border border-[var(--color-border)] px-2 py-1.5 rounded-md text-xs outline-none focus:border-[var(--color-accent)] disabled:opacity-50">
            <option value="">
              {copyFrom.sources.length === 0 ? "No other presets" : "Choose a preset…"}
            </option>
            {copyFrom.sources.map((preset) => (
              <option key={preset.id} value={preset.id} className="bg-[var(--color-surface)]">
                {copyFrom.labels.get(preset.id) ?? preset.name}
              </option>
            ))}
          </select>
        </div>
      )}
    </div>
  );
});
