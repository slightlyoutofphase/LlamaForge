/**
 * @packageDocumentation
 * Names for load, inference, and system presets, and for model rows that share
 * a folder. A list entry uses the word "default" at most once, never says
 * "(from GGUF)", and never repeats a model name that is already on the row.
 * Two presets in the same list cannot share a name.
 */

import { modelPathsMatch, normalizeModelPathKey } from "./templateCapabilities";

/**
 * A scanned model file, as much of it as naming needs.
 */
export interface PresetNameModel {
  /** Folder title, or the file name when the GGUF sits directly in the library root. */
  modelName: string;
  /** Absolute path of the primary GGUF. */
  primaryPath: string;
  /** Scan metadata. Draft companions are ignored when choosing a label. */
  metadata?: { isDraftModel?: boolean } | undefined;
}

/**
 * One stored preset row, as much of it as renaming needs.
 */
export interface PresetNameRow {
  /** Preset identifier. */
  id: string;
  /** Name currently stored. */
  name: string;
  /** Creation time. Older rows keep a shared name; newer rows are renamed. */
  createdAt: number;
  /** Read-only presets keep their name unless it literally collides with another row. */
  isReadonly?: boolean;
  /** GGUF this preset is bound to, or blank when the preset is global. */
  modelPath?: string | null | undefined;
}

/**
 * A row that might be marked as the single default preset.
 */
export interface DefaultCandidate {
  /** Preset identifier. */
  id: string;
  /** Whether the row is currently marked default. */
  isDefault: boolean;
  /** Read-only global presets outrank a model-bound row. */
  isReadonly?: boolean;
  /** Bound GGUF. Blank means the preset applies to every model. */
  boundPath?: string | null | undefined;
  /** Creation time, used when two rows are otherwise equal. */
  createdAt: number;
}

/**
 * Pieces of an old auto-generated name, `Default (from GGUF) for <model>`.
 */
export interface LegacyAutoPresetName {
  /** Text that followed `for`, with a trailing copy suffix removed. */
  modelPart: string;
  /**
   * Copy generation when the old name ended in `(Copy)` or `(Copy N)`.
   * `null` when it was the original generated row.
   */
  copy: number | null;
}

const COPY_SUFFIX = /^(.*) \(Copy(?: (\d+))?\)$/i;
const LEGACY_AUTO_NAME = /^Default \(from GGUF\) for (.+)$/i;
const DEFAULT_WORD = /\bdefault\b/i;

/**
 * Trims a preset name and collapses nothing inside it.
 *
 * @param name - Raw name from the editor or the database.
 * @returns The name with surrounding whitespace removed.
 */
function trimmedName(name: string): string {
  return name.trim();
}

/**
 * Case-insensitive identity of a preset name.
 *
 * @param name - Preset name.
 * @returns The comparison key.
 */
function nameKey(name: string): string {
  return trimmedName(name).toLowerCase();
}

/**
 * File name of a GGUF without the extension.
 *
 * @param filePath - Absolute or relative path.
 * @returns The last path segment, minus a trailing `.gguf`.
 */
export function fileStem(filePath: string): string {
  const slash = Math.max(filePath.lastIndexOf("/"), filePath.lastIndexOf("\\"));
  const base = (slash >= 0 ? filePath.slice(slash + 1) : filePath).trim();
  const stripped = base.replace(/\.gguf$/i, "").trim();
  return stripped || base || "model";
}

/**
 * Reads an old generated name.
 *
 * @param name - Stored preset name.
 * @returns The model text and copy generation, or `null` when the name was chosen by hand.
 */
export function parseLegacyAutoPresetName(name: string): LegacyAutoPresetName | null {
  const match = trimmedName(name).match(LEGACY_AUTO_NAME);
  const rest = match?.[1]?.trim();
  if (!rest) return null;
  const copy = rest.match(COPY_SUFFIX);
  const modelPart = copy?.[1]?.trim();
  if (modelPart) {
    const generation = copy?.[2] ? Number(copy[2]) : 1;
    if (Number.isFinite(generation) && generation >= 1) {
      return { modelPart, copy: generation };
    }
  }
  return { modelPart: rest, copy: null };
}

/**
 * Returns the editor message for a preset name that cannot be saved.
 *
 * @param name - Name currently in the editor.
 * @returns `"Preset name cannot be empty."` when the trimmed name is empty, otherwise `null`.
 */
export function validatePresetName(name: string): string | null {
  if (name.trim().length === 0) return "Preset name cannot be empty.";
  return null;
}

/**
 * Picks a name not already present in the normalized lowercase `usedKeys` set.
 *
 * @param desired - Name the caller would like to store.
 * @param usedKeys - Set of already-taken lowercase trimmed name keys.
 * @returns A name that does not collide with `usedKeys`.
 */
function allocateUniqueNameFromKeys(desired: string, usedKeys: ReadonlySet<string>): string {
  const base = trimmedName(desired) || "Preset";
  if (!usedKeys.has(nameKey(base))) return base;

  const copy = base.match(COPY_SUFFIX);
  const copyStem = copy?.[1]?.trim();
  if (copyStem) {
    const start = copy?.[2] ? Number(copy[2]) + 1 : 2;
    for (let generation = start; generation < start + 10000; generation++) {
      const candidate = `${copyStem} (Copy ${generation})`;
      if (!usedKeys.has(nameKey(candidate))) return candidate;
    }
  }

  for (let generation = 2; generation < 10000; generation++) {
    const candidate = `${base} (${generation})`;
    if (!usedKeys.has(nameKey(candidate))) return candidate;
  }
  return `${base} (${usedKeys.size + 2})`;
}

/**
 * Picks a name not already present in `usedKeys` and records the allocated key
 * in `usedKeys` in O(1) amortized time.
 *
 * @param desired - Name the caller would like to store.
 * @param usedKeys - Mutable set of already-taken lowercase trimmed name keys.
 * @returns A name that does not collide with `usedKeys`.
 */
export function allocateUniqueNameIntoSet(desired: string, usedKeys: Set<string>): string {
  const unique = allocateUniqueNameFromKeys(desired, usedKeys);
  const key = nameKey(unique);
  if (key.length > 0) usedKeys.add(key);
  return unique;
}

/**
 * Picks a name that is not already in `taken`.
 *
 * Comparison ignores case and surrounding whitespace. A taken `Name` becomes
 * `Name (2)`. A taken `Name (Copy)` becomes `Name (Copy 2)`.
 *
 * @param desired - Name the caller would like to store.
 * @param taken - Names already used in the same preset list.
 * @returns A name that does not collide with `taken`.
 */
export function allocateUniqueName(desired: string, taken: Iterable<string>): string {
  const used = new Set<string>();
  for (const name of taken) {
    const key = nameKey(name);
    if (key.length > 0) used.add(key);
  }
  return allocateUniqueNameFromKeys(desired, used);
}

/**
 * Names a duplicate of `name` without stacking `(Copy)` onto itself.
 *
 * @param name - Preset being duplicated.
 * @param taken - Names already used in that preset list, including `name`.
 * @returns `Name (Copy)`, or `Name (Copy 2)` when that is already taken.
 */
export function duplicatePresetName(name: string, taken: Iterable<string>): string {
  const stripped =
    trimmedName(name)
      .replace(/ \(Copy(?: \d+)?\)$/i, "")
      .trim() || "Preset";
  return allocateUniqueName(`${stripped} (Copy)`, taken);
}

/**
 * Menu text for one preset.
 *
 * The word "default" is added only when the preset is the marked default and
 * the name does not already contain that word. The bound file is not appended;
 * the stored name is already the identity of that preset.
 *
 * @param name - Stored preset name.
 * @param isDefault - Whether this row is the marked default.
 * @returns The single-line label.
 */
export function presetListLabel(name: string, isDefault: boolean): string {
  const trimmed = trimmedName(name);
  if (!trimmed) return isDefault ? "Preset (Default)" : "Preset";
  if (!isDefault || DEFAULT_WORD.test(trimmed)) return trimmed;
  return `${trimmed} (Default)`;
}

/**
 * Labels every preset in one menu so two rows cannot display the same text.
 *
 * @param presets - Presets in menu order.
 * @returns Display text keyed by preset id.
 */
export function presetMenuLabels<T extends { id: string; name: string; isDefault: boolean }>(
  presets: readonly T[],
): Map<string, string> {
  const labels = new Map<string, string>();
  const usedKeys = new Set<string>();
  for (const preset of presets) {
    const label = allocateUniqueNameIntoSet(
      presetListLabel(preset.name, preset.isDefault),
      usedKeys,
    );
    labels.set(preset.id, label);
  }
  return labels;
}

/**
 * Batch-computes display labels for every model in `models` in O(N) time,
 * matching {@link modelOptionLabel} for each entry without quadratic rescans.
 *
 * @param models - Visible models (drafts already omitted).
 * @returns Map from each model's `primaryPath` to its disambiguated display label.
 */
export function modelOptionLabels(
  models: readonly { modelName: string; primaryPath: string }[],
): Map<string, string> {
  const labels = new Map<string, string>();
  if (models.length === 0) return labels;

  const byNameKey = new Map<
    string,
    Array<{ modelName: string; primaryPath: string; ownName: string }>
  >();
  for (const entry of models) {
    const ownName = entry.modelName.trim() || fileStem(entry.primaryPath);
    const key = nameKey(ownName);
    let group = byNameKey.get(key);
    if (!group) {
      group = [];
      byNameKey.set(key, group);
    }
    group.push({ modelName: entry.modelName, primaryPath: entry.primaryPath, ownName });
  }

  for (const group of byNameKey.values()) {
    if (group.length === 1) {
      const only = group[0];
      if (only) labels.set(only.primaryPath, only.ownName);
      continue;
    }

    const byStemKey = new Map<string, Array<{ primaryPath: string; stem: string }>>();
    for (const entry of group) {
      const stem = fileStem(entry.primaryPath);
      const stemKey = nameKey(stem);
      let subgroup = byStemKey.get(stemKey);
      if (!subgroup) {
        subgroup = [];
        byStemKey.set(stemKey, subgroup);
      }
      subgroup.push({ primaryPath: entry.primaryPath, stem });
    }

    for (const subgroup of byStemKey.values()) {
      if (subgroup.length === 1) {
        const only = subgroup[0];
        if (only) labels.set(only.primaryPath, only.stem);
        continue;
      }

      const ordered = [...subgroup].sort((left, right) =>
        left.primaryPath.replace(/\\/g, "/").localeCompare(right.primaryPath.replace(/\\/g, "/")),
      );
      for (let i = 0; i < ordered.length; i++) {
        const item = ordered[i];
        if (!item) continue;
        // Preserve modelOptionLabel semantics if duplicate paths somehow appear.
        const firstMatchIndex = ordered.findIndex((candidate) =>
          modelPathsMatch(candidate.primaryPath, item.primaryPath),
        );
        const effectiveIndex = firstMatchIndex >= 0 ? firstMatchIndex : i;
        labels.set(
          item.primaryPath,
          effectiveIndex <= 0 ? item.stem : `${item.stem} (${effectiveIndex + 1})`,
        );
      }
    }
  }

  return labels;
}

/**
 * Label for a model card, chat header, or library row.
 *
 * One file in a folder keeps the folder title. A second quant of that same
 * folder is labeled with its own file name, so both files show up as different
 * choices. The folder title is not written out again next to the file name.
 *
 * @param model - Model being labeled.
 * @param models - Models in the same list, including `model`. Drafts should already be omitted.
 * @returns The label to show for `model`.
 */
export function modelOptionLabel(
  model: { modelName: string; primaryPath: string },
  models: readonly { modelName: string; primaryPath: string }[],
): string {
  const ownName = model.modelName.trim() || fileStem(model.primaryPath);
  const group = models.filter((entry) => {
    const entryName = entry.modelName.trim() || fileStem(entry.primaryPath);
    return nameKey(entryName) === nameKey(ownName);
  });
  const withSelf = group.some((entry) => modelPathsMatch(entry.primaryPath, model.primaryPath))
    ? group
    : [...group, model];
  if (withSelf.length <= 1) return ownName;

  const stem = fileStem(model.primaryPath);
  const sameStem = withSelf.filter(
    (entry) => nameKey(fileStem(entry.primaryPath)) === nameKey(stem),
  );
  if (sameStem.length <= 1) return stem;

  const ordered = [...sameStem].sort((left, right) =>
    left.primaryPath.replace(/\\/g, "/").localeCompare(right.primaryPath.replace(/\\/g, "/")),
  );
  const index = ordered.findIndex((entry) => modelPathsMatch(entry.primaryPath, model.primaryPath));
  if (index <= 0) return stem;
  return `${stem} (${index + 1})`;
}

/**
 * Stored name for a preset generated for one model file.
 *
 * Matches {@link modelOptionLabel}: the folder title when that folder has one
 * GGUF, and the file name when several quants share the folder.
 *
 * @param model - Model the preset belongs to.
 * @param models - Visible models, used to see whether the folder title is shared.
 * @returns The name to store.
 */
export function autoPresetName(
  model: { modelName: string; primaryPath: string },
  models: readonly { modelName: string; primaryPath: string }[],
): string {
  return modelOptionLabel(model, models);
}

/**
 * Assigns a unique stored name to every preset.
 *
 * Hand-written names are kept. Old `Default (from GGUF) for ...` names are
 * replaced with the folder title, or with the file name when that folder has
 * more than one quant. A name that is still taken becomes `Name (2)` or
 * `Name (Copy N)`. Read-only names are only changed when they collide.
 *
 * @param presets - Rows in one preset table.
 * @param models - Models from the current scan. Drafts are ignored.
 * @returns The name each id should store. Missing ids were not in `presets`.
 */
export function assignUniquePresetNames(
  presets: readonly PresetNameRow[],
  models: readonly PresetNameModel[],
): Map<string, string> {
  const catalog = models.filter((model) => !model.metadata?.isDraftModel);
  const catalogLabels = modelOptionLabels(catalog);
  const catalogByPath = new Map<string, PresetNameModel>();
  for (const model of catalog) {
    const key = normalizeModelPathKey(model.primaryPath);
    if (key && !catalogByPath.has(key)) {
      catalogByPath.set(key, model);
    }
  }

  const parsedEntries = presets.map((preset) => {
    const legacy = parseLegacyAutoPresetName(preset.name);
    return { preset, legacy };
  });
  parsedEntries.sort((left, right) => {
    const legacyLeft = left.legacy ? 1 : 0;
    const legacyRight = right.legacy ? 1 : 0;
    if (legacyLeft !== legacyRight) return legacyLeft - legacyRight;
    const readonlyLeft = left.preset.isReadonly ? 0 : 1;
    const readonlyRight = right.preset.isReadonly ? 0 : 1;
    if (readonlyLeft !== readonlyRight) return readonlyLeft - readonlyRight;
    return (
      left.preset.createdAt - right.preset.createdAt ||
      left.preset.id.localeCompare(right.preset.id)
    );
  });

  const assigned = new Map<string, string>();
  const usedKeys = new Set<string>();
  for (const { preset, legacy } of parsedEntries) {
    const activeLegacy = preset.isReadonly ? null : legacy;
    let desired: string;
    if (activeLegacy) {
      const boundKey = normalizeModelPathKey(preset.modelPath);
      const bound = boundKey ? catalogByPath.get(boundKey) : undefined;
      const base = bound
        ? (catalogLabels.get(bound.primaryPath) ?? autoPresetName(bound, catalog))
        : preset.modelPath?.trim()
          ? fileStem(preset.modelPath)
          : activeLegacy.modelPart || "Preset";
      desired =
        activeLegacy.copy === null
          ? base
          : activeLegacy.copy > 1
            ? `${base} (Copy ${activeLegacy.copy})`
            : `${base} (Copy)`;
    } else {
      desired = preset.name;
    }
    const unique = allocateUniqueNameIntoSet(desired, usedKeys);
    assigned.set(preset.id, unique);
  }
  return assigned;
}

/**
 * Chooses the one row that should stay marked as the default.
 *
 * A read-only preset with no model file wins, then any other unbound preset,
 * then the oldest marked row. Rows that are not marked are not promoted.
 *
 * @param presets - Presets in one list.
 * @returns The id to leave marked, or `undefined` when none are marked.
 */
export function preferredDefaultId(presets: readonly DefaultCandidate[]): string | undefined {
  const marked = presets.filter((preset) => preset.isDefault);
  if (marked.length === 0) return undefined;
  const ranked = [...marked].sort((left, right) => {
    const score = (preset: DefaultCandidate) =>
      (preset.isReadonly ? 4 : 0) + ((preset.boundPath?.trim() ?? "") === "" ? 2 : 0);
    return (
      score(right) - score(left) ||
      left.createdAt - right.createdAt ||
      left.id.localeCompare(right.id)
    );
  });
  return ranked[0]?.id;
}

/**
 * Keeps a repaired name when a stale editor sends the old generated name back.
 *
 * @param requested - Name from the save request.
 * @param stored - Name currently in the database.
 * @param taken - Names used by other presets in the same list.
 * @returns The name to persist.
 */
export function resolveStoredPresetName(
  requested: string,
  stored: string,
  taken: readonly string[],
): string {
  if (parseLegacyAutoPresetName(requested) && !parseLegacyAutoPresetName(stored)) {
    return allocateUniqueName(stored, taken);
  }
  return allocateUniqueName(requested, taken);
}
