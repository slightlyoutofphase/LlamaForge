/**
 * @packageDocumentation
 * Interactive, goal-driven hardware auto-optimization modal.
 *
 * Displays live hardware telemetry (physical/P-cores, live free VRAM and RAM),
 * stacked VRAM/RAM memory budget visualizations, placement strategy badges,
 * `--mmproj` tradeoff analysis, structured rationales, and a selective
 * Before -> After checklist before applying settings to a load preset.
 */

import {
  AlertCircle,
  AlertTriangle,
  Check,
  Cpu,
  HardDrive,
  Info,
  Loader2,
  Monitor,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type {
  HardwareInfo,
  HardwareOptimizationResult,
  ModelLoadConfig,
  OptimizationGoal,
  OptimizationStrategy,
} from "../../../shared/types";
import { optimizeHardware } from "../../api";
import { useAppStore } from "../../store";
import { useFocusTrap } from "../../useFocusTrap";

const MIB = 1024 * 1024;
const GIB = 1024 * 1024 * 1024;

/**
 * Props for {@link HardwareOptimizationModal}.
 */
interface HardwareOptimizationModalProps {
  /** Callback to close the modal without applying changes. */
  onClose: () => void;
  /**
   * Callback invoked when settings are applied, receiving the selected partial
   * configuration and any stale optional fields selected to be cleared to defaults.
   */
  onApply: (
    config: Partial<ModelLoadConfig>,
    clearFields?: ReadonlyArray<keyof ModelLoadConfig>,
  ) => void;
  /** Path to the model file for which optimization is being calculated. */
  modelPath: string;
  /** Optional current preset configuration used for companion sizing and Before -> After diffs. */
  currentConfig?: Partial<ModelLoadConfig> | undefined;
  /** Whether a companion multimodal projector (`--mmproj`) is available for this model. */
  hasMmproj?: boolean | undefined;
  /** Optional model native context ceiling from GGUF metadata, used to guide Target Ctx choices. */
  nativeContextLength?: number | undefined;
}

const GOAL_OPTIONS: ReadonlyArray<{
  value: OptimizationGoal;
  label: string;
  hint: string;
}> = [
  { value: "balanced", label: "Balanced", hint: "Best mix of context, speed & KV fidelity" },
  { value: "max_context", label: "Max Context", hint: "Stretches context & KV compression" },
  { value: "max_speed", label: "Max Speed", hint: "Maximizes GPU weights & decode throughput" },
];

const TARGET_CONTEXT_OPTIONS: ReadonlyArray<{
  value: "auto" | number;
  label: string;
}> = [
  { value: "auto", label: "Auto" },
  { value: 2048, label: "2k (2,048)" },
  { value: 4096, label: "4k (4,096)" },
  { value: 8192, label: "8k (8,192)" },
  { value: 16384, label: "16k (16,384)" },
  { value: 32768, label: "32k (32,768)" },
  { value: 65536, label: "64k (65,536)" },
  { value: 131072, label: "128k (131,072)" },
  { value: 262144, label: "256k (262,144)" },
];

const STRATEGY_LABELS: Record<OptimizationStrategy, { label: string; tone: string }> = {
  full_gpu: {
    label: "Full GPU Offload",
    tone: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  },
  dense_n_cpu_ffn: {
    label: "GPU Attention + Partial CPU FFN",
    tone: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  dense_auto_fit: {
    label: "Dense Auto-Fit",
    tone: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  dense_partial_gpu: {
    label: "Partial GPU Layers",
    tone: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  moe_auto_fit: {
    label: "MoE Auto-Fit (--fit on)",
    tone: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  },
  moe_explicit_offload: {
    label: "Explicit MoE Offload",
    tone: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  },
  cpu_only: {
    label: "CPU Only",
    tone: "bg-zinc-500/20 text-zinc-300 border-zinc-500/30",
  },
};

const DIFF_FIELD_ORDER: ReadonlyArray<{
  key: keyof ModelLoadConfig;
  label: string;
}> = [
  { key: "gpuLayers", label: "GPU Layers (-ngl)" },
  { key: "fit", label: "Memory Auto-Fit (--fit)" },
  { key: "fitTargetMib", label: "Fit Reserve (--fit-target)" },
  { key: "nCpuFfn", label: "CPU Dense FFN Layers (--n-cpu-ffn)" },
  { key: "cpuMoe", label: "All MoE Experts on CPU (--cpu-moe)" },
  { key: "nCpuMoe", label: "CPU MoE Layers (--n-cpu-moe)" },
  { key: "moeCacheMib", label: "MoE GPU Cache (--moe-cache-mib)" },
  { key: "moeCacheCpuShare", label: "MoE Cache CPU Share" },
  { key: "contextSize", label: "Context Size (-c)" },
  { key: "kvCacheTypeK", label: "KV Cache Type K (-ctk)" },
  { key: "kvCacheTypeV", label: "KV Cache Type V (-ctv)" },
  { key: "flashAttn", label: "Flash Attention (-fa)" },
  { key: "noKvOffload", label: "Disable KV Offload (--no-kv-offload)" },
  { key: "threads", label: "Decode Threads (-t)" },
  { key: "threadsBatch", label: "Prompt Batch Threads (-tb)" },
  { key: "batchSize", label: "Batch Size (-b)" },
  { key: "microBatchSize", label: "Micro-Batch Size (-ub)" },
  { key: "cacheRamMib", label: "RAM Prompt Cache (--cache-ram)" },
  { key: "mlock", label: "Lock in RAM (mlock)" },
  { key: "noMmap", label: "Disable mmap (no-mmap)" },
  { key: "tensorSplit", label: "Multi-GPU Split (--tensor-split)" },
  { key: "loadMmproj", label: "Load Vision/Audio Projector" },
  { key: "imageMaxTokens", label: "Image Max Tokens" },
  { key: "imageMinTokens", label: "Image Min Tokens" },
];

/**
 * Formats byte counts cleanly as GiB or MiB.
 *
 * @param bytes - Non-negative byte count.
 * @returns Compact size string.
 */
function formatMemoryBytes(bytes: number): string {
  const safe = Math.max(0, bytes);
  if (safe >= GIB) {
    return `${(safe / GIB).toFixed(safe >= 10 * GIB ? 1 : 2)} GiB`;
  }
  return `${Math.round(safe / MIB)} MiB`;
}

/**
 * Formats a {@link ModelLoadConfig} value for human-readable display in the diff table.
 *
 * @param key - Load configuration field name.
 * @param value - Field value (or `undefined` when unset).
 * @returns Formatted display string.
 */
function formatConfigFieldValue(key: keyof ModelLoadConfig, value: unknown): string {
  if (value === undefined || value === null) {
    if (key === "fitTargetMib") return "default (1024 MiB)";
    if (key === "cacheRamMib") return "default (8192 MiB)";
    if (key === "threadsBatch") return "same as threads";
    if (key === "loadMmproj") return "on";
    return "unset";
  }
  if (key === "gpuLayers") {
    if (value === "auto") return "auto (--fit)";
    if (value === "all" || value === -1) return "all (-1)";
    return String(value);
  }
  if (key === "contextSize" && typeof value === "number") {
    return value.toLocaleString("en-US");
  }
  if ((key === "threads" || key === "threadsBatch") && value === -1) {
    return "auto (-1)";
  }
  if (
    (key === "fitTargetMib" || key === "moeCacheMib" || key === "cacheRamMib") &&
    typeof value === "number"
  ) {
    if (key === "cacheRamMib" && value === -1) return "unlimited (-1)";
    if (key === "cacheRamMib" && value === 0) return "0 MiB (off)";
    if (key === "moeCacheMib" && value === 0) return "off (0)";
    return `${value} MiB`;
  }
  if (key === "moeCacheCpuShare" && typeof value === "number") {
    return value.toFixed(2);
  }
  if (key === "loadMmproj") {
    return value === false ? "off" : "on";
  }
  if (typeof value === "boolean") {
    return value ? "on" : "off";
  }
  if (Array.isArray(value)) {
    return value.length > 0 ? value.join(", ") : "unset";
  }
  return String(value);
}

/**
 * Checks deep equality for primitive or numeric-array config values.
 *
 * @param a - Current preset field value.
 * @param b - Suggested field value.
 * @returns `true` when both values represent the same effective setting.
 */
function configValuesEqual(key: keyof ModelLoadConfig, a: unknown, b: unknown): boolean {
  if (key === "gpuLayers") {
    const normA = a === -1 ? "all" : a;
    const normB = b === -1 ? "all" : b;
    return normA === normB;
  }
  if (key === "loadMmproj") {
    return (a !== false) === (b !== false);
  }
  if (
    key === "nCpuFfn" ||
    key === "nCpuMoe" ||
    key === "moeCacheMib" ||
    key === "moeCacheCpuShare"
  ) {
    return (a ?? 0) === (b ?? 0);
  }
  if (key === "cpuMoe" || key === "noKvOffload" || key === "mlock" || key === "noMmap") {
    return Boolean(a) === Boolean(b);
  }
  if (key === "tensorSplit") {
    const arrA = Array.isArray(a) ? a : [];
    const arrB = Array.isArray(b) ? b : [];
    return arrA.length === arrB.length && arrA.every((v, i) => v === arrB[i]);
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => v === b[i]);
  }
  return a === b;
}

/**
 * Builds fallback suggestion bullets when rendering legacy flat responses without
 * structured `explanations`.
 *
 * @param config - Optimized partial load configuration.
 * @param hardware - Available hardware profile.
 * @returns Human-readable suggestion lines.
 */
function buildLegacySuggestions(
  config: Partial<ModelLoadConfig>,
  hardware: HardwareInfo | null,
): string[] {
  const suggestions: string[] = [];
  if (config.gpuLayers !== undefined) {
    if (config.gpuLayers === "auto") {
      suggestions.push("Auto-fitting GPU layers and MoE placement (--n-gpu-layers auto).");
    } else if (
      config.gpuLayers === "all" ||
      (typeof config.gpuLayers === "number" && config.gpuLayers < 0)
    ) {
      suggestions.push("Offloading all layers to GPU.");
    } else if (typeof config.gpuLayers === "number" && config.gpuLayers > 0) {
      suggestions.push(`Offloading ${config.gpuLayers} layers to GPU.`);
    } else {
      const hasSupportedGpu = Boolean(
        hardware?.gpus.some(
          (gpu) =>
            gpu.backend === "cuda" ||
            gpu.backend === "rocm" ||
            gpu.backend === "metal" ||
            gpu.backend === "vulkan",
        ),
      );
      suggestions.push(
        hasSupportedGpu
          ? "Running on CPU (insufficient VRAM)."
          : "Running on CPU (no supported GPU detected).",
      );
    }
  }
  if (config.cpuMoe) {
    suggestions.push("Keeping all MoE expert weights on CPU (--cpu-moe).");
  } else if (typeof config.nCpuMoe === "number" && config.nCpuMoe > 0) {
    suggestions.push(`Keeping first ${config.nCpuMoe} layers' MoE experts on CPU (--n-cpu-moe).`);
  }
  if (typeof config.moeCacheMib === "number" && config.moeCacheMib > 0) {
    suggestions.push(
      `Allocating ${config.moeCacheMib} MiB GPU cache for CPU-offloaded MoE experts.`,
    );
  }
  if (config.fit === "off") {
    suggestions.push("Disabling llama-server memory auto-fit (--fit off).");
  }
  if (config.contextSize) {
    suggestions.push(`Optimized context size to ${config.contextSize} based on memory.`);
  }
  if (config.threads) {
    suggestions.push(`Set ${config.threads} parallel threads for optimal CPU utilization.`);
  }
  if (config.mlock) {
    suggestions.push("Enabling mlock to prevent memory swapping.");
  }
  if (config.noMmap) {
    suggestions.push("Disabling mmap (--load-mode none) to load weights into RAM at startup.");
  }
  if (config.kvCacheTypeK === "q8_0") {
    suggestions.push("Using 8-bit quantized KV cache to save memory.");
  }
  return suggestions;
}

interface BudgetSegment {
  label: string;
  bytes: number;
  colorClass: string;
}

/**
 * Renders a stacked horizontal memory budget bar with a compact legend.
 *
 * @param props - Bar title, capacity, subtitle, and colored segments.
 * @returns Stacked memory bar element.
 */
function MemoryBudgetBar({
  title,
  subtitle,
  totalBytes,
  segments,
}: {
  title: string;
  subtitle: string;
  totalBytes: number;
  segments: readonly BudgetSegment[];
}) {
  if (totalBytes <= 0) return null;
  const visibleSegments = segments.filter((s) => s.bytes > 0);
  const sumBytes = visibleSegments.reduce((acc, s) => acc + s.bytes, 0);
  const scaleDenom = Math.max(totalBytes, sumBytes);

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-semibold text-[var(--color-text-primary)]">{title}</span>
        <span className="text-[var(--color-text-muted)] font-mono text-[11px]">{subtitle}</span>
      </div>
      <div className="h-3 w-full rounded-full bg-[var(--color-bg)] border border-[var(--color-border)] overflow-hidden flex">
        {visibleSegments.map((seg) => {
          const pct = Math.max(0.5, (seg.bytes / scaleDenom) * 100);
          return (
            <div
              key={seg.label}
              title={`${seg.label}: ${formatMemoryBytes(seg.bytes)}`}
              className={`h-full ${seg.colorClass} transition-all duration-300`}
              style={{ width: `${pct}%` }}
            />
          );
        })}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-[var(--color-text-muted)]">
        {visibleSegments.map((seg) => (
          <span key={seg.label} className="inline-flex items-center gap-1">
            <span className={`inline-block w-2 h-2 rounded-full ${seg.colorClass}`} />
            <span>{seg.label}:</span>
            <span className="font-mono text-[var(--color-text-secondary)]">
              {formatMemoryBytes(seg.bytes)}
            </span>
          </span>
        ))}
      </div>
    </div>
  );
}

/**
 * Renders a goal-driven hardware calibration modal with live VRAM/RAM budgets,
 * strategy rationales, and per-field selective apply checkboxes.
 *
 * @param props - Component properties.
 * @returns React functional component.
 */
export function HardwareOptimizationModal({
  onClose,
  onApply,
  modelPath,
  currentConfig,
  hasMmproj,
  nativeContextLength,
}: HardwareOptimizationModalProps) {
  const storeHardware = useAppStore((state) => state.hardware);
  const trimmedModelPath = modelPath.trim();

  const [goal, setGoal] = useState<OptimizationGoal>("balanced");
  const [targetContextSize, setTargetContextSize] = useState<"auto" | number>("auto");
  const [mmprojOverride, setMmprojOverride] = useState<boolean | undefined>(undefined);
  const [result, setResult] = useState<HardwareOptimizationResult | null>(null);
  const [selectedFields, setSelectedFields] = useState<Set<keyof ModelLoadConfig>>(new Set());
  const [isPending, setIsPending] = useState(Boolean(trimmedModelPath));
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(dialogRef, true);

  // Stabilize currentConfig reference so modal re-renders don't trigger redundant POSTs.
  const currentConfigRef = useRef(currentConfig);
  currentConfigRef.current = currentConfig;

  const loadMmproj =
    mmprojOverride !== undefined ? mmprojOverride : currentConfig?.loadMmproj !== false;
  const showMmprojControl = Boolean(
    hasMmproj ||
    currentConfig?.mmProjPath?.trim() ||
    result?.mmprojTradeoff ||
    mmprojOverride !== undefined,
  );

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    if (!trimmedModelPath) {
      setResult(null);
      setSelectedFields(new Set());
      setErrorMessage(null);
      setIsPending(false);
      return;
    }

    let cancelled = false;
    const controller = new AbortController();
    setErrorMessage(null);
    setIsPending(true);

    const reqPayload = {
      modelPath: trimmedModelPath,
      goal,
      targetContextSize,
      ...(mmprojOverride !== undefined ? { loadMmproj: mmprojOverride } : {}),
      ...(currentConfigRef.current ? { currentConfig: currentConfigRef.current } : {}),
    };

    void optimizeHardware(reqPayload, controller.signal)
      .then((data) => {
        if (cancelled) return;
        setResult(data);
        const keys = [
          ...(Object.keys(data.config) as Array<keyof ModelLoadConfig>),
          ...(data.clearFields ?? []),
        ];
        setSelectedFields(new Set(keys));
        setIsPending(false);
      })
      .catch((error: unknown) => {
        if (cancelled || controller.signal.aborted) return;
        setErrorMessage(error instanceof Error ? error.message : "Hardware optimization failed");
        setIsPending(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [trimmedModelPath, goal, targetContextSize, mmprojOverride]);

  const effectiveHardware: HardwareInfo | null =
    result?.hardware && (result.hardware.totalRamBytes > 0 || result.hardware.cpuThreads > 0)
      ? result.hardware
      : storeHardware;

  const effectiveNativeContext =
    result?.modelContextLength && result.modelContextLength > 0
      ? result.modelContextLength
      : nativeContextLength && nativeContextLength > 0
        ? nativeContextLength
        : undefined;

  const clearFieldSet = useMemo(
    () => new Set<keyof ModelLoadConfig>(result?.clearFields ?? []),
    [result?.clearFields],
  );

  const diffRows = useMemo(() => {
    if (!result) return [];
    const suggested = result.config;
    const orderedKeys = new Set<keyof ModelLoadConfig>();
    const rows: Array<{
      key: keyof ModelLoadConfig;
      label: string;
      currentVal: unknown;
      nextVal: unknown;
      changed: boolean;
    }> = [];

    for (const def of DIFF_FIELD_ORDER) {
      const isClear = clearFieldSet.has(def.key);
      const hasValue = def.key in suggested && suggested[def.key] !== undefined;
      if (!hasValue && !isClear) continue;
      orderedKeys.add(def.key);
      const currentVal = currentConfig?.[def.key];
      const nextVal = isClear ? undefined : suggested[def.key];
      const changed = currentConfig ? !configValuesEqual(def.key, currentVal, nextVal) : true;
      rows.push({ key: def.key, label: def.label, currentVal, nextVal, changed });
    }

    // Include any extra keys returned by custom/future optimizer builds.
    for (const rawKey of Object.keys(suggested) as Array<keyof ModelLoadConfig>) {
      if (orderedKeys.has(rawKey) || suggested[rawKey] === undefined) continue;
      const currentVal = currentConfig?.[rawKey];
      const nextVal = suggested[rawKey];
      const changed = currentConfig ? !configValuesEqual(rawKey, currentVal, nextVal) : true;
      rows.push({ key: rawKey, label: String(rawKey), currentVal, nextVal, changed });
    }
    for (const clearKey of clearFieldSet) {
      if (orderedKeys.has(clearKey)) continue;
      const currentVal = currentConfig?.[clearKey];
      const changed = currentConfig ? !configValuesEqual(clearKey, currentVal, undefined) : true;
      rows.push({
        key: clearKey,
        label: String(clearKey),
        currentVal,
        nextVal: undefined,
        changed,
      });
    }

    // Put changed fields ahead of unchanged fields when diffing against currentConfig.
    if (currentConfig) {
      rows.sort((a, b) => Number(b.changed) - Number(a.changed));
    }
    return rows;
  }, [result, currentConfig, clearFieldSet]);

  const legacySuggestions = useMemo(() => {
    if (!result || result.explanations.length > 0) return [];
    return buildLegacySuggestions(result.config, effectiveHardware);
  }, [result, effectiveHardware]);

  const toggleField = (key: keyof ModelLoadConfig) => {
    setSelectedFields((prev) => {
      const next = new Set(prev);
      const willSelect = !next.has(key);
      if (willSelect) next.add(key);
      else next.delete(key);
      // Keep mutually exclusive MoE placement fields (`cpuMoe` / `nCpuMoe`) synchronized
      // when both are present so partial unchecking cannot leave an illegal combination.
      if (
        result &&
        (key === "cpuMoe" || key === "nCpuMoe") &&
        "cpuMoe" in result.config &&
        "nCpuMoe" in result.config
      ) {
        const sibling: keyof ModelLoadConfig = key === "cpuMoe" ? "nCpuMoe" : "cpuMoe";
        if (willSelect) next.add(sibling);
        else next.delete(sibling);
      }
      // Keep `--fit on` synchronized with clearing a stale `tensorSplit` so users cannot
      // apply `--fit on` alongside an explicit `--tensor-split` (which aborts llama_params_fit).
      if (
        result &&
        result.config.fit === "on" &&
        clearFieldSet.has("tensorSplit") &&
        (key === "fit" || key === "tensorSplit")
      ) {
        const sibling: keyof ModelLoadConfig = key === "fit" ? "tensorSplit" : "fit";
        if (willSelect) next.add(sibling);
        else next.delete(sibling);
      }
      return next;
    });
  };

  const handleApplySelected = () => {
    if (!result) return;
    const filtered: Partial<ModelLoadConfig> = {};
    const mutable = filtered as Record<string, unknown>;
    const appliedClearFields: Array<keyof ModelLoadConfig> = [];
    for (const key of selectedFields) {
      if (clearFieldSet.has(key)) {
        appliedClearFields.push(key);
      } else if (key in result.config && result.config[key] !== undefined) {
        mutable[key] = result.config[key];
      }
    }
    // Enforce llama-server mutual exclusivity invariants even for partial selections.
    if (filtered.cpuMoe === true && (filtered.nCpuMoe ?? 0) > 0) {
      filtered.nCpuMoe = 0;
    } else if (typeof filtered.nCpuMoe === "number" && filtered.nCpuMoe > 0) {
      filtered.cpuMoe = false;
    }
    if (filtered.moeCacheMib === 0) {
      filtered.moeCacheCpuShare = 0;
    }
    if (appliedClearFields.length > 0) {
      onApply(filtered, appliedClearFields);
    } else {
      onApply(filtered);
    }
  };

  const hasBudgetMetrics = Boolean(
    result && (result.budget.vramTotalBytes > 0 || result.budget.ramTotalBytes > 0),
  );
  const strategyInfo = result ? STRATEGY_LABELS[result.strategy] : null;
  const selectedCount = selectedFields.size;

  const cpuSummary = useMemo(() => {
    if (!effectiveHardware) return "Probing...";
    const { cpuThreads, cpuPhysicalCores, cpuPerformanceCores } = effectiveHardware;
    if (cpuPhysicalCores && cpuPerformanceCores && cpuPerformanceCores < cpuPhysicalCores) {
      return `${cpuPhysicalCores} Physical (${cpuPerformanceCores}P) / ${cpuThreads} Logical`;
    }
    if (cpuPhysicalCores && cpuPhysicalCores !== cpuThreads) {
      return `${cpuPhysicalCores} Physical / ${cpuThreads} Logical`;
    }
    return `${cpuThreads} Logical Threads Available`;
  }, [effectiveHardware]);

  const ramSummary = useMemo(() => {
    if (!effectiveHardware) return "—";
    if (
      typeof effectiveHardware.availableRamBytes === "number" &&
      effectiveHardware.availableRamBytes > 0
    ) {
      return `${formatMemoryBytes(effectiveHardware.availableRamBytes)} Free / ${formatMemoryBytes(effectiveHardware.totalRamBytes)}`;
    }
    return `${Math.round(effectiveHardware.totalRamBytes / GIB)} GiB Total`;
  }, [effectiveHardware]);

  const gpuSummary = useMemo(() => {
    if (!effectiveHardware || effectiveHardware.gpus.length === 0) {
      return "0 Devices Found";
    }
    const singleGpu = effectiveHardware.gpus[0];
    if (effectiveHardware.gpus.length === 1 && singleGpu) {
      const mem =
        typeof singleGpu.freeVramBytes === "number"
          ? `${formatMemoryBytes(singleGpu.freeVramBytes)} / ${formatMemoryBytes(singleGpu.vramBytes)}`
          : formatMemoryBytes(singleGpu.vramBytes);
      return `${singleGpu.name} (${mem})`;
    }
    const totalVram = effectiveHardware.gpus.reduce((sum, g) => sum + g.vramBytes, 0);
    const allHaveFree = effectiveHardware.gpus.every((g) => typeof g.freeVramBytes === "number");
    if (allHaveFree) {
      const totalFree = effectiveHardware.gpus.reduce(
        (sum, g) => sum + Math.min(g.vramBytes, g.freeVramBytes ?? g.vramBytes),
        0,
      );
      return `${effectiveHardware.gpus.length} Devices (${formatMemoryBytes(totalFree)} / ${formatMemoryBytes(totalVram)})`;
    }
    return `${effectiveHardware.gpus.length} Devices (${formatMemoryBytes(totalVram)} total)`;
  }, [effectiveHardware]);

  const otherAppsVramBytes = result
    ? Math.max(0, result.budget.vramTotalBytes - result.budget.vramBudgetBytes)
    : 0;
  const otherAppsRamBytes = result
    ? Math.max(0, result.budget.ramTotalBytes - result.budget.ramAvailableBytes)
    : 0;

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby="hardware-optimization-title"
      className="fixed inset-0 z-[100] flex items-center justify-center p-4 bg-black/70 animate-in fade-in duration-200">
      <div className="bg-[var(--color-surface)] border border-[var(--color-border)] rounded-2xl w-full max-w-2xl shadow-2xl overflow-hidden flex flex-col animate-in zoom-in-95 duration-200">
        {/* Header */}
        <div className="px-6 py-4 border-b border-[var(--color-border)] flex items-center justify-between gap-3 bg-[var(--color-surface-elevated)]">
          <div className="flex items-center gap-3 min-w-0">
            <div className="p-2 bg-[var(--color-accent)]/10 text-[var(--color-accent)] rounded-lg shrink-0">
              <Zap size={22} />
            </div>
            <div className="min-w-0">
              <h2 id="hardware-optimization-title" className="text-lg font-bold truncate">
                Optimization Engine
              </h2>
              <p className="text-xs text-[var(--color-text-muted)]">
                Hardware-aware memory &amp; placement solver
              </p>
            </div>
          </div>
          {strategyInfo && !isPending && result && (
            <div className="flex items-center gap-2 shrink-0">
              <span
                className={`px-2.5 py-1 rounded-full text-xs font-semibold border ${strategyInfo.tone}`}>
                {strategyInfo.label}
              </span>
            </div>
          )}
        </div>

        {/* Interactive Controls */}
        {trimmedModelPath && (
          <div className="px-6 py-3 border-b border-[var(--color-border)] bg-[var(--color-bg)]/60 flex flex-wrap items-center justify-between gap-3">
            <fieldset
              className="flex items-center gap-1.5 border-0 p-0 m-0"
              aria-label="Optimization goal">
              {GOAL_OPTIONS.map((opt) => {
                const active = goal === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    aria-pressed={active}
                    title={opt.hint}
                    onClick={() => setGoal(opt.value)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all border ${
                      active
                        ? "bg-[var(--color-accent)] text-white border-[var(--color-accent)] shadow-sm"
                        : "bg-[var(--color-surface)] text-[var(--color-text-secondary)] border-[var(--color-border)] hover:text-[var(--color-text-primary)]"
                    }`}>
                    {opt.label}
                  </button>
                );
              })}
            </fieldset>

            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 text-xs text-[var(--color-text-secondary)]">
                <SlidersHorizontal size={13} className="text-[var(--color-text-muted)]" />
                <span>Target Ctx</span>
                <select
                  aria-label="Target context size"
                  value={String(targetContextSize)}
                  onChange={(e) => {
                    const val = e.target.value;
                    setTargetContextSize(val === "auto" ? "auto" : Number.parseInt(val, 10));
                  }}
                  className="bg-[var(--color-surface)] border border-[var(--color-border)] rounded-lg px-2 py-1 text-xs font-mono text-[var(--color-text-primary)]">
                  {TARGET_CONTEXT_OPTIONS.map((opt) => {
                    const exceedsNative =
                      typeof opt.value === "number" &&
                      effectiveNativeContext !== undefined &&
                      opt.value > effectiveNativeContext;
                    return (
                      <option
                        key={String(opt.value)}
                        value={String(opt.value)}
                        disabled={exceedsNative}>
                        {exceedsNative ? `${opt.label} (> native)` : opt.label}
                      </option>
                    );
                  })}
                </select>
              </label>

              {showMmprojControl && (
                <label className="flex items-center gap-1.5 text-xs text-[var(--color-text-secondary)] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={loadMmproj}
                    onChange={(e) => setMmprojOverride(e.target.checked)}
                    className="rounded border-[var(--color-border)] accent-[var(--color-accent)]"
                  />
                  <span>Load Vision/Audio (--mmproj)</span>
                </label>
              )}
            </div>
          </div>
        )}

        {/* Body */}
        <div className="p-6 space-y-5 overflow-y-auto max-h-[65vh]">
          {isPending && !result ? (
            <div className="flex flex-col items-center py-12 text-center space-y-4">
              <Loader2 size={44} className="text-[var(--color-accent)] animate-spin opacity-60" />
              <p className="text-sm text-[var(--color-text-secondary)]">
                Inspecting GGUF tensors and live memory headroom...
              </p>
            </div>
          ) : !result ? (
            <div className="flex flex-col items-center py-8 text-center">
              <AlertCircle size={44} className="text-yellow-500 mb-3 opacity-60" />
              <p className="text-sm">
                {!trimmedModelPath
                  ? "Enter a primary GGUF model path before running hardware optimization."
                  : (errorMessage ??
                    "Hardware information profile not yet loaded. Please wait for health probe.")}
              </p>
            </div>
          ) : (
            <div className={`space-y-5 ${isPending ? "opacity-60 pointer-events-none" : ""}`}>
              {errorMessage && (
                <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/30 text-xs text-red-300 flex items-center gap-2">
                  <AlertCircle size={15} className="shrink-0" />
                  <span>{errorMessage}</span>
                </div>
              )}

              {/* Detected Hardware Summary */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <h3 className="text-[11px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                    Detected Hardware
                  </h3>
                  {hasBudgetMetrics && (
                    <span className="text-[11px] text-[var(--color-text-muted)]">
                      {result.usedExactTensorLayout
                        ? "Exact GGUF tensor layout"
                        : "Architecture metadata estimate"}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  <div className="p-3 bg-[var(--color-bg)] border border-[var(--color-border)] rounded-xl">
                    <div className="flex items-center gap-1.5 mb-1 text-[var(--color-text-muted)]">
                      <Cpu size={13} />
                      <span className="text-[10px] font-bold uppercase">CPU</span>
                    </div>
                    <div className="text-xs font-semibold truncate" title={cpuSummary}>
                      {cpuSummary}
                    </div>
                  </div>
                  <div className="p-3 bg-[var(--color-bg)] border border-[var(--color-border)] rounded-xl">
                    <div className="flex items-center gap-1.5 mb-1 text-[var(--color-text-muted)]">
                      <HardDrive size={13} />
                      <span className="text-[10px] font-bold uppercase">System RAM</span>
                    </div>
                    <div className="text-xs font-semibold truncate" title={ramSummary}>
                      {ramSummary}
                    </div>
                  </div>
                  <div className="p-3 bg-[var(--color-bg)] border border-[var(--color-border)] rounded-xl">
                    <div className="flex items-center gap-1.5 mb-1 text-[var(--color-text-muted)]">
                      <Monitor size={13} />
                      <span className="text-[10px] font-bold uppercase">GPU</span>
                    </div>
                    <div className="text-xs font-semibold truncate" title={gpuSummary}>
                      {gpuSummary}
                    </div>
                  </div>
                </div>
              </div>

              {/* Memory Budget Breakdown */}
              {hasBudgetMetrics && (
                <div className="p-4 rounded-xl bg-[var(--color-bg)]/70 border border-[var(--color-border)] space-y-4">
                  <h3 className="text-[11px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                    Estimated Memory Budget
                  </h3>
                  {result.budget.vramTotalBytes > 0 && (
                    <MemoryBudgetBar
                      title="GPU VRAM"
                      subtitle={`${formatMemoryBytes(
                        result.budget.vramWeightsBytes +
                          result.budget.vramKvCacheBytes +
                          result.budget.vramCompanionBytes +
                          result.budget.vramComputeBytes,
                      )} planned / ${formatMemoryBytes(result.budget.vramBudgetBytes)} free (${formatMemoryBytes(result.budget.vramTotalBytes)} total)`}
                      totalBytes={result.budget.vramTotalBytes}
                      segments={[
                        {
                          label: "Other Apps",
                          bytes: otherAppsVramBytes,
                          colorClass: "bg-zinc-500/70",
                        },
                        {
                          label: "Weights",
                          bytes: result.budget.vramWeightsBytes,
                          colorClass: "bg-[var(--color-accent)]",
                        },
                        {
                          label: "KV Cache",
                          bytes: result.budget.vramKvCacheBytes,
                          colorClass: "bg-emerald-500",
                        },
                        {
                          label: "Companions",
                          bytes: result.budget.vramCompanionBytes,
                          colorClass: "bg-purple-500",
                        },
                        {
                          label: "Compute",
                          bytes: result.budget.vramComputeBytes,
                          colorClass: "bg-amber-500",
                        },
                        {
                          label: "Reserve",
                          bytes: result.budget.vramReserveBytes,
                          colorClass: "bg-sky-500/40",
                        },
                      ]}
                    />
                  )}
                  {result.budget.ramTotalBytes > 0 && (
                    <MemoryBudgetBar
                      title="Host RAM"
                      subtitle={`${formatMemoryBytes(
                        result.budget.ramWeightsBytes +
                          result.budget.ramKvCacheBytes +
                          (result.budget.ramCompanionBytes ?? 0),
                      )} planned / ${formatMemoryBytes(result.budget.ramAvailableBytes)} available (${formatMemoryBytes(result.budget.ramTotalBytes)} total)`}
                      totalBytes={result.budget.ramTotalBytes}
                      segments={[
                        {
                          label: "OS / Other Apps",
                          bytes: otherAppsRamBytes,
                          colorClass: "bg-zinc-500/70",
                        },
                        {
                          label: "CPU Weights",
                          bytes: result.budget.ramWeightsBytes,
                          colorClass: "bg-indigo-500",
                        },
                        {
                          label: "CPU KV",
                          bytes: result.budget.ramKvCacheBytes,
                          colorClass: "bg-teal-500",
                        },
                        {
                          label: "Companions",
                          bytes: result.budget.ramCompanionBytes ?? 0,
                          colorClass: "bg-purple-500",
                        },
                        {
                          label: "Prompt Cache Cap",
                          bytes: result.budget.ramPromptCacheBytes,
                          colorClass: "bg-amber-500/60",
                        },
                      ]}
                    />
                  )}
                </div>
              )}

              {/* mmproj Tradeoff Banner */}
              {result.mmprojTradeoff && loadMmproj && (
                <div className="p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/30 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-start gap-2 text-xs text-amber-200 flex-1 min-w-[200px]">
                    <Sparkles size={15} className="text-amber-400 shrink-0 mt-0.5" />
                    <span>{result.mmprojTradeoff.summary}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setMmprojOverride(false)}
                    className="px-3 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-amber-100 text-xs font-semibold transition-colors shrink-0">
                    Preview text-only
                  </button>
                </div>
              )}

              {/* Explanations & Warnings */}
              <div className="space-y-2">
                <h3 className="text-[11px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                  Applied Optimizations
                </h3>
                <div className="space-y-2">
                  {result.explanations.length > 0
                    ? result.explanations.map((item, idx) => (
                        <div
                          key={`${item.field}-${idx}`}
                          className={`flex items-start gap-2 text-xs rounded-lg px-2.5 py-2 border ${
                            item.kind === "warning"
                              ? "bg-amber-500/10 border-amber-500/25 text-amber-200"
                              : item.kind === "tip"
                                ? "bg-blue-500/10 border-blue-500/25 text-blue-200"
                                : "bg-[var(--color-bg)]/50 border-[var(--color-border)]/70 text-[var(--color-text-secondary)]"
                          }`}>
                          {item.kind === "warning" ? (
                            <AlertTriangle size={14} className="text-amber-400 shrink-0 mt-0.5" />
                          ) : item.kind === "tip" ? (
                            <Info size={14} className="text-blue-400 shrink-0 mt-0.5" />
                          ) : (
                            <Check
                              size={14}
                              className="text-[var(--color-success)] shrink-0 mt-0.5"
                            />
                          )}
                          <div className="space-y-0.5">
                            <div className="font-medium text-[var(--color-text-primary)]">
                              {item.summary}
                            </div>
                            {item.detail && (
                              <div className="text-[11px] opacity-80">{item.detail}</div>
                            )}
                          </div>
                        </div>
                      ))
                    : legacySuggestions.map((s, i) => (
                        <div
                          key={i}
                          className="flex items-start gap-2 text-sm text-[var(--color-text-secondary)]">
                          <Check
                            size={16}
                            className="text-[var(--color-success)] shrink-0 mt-0.5"
                          />
                          <span>{s}</span>
                        </div>
                      ))}
                </div>
              </div>

              {/* Interactive Before -> After Diff Table */}
              {diffRows.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-[11px] font-bold text-[var(--color-text-muted)] uppercase tracking-wider">
                      Settings to Apply ({selectedCount} / {diffRows.length} selected)
                    </h3>
                    <button
                      type="button"
                      onClick={() => {
                        if (selectedCount === diffRows.length) {
                          setSelectedFields(new Set());
                        } else {
                          setSelectedFields(new Set(diffRows.map((r) => r.key)));
                        }
                      }}
                      className="text-[11px] text-[var(--color-accent)] hover:underline">
                      {selectedCount === diffRows.length ? "Deselect all" : "Select all"}
                    </button>
                  </div>
                  <div className="rounded-xl border border-[var(--color-border)] overflow-hidden divide-y divide-[var(--color-border)]/60">
                    {diffRows.map((row) => {
                      const checked = selectedFields.has(row.key);
                      return (
                        <label
                          key={String(row.key)}
                          className={`flex items-center justify-between gap-3 px-3 py-2 text-xs cursor-pointer transition-colors hover:bg-[var(--color-surface-elevated)]/60 ${
                            !row.changed ? "opacity-60" : ""
                          }`}>
                          <span className="flex items-center gap-2.5 min-w-0">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleField(row.key)}
                              className="rounded border-[var(--color-border)] accent-[var(--color-accent)]"
                            />
                            <span className="font-medium text-[var(--color-text-primary)] truncate">
                              {row.label}
                            </span>
                          </span>
                          <span className="flex items-center gap-2 font-mono text-[11px] shrink-0">
                            {currentConfig && (
                              <>
                                <span className="text-[var(--color-text-muted)]">
                                  {formatConfigFieldValue(row.key, row.currentVal)}
                                </span>
                                <span className="text-[var(--color-text-muted)]">→</span>
                              </>
                            )}
                            <span
                              className={
                                row.changed
                                  ? "font-semibold text-[var(--color-accent)]"
                                  : "text-[var(--color-text-secondary)]"
                              }>
                              {formatConfigFieldValue(row.key, row.nextVal)}
                            </span>
                          </span>
                        </label>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-6 py-4 border-t border-[var(--color-border)] bg-[var(--color-surface-elevated)] flex items-center justify-between gap-3">
          <div className="text-xs text-[var(--color-text-muted)] hidden sm:block">
            {isPending && result ? (
              <span className="inline-flex items-center gap-1.5">
                <Loader2 size={13} className="animate-spin" /> Recalculating...
              </span>
            ) : (
              "Uncheck any setting above to keep your current value."
            )}
          </div>
          <div className="flex gap-3 ml-auto w-full sm:w-auto">
            <button
              type="button"
              onClick={onClose}
              className="flex-1 sm:flex-initial px-4 py-2 border border-[var(--color-border)] rounded-xl hover:bg-[var(--color-surface)] transition-colors font-semibold text-sm">
              Cancel
            </button>
            <button
              type="button"
              disabled={!result || isPending || selectedCount === 0}
              onClick={handleApplySelected}
              className="flex-1 sm:flex-initial px-5 py-2 bg-[var(--color-accent)] text-white rounded-xl hover:shadow-lg transition-all font-semibold text-sm flex items-center justify-center gap-2 disabled:opacity-50">
              <Zap size={16} /> Apply Settings
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
