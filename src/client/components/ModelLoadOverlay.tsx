/**
 * @packageDocumentation
 * Full-screen progress-bar overlay shown while `llama-server` is loading a model.
 */

import { useRef, useState } from "react";
import { useAppStore } from "../store";
import { useFocusTrap } from "../useFocusTrap";

/**
 * Renders a blocking loading-bar overlay while the inference server status is `loading`.
 *
 * Shows real stage and percentage progress streamed from `llama-server`'s `/models/sse`
 * endpoint, falling back cleanly to a smooth indeterminate bar during initial mmap setup
 * or on older server builds that do not emit progress events.
 *
 * @returns The overlay, or `null` when no model load is in progress.
 */
export function ModelLoadOverlay() {
  const serverStatus = useAppStore((s) => s.serverStatus);
  const loadProgress = useAppStore((s) => s.loadProgress);
  const loadProgressDetail = useAppStore((s) => s.loadProgressDetail);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const loadedConfig = useAppStore((s) => s.loadedConfig);
  const unloadModel = useAppStore((s) => s.unloadModel);
  const [cancelling, setCancelling] = useState(false);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const isLoading = serverStatus === "loading";
  useFocusTrap(dialogRef, isLoading);

  if (!isLoading) {
    return null;
  }

  const hasDeterminateProgress = typeof loadProgress === "number" && Number.isFinite(loadProgress);
  const clampedPercent = hasDeterminateProgress
    ? Math.max(0, Math.min(100, Math.round(loadProgress)))
    : null;
  const modelLabel =
    loadedModel?.modelName ?? loadedConfig?.modelPath?.split(/[/\\]/).pop() ?? null;
  const statusLabel = loadProgressDetail || "Loading model weights";

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      className="fixed inset-0 z-[200] flex items-center justify-center bg-black/60 backdrop-blur-sm animate-in fade-in px-6"
      role="alertdialog"
      aria-modal="true"
      aria-labelledby="model-load-overlay-title"
      aria-busy="true">
      <div className="w-full max-w-md rounded-2xl border border-white/10 bg-[color:rgba(15,23,42,0.94)] px-8 py-8 shadow-2xl shadow-black/40">
        <div className="flex flex-col">
          <div id="model-load-overlay-title" className="text-lg font-semibold text-white">
            Loading model
          </div>
          {modelLabel && (
            <div className="mt-1 truncate text-xs text-slate-400" title={modelLabel}>
              {modelLabel}
            </div>
          )}

          <div className="mt-6 flex items-center justify-between gap-3 text-xs">
            <span className="truncate text-slate-300" data-testid="model-load-detail">
              {statusLabel}
            </span>
            {clampedPercent !== null && (
              <span
                className="shrink-0 font-mono font-semibold tabular-nums text-sky-300"
                data-testid="model-load-percent">
                {clampedPercent}%
              </span>
            )}
          </div>

          <div
            role="progressbar"
            aria-label="Model loading progress"
            aria-valuemin={0}
            aria-valuemax={100}
            {...(clampedPercent !== null ? { "aria-valuenow": clampedPercent } : {})}
            className="relative mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-white/10">
            {clampedPercent !== null ? (
              <div
                data-testid="model-load-bar-fill"
                className="h-full rounded-full bg-gradient-to-r from-[var(--color-accent)] to-sky-400 transition-[width] duration-300 ease-out"
                style={{ width: `${clampedPercent}%` }}
              />
            ) : (
              <div
                data-testid="model-load-bar-indeterminate"
                className="model-load-bar-indeterminate h-full rounded-full bg-gradient-to-r from-[var(--color-accent)] via-sky-400 to-[var(--color-accent)]"
              />
            )}
          </div>

          <div className="mt-6 flex justify-end">
            <button
              type="button"
              data-testid="cancel-model-load"
              disabled={cancelling}
              onClick={() => {
                setCancelling(true);
                void unloadModel().finally(() => setCancelling(false));
              }}
              className="rounded-xl border border-white/20 px-3.5 py-1.5 text-sm text-white hover:bg-white/10 disabled:opacity-50">
              {cancelling ? "Cancelling…" : "Cancel load"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
