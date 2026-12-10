/**
 * @packageDocumentation
 * Full-screen progress-bar overlay shown while `llama-server` is loading a model.
 */

import { memo, useRef, useState } from "react";
import { useAppStore } from "../store";
import { useFocusTrap } from "../useFocusTrap";

/**
 * Active dialog body mounted only while `serverStatus === "loading"`, avoiding
 * 6 Zustand subscriptions and focus-trap hooks during normal idle/chat operation.
 *
 * @returns The blocking model-loading progress dialog.
 */
function ModelLoadOverlayDialog() {
  const loadProgress = useAppStore((s) => s.loadProgress);
  const loadProgressDetail = useAppStore((s) => s.loadProgressDetail);
  const loadedModel = useAppStore((s) => s.loadedModel);
  const loadedConfig = useAppStore((s) => s.loadedConfig);
  const unloadModel = useAppStore((s) => s.unloadModel);
  const [cancelling, setCancelling] = useState(false);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(dialogRef, true);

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
      className="fixed inset-0 z-[200] flex items-center justify-center bg-black/75 animate-in fade-in px-6"
      role="alertdialog"
      aria-modal="true"
      aria-labelledby="model-load-overlay-title"
      aria-busy="true">
      <div className="w-full max-w-md rounded-2xl border border-white/10 bg-[color:rgba(15,23,42,0.96)] px-8 py-8 shadow-2xl shadow-black/40">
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
                className="h-full w-full origin-left rounded-full bg-gradient-to-r from-[var(--color-accent)] to-sky-400 transition-transform duration-300 ease-out"
                style={{ transform: `scaleX(${clampedPercent / 100})` }}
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

/**
 * Renders a blocking loading-bar overlay while the inference server status is `loading`.
 *
 * Gates all overlay subscriptions behind a single boolean selector so idle and
 * streaming updates never wake this component.
 *
 * @returns The overlay, or `null` when no model load is in progress.
 */
export const ModelLoadOverlay = memo(function ModelLoadOverlay() {
  const isLoading = useAppStore((s) => s.serverStatus === "loading");
  if (!isLoading) {
    return null;
  }
  return <ModelLoadOverlayDialog />;
});
