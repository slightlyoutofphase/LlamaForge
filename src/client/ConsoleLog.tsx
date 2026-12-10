/**
 * @packageDocumentation
 * Provides the interactive debug and server log console.
 */

import { X } from "lucide-react";
import {
  memo,
  useDeferredValue,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useLogStore } from "./logStore";
import { useAppStore } from "./store";
import { useUiStore } from "./uiStore";

const LOG_ROW_HEIGHT = 20;
const LOG_OVERSCAN_ROWS = 12;

/**
 * Isolated leaf component displaying prompt cache and last-request generation stats.
 * Subscribes only to primitive `tokensCached` / `tokensEvaluated` fields so per-token
 * streaming updates to `totalPredicted` and `tokensPerSecond` never re-render this strip.
 *
 * @returns Cache statistics strip, or `null` when no prompt cache stats exist.
 */
const ConsoleCacheStats = memo(function ConsoleCacheStats() {
  const promptCacheStats = useAppStore((state) => state.promptCacheStats);
  const hasGenStats = useAppStore((state) => state.generationStats !== null);
  const lastTokensCached = useAppStore((state) => state.generationStats?.tokensCached ?? 0);
  const lastTokensEvaluated = useAppStore((state) => state.generationStats?.tokensEvaluated ?? 0);

  if (!promptCacheStats) return null;

  return (
    <div className="flex items-center space-x-4 text-[10px] font-mono text-[var(--color-text-secondary)] border-l border-[var(--color-border)] pl-4 h-5">
      <div title="Total prompt tokens processed across this session">
        Prompt tokens processed:{" "}
        <span className="text-[var(--color-text-primary)]">{promptCacheStats.totalEvaluated}</span>
      </div>
      <div title="Total prompt tokens reused from cache across this session">
        Prompt tokens reused from cache:{" "}
        <span className="text-[var(--color-success)]">{promptCacheStats.totalCached}</span>
      </div>
      {hasGenStats && (
        <div className="bg-[var(--color-surface-elevated)] px-1 rounded text-[var(--color-accent)]">
          Last request cache reuse: {lastTokensCached}/{lastTokensEvaluated || "?"} prompt tokens
        </div>
      )}
    </div>
  );
});

/**
 * A slide-over panel displaying real-time server logs and generation stats.
 *
 * @returns The rendered React element, or null if not visible.
 */
export function ConsoleLog() {
  const isConsoleVisible = useUiStore((state) => state.isConsoleVisible);
  if (!isConsoleVisible) return null;
  return <ConsoleLogPanel />;
}

/**
 * Log panel mounted only while the console is open.
 *
 * Keeping the log subscription here avoids filtering the buffer on every server
 * line while the console is hidden.
 *
 * @returns The rendered console panel.
 */
function ConsoleLogPanel() {
  const toggleConsole = useUiStore((state) => state.toggleConsole);
  const logs = useLogStore((state) => state.logs);
  const logStartSeq = useLogStore((state) => state.logStartSeq);
  const clearLogs = useLogStore((state) => state.clearLogs);
  const [filter, setFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const followTailRef = useRef(true);
  const programmaticScrollRef = useRef(false);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(0);

  // Defer logs and logStartSeq together so chunk trims never shift row keys out of sync.
  const logSnapshot = useMemo(() => ({ logs, logStartSeq }), [logs, logStartSeq]);
  const deferredSnapshot = useDeferredValue(logSnapshot);
  const deferredSearch = useDeferredValue(search);

  const isUnfiltered = filter === "ALL" && deferredSearch.length === 0;
  const filteredEntries = useMemo(() => {
    if (isUnfiltered) return null;
    const { logs: sourceLogs, logStartSeq: startSeq } = deferredSnapshot;
    const needle = deferredSearch.toLowerCase();
    const levelNeedle = `[${filter.toLowerCase()}]`;
    const entries: { id: number; text: string }[] = [];
    for (let index = 0; index < sourceLogs.length; index++) {
      const log = sourceLogs[index];
      const text = typeof log === "string" ? log : JSON.stringify(log);
      const lower = text.toLowerCase();
      if (filter !== "ALL" && !lower.includes(levelNeedle)) continue;
      if (needle && !lower.includes(needle)) continue;
      entries.push({ id: startSeq + index, text });
    }
    return entries;
  }, [deferredSearch, deferredSnapshot, filter, isUnfiltered]);

  const totalLogCount = isUnfiltered
    ? deferredSnapshot.logs.length
    : (filteredEntries?.length ?? 0);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;

    /**
     * Measures the current log viewport height for virtualized row calculations.
     *
     * @returns No return value.
     */
    const updateViewportHeight = () => {
      setViewportHeight(viewport.clientHeight);
    };

    updateViewportHeight();

    if (typeof ResizeObserver === "undefined") return;

    const observer = new ResizeObserver(() => {
      updateViewportHeight();
    });
    observer.observe(viewport);
    return () => observer.disconnect();
  }, []);

  const effectiveViewportHeight = viewportHeight || 320;
  const maxScrollTop = Math.max(0, totalLogCount * LOG_ROW_HEIGHT - effectiveViewportHeight);
  const clampedScrollTop = totalLogCount === 0 ? 0 : Math.min(scrollTop, maxScrollTop);

  // Syncs the DOM scroll position after layout without render-time DOM reads.
  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    if (totalLogCount === 0) {
      if (viewport.scrollTop !== 0) {
        programmaticScrollRef.current = true;
        viewport.scrollTop = 0;
      }
      return;
    }
    if (followTailRef.current) {
      programmaticScrollRef.current = true;
      viewport.scrollTop = viewport.scrollHeight;
      if (viewport.scrollHeight > viewport.clientHeight) {
        setScrollTop((prev) => (prev === maxScrollTop ? prev : maxScrollTop));
      }
      return;
    }
    if (viewport.scrollTop > maxScrollTop) {
      programmaticScrollRef.current = true;
      viewport.scrollTop = maxScrollTop;
      setScrollTop((prev) => (prev === maxScrollTop ? prev : maxScrollTop));
    }
  }, [maxScrollTop, totalLogCount]);

  const startIndex = Math.max(0, Math.floor(clampedScrollTop / LOG_ROW_HEIGHT) - LOG_OVERSCAN_ROWS);
  const visibleRowCount =
    Math.ceil(effectiveViewportHeight / LOG_ROW_HEIGHT) + LOG_OVERSCAN_ROWS * 2;
  const endIndex = Math.min(totalLogCount, startIndex + visibleRowCount);

  const visibleLogs: { id: number; text: string }[] = [];
  if (isUnfiltered) {
    const { logs: sourceLogs, logStartSeq: startSeq } = deferredSnapshot;
    for (let index = startIndex; index < endIndex; index++) {
      const log = sourceLogs[index];
      if (log === undefined) continue;
      visibleLogs.push({
        id: startSeq + index,
        text: typeof log === "string" ? log : JSON.stringify(log),
      });
    }
  } else if (filteredEntries) {
    for (let index = startIndex; index < endIndex; index++) {
      const entry = filteredEntries[index];
      if (entry) visibleLogs.push(entry);
    }
  }

  return (
    <div className="h-80 shrink-0 bg-[var(--color-bg)] border-t border-[var(--color-border)] flex flex-col">
      <div className="flex items-center justify-between p-2 border-b border-[var(--color-border)] bg-[var(--color-surface)]">
        <div className="flex items-center space-x-4">
          <h3 className="font-semibold text-sm">System Stream</h3>
          <label htmlFor="logFilter" className="sr-only">
            Filter Logs
          </label>
          <select
            id="logFilter"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            className="bg-[var(--color-surface-elevated)] border border-[var(--color-border)] rounded text-xs px-2 py-1 outline-none text-[var(--color-text-primary)]">
            <option value="ALL">All</option>
            <option value="INFO">INFO</option>
            <option value="WARN">WARN</option>
            <option value="ERROR">ERROR</option>
            <option value="DEBUG">DEBUG</option>
            <option value="SERVER">SERVER</option>
          </select>
          <label htmlFor="logSearch" className="sr-only">
            Search Logs
          </label>
          <input
            id="logSearch"
            type="text"
            placeholder="Search logs..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="bg-[var(--color-surface-elevated)] border border-[var(--color-border)] rounded text-xs px-2 py-1 outline-none text-[var(--color-text-primary)] w-48"
          />
        </div>

        <ConsoleCacheStats />

        <div className="flex items-center space-x-2">
          <button
            type="button"
            className="text-xs text-[var(--color-text-muted)] hover:text-white transition-colors px-2 py-1"
            onClick={clearLogs}>
            Clear
          </button>
          <button
            type="button"
            aria-label="Close console"
            className="p-1 hover:bg-[var(--color-surface-elevated)] rounded transition-colors text-[var(--color-text-muted)] hover:text-white"
            onClick={toggleConsole}>
            <X size={16} />
          </button>
        </div>
      </div>

      <div
        ref={viewportRef}
        onScroll={(event) => {
          const viewport = event.currentTarget;
          const distanceFromBottom =
            viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight;
          const atBottom = distanceFromBottom <= 8;
          if (programmaticScrollRef.current) {
            programmaticScrollRef.current = false;
            if (followTailRef.current && atBottom) {
              return;
            }
          }
          followTailRef.current = atBottom;
          const nextTop = viewport.scrollTop;
          setScrollTop((prev) => (prev === nextTop ? prev : nextTop));
        }}
        className="flex-1 overflow-y-auto font-mono text-[11px] p-2 text-[var(--color-text-secondary)]">
        {totalLogCount === 0 ? (
          <div className="text-center text-[var(--color-text-muted)] italic mt-4">
            No logs match criteria
          </div>
        ) : (
          <div className="relative" style={{ height: `${totalLogCount * LOG_ROW_HEIGHT}px` }}>
            {visibleLogs.map((entry, offset) => {
              const rowIndex = startIndex + offset;
              return (
                <div
                  key={entry.id}
                  data-testid="console-log-row"
                  title={entry.text}
                  className="absolute left-0 right-0 h-5 px-1 -mx-1 rounded hover:bg-[var(--color-surface)] overflow-hidden text-ellipsis whitespace-nowrap"
                  style={{ top: `${rowIndex * LOG_ROW_HEIGHT}px` }}>
                  {entry.text}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
