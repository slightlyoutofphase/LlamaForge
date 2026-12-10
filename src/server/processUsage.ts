/**
 * @packageDocumentation
 * Measures RAM and VRAM consumed by LlamaForge's own processes.
 *
 * System-wide GPU or RAM occupancy from unrelated applications is ignored; only
 * the Bun backend PID and the llama-server process tree are counted.
 */

import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "bun";
import { dlopen, ptr } from "bun:ffi";
import type { AppProcessUsage } from "../shared/types";
import { hasActiveGenerations } from "./generationRegistry";
import { getActiveServerPid, getServerStatus } from "./llamaServer";
import { loadSettings } from "./persistence/settingsRepo";

/** Process-name tokens that identify llama-server in nvidia-smi / tasklist output. */
const LLAMA_SERVER_NAME_PATTERN = /llama[-_]?server/i;

/**
 * A GPU-compute process reported by nvidia-smi or Windows GPU counters.
 */
export interface GpuProcessUsage {
  /** Operating-system process identifier. */
  pid: number;
  /** Executable name when the source included one. */
  processName?: string;
  /** Used GPU memory in bytes, or `null` when the source reported `[N/A]`. */
  memoryBytes: number | null;
}

/**
 * Parses a Windows `tasklist /FO CSV /NH` row into image name, PID, and working set.
 *
 * @param csvLine - One CSV row emitted by Windows `tasklist`.
 * @returns Parsed process row, or `null` when the row cannot be parsed.
 */
export function parseTasklistRow(
  csvLine: string,
): { imageName: string; pid: number; workingSetBytes: number } | null {
  const trimmed = csvLine.trim();
  if (!trimmed) return null;
  const fields: string[] = [];
  let current = "";
  let inQuotes = false;
  for (const char of trimmed) {
    if (char === '"') {
      inQuotes = !inQuotes;
      continue;
    }
    if (char === "," && !inQuotes) {
      fields.push(current.trim());
      current = "";
      continue;
    }
    current += char;
  }
  fields.push(current.trim());
  if (fields.length < 2) return null;
  const imageName = fields[0] ?? "";
  const pid = Number.parseInt(fields[1] ?? "", 10);
  const memField = fields.at(-1);
  if (!memField || !Number.isInteger(pid) || pid <= 0) return null;
  const digits = memField.replace(/[^\d]/g, "");
  if (!digits) return null;
  const kilobytes = Number.parseInt(digits, 10);
  if (!Number.isFinite(kilobytes) || kilobytes < 0) return null;
  return { imageName, pid, workingSetBytes: kilobytes * 1024 };
}

/**
 * Parses `/proc/<pid>/status` `VmRSS` into bytes.
 *
 * @param statusText - Contents of a Linux `/proc/<pid>/status` file.
 * @returns RSS in bytes, or `null` when the field is missing.
 */
export function parseProcStatusRssBytes(statusText: string): number | null {
  const match = statusText.match(/^VmRSS:\s+(\d+)\s+kB/m);
  if (!match?.[1]) return null;
  const kilobytes = Number.parseInt(match[1], 10);
  if (!Number.isFinite(kilobytes) || kilobytes < 0) return null;
  return kilobytes * 1024;
}

/**
 * Parses a GPU-memory quantity that may include a unit suffix or `[N/A]`.
 *
 * @param raw - Memory field from nvidia-smi CSV or process table output.
 * @returns Memory in bytes, or `null` when the value is missing / not applicable.
 */
export function parseGpuMemoryBytes(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed || /^\[?\s*n\/a\s*\]?$/i.test(trimmed)) return null;
  const match = trimmed.match(/^([\d.,]+)\s*(GiB|MiB|KiB|GB|MB|KB|B)?$/i);
  if (!match?.[1]) return null;
  const amount = Number.parseFloat(match[1].replace(/,/g, ""));
  if (!Number.isFinite(amount) || amount < 0) return null;
  const unit = (match[2] ?? "MiB").toLowerCase();
  if (unit === "gib" || unit === "gb") return amount * 1024 * 1024 * 1024;
  if (unit === "kib" || unit === "kb") return amount * 1024;
  if (unit === "b") return amount;
  return amount * 1024 * 1024;
}

/**
 * Parses the parent process ID (field 4) from a Linux `/proc/<pid>/stat` line.
 *
 * Uses `lastIndexOf(")")` to skip the executable `comm` field safely even when
 * the process name contains spaces or nested parentheses.
 *
 * @param statText - Single-line contents of `/proc/<pid>/stat`.
 * @returns Parent PID, or `null` when malformed.
 */
export function parseLinuxProcStatPpid(statText: string): number | null {
  const closeParen = statText.lastIndexOf(")");
  if (closeParen < 0) return null;
  const afterComm = statText.slice(closeParen + 1).trim();
  if (!afterComm) return null;
  const parts = afterComm.split(/\s+/);
  // parts[0] = state (e.g. "S"), parts[1] = ppid
  const ppid = Number.parseInt(parts[1] ?? "", 10);
  return Number.isInteger(ppid) && ppid >= 0 ? ppid : null;
}

/**
 * Parses one Linux `/proc/<pid>/fdinfo/<fd>` file for DRM GPU VRAM usage.
 *
 * Supports standard `drm-memory-vram:` (AMD `amdgpu`) as well as
 * `drm-resident-vram*:` (Intel `xe`/`i915`) lines and extracts the
 * `drm-driver` + `drm-client-id` identity so shared DRM file descriptors
 * within the same process are not double-counted.
 *
 * @param fdinfoText - Contents of a `/proc/<pid>/fdinfo/<fd>` entry.
 * @returns Client deduplication key and VRAM bytes, or `null` when not a DRM VRAM FD.
 */
export function parseLinuxDrmFdinfo(
  fdinfoText: string,
): { clientKey: string | null; vramBytes: number } | null {
  if (!fdinfoText.includes("drm-")) return null;
  let driver = "";
  let clientId = "";
  let explicitVramBytes: number | null = null;
  let residentVramBytes = 0;
  let sawResidentVram = false;

  for (const line of fdinfoText.split(/\r?\n/)) {
    const colon = line.indexOf(":");
    if (colon <= 0) continue;
    const key = line.slice(0, colon).trim().toLowerCase();
    const value = line.slice(colon + 1).trim();
    if (key === "drm-driver") {
      driver = value.toLowerCase();
    } else if (key === "drm-client-id") {
      clientId = value;
    } else if (key === "drm-memory-vram") {
      const parsed = parseGpuMemoryBytes(value);
      if (parsed !== null) {
        explicitVramBytes = (explicitVramBytes ?? 0) + parsed;
      }
    } else if (key.startsWith("drm-resident-vram")) {
      const parsed = parseGpuMemoryBytes(value);
      if (parsed !== null) {
        residentVramBytes += parsed;
        sawResidentVram = true;
      }
    }
  }

  const vramBytes = explicitVramBytes ?? (sawResidentVram ? residentVramBytes : null);
  if (vramBytes === null) return null;
  const clientKey = clientId ? (driver ? `${driver}:${clientId}` : clientId) : null;
  return { clientKey, vramBytes };
}

/**
 * One row parsed from macOS `ps -o pid=,ppid=,rss= -ax`.
 */
export interface DarwinPsRecord {
  /** Operating-system process identifier. */
  pid: number;
  /** Parent process identifier. */
  parentPid: number;
  /** Resident set size in bytes. */
  rssBytes: number;
}

/**
 * Parses output from `ps -o pid=,ppid=,rss= -ax` on macOS into structured records.
 *
 * @param psOutput - Raw stdout from `ps`.
 * @returns Parsed process records with RSS converted from KiB to bytes.
 */
export function parseDarwinPsSnapshot(psOutput: string): DarwinPsRecord[] {
  const records: DarwinPsRecord[] = [];
  for (const line of psOutput.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(/\s+/);
    if (parts.length < 3) continue;
    const pid = Number.parseInt(parts[0] ?? "", 10);
    const parentPid = Number.parseInt(parts[1] ?? "", 10);
    const rssKb = Number.parseInt(parts[2] ?? "", 10);
    if (!Number.isInteger(pid) || pid <= 0) continue;
    records.push({
      pid,
      parentPid: Number.isInteger(parentPid) && parentPid > 0 ? parentPid : 0,
      rssBytes: Number.isFinite(rssKb) && rssKb > 0 ? rssKb * 1024 : 0,
    });
  }
  return records;
}

/**
 * Expands a macOS process tree and RSS lookup map from one batched `ps` snapshot.
 *
 * @param records - Parsed rows from {@link parseDarwinPsSnapshot}.
 * @param rootPid - Root process identifier to expand.
 * @returns Descendant PIDs and RSS-by-PID map.
 */
export function summarizeDarwinPsSnapshot(
  records: readonly DarwinPsRecord[],
  rootPid: number,
): { treePids: number[]; rssByPid: Map<number, number> } {
  const rssByPid = new Map<number, number>();
  const children = new Map<number, number[]>();
  for (const record of records) {
    rssByPid.set(record.pid, record.rssBytes);
    const list = children.get(record.parentPid);
    if (list) list.push(record.pid);
    else children.set(record.parentPid, [record.pid]);
  }
  const treePids: number[] = [];
  const seen = new Set<number>();
  const queue = [rootPid];
  while (queue.length > 0) {
    const pid = queue.shift();
    if (pid === undefined || seen.has(pid)) continue;
    seen.add(pid);
    treePids.push(pid);
    for (const child of children.get(pid) ?? []) queue.push(child);
  }
  return { treePids, rssByPid };
}

/**
 * Returns whether a process name belongs to llama-server.
 *
 * @param processName - Executable or command name.
 * @returns `true` when the name identifies llama-server.
 */
export function isLlamaServerProcessName(processName: string | undefined): boolean {
  if (!processName) return false;
  const base = path.basename(processName.replace(/\\/g, "/"));
  return LLAMA_SERVER_NAME_PATTERN.test(base);
}

/**
 * Parses nvidia-smi compute-app CSV rows, including process names and `[N/A]` memory.
 *
 * Accepts both `pid,used_gpu_memory` and `pid,process_name,used_gpu_memory`.
 *
 * @param csv - Raw nvidia-smi CSV.
 * @returns Parsed compute-app rows.
 */
export function parseNvidiaSmiComputeAppRows(csv: string): GpuProcessUsage[] {
  const rows: GpuProcessUsage[] = [];
  for (const line of csv.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || /^pid\b/i.test(trimmed)) continue;
    const parts = trimmed.split(",").map((part) => part.trim());
    if (parts.length < 2) continue;
    const pid = Number.parseInt(parts[0] ?? "", 10);
    if (!Number.isInteger(pid) || pid <= 0) continue;
    if (parts.length >= 3) {
      const processName = parts[1];
      rows.push({
        pid,
        ...(processName !== undefined ? { processName } : {}),
        memoryBytes: parseGpuMemoryBytes(parts[parts.length - 1] ?? ""),
      });
      continue;
    }
    rows.push({
      pid,
      memoryBytes: parseGpuMemoryBytes(parts[1] ?? ""),
    });
  }
  return rows;
}

/**
 * Parses the `Processes` table from a default `nvidia-smi` text dump.
 *
 * WDDM drivers often report `[N/A]` from `--query-compute-apps` while still
 * printing a MiB value (or at least a PID) in the interactive table.
 *
 * @param text - Full `nvidia-smi` stdout.
 * @returns Parsed process rows.
 */
export function parseNvidiaSmiProcessTable(text: string): GpuProcessUsage[] {
  const rows: GpuProcessUsage[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.includes("|") || /GPU\s+Memory|Processes:|===/.test(line)) continue;
    const match = line.match(
      /\|\s*\S+\s+\S+\s+\S+\s+(\d+)\s+(?:C\s*\+\s*G|[CG])\s+(\S.*?)\s+([\d.,]+)\s*MiB/i,
    );
    if (!match?.[1]) continue;
    const pid = Number.parseInt(match[1], 10);
    if (!Number.isInteger(pid) || pid <= 0) continue;
    const processName = match[2]?.trim();
    rows.push({
      pid,
      ...(processName ? { processName } : {}),
      memoryBytes: parseGpuMemoryBytes(`${match[3] ?? ""} MiB`),
    });
  }
  return rows;
}

/**
 * Parses `Get-Counter '\GPU Process Memory(*)\Local Usage'` samples formatted as
 * `pid_<id> <bytes>` lines.
 *
 * @param counterText - One process sample per line.
 * @returns Map of PID to GPU-local memory in bytes.
 */
export function parseWindowsGpuProcessMemory(counterText: string): Map<number, number> {
  const usage = new Map<number, number>();
  for (const line of counterText.split(/\r?\n/)) {
    const match = line.trim().match(/pid_(\d+)\S*\s+([\d.]+)/i);
    if (!match?.[1] || !match[2]) continue;
    const pid = Number.parseInt(match[1], 10);
    const bytes = Number.parseFloat(match[2]);
    if (!Number.isInteger(pid) || pid <= 0 || !Number.isFinite(bytes) || bytes < 0) continue;
    usage.set(pid, (usage.get(pid) ?? 0) + bytes);
  }
  return usage;
}

/**
 * Sums GPU memory for PIDs that belong to LlamaForge, including name-based matches
 * when active owned PIDs exist and multi-GPU tensor-split rows that share the same
 * PID across multiple devices.
 *
 * When `ownedPids` is empty (idle server), returns `0` so foreign `llama-server`
 * processes are never attributed to LlamaForge.
 *
 * @param rows - GPU process samples.
 * @param ownedPids - Process identifiers in the LlamaForge tree.
 * @param matchByLlamaName - Whether to also match by `llama-server` executable name when `ownedPids` is non-empty.
 * @returns Attributed VRAM in bytes.
 */
export function attributeGpuMemoryBytes(
  rows: GpuProcessUsage[],
  ownedPids: Set<number>,
  matchByLlamaName = true,
): number {
  if (ownedPids.size === 0) return 0;
  let total = 0;
  for (const row of rows) {
    const owned =
      ownedPids.has(row.pid) || (matchByLlamaName && isLlamaServerProcessName(row.processName));
    if (!owned || row.memoryBytes === null) continue;
    total += row.memoryBytes;
  }
  return total;
}

/**
 * One Windows process row from `Get-CimInstance Win32_Process`.
 */
export interface WindowsProcessRecord {
  /** Process identifier. */
  pid: number;
  /** Parent process identifier. `0` when the snapshot omitted it. */
  parentPid: number;
  /** Executable image name, such as `llama-server.exe`. */
  name: string;
  /** Working set in bytes. */
  workingSetBytes: number;
}

/**
 * Tree and llama-server totals derived from one Windows process snapshot.
 */
export interface WindowsProcessSnapshotSummary {
  /** Root PID plus every descendant found in the snapshot. */
  treePids: number[];
  /** Working set bytes for every PID in the snapshot. */
  rssByPid: Map<number, number>;
  /** `llama-server` processes and their working sets. */
  llamaServer: Map<number, number>;
  /** Sum of working sets for {@link WindowsProcessSnapshotSummary.treePids}. */
  treeRssBytes: number;
}

/**
 * Parses `ConvertTo-Json` output from a Win32_Process listing.
 *
 * PowerShell emits one object when only one process matches and an array otherwise.
 *
 * @param jsonText - Compressed JSON from `Get-CimInstance Win32_Process`.
 * @returns Process rows. Invalid JSON yields an empty list.
 */
export function parseWindowsProcessSnapshot(jsonText: string): WindowsProcessRecord[] {
  const trimmed = jsonText.trim();
  if (!trimmed) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return [];
  }
  const rows = Array.isArray(parsed) ? parsed : [parsed];
  const records: WindowsProcessRecord[] = [];
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const record = row as Record<string, unknown>;
    const pid = Number(record["ProcessId"]);
    const parentPid = Number(record["ParentProcessId"]);
    const name = typeof record["Name"] === "string" ? record["Name"] : "";
    const workingSet = Number(record["WorkingSetSize"]);
    if (!Number.isInteger(pid) || pid <= 0 || !name) continue;
    records.push({
      pid,
      parentPid: Number.isInteger(parentPid) && parentPid > 0 ? parentPid : 0,
      name,
      workingSetBytes: Number.isFinite(workingSet) && workingSet > 0 ? workingSet : 0,
    });
  }
  return records;
}

/**
 * Builds a process tree and llama-server totals from one Windows process snapshot.
 *
 * @param records - Parsed Win32_Process rows.
 * @param rootPid - Root process to expand, or `null` when only name matches matter.
 * @returns Descendant PIDs, working sets, and llama-server rows.
 */
export function summarizeWindowsProcessSnapshot(
  records: readonly WindowsProcessRecord[],
  rootPid: number | null,
): WindowsProcessSnapshotSummary {
  const rssByPid = new Map<number, number>();
  const children = new Map<number, number[]>();
  const llamaServer = new Map<number, number>();
  for (const record of records) {
    rssByPid.set(record.pid, record.workingSetBytes);
    const siblings = children.get(record.parentPid);
    if (siblings) siblings.push(record.pid);
    else children.set(record.parentPid, [record.pid]);
    if (isLlamaServerProcessName(record.name)) {
      llamaServer.set(record.pid, record.workingSetBytes);
    }
  }

  const treePids: number[] = [];
  if (rootPid !== null && Number.isInteger(rootPid) && rootPid > 0) {
    const seen = new Set<number>();
    const queue = [rootPid];
    while (queue.length > 0) {
      const pid = queue.shift();
      if (pid === undefined || seen.has(pid)) continue;
      seen.add(pid);
      treePids.push(pid);
      for (const child of children.get(pid) ?? []) queue.push(child);
    }
  }

  let treeRssBytes = 0;
  for (const pid of treePids) treeRssBytes += rssByPid.get(pid) ?? 0;
  return { treePids, rssByPid, llamaServer, treeRssBytes };
}

/** Epoch ms until which the Windows GPU-counter fallback backs off after finding no owned GPU memory. */
let windowsGpuCounterRetryAt = 0;
const WINDOWS_GPU_COUNTER_BACKOFF_MS = 60_000;
/**
 * Remembers an `nvidia-smi` executable path whose `--query-compute-apps` CSV
 * returned `[N/A]` memory while the full process table succeeded (Windows WDDM),
 * avoiding a wasted extra `nvidia-smi` spawn on every poll.
 */
let nvidiaSmiPreferTablePath: string | null = null;
/**
 * Remembers an `nvidia-smi` executable path that failed to spawn (e.g. `ENOENT`
 * on AMD/Intel/CPU-only machines) so subsequent polls skip spawning it.
 */
let nvidiaSmiUnavailablePath: string | null = null;
/** Records each command `execQuiet` launches. Tests use this to count PowerShell and tasklist. */
let processSpawnObserver: ((command: readonly string[]) => void) | null = null;
/** Allows tests to disable native FFI snapshots in order to exercise subprocess fallbacks. */
let nativeProcessSnapshotEnabled = true;

/**
 * Enables or disables native `bun:ffi` process snapshots (Windows `kernel32.dll`
 * and macOS `libSystem.B.dylib`). Intended for tests exercising fallback paths.
 *
 * @param enabled - Whether native FFI snapshots should be attempted first.
 * @returns No return value.
 * @internal
 */
export function __setNativeProcessSnapshotEnabled(enabled: boolean): void {
  nativeProcessSnapshotEnabled = enabled;
}

/**
 * Records every process launched while sampling RAM and VRAM.
 *
 * @param observer - Callback invoked with the command argv, or `null` to stop recording.
 * @returns No return value.
 * @internal
 */
export function __setProcessSpawnObserver(
  observer: ((command: readonly string[]) => void) | null,
): void {
  processSpawnObserver = observer;
}

/**
 * Clears the remembered Windows GPU-counter backoff and `nvidia-smi` probes. Intended for tests.
 *
 * @returns No return value.
 * @internal
 */
export function __resetWindowsGpuCounterCache(): void {
  windowsGpuCounterRetryAt = 0;
  nvidiaSmiPreferTablePath = null;
  nvidiaSmiUnavailablePath = null;
}

// ---------------------------------------------------------------------------
// Native Windows telemetry via bun:ffi (kernel32.dll) — zero subprocesses
// ---------------------------------------------------------------------------

/** `TH32CS_SNAPPROCESS` flag for `CreateToolhelp32Snapshot`. */
const TH32CS_SNAPPROCESS = 0x00000002;
/** `PROCESS_QUERY_LIMITED_INFORMATION` — sufficient for `K32GetProcessMemoryInfo` without elevation. */
const PROCESS_QUERY_LIMITED_INFORMATION = 0x1000;
/** Size of 64-bit Win32 `PROCESSENTRY32` (`dwSize@0`, `th32ProcessID@8`, `th32ParentProcessID@32`). */
const WIN32_PROCESSENTRY32_BYTES = 304;
const WIN32_PE32_PID_OFFSET = 8;
const WIN32_PE32_PPID_OFFSET = 32;
/** Size of 64-bit Win32 `PROCESS_MEMORY_COUNTERS` (`cb@0`, `WorkingSetSize@16`). */
const WIN32_PMC_BYTES = 72;
const WIN32_PMC_WORKING_SET_OFFSET = 16;
/** 64-bit Win32 `INVALID_HANDLE_VALUE` (`(HANDLE)-1`). */
const WIN32_INVALID_HANDLE = 0xffffffffffffffffn;

interface Win32TelemetryLib {
  symbols: {
    CreateToolhelp32Snapshot: (flags: number, th32ProcessId: number) => bigint;
    Process32First: (snapshot: bigint, entry: unknown) => number;
    Process32Next: (snapshot: bigint, entry: unknown) => number;
    OpenProcess: (access: number, inheritHandle: number, pid: number) => bigint;
    K32GetProcessMemoryInfo: (processHandle: bigint, counters: unknown, cb: number) => number;
    CloseHandle: (handle: bigint) => number;
  };
}

let win32TelemetryLib: Win32TelemetryLib | null | undefined;

/**
 * Lazily opens `kernel32.dll` for zero-subprocess process tree and working-set
 * sampling on 64-bit Windows (`x64` / `arm64`).
 *
 * @returns Bound library symbols, or `null` when unavailable.
 */
function loadWin32TelemetryLib(): Win32TelemetryLib | null {
  if (win32TelemetryLib !== undefined) return win32TelemetryLib;
  if (process.platform !== "win32" || (process.arch !== "x64" && process.arch !== "arm64")) {
    win32TelemetryLib = null;
    return null;
  }
  try {
    win32TelemetryLib = dlopen("kernel32.dll", {
      CreateToolhelp32Snapshot: { args: ["u32", "u32"], returns: "u64" },
      Process32First: { args: ["u64", "ptr"], returns: "i32" },
      Process32Next: { args: ["u64", "ptr"], returns: "i32" },
      OpenProcess: { args: ["u32", "i32", "u32"], returns: "u64" },
      K32GetProcessMemoryInfo: { args: ["u64", "ptr", "u32"], returns: "i32" },
      CloseHandle: { args: ["u64"], returns: "i32" },
    }) as unknown as Win32TelemetryLib;
    return win32TelemetryLib;
  } catch {
    win32TelemetryLib = null;
    return null;
  }
}

/**
 * Returns whether a 64-bit Win32 `HANDLE` represents an open kernel handle.
 *
 * @param handle - Unsigned 64-bit handle returned by kernel32.
 * @returns `true` when neither `NULL` (`0n`) nor `INVALID_HANDLE_VALUE`.
 */
function isValidWin32Handle(handle: bigint): boolean {
  return handle !== 0n && handle !== WIN32_INVALID_HANDLE;
}

/**
 * Samples the descendant PID tree and per-PID WorkingSetSize on Windows directly
 * via `kernel32.dll` (`CreateToolhelp32Snapshot` + `K32GetProcessMemoryInfo`)
 * without spawning PowerShell or `tasklist`.
 *
 * @param rootPid - Root `llama-server` PID to expand.
 * @param selfPid - Current Bun PID (skipped for `OpenProcess` because `process.memoryUsage().rss` is used).
 * @returns Tree PIDs and working-set bytes per PID, or `null` if FFI sampling failed.
 */
function sampleWindowsProcessTreeNative(
  rootPid: number,
  selfPid: number,
): { treePids: number[]; rssByPid: Map<number, number> } | null {
  if (!nativeProcessSnapshotEnabled) return null;
  const lib = loadWin32TelemetryLib();
  if (!lib) return null;

  const snapshot = lib.symbols.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (!isValidWin32Handle(snapshot)) return null;

  const children = new Map<number, number[]>();
  try {
    const entryBuf = new Uint8Array(WIN32_PROCESSENTRY32_BYTES);
    const entryView = new DataView(entryBuf.buffer);
    const entryPtr = ptr(entryBuf);
    entryView.setUint32(0, WIN32_PROCESSENTRY32_BYTES, true);

    let hasEntry = lib.symbols.Process32First(snapshot, entryPtr) !== 0;
    if (!hasEntry) return null;
    while (hasEntry) {
      const pid = entryView.getUint32(WIN32_PE32_PID_OFFSET, true);
      const ppid = entryView.getUint32(WIN32_PE32_PPID_OFFSET, true);
      if (pid > 0) {
        const list = children.get(ppid);
        if (list) list.push(pid);
        else children.set(ppid, [pid]);
      }
      entryView.setUint32(0, WIN32_PROCESSENTRY32_BYTES, true);
      hasEntry = lib.symbols.Process32Next(snapshot, entryPtr) !== 0;
    }
  } finally {
    lib.symbols.CloseHandle(snapshot);
  }

  const treePids: number[] = [];
  const seen = new Set<number>();
  const queue = [rootPid];
  while (queue.length > 0) {
    const pid = queue.shift();
    if (pid === undefined || seen.has(pid)) continue;
    seen.add(pid);
    treePids.push(pid);
    for (const child of children.get(pid) ?? []) queue.push(child);
  }

  const rssByPid = new Map<number, number>();
  const pmcBuf = new Uint8Array(WIN32_PMC_BYTES);
  const pmcView = new DataView(pmcBuf.buffer);
  const pmcPtr = ptr(pmcBuf);

  for (const pid of treePids) {
    if (pid === selfPid) continue;
    const procHandle = lib.symbols.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
    if (!isValidWin32Handle(procHandle)) continue;
    try {
      pmcView.setUint32(0, WIN32_PMC_BYTES, true);
      const ok = lib.symbols.K32GetProcessMemoryInfo(procHandle, pmcPtr, WIN32_PMC_BYTES);
      if (ok !== 0) {
        const workingSet = Number(pmcView.getBigUint64(WIN32_PMC_WORKING_SET_OFFSET, true));
        if (Number.isFinite(workingSet) && workingSet > 0) {
          rssByPid.set(pid, workingSet);
        }
      }
    } finally {
      lib.symbols.CloseHandle(procHandle);
    }
  }

  return { treePids, rssByPid };
}

// ---------------------------------------------------------------------------
// Native macOS telemetry via bun:ffi (libSystem.B.dylib / libproc)
// ---------------------------------------------------------------------------

/** `RUSAGE_INFO_V2` flavor for `proc_pid_rusage` (`<sys/resource.h>`). */
const DARWIN_RUSAGE_INFO_V2 = 2;
/** Oversized zeroed buffer covering `struct rusage_info_v2` (296 bytes on arm64/x64). */
const DARWIN_RUSAGE_INFO_BYTES = 512;
/** Offset of `uint64_t ri_resident_size` in `struct rusage_info_v2`. */
const DARWIN_RI_RESIDENT_SIZE_OFFSET = 64;
/** Offset of `uint64_t ri_phys_footprint` in `struct rusage_info_v2`. */
const DARWIN_RI_PHYS_FOOTPRINT_OFFSET = 72;

interface DarwinTelemetryLib {
  symbols: {
    proc_listchildpids: (ppid: number, buffer: unknown, bufferSize: number) => number;
    proc_pid_rusage: (pid: number, flavor: number, buffer: unknown) => number;
  };
}

let darwinTelemetryLib: DarwinTelemetryLib | null | undefined;

/**
 * Lazily opens `libSystem.B.dylib` on macOS for zero-subprocess process tree
 * and resident-memory inspection via `libproc`.
 *
 * @returns Bound library symbols, or `null` when unavailable.
 */
function loadDarwinTelemetryLib(): DarwinTelemetryLib | null {
  if (darwinTelemetryLib !== undefined) return darwinTelemetryLib;
  if (process.platform !== "darwin") {
    darwinTelemetryLib = null;
    return null;
  }
  try {
    darwinTelemetryLib = dlopen("libSystem.B.dylib", {
      proc_listchildpids: { args: ["i32", "ptr", "i32"], returns: "i32" },
      proc_pid_rusage: { args: ["i32", "i32", "ptr"], returns: "i32" },
    }) as unknown as DarwinTelemetryLib;
    return darwinTelemetryLib;
  } catch {
    darwinTelemetryLib = null;
    return null;
  }
}

/**
 * Samples the descendant PID tree and per-PID resident memory on macOS directly
 * via `libproc` (`proc_listchildpids` + `proc_pid_rusage`) with zero subprocesses.
 *
 * @param rootPid - Root `llama-server` PID to expand.
 * @param selfPid - Current Bun PID (skipped because `process.memoryUsage().rss` is used).
 * @returns Tree PIDs and RSS bytes per PID, or `null` when FFI is unavailable.
 */
function sampleDarwinProcessTreeNative(
  rootPid: number,
  selfPid: number,
): { treePids: number[]; rssByPid: Map<number, number> } | null {
  if (!nativeProcessSnapshotEnabled) return null;
  const lib = loadDarwinTelemetryLib();
  if (!lib) return null;

  const treePids: number[] = [];
  const seen = new Set<number>();
  const queue = [rootPid];

  while (queue.length > 0) {
    const pid = queue.shift();
    if (pid === undefined || seen.has(pid)) continue;
    seen.add(pid);
    treePids.push(pid);

    const neededBytes = lib.symbols.proc_listchildpids(pid, null, 0);
    if (neededBytes <= 0) continue;
    const capacity = Math.ceil(neededBytes / 4) + 16;
    const pidArray = new Int32Array(capacity);
    const writtenBytes = lib.symbols.proc_listchildpids(pid, ptr(pidArray), pidArray.byteLength);
    if (writtenBytes <= 0) continue;
    const count = Math.min(pidArray.length, Math.floor(writtenBytes / 4));
    for (let i = 0; i < count; i++) {
      const childPid = pidArray[i];
      if (childPid !== undefined && childPid > 0 && !seen.has(childPid)) {
        queue.push(childPid);
      }
    }
  }

  const rssByPid = new Map<number, number>();
  const rusageBuf = new Uint8Array(DARWIN_RUSAGE_INFO_BYTES);
  const rusageView = new DataView(rusageBuf.buffer);
  const rusagePtr = ptr(rusageBuf);

  for (const pid of treePids) {
    if (pid === selfPid) continue;
    rusageBuf.fill(0);
    const rc = lib.symbols.proc_pid_rusage(pid, DARWIN_RUSAGE_INFO_V2, rusagePtr);
    if (rc !== 0) continue;
    const resident = Number(rusageView.getBigUint64(DARWIN_RI_RESIDENT_SIZE_OFFSET, true));
    const footprint = Number(rusageView.getBigUint64(DARWIN_RI_PHYS_FOOTPRINT_OFFSET, true));
    const bytes = resident > 0 ? resident : footprint;
    if (Number.isFinite(bytes) && bytes > 0) {
      rssByPid.set(pid, bytes);
    }
  }

  return { treePids, rssByPid };
}

/**
 * Batched macOS fallback when `libSystem.B.dylib` FFI is unavailable: gathers
 * the entire process tree and RSS table in a single `ps` invocation.
 *
 * @param rootPid - Root `llama-server` PID to expand.
 * @returns Tree PIDs and RSS bytes per PID, or `null` if `ps` produced no output.
 */
async function sampleDarwinProcessTreeBatched(
  rootPid: number,
): Promise<{ treePids: number[]; rssByPid: Map<number, number> } | null> {
  const output = await execQuiet(["ps", "-o", "pid=,ppid=,rss=", "-ax"]);
  const records = parseDarwinPsSnapshot(output);
  if (records.length === 0) return null;
  return summarizeDarwinPsSnapshot(records, rootPid);
}

// ---------------------------------------------------------------------------
// Linux /proc DRM fdinfo VRAM fallback (AMD amdgpu / Intel xe & i915)
// ---------------------------------------------------------------------------

/**
 * Reads per-process GPU VRAM from Linux `/proc/<pid>/fdinfo/*` when `nvidia-smi`
 * is absent or reports no owned GPU memory (covers AMD ROCm/Vulkan and Intel Arc).
 *
 * Deduplicates shared DRM file descriptors by `drm-driver` + `drm-client-id` per PID.
 *
 * @param ownedPids - Process identifiers belonging to LlamaForge.
 * @returns Total attributed VRAM in bytes across owned PIDs.
 */
async function collectLinuxDrmFdinfoVramBytes(ownedPids: ReadonlySet<number>): Promise<number> {
  if (process.platform !== "linux" || ownedPids.size === 0) return 0;
  let totalVram = 0;

  await Promise.all(
    [...ownedPids].map(async (pid) => {
      try {
        const fdinfoDir = `/proc/${pid}/fdinfo`;
        const fdNames = await fs.readdir(fdinfoDir);
        const seenClients = new Map<string, number>();
        let anonymousVram = 0;

        // Read fdinfo files in bounded concurrent chunks so large FD tables don't exhaust EMFILE.
        const CHUNK_SIZE = 32;
        for (let i = 0; i < fdNames.length; i += CHUNK_SIZE) {
          const chunk = fdNames.slice(i, i + CHUNK_SIZE);
          const parsedChunk = await Promise.all(
            chunk.map(async (fdName) => {
              try {
                const text = await Bun.file(`${fdinfoDir}/${fdName}`).text();
                return parseLinuxDrmFdinfo(text);
              } catch {
                return null;
              }
            }),
          );
          for (const entry of parsedChunk) {
            if (!entry || entry.vramBytes <= 0) continue;
            if (entry.clientKey) {
              const prev = seenClients.get(entry.clientKey) ?? 0;
              if (entry.vramBytes > prev) {
                seenClients.set(entry.clientKey, entry.vramBytes);
              }
            } else {
              anonymousVram += entry.vramBytes;
            }
          }
        }

        for (const bytes of seenClients.values()) {
          totalVram += bytes;
        }
        totalVram += anonymousVram;
      } catch {
        // Process may have exited or fdinfo may be unreadable.
      }
    }),
  );

  return totalVram;
}

/**
 * Loads every Windows process in one PowerShell query.
 *
 * @param powershellPath - PowerShell executable from settings.
 * @returns Parsed process rows. An empty list means the query failed.
 */
async function loadWindowsProcessRecords(powershellPath: string): Promise<WindowsProcessRecord[]> {
  const output = await execQuiet([
    powershellPath,
    "-NoProfile",
    "-Command",
    "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,WorkingSetSize | ConvertTo-Json -Compress",
  ]);
  return parseWindowsProcessSnapshot(output);
}

/**
 * Executes a command and returns stdout along with its exit status.
 *
 * @param command - Executable path and arguments.
 * @param timeoutMs - Wall-clock limit before the process is killed.
 * @returns Captured standard output and exit code (`null` on spawn error or timeout).
 */
async function execQuietWithStatus(
  command: string[],
  timeoutMs = 8000,
): Promise<{ stdout: string; exitCode: number | null }> {
  processSpawnObserver?.(command);
  try {
    const proc = spawn(command, {
      stdout: "pipe",
      stderr: "pipe",
      windowsHide: true,
    });
    let timedOut = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const timeout = setTimeout(() => {
      timedOut = true;
      try {
        proc.kill();
      } catch {
        // Process may have already exited.
      }
      killTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // Process may have already exited.
        }
      }, 1000);
    }, timeoutMs);
    try {
      const [stdout, , exitCode] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
      return { stdout, exitCode: timedOut ? null : exitCode };
    } finally {
      clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
    }
  } catch {
    return { stdout: "", exitCode: null };
  }
}

/**
 * Executes a command and returns stdout, treating launch failures as empty output.
 *
 * Stderr is drained in parallel so nvidia-smi cannot deadlock on a full pipe.
 * Non-zero exit codes still return stdout because nvidia-smi often prints a
 * usable table while exiting with a warning status.
 *
 * @param command - Executable path and arguments.
 * @param timeoutMs - Wall-clock limit before the process is killed.
 * @returns Captured standard output, or an empty string on failure.
 */
async function execQuiet(command: string[], timeoutMs = 8000): Promise<string> {
  return (await execQuietWithStatus(command, timeoutMs)).stdout;
}

/**
 * Reads the resident set size of a single process.
 *
 * @param pid - Target process identifier.
 * @returns RSS in bytes, or `0` when the process cannot be inspected.
 */
async function readProcessRssBytes(pid: number): Promise<number> {
  if (!Number.isInteger(pid) || pid <= 0) return 0;
  try {
    if (process.platform === "linux") {
      const status = await Bun.file(`/proc/${pid}/status`).text();
      return parseProcStatusRssBytes(status) ?? 0;
    }
    if (process.platform === "darwin") {
      const output = await execQuiet(["ps", "-o", "rss=", "-p", String(pid)]);
      const kilobytes = Number.parseInt(output.trim(), 10);
      return Number.isFinite(kilobytes) && kilobytes > 0 ? kilobytes * 1024 : 0;
    }
    const output = await execQuiet(["tasklist", "/FI", `PID eq ${pid}`, "/FO", "CSV", "/NH"]);
    for (const line of output.split(/\r?\n/)) {
      const parsed = parseTasklistRow(line);
      if (parsed !== null) return parsed.workingSetBytes;
    }
  } catch {
    // Process may have exited between sampling and inspection.
  }
  return 0;
}

/**
 * Fallback Linux process-tree scan reading `/proc/<pid>/stat` concurrently when
 * `/proc/<pid>/task/<tid>/children` is unavailable on the host kernel.
 *
 * @param rootPid - Root process identifier to expand.
 * @returns Discovered descendant PIDs including `rootPid`.
 */
async function collectLinuxProcessTreeViaProcStat(rootPid: number): Promise<number[]> {
  try {
    const entries = await fs.readdir("/proc");
    const numericPids: number[] = [];
    for (const name of entries) {
      if (/^\d+$/.test(name)) {
        const pid = Number.parseInt(name, 10);
        if (Number.isInteger(pid) && pid > 0) numericPids.push(pid);
      }
    }
    const children = new Map<number, number[]>();
    const CHUNK_SIZE = 64;
    for (let i = 0; i < numericPids.length; i += CHUNK_SIZE) {
      const chunk = numericPids.slice(i, i + CHUNK_SIZE);
      const pairs = await Promise.all(
        chunk.map(async (pid) => {
          try {
            const statText = await Bun.file(`/proc/${pid}/stat`).text();
            const ppid = parseLinuxProcStatPpid(statText);
            return ppid !== null ? ([pid, ppid] as const) : null;
          } catch {
            return null;
          }
        }),
      );
      for (const pair of pairs) {
        if (!pair) continue;
        const [pid, ppid] = pair;
        const list = children.get(ppid);
        if (list) list.push(pid);
        else children.set(ppid, [pid]);
      }
    }
    const seen = new Set<number>();
    const queue = [rootPid];
    while (queue.length > 0) {
      const pid = queue.shift();
      if (pid === undefined || seen.has(pid)) continue;
      seen.add(pid);
      for (const child of children.get(pid) ?? []) queue.push(child);
    }
    return [...seen];
  } catch {
    return [rootPid];
  }
}

/**
 * Lists direct child PIDs of a parent process.
 *
 * @param parentPid - Parent process identifier.
 * @param powershellPath - PowerShell executable used on Windows.
 * @returns Child process identifiers, or `null` on Linux when `task/<tid>/children` is unsupported.
 */
async function listChildPids(parentPid: number, powershellPath: string): Promise<number[] | null> {
  if (process.platform === "linux") {
    try {
      const taskDir = `/proc/${parentPid}/task`;
      const tids = await fs.readdir(taskDir);
      let anyReadable = false;
      const childLists = await Promise.all(
        tids.map(async (tid) => {
          try {
            const children = await Bun.file(`${taskDir}/${tid}/children`).text();
            anyReadable = true;
            const parsed: number[] = [];
            for (const token of children.trim().split(/\s+/)) {
              const pid = Number.parseInt(token, 10);
              if (Number.isInteger(pid) && pid > 0) parsed.push(pid);
            }
            return parsed;
          } catch {
            return null;
          }
        }),
      );
      if (tids.length > 0 && !anyReadable) {
        return null;
      }
      const childSet = new Set<number>();
      for (const list of childLists) {
        if (!list) continue;
        for (const pid of list) childSet.add(pid);
      }
      return [...childSet];
    } catch {
      return [];
    }
  }
  if (process.platform === "darwin") {
    const output = await execQuiet(["pgrep", "-P", String(parentPid)]);
    return output
      .split(/\s+/)
      .map((value) => Number.parseInt(value, 10))
      .filter((pid) => Number.isInteger(pid) && pid > 0);
  }

  const powershellResult = await execQuietWithStatus([
    powershellPath,
    "-NoProfile",
    "-Command",
    `Get-CimInstance Win32_Process -Filter "ParentProcessId=${parentPid}" | Select-Object -ExpandProperty ProcessId`,
  ]);
  if (powershellResult.exitCode === 0) {
    return powershellResult.stdout
      .split(/\s+/)
      .map((value) => Number.parseInt(value, 10))
      .filter((pid) => Number.isInteger(pid) && pid > 0);
  }

  const output = await execQuiet([
    "wmic",
    "process",
    "where",
    `(ParentProcessId=${parentPid})`,
    "get",
    "ProcessId",
    "/VALUE",
  ]);
  const pids: number[] = [];
  for (const match of output.matchAll(/ProcessId=(\d+)/g)) {
    const pid = Number.parseInt(match[1] ?? "", 10);
    if (Number.isInteger(pid) && pid > 0) pids.push(pid);
  }
  return pids;
}

/**
 * Expands a root PID into itself plus discovered descendants.
 *
 * @param rootPid - Root process identifier.
 * @param powershellPath - PowerShell executable used on Windows.
 * @returns Unique PIDs in the process tree.
 */
async function collectProcessTree(rootPid: number, powershellPath: string): Promise<number[]> {
  const seen = new Set<number>();
  const queue = [rootPid];
  while (queue.length > 0) {
    const pid = queue.shift();
    if (pid === undefined || seen.has(pid)) continue;
    seen.add(pid);
    const children = await listChildPids(pid, powershellPath);
    if (children === null && process.platform === "linux") {
      return collectLinuxProcessTreeViaProcStat(rootPid);
    }
    for (const child of children ?? []) queue.push(child);
  }
  return [...seen];
}

/**
 * Queries nvidia-smi (and Windows GPU process counters) for per-process VRAM.
 *
 * Caches missing `nvidia-smi` binaries per path, skips Windows `Get-Counter`
 * whenever `nvidia-smi` already reported VRAM for an owned PID, and engages a
 * 60-second backoff whenever `Get-Counter` reports no GPU memory for owned PIDs.
 *
 * @param nvidiaSmi - Path to nvidia-smi.
 * @param powershellPath - Path to PowerShell, used for WDDM GPU counters.
 * @param ownedPids - Owned LlamaForge PIDs used to check whether fallback counters are needed.
 * @returns GPU process samples.
 */
async function collectGpuProcessUsage(
  nvidiaSmi: string,
  powershellPath: string,
  ownedPids: ReadonlySet<number>,
): Promise<GpuProcessUsage[]> {
  if (process.platform === "darwin") {
    return [];
  }

  const rows: GpuProcessUsage[] = [];
  if (nvidiaSmiUnavailablePath !== nvidiaSmi) {
    if (nvidiaSmiPreferTablePath === nvidiaSmi) {
      const tableResult = await execQuietWithStatus([nvidiaSmi]);
      if (tableResult.exitCode === null && !tableResult.stdout.trim()) {
        nvidiaSmiUnavailablePath = nvidiaSmi;
        nvidiaSmiPreferTablePath = null;
      } else if (tableResult.stdout.trim()) {
        rows.push(...parseNvidiaSmiProcessTable(tableResult.stdout));
      } else {
        nvidiaSmiPreferTablePath = null;
      }
    } else {
      const computeResult = await execQuietWithStatus([
        nvidiaSmi,
        "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader",
      ]);
      if (computeResult.exitCode === null && !computeResult.stdout.trim()) {
        nvidiaSmiUnavailablePath = nvidiaSmi;
      } else {
        if (computeResult.stdout.trim()) {
          rows.push(...parseNvidiaSmiComputeAppRows(computeResult.stdout));
        }

        const hadNonNumericComputeRows = rows.length > 0;
        const hasNumericMemory = rows.some(
          (row) => row.memoryBytes !== null && row.memoryBytes > 0,
        );
        if (!hasNumericMemory) {
          const tableResult = await execQuietWithStatus([nvidiaSmi]);
          if (tableResult.stdout.trim()) {
            const tableRows = parseNvidiaSmiProcessTable(tableResult.stdout);
            rows.push(...tableRows);
            if (
              hadNonNumericComputeRows &&
              tableRows.some((row) => row.memoryBytes !== null && row.memoryBytes > 0)
            ) {
              nvidiaSmiPreferTablePath = nvidiaSmi;
            }
          }
        }
      }
    }
  }

  const hasOwnedNvidiaMemory =
    ownedPids.size > 0 &&
    rows.some((row) => ownedPids.has(row.pid) && row.memoryBytes !== null && row.memoryBytes > 0);

  if (
    process.platform === "win32" &&
    Date.now() >= windowsGpuCounterRetryAt &&
    !hasOwnedNvidiaMemory
  ) {
    const counterText = await execQuiet([
      powershellPath,
      "-NoProfile",
      "-Command",
      "$ErrorActionPreference='SilentlyContinue'; Get-Counter '\\GPU Process Memory(*)\\Local Usage' | Select-Object -ExpandProperty CounterSamples | ForEach-Object { '{0} {1}' -f $_.InstanceName, $_.CookedValue }",
    ]);
    const counters = parseWindowsGpuProcessMemory(counterText);
    let ownedCounterFound = false;
    for (const [pid, bytes] of counters) {
      if (ownedPids.has(pid) && bytes > 0) {
        ownedCounterFound = true;
      }
      rows.push({ pid, memoryBytes: bytes });
    }
    if (!ownedCounterFound) {
      windowsGpuCounterRetryAt = Date.now() + WINDOWS_GPU_COUNTER_BACKOFF_MS;
    }
  }

  return rows;
}

/** Cached RAM/VRAM sample reused while a generation is in flight. */
let lastProcessUsage: AppProcessUsage | null = null;
let processUsageInFlight: Promise<AppProcessUsage> | null = null;
let processUsageCachedAt = 0;
const PROCESS_USAGE_CACHE_MS = 5_000;

/**
 * Returns whether live RAM/VRAM sampling should be skipped during generation.
 *
 * nvidia-smi, tasklist, and process-tree walks contend with llama-server's
 * ffmpeg children while video is being encoded.
 *
 * @param activeGenerationCount - Number of in-flight completions.
 * @param hasSnapshot - Whether a previous sample can be reused.
 * @returns `true` when the caller should return the cached snapshot.
 */
export function shouldSkipLiveProcessSample(
  activeGenerationCount: number,
  hasSnapshot: boolean,
): boolean {
  return activeGenerationCount > 0 && hasSnapshot;
}

/**
 * Samples RAM and VRAM currently consumed by LlamaForge processes.
 *
 * Invalidates the short-lived cache immediately whenever the active `llama-server`
 * PID changes or `forceRefresh` is requested, preventing stale zero-VRAM snapshots
 * from corrupting optimizer VRAM-reclaim calculations right after a model load.
 *
 * @param options - Optional cache-bypass controls.
 * @returns App-scoped process usage snapshot.
 */
export async function getAppProcessUsage(options?: {
  forceRefresh?: boolean | undefined;
}): Promise<AppProcessUsage> {
  const modelIsLoading = getServerStatus().status === "loading";
  if (modelIsLoading) {
    return (
      lastProcessUsage ?? {
        ramBytes: process.memoryUsage().rss,
        vramBytes: 0,
        llamaServerPid: null,
      }
    );
  }
  const currentPid = getActiveServerPid();
  const cacheMatchesActivePid =
    lastProcessUsage !== null && lastProcessUsage.llamaServerPid === currentPid;
  if (
    !options?.forceRefresh &&
    cacheMatchesActivePid &&
    lastProcessUsage &&
    (Date.now() - processUsageCachedAt < PROCESS_USAGE_CACHE_MS ||
      shouldSkipLiveProcessSample(hasActiveGenerations() ? 1 : 0, true))
  ) {
    return lastProcessUsage;
  }
  if (processUsageInFlight) return processUsageInFlight;
  processUsageInFlight = sampleAppProcessUsage().finally(() => {
    processUsageInFlight = null;
  });
  return processUsageInFlight;
}

/**
 * Collects a fresh process-usage sample and stores it for a few seconds.
 *
 * Uses zero-subprocess native FFI snapshots on Windows (`kernel32.dll`) and
 * macOS (`libSystem.B.dylib`), concurrent `/proc` + DRM `fdinfo` reads on Linux,
 * and skips GPU VRAM queries on CPU-only loads (`gpuLayers === 0`) or macOS.
 *
 * @returns App-scoped process usage snapshot.
 */
async function sampleAppProcessUsage(): Promise<AppProcessUsage> {
  const bunPid = process.pid;
  const llamaPid = getActiveServerPid();
  if (!llamaPid) {
    // No model loaded by LlamaForge — never attribute unrelated foreign llama-server processes.
    lastProcessUsage = {
      ramBytes: process.memoryUsage().rss,
      vramBytes: 0,
      llamaServerPid: null,
    };
    processUsageCachedAt = Date.now();
    return lastProcessUsage;
  }

  const serverStatus = getServerStatus();
  const isCpuOnlyLoad = serverStatus.config?.gpuLayers === 0;
  const settings = await loadSettings();
  const powershellPath = settings.powershellPath || "powershell";
  const nvidiaSmi = settings.nvidiaSmiPath || "nvidia-smi";

  let llamaTree: number[];
  let knownRssByPid: Map<number, number> | null = null;

  if (process.platform === "win32") {
    const nativeWin = sampleWindowsProcessTreeNative(llamaPid, bunPid);
    if (nativeWin) {
      llamaTree = nativeWin.treePids;
      knownRssByPid = nativeWin.rssByPid;
    } else {
      const windowsRecords = await loadWindowsProcessRecords(powershellPath);
      if (windowsRecords.length > 0) {
        const windowsSummary = summarizeWindowsProcessSnapshot(windowsRecords, llamaPid);
        llamaTree = windowsSummary.treePids;
        knownRssByPid = windowsSummary.rssByPid;
      } else {
        llamaTree = await collectProcessTree(llamaPid, powershellPath);
      }
    }
  } else if (process.platform === "darwin") {
    const nativeDarwin = sampleDarwinProcessTreeNative(llamaPid, bunPid);
    if (nativeDarwin) {
      llamaTree = nativeDarwin.treePids;
      knownRssByPid = nativeDarwin.rssByPid;
    } else {
      const batchedDarwin = await sampleDarwinProcessTreeBatched(llamaPid);
      if (batchedDarwin) {
        llamaTree = batchedDarwin.treePids;
        knownRssByPid = batchedDarwin.rssByPid;
      } else {
        llamaTree = await collectProcessTree(llamaPid, powershellPath);
      }
    }
  } else {
    llamaTree = await collectProcessTree(llamaPid, powershellPath);
  }

  const ownedPids = new Set<number>([bunPid, ...llamaTree]);
  const missingRamPids: number[] = [];
  let ramBytes = process.memoryUsage().rss;

  for (const pid of ownedPids) {
    if (pid === bunPid) continue;
    const known = knownRssByPid?.get(pid);
    if (known !== undefined && known > 0) {
      ramBytes += known;
    } else {
      missingRamPids.push(pid);
    }
  }

  const [missingRssValues, gpuRows] = await Promise.all([
    missingRamPids.length > 0
      ? Promise.all(missingRamPids.map((pid) => readProcessRssBytes(pid)))
      : Promise.resolve<number[]>([]),
    isCpuOnlyLoad || process.platform === "darwin"
      ? Promise.resolve<GpuProcessUsage[]>([])
      : collectGpuProcessUsage(nvidiaSmi, powershellPath, ownedPids),
  ]);

  for (const bytes of missingRssValues) {
    ramBytes += bytes;
  }

  let vramBytes = isCpuOnlyLoad ? 0 : attributeGpuMemoryBytes(gpuRows, ownedPids, false);
  if (!isCpuOnlyLoad && process.platform === "linux" && vramBytes === 0) {
    vramBytes = await collectLinuxDrmFdinfoVramBytes(ownedPids);
  }

  lastProcessUsage = {
    ramBytes,
    vramBytes,
    llamaServerPid: llamaPid,
  };
  processUsageCachedAt = Date.now();
  return lastProcessUsage;
}

/**
 * Clears the cached process-usage snapshot. Intended for tests.
 *
 * @returns No return value.
 * @internal
 */
export function __resetProcessUsageCache(): void {
  lastProcessUsage = null;
  processUsageCachedAt = 0;
  processUsageInFlight = null;
  nvidiaSmiPreferTablePath = null;
  nvidiaSmiUnavailablePath = null;
}
