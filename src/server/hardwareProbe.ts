/**
 * @packageDocumentation
 * Probes the system for hardware capabilities (CPU, RAM, GPU, VRAM).
 * Uses platform-specific system calls (nvidia-smi, sysctl, system_profiler) to determine resources.
 */

import os from "node:os";
import type { GpuInfo, HardwareInfo } from "../shared/types";
import { spawn } from "bun";
import { loadSettings } from "./persistence/settingsRepo";

/**
 * Reads a WMI memory field, including values that wrapped through a signed 32-bit integer.
 *
 * @param value - Raw JSON number from `AdapterRAM` or `qwMemorySize`.
 * @returns A non-negative byte count.
 */
function readWmiMemoryBytes(value: unknown): number {
  const numeric = Number(value ?? 0);
  if (!Number.isFinite(numeric)) return 0;
  if (numeric < 0) return numeric + 4294967296;
  return numeric;
}

/**
 * PowerShell script that reads Windows `Win32_VideoController` plus the 64-bit
 * `HardwareInformation.qwMemorySize` registry value (supporting 8-byte REG_BINARY,
 * 4-byte REG_BINARY, and numeric DWORD/QWORD representations without throwing).
 *
 * @internal
 */
export const WINDOWS_WMI_VIDEO_CONTROLLER_SCRIPT =
  "$controllers = Get-CimInstance Win32_VideoController; $results = foreach ($ctrl in $controllers) { $ram = 0L; if ($null -ne $ctrl.AdapterRAM) { $ram = [int64]$ctrl.AdapterRAM }; if ($ram -lt 0) { $ram = $ram + 4294967296 }; $qword = 0L; $classRoot = 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}'; if (Test-Path -LiteralPath $classRoot) { foreach ($key in (Get-ChildItem -LiteralPath $classRoot -ErrorAction SilentlyContinue)) { $props = Get-ItemProperty -LiteralPath $key.PSPath -ErrorAction SilentlyContinue; if (-not $props) { continue }; if ([string]$props.DriverDesc -ne [string]$ctrl.Name) { continue }; $value = $props.'HardwareInformation.qwMemorySize'; if ($null -eq $value) { continue }; $parsed = 0L; if ($value -is [byte[]]) { if ($value.Length -ge 8) { $parsed = [int64]([BitConverter]::ToUInt64([byte[]]$value, 0)) } elseif ($value.Length -ge 4) { $parsed = [int64]([BitConverter]::ToUInt32([byte[]]$value, 0)) } } else { try { $parsed = [int64]$value } catch { $parsed = 0L } }; if ($parsed -gt $qword) { $qword = $parsed } } }; if ($qword -gt $ram) { $ram = $qword }; [PSCustomObject]@{ Name = $ctrl.Name; AdapterRAM = $ram; qwMemorySize = $qword } }; $results | ConvertTo-Json -Compress";

/**
 * Parses a human-readable macOS `system_profiler SPDisplaysDataType` VRAM field
 * (e.g., `VRAM (Total): 4 GB` or `VRAM (Dynamic, Max): 1536 MB`) into bytes.
 *
 * @param text - Display section text for a single GPU.
 * @returns VRAM in bytes, or `0` when no explicit VRAM line is present.
 */
function parseDarwinVramBytes(text: string): number {
  const match = text.match(/VRAM[^:\n]*:\s*([\d.,]+)\s*(GB|MB|GiB|MiB)/i);
  if (!match?.[1] || !match[2]) return 0;
  const amount = Number.parseFloat(match[1].replace(/,/g, ""));
  if (!Number.isFinite(amount) || amount <= 0) return 0;
  const unit = match[2].toLowerCase();
  if (unit === "gb" || unit === "gib") return Math.round(amount * 1024 * 1024 * 1024);
  return Math.round(amount * 1024 * 1024);
}

/**
 * PowerShell script that queries physical and logical core counts from
 * `Win32_Processor` across all installed sockets.
 *
 * @internal
 */
export const WINDOWS_CPU_CORES_SCRIPT =
  "Get-CimInstance Win32_Processor | Select-Object NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress";

/**
 * Parses a memory quantity emitted by `nvidia-smi` (e.g. `16376 MiB`, `12.5 GiB`, or `[N/A]`).
 *
 * @param raw - Raw CSV cell from `nvidia-smi`.
 * @returns Memory size in bytes, or `undefined` when unavailable.
 */
function parseNvidiaMemoryBytes(raw: string | undefined): number | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim();
  if (!trimmed || /^\[?\s*n\/a\s*\]?$/i.test(trimmed) || /not supported/i.test(trimmed)) {
    return undefined;
  }
  const match = trimmed.match(/^([\d.,]+)\s*(GiB|MiB|KiB|GB|MB|KB|B)?$/i);
  if (!match?.[1]) return undefined;
  const value = Number.parseFloat(match[1].replace(/,/g, ""));
  if (!Number.isFinite(value) || value < 0) return undefined;
  const unit = (match[2] ?? "mib").toLowerCase();
  if (unit === "gib" || unit === "gb") return Math.round(value * 1024 * 1024 * 1024);
  if (unit === "mib" || unit === "mb") return Math.round(value * 1024 * 1024);
  if (unit === "kib" || unit === "kb") return Math.round(value * 1024);
  return Math.round(value);
}

/**
 * Parses `nvidia-smi --query-gpu=memory.total,memory.free,name --format=csv,noheader`
 * (and legacy 2-column `memory.total,name`) output into CUDA {@link GpuInfo} entries.
 *
 * @param rawOutput - Raw stdout from `nvidia-smi`.
 * @returns Detected NVIDIA CUDA GPUs with total and live free VRAM when reported.
 * @internal
 */
export function __parseNvidiaSmiOutput(rawOutput: string): GpuInfo[] {
  const gpus: GpuInfo[] = [];
  for (const line of rawOutput.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(",");
    if (parts.length >= 3) {
      const totalBytes = parseNvidiaMemoryBytes(parts[0]);
      const freeBytes = parseNvidiaMemoryBytes(parts[1]);
      const name = parts.slice(2).join(",").trim();
      if (totalBytes && totalBytes > 0 && name.length > 0) {
        const clampedFree =
          freeBytes !== undefined ? Math.max(0, Math.min(totalBytes, freeBytes)) : undefined;
        gpus.push({
          name,
          vramBytes: totalBytes,
          ...(clampedFree !== undefined ? { freeVramBytes: clampedFree } : {}),
          backend: "cuda",
        });
      }
      continue;
    }
    if (parts.length === 2) {
      const totalBytes = parseNvidiaMemoryBytes(parts[0]);
      const name = parts[1]?.trim();
      if (totalBytes && totalBytes > 0 && name && name.length > 0) {
        gpus.push({
          name,
          vramBytes: totalBytes,
          backend: "cuda",
        });
      }
    }
  }
  return gpus;
}

/**
 * Parses `rocm-smi --showmeminfo vram --json` output into ROCm {@link GpuInfo} entries.
 *
 * @param rawJson - Raw JSON stdout from `rocm-smi`.
 * @returns Detected AMD ROCm GPUs with total and live free VRAM when reported.
 * @internal
 */
export function __parseRocmSmiOutput(rawJson: string): GpuInfo[] {
  const gpus: GpuInfo[] = [];
  try {
    const parsed = JSON.parse(rawJson) as Record<string, Record<string, unknown>>;
    if (!parsed || typeof parsed !== "object") return gpus;
    for (const key of Object.keys(parsed)) {
      if (!key.startsWith("card")) continue;
      const card = parsed[key];
      if (!card || typeof card !== "object") continue;
      const totalBytes = Number.parseFloat(String(card["VRAM Total Memory (B)"] ?? "0"));
      if (!Number.isFinite(totalBytes) || totalBytes <= 0) continue;
      const usedBytes = Number.parseFloat(String(card["VRAM Total Used Memory (B)"] ?? "NaN"));
      const freeVramBytes =
        Number.isFinite(usedBytes) && usedBytes >= 0
          ? Math.max(0, Math.min(Math.round(totalBytes), Math.round(totalBytes - usedBytes)))
          : undefined;
      gpus.push({
        name: `AMD Radeon (${key})`,
        vramBytes: Math.round(totalBytes),
        ...(freeVramBytes !== undefined ? { freeVramBytes } : {}),
        backend: "rocm",
      });
    }
  } catch {
    // Ignore malformed rocm-smi output
  }
  return gpus;
}

/**
 * Parses `Win32_Processor` JSON emitted by {@link WINDOWS_CPU_CORES_SCRIPT} into
 * physical core counts and hybrid Intel P-core counts (when determinable).
 *
 * On hybrid CPUs where P-cores have 2-way SMT and E-cores are single-threaded
 * (e.g. Intel 12th–14th gen / Meteor Lake), total physical cores `C = P + E` and
 * logical processors `L = 2P + E`, yielding `P = L - C` and `E = 2C - L` whenever
 * `C < L < 2C`.
 *
 * @param rawJson - JSON output from `Get-CimInstance Win32_Processor`.
 * @returns Physical core count and optional P-core count.
 * @internal
 */
export function __parseWindowsCpuCores(rawJson: string): {
  physicalCores?: number;
  performanceCores?: number;
} {
  const trimmed = rawJson.trim();
  if (!trimmed) return {};
  try {
    const parsed = JSON.parse(trimmed);
    const sockets = Array.isArray(parsed) ? parsed : [parsed];
    let physicalCores = 0;
    let logicalProcessors = 0;
    for (const socket of sockets) {
      if (!socket || typeof socket !== "object") continue;
      const rec = socket as Record<string, unknown>;
      const cores = Number(rec["NumberOfCores"]);
      const logical = Number(rec["NumberOfLogicalProcessors"]);
      if (Number.isInteger(cores) && cores > 0) physicalCores += cores;
      if (Number.isInteger(logical) && logical > 0) logicalProcessors += logical;
    }
    if (physicalCores <= 0) return {};
    if (logicalProcessors > physicalCores && logicalProcessors < physicalCores * 2) {
      const perfCores = logicalProcessors - physicalCores;
      const effCores = physicalCores - perfCores;
      if (perfCores >= 2 && effCores >= 2) {
        return { physicalCores, performanceCores: perfCores };
      }
    }
    return { physicalCores };
  } catch {
    return {};
  }
}

/**
 * Parses Linux `/proc/cpuinfo` to count unique physical cores (excluding SMT siblings)
 * and detect hybrid P-core counts when SMT-capable and single-threaded cores coexist.
 *
 * @param cpuinfo - Raw text contents of `/proc/cpuinfo`.
 * @returns Physical core count and optional P-core count.
 * @internal
 */
export function __parseLinuxCpuInfo(cpuinfo: string): {
  physicalCores?: number;
  performanceCores?: number;
} {
  const blocks = cpuinfo.split(/\r?\n\r?\n/);
  const siblingsPerCore = new Map<string, number>();
  const coresBySocket = new Map<string, number>();

  for (const block of blocks) {
    if (!/^\s*processor\s*:/m.test(block)) continue;
    const physMatch = block.match(/^\s*physical id\s*:\s*(\d+)/m);
    const coreMatch = block.match(/^\s*core id\s*:\s*(\d+)/m);
    const cpuCoresMatch = block.match(/^\s*cpu cores\s*:\s*(\d+)/m);
    const physId = physMatch?.[1] ?? "0";
    if (coreMatch?.[1]) {
      const key = `${physId}:${coreMatch[1]}`;
      siblingsPerCore.set(key, (siblingsPerCore.get(key) ?? 0) + 1);
    } else if (cpuCoresMatch?.[1]) {
      const declared = Number.parseInt(cpuCoresMatch[1], 10);
      if (Number.isFinite(declared) && declared > 0) {
        coresBySocket.set(physId, Math.max(coresBySocket.get(physId) ?? 0, declared));
      }
    }
  }

  if (siblingsPerCore.size > 0) {
    const physicalCores = siblingsPerCore.size;
    let smtCores = 0;
    let singleThreadCores = 0;
    for (const siblings of siblingsPerCore.values()) {
      if (siblings >= 2) smtCores += 1;
      else singleThreadCores += 1;
    }
    if (smtCores >= 2 && singleThreadCores >= 2) {
      return { physicalCores, performanceCores: smtCores };
    }
    return { physicalCores };
  }

  if (coresBySocket.size > 0) {
    let total = 0;
    for (const count of coresBySocket.values()) total += count;
    if (total > 0) return { physicalCores: total };
  }

  return {};
}

/**
 * Parses Linux `/proc/meminfo` for total and immediately available system RAM.
 *
 * Prefers `MemAvailable`, falling back to `MemFree + Buffers + Cached` on older kernels.
 *
 * @param meminfo - Raw text contents of `/proc/meminfo`.
 * @returns Parsed RAM totals in bytes.
 * @internal
 */
export function __parseLinuxMemInfo(meminfo: string): {
  totalRamBytes?: number;
  availableRamBytes?: number;
} {
  const readKb = (field: string): number | undefined => {
    const match = meminfo.match(new RegExp(`^${field}:\\s+(\\d+)\\s+kB`, "m"));
    if (!match?.[1]) return undefined;
    const kb = Number.parseInt(match[1], 10);
    return Number.isFinite(kb) && kb >= 0 ? kb * 1024 : undefined;
  };
  const totalRamBytes = readKb("MemTotal");
  let availableRamBytes = readKb("MemAvailable");
  if (availableRamBytes === undefined) {
    const free = readKb("MemFree") ?? 0;
    const buffers = readKb("Buffers") ?? 0;
    const cached = readKb("Cached") ?? 0;
    const sum = free + buffers + cached;
    if (sum > 0) availableRamBytes = sum;
  }
  if (totalRamBytes !== undefined && availableRamBytes !== undefined) {
    availableRamBytes = Math.min(totalRamBytes, availableRamBytes);
  }
  return {
    ...(totalRamBytes !== undefined ? { totalRamBytes } : {}),
    ...(availableRamBytes !== undefined ? { availableRamBytes } : {}),
  };
}

/**
 * Parses macOS `vm_stat` output to estimate reclaimable + free available RAM in bytes.
 *
 * `os.freemem()` on macOS excludes inactive and purgeable pages that Metal and user
 * allocations can immediately reclaim; `vm_stat` captures those page pools accurately.
 *
 * @param output - Raw stdout from `vm_stat`.
 * @returns Available RAM in bytes, or `undefined` if output could not be parsed.
 * @internal
 */
export function __parseDarwinVmStat(output: string): number | undefined {
  const pageSizeMatch = output.match(/page size of (\d+) bytes/i);
  const pageSize = pageSizeMatch?.[1] ? Number.parseInt(pageSizeMatch[1], 10) : 16384;
  if (!Number.isFinite(pageSize) || pageSize <= 0) return undefined;

  const readPages = (label: string): number => {
    const match = output.match(new RegExp(`${label}:\\s+(\\d+)`, "i"));
    if (!match?.[1]) return 0;
    const parsed = Number.parseInt(match[1], 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
  };

  const freePages = readPages("Pages free");
  const inactivePages = readPages("Pages inactive");
  const speculativePages = readPages("Pages speculative");
  const purgeablePages = readPages("Pages purgeable");
  const totalPages = freePages + inactivePages + speculativePages + purgeablePages;
  return totalPages > 0 ? totalPages * pageSize : undefined;
}

/**
 * Parses `system_profiler SPDisplaysDataType` output into {@link GpuInfo} entries.
 *
 * Only Apple Silicon (`arm64`) machines share unified memory (~75% of system RAM).
 * Intel Macs (`x64`) parse explicit VRAM figures from `SPDisplaysDataType` and
 * never fabricate unified Metal VRAM from host RAM.
 *
 * @param output - Raw stdout from `system_profiler SPDisplaysDataType`.
 * @param arch - Host CPU architecture (`process.arch`).
 * @param totalRamBytes - Total system RAM in bytes.
 * @param availableRamBytes - Optional live available host RAM in bytes for Apple Silicon headroom.
 * @returns Detected macOS GPUs.
 * @internal
 */
export function __parseDarwinDisplaysOutput(
  output: string,
  arch: string,
  totalRamBytes: number,
  availableRamBytes?: number,
): GpuInfo[] {
  if (arch === "arm64") {
    const nameMatch = output.match(/Chipset Model:\s*(.+)/);
    const name = nameMatch?.[1]?.trim() || "Apple Metal GPU";
    const vramBytes = Math.floor(totalRamBytes * 0.75);
    const freeVramBytes =
      availableRamBytes !== undefined && availableRamBytes > 0
        ? Math.min(vramBytes, Math.floor(availableRamBytes * 0.9))
        : undefined;
    return [
      {
        name,
        vramBytes,
        ...(freeVramBytes !== undefined ? { freeVramBytes } : {}),
        backend: "metal",
      },
    ];
  }

  const gpus: GpuInfo[] = [];
  const blocks = output.split(/(?=Chipset Model:)/);
  for (const block of blocks) {
    const nameMatch = block.match(/Chipset Model:\s*(.+)/);
    const name = nameMatch?.[1]?.trim();
    if (!name) continue;
    const vramBytes = parseDarwinVramBytes(block);
    if (vramBytes <= 0) continue;
    const metalUnsupported = /Metal[^:\n]*:\s*Not Supported/i.test(block);
    gpus.push({
      name,
      vramBytes,
      backend: metalUnsupported ? "unknown" : "metal",
    });
  }
  return gpus;
}
/**
 * Parses Windows WMI video controller output into descriptive-only GPU entries.
 *
 * `qwMemorySize` is the 64-bit registry value. It replaces `AdapterRAM` when it
 * is larger, because that WMI field is a 32-bit quantity and saturates at 4 GB.
 * WMI fallback data does not confirm CUDA/ROCm support, so these devices must not be
 * treated as accelerator-capable backends by downstream optimizers.
 *
 * @param rawJson - JSON returned from the video-controller probe.
 * @returns Parsed GPU descriptions using the `unknown` backend.
 * @internal
 */
export function __parseWindowsWmiVideoControllers(rawJson: string): GpuInfo[] {
  const parsed = JSON.parse(rawJson);
  const controllers = Array.isArray(parsed) ? parsed : [parsed];
  const gpus: GpuInfo[] = [];

  for (const controller of controllers) {
    const name = controller?.Name;
    const adapterRam = readWmiMemoryBytes(controller?.AdapterRAM);
    const qword = readWmiMemoryBytes(controller?.qwMemorySize);
    const vramBytes = Math.max(adapterRam, qword);
    if (typeof name === "string" && name.length > 0) {
      gpus.push({
        name,
        vramBytes,
        backend: "unknown",
      });
    }
  }

  return gpus;
}

let hardwareCache: { collectedAt: number; expiresAt: number; value: HardwareInfo } | null = null;
let hardwareInFlight: Promise<HardwareInfo> | null = null;
let cachedCpuTopology: { physicalCores?: number; performanceCores?: number } | null = null;
let cachedStaticTotalRamBytes: number | null = null;
let cachedDarwinTotalRamBytes: number | null = null;
let cachedWindowsWmiGpus: { powershellPath: string; gpus: GpuInfo[] } | null = null;
let cachedDarwinDisplaysOutput: { profilerPath: string; output: string } | null = null;
const unavailableCliCache = new Map<string, number>();

const HARDWARE_CACHE_MS = 60_000;
/** Short freshness window preventing redundant probes when rapidly toggling optimizer goals. */
const FORCE_REFRESH_FRESHNESS_MS = 2_500;
/** How long a missing hardware CLI executable (`ENOENT`) stays negatively cached. */
const CLI_MISS_TTL_MS = 5 * 60_000;

/**
 * Invalidates the cached live memory/GPU snapshot (preserving static CPU/WMI/CLI
 * discovery caches) after model load/unload transitions so the next hardware probe
 * immediately observes updated free VRAM and available RAM.
 *
 * @returns No return value.
 */
export function invalidateHardwareCache(): void {
  hardwareCache = null;
}

/**
 * Resets cached hardware probe snapshots and static discovery caches.
 *
 * @returns No return value.
 * @internal
 */
export function __resetHardwareProbeCacheForTests(): void {
  hardwareCache = null;
  cachedCpuTopology = null;
  cachedStaticTotalRamBytes = null;
  cachedDarwinTotalRamBytes = null;
  cachedWindowsWmiGpus = null;
  cachedDarwinDisplaysOutput = null;
  unavailableCliCache.clear();
}

/**
 * Checks whether a hardware CLI executable is currently known to be missing,
 * using `Bun.which` for bare executable names to avoid spawning failing subprocesses.
 *
 * @param executable - Configured command name or path.
 * @returns `true` when the command can be attempted, `false` when known absent.
 */
function isHardwareCliAvailable(executable: string): boolean {
  const now = Date.now();
  const missExpiresAt = unavailableCliCache.get(executable);
  if (missExpiresAt !== undefined) {
    if (missExpiresAt > now) return false;
    unavailableCliCache.delete(executable);
  }
  const hasPathSeparator = executable.includes("/") || executable.includes("\\");
  if (!hasPathSeparator && Bun.which(executable) === null) {
    unavailableCliCache.set(executable, now + CLI_MISS_TTL_MS);
    return false;
  }
  return true;
}

/**
 * Records a command lookup failure when an executable could not be found (`ENOENT`).
 *
 * @param executable - Executable name or path that failed to spawn.
 * @param err - Caught error from `execPromise`.
 * @returns No return value.
 */
function noteCliError(executable: string, err: unknown): void {
  const code =
    err && typeof err === "object" && "code" in err
      ? String((err as { code: unknown }).code)
      : undefined;
  const message = err instanceof Error ? err.message : String(err);
  if (code === "ENOENT" || /\bENOENT\b|Executable not found/i.test(message)) {
    unavailableCliCache.set(executable, Date.now() + CLI_MISS_TTL_MS);
  }
}

/**
 * Options controlling {@link getHardwareInfo} cache behavior.
 */
export interface HardwareProbeOptions {
  /** Bypass the 60-second snapshot cache to measure live free VRAM and available RAM. */
  forceRefresh?: boolean | undefined;
}

/**
 * Returns hardware details, reusing a recent probe and coalescing overlapping calls.
 *
 * @param options - Optional cache-control settings.
 * @returns A promise resolving to a {@link HardwareInfo} object containing RAM, CPU, and GPU details.
 */
export async function getHardwareInfo(options?: HardwareProbeOptions): Promise<HardwareInfo> {
  const now = Date.now();
  if (hardwareCache) {
    if (!options?.forceRefresh && hardwareCache.expiresAt > now) {
      return hardwareCache.value;
    }
    if (options?.forceRefresh && now - hardwareCache.collectedAt < FORCE_REFRESH_FRESHNESS_MS) {
      return hardwareCache.value;
    }
  }
  if (hardwareInFlight) return hardwareInFlight;
  hardwareInFlight = collectHardwareInfo()
    .then((value) => {
      const collectedAt = Date.now();
      hardwareCache = { collectedAt, expiresAt: collectedAt + HARDWARE_CACHE_MS, value };
      return value;
    })
    .finally(() => {
      hardwareInFlight = null;
    });
  return hardwareInFlight;
}

/**
 * Executes system calls to gather detailed hardware information, including live
 * available RAM, live free GPU VRAM, and physical/P-core CPU counts.
 *
 * @returns A promise resolving to a {@link HardwareInfo} object containing RAM, CPU, and GPU details.
 */
async function collectHardwareInfo(): Promise<HardwareInfo> {
  const settings = await loadSettings();
  const commandPaths = {
    nvidiaSmi: settings.nvidiaSmiPath || "nvidia-smi",
    rocmSmi: settings.rocmSmiPath || "rocm-smi",
    sysctl: settings.sysctlPath || "sysctl",
    systemProfiler: settings.systemProfilerPath || "system_profiler",
    powershell: settings.powershellPath || "powershell",
  };

  if (cachedStaticTotalRamBytes === null) {
    cachedStaticTotalRamBytes = os.totalmem();
  }
  let totalRamBytes = cachedStaticTotalRamBytes;
  let availableRamBytes: number | undefined = os.freemem();
  const cpuThreads = os.cpus()?.length || 4; // safe fallback
  let cpuPhysicalCores: number | undefined = cachedCpuTopology?.physicalCores;
  let cpuPerformanceCores: number | undefined = cachedCpuTopology?.performanceCores;

  const gpus: GpuInfo[] = [];

  if (process.platform === "win32" || process.platform === "linux") {
    const needCpuTopology = cachedCpuTopology === null;
    const cpuTopologyPromise: Promise<{ physicalCores?: number; performanceCores?: number }> =
      !needCpuTopology
        ? Promise.resolve(cachedCpuTopology ?? {})
        : process.platform === "linux"
          ? Bun.file("/proc/cpuinfo")
              .text()
              .then((text) => __parseLinuxCpuInfo(text))
              .catch(() => ({}))
          : execPromise([
              commandPaths.powershell,
              "-NoProfile",
              "-Command",
              WINDOWS_CPU_CORES_SCRIPT,
            ])
              .then((json) => __parseWindowsCpuCores(json))
              .catch(() => ({}));

    const linuxMemPromise: Promise<{ totalRamBytes?: number; availableRamBytes?: number }> =
      process.platform === "linux"
        ? Bun.file("/proc/meminfo")
            .text()
            .then((text) => __parseLinuxMemInfo(text))
            .catch(() => ({}))
        : Promise.resolve({});

    const nvidiaPromise = isHardwareCliAvailable(commandPaths.nvidiaSmi)
      ? execPromise([
          commandPaths.nvidiaSmi,
          "--query-gpu=memory.total,memory.free,name",
          "--format=csv,noheader",
        ]).catch((err: unknown) => {
          noteCliError(commandPaths.nvidiaSmi, err);
          throw err;
        })
      : Promise.reject(new Error("nvidia-smi unavailable"));

    const rocmPromise = isHardwareCliAvailable(commandPaths.rocmSmi)
      ? execPromise([commandPaths.rocmSmi, "--showmeminfo", "vram", "--json"]).catch(
          (err: unknown) => {
            noteCliError(commandPaths.rocmSmi, err);
            throw err;
          },
        )
      : Promise.reject(new Error("rocm-smi unavailable"));

    // Probe NVIDIA, ROCm, CPU topology, and Linux /proc/meminfo concurrently.
    const [nvidiaResult, rocmResult, cpuTopoResult, linuxMemResult] = await Promise.allSettled([
      nvidiaPromise,
      rocmPromise,
      cpuTopologyPromise,
      linuxMemPromise,
    ]);

    if (linuxMemResult.status === "fulfilled") {
      if (linuxMemResult.value.totalRamBytes && linuxMemResult.value.totalRamBytes > 0) {
        totalRamBytes = linuxMemResult.value.totalRamBytes;
        cachedStaticTotalRamBytes = totalRamBytes;
      }
      if (linuxMemResult.value.availableRamBytes !== undefined) {
        availableRamBytes = linuxMemResult.value.availableRamBytes;
      }
    }

    if (cpuTopoResult.status === "fulfilled") {
      const { physicalCores, performanceCores } = cpuTopoResult.value;
      if (physicalCores && physicalCores > 0) {
        cpuPhysicalCores = Math.min(physicalCores, cpuThreads);
        if (performanceCores && performanceCores > 0 && performanceCores < cpuPhysicalCores) {
          cpuPerformanceCores = performanceCores;
        }
        cachedCpuTopology = {
          physicalCores: cpuPhysicalCores,
          ...(cpuPerformanceCores !== undefined ? { performanceCores: cpuPerformanceCores } : {}),
        };
      }
    }

    let hasNvidia = false;
    if (nvidiaResult.status === "fulfilled") {
      const parsedNvidia = __parseNvidiaSmiOutput(nvidiaResult.value);
      if (parsedNvidia.length > 0) {
        gpus.push(...parsedNvidia);
        hasNvidia = true;
      }
    }

    if (rocmResult.status === "fulfilled") {
      gpus.push(...__parseRocmSmiOutput(rocmResult.value));
    }

    if (!hasNvidia && process.platform === "win32" && gpus.length === 0) {
      if (cachedWindowsWmiGpus?.powershellPath === commandPaths.powershell) {
        gpus.push(...cachedWindowsWmiGpus.gpus);
      } else {
        try {
          const psOutput = await execPromise([
            commandPaths.powershell,
            "-NoProfile",
            "-Command",
            WINDOWS_WMI_VIDEO_CONTROLLER_SCRIPT,
          ]);
          const parsedWmi = __parseWindowsWmiVideoControllers(psOutput);
          cachedWindowsWmiGpus = { powershellPath: commandPaths.powershell, gpus: parsedWmi };
          gpus.push(...parsedWmi);
        } catch {
          // Ignore Windows WMI fallback errors.
        }
      }
    }
  } else if (process.platform === "darwin") {
    const displaysPromise =
      cachedDarwinDisplaysOutput?.profilerPath === commandPaths.systemProfiler
        ? Promise.resolve(cachedDarwinDisplaysOutput.output)
        : execPromise([commandPaths.systemProfiler, "SPDisplaysDataType"]).then((output) => {
            cachedDarwinDisplaysOutput = { profilerPath: commandPaths.systemProfiler, output };
            return output;
          });

    const [memRes, vmStatRes, physCpuRes, perfCpuRes, displaysRes] = await Promise.allSettled([
      cachedDarwinTotalRamBytes !== null
        ? Promise.resolve(String(cachedDarwinTotalRamBytes))
        : execPromise([commandPaths.sysctl, "-n", "hw.memsize"]),
      execPromise(["vm_stat"]),
      cachedCpuTopology
        ? Promise.resolve(String(cachedCpuTopology.physicalCores ?? ""))
        : execPromise([commandPaths.sysctl, "-n", "hw.physicalcpu"]),
      cachedCpuTopology
        ? Promise.resolve(String(cachedCpuTopology.performanceCores ?? ""))
        : execPromise([commandPaths.sysctl, "-n", "hw.perflevel0.physicalcpu"]),
      displaysPromise,
    ]);

    if (memRes.status === "fulfilled") {
      const parsedRam = Number.parseInt(memRes.value.trim(), 10);
      if (Number.isFinite(parsedRam) && parsedRam > 0) {
        totalRamBytes = parsedRam;
        cachedDarwinTotalRamBytes = parsedRam;
      }
    }
    if (vmStatRes.status === "fulfilled") {
      const vmAvail = __parseDarwinVmStat(vmStatRes.value);
      if (vmAvail !== undefined && vmAvail > 0) {
        availableRamBytes = Math.min(totalRamBytes, vmAvail);
      }
    }
    if (physCpuRes.status === "fulfilled") {
      const parsedPhys = Number.parseInt(physCpuRes.value.trim(), 10);
      if (Number.isFinite(parsedPhys) && parsedPhys > 0) {
        cpuPhysicalCores = Math.min(parsedPhys, cpuThreads);
      }
    }
    if (perfCpuRes.status === "fulfilled" && cpuPhysicalCores !== undefined) {
      const parsedPerf = Number.parseInt(perfCpuRes.value.trim(), 10);
      if (Number.isFinite(parsedPerf) && parsedPerf > 0 && parsedPerf < cpuPhysicalCores) {
        cpuPerformanceCores = parsedPerf;
      }
    }
    if (cpuPhysicalCores !== undefined && cachedCpuTopology === null) {
      cachedCpuTopology = {
        physicalCores: cpuPhysicalCores,
        ...(cpuPerformanceCores !== undefined ? { performanceCores: cpuPerformanceCores } : {}),
      };
    }

    if (displaysRes.status === "fulfilled") {
      gpus.push(
        ...__parseDarwinDisplaysOutput(
          displaysRes.value,
          process.arch,
          totalRamBytes,
          availableRamBytes,
        ),
      );
    } else if (process.arch === "arm64") {
      const vramBytes = Math.floor(totalRamBytes * 0.75);
      const freeVramBytes =
        availableRamBytes !== undefined && availableRamBytes > 0
          ? Math.min(vramBytes, Math.floor(availableRamBytes * 0.9))
          : undefined;
      gpus.push({
        name: "Apple Metal GPU",
        vramBytes,
        ...(freeVramBytes !== undefined ? { freeVramBytes } : {}),
        backend: "metal",
      });
    }
  }

  if (availableRamBytes !== undefined) {
    availableRamBytes = Math.max(0, Math.min(totalRamBytes, availableRamBytes));
  }

  return {
    totalRamBytes,
    ...(availableRamBytes !== undefined ? { availableRamBytes } : {}),
    cpuThreads,
    ...(cpuPhysicalCores !== undefined ? { cpuPhysicalCores } : {}),
    ...(cpuPerformanceCores !== undefined ? { cpuPerformanceCores } : {}),
    gpus,
  };
}

/** Default wall-clock limit for each hardware probe subprocess. */
const HARDWARE_PROBE_TIMEOUT_MS = 8_000;

/**
 * Executes a system command with a bounded timeout and returns its standard output as text.
 *
 * @param command - Executable path and arguments to launch.
 * @param timeoutMs - Wall-clock limit in milliseconds before terminating the process.
 * @returns Captured standard output text.
 * @throws {Error} If the command times out, exits non-zero, or cannot be found.
 */
async function execPromise(
  command: string[],
  timeoutMs = HARDWARE_PROBE_TIMEOUT_MS,
): Promise<string> {
  try {
    const proc = spawn(command, { stdout: "pipe", stderr: "pipe", windowsHide: true });
    let timedOut = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const timeout = setTimeout(() => {
      timedOut = true;
      try {
        proc.kill();
      } catch {
        // Already exited.
      }
      killTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // Already exited.
        }
      }, 1000);
    }, timeoutMs);
    let stdout: string;
    let stderr: string;
    let exitCode: number;
    try {
      [stdout, stderr, exitCode] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
    } finally {
      clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
    }

    if (timedOut) {
      throw new Error(`Command ${command[0]} timed out after ${timeoutMs}ms`);
    }
    if (exitCode !== 0) {
      throw new Error(`Command ${command[0]} exited with code ${exitCode}. Stderr: ${stderr}`);
    }
    return stdout;
  } catch (e: unknown) {
    if (e instanceof Error && "code" in e && e.code === "ENOENT") {
      throw new Error(`Command not found: ${command[0]}`);
    }
    throw e;
  }
}

/**
 * Exposes {@link execPromise} for deterministic timeout regression tests.
 *
 * @param command - Command and arguments to run.
 * @param timeoutMs - Timeout in milliseconds.
 * @returns Captured standard output.
 * @internal
 */
export function __execHardwareCommandForTests(
  command: string[],
  timeoutMs: number,
): Promise<string> {
  return execPromise(command, timeoutMs);
}
