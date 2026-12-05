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
 * Parses `system_profiler SPDisplaysDataType` output into {@link GpuInfo} entries.
 *
 * Only Apple Silicon (`arm64`) machines share unified memory (~75% of system RAM).
 * Intel Macs (`x64`) parse explicit VRAM figures from `SPDisplaysDataType` and
 * never fabricate unified Metal VRAM from host RAM.
 *
 * @param output - Raw stdout from `system_profiler SPDisplaysDataType`.
 * @param arch - Host CPU architecture (`process.arch`).
 * @param totalRamBytes - Total system RAM in bytes.
 * @returns Detected macOS GPUs.
 * @internal
 */
export function __parseDarwinDisplaysOutput(
  output: string,
  arch: string,
  totalRamBytes: number,
): GpuInfo[] {
  if (arch === "arm64") {
    const nameMatch = output.match(/Chipset Model:\s*(.+)/);
    const name = nameMatch?.[1]?.trim() || "Apple Metal GPU";
    return [
      {
        name,
        vramBytes: Math.floor(totalRamBytes * 0.75),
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

let hardwareCache: { expiresAt: number; value: HardwareInfo } | null = null;
let hardwareInFlight: Promise<HardwareInfo> | null = null;
const HARDWARE_CACHE_MS = 60_000;

/**
 * Returns hardware details, reusing a recent probe and coalescing overlapping calls.
 *
 * @returns A promise resolving to a {@link HardwareInfo} object containing RAM, CPU, and GPU details.
 */
export async function getHardwareInfo(): Promise<HardwareInfo> {
  const now = Date.now();
  if (hardwareCache && hardwareCache.expiresAt > now) return hardwareCache.value;
  if (hardwareInFlight) return hardwareInFlight;
  hardwareInFlight = collectHardwareInfo()
    .then((value) => {
      hardwareCache = { expiresAt: Date.now() + HARDWARE_CACHE_MS, value };
      return value;
    })
    .finally(() => {
      hardwareInFlight = null;
    });
  return hardwareInFlight;
}

/**
 * Executes system calls to gather detailed hardware information.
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

  let totalRamBytes = os.totalmem();
  try {
    if (process.platform === "linux") {
      const meminfo = await Bun.file("/proc/meminfo").text();
      const match = meminfo.match(/MemTotal:\s+(\d+)\s+kB/);
      if (match?.[1]) {
        totalRamBytes = parseInt(match[1], 10) * 1024;
      }
    } else if (process.platform === "darwin") {
      const hwmem = await execPromise([commandPaths.sysctl, "-n", "hw.memsize"]);
      const parsedRam = Number.parseInt(hwmem.trim(), 10);
      if (Number.isFinite(parsedRam) && parsedRam > 0) {
        totalRamBytes = parsedRam;
      }
    }
  } catch {
    // fallback to os.totalmem()
  }
  const cpuThreads = os.cpus()?.length || 4; // safe fallback

  const gpus: GpuInfo[] = [];

  if (process.platform === "win32" || process.platform === "linux") {
    // Probe NVIDIA and ROCm concurrently so hybrid hosts report all GPUs without serial latency.
    const [nvidiaResult, rocmResult] = await Promise.allSettled([
      execPromise([
        commandPaths.nvidiaSmi,
        "--query-gpu=memory.total,name",
        "--format=csv,noheader",
      ]),
      execPromise([commandPaths.rocmSmi, "--showmeminfo", "vram", "--json"]),
    ]);

    let hasNvidia = false;
    if (nvidiaResult.status === "fulfilled") {
      const lines = nvidiaResult.value.trim().split("\n");
      for (const line of lines) {
        if (!line.trim()) continue;
        const parts = line.split(",");
        if (parts.length >= 2) {
          let memStr = parts[0]?.trim();
          const name = parts[1]?.trim();
          if (memStr?.endsWith("MiB")) {
            memStr = memStr.replace(/MiB$/, "").trim();
          }
          if (memStr && name) {
            const vramMb = Number.parseFloat(memStr);
            if (!Number.isNaN(vramMb)) {
              gpus.push({
                name,
                vramBytes: vramMb * 1024 * 1024,
                backend: "cuda",
              });
              hasNvidia = true;
            }
          }
        }
      }
    }

    if (rocmResult.status === "fulfilled") {
      try {
        const parsed = JSON.parse(rocmResult.value);
        for (const key of Object.keys(parsed)) {
          if (key.startsWith("card")) {
            const card = parsed[key];
            const vramUsed = Number.parseFloat(card["VRAM Total Memory (B)"] || "0");
            if (vramUsed > 0) {
              gpus.push({
                name: `AMD Radeon (${key})`,
                vramBytes: vramUsed,
                backend: "rocm",
              });
            }
          }
        }
      } catch {
        // Ignore malformed rocm-smi output
      }
    }

    if (!hasNvidia && process.platform === "win32" && gpus.length === 0) {
      try {
        const psOutput = await execPromise([
          commandPaths.powershell,
          "-NoProfile",
          "-Command",
          WINDOWS_WMI_VIDEO_CONTROLLER_SCRIPT,
        ]);
        gpus.push(...__parseWindowsWmiVideoControllers(psOutput));
      } catch {
        // Ignore Windows WMI fallback errors.
      }
    }
  } else if (process.platform === "darwin") {
    try {
      const output = await execPromise([commandPaths.systemProfiler, "SPDisplaysDataType"]);
      gpus.push(...__parseDarwinDisplaysOutput(output, process.arch, totalRamBytes));
    } catch {
      if (process.arch === "arm64") {
        gpus.push({
          name: "Apple Metal GPU",
          vramBytes: Math.floor(totalRamBytes * 0.75),
          backend: "metal",
        });
      }
    }
  }

  return {
    totalRamBytes,
    cpuThreads,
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
