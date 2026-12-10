/**
 * @packageDocumentation
 * Tests for LlamaForge-scoped process memory parsers.
 */

import { describe, expect, it, spyOn } from "bun:test";
import * as llamaServerModule from "../../src/server/llamaServer";
import { initDb, resetDb } from "../../src/server/persistence/db";
import {
  __resetProcessUsageCache,
  __resetWindowsGpuCounterCache,
  __setNativeProcessSnapshotEnabled,
  __setProcessSpawnObserver,
  attributeGpuMemoryBytes,
  getAppProcessUsage,
  isLlamaServerProcessName,
  parseDarwinPsSnapshot,
  parseGpuMemoryBytes,
  parseLinuxDrmFdinfo,
  parseLinuxProcStatPpid,
  parseNvidiaSmiComputeAppRows,
  parseNvidiaSmiProcessTable,
  parseProcStatusRssBytes,
  parseTasklistRow,
  parseWindowsGpuProcessMemory,
  parseWindowsProcessSnapshot,
  shouldSkipLiveProcessSample,
  summarizeDarwinPsSnapshot,
  summarizeWindowsProcessSnapshot,
} from "../../src/server/processUsage";
import { testLoadConfig } from "../fixtures";

describe("processUsage parsers", () => {
  it("parses Windows tasklist working-set bytes", () => {
    const line = `"llama-server.exe","43210","Console","1","1,234,567 K"`;
    expect(parseTasklistRow(line)).toEqual({
      imageName: "llama-server.exe",
      pid: 43210,
      workingSetBytes: 1234567 * 1024,
    });
  });

  it("parses Linux VmRSS from /proc status", () => {
    const status = [
      "Name: llama-server",
      "Pid: 99",
      "VmRSS:    204800 kB",
      "VmSize:  1000000 kB",
    ].join("\n");
    expect(parseProcStatusRssBytes(status)).toBe(204800 * 1024);
  });

  it("parses compute-app rows with process names and N/A memory", () => {
    const csv = [
      "pid, process_name, used_gpu_memory",
      "43210, llama-server.exe, 8192 MiB",
      "99, chrome.exe, [N/A]",
    ].join("\n");
    const rows = parseNvidiaSmiComputeAppRows(csv);
    expect(rows[0]).toEqual({
      pid: 43210,
      processName: "llama-server.exe",
      memoryBytes: 8192 * 1024 * 1024,
    });
    expect(rows[1]?.memoryBytes).toBeNull();
  });

  it("parses nvidia-smi process table rows including Windows WDDM C+G type and GPU counters", () => {
    const table = [
      "| NVIDIA-SMI 560.00 |",
      "| Processes:                                                              |",
      "|  GPU   GI   CI        PID   Type   Process name              GPU Memory |",
      "|=========================================================================|",
      "|    0   N/A  N/A      43210      C   llama-server.exe            4096MiB |",
      "|    0   N/A  N/A      54321    C+G   C:\\bin\\llama-server.exe     2048MiB |",
    ].join("\n");
    const rows = parseNvidiaSmiProcessTable(table);
    expect(rows).toHaveLength(2);
    expect(rows[0]?.pid).toBe(43210);
    expect(rows[0]?.memoryBytes).toBe(4096 * 1024 * 1024);
    expect(isLlamaServerProcessName(rows[0]?.processName)).toBe(true);
    expect(rows[1]?.pid).toBe(54321);
    expect(rows[1]?.memoryBytes).toBe(2048 * 1024 * 1024);
    expect(isLlamaServerProcessName(rows[1]?.processName)).toBe(true);

    const counters = parseWindowsGpuProcessMemory("pid_43210_luid_0x0 2147483648\npid_99 12");
    expect(counters.get(43210)).toBe(2147483648);
  });

  it("attributes VRAM by PID tree or llama-server process name", () => {
    const rows = [
      { pid: 11, processName: "chrome.exe", memoryBytes: 1024 * 1024 * 1024 },
      {
        pid: 22,
        processName: "C:\\\\bin\\\\llama-server.exe",
        memoryBytes: 8 * 1024 * 1024 * 1024,
      },
      { pid: 33, processName: "python.exe", memoryBytes: 2 * 1024 * 1024 * 1024 },
    ];
    expect(attributeGpuMemoryBytes(rows, new Set([33]))).toBe(10 * 1024 * 1024 * 1024);
    expect(parseGpuMemoryBytes("[N/A]")).toBeNull();
    expect(parseGpuMemoryBytes("1.5 GiB")).toBe(1.5 * 1024 * 1024 * 1024);
  });

  it("builds a Windows process tree and totals from one CIM snapshot", () => {
    const json = JSON.stringify([
      { ProcessId: 10, ParentProcessId: 1, Name: "bun.exe", WorkingSetSize: 1000 },
      { ProcessId: 20, ParentProcessId: 10, Name: "llama-server.exe", WorkingSetSize: 5000 },
      { ProcessId: 30, ParentProcessId: 20, Name: "ffmpeg.exe", WorkingSetSize: 2000 },
      { ProcessId: 40, ParentProcessId: 1, Name: "notepad.exe", WorkingSetSize: 9000 },
    ]);
    const records = parseWindowsProcessSnapshot(json);
    const summary = summarizeWindowsProcessSnapshot(records, 10);
    expect(summary.treePids).toEqual([10, 20, 30]);
    expect(summary.treeRssBytes).toBe(8000);
    expect(summary.llamaServer.get(20)).toBe(5000);
    expect(summary.llamaServer.has(40)).toBe(false);

    const single = parseWindowsProcessSnapshot(
      JSON.stringify({
        ProcessId: 7,
        ParentProcessId: 1,
        Name: "llama-server.exe",
        WorkingSetSize: 42,
      }),
    );
    expect(single).toEqual([
      { pid: 7, parentPid: 1, name: "llama-server.exe", workingSetBytes: 42 },
    ]);
  });

  it("reports zero VRAM without attributing foreign llama-server processes when idle", async () => {
    await initDb(":memory:");
    __resetProcessUsageCache();
    __resetWindowsGpuCounterCache();
    const pidSpy = spyOn(llamaServerModule, "getActiveServerPid").mockReturnValue(null);
    const commands: string[][] = [];
    __setProcessSpawnObserver((command) => {
      commands.push([...command]);
    });
    try {
      const usage = await getAppProcessUsage();
      expect(usage.ramBytes).toBeGreaterThan(0);
      expect(usage.vramBytes).toBe(0);
      expect(commands).toHaveLength(0);
    } finally {
      pidSpy.mockRestore();
      __setProcessSpawnObserver(null);
      __resetProcessUsageCache();
      resetDb();
    }
  });

  it("samples Windows processes natively via bun:ffi without spawning CIM, tasklist, or wmic", async () => {
    if (process.platform !== "win32") return;
    await initDb(":memory:");
    __setNativeProcessSnapshotEnabled(true);
    __resetProcessUsageCache();
    __resetWindowsGpuCounterCache();
    const pidSpy = spyOn(llamaServerModule, "getActiveServerPid").mockReturnValue(process.pid);
    const statusSpy = spyOn(llamaServerModule, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: testLoadConfig("cpu.gguf", { gpuLayers: 0 }),
    });
    const commands: string[][] = [];
    __setProcessSpawnObserver((command) => {
      commands.push([...command]);
    });
    try {
      const usage = await getAppProcessUsage();
      expect(usage.ramBytes).toBeGreaterThan(0);
      expect(usage.vramBytes).toBe(0);
      expect(usage.llamaServerPid).toBe(process.pid);
      // Native kernel32.dll snapshot + CPU-only load should spawn zero subprocesses.
      expect(commands).toHaveLength(0);
    } finally {
      pidSpy.mockRestore();
      statusSpy.mockRestore();
      __setProcessSpawnObserver(null);
      __resetProcessUsageCache();
      resetDb();
    }
  });

  it("falls back to one PowerShell CIM query without tasklist when native Windows snapshot is disabled", async () => {
    if (process.platform !== "win32") return;
    await initDb(":memory:");
    __setNativeProcessSnapshotEnabled(false);
    __resetProcessUsageCache();
    __resetWindowsGpuCounterCache();
    const pidSpy = spyOn(llamaServerModule, "getActiveServerPid").mockReturnValue(process.pid);
    const statusSpy = spyOn(llamaServerModule, "getServerStatus").mockReturnValue({
      status: "running",
      port: 8080,
      config: testLoadConfig("cpu.gguf", { gpuLayers: 0 }),
    });
    const commands: string[][] = [];
    __setProcessSpawnObserver((command) => {
      commands.push([...command]);
    });
    try {
      const usage = await getAppProcessUsage();
      expect(usage.ramBytes).toBeGreaterThan(0);
      const joined = commands.map((command) => command.join(" "));
      const cim = joined.filter((command) => command.includes("Get-CimInstance Win32_Process"));
      const tasklist = commands.filter((command) =>
        (command[0] ?? "").toLowerCase().includes("tasklist"),
      );
      const wmic = commands.filter((command) => (command[0] ?? "").toLowerCase() === "wmic");
      expect(cim).toHaveLength(1);
      expect(tasklist).toHaveLength(0);
      expect(wmic).toHaveLength(0);
    } finally {
      __setNativeProcessSnapshotEnabled(true);
      pidSpy.mockRestore();
      statusSpy.mockRestore();
      __setProcessSpawnObserver(null);
      __resetProcessUsageCache();
      resetDb();
    }
  }, 30_000);

  it("parses Linux /proc/<pid>/stat PPIDs and DRM fdinfo VRAM entries accurately", () => {
    expect(parseLinuxProcStatPpid("4242 (llama-server (gpu)) S 1001 4242 1001 0 -1")).toBe(1001);
    expect(parseLinuxProcStatPpid("invalid")).toBeNull();

    const amdFdinfo = [
      "pos:\t0",
      "flags:\t02100002",
      "drm-driver:\tamdgpu",
      "drm-client-id:\t77",
      "drm-memory-vram:\t8388608 KiB",
    ].join("\n");
    expect(parseLinuxDrmFdinfo(amdFdinfo)).toEqual({
      clientKey: "amdgpu:77",
      vramBytes: 8388608 * 1024,
    });

    const intelXeFdinfo = [
      "drm-driver:\txe",
      "drm-client-id:\t12",
      "drm-resident-vram0:\t2048 MiB",
    ].join("\n");
    expect(parseLinuxDrmFdinfo(intelXeFdinfo)).toEqual({
      clientKey: "xe:12",
      vramBytes: 2048 * 1024 * 1024,
    });

    expect(parseLinuxDrmFdinfo("pos:\t0\nflags:\t0100000\n")).toBeNull();
  });

  it("parses and summarizes macOS batched ps snapshots into a process tree and RSS map", () => {
    const psOut = [
      "  100     1   51200",
      "  200   100  204800",
      "  201   200   10240",
      "  300     1   99999",
    ].join("\n");
    const records = parseDarwinPsSnapshot(psOut);
    const summary = summarizeDarwinPsSnapshot(records, 200);
    expect(summary.treePids).toEqual([200, 201]);
    expect(summary.rssByPid.get(200)).toBe(204800 * 1024);
    expect(summary.rssByPid.get(201)).toBe(10240 * 1024);
  });

  it("skips live sampling only when a generation is in flight and a snapshot exists", () => {
    expect(shouldSkipLiveProcessSample(0, true)).toBe(false);
    expect(shouldSkipLiveProcessSample(1, false)).toBe(false);
    expect(shouldSkipLiveProcessSample(1, true)).toBe(true);
  });

  it("sums multi-GPU allocations belonging to the same PID", () => {
    const vram = attributeGpuMemoryBytes(
      [
        { pid: 4242, processName: "llama-server.exe", memoryBytes: 4 * 1024 * 1024 * 1024 },
        { pid: 4242, processName: "llama-server.exe", memoryBytes: 3 * 1024 * 1024 * 1024 },
        { pid: 9999, processName: "other.exe", memoryBytes: 2 * 1024 * 1024 * 1024 },
      ],
      new Set([4242]),
    );
    expect(vram).toBe(7 * 1024 * 1024 * 1024);
  });
});
