/**
 * @packageDocumentation
 * Tests for hardware probing and system capability detection.
 */

import { beforeAll, describe, expect, it } from "bun:test";
import {
  __execHardwareCommandForTests,
  __parseDarwinDisplaysOutput,
  __parseDarwinVmStat,
  __parseLinuxCpuInfo,
  __parseLinuxMemInfo,
  __parseNvidiaSmiOutput,
  __parseRocmSmiOutput,
  __parseWindowsCpuCores,
  __parseWindowsWmiVideoControllers,
  getHardwareInfo,
} from "../../src/server/hardwareProbe";
import { initDb } from "../../src/server/persistence/db";

describe("hardwareProbe", () => {
  beforeAll(async () => {
    await initDb();
  });

  it("returns initialized hardware structure with valid numbers", async () => {
    const hw = await getHardwareInfo();

    expect(hw.totalRamBytes).toBeGreaterThan(0);
    expect(hw.cpuThreads).toBeGreaterThan(0);

    expect(Array.isArray(hw.gpus)).toBe(true);
    for (const gpu of hw.gpus) {
      expect(typeof gpu.name).toBe("string");
      expect(gpu.vramBytes).toBeGreaterThan(0);
      expect(["cuda", "metal", "rocm", "vulkan", "cpu", "unknown"]).toContain(gpu.backend);
    }
  });

  it("classifies WMI video controller fallback entries as unknown backends", () => {
    const gpus = __parseWindowsWmiVideoControllers(
      JSON.stringify([
        { Name: "NVIDIA GeForce RTX 4080", AdapterRAM: 17163091968 },
        { Name: "Microsoft Basic Display Adapter", AdapterRAM: 0 },
      ]),
    );

    expect(gpus).toHaveLength(2);
    expect(gpus[0]?.backend).toBe("unknown");
    expect(gpus[0]?.vramBytes).toBe(17163091968);
    expect(gpus[1]?.backend).toBe("unknown");
  });

  it("prefers a 64-bit qwMemorySize over a 32-bit AdapterRAM ceiling", () => {
    const gpus = __parseWindowsWmiVideoControllers(
      JSON.stringify([
        {
          Name: "NVIDIA GeForce RTX 4090",
          AdapterRAM: -1048576,
          qwMemorySize: 25769803776,
        },
      ]),
    );

    expect(gpus[0]?.vramBytes).toBe(25769803776);
  });

  it("aborts hung hardware probe subprocesses once the timeout elapses", async () => {
    const start = Date.now();
    await expect(
      __execHardwareCommandForTests([process.execPath, "-e", "setTimeout(() => {}, 10000)"], 150),
    ).rejects.toThrow("timed out");
    expect(Date.now() - start).toBeLessThan(3000);
  });

  it("does not fabricate 75% unified Metal VRAM on Intel Macs while keeping unified memory for Apple Silicon", () => {
    const ram = 32 * 1024 * 1024 * 1024;
    const intelOutput = [
      "Graphics/Displays:",
      "    AMD Radeon Pro 5500M:",
      "      Chipset Model: AMD Radeon Pro 5500M",
      "      VRAM (Total): 4 GB",
      "      Metal Support: Metal 3",
      "    Intel UHD Graphics 630:",
      "      Chipset Model: Intel UHD Graphics 630",
    ].join("\n");
    const intelGpus = __parseDarwinDisplaysOutput(intelOutput, "x64", ram);
    expect(intelGpus).toHaveLength(1);
    expect(intelGpus[0]?.name).toBe("AMD Radeon Pro 5500M");
    expect(intelGpus[0]?.vramBytes).toBe(4 * 1024 * 1024 * 1024);

    const appleSiliconOutput = [
      "Graphics/Displays:",
      "    Apple M3 Max:",
      "      Chipset Model: Apple M3 Max",
    ].join("\n");
    const armGpus = __parseDarwinDisplaysOutput(appleSiliconOutput, "arm64", ram);
    expect(armGpus).toHaveLength(1);
    expect(armGpus[0]?.name).toBe("Apple M3 Max");
    expect(armGpus[0]?.vramBytes).toBe(Math.floor(ram * 0.75));
  });

  it("parses nvidia-smi total and live free VRAM across single, multi-GPU, and [N/A] rows", () => {
    const output = [
      "16376 MiB, 14820 MiB, NVIDIA GeForce RTX 4080 SUPER",
      "24564 MiB, [N/A], NVIDIA GeForce RTX 4090",
      "8192 MiB, NVIDIA GeForce RTX 3070",
    ].join("\n");
    const gpus = __parseNvidiaSmiOutput(output);
    expect(gpus).toHaveLength(3);
    expect(gpus[0]).toEqual({
      name: "NVIDIA GeForce RTX 4080 SUPER",
      vramBytes: 16376 * 1024 * 1024,
      freeVramBytes: 14820 * 1024 * 1024,
      backend: "cuda",
    });
    expect(gpus[1]?.freeVramBytes).toBeUndefined();
    expect(gpus[1]?.vramBytes).toBe(24564 * 1024 * 1024);
    expect(gpus[2]?.name).toBe("NVIDIA GeForce RTX 3070");
    expect(gpus[2]?.vramBytes).toBe(8192 * 1024 * 1024);
  });

  it("parses rocm-smi total and live free VRAM", () => {
    const json = JSON.stringify({
      card0: {
        "VRAM Total Memory (B)": "17163091968",
        "VRAM Total Used Memory (B)": "2147483648",
      },
    });
    const gpus = __parseRocmSmiOutput(json);
    expect(gpus).toHaveLength(1);
    expect(gpus[0]?.backend).toBe("rocm");
    expect(gpus[0]?.vramBytes).toBe(17163091968);
    expect(gpus[0]?.freeVramBytes).toBe(17163091968 - 2147483648);
  });

  it("detects physical cores and hybrid P-cores on Windows and Linux", () => {
    // Hybrid Intel i7-13700K: 16 physical (8P + 8E), 24 logical
    expect(
      __parseWindowsCpuCores(JSON.stringify({ NumberOfCores: 16, NumberOfLogicalProcessors: 24 })),
    ).toEqual({ physicalCores: 16, performanceCores: 8 });
    // Symmetric AMD Ryzen 7: 8 physical, 16 logical
    expect(
      __parseWindowsCpuCores(JSON.stringify({ NumberOfCores: 8, NumberOfLogicalProcessors: 16 })),
    ).toEqual({ physicalCores: 8 });
    // Multi-socket array
    expect(
      __parseWindowsCpuCores(
        JSON.stringify([
          { NumberOfCores: 8, NumberOfLogicalProcessors: 16 },
          { NumberOfCores: 8, NumberOfLogicalProcessors: 16 },
        ]),
      ),
    ).toEqual({ physicalCores: 16 });

    const linuxHybridCpuInfo = [
      "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0",
      "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 0",
      "processor\t: 2\nphysical id\t: 0\ncore id\t\t: 1",
      "processor\t: 3\nphysical id\t: 0\ncore id\t\t: 1",
      "processor\t: 4\nphysical id\t: 0\ncore id\t\t: 2",
      "processor\t: 5\nphysical id\t: 0\ncore id\t\t: 3",
    ].join("\n\n");
    expect(__parseLinuxCpuInfo(linuxHybridCpuInfo)).toEqual({
      physicalCores: 4,
      performanceCores: 2,
    });
  });

  it("parses Linux /proc/meminfo MemAvailable and macOS vm_stat reclaimable memory", () => {
    const meminfo = [
      "MemTotal:       32864000 kB",
      "MemFree:         2000000 kB",
      "MemAvailable:   24576000 kB",
    ].join("\n");
    expect(__parseLinuxMemInfo(meminfo)).toEqual({
      totalRamBytes: 32864000 * 1024,
      availableRamBytes: 24576000 * 1024,
    });

    const vmStat = [
      "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
      "Pages free:                             100000.",
      "Pages inactive:                         200000.",
      "Pages speculative:                       50000.",
      "Pages purgeable:                         50000.",
    ].join("\n");
    expect(__parseDarwinVmStat(vmStat)).toBe(400000 * 16384);
  });
});
