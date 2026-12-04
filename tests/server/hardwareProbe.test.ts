/**
 * @packageDocumentation
 * Tests for hardware probing and system capability detection.
 */

import { beforeAll, describe, expect, it } from "bun:test";
import {
  __execHardwareCommandForTests,
  __parseDarwinDisplaysOutput,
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
});
