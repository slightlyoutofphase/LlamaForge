/**
 * @packageDocumentation
 * Tests for tool schema generation and response parsing utilities.
 */

import { afterAll, afterEach, beforeAll, describe, expect, it } from "bun:test";
import calculateTool, {
  __armCalculateWorkerDelay,
  resolveCalculateWorkerUrl,
  shutdownCalculateWorker,
} from "../../src/server/builtinTools/calculate";
import { generateGrammarFromSchema } from "../../src/server/tools";

describe("tools", () => {
  afterEach(() => {
    const {
      __setToolApprovalTimeoutMs,
      cancelPendingApprovals,
    } = require("../../src/server/tools");
    __setToolApprovalTimeoutMs(120000);
    cancelPendingApprovals();
  });

  it("generates a valid gbnf string for simple types", () => {
    const schema = {
      type: "object",
      properties: {
        location: { type: "string" },
      },
      required: ["location"],
    };
    const gbnf = generateGrammarFromSchema(schema);
    expect(typeof gbnf).toBe("string");
    expect(gbnf.length).toBeGreaterThan(0);
    expect(gbnf).toContain("root ::= ");
  });

  const { executeTool } = require("../../src/server/tools");

  beforeAll(async () => {
    const result = await executeTool("calculate", JSON.stringify({ expression: "1+1" }));
    expect(JSON.parse(result).result).toBe(2);
  }, 30_000);

  afterAll(() => {
    shutdownCalculateWorker();
  });

  it("executes get_datetime tool", async () => {
    const result = await executeTool("get_datetime", "{}");
    const parsed = JSON.parse(result);
    expect(parsed.result).toBeDefined();
    expect(new Date(parsed.result).getTime()).not.toBeNaN();
  });

  it("executes calculate tool", async () => {
    const result = await executeTool("calculate", JSON.stringify({ expression: "10 + 20 * 2" }));
    const parsed = JSON.parse(result);
    expect(parsed.result).toBe(50);
  });

  it("handles calculate tool errors", async () => {
    const result = await executeTool(
      "calculate",
      JSON.stringify({ expression: "invalid + syntax" }),
    );
    const parsed = JSON.parse(result);
    expect(parsed.error).toBeDefined();
  });

  it("returns a tool error for malformed JSON arguments instead of throwing", async () => {
    const result = await executeTool("calculate", "{not json");
    const parsed = JSON.parse(result);
    expect(parsed.error).toContain("invalid JSON");
  });

  it("returns a tool error for non-object JSON arguments", async () => {
    const result = await executeTool("calculate", "[]");
    const parsed = JSON.parse(result);
    expect(parsed.error).toContain("JSON object");
  });

  it("returns a tool error when calculate is missing an expression", async () => {
    const result = await executeTool("calculate", "{}");
    const parsed = JSON.parse(result);
    expect(parsed.error).toContain("expression");
  });

  it("resolves the calculate worker next to source and under the server bundle", () => {
    const fromSource = resolveCalculateWorkerUrl();
    expect(fromSource.pathname.replaceAll("\\", "/")).toEndWith("/builtinTools/calculateWorker.ts");

    const fromBundle = resolveCalculateWorkerUrl("file:///D:/app/dist/server/index.js");
    expect(fromBundle.pathname.replaceAll("\\", "/")).toEndWith(
      "/dist/server/builtinTools/calculateWorker.js",
    );
  });

  it("evaluates 1+1 through the calculate worker", async () => {
    await expect(calculateTool.execute({ expression: "1+1" })).resolves.toEqual({ result: 2 });
  });

  it("keeps booleans and formats matrices, complex numbers, and units", async () => {
    const comparison = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "1 < 2" })),
    );
    expect(comparison.result).toBe(true);

    const matrix = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "[[1, 2], [3, 4]]" })),
    );
    expect(typeof matrix.result).toBe("string");
    expect(matrix.result).toContain("1");
    expect(matrix.result).toContain("4");

    const complex = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "sqrt(-1)" })),
    );
    expect(typeof complex.result).toBe("string");
    expect(complex.error).toBeUndefined();

    const unit = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "2 cm + 3 cm" })),
    );
    expect(typeof unit.result).toBe("string");
    expect(unit.result.toLowerCase()).toContain("cm");
  });

  it("rejects oversized calculate expressions and allocations without blocking", async () => {
    const tooLong = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: `1${"0".repeat(1000)}` })),
    );
    expect(tooLong.error).toContain("1,000");

    const started = Date.now();
    const hugeRange = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "range(0, 1e9)" })),
    );
    expect(hugeRange.error).toContain("10,000");
    expect(Date.now() - started).toBeLessThan(1_000);

    const colonRange = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "0:1e9" })),
    );
    expect(colonRange.error).toContain("10,000");

    const hugeZeros = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "zeros(1e5, 1e5)" })),
    );
    expect(hugeZeros.error).toContain("10,000");

    const recovered = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "1+1" })),
    );
    expect(recovered.result).toBe(2);
  });

  it("times out a stalled calculation and still evaluates the next one", async () => {
    await __armCalculateWorkerDelay(10_000);
    const started = Date.now();
    let ticks = 0;
    const timer = setInterval(() => {
      ticks += 1;
    }, 50);
    try {
      const stalled = JSON.parse(
        await executeTool("calculate", JSON.stringify({ expression: "1+1" })),
      );
      expect(stalled.error).toBe("Calculation timed out.");
      expect(Date.now() - started).toBeLessThan(4_000);
      expect(ticks).toBeGreaterThan(5);
    } finally {
      clearInterval(timer);
    }

    const recovered = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "1+1" })),
    );
    expect(recovered.result).toBe(2);
  }, 30_000);

  it("blocks config mutation, nested evaluate/symbolic helpers, and ragged array bypasses in calculate", async () => {
    for (const expr of [
      'config({ number: "BigNumber", precision: 100000 })',
      'evaluate("2+2")',
      'parse("2+2")',
      'compile("2+2")',
      'simplify("x + x")',
      'derivative("x^2", "x")',
      'rationalize("x^2 + 2*x + 1")',
    ]) {
      const parsed = JSON.parse(
        await executeTool("calculate", JSON.stringify({ expression: expr })),
      );
      expect(parsed.error).toContain("disabled");
    }

    const subsetResize = JSON.parse(
      await executeTool(
        "calculate",
        JSON.stringify({ expression: "subset([1], index(20000), 1)" }),
      ),
    );
    expect(subsetResize.error).toContain("10,000");

    const cartesian = JSON.parse(
      await executeTool(
        "calculate",
        JSON.stringify({ expression: "setCartesian(range(0, 200), range(0, 200))" }),
      ),
    );
    expect(cartesian.error).toContain("10,000");

    // Empty reverse range should succeed with empty result rather than tripping size limits.
    const emptyRange = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "range(100000, 0, 1)" })),
    );
    expect(emptyRange.error).toBeUndefined();
    expect(emptyRange.result).toBe("[]");

    // Query-string module URLs still resolve to .ts worker.
    const withQuery = resolveCalculateWorkerUrl(
      "file:///repo/src/server/builtinTools/calculate.ts?mtime=123",
    );
    expect(withQuery.pathname.replaceAll("\\", "/")).toEndWith("/builtinTools/calculateWorker.ts");
  }, 30_000);

  it("executes the in-repo echo_text user tool when explicitly configured", async () => {
    const pathMod = await import("node:path");
    const { __setUserToolDirectories } = await import("../../src/server/toolRegistry");
    __setUserToolDirectories([pathMod.resolve(process.cwd(), "tools")]);
    try {
      const result = await executeTool("echo_text", JSON.stringify({ text: "hello from bun" }));
      const parsed = JSON.parse(result);
      expect(parsed.result).toBe("hello from bun");
    } finally {
      __setUserToolDirectories(null);
    }
  });

  it("returns a tool error for unknown tool names", async () => {
    const result = await executeTool("not_a_real_tool", "{}");
    const parsed = JSON.parse(result);
    expect(parsed.error).toContain("not found");
  });

  it("surfaces thrown errors from user tools as JSON instead of rejecting", async () => {
    const pathMod = await import("node:path");
    const { __setUserToolDirectories } = await import("../../src/server/toolRegistry");
    __setUserToolDirectories([pathMod.resolve(process.cwd(), "tools")]);
    try {
      const result = await executeTool("echo_text", JSON.stringify({ text: 12 }));
      const parsed = JSON.parse(result);
      expect(parsed.error).toContain("string text");
    } finally {
      __setUserToolDirectories(null);
    }
  });

  const {
    __setToolApprovalTimeoutMs,
    waitForToolApproval,
    resolveToolApproval,
    cancelPendingApprovals,
  } = require("../../src/server/tools");

  it("handles tool approval routing securely", async () => {
    const approvalPromise = waitForToolApproval("chat-123", "call-456");

    // Unrelated cancel should not affect it
    cancelPendingApprovals("chat-999");

    // Proper resolution
    resolveToolApproval("call-456", true, '{"edited":true}');

    const result = await approvalPromise;
    expect(result.approved).toBe(true);
    expect(result.editedArguments).toBe('{"edited":true}');
  });

  it("handles pending tool cancellations by chat ID", async () => {
    const approvalPromise = waitForToolApproval("chat-111", "call-888");
    cancelPendingApprovals("chat-111");

    const result = await approvalPromise;
    expect(result.approved).toBe(false);
    expect(result.editedArguments).toBeUndefined();
  });

  it("handles global pending tool cancellations", async () => {
    const p1 = waitForToolApproval("c1", "t1");
    const p2 = waitForToolApproval("c2", "t2");

    cancelPendingApprovals(); // No ID = clear all

    const r1 = await p1;
    const r2 = await p2;
    expect(r1.approved).toBe(false);
    expect(r2.approved).toBe(false);
  });

  it("times out delayed tool approvals", async () => {
    __setToolApprovalTimeoutMs(20);

    const result = await waitForToolApproval("chat-timeout", "tool-timeout");
    expect(result.approved).toBe(false);
    expect(result.reason).toBe("timeout");
  });

  it("surfaces rejected tool approvals explicitly", async () => {
    const approvalPromise = waitForToolApproval("chat-reject", "tool-reject");
    resolveToolApproval("tool-reject", false);

    const result = await approvalPromise;
    expect(result.approved).toBe(false);
    expect(result.reason).toBe("rejected");
  });

  it("clears pending approvals when the client disconnects", async () => {
    const approvalPromise = waitForToolApproval("chat-disconnect", "tool-disconnect");
    cancelPendingApprovals(undefined, "disconnected");

    const result = await approvalPromise;
    expect(result.approved).toBe(false);
    expect(result.reason).toBe("disconnected");
  });

  it("clears pending approvals when the model unloads", async () => {
    const approvalPromise = waitForToolApproval("chat-unload", "tool-unload");
    cancelPendingApprovals(undefined, "unloaded");

    const result = await approvalPromise;
    expect(result.approved).toBe(false);
    expect(result.reason).toBe("unloaded");
  });

  it("scopes generation-level approval cancellation and settles duplicate toolCallIds cleanly", async () => {
    const gen1 = waitForToolApproval("chat-scoped", "tc-gen1", "gen-1");
    const gen2 = waitForToolApproval("chat-scoped", "tc-gen2", "gen-2");

    // Old generation's finally cleanup must not cancel the new generation's approval on the same chat.
    cancelPendingApprovals("chat-scoped", "cancelled", "gen-1");
    expect((await gen1).reason).toBe("cancelled");

    // Empty-string chatId must not bypass ownership check.
    expect(resolveToolApproval("tc-gen2", true, undefined, "")).toBe("chat_mismatch");
    expect(resolveToolApproval("tc-gen2", true, undefined, "chat-scoped")).toBe("resolved");
    expect((await gen2).approved).toBe(true);

    // Re-registering the same toolCallId settles the previous waiter instead of hanging it.
    const dup1 = waitForToolApproval("chat-dup", "tc-dup", "gen-a");
    const dup2 = waitForToolApproval("chat-dup", "tc-dup", "gen-b");
    expect((await dup1).reason).toBe("cancelled");
    expect(resolveToolApproval("tc-dup", true, undefined, "chat-dup")).toBe("resolved");
    expect((await dup2).approved).toBe(true);
  });

  it("scopes pending approvals by chatId so concurrent chats reusing call_0 do not cancel each other", async () => {
    const chatA = waitForToolApproval("chat-A", "call_0", "gen-A");
    const chatB = waitForToolApproval("chat-B", "call_0", "gen-B");

    expect(resolveToolApproval("call_0", true, '{"a":1}', "chat-A")).toBe("resolved");
    expect(resolveToolApproval("call_0", false, undefined, "chat-B")).toBe("resolved");

    expect(await chatA).toEqual({ approved: true, editedArguments: '{"a":1}', reason: "approved" });
    expect(await chatB).toEqual({
      approved: false,
      editedArguments: undefined,
      reason: "rejected",
    });
  });

  it("enforces allowedTools, execution timeouts, abort signals, and result clamping in executeTool", async () => {
    const { MAX_TOOL_RESULT_CHARS } = await import("../../src/server/tools");
    const fsMod = await import("node:fs/promises");
    const osMod = await import("node:os");
    const pathMod = await import("node:path");
    const { __setUserToolDirectories } = await import("../../src/server/toolRegistry");

    // Allowlist check blocks enabled-in-registry tools not in the active preset set.
    const blocked = JSON.parse(
      await executeTool("calculate", JSON.stringify({ expression: "2+2" }), {
        allowedTools: new Set(["get_datetime"]),
      }),
    );
    expect(blocked.error).toContain("not enabled in the active inference preset");

    // User tools testing timeout, abort signal propagation, and oversized output clamping.
    const tmpToolsDir = await fsMod.mkdtemp(
      pathMod.join(osMod.tmpdir(), "llamaforge-tools-guard-"),
    );
    await Bun.write(
      pathMod.join(tmpToolsDir, "slow_tool.ts"),
      `export default {
        name: "slow_tool",
        description: "Waits for timeout or abort",
        parameters: { type: "object", properties: {} },
        execute(_args, ctx) {
          return new Promise((resolve) => {
            const timer = setTimeout(() => resolve({ ok: true }), 5000);
            ctx?.signal?.addEventListener("abort", () => {
              clearTimeout(timer);
              resolve({ aborted: true });
            });
          });
        },
      };`,
    );
    await Bun.write(
      pathMod.join(tmpToolsDir, "huge_tool.ts"),
      `export default {
        name: "huge_tool",
        description: "Returns a giant payload",
        parameters: { type: "object", properties: {} },
        execute() {
          return { text: "Z".repeat(300000) };
        },
      };`,
    );
    __setUserToolDirectories([tmpToolsDir]);
    try {
      const timedOut = JSON.parse(await executeTool("slow_tool", "{}", { timeoutMs: 30 }));
      expect(timedOut.error).toContain("timed out");

      const ac = new AbortController();
      setTimeout(() => ac.abort(), 15);
      const cancelled = JSON.parse(
        await executeTool("slow_tool", "{}", { signal: ac.signal, timeoutMs: 5000 }),
      );
      expect(cancelled.error).toContain("cancelled");

      const hugeRaw = await executeTool("huge_tool", "{}");
      expect(hugeRaw.length).toBeLessThanOrEqual(MAX_TOOL_RESULT_CHARS);
      const hugeParsed = JSON.parse(hugeRaw);
      expect(hugeParsed.truncated).toBe(true);
      expect(hugeParsed.originalLength).toBeGreaterThan(MAX_TOOL_RESULT_CHARS);
    } finally {
      __setUserToolDirectories(null);
      await fsMod.rm(tmpToolsDir, { recursive: true, force: true });
    }
  });

  it("blocks oversized matrix multiplication and broadcasted elementwise allocations in calculate", async () => {
    for (const expr of [
      "ones(1000, 1) * ones(1, 1000)",
      "ones(1000, 1) + ones(1, 1000)",
      "ones(1000, 1) - ones(1, 1000)",
      "ones(1000, 1) .* ones(1, 1000)",
      "ones(1000, 1) ./ ones(1, 1000)",
      "ones(1000, 1) .^ ones(1, 1000)",
      "ones(1000, 1) / ones(1000, 1)",
    ]) {
      const parsed = JSON.parse(
        await executeTool("calculate", JSON.stringify({ expression: expr })),
      );
      expect(parsed.error).toContain("10,000");
    }

    // Small matrix multiplication and scalar arithmetic continue to work normally.
    const smallMat = JSON.parse(
      await executeTool(
        "calculate",
        JSON.stringify({ expression: "[[1, 2], [3, 4]] * [[2, 0], [1, 2]]" }),
      ),
    );
    expect(smallMat.error).toBeUndefined();
    expect(smallMat.result).toBe("[[4, 4], [10, 8]]");
  });
});
