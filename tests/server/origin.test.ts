/**
 * @packageDocumentation
 * Tests for Origin / Host CSRF guards used by the HTTP and WebSocket routers.
 */

import { describe, expect, it } from "bun:test";
import {
  isAllowedHostHeader,
  isAllowedMutationOrigin,
  isAllowedOriginHost,
  isAllowedWebSocketOrigin,
  isLoopbackHostname,
  isProductionMode,
} from "../../src/server/origin";

describe("origin checks", () => {
  it("treats localhost and loopback addresses as loopback", () => {
    expect(isLoopbackHostname("localhost")).toBe(true);
    expect(isLoopbackHostname("127.0.0.1")).toBe(true);
    expect(isLoopbackHostname("::1")).toBe(true);
    expect(isLoopbackHostname("evil.example")).toBe(false);
  });

  it("allows missing Origin on mutating loopback requests used by tests and curl", () => {
    const req = new Request("http://localhost/api/chats", { method: "POST" });
    expect(isAllowedMutationOrigin(req)).toBe(true);
  });

  it("rejects mutating requests from a third-party website", () => {
    const req = new Request("http://127.0.0.1:11435/api/chats", {
      method: "POST",
      headers: { Origin: "https://evil.example" },
    });
    expect(isAllowedMutationOrigin(req)).toBe(false);
  });

  it("requires Origin on WebSocket upgrades", () => {
    const missing = new Request("http://localhost/ws");
    expect(isAllowedWebSocketOrigin(missing)).toBe(false);

    const local = new Request("http://localhost/ws", {
      headers: { Origin: "http://127.0.0.1:3000" },
    });
    expect(isAllowedWebSocketOrigin(local)).toBe(true);

    const remote = new Request("http://localhost/ws", {
      headers: { Origin: "https://evil.example" },
    });
    expect(isAllowedWebSocketOrigin(remote)).toBe(false);
  });

  it("blocks DNS rebinding where Origin matches a non-loopback Host header", () => {
    expect(isAllowedOriginHost("evil.example", "evil.example")).toBe(false);

    const rebindMutation = new Request("http://evil.example:11435/api/settings", {
      method: "PUT",
      headers: {
        Host: "evil.example:11435",
        Origin: "http://evil.example:11435",
      },
    });
    expect(isAllowedHostHeader(rebindMutation)).toBe(false);
    expect(isAllowedMutationOrigin(rebindMutation)).toBe(false);

    const rebindWs = new Request("http://evil.example:11435/ws", {
      headers: {
        Host: "evil.example:11435",
        Origin: "http://evil.example:11435",
      },
    });
    expect(isAllowedWebSocketOrigin(rebindWs)).toBe(false);

    const rebindGet = new Request("http://evil.example:11435/api/settings", {
      method: "GET",
      headers: { Host: "evil.example:11435" },
    });
    expect(isAllowedHostHeader(rebindGet)).toBe(false);
  });

  it("enforces matching Origin port in production mode", () => {
    const prevEnv = process.env.NODE_ENV;
    process.env.NODE_ENV = "production";
    try {
      const mismatchedPort = new Request("http://127.0.0.1:11435/api/settings", {
        method: "PUT",
        headers: {
          Host: "127.0.0.1:11435",
          Origin: "http://127.0.0.1:3000",
        },
      });
      expect(isAllowedMutationOrigin(mismatchedPort)).toBe(false);

      const matchedPort = new Request("http://127.0.0.1:11435/api/settings", {
        method: "PUT",
        headers: {
          Host: "127.0.0.1:11435",
          Origin: "http://127.0.0.1:11435",
        },
      });
      expect(isAllowedMutationOrigin(matchedPort)).toBe(true);
    } finally {
      if (prevEnv === undefined) {
        delete process.env["NODE_ENV"];
      } else {
        process.env["NODE_ENV"] = prevEnv;
      }
    }
  });

  it("rejects Host headers containing userinfo, paths, or invalid ports", () => {
    for (const badHost of [
      "evil@127.0.0.1:11435",
      "127.0.0.1:11435/extra",
      "127.0.0.1:99999",
      "127.0.0.1:0",
      "localhost:abc",
    ]) {
      const req = new Request("http://127.0.0.1:11435/api/settings", {
        headers: { Host: badHost },
      });
      expect(isAllowedHostHeader(req)).toBe(false);
    }
    expect(
      isAllowedHostHeader(
        new Request("http://[::1]:11435/api/settings", { headers: { Host: "[::1]:11435" } }),
      ),
    ).toBe(true);
  });

  it("only treats dist/server entrypoints as production mode, not arbitrary paths containing dist", () => {
    expect(
      isProductionMode("development", "/home/user/distributed-apps/llamaforge/src/server/index.ts"),
    ).toBe(false);
    expect(
      isProductionMode("development", "C:\\users\\dist\\llamaforge\\src\\server\\index.ts"),
    ).toBe(false);
    expect(isProductionMode("development", "/app/dist/server/index.js")).toBe(true);
    expect(isProductionMode("development", "D:\\llamaforge\\dist\\server\\index.js")).toBe(true);
    expect(isProductionMode("production", "/app/src/server/index.ts")).toBe(true);
  });
});
