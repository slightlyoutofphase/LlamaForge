/**
 * @packageDocumentation
 * Focused tests for root app-shell settings behavior.
 */

import { afterAll, afterEach, beforeEach, describe, expect, it, mock } from "bun:test";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useAppStore } from "../../src/client/store";
import { useUiStore } from "../../src/client/uiStore";
import { asFetch } from "../fixtures";

/**
 * Router link stand-in for the app shell tests.
 *
 * @param children - Link contents.
 * @param className - Class forwarded onto the anchor.
 * @param to - Destination href.
 * @param props - Remaining anchor attributes.
 * @returns An anchor the shell can render without a router.
 */
function AppShellLink({ children, className, to, ...props }: any) {
  return (
    <a href={to} className={className} {...props}>
      {children}
    </a>
  );
}

/**
 * Router outlet stand-in for the app shell tests.
 *
 * @returns A placeholder the shell renders as its route content.
 */
function AppShellOutlet() {
  return <div data-testid="app-outlet">Outlet</div>;
}

let App: typeof import("../../src/client/App").default;
let navigateSpy = mock();
let queryClient: QueryClient;
let originalFetch: typeof global.fetch;

const appSettings = {
  theme: "dark",
  accentColor: "#7c3aed",
  fontSize: 17,
  showConsoleOnStartup: true,
};

const defaultAppState = {
  connectWs: mock().mockResolvedValue(undefined),
  disconnectWs: mock().mockResolvedValue(undefined),
  fetchHardware: mock().mockResolvedValue(undefined),
  fetchModels: mock().mockResolvedValue(undefined),
  fetchServerStatus: mock().mockResolvedValue(undefined),
  refreshProcessUsage: mock().mockResolvedValue(undefined),
  refreshContextUsage: mock().mockResolvedValue(undefined),
  unloadModel: mock().mockResolvedValue(undefined),
  serverStatus: "idle" as const,
  isConnected: true,
  errorMessage: null,
  errorActionLabel: null,
  errorAction: null,
  clearError: mock(),
  notifications: [],
  removeNotification: mock(),
  currentChatId: null,
};

describe("App shell settings", () => {
  beforeEach(() => {
    originalFetch = global.fetch;
  });

  beforeEach(async () => {
    mock.restore();
    cleanup();
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    document.documentElement.style.fontSize = "";
    document.documentElement.className = "";
    navigateSpy = mock();
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify(appSettings), {
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (url.includes("/api/chats") && (init?.method ?? "GET") === "POST") {
          return Promise.resolve(
            new Response(JSON.stringify({ id: "created-chat", name: "New Chat" }), {
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (url.includes("/api/presets/load") || url.includes("/api/presets/inference")) {
          return Promise.resolve(
            new Response(JSON.stringify([]), {
              headers: { "Content-Type": "application/json" },
            }),
          );
        }

        return Promise.resolve(
          new Response(JSON.stringify({}), {
            headers: { "Content-Type": "application/json" },
          }),
        );
      }),
    );

    await mock.module("@tanstack/react-router", () => ({
      useLocation: () => ({ pathname: "/" }),
      useNavigate: () => navigateSpy,
      useParams: () => ({}),
      Link: AppShellLink,
      Outlet: AppShellOutlet,
    }));

    useAppStore.setState(defaultAppState);
    useUiStore.setState({ rightPanelView: null, activePresetId: null, isConsoleVisible: false });

    const appModule = await import(`../../src/client/App.tsx?cachebust=${Date.now()}`);
    App = appModule.default;
  });

  afterEach(() => {
    cleanup();
    mock.restore();
    global.fetch = originalFetch;
  });

  afterAll(() => {
    mock.restore();
  });

  /**
   * Renders the app shell and waits for the settings query to settle.
   *
   * App applies theme/font/console state from `/api/settings` after mount.
   * Waiting here keeps those updates inside Testing Library's `act` boundary.
   *
   * @returns No return value.
   */
  async function renderApp(): Promise<void> {
    render(
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>,
    );
    await waitFor(() => {
      expect(document.documentElement.style.fontSize).toBe("17px");
    });
  }

  it("applies the configured root font size and opens the console on startup", async () => {
    await renderApp();
    expect(useUiStore.getState().isConsoleVisible).toBe(true);
  });

  it("creates and opens a chat when the chat workspace button is clicked without an active chat", async () => {
    await renderApp();

    fireEvent.click(screen.getByTitle("Chat Workspace"));

    await waitFor(() => {
      expect(navigateSpy).toHaveBeenCalledWith({
        to: "/chat/$chatId",
        params: { chatId: "created-chat" },
      });
    });
  });

  it("shows the model load overlay progress bar over the shell while a model is loading", async () => {
    useAppStore.setState({
      ...defaultAppState,
      serverStatus: "loading",
      loadProgress: 42,
      loadProgressStage: "text_model",
      loadProgressDetail: "Loading model weights",
    });

    await renderApp();

    expect(screen.getByText("Loading model")).toBeTruthy();
    expect(screen.getByText("42%")).toBeTruthy();
    expect(screen.getByText("Loading model weights")).toBeTruthy();
    expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("42");
    expect(screen.getByRole("alertdialog")).toBeTruthy();
  });

  it("renders the status bar with context and memory meters", async () => {
    useAppStore.setState({
      ...defaultAppState,
      processUsage: { ramBytes: 1024 ** 3, vramBytes: 0, llamaServerPid: null },
    });

    await renderApp();

    const statusBar = await screen.findByTestId("status-bar");
    expect(statusBar.textContent).toContain("Context:");
    expect(statusBar.textContent).toContain("System RAM:");
    expect(statusBar.textContent).toContain("VRAM:");
  });

  it("keeps every line of a multi-line error in the banner", async () => {
    const lines = Array.from({ length: 12 }, (_unused, index) => `log line ${index + 1}`);
    useAppStore.setState({
      ...defaultAppState,
      errorMessage: lines.join("\n"),
    });

    await renderApp();

    const banner = document.querySelector(".whitespace-pre-wrap");
    expect(banner?.textContent).toBe(lines.join("\n"));
  });

  it("disables top-bar Unload Model during generation or tool approval and notifies on New Chat failure (M21, L10)", async () => {
    const unloadSpy = mock();
    global.fetch = asFetch(
      mock((input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/api/settings")) {
          return Promise.resolve(
            new Response(JSON.stringify({ ...appSettings, accentColor: "" }), {
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        if (url.includes("/api/chats") && init?.method === "POST") {
          return Promise.resolve(new Response("Database locked", { status: 500 }));
        }
        return Promise.resolve(
          new Response(JSON.stringify([]), { headers: { "Content-Type": "application/json" } }),
        );
      }),
    );

    useAppStore.setState({
      ...defaultAppState,
      serverStatus: "running",
      isGenerating: true,
      notifications: [],
      unloadModel: unloadSpy,
    });
    document.documentElement.style.setProperty("--color-accent", "#123456");

    await renderApp();

    const unloadBtn = screen.getByRole("button", { name: "Unload Model" }) as HTMLButtonElement;
    expect(unloadBtn.disabled).toBe(true);
    fireEvent.click(unloadBtn);
    expect(unloadSpy).not.toHaveBeenCalled();

    // Falsy accentColor must remove the --color-accent override.
    expect(document.documentElement.style.getPropertyValue("--color-accent")).toBe("");

    // Failed POST /api/chats must surface a notification instead of failing silently.
    fireEvent.click(screen.getByTitle("Chat Workspace"));
    await waitFor(() => {
      expect(
        useAppStore
          .getState()
          .notifications.some(
            (note) => note.message === "Database locked" && note.type === "error",
          ),
      ).toBe(true);
    });
  });

  it("invalidates chat list on chats-invalidate without firing redundant context-usage refresh", async () => {
    const refreshContextSpy = mock().mockResolvedValue(undefined);
    useAppStore.setState({
      ...defaultAppState,
      refreshContextUsage: refreshContextSpy,
    });
    const invalidateSpy = mock(queryClient.invalidateQueries.bind(queryClient));
    queryClient.invalidateQueries = invalidateSpy as typeof queryClient.invalidateQueries;

    await renderApp();
    refreshContextSpy.mockClear();
    invalidateSpy.mockClear();

    window.dispatchEvent(new CustomEvent("llamaforge:chats-invalidate"));
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ["chats"] });
    expect(refreshContextSpy).not.toHaveBeenCalled();

    window.dispatchEvent(new CustomEvent("llamaforge:presets-invalidate"));
    expect(refreshContextSpy).toHaveBeenCalledTimes(1);
  });
});
