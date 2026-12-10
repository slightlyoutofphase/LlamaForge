/**
 * @packageDocumentation
 * Root application layout component.
 * Manages global connectivity, theme injection, keyboard shortcuts, and the primary three-column grid.
 */

import { useQueryClient } from "@tanstack/react-query";
import { Link, Outlet, useLocation, useNavigate } from "@tanstack/react-router";
import { MessageSquare, Server, Settings, Terminal } from "lucide-react";
import { lazy, memo, Suspense, useEffect, useRef } from "react";
import { ModelLoadOverlay } from "./components/ModelLoadOverlay";
import { StatusBar } from "./components/StatusBar";
import { HardwareInfo } from "./HardwareInfo";
import { logError } from "./logger";
import { queryKeys, useCreateChat, useSettings } from "./queries";
import { useAppStore } from "./store";
import { useUiStore } from "./uiStore";

const ChatSidebar = lazy(() =>
  import("./components/sidebar/ChatSidebar").then((module) => ({ default: module.ChatSidebar })),
);

const ConsoleLog = lazy(() =>
  import("./ConsoleLog").then((module) => ({ default: module.ConsoleLog })),
);
const InferencePresetEditor = lazy(() =>
  import("./components/preset/InferencePresetEditor").then((module) => ({
    default: module.InferencePresetEditor,
  })),
);
const LoadPresetEditor = lazy(() =>
  import("./components/preset/LoadPresetEditor").then((module) => ({
    default: module.LoadPresetEditor,
  })),
);
const SystemPresetEditor = lazy(() =>
  import("./components/preset/SystemPresetEditor").then((module) => ({
    default: module.SystemPresetEditor,
  })),
);
const ModelLibraryPanel = lazy(() =>
  import("./components/sidebar/ModelLibraryPanel").then((module) => ({
    default: module.ModelLibraryPanel,
  })),
);
const SettingsPanel = lazy(() =>
  import("./SettingsPanel").then((module) => ({ default: module.SettingsPanel })),
);

/**
 * Isolated WebSocket connection status indicator in the left navigation rail.
 *
 * @returns Colored connection status dot.
 */
const ConnectionDot = memo(function ConnectionDot() {
  const isConnected = useAppStore((s) => s.isConnected);
  return (
    <div
      className={`w-3 h-3 rounded-full ${isConnected ? "bg-[var(--color-success)]" : "bg-[var(--color-error)]"}`}
      title={isConnected ? "Connected to core" : "Disconnected"}
    />
  );
});

/**
 * Isolated top application header bar so server status, connectivity, and
 * generation lock toggles never cascade re-renders through the shell.
 *
 * @param props - Active top-level workspace tab.
 * @returns The rendered header element.
 */
const AppHeader = memo(function AppHeader({ activeTab }: { activeTab: "models" | "chat" }) {
  const serverStatus = useAppStore((s) => s.serverStatus);
  const isConnected = useAppStore((s) => s.isConnected);
  const isGenerating = useAppStore((s) => s.isGenerating);
  const isWaitingForToolApproval = useAppStore((s) => s.isWaitingForToolApproval);
  const unloadModel = useAppStore((s) => s.unloadModel);
  const connectWs = useAppStore((s) => s.connectWs);
  const disconnectWs = useAppStore((s) => s.disconnectWs);
  const unloadDisabled = isGenerating || isWaitingForToolApproval;

  return (
    <header className="h-14 border-b border-[var(--color-border)] flex items-center px-4 bg-[var(--color-surface)] justify-between shrink-0">
      <div className="flex items-center gap-4">
        <h1 className="font-semibold">
          {activeTab === "models" ? "Model Registry" : "Chat Workspace"}
        </h1>
      </div>
      <div className="flex items-center space-x-4 text-sm font-mono text-[var(--color-text-secondary)]">
        <span>
          Status:{" "}
          <span
            className={
              serverStatus === "running"
                ? "text-[var(--color-success)]"
                : "text-[var(--color-warning)]"
            }>
            {serverStatus}
          </span>
        </span>
        {serverStatus === "running" && (
          <button
            type="button"
            disabled={unloadDisabled}
            title={
              unloadDisabled
                ? "Stop generation before unloading the active model"
                : "Unload active model"
            }
            onClick={() => {
              if (unloadDisabled) return;
              void unloadModel();
            }}
            className="rounded-xl border border-[var(--color-error)] text-[var(--color-error)] px-3 py-1 hover:bg-[var(--color-error)] hover:text-white transition-colors disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-transparent disabled:hover:text-[var(--color-error)]">
            Unload Model
          </button>
        )}
        <button
          type="button"
          onClick={() => (isConnected ? disconnectWs() : connectWs())}
          className="rounded-xl border border-[var(--color-border)] px-3 py-1 text-[var(--color-text-secondary)] hover:bg-[var(--color-surface-elevated)] transition-colors">
          {isConnected ? "Disconnect" : "Reconnect"}
        </button>
      </div>
    </header>
  );
});

/**
 * Isolated global error banner subscribed only to error-banner store fields.
 *
 * @returns The rendered error banner, or `null` when no error is active.
 */
const ErrorBanner = memo(function ErrorBanner() {
  const errorMessage = useAppStore((s) => s.errorMessage);
  const errorActionLabel = useAppStore((s) => s.errorActionLabel);
  const errorAction = useAppStore((s) => s.errorAction);
  const clearError = useAppStore((s) => s.clearError);

  if (!errorMessage) return null;

  return (
    <div className="shrink-0 relative z-20 p-4 bg-[var(--color-error)] text-white flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 shadow-md">
      <div className="flex-1 min-w-0">
        <div className="text-sm font-medium max-h-40 overflow-y-auto whitespace-pre-wrap break-words">
          {errorMessage}
        </div>
      </div>
      <div className="flex items-center gap-2">
        {errorActionLabel && errorAction ? (
          <button
            type="button"
            onClick={() => {
              clearError();
              void Promise.resolve()
                .then(() => errorAction())
                .catch(() => {});
            }}
            className="px-3 py-1.5 rounded-xl bg-white text-[var(--color-error)] text-xs font-semibold hover:bg-white/90 transition-colors">
            {errorActionLabel}
          </button>
        ) : null}
        <button
          type="button"
          onClick={clearError}
          className="text-xs uppercase tracking-widest font-semibold underline underline-offset-2">
          Dismiss
        </button>
      </div>
    </div>
  );
});

/**
 * Isolated floating toast container so notification arrivals and 4.5s auto-dismissals
 * never re-render the application shell or active chat transcript.
 *
 * @returns The rendered toast stack.
 */
const ToastContainer = memo(function ToastContainer() {
  const notifications = useAppStore((s) => s.notifications);
  const removeNotification = useAppStore((s) => s.removeNotification);

  if (notifications.length === 0) return null;

  return (
    <div className="fixed right-4 bottom-4 z-50 flex flex-col gap-3">
      {notifications.map((notification) => {
        const base =
          notification.type === "success"
            ? "border-[var(--color-success)] bg-[var(--color-surface-elevated)]"
            : notification.type === "info"
              ? "border-[var(--color-accent)] bg-[var(--color-surface-elevated)]"
              : "border-[var(--color-error)] bg-[var(--color-surface-elevated)]";
        const text =
          notification.type === "success"
            ? "text-[var(--color-success)]"
            : notification.type === "info"
              ? "text-[var(--color-text-primary)]"
              : "text-[var(--color-error)]";

        return (
          <div
            key={notification.id}
            className={`w-[320px] rounded-2xl border shadow-xl overflow-hidden ${base} ${text}`}>
            <div className="flex items-center justify-between px-4 py-3 gap-2">
              <span className="text-sm leading-snug">{notification.message}</span>
              <button
                type="button"
                onClick={() => removeNotification(notification.id)}
                className="text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)] text-sm">
                ×
              </button>
            </div>
            {notification.actionLabel && notification.action ? (
              <div className="border-t border-[var(--color-border)] px-4 py-3 bg-[var(--color-bg)]">
                <button
                  type="button"
                  onClick={() => {
                    removeNotification(notification.id);
                    void Promise.resolve()
                      .then(() => notification.action?.())
                      .catch(() => {});
                  }}
                  className="w-full rounded-xl bg-[var(--color-accent)] px-3 py-2 text-sm font-semibold text-white hover:bg-[var(--color-accent-dim)] transition-colors">
                  {notification.actionLabel}
                </button>
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
});

/**
 * Memoized right-hand panel slot so unrelated shell renders skip reconciling
 * the active inspector or preset editor panel.
 *
 * @param props - Active right panel view identifier.
 * @returns The selected right-side panel inside a `Suspense` boundary.
 */
const RightPanelSlot = memo(function RightPanelSlot({
  rightPanelView,
}: {
  rightPanelView: ReturnType<typeof useUiStore.getState>["rightPanelView"];
}) {
  return (
    <Suspense fallback={null}>
      {rightPanelView === "settings" ? (
        <SettingsPanel />
      ) : rightPanelView === "inferencePreset" ? (
        <InferencePresetEditor />
      ) : rightPanelView === "loadPreset" ? (
        <LoadPresetEditor />
      ) : rightPanelView === "systemPreset" ? (
        <SystemPresetEditor />
      ) : rightPanelView === "modelLibrary" ? (
        <ModelLibraryPanel />
      ) : rightPanelView === null ? (
        <HardwareInfo />
      ) : null}
    </Suspense>
  );
});

/**
 * The main application shell.
 * Establishes the WebSocket connection on mount and handles responsive layout switching
 * between the Model Registry and Chat Workspace modes.
 *
 * @returns React functional component.
 */
export default function App() {
  const currentChatId = useAppStore((s) => s.currentChatId);
  const setRightPanelView = useUiStore((s) => s.setRightPanelView);
  const rightPanelView = useUiStore((s) => s.rightPanelView);
  const toggleConsole = useUiStore((s) => s.toggleConsole);
  const isConsoleVisible = useUiStore((s) => s.isConsoleVisible);
  const { data: settings } = useSettings();
  const createChatMut = useCreateChat();
  const queryClient = useQueryClient();
  const didApplyStartupConsoleRef = useRef(false);
  const createWorkspaceLockRef = useRef(false);

  const location = useLocation();
  const navigate = useNavigate();
  const activeTab = location.pathname.startsWith("/chat") ? "chat" : "models";

  /**
   * Opens the chat workspace, creating a new chat when no active chat exists yet.
   *
   * @returns A promise that resolves once navigation has been handled.
   */
  const handleOpenChatWorkspace = async () => {
    if (currentChatId) {
      navigate({ to: "/chat/$chatId", params: { chatId: currentChatId } });
      return;
    }

    if (createWorkspaceLockRef.current || createChatMut.isPending) {
      return;
    }

    createWorkspaceLockRef.current = true;
    try {
      const chat = await createChatMut.mutateAsync({ name: "New Chat" });
      if (chat?.id) {
        navigate({ to: "/chat/$chatId", params: { chatId: chat.id } });
      }
    } catch (error) {
      logError("Failed to open chat workspace", error);
      useAppStore
        .getState()
        .addNotification(
          error instanceof Error ? error.message : "Failed to create a new chat.",
          "error",
        );
    } finally {
      createWorkspaceLockRef.current = false;
    }
  };

  // Run WebSocket initialization and process-usage visibility polling once on mount.
  useEffect(() => {
    useAppStore.getState().connectWs();
    const usageTimer = window.setInterval(() => {
      if (document.hidden) return;
      const state = useAppStore.getState();
      if (state.isGenerating || state.serverStatus !== "running") return;
      void state.refreshProcessUsage();
    }, 30_000);
    const refreshWhenVisible = () => {
      if (document.hidden) return;
      const state = useAppStore.getState();
      if (state.serverStatus !== "running") return;
      void state.refreshProcessUsage();
    };
    document.addEventListener("visibilitychange", refreshWhenVisible);
    return () => {
      window.clearInterval(usageTimer);
      document.removeEventListener("visibilitychange", refreshWhenVisible);
    };
  }, []);

  useEffect(() => {
    const theme = settings?.theme || "system";
    const root = window.document.documentElement;
    root.classList.remove("light", "dark");

    if (theme === "light") {
      root.classList.add("light");
    } else if (theme === "dark") {
      root.classList.add("dark");
    }
  }, [settings?.theme]);

  useEffect(() => {
    if (settings?.accentColor) {
      document.documentElement.style.setProperty("--color-accent", settings.accentColor);
    } else {
      document.documentElement.style.removeProperty("--color-accent");
    }
  }, [settings?.accentColor]);

  useEffect(() => {
    document.documentElement.style.fontSize = `${settings?.fontSize ?? 14}px`;
  }, [settings?.fontSize]);

  useEffect(() => {
    if (!settings || didApplyStartupConsoleRef.current) {
      return;
    }

    didApplyStartupConsoleRef.current = true;
    if (settings.showConsoleOnStartup) {
      useUiStore.setState({ isConsoleVisible: true });
    }
  }, [settings]);

  useEffect(() => {
    /**
     * Handles the console toggle keyboard shortcut.
     *
     * @param e - Global keyboard event.
     * @returns No return value.
     */
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "`") {
        e.preventDefault();
        toggleConsole();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [toggleConsole]);

  useEffect(() => {
    /**
     * Invalidates cached preset queries after backend preset updates are broadcast.
     *
     * @returns No return value.
     */
    const handlePresetsInvalidate = () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.presetsLoad() });
      queryClient.invalidateQueries({ queryKey: queryKeys.presetsInference() });
      queryClient.invalidateQueries({ queryKey: queryKeys.presetsSystem() });
      queryClient.invalidateQueries({ queryKey: queryKeys.loras() });
      void useAppStore.getState().refreshContextUsage();
    };
    const handleChatsInvalidate = () => {
      queryClient.invalidateQueries({ queryKey: ["chats"] });
    };
    window.addEventListener("llamaforge:presets-invalidate", handlePresetsInvalidate);
    window.addEventListener("llamaforge:chats-invalidate", handleChatsInvalidate);
    return () => {
      window.removeEventListener("llamaforge:presets-invalidate", handlePresetsInvalidate);
      window.removeEventListener("llamaforge:chats-invalidate", handleChatsInvalidate);
    };
  }, [queryClient]);

  return (
    <div className="flex h-screen bg-[var(--color-bg)] text-[var(--color-text-primary)] font-sans antialiased overflow-hidden">
      {/* Sidebar */}
      <div className="w-16 border-r border-[var(--color-border)] bg-[var(--color-surface)] flex flex-col items-center py-4 space-y-6 z-10 relative">
        <div className="text-[var(--color-accent)] font-bold text-xl mb-4" title="LlamaForge">
          LF
        </div>

        <Link
          to="/"
          className={`p-3 rounded-xl transition-all ${activeTab === "models" ? "bg-[var(--color-surface-elevated)] text-[var(--color-accent)]" : "text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"}`}
          title="Models">
          <Server size={22} />
        </Link>
        <button
          type="button"
          onClick={() => {
            void handleOpenChatWorkspace();
          }}
          disabled={!currentChatId && createChatMut.isPending}
          className={`p-3 rounded-xl transition-all ${activeTab === "chat" ? "bg-[var(--color-surface-elevated)] text-[var(--color-accent)]" : "text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"}`}
          title="Chat Workspace">
          <MessageSquare size={22} />
        </button>

        <div className="flex-grow" />

        <ConnectionDot />

        <button
          type="button"
          onClick={toggleConsole}
          className="p-3 rounded-xl transition-all text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"
          title="Toggle Console (Ctrl+`)">
          <Terminal size={22} />
        </button>

        <button
          type="button"
          title="Settings"
          onClick={() => setRightPanelView(rightPanelView === "settings" ? null : "settings")}
          className={`p-3 rounded-xl transition-all ${rightPanelView === "settings" ? "bg-[var(--color-surface-elevated)] text-[var(--color-accent)]" : "text-[var(--color-text-muted)] hover:text-[var(--color-text-primary)]"}`}>
          <Settings size={22} />
        </button>
      </div>

      {activeTab === "chat" && (
        <Suspense fallback={null}>
          <ChatSidebar />
        </Suspense>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col relative h-full">
        <AppHeader activeTab={activeTab} />

        <main className="flex-1 min-w-0 min-h-0 overflow-hidden relative flex flex-col">
          <ErrorBanner />

          <div className="min-w-0 min-h-0 flex-1 flex flex-col">
            <Outlet />
          </div>
          {isConsoleVisible ? (
            <Suspense fallback={null}>
              <ConsoleLog />
            </Suspense>
          ) : null}
          <StatusBar />

          <ToastContainer />
        </main>
      </div>

      {/* Hardware / Right Panel */}
      <RightPanelSlot rightPanelView={rightPanelView} />
      <ModelLoadOverlay />
    </div>
  );
}
