/**
 * @packageDocumentation
 * Defines the client-side routing structure using @tanstack/react-router.
 */

import { createRootRoute, createRoute, createRouter, Link } from "@tanstack/react-router";
import { lazy, Suspense } from "react";
import App from "../App";
import { ModelSelector } from "../ModelSelector";

const LazyChatView = lazy(() =>
  import("../components/chat/ChatView").then((module) => ({ default: module.ChatView })),
);

/**
 * Lazy-loaded wrapper for {@link LazyChatView} so markdown, math, and chat UI
 * chunks are deferred until the user enters the chat workspace.
 *
 * @returns The suspended chat workspace view.
 */
function ChatRouteView() {
  return (
    <Suspense
      fallback={
        <div className="flex-1 flex flex-col items-center justify-center text-[var(--color-text-muted)] gap-4">
          <div className="w-8 h-8 border-4 border-[var(--color-accent)] border-t-transparent rounded-full animate-spin" />
          <p className="text-xs uppercase tracking-widest font-mono">Loading Workspace...</p>
        </div>
      }>
      <LazyChatView />
    </Suspense>
  );
}

/**
 * Displays a route-level fallback UI when TanStack Router surfaces an error.
 *
 * @param props - Error boundary props containing the routed error.
 * @returns The rendered error state for the current route.
 */
function ErrorFallback({ error }: { error: unknown }) {
  return (
    <div className="flex h-full w-full items-center justify-center p-4">
      <div className="rounded border border-red-500 bg-red-500/10 p-6 text-red-500">
        <h2 className="mb-2 text-lg font-semibold">Application Error</h2>
        <pre className="text-sm">{error instanceof Error ? error.message : String(error)}</pre>
      </div>
    </div>
  );
}

/**
 * Base root route for the application.
 */
export const rootRoute = createRootRoute({
  component: () => <App />,
  errorComponent: ErrorFallback,
});

/**
 * Home route displaying the model selector.
 */
export const modelsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  component: ModelSelector,
  errorComponent: ErrorFallback,
});

/**
 * Chat route displaying a specific chat session given its ID.
 */
export const chatRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/chat/$chatId",
  component: ChatRouteView,
  errorComponent: ErrorFallback,
});

/**
 * Catch-all 404 route for unmatched paths.
 */
function NotFoundPage() {
  return (
    <div className="flex h-full w-full flex-col items-center justify-center gap-4 p-8 text-center">
      <h1 className="text-2xl font-semibold">Page not found</h1>
      <p className="max-w-md text-sm text-[var(--color-text-secondary)]">
        That path does not match a model registry or chat workspace route.
      </p>
      <Link
        to="/"
        className="rounded-lg bg-[var(--color-accent)] px-4 py-2 text-sm font-medium text-white">
        Return to model registry
      </Link>
    </div>
  );
}

export const notFoundRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "$",
  component: NotFoundPage,
  errorComponent: ErrorFallback,
});

const routeTree = rootRoute.addChildren([modelsRoute, chatRoute, notFoundRoute]);

/**
 * The main application router instance.
 */
export const router = createRouter({ routeTree });

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
