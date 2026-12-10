/**
 * @packageDocumentation
 * The primary entry point for the React application.
 */

import { QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider } from "@tanstack/react-router";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { logError } from "./logger";
import { queryClient } from "./queryClient";
import { router } from "./routes/index";
import "./index.css";

const rootElement = document.getElementById("root");
if (!rootElement) {
  logError("Failed to find the root element.");
  throw new Error("Failed to find the root element.");
}

createRoot(rootElement).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
