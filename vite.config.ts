/**
 * @packageDocumentation
 * Vite build configuration for the LlamaForge client application.
 */

import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

/**
 * Returns the Vite configuration object based on the current mode.
 */
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");

  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        "@": path.resolve(import.meta.dirname, "."),
        "@shared": path.resolve(import.meta.dirname, "./src/shared"),
      },
    },
    build: {
      outDir: "dist/client",
      emptyOutDir: true,
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              {
                name: "react",
                test: /[\\/]node_modules[\\/](react|react-dom|scheduler)[\\/]/,
                priority: 30,
              },
              {
                name: "tanstack",
                test: /[\\/]node_modules[\\/]@tanstack[\\/]/,
                priority: 25,
                includeDependenciesRecursively: false,
              },
              {
                name: "codemirror",
                test: /[\\/]node_modules[\\/](@uiw[\\/]react-codemirror|@codemirror|@lezer|codemirror|style-mod|w3c-keyname|crelt)[\\/]/,
                priority: 20,
              },
              {
                name: "markdown",
                test: /[\\/]node_modules[\\/](react-markdown|remark-|rehype-|highlight\.js|lowlight|katex)[\\/]/,
                priority: 20,
              },
            ],
          },
        },
      },
    },
    server: {
      host: env.LLAMAFORGE_DEV_HOST || process.env.LLAMAFORGE_DEV_HOST || "127.0.0.1",
      port: 3000,
      hmr: process.env.DISABLE_HMR !== "true",
      proxy: {
        "/api": {
          target: "http://127.0.0.1:11435",
          changeOrigin: false,
        },
        "/ws": {
          target: "ws://127.0.0.1:11435",
          ws: true,
        },
      },
    },
  };
});
