import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { localApiGuardMiddleware, type GuardRequest, type GuardResponse } from "./src/workspace/viteProxyGuard";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "orbit-local-api-guard",
      configureServer(server) {
        const configuredHost = server.config.server.host;
        server.middlewares.use((req, res, next) =>
          localApiGuardMiddleware(
            req as unknown as GuardRequest,
            res as unknown as GuardResponse,
            () => next(),
            { configuredHost },
          ),
        );
      },
    },
  ],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8090",
        // Never enable changeOrigin here: the browser Host header must reach the
        // backend unchanged so a LAN-exposed Vite server is rejected.
      },
    },
  },
});
