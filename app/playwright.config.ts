import { defineConfig } from "@playwright/test";

/**
 * Uses the system-installed Google Chrome (channel: "chrome") so no browser
 * binary download is needed. Servers must already be running:
 *   - FastAPI:  uvicorn src.api.main:app --port 8000  (repo root)
 *   - Next.js: npm run dev                             (this dir)
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  reporter: [["list"]],
  use: {
    // E2E_BASE_URL lets the same suite target any stack, e.g. the HF Space
    // single container: E2E_BASE_URL=http://localhost:7860 npx playwright test
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    channel: "chrome",
    headless: true,
  },
});
