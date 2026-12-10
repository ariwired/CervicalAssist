import { defineConfig, devices } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Grava a demonstração da defesa com a API real e um banco temporário.
// Uso: npx playwright test --config demo/playwright.demo.config.ts
// As imagens vêm de DEMO_DIR (padrão ../tcc/defesa/demo), escolhidas por scripts/demo_selecionar.py.

const python =
  process.env.PYTHON ?? (process.platform === "win32" ? "..\\.venv\\Scripts\\python.exe" : "python");
const dataDir = process.env.DEMO_DATA_DIR ?? join(tmpdir(), `cervicalassist-demo-${Date.now()}`);
const apiPort = 8010;
const webPort = 4180;

export default defineConfig({
  testDir: ".",
  testMatch: "*.spec.ts",
  outputDir: "../test-results/demo",
  timeout: 600_000,
  expect: { timeout: 120_000 },
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${webPort}`,
    viewport: { width: 1366, height: 768 },
    video: { mode: "on", size: { width: 1366, height: 768 } },
    launchOptions: { slowMo: 250 },
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1366, height: 768 } } },
  ],
  webServer: [
    {
      command: `${python} -m uvicorn cervicalassist.api.main:app_factory --factory --host 127.0.0.1 --port ${apiPort}`,
      cwd: "..",
      url: `http://127.0.0.1:${apiPort}/health`,
      timeout: 300_000,
      reuseExistingServer: false,
      env: { CERVICALASSIST_DATA_DIR: dataDir, CERVICALASSIST_CORS_ORIGINS: `http://127.0.0.1:${webPort}` },
    },
    {
      command: `npx vite preview --host 127.0.0.1 --port ${webPort} --strictPort`,
      cwd: "..",
      url: `http://127.0.0.1:${webPort}`,
      timeout: 60_000,
      reuseExistingServer: false,
      env: { VITE_BACKEND_URL: `http://127.0.0.1:${apiPort}` },
    },
  ],
});
