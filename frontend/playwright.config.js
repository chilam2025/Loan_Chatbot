import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  fullyParallel: true,
  // The static test server is slow under heavier parallel load; 2 workers keeps runs stable.
  workers: 2,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
    // Messages fade in; axe checks run right after text appears and could measure a
    // half-faded label as low contrast. The CSS turns animations off for reduced
    // motion, so emulate it to check the final colours, deterministically.
    reducedMotion: "reduce",
    channel: "chromium",
    ...devices["Desktop Chrome"],
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], channel: "chromium" } }],
  webServer: process.env.E2E_SKIP_WEBSERVER ? undefined : {
    command: "python -m http.server 5173 --directory .",
    cwd: ".",
    url: "http://127.0.0.1:5173",
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
