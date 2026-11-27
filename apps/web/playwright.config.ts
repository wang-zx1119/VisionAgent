import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 75_000,
  expect: { timeout: 20_000 },
  use: {
    baseURL: process.env.STUDIO_TEST_URL ?? 'http://127.0.0.1:8765',
    channel: process.env.STUDIO_CHROMIUM_CHANNEL ?? undefined,
    viewport: { width: 1440, height: 950 },
    trace: 'retain-on-failure',
  },
})
