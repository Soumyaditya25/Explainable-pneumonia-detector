/**
 * TEST-05 (PRD section 8.1) — System E2E:
 *   "Upload sample pneumonia X-ray via the Next.js web app UI.
 *    UI displays predicted label, confidence score, and heatmap overlay
 *    within the latency budget (< 2 s CPU)."
 *
 * Drives the real UI in headless Chrome against the real FastAPI backend
 * (start both first — see repo README):
 *   uvicorn src.api.main:app --port 8000
 *   npm run dev
 * Run: npx playwright test
 */
import { test, expect } from "@playwright/test";
import path from "node:path";

const SAMPLE = path.join(__dirname, "fixtures", "sample_chest_xray.png");

test("TEST-05: upload -> label + confidence + heatmap within 2 s", async ({
  page,
}) => {
  await page.goto("/");

  // header + mock/live indicator render
  await expect(
    page.getByRole("heading", { name: /Explainable Pneumonia Detector/ }),
  ).toBeVisible();
  await expect(page.getByText("live backend")).toBeVisible();

  // upload the sample X-ray (the hidden file input behind "Choose file")
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/sample_chest_xray\.png/)).toBeVisible();

  // measure the user-visible latency: click -> results rendered
  const started = Date.now();
  await page.getByTestId("analyze-button").click();

  await expect(page.getByTestId("prediction-label")).toBeVisible({
    timeout: 15_000,
  });
  const elapsed = Date.now() - started;

  // label + confidence + heatmap overlay + opacity slider (US-02)
  const label = await page.getByTestId("prediction-label").textContent();
  expect(["NORMAL", "PNEUMONIA"]).toContain(label?.trim());

  await expect(page.getByTestId("confidence")).toHaveText(/\d+%/);

  await expect(page.getByAltText("Uploaded chest X-ray")).toBeVisible();
  const heatmap = page.getByAltText("Grad-CAM heatmap overlay");
  await expect(heatmap).toBeVisible();
  await expect(heatmap).toHaveAttribute("src", /^data:image\/png;base64,/);

  const slider = page.getByLabel("Heatmap opacity");
  await expect(slider).toBeVisible();
  // slider actually toggles the overlay (US-02: toggleable opacity)
  await slider.fill("0");
  await expect(heatmap).toHaveCSS("opacity", "0");
  await slider.fill("60");

  // PRD latency budget: UI shows label/confidence/heatmap within < 2 s
  expect(elapsed, `UI round trip was ${elapsed} ms`).toBeLessThan(2000);

  // disclaimer rendered (safety requirement)
  await expect(page.getByText(/not a medical diagnosis/i).first()).toBeVisible();

  // US-02: grounded LLM report panel renders (async — wait for it)
  await expect(page.getByTestId("report-text")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/AI-drafted · pending clinician review/)).toBeVisible();

  // US-03: outbreak map renders with clinic markers / cluster info
  await expect(page.getByText(/clinics · .* outbreak cluster/)).toBeVisible({
    timeout: 30_000,
  });
  // The local demo has no DATABASE_URL; the map must explain that state and
  // must not fabricate clinic or outbreak markers.
  await expect(page.getByText("PostGIS not configured")).toBeVisible();
  await expect(page.getByText(/current local session has no database connection/i)).toBeVisible();

  // evidence artifact for the report / demo
  await page.screenshot({ path: "e2e/artifacts/test05-result.png", fullPage: true });

  console.log(`TEST-05 UI round trip: ${elapsed} ms (budget 2000 ms)`);
});
