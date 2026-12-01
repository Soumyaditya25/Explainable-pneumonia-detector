import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  /**
   * Same-origin API proxy for a local public tunnel and single-container
   * deployments. The browser calls relative API paths; rewrites forward them
   * to FastAPI, keeping backend access on the host instead of the visitor's
   * own machine.
   */
  async rewrites() {
    const api = process.env.API_PROXY_TARGET ?? "http://localhost:8000";
    const routes = [
      "explain",
      "report",
      "clinics",
      "outbreak-map",
      "health",
      "predict",
      "model-info",
    ];
    return routes.map((r) => ({
      source: `/${r}`,
      destination: `${api}/${r}`,
    }));
  },
};

export default nextConfig;
