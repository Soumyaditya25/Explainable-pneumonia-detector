import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  /**
   * Same-origin API proxy. Used when the app runs behind a single exposed
   * port (HF Space): NEXT_PUBLIC_API_MODE=proxy makes the client call
   * relative paths (/explain, ...), which these rewrites forward to the
   * in-container backend. Local dev / docker-compose use the absolute
   * NEXT_PUBLIC_API_URL instead, so these rewrites never trigger there.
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
