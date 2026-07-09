import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  typescript: {
    ignoreBuildErrors: true,
  },
  reactStrictMode: false,
  allowedDevOrigins: ["*.space-z.ai", "*.chatglm.cn", "*.z.ai", "localhost", "127.0.0.1"],
  // Disable Turbopack (use webpack instead) — fixes CSS crash on Windows
  // Turbopack has a bug with PostCSS on Windows causing "connection forcibly closed"
  devIndicators: false,
};

export default nextConfig;
