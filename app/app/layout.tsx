import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Explainable Pneumonia Detector",
  description:
    "Chest X-ray pneumonia classification with Grad-CAM explanations (PRD TEST-05)",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f5f8f5] text-[#1c382c] antialiased">
        <div className="app-canvas min-h-screen px-4 sm:px-7 lg:px-10">{children}</div>
      </body>
    </html>
  );
}
