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
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        <div className="mx-auto max-w-5xl px-4 py-8">{children}</div>
      </body>
    </html>
  );
}
