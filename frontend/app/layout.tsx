import type { Metadata } from "next";
import { Inter } from "next/font/google";
// @ts-expect-error – CSS module-like side-effect import
import "./globals.css";
import { Providers } from "@/lib/providers";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });

export const metadata: Metadata = {
  title: {
    default: "TrafficEye AI",
    template: "%s | TrafficEye AI",
  },
  description: "AI-powered traffic violation detection and evidence review dashboard.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23111827'/><path d='M7 16 L14 9 L21 16 L14 23 Z' fill='%23f59e0b'/><circle cx='16' cy='16' r='2.5' fill='%23f59e0b'/></svg>" />
      </head>
      <body className={`${inter.variable} antialiased min-h-screen bg-background`}>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
