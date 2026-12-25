import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = { title: "致遠樓 1F 智慧導覽", description: "拍一張照片，找到你在哪裡，再帶你走到目的地。" };
export const viewport: Viewport = { themeColor: "#12362c" };

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="zh-Hant"><body>{children}</body></html>;
}
