import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

export function formatTime(time: string | null | undefined): string {
  if (!time) return "—";
  const d = new Date(time);
  if (Number.isNaN(d.getTime())) return time;
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

export function formatConfidence(raw: number | null | undefined): string {
  if (raw == null) return "—";
  return `${(raw * 100).toFixed(0)}%`;
}

export function statusColor(status: string) {
  const s = status.toUpperCase();
  if (s === "VERIFIED" || s === "APPROVED" || s === "NOTIFIED") return "var(--green-500)";
  if (s === "REJECTED" || s === "DUPLICATE") return "var(--red-500)";
  return "var(--amber-500)";
}
