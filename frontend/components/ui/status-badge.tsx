import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";

type Status = string;

const STATUS_COLORS: Record<string, string> = {
  PENDING_REVIEW: "bg-amber-100 text-amber-900 border-amber-200",
  VERIFIED: "bg-emerald-100 text-emerald-900 border-emerald-200",
  APPROVED: "bg-emerald-100 text-emerald-900 border-emerald-200",
  NOTIFIED: "bg-emerald-100 text-emerald-900 border-emerald-200",
  REJECTED: "bg-red-100 text-red-900 border-red-200",
  DUPLICATE: "bg-red-100 text-red-900 border-red-200",
};
const STATUS_LABELS: Record<string, string> = {
  PENDING_REVIEW: "Awaiting review",
  VERIFIED: "Verified",
  APPROVED: "Approved",
  NOTIFIED: "Notified",
  REJECTED: "Rejected",
  DUPLICATE: "Duplicate",
};

export function StatusBadge({ status, className }: { status: Status; className?: string }) {
  const colorClass = STATUS_COLORS[status.toUpperCase()] ?? "bg-gray-100 text-gray-900 border-gray-200";
  const label = STATUS_LABELS[status.toUpperCase()] ?? status;
  return (
    <Badge className={cn(colorClass, "px-2.5 py-0.5 text-xs font-semibold", className)}>
      {label}
    </Badge>
  );
}
