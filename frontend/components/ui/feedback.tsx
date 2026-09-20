"use client";

import { cn } from "@/lib/utils";
import { Loader2, CheckCircle, XCircle, AlertCircle } from "lucide-react";
import { ReactNode } from "react";

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cn("animate-spin h-5 w-5", className)} />;
}

interface StatusIconProps {
  type: "success" | "error" | "warn" | "loading";
  className?: string;
}

export function StatusIcon({ type, className }: StatusIconProps) {
  if (type === "loading") return <Spinner className={className} />;
  if (type === "success") return <CheckCircle className={cn("h-5 w-5 text-emerald-600", className)} />;
  if (type === "error") return <XCircle className={cn("h-5 w-5 text-red-600", className)} />;
  return <AlertCircle className={cn("h-5 w-5 text-amber-600", className)} />;
}

export function LoadingScreen({ message = "Loading..." }: { message?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 text-muted-foreground">
      <Spinner className="h-8 w-8" />
      <p className="text-sm">{message}</p>
    </div>
  );
}

interface FeedBackProps {
  status: "success" | "error" | "warn";
  title: string;
  description?: ReactNode;
}

export function FeedBack({ status, title, description }: FeedBackProps) {
  return (
    <div className={cn("flex items-start gap-3 rounded-lg border p-4 text-sm", {
      "bg-emerald-50 border-emerald-200 text-emerald-900": status === "success",
      "bg-red-50 border-red-200 text-red-900": status === "error",
      "bg-amber-50 border-amber-200 text-amber-900": status === "warn",
    })}>
      <StatusIcon type={status} className="mt-0.5 shrink-0" />
      <div>
        <p className="font-semibold">{title}</p>
        {description && <p className="mt-1 text-muted-foreground">{description}</p>}
      </div>
    </div>
  );
}
