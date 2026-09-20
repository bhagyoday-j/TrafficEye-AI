"use client";

import { cn } from "@/lib/utils";
import { Map } from "lucide-react";

interface HeatMapPanelProps {
  title?: string;
  description?: string;
  children: React.ReactNode;
  className?: string;
}

export function HeatMapPanel({ title, description, children, className }: HeatMapPanelProps) {
  return (
    <div className={cn("rounded-xl border bg-card shadow-sm overflow-hidden", className)}>
      {(title || description) && (
        <div className="flex items-start justify-between gap-4 px-5 py-4 border-b bg-muted/20">
          <div>
            {title && <h3 className="text-lg font-semibold">{title}</h3>}
            {description && <p className="text-sm text-muted-foreground mt-1">{description}</p>}
          </div>
          <Map size={16} className="text-muted-foreground" />
        </div>
      )}
      <div className="aspect-[4/3] w-full flex items-center justify-center bg-muted/20 p-4">
        {children}
      </div>
    </div>
  );
}
