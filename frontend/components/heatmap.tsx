"use client";

import { cn } from "@/lib/utils";
import { Map, Grid3X3, Activity } from "lucide-react";

export function HeatMap() {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm text-muted-foreground"><Map size={14} /><span>Violation hotspots</span></div>
        <div className="text-xs text-muted-foreground">Interactive map placeholder</div>
      </div>
      <div className="rounded-lg border bg-card p-4">
        <div className="flex items-center justify-center h-40 text-muted-foreground">
          <Grid3X3 size={32} className="opacity-40" />
        </div>
        <p className="text-xs text-muted-foreground text-center mt-2">Heat map renders here once analytics data is available.</p>
      </div>
    </div>
  );
}
