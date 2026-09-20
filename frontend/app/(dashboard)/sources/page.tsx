"use client";

import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Camera, RefreshCw } from "lucide-react";

export default function SourcesPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold">Sources</h2>
        <p className="text-sm text-muted-foreground">Registered cameras and ingestion sources.</p>
      </div>

      <Card>
        <CardHeader><CardTitle className="text-base">Camera sources</CardTitle></CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          <div className="flex items-center gap-2"><RefreshCw size={14} className="animate-spin opacity-50" /><span>Sources list loads from the ingestion service.</span></div>
        </CardContent>
      </Card>
    </div>
  );
}
