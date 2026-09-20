"use client";

import { useState } from "react";
import { pipelineApi, authApi } from "@/lib/api";
import { useMutation } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { FeedBack, StatusIcon } from "@/components/ui/feedback";
import { cn, formatConfidence } from "@/lib/utils";
import { Camera, Upload, Loader2, ImageOff } from "lucide-react";

export default function LivCameraPage() {
  const [file, setFile] = useState<File | null>(null);
  const [gps, setGps] = useState("");
  const [runError, setRunError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<{ cases: any[]; summary: any } | null>(null);

  const run = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error("Select an image first");
      const result = await pipelineApi.analyzeFrame(file, gps || undefined);
      setLastResult(result);
      setRunError(null);
      return result;
    },
    onError: (error) => {
      setRunError(error instanceof Error ? error.message : "Failed to run pipeline");
      setLastResult(null);
    },
  });

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h2 className="text-2xl font-semibold">Live Camera</h2>
        <p className="text-sm text-muted-foreground">Upload a single frame or short clip to detect violations.</p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2"><Camera size={16} /> Analyze a frame</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center gap-3">
            <div className="flex-1 rounded-md border-2 border-dashed border-muted bg-muted/20 p-4 text-center hover:bg-muted/40 transition-colors cursor-pointer">
              <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setFile(f); setRunError(null); } }} />
              {file ? (
                <div className="flex items-center justify-center gap-2">
                  <img src={URL.createObjectURL(file)} alt="preview" className="max-h-24 rounded border object-contain bg-neutral-100" />
                  <span className="text-sm text-muted-foreground">{file.name}</span>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-1 text-muted-foreground">
                  <Upload size={24} />
                  <span className="text-sm">Drop or pick an image</span>
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap gap-3">
            <Input value={gps} onChange={(e) => setGps(e.target.value)} placeholder="GPS, e.g. 19.78,74.47" className="w-[220px]" />
            <Button onClick={() => run.mutate()} disabled={run.isPending || !file} className="gap-1">
              {run.isPending ? <Loader2 size={14} className="animate-spin" /> : <Camera size={14} />}
              {run.isPending ? "Analyzing..." : "Run pipeline"}
            </Button>
          </div>

          {runError && <div className="text-sm text-red-600">{runError}</div>}          {run.isSuccess && (
              <FeedBack status="success" title="Pipeline complete" description={`Found ${lastResult?.cases.length ?? 0} case(s)`} />
            )}
            {run.isError && (
              <FeedBack status="error" title="Analysis failed" />
            )}
            {!run.isSuccess && !run.isError && (
              <p className="text-xs text-muted-foreground">Upload an image and run the pipeline.</p>
            )}
        </CardContent>
      </Card>

      {lastResult && lastResult.cases.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Results</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {lastResult.cases.map((c) => (
              <div key={c.case_id} className="rounded-lg border bg-card p-3 shadow-sm flex items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2 items-center">
                  <span className="font-semibold">{c.case_id}</span>
                  <span className="text-sm text-muted-foreground">{c.violation}</span>
                  {c.plate && <span className="text-sm">{c.plate}</span>}
                  <StatusBadge status={c.status} />
                </div>
                <div className="text-xs text-muted-foreground">
                  Confidence {formatConfidence(c.confidence)}
                </div>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const colors: Record<string, string> = {
    VERIFIED: "bg-emerald-100 text-emerald-900",
    REJECTED: "bg-red-100 text-red-900",
    PENDING_REVIEW: "bg-amber-100 text-amber-900",
    APPROVED: "bg-emerald-100 text-emerald-900",
    DUPLICATE: "bg-red-100 text-red-900",
  };
  return <span className={cn(colors[status] ?? "bg-gray-100 text-gray-900", "rounded-full px-2 py-0.5 text-xs font-semibold")}>{status.replace(/_/g, " ")}</span>;
}
