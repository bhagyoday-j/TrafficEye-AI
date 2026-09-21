"use client";

import { useQuery } from "@tanstack/react-query";
import { challanApi } from "@/lib/api";
import { useParams } from "next/navigation";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { StatusBadge } from "@/components/ui/status-badge";
import { EvidenceGallery } from "@/components/evidence-gallery";
import { ReviewActions } from "@/components/review-actions";
import { formatDateTime, formatConfidence } from "@/lib/format";
import { FileCheck, MapPin, Clock } from "lucide-react";

export default function ViolationDetailPage() {
  const params = useParams<{ caseId: string }>();
  const caseId = params.caseId;

  const { data: record, isLoading, error } = useQuery({
    queryKey: ["challan", caseId],
    queryFn: () => challanApi.get(caseId),
    enabled: !!caseId,
  });

  if (isLoading) {
    return <div className="animate-pulse rounded-xl border bg-card p-6 text-center">Loading case…</div>;
  }
  if (error || !record) {
    return <div className="rounded-xl border bg-card p-6 text-center text-red-600">Case not found.</div>;
  }

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold">{record.case_id}</h2>
          <p className="text-sm text-muted-foreground">{record.violation} · {record.vehicle_type ?? "unknown vehicle"}</p>
        </div>
        <StatusBadge status={record.status} />
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <Card>
          <CardHeader><CardTitle className="text-base">Overview</CardTitle></CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center gap-2"><FileCheck size={14} className="text-muted-foreground" /><span>Status</span><StatusBadge status={record.status} /></div>
            <div className="flex items-center gap-2"><MapPin size={14} className="text-muted-foreground" /><span>GPS</span><span className="ml-2 font-mono text-xs">{record.gps ?? "—"}</span></div>
            <div className="flex items-center gap-2"><Clock size={14} className="text-muted-foreground" /><span>Captured</span><span className="ml-2">{formatDateTime(record.time)}</span></div>
            <div className="flex items-center gap-2"><span>Plate</span><span className="ml-2 font-mono">{record.plate || "Unreadable"}</span></div>
            <div className="flex items-center gap-2"><span>Track</span><span className="ml-2 font-mono">#{record.track_id ?? "—"}</span></div>
            {record.helmet && (
              <div className="flex items-center gap-2"><span>Helmet</span>
                <span className="ml-2">{record.helmet.helmet ? "Wearing" : "No helmet"} · {formatConfidence(record.helmet.confidence)}</span>
              </div>
            )}
            <div className="flex flex-wrap gap-1 mt-1">
              {record.confidences && Object.entries(record.confidences).map(([k, v]) => (
                <span key={k} className="rounded bg-muted px-2 py-0.5 text-xs font-mono">{k}: {formatConfidence(v)}</span>
              ))}
            </div>
          </CardContent>
        </Card>

        <EvidenceGallery record={record} />
      </div>

      {record.reasons?.length > 0 && (
        <Card>
          <CardHeader><CardTitle className="text-base">Review notes</CardTitle></CardHeader>
          <CardContent className="space-y-2 text-sm">
            {record.reasons.map((r, i) => (
              <div key={i} className="flex gap-2 text-muted-foreground">
                <span className="shrink-0">-</span>
                <span>{r}</span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      <div className="rounded-xl border bg-card p-5 shadow-sm">
        <ReviewActions caseId={caseId} />
      </div>
    </div>
  );
}
