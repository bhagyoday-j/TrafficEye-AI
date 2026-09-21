"use client";

import { useQuery } from "@tanstack/react-query";
import { challanApi } from "@/lib/api";
import { StatusBadge } from "@/components/ui/status-badge";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/select";
import { cn, formatDateTime } from "@/lib/utils";
import { assetUrl } from "@/lib/api";
import { FileCheck, Search, RefreshCw } from "lucide-react";
import { useState } from "react";
import Link from "next/link";
import type { ViolationRecord } from "@/lib/types";

const STATUS_OPTIONS = [
  { value: "", label: "All statuses" },
  { value: "VERIFIED", label: "Verified" },
  { value: "REJECTED", label: "Rejected" },
  { value: "APPROVED", label: "Approved" },
  { value: "PENDING_REVIEW", label: "Pending review" },
];

/**
 * The case's evidence, shown in the list so a reviewer can triage without
 * opening every case. The vehicle crop is preferred: it is the annotated zoom,
 * and a vehicle a few hundred pixels wide in a 4K frame is unreadable in the
 * full proof image.
 */
function ViolationThumbnail({ record }: { record: ViolationRecord }) {
  const url = assetUrl(record.crop_url) ?? assetUrl(record.proof_url);
  const available = record.crop_available || record.proof_available;
  if (!available || !url) {
    return (
      <div className="mb-3 flex h-28 items-center justify-center rounded-lg border border-dashed text-xs text-muted-foreground">
        no evidence image
      </div>
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={url}
      alt={`${record.case_id} evidence`}
      className="mb-3 h-28 w-full rounded-lg border bg-neutral-100 object-contain"
    />
  );
}

export default function ViolationsPage() {
  const [filters, setFilters] = useState<{ status?: string; plate?: string }>({ status: "", plate: "" });
  const { data, isLoading, refetch } = useQuery({
    queryKey: ["challans", filters.status],
    queryFn: () => challanApi.list(filters.status || undefined),
  });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold">Violations</h2>
          <p className="text-sm text-muted-foreground">Review and manage detected traffic violations.</p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => refetch()} disabled={isLoading} className="gap-1">
            <RefreshCw size={14} className={cn("animate-spin", isLoading && "animate-spin")} />
          </Button>
        </div>
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        <div className="flex-1 min-w-[220px]">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
          <input
            type="text"
            placeholder="Filter by plate or case id"
            className="w-full h-9 pl-8 pr-3 rounded-md border bg-background text-sm"
            value={filters.plate ?? ""}            onChange={(e) => setFilters((f) => ({ ...f, plate: e.target.value || undefined }))}
          />
        </div>
        <SelectField
          options={STATUS_OPTIONS}
          value={filters.status ?? ""}
          onValueChange={(v: string) => setFilters((f) => ({ ...f, status: v || undefined }))}
          className="w-[180px]"
        />
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {isLoading ? (
          Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="rounded-xl border bg-card p-5 animate-pulse">
              <div className="h-4 w-3/4 bg-muted rounded mb-3" />
              <div className="h-3 w-1/2 bg-muted rounded mb-2" />
              <div className="h-3 w-1/3 bg-muted rounded" />
            </div>
          ))
        ) : data?.records.length === 0 ? (
          <div className="col-span-full rounded-xl border bg-card p-6 text-center text-sm text-muted-foreground">
            No violations found.
          </div>
        ) : (
          data!.records.map((record) => (
            <Link key={record.case_id} href={`/violations/${record.case_id}`} className="cursor-pointer">
              <div className="rounded-xl border bg-card p-4 shadow-sm hover:shadow-md transition-shadow">
                <ViolationThumbnail record={record} />
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-lg font-semibold">{record.case_id}</div>
                    <div className="text-sm text-muted-foreground mt-1">
                      <span className="text-foreground">{record.violation}</span>
                      {record.vehicle_type && <span className="ml-1 text-muted-foreground">{record.vehicle_type}</span>}
                    </div>
                  </div>
                  <StatusBadge status={record.status} />
                </div>
                <div className="mt-3 flex items-center gap-3 text-sm text-muted-foreground">
                  <span className="font-mono">{record.plate || "No plate"}</span>
                  {record.gps && <span className="truncate">{record.gps}</span>}
                  <span>{formatDateTime(record.time)}</span>
                </div>
              </div>
            </Link>
          ))
        )}
      </div>
    </div>
  );
}
