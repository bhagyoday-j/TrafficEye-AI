"use client";

import { API_BASE, assetUrl } from "@/lib/api";
import { ImageOff, Hash, FileVideo } from "lucide-react";
import type { ViolationRecord } from "@/lib/types";

interface EvidenceGalleryProps {
  record: ViolationRecord;
}

interface Item {
  label: string;
  url: string | null;
  available: boolean;
  kind: "image" | "video" | "meta";
}

export function EvidenceGallery({ record }: EvidenceGalleryProps) {
  const items: Item[] = [
    { label: "Proof (annotated frame)", url: assetUrl(record.proof_url), available: record.proof_available ?? !!record.proof_url, kind: "image" },
    { label: "Vehicle crop", url: assetUrl(record.crop_url), available: record.crop_available ?? !!record.crop_url, kind: "image" },
    { label: "Input frame", url: assetUrl(record.frame_url), available: record.frame_available ?? !!record.frame_url, kind: "image" },
    { label: "Plate crop", url: assetUrl(record.plate_image_url), available: record.plate_image_available ?? !!record.plate_image_url, kind: "image" },
    { label: "Video clip", url: assetUrl(record.clip_url), available: record.clip_available ?? !!record.clip_url, kind: "video" },
  ];

  return (
    <div className="sm:col-span-2 grid gap-4 sm:grid-cols-2">
      {items.map((item) => (
        <div key={item.label} className="rounded-lg border bg-card p-3 shadow-sm">
          <div className="text-xs font-medium text-muted-foreground mb-2">{item.label}</div>
          {item.available && item.url ? (
            item.kind === "video" ? (
              <video src={item.url} controls className="w-full rounded border max-h-60 bg-neutral-100" />
            ) : (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={item.url} alt={item.label} className="w-full rounded border object-contain max-h-60 bg-neutral-100" />
            )
          ) : (
            <div className="flex flex-col items-center justify-center h-24 rounded border border-dashed gap-2 text-muted-foreground">
              {item.kind === "video" ? <FileVideo size={22} /> : <ImageOff size={22} />}
              <span className="text-xs">evidence missing</span>
            </div>
          )}
        </div>
      ))}
      <div className="rounded-lg border bg-card p-3 shadow-sm flex items-center gap-3 text-sm text-muted-foreground">
        <Hash size={16} />
        <span className="text-xs break-all">
          {record.evidence_artifacts?.length
            ? `${record.evidence_artifacts.length} artifact(s) hashed`
            : "No checksums recorded"}
        </span>
      </div>
      <p className="sm:col-span-2 text-xs text-muted-foreground">
        Evidence is served from <span className="font-mono">{API_BASE}</span> with caching disabled.
      </p>
    </div>
  );
}
