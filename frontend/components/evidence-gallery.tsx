"use client";

import { API_BASE, assetUrl } from "@/lib/api";
import { ImageOff } from "lucide-react";
import type { ViolationRecord } from "@/lib/types";

interface EvidenceGalleryProps {
  record: ViolationRecord;
}

interface Item {
  label: string;
  url: string | null;
  available: boolean;
}

export function EvidenceGallery({ record }: EvidenceGalleryProps) {
  // The four images a case actually writes. A 10-second clip is part of the
  // target design but nothing produces one yet, so it is not listed here rather
  // than showing an "evidence missing" tile on every single case.
  const items: Item[] = [
    { label: "Proof (annotated frame)", url: assetUrl(record.proof_url), available: record.proof_available ?? !!record.proof_url },
    { label: "Vehicle crop", url: assetUrl(record.crop_url), available: record.crop_available ?? !!record.crop_url },
    { label: "Input frame", url: assetUrl(record.frame_url), available: record.frame_available ?? !!record.frame_url },
    { label: "Plate crop", url: assetUrl(record.plate_image_url), available: record.plate_image_available ?? !!record.plate_image_url },
  ];

  return (
    <div className="sm:col-span-2 grid gap-4 sm:grid-cols-2">
      {items.map((item) => (
        <div key={item.label} className="rounded-lg border bg-card p-3 shadow-sm">
          <div className="text-xs font-medium text-muted-foreground mb-2">{item.label}</div>
          {item.available && item.url ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={item.url} alt={item.label} className="w-full rounded border object-contain max-h-60 bg-neutral-100" />
          ) : (
            <div className="flex flex-col items-center justify-center h-24 rounded border border-dashed gap-2 text-muted-foreground">
              <ImageOff size={22} />
              <span className="text-xs">evidence missing</span>
            </div>
          )}
        </div>
      ))}
      <p className="sm:col-span-2 text-xs text-muted-foreground">
        Evidence is served from <span className="font-mono">{API_BASE}</span> with caching disabled.
      </p>
    </div>
  );
}
