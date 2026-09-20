"use client";

import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Users } from "lucide-react";

export default function VehiclesPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold">Vehicles</h2>
        <p className="text-sm text-muted-foreground">RTO registry and owner lookup.</p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Users size={16} /> Registered vehicles
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm text-muted-foreground">
          <p>
            No vehicle registry is configured in this build — the backend has no owner-lookup
            endpoint yet, so there is nothing to search against.
          </p>
          <p>
            Plates read by the pipeline are stored on each challan with their OCR confidence;
            review them case by case in the violations list.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
