"use client";

import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { ChartPanel, StatCards } from "@/components/charts";
import { HeatMap } from "@/components/heatmap";
import { BarChart3, Activity, MapPin, TrendingUp, AlertTriangle } from "lucide-react";

export default function AnalyticsPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold">Analytics</h2>
        <p className="text-sm text-muted-foreground">Violation trends and hotspot overview.</p>
      </div>

      <StatCards cards={[
        { title: "Total violations", value: "—", icon: <Activity size={16} />, change: "This period" },
        { title: "Open cases", value: "—", icon: <BarChart3 size={16} /> },
        { title: "High-confidence cases", value: "—", icon: <TrendingUp size={16} /> },
      ]} />

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartPanel title="Violation types" description="Distribution across detected violations">
          <div className="flex items-center gap-4 text-sm text-muted-foreground">
            <span className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-[#f59e0b]" />No helmet</span>
            <span className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-[#0ea5e9]" />Signal jump</span>
            <span className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-[#8b5cf6]" />Triple riding</span>
            <span className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-[#10b981]" />Wrong side</span>
          </div>
        </ChartPanel>

        <HeatMap />
      </div>

      <Card>
        <CardHeader><CardTitle className="text-base flex items-center gap-2"><MapPin size={16} /> Top zones</CardTitle></CardHeader>
        <CardContent>
          <div className="text-sm text-muted-foreground">Zone breakdown loads from the analytics service.</div>
        </CardContent>
      </Card>
    </div>
  );
}
