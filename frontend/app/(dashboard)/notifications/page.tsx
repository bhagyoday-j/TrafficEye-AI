"use client";

import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { BellOff, RefreshCw } from "lucide-react";

export default function NotificationsPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold">Notifications</h2>
        <p className="text-sm text-muted-foreground">Dispatched and failed notification delivery records.</p>
      </div>

      <Card>
        <CardHeader><CardTitle className="text-base">Delivery log</CardTitle></CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          <div className="flex items-center gap-2"><RefreshCw size={14} className="animate-spin opacity-50" /><span>Notification records load from the notification service.</span></div>
        </CardContent>
      </Card>
    </div>
  );
}
