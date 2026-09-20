"use client";

import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Shield } from "lucide-react";

export default function AccountsPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold">Accounts</h2>
        <p className="text-sm text-muted-foreground">User and role management.</p>
      </div>

      <Card>
        <CardHeader><CardTitle className="text-base flex items-center gap-2"><Shield size={16} /> Users</CardTitle></CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          Account list is available through the auth service.
        </CardContent>
      </Card>
    </div>
  );
}
