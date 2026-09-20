"use client";

import { useAuth } from "@/lib/auth";
import { cn } from "@/lib/utils";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Camera,
  FileCheck,
  Map,
  Users,
  Shield,
  BellOff,
  ChevronLeft,
  ChevronRight,
  LogOut,
  Loader2,
  Video,
} from "lucide-react";
import { ReactNode, useEffect, useState } from "react";

const EVERYONE = ["super_admin", "traffic_officer", "analyst"];
const OFFICERS = ["super_admin", "traffic_officer"];

interface NavItem {
  href: string;
  label: string;
  icon: ReactNode;
  roles: string[];
}

const NAV: NavItem[] = [
  { href: "/violations", label: "Violations", icon: <FileCheck size={20} />, roles: EVERYONE },
  { href: "/live", label: "Live detection", icon: <Video size={20} />, roles: EVERYONE },
  { href: "/violations/new", label: "Analyse a file", icon: <Camera size={20} />, roles: EVERYONE },
  { href: "/analytics", label: "Analytics", icon: <Map size={20} />, roles: EVERYONE },
  { href: "/sources", label: "Sources", icon: <Camera size={20} />, roles: OFFICERS },
  { href: "/vehicles", label: "Vehicles", icon: <Users size={20} />, roles: OFFICERS },
  { href: "/accounts", label: "Accounts", icon: <Shield size={20} />, roles: ["super_admin"] },
  { href: "/notifications", label: "Notifications", icon: <BellOff size={20} />, roles: ["super_admin"] },
];

export function AppShell({ children }: { children: ReactNode }) {
  const { user, loading, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    if (!loading && !user) router.replace("/login");
  }, [user, loading, router]);

  // Only the *session check* is a reason to show a spinner. Rendering one while
  // signed out looks like a hang, so the effect above redirects instead.
  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" aria-label="Loading" />
      </div>
    );
  }

  if (!user) return null;

  const visible = NAV.filter((item) => item.roles.includes(user.role));

  return (
    <div className="flex h-screen overflow-hidden">
      <aside
        className={cn("border-r bg-card transition-all duration-200 flex flex-col", collapsed ? "w-16" : "w-56")}
      >
        <div className="flex h-14 items-center gap-2 border-b px-4">
          {!collapsed && (
            <div className="flex items-center gap-2 truncate">
              <div className="w-7 h-7 rounded-md bg-primary text-primary-foreground flex items-center justify-center text-sm font-bold">
                E
              </div>
              <span className="font-semibold truncate">TrafficEye</span>
            </div>
          )}
          <button
            onClick={() => setCollapsed((c) => !c)}
            className="ml-auto text-muted-foreground hover:text-foreground"
            aria-label="Toggle navigation"
          >
            {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
          </button>
        </div>

        <nav className="flex-1 px-2 space-y-1 overflow-y-auto">
          {visible.map((item) => {
            const active = pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors",
                  active
                    ? "bg-primary text-primary-foreground"
                    : "text-muted-foreground hover:bg-accent hover:text-accent-foreground",
                )}
                title={collapsed ? item.label : undefined}
              >
                {item.icon}
                {!collapsed && <span className="truncate">{item.label}</span>}
              </Link>
            );
          })}
        </nav>

        <div className="border-t p-2">
          <button
            onClick={() => {
              logout();
              router.replace("/login");
            }}
            className={cn(
              "flex w-full items-center gap-3 rounded-md px-3 py-2 text-sm font-medium text-muted-foreground hover:bg-accent hover:text-accent-foreground",
              collapsed ? "justify-center" : "",
            )}
          >
            <LogOut size={20} />
            {!collapsed && <span className="truncate">{user.full_name || user.email}</span>}
          </button>
        </div>
      </aside>

      <main className="flex-1 flex flex-col overflow-hidden">
        <header className="flex h-14 items-center justify-between border-b px-6">
          <h1 className="text-lg font-semibold truncate">
            {visible.find((item) => pathname.startsWith(item.href))?.label ?? "Dashboard"}
          </h1>
          <span className="text-sm text-muted-foreground">{user.role.replace(/_/g, " ")}</span>
        </header>
        <div className="flex-1 overflow-y-auto p-6">{children}</div>
      </main>
    </div>
  );
}
