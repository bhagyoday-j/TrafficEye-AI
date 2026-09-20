"use client";

import { cn } from "@/lib/utils";
import { ReactNode } from "react";
import { BarChart3, TrendingUp, Activity } from "lucide-react";

interface StatCard {
  title: string;
  value: string | number;
  change?: string;
  icon?: ReactNode;
}

export function StatCards({ cards }: { cards: StatCard[] }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {cards.map((card) => (
        <div key={card.title} className="rounded-xl border bg-card p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium text-muted-foreground">{card.title}</p>
            {card.icon && <span className="text-muted-foreground">{card.icon}</span>}
          </div>
          <p className="mt-2 text-2xl font-semibold tracking-tight">{card.value}</p>
          {card.change && <p className="mt-1 text-xs text-muted-foreground">{card.change}</p>}
        </div>
      ))}
    </div>
  );
}

interface ChartPanelProps {
  title?: string;
  description?: string;
  children: ReactNode;
  className?: string;
}

export function ChartPanel({ title, description, children, className }: ChartPanelProps) {
  return (
    <div className={cn("rounded-xl border bg-card p-5 shadow-sm", className)}>
      {(title || description) && (
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            {title && <h3 className="text-lg font-semibold">{title}</h3>}
            {description && <p className="text-sm text-muted-foreground mt-1">{description}</p>}
          </div>
          <div className="text-muted-foreground">
            <TrendingUp size={16} />
          </div>
        </div>
      )}
      {children}
    </div>
  );
}
