"use client";

import { challanApi } from "@/lib/api";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { FeedBack, StatusIcon } from "@/components/ui/feedback";
import { useAuth } from "@/lib/auth";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Check, X } from "lucide-react";

export function ReviewActions({ caseId }: { caseId: string }) {
  const router = useRouter();
  const { user } = useAuth();
  const queryClient = useQueryClient();
  const [note, setNote] = useState("");
  const [feedback, setFeedback] = useState<{ type: "success" | "error" | "warn"; title: string; description?: string } | null>(null);

  const review = useMutation({
    mutationFn: ({ decision, reviewNote }: { decision: "approve" | "reject"; reviewNote?: string }) =>
      challanApi.review(caseId, decision, (reviewNote ?? note).trim()),
    onSuccess: (_, args) => {
      queryClient.invalidateQueries({ queryKey: ["challan", caseId] });
      queryClient.invalidateQueries({ queryKey: ["challans"] });
      setFeedback({ type: "success", title: "Case updated", description: `Case ${caseId} was ${args.decision === "approve" ? "approved" : "rejected"}.` });
      router.refresh();
    },
    onError: (error) => {
      setFeedback({ type: "error", title: "Review failed", description: error instanceof Error ? error.message : "Could not complete the review." });
    },
  });

  const handleApprove = () => review.mutate({ decision: "approve", reviewNote: note });
  const handleReject = () => review.mutate({ decision: "reject", reviewNote: note });

  const canReview = user?.role === "super_admin" || user?.role === "traffic_officer";

  return (
    <div className="flex flex-col gap-3">
      {feedback && (
        <div className="flex items-start gap-3 rounded-lg border p-4 text-sm">
          <StatusIcon type={feedback.type} className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">{feedback.title}</p>
            {feedback.description && <p className="mt-1 text-muted-foreground">{feedback.description}</p>}
          </div>
        </div>
      )}
      {canReview ? (
        <fieldset className="flex items-center gap-2 flex-wrap">
          <legend className="text-sm text-muted-foreground">Officer review</legend>
          <Button size="sm" onClick={handleApprove} disabled={review.isPending} className="gap-1">
            {review.isPending ? "Saving..." : <><Check size={14} /> Approve</>}
          </Button>
          <Button size="sm" variant="outline" onClick={handleReject} disabled={review.isPending} className="gap-1">
            {review.isPending ? "Saving..." : <><X size={14} /> Reject</>}
          </Button>
        </fieldset>
      ) : (
        <p className="text-sm text-muted-foreground">Only traffic officers and admins can review this case.</p>
      )}
    </div>
  );
}
