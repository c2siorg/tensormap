import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export interface TrainingRunSummary {
  job_id: string;
  status: string;
  started_at: string | null;
  completed_at: string | null;
  hyperparams?: { epochs?: number; [key: string]: unknown } | null;
  resumable?: boolean;
  checkpoint_epoch?: number | null;
}

interface TrainingRunsPanelProps {
  runs: TrainingRunSummary[];
  loading: boolean;
  error: string | null;
  busyJobId: string | null;
  activeJobId: string | null;
  projectId: string;
  modelName: string;
  onResume: (run: TrainingRunSummary) => void;
  onCancel: (run: TrainingRunSummary) => void;
  onDelete?: (run: TrainingRunSummary) => void;
}

function formatStartedAt(value: string | null): string {
  if (!value) return "-";
  return new Date(value).toLocaleString(undefined, {
    timeZone: "UTC",
    timeZoneName: "short",
  });
}

function statusClass(status: string): string {
  if (status === "completed") return "text-green-700";
  if (status === "failed") return "text-red-700";
  if (status === "running" || status === "pending") return "text-amber-700";
  return "text-muted-foreground";
}

export default function TrainingRunsPanel({
  runs,
  loading,
  error,
  busyJobId,
  activeJobId,
  projectId,
  modelName,
  onResume,
  onCancel,
  onDelete,
}: TrainingRunsPanelProps) {
  const [confirmDeleteRun, setConfirmDeleteRun] = useState<TrainingRunSummary | null>(null);
  const analysisBase = `/workspace/${projectId}/analysis?model=${encodeURIComponent(modelName)}`;

  const handleConfirmDelete = () => {
    if (!confirmDeleteRun) return;
    const target = confirmDeleteRun;
    setConfirmDeleteRun(null);
    onDelete?.(target);
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Recent runs</CardTitle>
      </CardHeader>
      <CardContent>
        {error && <p className="mb-3 text-sm text-red-700">{error}</p>}
        {loading ? (
          <p className="py-6 text-center text-sm text-muted-foreground">Loading runs...</p>
        ) : runs.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            No runs for this model yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table
              className="w-full border-collapse text-left text-sm"
              aria-label="Recent training runs"
            >
              <thead className="bg-muted text-muted-foreground">
                <tr>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Run
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Status
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Started
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Epochs
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Checkpoint
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {runs.map((run) => {
                  const busy = busyJobId === run.job_id;
                  const isActive =
                    activeJobId === run.job_id &&
                    (run.status === "running" || run.status === "pending");
                  return (
                    <tr key={run.job_id} className="hover:bg-muted/50">
                      <td className="px-3 py-2 font-mono">{run.job_id.slice(0, 8)}</td>
                      <td className={`px-3 py-2 capitalize ${statusClass(run.status)}`}>
                        {run.status}
                        {isActive ? " (live)" : ""}
                      </td>
                      <td className="px-3 py-2 text-muted-foreground">
                        {formatStartedAt(run.started_at)}
                      </td>
                      <td className="px-3 py-2">{run.hyperparams?.epochs ?? "-"}</td>
                      <td className="px-3 py-2">{run.checkpoint_epoch ?? "-"}</td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap items-center gap-2">
                          {run.resumable && (
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={busy || isActive}
                              onClick={() => onResume(run)}
                            >
                              {busy
                                ? "Resuming..."
                                : `Resume from epoch ${run.checkpoint_epoch ?? "?"}`}
                            </Button>
                          )}
                          {(run.status === "pending" || run.status === "running") && (
                            <Button
                              size="sm"
                              variant="destructive"
                              disabled={busy}
                              onClick={() => onCancel(run)}
                            >
                              {busy ? "Cancelling..." : "Cancel"}
                            </Button>
                          )}
                          {run.status === "completed" && (
                            <Link
                              className="text-sm font-medium text-primary underline"
                              to={`${analysisBase}&jobId=${encodeURIComponent(run.job_id)}`}
                            >
                              Analysis
                            </Link>
                          )}
                          {onDelete && run.status !== "pending" && run.status !== "running" && (
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={busy}
                              onClick={() => setConfirmDeleteRun(run)}
                            >
                              {busy ? "Deleting..." : "Delete"}
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </CardContent>
      <Dialog
        open={confirmDeleteRun !== null}
        onOpenChange={(open) => {
          if (!open) setConfirmDeleteRun(null);
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete Training Run?</DialogTitle>
            <DialogDescription>
              This will permanently delete run{" "}
              <span className="font-mono">{confirmDeleteRun?.job_id.slice(0, 8)}</span>, its
              recorded metrics, and its saved model/export artifacts.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirmDeleteRun(null)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={handleConfirmDelete}>
              Delete Run
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Card>
  );
}
