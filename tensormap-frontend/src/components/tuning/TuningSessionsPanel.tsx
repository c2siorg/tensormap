import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { TuningSessionSummary } from "@/services/tuningService";

interface TuningSessionsPanelProps {
  sessions: TuningSessionSummary[];
  loading: boolean;
  error: string | null;
  busyTuningId: string | null;
  activeTuningId: string | null;
  onAttach: (session: TuningSessionSummary) => void;
  onCancel: (session: TuningSessionSummary) => void;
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

function formatMetricValue(value: number | null): string {
  if (value === null || value === undefined) return "-";
  return value.toFixed(4);
}

export default function TuningSessionsPanel({
  sessions,
  loading,
  error,
  busyTuningId,
  activeTuningId,
  onAttach,
  onCancel,
}: TuningSessionsPanelProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Recent sessions</CardTitle>
      </CardHeader>
      <CardContent>
        {error && <p className="mb-3 text-sm text-red-700">{error}</p>}
        {loading && sessions.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">Loading sessions...</p>
        ) : sessions.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            No tuning sessions for this model yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table
              className="w-full border-collapse text-left text-sm"
              aria-label="Recent tuning sessions"
            >
              <thead className="bg-muted text-muted-foreground">
                <tr>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Session
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Status
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Strategy
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Trials
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Best metric
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Started
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {sessions.map((session) => {
                  const busy = busyTuningId === session.tuning_id;
                  const isActive =
                    activeTuningId === session.tuning_id &&
                    (session.status === "running" || session.status === "pending");
                  const isLive = session.status === "running" || session.status === "pending";
                  return (
                    <tr key={session.tuning_id} className="hover:bg-muted/50">
                      <td className="px-3 py-2 font-mono">{session.tuning_id.slice(0, 8)}</td>
                      <td className={`px-3 py-2 capitalize ${statusClass(session.status)}`}>
                        {session.status}
                        {isActive ? " (live)" : ""}
                      </td>
                      <td className="px-3 py-2 capitalize">{session.strategy}</td>
                      <td className="px-3 py-2">
                        {session.completed_trials}/{session.total_trials}
                      </td>
                      <td className="px-3 py-2">{formatMetricValue(session.best_metric_value)}</td>
                      <td className="px-3 py-2 text-muted-foreground">
                        {formatStartedAt(session.created_at)}
                      </td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={busy || activeTuningId === session.tuning_id}
                            onClick={() => onAttach(session)}
                          >
                            {isLive ? "Watch live" : "View results"}
                          </Button>
                          {isLive && (
                            <Button
                              size="sm"
                              variant="destructive"
                              disabled={busy}
                              onClick={() => onCancel(session)}
                            >
                              {busy ? "Cancelling..." : "Cancel"}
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
    </Card>
  );
}
