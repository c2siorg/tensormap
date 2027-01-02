import { useEffect, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  ARCHITECTURE_METRICS,
  compareSavedModelArchitectures,
  type ArchitectureComparisonSummary,
} from "@/services/architectureComparisonService";

type SavedModel = { id: number; model_name: string };

const METRIC_LABELS: Record<(typeof ARCHITECTURE_METRICS)[number], string> = {
  total_params: "Total parameters",
  flops: "Estimated FLOPs",
  size_bytes: "Float32 weight size (bytes)",
  layer_count: "Graph nodes",
};

const signedNumber = new Intl.NumberFormat(undefined, { signDisplay: "exceptZero" });

function ComparisonResult({
  projectId,
  baseline,
  candidate,
  onRetry,
}: {
  projectId: string;
  baseline: string;
  candidate: string;
  onRetry: () => void;
}) {
  const [summary, setSummary] = useState<ArchitectureComparisonSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    compareSavedModelArchitectures(projectId, baseline, candidate, signal)
      .then((result) => {
        if (!signal.aborted) setSummary(result);
      })
      .catch((err) => {
        if (signal.aborted) return;
        controller.abort();
        setError(err instanceof Error ? err.message : "Could not compare the saved architectures.");
      });
    return () => controller.abort();
  }, [projectId, baseline, candidate]);

  if (error) {
    return (
      <div className="space-y-2">
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>
          Retry comparison
        </Button>
      </div>
    );
  }

  return (
    <>
      <p role="status" className={summary ? "sr-only" : "text-sm text-muted-foreground"}>
        {summary ? "Architecture comparison ready." : "Comparing architectures..."}
      </p>
      {summary && <ComparisonMetrics summary={summary} baseline={baseline} candidate={candidate} />}
    </>
  );
}

function ComparisonMetrics({
  summary,
  baseline,
  candidate,
}: {
  summary: ArchitectureComparisonSummary;
  baseline: string;
  candidate: string;
}) {
  const baselineComplete = summary.valid_a && summary.complete_a;
  const candidateComplete = summary.valid_b && summary.complete_b;

  return (
    <>
      {(!baselineComplete || !candidateComplete) && (
        <Alert role="note">
          <AlertDescription>
            Some estimates are unavailable because a saved graph is invalid or incomplete.
          </AlertDescription>
        </Alert>
      )}
      <div
        role="region"
        aria-label="Architecture comparison results"
        tabIndex={0}
        className="overflow-x-auto rounded-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-ring"
      >
        <table
          className="w-full min-w-[30rem] text-sm"
          aria-label="Architecture comparison metrics"
        >
          <TableHeader>
            <TableRow>
              <TableHead scope="col">Metric</TableHead>
              <TableHead scope="col" className="max-w-48 break-words">
                Baseline ({baseline})
              </TableHead>
              <TableHead scope="col" className="max-w-48 break-words">
                Candidate ({candidate})
              </TableHead>
              <TableHead scope="col">Candidate − baseline</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {ARCHITECTURE_METRICS.map((metric) => (
              <TableRow key={metric}>
                <th scope="row" className="p-4 text-left font-medium">
                  {METRIC_LABELS[metric]}
                </th>
                <TableCell>
                  {baselineComplete ? summary[`${metric}_a`].toLocaleString() : "—"}
                </TableCell>
                <TableCell>
                  {candidateComplete ? summary[`${metric}_b`].toLocaleString() : "—"}
                </TableCell>
                <TableCell>
                  {baselineComplete && candidateComplete
                    ? signedNumber.format(summary[`${metric}_delta`])
                    : "—"}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </table>
      </div>
    </>
  );
}

export default function ArchitectureComparisonPanel({
  projectId,
  baseline,
  models,
}: {
  projectId: string;
  baseline: SavedModel;
  models: SavedModel[];
}) {
  const [candidateId, setCandidateId] = useState("");
  const [attempt, setAttempt] = useState(0);
  const candidateTrigger = useRef<HTMLButtonElement>(null);
  const candidates = models.filter((model) => model.id !== baseline.id);
  const candidate = candidates.find((model) => String(model.id) === candidateId);

  return (
    <Card>
      <CardHeader>
        <CardTitle role="heading" aria-level={3} className="text-base">
          Compare architectures
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {candidates.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            Save another model in this project to compare architectures.
          </p>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <Select value={candidate ? candidateId : ""} onValueChange={setCandidateId}>
              <SelectTrigger
                ref={candidateTrigger}
                className="w-full sm:w-72"
                aria-label="Select model to compare"
              >
                <SelectValue placeholder="Select a model to compare" />
              </SelectTrigger>
              <SelectContent>
                {candidates.map((model) => (
                  <SelectItem key={model.id} value={String(model.id)}>
                    {model.model_name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {candidate && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => {
                  candidateTrigger.current?.focus();
                  setCandidateId("");
                }}
              >
                Clear comparison
              </Button>
            )}
          </div>
        )}
        {candidate && (
          <ComparisonResult
            key={`${candidate.id}:${attempt}`}
            projectId={projectId}
            baseline={baseline.model_name}
            candidate={candidate.model_name}
            onRetry={() => {
              candidateTrigger.current?.focus();
              setAttempt((previous) => previous + 1);
            }}
          />
        )}
      </CardContent>
    </Card>
  );
}
