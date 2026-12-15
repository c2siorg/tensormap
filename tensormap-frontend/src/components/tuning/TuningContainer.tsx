/**
 * Tuning Container Component
 * Main orchestrator for the hyperparameter tuning workflow.
 * @module
 */

import { useState, useCallback, useEffect, useRef } from "react";
import TuningConfigForm from "./TuningConfigForm";
import TuningProgressPanel from "./TuningProgressPanel";
import TuningSessionsPanel from "./TuningSessionsPanel";
import ApplyBestBanner from "./ApplyBestBanner";
import {
  startTuning,
  cancelTuning,
  applyBestParams,
  getTuningSession,
  listTuningSessions,
  TuningSearchSpace,
  TuningSessionDetail,
  TuningSessionSummary,
} from "@/services/tuningService";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { AlertCircle, RotateCcw } from "lucide-react";

interface TuningContainerProps {
  modelName: string;
  projectId?: string;
}

export default function TuningContainer({ modelName, projectId }: TuningContainerProps) {
  const [tuningId, setTuningId] = useState<string | null>(null);
  const [totalTrials, setTotalTrials] = useState(0);
  const [metric, setMetric] = useState("val_accuracy");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [sessionDetail, setSessionDetail] = useState<TuningSessionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isCompleted, setIsCompleted] = useState(false);
  const [sessions, setSessions] = useState<TuningSessionSummary[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(true);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [busyTuningId, setBusyTuningId] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const tuningIdRef = useRef<string | null>(null);
  tuningIdRef.current = tuningId;

  useEffect(() => {
    let cancelled = false;
    setSessionsLoading(true);
    listTuningSessions(modelName, projectId)
      .then((response) => {
        if (!cancelled) {
          setSessions(response.data.data);
          setSessionsError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setSessionsError(
            err.response?.data?.detail ||
              err.response?.data?.message ||
              err.message ||
              "Failed to load tuning sessions",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setSessionsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [modelName, projectId, refreshKey]);

  const refreshSessions = useCallback(() => setRefreshKey((key) => key + 1), []);

  const handleStart = useCallback(
    async (config: {
      strategy: "grid" | "random";
      search_space: TuningSearchSpace;
      max_trials: number;
      metric: string;
      direction: "maximize" | "minimize";
      early_stop_threshold: number | null;
    }) => {
      setError(null);
      setSessionDetail(null);
      setIsCompleted(false);
      try {
        const response = await startTuning(modelName, config, projectId);
        const data = response.data.data;

        setTuningId(data.tuning_id);
        setTotalTrials(data.n_trials);
        setMetric(config.metric);
        setDirection(config.direction);
        refreshSessions();
      } catch (err: any) {
        setError(
          err.response?.data?.detail ||
            err.response?.data?.message ||
            err.message ||
            "Failed to start tuning session",
        );
      }
    },
    [modelName, projectId, refreshSessions],
  );

  const handleCancelSession = useCallback(
    async (session: TuningSessionSummary) => {
      setBusyTuningId(session.tuning_id);
      try {
        await cancelTuning(session.tuning_id);
      } catch (err: any) {
        setError(
          err.response?.data?.detail ||
            err.response?.data?.message ||
            err.message ||
            "Failed to cancel tuning",
        );
      } finally {
        setBusyTuningId(null);
        refreshSessions();
      }
    },
    [refreshSessions],
  );

  const handleAttach = useCallback((session: TuningSessionSummary) => {
    setError(null);
    setSessionDetail(null);
    setIsCompleted(false);
    setTuningId(session.tuning_id);
    setTotalTrials(session.total_trials);
    setMetric(session.metric);
    setDirection(session.direction);
  }, []);

  const handleCancel = useCallback(async () => {
    if (!tuningId) return;
    try {
      await cancelTuning(tuningId);
    } catch (err: any) {
      setError(
        err.response?.data?.detail ||
          err.response?.data?.message ||
          err.message ||
          "Failed to cancel tuning",
      );
    }
  }, [tuningId]);

  const handleComplete = useCallback(async () => {
    if (!tuningId) return;
    const completedId = tuningId;
    setIsCompleted(true);
    refreshSessions();

    // Fetch full session details to get best params
    try {
      const response = await getTuningSession(completedId);
      // Ignore if the user attached a different session while this was in flight
      if (tuningIdRef.current === completedId) {
        setSessionDetail(response.data.data);
      }
    } catch (err: any) {
      if (tuningIdRef.current === completedId) {
        setError(
          err.response?.data?.detail ||
            err.response?.data?.message ||
            err.message ||
            "Failed to fetch session details",
        );
      }
    }
  }, [tuningId, refreshSessions]);

  const handleApplyBest = useCallback(async () => {
    if (!tuningId) return;
    try {
      await applyBestParams(tuningId);
    } catch (err: any) {
      throw new Error(
        err.response?.data?.detail ||
          err.response?.data?.message ||
          err.message ||
          "Failed to apply parameters",
      );
    }
  }, [tuningId]);

  const handleReset = useCallback(() => {
    setTuningId(null);
    setTotalTrials(0);
    setSessionDetail(null);
    setIsCompleted(false);
    setError(null);
  }, []);

  const estimateTime = useCallback(
    (space: TuningSearchSpace, strategy: string, maxTrials: number) => {
      // Simple estimate: 2 minutes per trial
      return maxTrials * 120;
    },
    [],
  );

  return (
    <div className="space-y-6">
      <TuningSessionsPanel
        sessions={sessions}
        loading={sessionsLoading}
        error={sessionsError}
        busyTuningId={busyTuningId}
        activeTuningId={tuningId}
        onAttach={handleAttach}
        onCancel={handleCancelSession}
      />

      {/* Error Display */}
      {error && (
        <Alert variant="destructive">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {/* Configuration Form (only show if no active tuning) */}
      {!tuningId && (
        <TuningConfigForm modelName={modelName} onStart={handleStart} estimateTime={estimateTime} />
      )}

      {/* Apply Best Banner (show after successful completion) */}
      {isCompleted &&
        sessionDetail &&
        sessionDetail.status === "completed" &&
        sessionDetail.best_hyperparams && (
          <ApplyBestBanner
            bestParams={sessionDetail.best_hyperparams}
            metric={metric}
            metricValue={
              sessionDetail.trials.find((t) => t.job_id === sessionDetail.best_job_id)
                ?.metric_value ?? 0
            }
            onApply={handleApplyBest}
          />
        )}

      {/* Keep a single Progress Panel mounted to preserve live trial results */}
      {tuningId && (
        <TuningProgressPanel
          key={tuningId}
          tuningId={tuningId}
          totalTrials={totalTrials}
          metric={metric}
          direction={direction}
          onCancel={handleCancel}
          onComplete={handleComplete}
        />
      )}

      {tuningId && (
        <div className="flex justify-end">
          <Button variant="outline" onClick={handleReset}>
            <RotateCcw className="w-4 h-4 mr-2" />
            Configure New Sweep
          </Button>
        </div>
      )}
    </div>
  );
}
