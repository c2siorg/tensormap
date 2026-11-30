import { useState } from "react";
import { Button } from "@/components/ui/button";
import { resumeModelTraining } from "@/services/ModelServices";
import { TrainingState } from "@/types/training";

interface ResumeTrainingPanelProps {
  jobId: string;
  status: TrainingState["status"];
  resumable: boolean;
  checkpointEpoch: number | null;
  totalEpochs: number;
  onResumed?: (jobId: string) => void;
}

function resumeErrorMessage(error: any): string {
  const data = error?.response?.data;
  if (typeof data?.message === "string") return data.message;
  if (typeof data?.detail === "string") return data.detail;
  if (typeof error?.message === "string") return error.message;
  return "Could not resume training.";
}

export default function ResumeTrainingPanel({
  jobId,
  status,
  resumable,
  checkpointEpoch,
  totalEpochs,
  onResumed,
}: ResumeTrainingPanelProps) {
  const [isResuming, setIsResuming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if ((status !== "failed" && status !== "cancelled") || !resumable) {
    return null;
  }

  const checkpointLabel =
    checkpointEpoch !== null ? `epoch ${checkpointEpoch}` : "the last checkpoint";

  const handleResume = async () => {
    if (isResuming) return;
    setIsResuming(true);
    setError(null);
    try {
      await resumeModelTraining(jobId);
      setIsResuming(false);
      onResumed?.(jobId);
    } catch (err) {
      setError(resumeErrorMessage(err));
      setIsResuming(false);
    }
  };

  return (
    <div className="space-y-3 rounded-md border border-amber-200 bg-amber-50 p-4">
      <p className="text-sm text-amber-900">
        Training stopped at <strong>{checkpointLabel}</strong>
        {checkpointEpoch !== null && totalEpochs > 0 ? ` of ${totalEpochs}` : ""}. This job can
        continue from its latest checkpoint.
      </p>
      <Button size="sm" onClick={handleResume} disabled={isResuming}>
        {isResuming ? "Resuming..." : `Resume from ${checkpointLabel}`}
      </Button>
      {error && <p className="text-sm text-red-700">{error}</p>}
    </div>
  );
}
