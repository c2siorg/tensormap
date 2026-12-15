import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import TuningContainer from "../TuningContainer";
import { TuningProgress } from "@/services/tuningService";

let progressHandler: ((data: TuningProgress) => void) | null = null;

vi.mock("@/services/tuningService", () => ({
  startTuning: vi.fn(),
  cancelTuning: vi.fn(),
  applyBestParams: vi.fn(),
  getTuningSession: vi.fn(),
  listTuningSessions: vi.fn(),
  subscribeToTuning: vi.fn((_id, handler) => {
    progressHandler = handler;
    return vi.fn();
  }),
  unsubscribeFromTuning: vi.fn(),
}));

import {
  startTuning,
  getTuningSession,
  listTuningSessions,
  subscribeToTuning,
} from "@/services/tuningService";

function makeSummary(overrides: Record<string, unknown>) {
  return {
    tuning_id: "tune-00000000",
    model_id: 1,
    strategy: "random",
    metric: "val_accuracy",
    direction: "maximize",
    best_job_id: null,
    best_hyperparams: null,
    best_metric_value: null,
    status: "completed",
    total_trials: 2,
    completed_trials: 2,
    early_stopped: false,
    created_at: "2026-12-01T10:00:00Z",
    completed_at: "2026-12-01T11:00:00Z",
    ...overrides,
  };
}

describe("TuningContainer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    progressHandler = null;
    vi.mocked(listTuningSessions).mockResolvedValue({
      data: { success: true, data: [] },
    } as any);
  });

  it("keeps single TuningProgressPanel mounted through completion and allows resetting for new sweep", async () => {
    const user = userEvent.setup();
    vi.mocked(startTuning).mockResolvedValue({
      data: {
        success: true,
        data: {
          tuning_id: "tune-abc12345",
          status: "pending",
          estimated_seconds: 120,
          n_trials: 1,
        },
      },
    } as any);

    vi.mocked(getTuningSession).mockResolvedValue({
      data: {
        success: true,
        data: {
          tuning_id: "tune-abc12345",
          model_id: 1,
          strategy: "random",
          search_space: {},
          max_trials: 1,
          metric: "val_accuracy",
          direction: "maximize",
          early_stop_threshold: null,
          best_job_id: "job-1",
          best_hyperparams: { optimizer: "adam", lr: 0.001, batch_size: 32, epochs: 10 },
          status: "completed",
          total_trials: 1,
          completed_trials: 1,
          early_stopped: false,
          created_at: null,
          completed_at: null,
          trials: [
            {
              job_id: "job-1",
              status: "completed",
              hyperparams: { optimizer: "adam", lr: 0.001, batch_size: 32, epochs: 10 },
              metric_value: 0.92,
              started_at: null,
              completed_at: null,
            },
          ],
        },
      },
    } as any);

    render(<TuningContainer modelName="iris_net" />);

    await user.click(screen.getByRole("button", { name: /Start Hyperparameter Tuning/i }));

    await waitFor(() => {
      expect(screen.getByText("Tuning Progress")).toBeInTheDocument();
    });
    expect(subscribeToTuning).toHaveBeenCalledTimes(1);

    // Emit trial progress and completion on the single subscriber
    await act(async () => {
      progressHandler?.({
        type: "tuning_progress",
        trial: 1,
        total: 1,
        job_id: "job-1",
        hyperparams: { optimizer: "adam", lr: 0.001, batch_size: 32, epochs: 10 },
        metric: 0.92,
        best_metric: 0.92,
        best_job_id: "job-1",
      });

      progressHandler?.({
        type: "tuning_complete",
        status: "completed",
        best_job_id: "job-1",
        best_metric: 0.92,
      });
    });

    await waitFor(() => {
      expect(screen.getByText("Best Parameters Found")).toBeInTheDocument();
    });
    // Preserved single progress panel subscription (did NOT unmount/remount on completion)
    expect(subscribeToTuning).toHaveBeenCalledTimes(1);
    expect(screen.getByText("val_accuracy: 0.9200")).toBeInTheDocument();

    // Reset button returns to config form
    await user.click(screen.getByRole("button", { name: /Configure New Sweep/i }));
    expect(
      screen.getByRole("button", { name: /Start Hyperparameter Tuning/i }),
    ).toBeInTheDocument();
  });

  it("reattaches a running session from the sessions panel", async () => {
    const user = userEvent.setup();
    vi.mocked(listTuningSessions).mockResolvedValue({
      data: {
        success: true,
        data: [
          {
            tuning_id: "tune-live123",
            model_id: 1,
            strategy: "random",
            metric: "val_accuracy",
            direction: "maximize",
            best_job_id: null,
            best_hyperparams: null,
            best_metric_value: null,
            status: "running",
            total_trials: 5,
            completed_trials: 2,
            early_stopped: false,
            created_at: "2026-12-01T10:00:00Z",
            completed_at: null,
          },
        ],
      },
    } as any);

    render(<TuningContainer modelName="iris_net" />);

    await user.click(await screen.findByRole("button", { name: "Watch live" }));

    // Attaching mounts the progress panel subscribed to that session
    await waitFor(() => {
      expect(screen.getByText("Tuning Progress")).toBeInTheDocument();
    });
    expect(subscribeToTuning).toHaveBeenCalledWith("tune-live123", expect.any(Function));
  });

  it("fires completion flow from a terminal catch-up when attaching a completed session", async () => {
    const user = userEvent.setup();
    vi.mocked(listTuningSessions).mockResolvedValue({
      data: {
        success: true,
        data: [
          {
            tuning_id: "tune-done456",
            model_id: 1,
            strategy: "grid",
            metric: "val_accuracy",
            direction: "maximize",
            best_job_id: "job-9",
            best_hyperparams: { optimizer: "adam" },
            best_metric_value: 0.95,
            status: "completed",
            total_trials: 2,
            completed_trials: 2,
            early_stopped: false,
            created_at: "2026-12-01T10:00:00Z",
            completed_at: "2026-12-01T11:00:00Z",
          },
        ],
      },
    } as any);
    vi.mocked(getTuningSession).mockResolvedValue({
      data: {
        success: true,
        data: {
          tuning_id: "tune-done456",
          model_id: 1,
          strategy: "grid",
          search_space: {},
          max_trials: 2,
          metric: "val_accuracy",
          direction: "maximize",
          early_stop_threshold: null,
          best_job_id: "job-9",
          best_hyperparams: { optimizer: "adam" },
          status: "completed",
          total_trials: 2,
          completed_trials: 2,
          early_stopped: false,
          created_at: null,
          completed_at: null,
          trials: [
            {
              job_id: "job-9",
              status: "completed",
              hyperparams: { optimizer: "adam" },
              metric_value: 0.95,
              started_at: null,
              completed_at: null,
            },
          ],
        },
      },
    } as any);

    render(<TuningContainer modelName="iris_net" />);

    await user.click(await screen.findByRole("button", { name: "View results" }));

    await waitFor(() => {
      expect(subscribeToTuning).toHaveBeenCalledWith("tune-done456", expect.any(Function));
    });

    // Backend replays a terminal catch-up for a session that already ended
    await act(async () => {
      progressHandler?.({
        type: "tuning_catchup",
        status: "completed",
        total_trials: 2,
        completed_trials: 2,
        best_job_id: "job-9",
        early_stopped: false,
        trials: [
          {
            job_id: "job-9",
            status: "completed",
            hyperparams: { optimizer: "adam" },
            metric_value: 0.95,
            started_at: null,
            completed_at: null,
          },
        ],
      });
    });

    // The completion flow fires even though no tuning_complete event will ever arrive
    await waitFor(() => {
      expect(screen.getByText("Best Parameters Found")).toBeInTheDocument();
    });
    expect(getTuningSession).toHaveBeenCalledWith("tune-done456");
  });

  it("does not leak best metric or state when switching between sessions", async () => {
    const user = userEvent.setup();
    vi.mocked(listTuningSessions).mockResolvedValue({
      data: {
        success: true,
        data: [
          makeSummary({
            tuning_id: "tune-aaaaaaa1",
            best_job_id: "job-a",
            best_metric_value: 0.95,
          }),
          makeSummary({ tuning_id: "tune-bbbbbbb2" }),
        ],
      },
    } as any);
    vi.mocked(getTuningSession).mockResolvedValue({
      data: {
        success: true,
        data: {
          tuning_id: "tune-bbbbbbb2",
          model_id: 1,
          strategy: "random",
          search_space: {},
          max_trials: 2,
          metric: "val_accuracy",
          direction: "maximize",
          early_stop_threshold: null,
          best_job_id: null,
          best_hyperparams: null,
          status: "completed",
          total_trials: 2,
          completed_trials: 2,
          early_stopped: false,
          created_at: null,
          completed_at: null,
          trials: [],
        },
      },
    } as any);

    render(<TuningContainer modelName="iris_net" />);

    // Attach session A and replay its catch-up with a best metric
    const viewButtons = await screen.findAllByRole("button", { name: "View results" });
    await user.click(viewButtons[0]);
    await waitFor(() => {
      expect(subscribeToTuning).toHaveBeenCalledWith("tune-aaaaaaa1", expect.any(Function));
    });
    await act(async () => {
      progressHandler?.({
        type: "tuning_catchup",
        status: "completed",
        total_trials: 2,
        completed_trials: 2,
        best_job_id: "job-a",
        early_stopped: false,
        trials: [
          {
            job_id: "job-a",
            status: "completed",
            hyperparams: { optimizer: "adam" },
            metric_value: 0.95,
            started_at: null,
            completed_at: null,
          },
        ],
      });
    });
    expect(await screen.findByText("Best val_accuracy: 0.9500")).toBeInTheDocument();

    // Switch to session B, which has no best trial at all
    await user.click(screen.getAllByRole("button", { name: "View results" })[1]);
    await waitFor(() => {
      expect(subscribeToTuning).toHaveBeenCalledWith("tune-bbbbbbb2", expect.any(Function));
    });
    await act(async () => {
      progressHandler?.({
        type: "tuning_catchup",
        status: "completed",
        total_trials: 2,
        completed_trials: 2,
        early_stopped: false,
        trials: [],
      });
    });

    // A's best metric must not bleed into B's view. The sessions table itself
    // legitimately keeps showing A's 0.9500 in its row, so only the progress
    // panel's summary label is asserted here.
    await waitFor(() => {
      expect(screen.queryByText(/Best val_accuracy/)).not.toBeInTheDocument();
    });
  });
});
