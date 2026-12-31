import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  mergeEpochMetric,
  mergeEpochMetrics,
  shouldPollTrainingMetrics,
  toEpochMetricUpdate,
  useTrainingMetrics,
} from "./useTrainingMetrics";

const mocks = vi.hoisted(() => ({
  axiosGet: vi.fn(),
  getTrainingJob: vi.fn(),
  socket: { connected: false, on: vi.fn(), off: vi.fn() },
  subscribeToJob: vi.fn(() => vi.fn()),
  unsubscribeFromJob: vi.fn(),
}));

vi.mock("../shared/Axios", () => ({ default: { get: mocks.axiosGet } }));
vi.mock("../services/ModelServices", () => ({ getTrainingJob: mocks.getTrainingJob }));
vi.mock("../services/socketService", () => ({
  subscribeToJob: mocks.subscribeToJob,
  unsubscribeFromJob: mocks.unsubscribeFromJob,
  cancelJob: vi.fn(),
  getTrainingSocket: () => mocks.socket,
}));

describe("mergeEpochMetric", () => {
  it("keeps training values when incoming validation values are null", () => {
    const training = {
      epoch: 1,
      loss: 0.25,
      accuracy: 0.9,
      phase: "train" as const,
      batch: 12,
      steps: 12,
    };
    const merged = mergeEpochMetric([training], {
      epoch: 1,
      loss: null,
      accuracy: null,
      val_loss: 0.3,
      val_accuracy: 0.85,
    });

    expect(merged).toHaveLength(1);
    expect(merged[0]).toMatchObject({
      loss: 0.25,
      accuracy: 0.9,
      val_loss: 0.3,
      val_accuracy: 0.85,
      phase: "train",
    });
  });

  it("normalizes null metric fields to omitted values for a new epoch", () => {
    const merged = mergeEpochMetric([], {
      epoch: 1,
      loss: null,
      accuracy: null,
      val_loss: 0.3,
      val_accuracy: null,
      phase: "train",
    });

    expect(merged).toEqual([{ epoch: 1, val_loss: 0.3, phase: "train" }]);
  });

  it("ignores missing and undefined incoming values, but updates defined metrics", () => {
    const prior = { epoch: 1, loss: 0.25, accuracy: 0.9, val_loss: 0.3, val_accuracy: 0.85 };
    const merged = mergeEpochMetric([prior], {
      epoch: 1,
      loss: 0.2,
      accuracy: undefined,
      val_loss: undefined,
    });

    expect(merged).toEqual([{ ...prior, loss: 0.2 }]);
  });

  it("adds new epochs and updates a repeated epoch without duplication", () => {
    const first = { epoch: 1, loss: 0.25 };
    const epochs = mergeEpochMetric([first], { epoch: 2, loss: 0.4 });
    const updated = mergeEpochMetric(epochs, { epoch: 2, loss: 0.3 });

    expect(updated).toEqual([first, { epoch: 2, loss: 0.3 }]);
  });

  it("preserves legitimate zero values from partial updates", () => {
    const prior = { epoch: 1, loss: 0.25, accuracy: 0.9, val_loss: 0.3 };
    expect(mergeEpochMetric([prior], { epoch: 1, loss: 0, accuracy: 0, val_loss: null })).toEqual([
      { ...prior, loss: 0, accuracy: 0 },
    ]);
  });

  it("merges catch-up history without dropping a newer live epoch", () => {
    const live = [{ epoch: 2, loss: 0.15, val_loss: 0.2 }];
    const catchup = [
      { epoch: 1, loss: 0.4 },
      { epoch: 2, loss: 0.16, val_loss: undefined },
    ];
    expect(mergeEpochMetrics(live, catchup)).toEqual([
      { epoch: 1, loss: 0.4 },
      { epoch: 2, loss: 0.15, val_loss: 0.2 },
    ]);
  });

  it("maps a legacy validation event into validation fields without replacing training values", () => {
    const training = { epoch: 1, loss: 0.2, accuracy: 0.9, batch: 8, steps: 8 };
    const validationUpdate = toEpochMetricUpdate({
      type: "metrics",
      phase: "validation",
      epoch: 1,
      loss: 0,
      accuracy: 0.75,
      batch: 2,
      steps: 2,
    });

    expect(mergeEpochMetric([training], validationUpdate)).toEqual([
      {
        ...training,
        val_loss: 0,
        val_accuracy: 0.75,
        validation_batch: 2,
        validation_steps: 2,
      },
    ]);
  });

  it("adds a complete live epoch record like the catch-up structure", () => {
    expect(
      mergeEpochMetric([], {
        epoch: 2,
        loss: 0.2,
        accuracy: 0.95,
        val_loss: 0.25,
        val_accuracy: 0.9,
      }),
    ).toEqual([{ epoch: 2, loss: 0.2, accuracy: 0.95, val_loss: 0.25, val_accuracy: 0.9 }]);
  });
});

describe("shouldPollTrainingMetrics", () => {
  it("polls pending and running jobs while disconnected and stops for connected or terminal jobs", () => {
    expect(shouldPollTrainingMetrics("job-1", false, "pending")).toBe(true);
    expect(shouldPollTrainingMetrics("job-1", false, "running")).toBe(true);
    expect(shouldPollTrainingMetrics("job-1", true, "running")).toBe(false);
    expect(shouldPollTrainingMetrics("job-1", true, "pending")).toBe(false);
    expect(shouldPollTrainingMetrics("job-1", false, "completed")).toBe(false);
    expect(shouldPollTrainingMetrics("job-1", false, "cancelled")).toBe(false);
    expect(shouldPollTrainingMetrics("job-1", false, "failed")).toBe(false);
    expect(shouldPollTrainingMetrics(null, false, "running")).toBe(false);
  });
});

describe("useTrainingMetrics disconnected polling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    mocks.axiosGet.mockResolvedValue({ data: { data: [] } });
    mocks.subscribeToJob.mockClear();
    mocks.getTrainingJob
      .mockReset()
      .mockResolvedValueOnce({ status: "pending" })
      .mockResolvedValueOnce({ status: "completed" })
      .mockResolvedValue({ status: "completed" });
    mocks.socket.connected = false;
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("polls a disconnected pending job until it becomes completed", async () => {
    const { result } = renderHook(() => useTrainingMetrics("job-1", 10));

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.status).toBe("pending");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });

    expect(mocks.getTrainingJob).toHaveBeenCalled();
    expect(result.current.status).toBe("completed");
  });

  it("keeps an in-flight metrics response when a polling tick occurs", async () => {
    let resolveMetrics!: (response: { data: { data: { epoch: number; loss: number }[] } }) => void;
    mocks.axiosGet.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveMetrics = resolve;
      }),
    );
    mocks.getTrainingJob.mockReset().mockResolvedValue({ status: "pending" });
    const { result } = renderHook(() => useTrainingMetrics("job-1", 10));

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
      await vi.advanceTimersByTimeAsync(3000);
    });

    await act(async () => {
      resolveMetrics({ data: { data: [{ epoch: 1, loss: 0.25 }] } });
      await Promise.resolve();
    });

    expect(result.current.metrics).toEqual([{ epoch: 1, loss: 0.25 }]);
  });

  it("retries metadata when a terminal event arrives during an in-flight request", async () => {
    let resolveInitial!: (job: { status: string; resumable: boolean }) => void;
    mocks.getTrainingJob
      .mockReset()
      .mockReturnValueOnce(
        new Promise((resolve) => {
          resolveInitial = resolve;
        }),
      )
      .mockResolvedValueOnce({ status: "failed", resumable: true, checkpoint_epoch: 3 });
    mocks.socket.connected = true;

    const { result } = renderHook(() => useTrainingMetrics("job-1", 10));
    const onEvent = mocks.subscribeToJob.mock.calls[0][1];

    await act(async () => {
      onEvent({
        version: 1,
        type: "status",
        job_id: "job-1",
        timestamp: "2026-01-01T00:00:00Z",
        status: "failed",
        phase: null,
        epoch: null,
        batch: null,
        steps: null,
      });
      await Promise.resolve();
    });

    await act(async () => {
      resolveInitial({ status: "running", resumable: false });
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(mocks.getTrainingJob).toHaveBeenCalledTimes(2);
    expect(result.current.status).toBe("failed");
    expect(result.current.resumable).toBe(true);
    expect(result.current.checkpointEpoch).toBe(3);
  });
});
