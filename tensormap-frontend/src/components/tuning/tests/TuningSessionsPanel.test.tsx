import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import TuningSessionsPanel from "../TuningSessionsPanel";
import type { TuningSessionSummary } from "@/services/tuningService";

const baseProps = {
  loading: false,
  error: null,
  busyTuningId: null,
  activeTuningId: null,
  onAttach: vi.fn(),
  onCancel: vi.fn(),
};

function session(overrides: Partial<TuningSessionSummary> = {}): TuningSessionSummary {
  return {
    tuning_id: "tuning-12345678",
    model_id: 1,
    strategy: "random",
    metric: "val_accuracy",
    direction: "maximize",
    best_job_id: null,
    best_hyperparams: null,
    best_metric_value: null,
    status: "completed",
    total_trials: 10,
    completed_trials: 10,
    early_stopped: false,
    created_at: "2026-12-01T10:00:00Z",
    completed_at: null,
    ...overrides,
  };
}

function renderPanel(sessions: TuningSessionSummary[], props = {}) {
  return render(<TuningSessionsPanel {...baseProps} sessions={sessions} {...props} />);
}

describe("TuningSessionsPanel", () => {
  it("attaches a completed session to view results", async () => {
    const onAttach = vi.fn();
    renderPanel([session()], { onAttach });

    await userEvent.click(screen.getByRole("button", { name: "View results" }));

    expect(onAttach).toHaveBeenCalledWith(
      expect.objectContaining({ tuning_id: "tuning-12345678" }),
    );
  });

  it("attaches a running session to watch live", async () => {
    const onAttach = vi.fn();
    renderPanel([session({ status: "running", completed_trials: 3 })], { onAttach });

    await userEvent.click(screen.getByRole("button", { name: "Watch live" }));

    expect(onAttach).toHaveBeenCalledWith(expect.objectContaining({ status: "running" }));
  });

  it("cancels a running session", async () => {
    const onCancel = vi.fn();
    renderPanel([session({ status: "running" })], { onCancel });

    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledWith(
      expect.objectContaining({ tuning_id: "tuning-12345678" }),
    );
  });

  it("does not offer cancel for a completed session", () => {
    renderPanel([session()]);

    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
  });

  it("marks the attached live session and disables its attach button", () => {
    renderPanel([session({ status: "running" })], { activeTuningId: "tuning-12345678" });

    expect(screen.getByText(/\(live\)/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Watch live" })).toBeDisabled();
  });

  it("shows trial progress and best metric", () => {
    renderPanel([session({ completed_trials: 7, best_metric_value: 0.91234 })]);

    expect(screen.getByText("7/10")).toBeInTheDocument();
    expect(screen.getByText("0.9123")).toBeInTheDocument();
  });

  it("shows an empty state without sessions", () => {
    renderPanel([]);

    expect(screen.getByText("No tuning sessions for this model yet.")).toBeInTheDocument();
  });

  it("keeps the table visible while refreshing with data present", () => {
    renderPanel([session()], { loading: true });

    expect(screen.queryByText("Loading sessions...")).not.toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
  });
});
