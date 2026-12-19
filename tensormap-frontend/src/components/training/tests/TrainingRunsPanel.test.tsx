import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import TrainingRunsPanel from "../TrainingRunsPanel";

const baseProps = {
  loading: false,
  error: null,
  busyJobId: null,
  activeJobId: null,
  projectId: "p1",
  modelName: "demo",
  onResume: vi.fn(),
  onCancel: vi.fn(),
};

function run(overrides = {}) {
  return {
    job_id: "job-12345678",
    status: "cancelled",
    started_at: "2026-12-01T10:00:00Z",
    completed_at: null,
    hyperparams: { epochs: 20 },
    resumable: true,
    checkpoint_epoch: 3,
    ...overrides,
  };
}

function renderPanel(runs, props = {}) {
  return render(
    <MemoryRouter>
      <TrainingRunsPanel {...baseProps} runs={runs} {...props} />
    </MemoryRouter>,
  );
}

describe("TrainingRunsPanel", () => {
  it("resumes a checkpointed cancelled run", async () => {
    const onResume = vi.fn();
    renderPanel([run()], { onResume });

    await userEvent.click(screen.getByRole("button", { name: "Resume from epoch 3" }));

    expect(onResume).toHaveBeenCalledWith(expect.objectContaining({ job_id: "job-12345678" }));
  });

  it("cancels a running run", async () => {
    const onCancel = vi.fn();
    renderPanel([run({ status: "running", resumable: false, checkpoint_epoch: null })], {
      onCancel,
    });

    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledWith(expect.objectContaining({ status: "running" }));
  });

  it("links a completed run to Analysis", () => {
    renderPanel([run({ status: "completed", resumable: false, checkpoint_epoch: null })]);

    expect(screen.getByRole("link", { name: "Analysis" })).toHaveAttribute(
      "href",
      "/workspace/p1/analysis?model=demo&jobId=job-12345678",
    );
  });

  it("disables other row actions while a mutation is in flight", () => {
    renderPanel(
      [
        run({ job_id: "job-a", status: "running", resumable: false, checkpoint_epoch: null }),
        run({ job_id: "job-b", status: "running", resumable: false, checkpoint_epoch: null }),
      ],
      { busyJobId: "job-a" },
    );

    for (const button of screen.getAllByRole("button", { name: /Cancel|Cancelling/ })) {
      expect(button).toBeDisabled();
    }
  });

  it("shows an empty state without runs", () => {
    renderPanel([]);

    expect(screen.getByText("No runs for this model yet.")).toBeInTheDocument();
  });
});
