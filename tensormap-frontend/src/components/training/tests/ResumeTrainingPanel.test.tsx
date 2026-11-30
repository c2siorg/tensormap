import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import ResumeTrainingPanel from "../ResumeTrainingPanel";

vi.mock("@/services/ModelServices", () => ({
  resumeModelTraining: vi.fn(),
}));

import { resumeModelTraining } from "@/services/ModelServices";

const baseProps = {
  jobId: "job-1",
  totalEpochs: 20,
  resumable: true,
  checkpointEpoch: 3,
  onResumed: vi.fn(),
};

describe("ResumeTrainingPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("shows the checkpoint and resumes the job", async () => {
    vi.mocked(resumeModelTraining).mockResolvedValue({ success: true });
    render(<ResumeTrainingPanel {...baseProps} status="cancelled" />);

    expect(screen.getByText(/Training stopped at/)).toBeInTheDocument();
    const button = screen.getByRole("button", { name: "Resume from epoch 3" });
    await userEvent.click(button);

    await waitFor(() => expect(resumeModelTraining).toHaveBeenCalledWith("job-1"));
    expect(baseProps.onResumed).toHaveBeenCalledWith("job-1");
  });

  it("shows the backend error when resume is rejected", async () => {
    vi.mocked(resumeModelTraining).mockRejectedValue({
      response: { data: { message: "The dataset has changed since this job started." } },
    });
    render(<ResumeTrainingPanel {...baseProps} status="failed" />);

    await userEvent.click(screen.getByRole("button", { name: "Resume from epoch 3" }));

    expect(
      await screen.findByText("The dataset has changed since this job started."),
    ).toBeInTheDocument();
    expect(baseProps.onResumed).not.toHaveBeenCalled();
  });

  it("is hidden while running or when the job has no checkpoint", () => {
    const { container, rerender } = render(<ResumeTrainingPanel {...baseProps} status="running" />);
    expect(container).toBeEmptyDOMElement();

    rerender(<ResumeTrainingPanel {...baseProps} status="cancelled" resumable={false} />);
    expect(container).toBeEmptyDOMElement();
  });
});
