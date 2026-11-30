import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

vi.mock("../shared/Axios", () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

import axios from "../shared/Axios";
import { resumeModelTraining } from "./ModelServices";

const STILL_STOPPING = {
  response: {
    status: 409,
    data: {
      message: "The previous training worker is still stopping. Wait a moment and resume again.",
    },
  },
};

describe("resumeModelTraining", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("retries only the still-stopping conflict", async () => {
    axios.post
      .mockRejectedValueOnce(STILL_STOPPING)
      .mockRejectedValueOnce(STILL_STOPPING)
      .mockResolvedValueOnce({ data: { success: true } });

    const request = resumeModelTraining("job-1");
    await vi.advanceTimersByTimeAsync(1000);
    await vi.advanceTimersByTimeAsync(1000);

    await expect(request).resolves.toEqual({ success: true });
    expect(axios.post).toHaveBeenCalledTimes(3);
  });

  it("does not retry a changed-dataset conflict", async () => {
    axios.post.mockRejectedValueOnce({
      response: {
        status: 409,
        data: { message: "The dataset has changed since this job started." },
      },
    });

    await expect(resumeModelTraining("job-1")).rejects.toBeTruthy();
    expect(axios.post).toHaveBeenCalledTimes(1);
  });
});
