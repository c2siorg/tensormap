import { act, render, screen, waitFor, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import DatasetDriftPanel from "../DatasetDriftPanel";
import { getDatasetDrift } from "../../../services/FileServices";

vi.mock("../../../services/FileServices", () => ({
  getDatasetDrift: vi.fn(),
}));

vi.mock("recharts", async () => {
  const actual = await vi.importActual("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }) => <div data-testid="responsive-container">{children}</div>,
  };
});

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

describe("DatasetDriftPanel Component", () => {
  const mockReport = {
    dataset_drift_detected: true,
    drift_share: 0.5,
    drifted_features_count: 1,
    total_features_count: 2,
    mode: "train_test_split",
    alpha: 0.05,
    baseline: {
      name: "Training Split (80%)",
      rows: 80,
    },
    target: {
      name: "Testing Split (20%)",
      rows: 20,
    },
    features: [
      {
        feature_name: "feature_drifted",
        data_type: "numeric",
        drift_detected: true,
        drift_severity: "severe",
        insufficient_data: false,
        ks_statistic: 0.45,
        ks_pvalue: 0.002,
        wasserstein_distance: 3.2,
        normalized_wasserstein: 1.5,
        psi: 0.32,
        stats: {
          baseline: { count: 80, mean: 1.2, std: 0.5, min: 0.1, max: 2.5, missing_pct: 0 },
          target: { count: 20, mean: 4.5, std: 0.8, min: 2.8, max: 6.0, missing_pct: 0 },
        },
        distribution: [
          {
            bin_label: "[0.10, 2.00]",
            baseline_count: 60,
            target_count: 2,
            baseline_pct: 0.75,
            target_pct: 0.1,
          },
          {
            bin_label: "(2.00, 6.00]",
            baseline_count: 20,
            target_count: 18,
            baseline_pct: 0.25,
            target_pct: 0.9,
          },
        ],
      },
      {
        feature_name: "feature_stable",
        data_type: "numeric",
        drift_detected: false,
        drift_severity: "none",
        insufficient_data: false,
        ks_statistic: 0.12,
        ks_pvalue: 0.65,
        wasserstein_distance: 0.2,
        normalized_wasserstein: 0.1,
        psi: 0.04,
        stats: {
          baseline: { count: 80, mean: 10.0, std: 2.0, min: 5.0, max: 15.0, missing_pct: 0 },
          target: { count: 20, mean: 10.2, std: 2.1, min: 5.5, max: 14.8, missing_pct: 0 },
        },
        distribution: [],
      },
    ],
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders drift header, alert banner, and metric badges", async () => {
    getDatasetDrift.mockResolvedValue(mockReport);

    render(<DatasetDriftPanel fileId="file-1" files={[]} />);

    await waitFor(() => {
      expect(screen.getByText(/Dataset Drift & Covariate Shift Profiler/i)).toBeInTheDocument();
      expect(screen.getByText("Dataset Drift Detected")).toBeInTheDocument();
      expect(screen.getByText(/1 of 2 features drifted/i)).toBeInTheDocument();
      expect(screen.getAllByText("feature_drifted").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText("feature_stable")).toBeInTheDocument();
      expect(screen.getByText("Severe Drift")).toBeInTheDocument();
      expect(screen.getByText("Stable")).toBeInTheDocument();
    });
  });

  it("renders stable banner when no drift is detected", async () => {
    const stableReport = {
      ...mockReport,
      dataset_drift_detected: false,
      drift_share: 0.0,
      drifted_features_count: 0,
      features: [
        {
          ...mockReport.features[1],
        },
      ],
    };
    getDatasetDrift.mockResolvedValue(stableReport);

    render(<DatasetDriftPanel fileId="file-1" files={[]} />);

    await waitFor(() => {
      expect(screen.getByText("Distributions are Stable")).toBeInTheDocument();
    });
  });

  it("handles error state gracefully", async () => {
    getDatasetDrift.mockRejectedValue(new Error("Network Error"));

    render(<DatasetDriftPanel fileId="file-1" files={[]} />);

    await waitFor(() => {
      expect(screen.getByText("Could not profile dataset drift")).toBeInTheDocument();
      expect(screen.getByText("Network Error")).toBeInTheDocument();
    });
  });

  it("switches modes between split and compare datasets", async () => {
    getDatasetDrift.mockResolvedValue(mockReport);

    const otherFiles = [
      { file_id: "file-1", file_name: "current.csv", file_type: "csv" },
      { file_id: "file-2", file_name: "baseline.csv", file_type: "csv" },
    ];

    render(<DatasetDriftPanel fileId="file-1" files={otherFiles} />);

    await waitFor(() => {
      expect(screen.getByText("Train/Test Split")).toBeInTheDocument();
      expect(screen.getByText("Compare Datasets")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Compare Datasets"));

    await waitFor(() => {
      expect(screen.getByText("Select baseline dataset...")).toBeInTheDocument();
      expect(screen.getByText("Select a Baseline Dataset")).toBeInTheDocument();
    });
  });

  it("does not trigger drift fetch when switching to compare mode without selecting a baseline", async () => {
    getDatasetDrift.mockResolvedValue(mockReport);
    const otherFiles = [
      { file_id: "file-1", file_name: "current.csv", file_type: "csv" },
      { file_id: "file-2", file_name: "baseline.csv", file_type: "csv" },
    ];

    render(<DatasetDriftPanel fileId="file-1" files={otherFiles} />);

    await waitFor(() => {
      expect(getDatasetDrift).toHaveBeenCalledTimes(1);
    });

    getDatasetDrift.mockClear();
    fireEvent.click(screen.getByText("Compare Datasets"));

    // Should NOT call getDatasetDrift when no baseline file is selected in compare mode
    expect(getDatasetDrift).not.toHaveBeenCalled();
    expect(screen.getByText("Select a Baseline Dataset")).toBeInTheDocument();
  });

  it.each(["selected as target", "removed"])(
    "clears the comparison when the baseline is %s",
    async (change) => {
      getDatasetDrift.mockResolvedValue(mockReport);
      const files = [
        { file_id: "a", file_name: "a.csv", file_type: "csv" },
        { file_id: "b", file_name: "b.csv", file_type: "csv" },
      ];
      const { rerender } = render(<DatasetDriftPanel fileId="a" files={files} />);
      fireEvent.click(screen.getByText("Compare Datasets"));
      fireEvent.change(screen.getByRole("combobox"), { target: { value: "b" } });
      await waitFor(() => expect(screen.getByRole("combobox")).toHaveValue("b"));
      expect(getDatasetDrift).toHaveBeenLastCalledWith(
        "a",
        expect.objectContaining({ baseline_file_id: "b" }),
      );
      getDatasetDrift.mockClear();

      rerender(
        <DatasetDriftPanel
          fileId={change === "selected as target" ? "b" : "a"}
          files={change === "removed" ? [files[0]] : files}
        />,
      );
      expect(getDatasetDrift).not.toHaveBeenCalled();
      expect(screen.getByText("Select a Baseline Dataset")).toBeInTheDocument();
      rerender(<DatasetDriftPanel fileId="a" files={files} />);
      expect(screen.getByRole("combobox")).toHaveValue("");
      expect(getDatasetDrift).not.toHaveBeenCalled();
    },
  );

  it("keeps the latest dataset report when an older request finishes later", async () => {
    const first = deferred();
    const second = deferred();
    getDatasetDrift.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);

    const { rerender } = render(<DatasetDriftPanel fileId="file-a" files={[]} />);
    rerender(<DatasetDriftPanel fileId="file-b" files={[]} />);

    await act(async () => {
      second.resolve({ ...mockReport, dataset_drift_detected: false });
      await second.promise;
    });
    expect(screen.getByText("Distributions are Stable")).toBeInTheDocument();

    await act(async () => {
      first.resolve(mockReport);
      await first.promise;
    });
    expect(screen.getByText("Distributions are Stable")).toBeInTheDocument();
    expect(screen.queryByText("Dataset Drift Detected")).not.toBeInTheDocument();
    expect(getDatasetDrift.mock.calls.map(([id]) => id)).toEqual(["file-a", "file-b"]);
  });

  it("ignores an older request error while the new dataset is loading", async () => {
    const first = deferred();
    const second = deferred();
    getDatasetDrift.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);

    const { rerender } = render(<DatasetDriftPanel fileId="file-a" files={[]} />);
    rerender(<DatasetDriftPanel fileId="file-b" files={[]} />);

    await act(async () => {
      first.reject(new Error("Old request failed"));
      try {
        await first.promise;
      } catch {
        // The component handles this rejection.
      }
    });
    expect(screen.getByText("Analyzing...")).toBeInTheDocument();
    expect(screen.queryByText("Old request failed")).not.toBeInTheDocument();

    await act(async () => {
      second.resolve(mockReport);
      await second.promise;
    });
    expect(screen.getByText("Dataset Drift Detected")).toBeInTheDocument();
  });
});
