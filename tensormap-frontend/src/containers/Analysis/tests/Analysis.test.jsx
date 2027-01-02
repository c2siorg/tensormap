import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import Analysis from "../Analysis";

vi.mock("@/services/ModelServices", async (importOriginal) => ({
  ...(await importOriginal()),
  getTrainingHistory: vi.fn(),
}));

vi.mock("@/shared/Axios", () => ({
  default: { get: vi.fn(), post: vi.fn() },
}));

vi.mock("@/components/analysis/ModelProfilePanel", () => ({
  default: ({ modelId }) => <div>Profile for model {modelId}</div>,
}));

vi.mock("@/services/comparisonService", () => ({
  getTrainingJobs: vi.fn(),
}));

vi.mock("@/components/analysis/AnalysisDashboard", () => ({
  default: ({ jobId }) => <div data-testid="analysis-dashboard">AnalysisDashboard: {jobId}</div>,
}));

vi.mock("@/components/comparison", () => ({
  ComparisonDashboard: ({ modelName }) => (
    <div data-testid="comparison-dashboard">ComparisonDashboard: {modelName}</div>
  ),
}));

vi.mock("@/components/export/ExportPanel", () => ({
  default: ({ jobId, modelName }) => (
    <div data-testid="export-panel">
      ExportPanel: {jobId} ({modelName})
    </div>
  ),
}));

vi.mock("@/components/training/ReproducibilityDetails", () => ({
  default: ({ jobId }) => (
    <div data-testid="reproducibility-details">ReproducibilityDetails: {jobId}</div>
  ),
}));

import { getTrainingHistory } from "@/services/ModelServices";
import { getTrainingJobs } from "@/services/comparisonService";
import axios from "@/shared/Axios";

function renderAnalysis(initialUrl = "/workspace/proj-1/analysis", links = null) {
  return render(
    <MemoryRouter initialEntries={[initialUrl]}>
      {links}
      <Routes>
        <Route path="/workspace/:projectId/analysis" element={<Analysis />} />
      </Routes>
    </MemoryRouter>,
  );
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

const baseline = { id: 1, model_name: "baseline_model" };
const candidate = { id: 2, model_name: "Candidate" };
const variant = { id: 3, model_name: "Variant" };
const canvas = { nodes: [{ id: "input" }], edges: [] };
const savedGraphResponse = (graph = canvas) => ({ data: { success: true, data: { graph } } });
const comparisonResponse = (overrides) => ({
  data: {
    success: true,
    data: {
      summary: {
        valid_a: true,
        valid_b: true,
        complete_a: true,
        complete_b: true,
        total_params_a: 0,
        total_params_b: 100,
        total_params_delta: 100,
        flops_a: 20,
        flops_b: 10,
        flops_delta: -10,
        size_bytes_a: 0,
        size_bytes_b: 400,
        size_bytes_delta: 400,
        layer_count_a: 2,
        layer_count_b: 2,
        layer_count_delta: 0,
        ...overrides,
      },
    },
  },
});

async function selectComparisonModel(user, name) {
  await user.click(screen.getByRole("combobox", { name: "Select model to compare" }));
  await user.click(await screen.findByRole("option", { name }));
}

describe("Analysis & Compare Container Page", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders empty state when project has no models", async () => {
    vi.mocked(getTrainingHistory).mockResolvedValue([]);

    renderAnalysis();

    await waitFor(() => {
      expect(screen.getByText(/No models found in this project/i)).toBeInTheDocument();
    });
  });

  it("auto-selects completed run, mounts AnalysisDashboard, Export/Reproducibility, and Comparison tabs", async () => {
    const user = userEvent.setup();
    vi.mocked(getTrainingHistory).mockResolvedValue([
      { id: 1, model_name: "iris_clf", epochs: 10, training_split: 80 },
    ]);
    vi.mocked(getTrainingJobs).mockResolvedValue({
      data: {
        success: true,
        data: [
          {
            job_id: "job-running-1",
            model_id: 1,
            status: "running",
            started_at: "2026-11-24T10:00:00Z",
            completed_at: null,
          },
          {
            job_id: "job-done-2",
            model_id: 1,
            status: "completed",
            started_at: "2026-11-23T10:00:00Z",
            completed_at: "2026-11-23T10:02:00Z",
          },
        ],
      },
    });

    renderAnalysis();

    await waitFor(() => {
      expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent(
        "AnalysisDashboard: job-done-2",
      );
    });

    await user.click(screen.getByRole("tab", { name: /Export & Reproducibility/i }));
    await waitFor(() => {
      expect(screen.getByTestId("export-panel")).toHaveTextContent(
        "ExportPanel: job-done-2 (iris_clf)",
      );
      expect(screen.getByTestId("reproducibility-details")).toHaveTextContent(
        "ReproducibilityDetails: job-done-2",
      );
    });

    await user.click(screen.getByRole("tab", { name: /Compare Runs/i }));
    await waitFor(() => {
      expect(screen.getByTestId("comparison-dashboard")).toHaveTextContent(
        "ComparisonDashboard: iris_clf",
      );
    });
  });

  it("shows non-completed notice when selected ?jobId is still running", async () => {
    vi.mocked(getTrainingHistory).mockResolvedValue([
      { id: 1, model_name: "iris_clf", epochs: 10, training_split: 80 },
    ]);
    vi.mocked(getTrainingJobs).mockResolvedValue({
      data: {
        success: true,
        data: [
          {
            job_id: "job-running-1",
            model_id: 1,
            status: "running",
            started_at: "2026-11-24T10:00:00Z",
            completed_at: null,
          },
        ],
      },
    });

    renderAnalysis("/workspace/proj-1/analysis?model=iris_clf&jobId=job-running-1");

    await waitFor(() => {
      expect(screen.getByText(/Run not completed/i)).toBeInTheDocument();
    });
    expect(screen.queryByTestId("analysis-dashboard")).not.toBeInTheDocument();
  });

  it("shows empty runs message when model has no training jobs", async () => {
    vi.mocked(getTrainingHistory).mockResolvedValue([
      { id: 1, model_name: "iris_clf", epochs: 10, training_split: 80 },
    ]);
    vi.mocked(getTrainingJobs).mockResolvedValue({
      data: { success: true, data: [] },
    });

    renderAnalysis();

    await waitFor(() => {
      expect(screen.getByText(/No training runs found for/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Go to Training/i })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Go to Tuning/i })).toBeInTheDocument();
    });
  });

  it("changing run or model updates views without reloading models or unmounting", async () => {
    const user = userEvent.setup();
    vi.mocked(getTrainingHistory).mockResolvedValue([
      { id: 1, model_name: "iris_clf", epochs: 10, training_split: 80 },
      { id: 2, model_name: "mnist_cnn", epochs: 5, training_split: 80 },
    ]);
    vi.mocked(getTrainingJobs).mockImplementation(async (modelName) => {
      if (modelName === "iris_clf") {
        return {
          data: {
            success: true,
            data: [
              { job_id: "job-1111", model_id: 1, status: "completed", started_at: null },
              { job_id: "job-2222", model_id: 1, status: "completed", started_at: null },
            ],
          },
        };
      }
      return {
        data: {
          success: true,
          data: [{ job_id: "job-3333", model_id: 2, status: "completed", started_at: null }],
        },
      };
    });

    renderAnalysis();

    await waitFor(() => {
      expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent(
        "AnalysisDashboard: job-1111",
      );
    });
    expect(getTrainingHistory).toHaveBeenCalledTimes(1);
    expect(getTrainingJobs).toHaveBeenCalledTimes(1);

    // Switch training run via selector (updates searchParams without refetching models or jobs)
    await user.click(screen.getByRole("combobox", { name: /Select training run/i }));
    await user.click(await screen.findByRole("option", { name: /job-2222/i }));

    await waitFor(() => {
      expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent(
        "AnalysisDashboard: job-2222",
      );
    });
    expect(screen.queryByText(/Loading models\.\.\./i)).not.toBeInTheDocument();
    expect(getTrainingHistory).toHaveBeenCalledTimes(1);
    expect(getTrainingJobs).toHaveBeenCalledTimes(1);

    // Switch model via selector (fetches jobs once for new model, never refetches models)
    await user.click(screen.getByRole("combobox", { name: /Select model for analysis/i }));
    await user.click(await screen.findByRole("option", { name: "mnist_cnn" }));

    await waitFor(() => {
      expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent(
        "AnalysisDashboard: job-3333",
      );
    });
    expect(screen.queryByText(/Loading models\.\.\./i)).not.toBeInTheDocument();
    expect(getTrainingHistory).toHaveBeenCalledTimes(1);
    expect(getTrainingJobs).toHaveBeenCalledWith("mnist_cnn");
  });

  it("ignores runs returned for a previously selected model", async () => {
    const user = userEvent.setup();
    const first = deferred();
    const second = deferred();
    vi.mocked(getTrainingHistory).mockResolvedValue([
      { id: 1, model_name: "model_a" },
      { id: 2, model_name: "model_b" },
    ]);
    vi.mocked(getTrainingJobs).mockImplementation((modelName) =>
      modelName === "model_a" ? first.promise : second.promise,
    );

    renderAnalysis();
    await waitFor(() => expect(getTrainingJobs).toHaveBeenCalledWith("model_a"));
    await user.click(screen.getByRole("combobox", { name: /Select model for analysis/i }));
    await user.click(await screen.findByRole("option", { name: "model_b" }));
    await waitFor(() => expect(getTrainingJobs).toHaveBeenCalledWith("model_b"));

    await act(async () => {
      second.resolve({
        data: { data: [{ job_id: "job-bbbb", status: "completed", started_at: null }] },
      });
      await second.promise;
    });
    expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent("job-bbbb");

    await act(async () => {
      first.resolve({
        data: { data: [{ job_id: "job-aaaa", status: "completed", started_at: null }] },
      });
      await first.promise;
    });
    expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent("job-bbbb");
    expect(screen.queryByText(/job-aaaa/i)).not.toBeInTheDocument();
  });

  it("clears an in-flight run selection when the next project has no models", async () => {
    const user = userEvent.setup();
    const previous = deferred();
    const next = deferred();
    vi.mocked(getTrainingHistory)
      .mockResolvedValueOnce([{ id: 1, model_name: "model_a" }])
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([{ id: 2, model_name: "model_b" }]);
    vi.mocked(getTrainingJobs)
      .mockReturnValueOnce(previous.promise)
      .mockReturnValueOnce(next.promise);

    renderAnalysis(
      "/workspace/proj-1/analysis",
      <>
        <Link to="/workspace/proj-empty/analysis">Empty project</Link>
        <Link to="/workspace/proj-2/analysis">Next project</Link>
      </>,
    );
    expect(await screen.findByText("Loading runs...")).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "Empty project" }));
    expect(await screen.findByText("No models found in this project")).toBeInTheDocument();
    expect(screen.queryByText("Loading runs...")).not.toBeInTheDocument();

    await act(async () => {
      previous.resolve({
        data: { data: [{ job_id: "job-aaaa", status: "completed", started_at: null }] },
      });
      await previous.promise;
    });

    await user.click(screen.getByRole("link", { name: "Next project" }));
    await waitFor(() => expect(getTrainingJobs).toHaveBeenLastCalledWith("model_b"));
    expect(screen.queryByTestId("analysis-dashboard")).not.toBeInTheDocument();
    expect(screen.getByText("Loading runs...")).toBeInTheDocument();

    await act(async () => {
      next.resolve({
        data: { data: [{ job_id: "job-bbbb", status: "completed", started_at: null }] },
      });
      await next.promise;
    });
    expect(screen.getByTestId("analysis-dashboard")).toHaveTextContent("job-bbbb");
  });
});

describe("Saved architecture comparison", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    getTrainingHistory.mockResolvedValue([baseline, candidate, variant]);
    getTrainingJobs.mockResolvedValue({ data: { data: [] } });
    axios.get.mockResolvedValue(savedGraphResponse());
    axios.post.mockResolvedValue(comparisonResponse());
  });

  it("compares two saved models with no training runs, using project-scoped graphs and signed deltas", async () => {
    const user = userEvent.setup();
    const candidateGraph = { nodes: [{ id: "input" }, { id: "dense" }], edges: [] };
    axios.get
      .mockResolvedValueOnce(savedGraphResponse())
      .mockResolvedValueOnce(savedGraphResponse(candidateGraph));
    renderAnalysis();
    expect(await screen.findByText("No runs recorded")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Model Profile" }));
    expect(screen.getByText("Profile for model 1")).toBeInTheDocument();
    expect(axios.get).not.toHaveBeenCalled();

    await user.click(screen.getByRole("combobox", { name: "Select model to compare" }));
    expect(screen.queryByRole("option", { name: baseline.model_name })).not.toBeInTheDocument();
    await user.click(await screen.findByRole("option", { name: candidate.model_name }));

    const table = await screen.findByRole("table", { name: "Architecture comparison metrics" });
    expect(screen.getByRole("status")).toHaveTextContent("Architecture comparison ready.");
    expect(screen.getByRole("region", { name: "Architecture comparison results" })).toHaveAttribute(
      "tabindex",
      "0",
    );
    expect(
      within(table).getByRole("columnheader", { name: "Baseline (baseline_model)" }),
    ).toBeInTheDocument();
    expect(
      within(table).getByRole("columnheader", { name: "Candidate (Candidate)" }),
    ).toBeInTheDocument();
    for (const [metric, values] of [
      ["Total parameters", ["0", "100", "+100"]],
      ["Estimated FLOPs", ["20", "10", "-10"]],
      ["Float32 weight size (bytes)", ["0", "400", "+400"]],
      ["Graph nodes", ["2", "2", "0"]],
    ]) {
      const row = within(table).getByRole("rowheader", { name: metric }).closest("tr");
      expect(
        within(row)
          .getAllByRole("cell")
          .map((cell) => cell.textContent),
      ).toEqual(values);
    }
    const config = { params: { project_id: "proj-1" }, signal: expect.any(AbortSignal) };
    expect(axios.get).toHaveBeenNthCalledWith(1, "/model/baseline_model/graph", config);
    expect(axios.get).toHaveBeenNthCalledWith(2, "/model/Candidate/graph", config);
    expect(axios.post).toHaveBeenCalledWith(
      "/layers/compare-graphs",
      { graph_a: { canvas }, graph_b: { canvas: candidateGraph } },
      { signal: expect.any(AbortSignal) },
    );
  });

  it("explains why comparison is unavailable when the project has one model", async () => {
    const user = userEvent.setup();
    getTrainingHistory.mockResolvedValue([baseline]);
    renderAnalysis();
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));

    expect(screen.getByText(/Save another model in this project/)).toBeInTheDocument();
    expect(
      screen.queryByRole("combobox", { name: "Select model to compare" }),
    ).not.toBeInTheDocument();
    expect(axios.get).not.toHaveBeenCalled();
  });

  it.each([
    [404, 'No saved architecture graph is available for "Candidate".'],
    [503, 'Could not load the architecture graph for "Candidate".'],
  ])(
    "handles a graph request with status %s without submitting a partial pair",
    async (status, message) => {
      const user = userEvent.setup();
      const pending = deferred();
      axios.get
        .mockReturnValueOnce(pending.promise)
        .mockRejectedValueOnce(
          Object.assign(new Error("Graph request failed"), { response: { status } }),
        );
      renderAnalysis();
      await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
      await selectComparisonModel(user, candidate.model_name);

      expect(await screen.findByRole("alert")).toHaveTextContent(message);
      expect(axios.get.mock.calls[0][1].signal.aborted).toBe(true);
      await act(async () => pending.resolve(savedGraphResponse()));
      expect(axios.post).not.toHaveBeenCalled();
      expect(screen.queryByText("Comparing architectures...")).not.toBeInTheDocument();
    },
  );

  it("keeps complete estimates and hides invalid or incomplete estimates and deltas", async () => {
    const user = userEvent.setup();
    axios.post.mockResolvedValue(comparisonResponse({ complete_a: false, valid_b: false }));
    renderAnalysis();
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await selectComparisonModel(user, candidate.model_name);

    expect(await screen.findByRole("note")).toHaveTextContent("invalid or incomplete");
    let row = screen.getByRole("row", { name: /Total parameters/ });
    expect(
      within(row)
        .getAllByRole("cell")
        .map((cell) => cell.textContent),
    ).toEqual(["—", "—", "—"]);

    axios.post.mockResolvedValue(comparisonResponse({ complete_b: false }));
    await selectComparisonModel(user, variant.model_name);
    await screen.findByRole("columnheader", { name: "Candidate (Variant)" });
    row = screen.getByRole("row", { name: /Total parameters/ });
    expect(
      within(row)
        .getAllByRole("cell")
        .map((cell) => cell.textContent),
    ).toEqual(["0", "—", "—"]);
  });

  it.each([
    ["a failed request", () => axios.post.mockRejectedValueOnce(new Error("Network error"))],
    [
      "a malformed response",
      () => axios.post.mockResolvedValueOnce(comparisonResponse({ total_params_b: null })),
    ],
  ])("retries the same pair after %s", async (_description, mockFailure) => {
    const user = userEvent.setup();
    mockFailure();
    renderAnalysis();
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await selectComparisonModel(user, candidate.model_name);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not compare the saved architectures.",
    );
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.getByText("Profile for model 1")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry comparison" }));
    expect(screen.getByRole("combobox", { name: "Select model to compare" })).toHaveFocus();
    expect(
      await screen.findByRole("columnheader", { name: "Candidate (Candidate)" }),
    ).toBeInTheDocument();
    expect(axios.post).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("ignores superseded responses and discards the result when the baseline changes", async () => {
    const user = userEvent.setup();
    const previous = deferred();
    axios.post.mockReturnValueOnce(previous.promise);
    renderAnalysis();
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await selectComparisonModel(user, candidate.model_name);
    await waitFor(() => expect(axios.post).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("status")).toHaveTextContent("Comparing architectures...");
    const { signal } = axios.post.mock.calls[0][2];

    await selectComparisonModel(user, variant.model_name);
    expect(signal.aborted).toBe(true);
    expect(
      await screen.findByRole("columnheader", { name: "Candidate (Variant)" }),
    ).toBeInTheDocument();
    await act(async () => {
      previous.resolve(comparisonResponse({ total_params_b: 999 }));
    });
    expect(screen.queryByText("999")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("columnheader", { name: "Candidate (Candidate)" }),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("combobox", { name: "Select model for analysis" }));
    await user.click(await screen.findByRole("option", { name: variant.model_name }));
    expect(screen.getByText("Profile for model 3")).toBeInTheDocument();
    expect(
      screen.queryByRole("table", { name: "Architecture comparison metrics" }),
    ).not.toBeInTheDocument();
    expect(axios.post).toHaveBeenCalledTimes(2);
  });

  it("clears an in-flight graph load when the candidate is deselected", async () => {
    const user = userEvent.setup();
    const pending = deferred();
    getTrainingHistory.mockResolvedValue([baseline, { ...candidate, model_name: "None" }]);
    axios.get.mockReturnValueOnce(pending.promise);
    renderAnalysis();
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await selectComparisonModel(user, "None");
    expect(axios.get).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("combobox", { name: "Select model to compare" })).toHaveTextContent(
      "None",
    );
    const { signal } = axios.get.mock.calls[0][1];

    await user.click(screen.getByRole("button", { name: "Clear comparison" }));
    expect(screen.getByRole("combobox", { name: "Select model to compare" })).toHaveFocus();
    expect(signal.aborted).toBe(true);
    await act(async () => pending.resolve(savedGraphResponse()));
    expect(axios.post).not.toHaveBeenCalled();
    expect(screen.queryByText("Comparing architectures...")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps the project selection scoped and ignores a previous project's comparison failure", async () => {
    const user = userEvent.setup();
    const previous = deferred();
    const nextModels = deferred();
    axios.post.mockReturnValueOnce(previous.promise);
    getTrainingHistory
      .mockResolvedValueOnce([baseline, candidate])
      .mockReturnValueOnce(nextModels.promise);
    renderAnalysis(
      "/workspace/proj-1/analysis",
      <Link to="/workspace/proj-2/analysis">Switch project</Link>,
    );
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await selectComparisonModel(user, candidate.model_name);
    await waitFor(() => expect(axios.post).toHaveBeenCalledTimes(1));
    const { signal } = axios.post.mock.calls[0][2];

    await user.click(screen.getByRole("link", { name: "Switch project" }));
    expect(signal.aborted).toBe(true);
    expect(screen.getByText("Loading models...")).toBeInTheDocument();
    expect(screen.queryByText("Profile for model 1")).not.toBeInTheDocument();
    await act(async () => nextModels.resolve([{ id: 4, model_name: "next_baseline" }, variant]));
    expect(screen.getByText("Profile for model 4")).toBeInTheDocument();
    await selectComparisonModel(user, variant.model_name);
    expect(
      await screen.findByRole("columnheader", { name: "Baseline (next_baseline)" }),
    ).toBeInTheDocument();
    expect(axios.get).toHaveBeenLastCalledWith("/model/Variant/graph", {
      params: { project_id: "proj-2" },
      signal: expect.any(AbortSignal),
    });
    await act(async () => previous.reject(new Error("Old project request failed")));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("ignores model lists returned after leaving the project", async () => {
    const user = userEvent.setup();
    const previous = deferred();
    getTrainingHistory
      .mockReturnValueOnce(previous.promise)
      .mockResolvedValueOnce([{ id: 4, model_name: "next_baseline" }, variant]);
    renderAnalysis(
      "/workspace/proj-1/analysis",
      <Link to="/workspace/proj-2/analysis">Switch project</Link>,
    );
    expect(screen.getByText("Loading models...")).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "Switch project" }));
    await user.click(await screen.findByRole("tab", { name: "Model Profile" }));
    await act(async () => previous.resolve([baseline, candidate]));

    expect(screen.getByText("Profile for model 4")).toBeInTheDocument();
    await user.click(screen.getByRole("combobox", { name: "Select model to compare" }));
    expect(await screen.findByRole("option", { name: variant.model_name })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: candidate.model_name })).not.toBeInTheDocument();
  });
});
