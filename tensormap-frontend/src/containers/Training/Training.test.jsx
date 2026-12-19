import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { RecoilRoot } from "recoil";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import Training from "./Training";
import { formatLossLabel } from "../../constants/lossOptions";

vi.mock("../../services/ModelServices", () => ({
  download_code: vi.fn(),
  runModel: vi.fn(),
  resumeModelTraining: vi.fn(),
  getTrainingHistory: vi.fn(),
  updateTrainingConfig: vi.fn(),
  deleteModel: vi.fn(),
}));

const { getDatasetQualityReport } = vi.hoisted(() => ({ getDatasetQualityReport: vi.fn() }));

vi.mock("../../services/FileServices", () => ({
  getAllFiles: vi.fn(),
  getDatasetQualityReport,
}));

vi.mock("../../services/comparisonService", () => ({
  getTrainingJobs: vi.fn(),
}));

const mockSocket = vi.hoisted(() => ({
  connected: true,
  on: vi.fn(),
  off: vi.fn(),
  connect: vi.fn(),
  disconnect: vi.fn(),
}));

vi.mock("../../services/socketService", () => ({
  cancelJob: vi.fn(),
  getTrainingSocket: () => mockSocket,
}));

vi.mock("@/components/training/TrainingMetricsChart", () => ({
  default: ({ jobId, onInterrupted }) => (
    <>
      {jobId && <div data-testid="training-chart">{jobId}</div>}
      <button onClick={onInterrupted}>Simulate interrupted run</button>
    </>
  ),
}));
vi.mock("@/components/export/ExportPanel", () => ({ default: () => null }));
vi.mock("@/components/training/ReproducibilityDetails", () => ({ default: () => null }));

import {
  deleteModel,
  getTrainingHistory,
  runModel,
  updateTrainingConfig,
} from "../../services/ModelServices";
import { getAllFiles } from "../../services/FileServices";
import { getTrainingJobs } from "../../services/comparisonService";

const SAVED_MODEL = { id: 1, model_name: "demo", created_on: "2026-01-01T00:00:00Z" };
const CSV_FILE = { file_id: "file-1", file_name: "iris", file_type: "csv", fields: ["sepal"] };

function renderTraining() {
  return render(
    <RecoilRoot>
      <MemoryRouter initialEntries={["/workspace/p1/training"]}>
        <Routes>
          <Route path="/workspace/:projectId/training" element={<Training />} />
        </Routes>
      </MemoryRouter>
    </RecoilRoot>,
  );
}

// Radix Select triggers carry no accessible name from <Label>, so find them
// through the label text in the same field wrapper.
function selectTrigger(labelText) {
  return within(screen.getByText(labelText).parentElement).getByRole("combobox");
}

async function pickOption(user, labelText, optionText) {
  await user.click(selectTrigger(labelText));
  await user.click(await screen.findByRole("option", { name: optionText }));
}

async function selectSavedModel(user) {
  await user.click(await screen.findByRole("combobox"));
  await user.click(await screen.findByRole("option", { name: /demo/ }));
  await screen.findByText("Loss Function");
}

describe("Training page loss function", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getTrainingHistory.mockResolvedValue([SAVED_MODEL]);
    getAllFiles.mockResolvedValue([CSV_FILE]);
    updateTrainingConfig.mockResolvedValue({ success: true });
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    runModel.mockResolvedValue({ job_id: "job-1" });
    getTrainingJobs.mockResolvedValue({ data: { data: [] } });
  });

  it("groups the loss options under Classification and Regression", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    await user.click(selectTrigger("Loss Function"));

    const listbox = await screen.findByRole("listbox");
    const groups = within(listbox).getAllByRole("group");
    expect(groups).toHaveLength(2);
    expect(groups[0]).toHaveTextContent("Classification");
    expect(
      within(groups[0])
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual([
      "Sparse Categorical Crossentropy",
      "Categorical Crossentropy",
      "Binary Crossentropy",
    ]);
    expect(groups[1]).toHaveTextContent("Regression");
    expect(
      within(groups[1])
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual(["Mean Squared Error", "Mean Absolute Error", "Huber"]);
  });

  it("offers only the losses that fit the chosen problem type", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    const losses = async () => {
      await user.click(selectTrigger("Loss Function"));
      const options = within(await screen.findByRole("listbox")).getAllByRole("option");
      const names = options.map((o) => o.textContent);
      await user.keyboard("{Escape}");
      return names;
    };

    await pickOption(user, "Problem Type", "Multi class classification");
    expect(await losses()).toEqual([
      "Sparse Categorical Crossentropy",
      "Categorical Crossentropy",
      "Binary Crossentropy",
    ]);

    await pickOption(user, "Problem Type", "Linear Regression");
    expect(await losses()).toEqual(["Mean Squared Error", "Mean Absolute Error", "Huber"]);
  });

  it("filters metrics and clears an incompatible selection when the problem type changes", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    const metrics = async () => {
      await user.click(selectTrigger("Result Metrics"));
      const options = within(await screen.findByRole("listbox")).getAllByRole("option");
      const names = options.map((o) => o.textContent);
      await user.keyboard("{Escape}");
      return names;
    };

    await pickOption(user, "Problem Type", "Multi class classification");
    expect(await metrics()).toEqual(["Accuracy"]);
    await pickOption(user, "Result Metrics", "Accuracy");
    await pickOption(user, "Problem Type", "Image Classification");
    expect(selectTrigger("Result Metrics")).toHaveTextContent("Accuracy");
    expect(await metrics()).toEqual(["Accuracy"]);

    await pickOption(user, "Problem Type", "Linear Regression");
    expect(selectTrigger("Result Metrics")).toHaveTextContent("Select metric");
    expect(await metrics()).toEqual(["MSE"]);
  });

  it("preselects the default loss for the chosen problem type", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    expect(selectTrigger("Loss Function")).toHaveTextContent("Select loss function");

    await pickOption(user, "Problem Type", "Multi class classification");
    expect(selectTrigger("Loss Function")).toHaveTextContent("Sparse Categorical Crossentropy");

    await pickOption(user, "Problem Type", "Linear Regression");
    expect(selectTrigger("Loss Function")).toHaveTextContent("Mean Squared Error");
  });

  it("lets the user override the default and sends it when saving", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    await pickOption(user, "Dataset File", "iris.csv");
    await pickOption(user, "Problem Type", "Linear Regression");
    await pickOption(user, "Loss Function", "Huber");
    expect(selectTrigger("Loss Function")).toHaveTextContent("Huber");

    await pickOption(user, "Result Metrics", "MSE");
    await user.type(screen.getByPlaceholderText("Select from list or enter field name"), "sepal");
    await user.type(screen.getByPlaceholderText("Number of epochs"), "3");
    await user.type(screen.getByPlaceholderText("Batch size"), "16");
    await user.type(screen.getByPlaceholderText("e.g. 0.8"), "0.8");

    await user.click(screen.getByRole("button", { name: "Save Configuration" }));

    await waitFor(() => expect(updateTrainingConfig).toHaveBeenCalledTimes(1));
    expect(updateTrainingConfig.mock.calls[0][0]).toMatchObject({
      model_name: "demo",
      problem_type_id: 2,
      loss: "huber",
      metric: "mse",
    });
  });

  it("allows selecting balanced class weighting and passes it to updateTrainingConfig", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    await pickOption(user, "Dataset File", "iris.csv");
    await pickOption(user, "Problem Type", "Multi class classification");
    await pickOption(user, "Result Metrics", "Accuracy");
    await user.type(screen.getByPlaceholderText("Select from list or enter field name"), "species");
    await user.type(screen.getByPlaceholderText("Number of epochs"), "5");
    await user.type(screen.getByPlaceholderText("Batch size"), "32");
    await user.type(screen.getByPlaceholderText("e.g. 0.8"), "0.8");

    await pickOption(user, "Class Weighting", "Balanced (Inverse Frequency)");
    expect(selectTrigger("Class Weighting")).toHaveTextContent("Balanced (Inverse Frequency)");

    await user.click(screen.getByRole("button", { name: "Save Configuration" }));

    await waitFor(() => expect(updateTrainingConfig).toHaveBeenCalledTimes(1));
    expect(updateTrainingConfig.mock.calls[0][0]).toMatchObject({
      model_name: "demo",
      class_weight_mode: "balanced",
    });
  });
});

describe("Training page dataset quality gating", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getTrainingHistory.mockResolvedValue([SAVED_MODEL]);
    getAllFiles.mockResolvedValue([CSV_FILE]);
    updateTrainingConfig.mockResolvedValue({ success: true });
    runModel.mockResolvedValue({ job_id: "job-1" });
  });

  async function saveTrainingConfig(user) {
    await selectSavedModel(user);
    await pickOption(user, "Dataset File", "iris.csv");
    await pickOption(user, "Problem Type", "Multi class classification");
    await pickOption(user, "Result Metrics", "Accuracy");
    await user.type(screen.getByPlaceholderText("Select from list or enter field name"), "sepal");
    await user.type(screen.getByPlaceholderText("Number of epochs"), "3");
    await user.type(screen.getByPlaceholderText("Batch size"), "16");
    await user.type(screen.getByPlaceholderText("e.g. 0.8"), "0.8");
    await user.click(screen.getByRole("button", { name: "Save Configuration" }));
    await waitFor(() => expect(updateTrainingConfig).toHaveBeenCalledTimes(1));
  }

  it("keeps Train disabled while the matching saved configuration is being analyzed", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockReturnValue(new Promise(() => {}));
    renderTraining();
    await saveTrainingConfig(user);

    expect(await screen.findByRole("status")).toHaveTextContent("Analyzing the selected dataset");
    const trainButton = screen.getByRole("button", { name: "Checking dataset..." });
    expect(trainButton).toBeDisabled();
    await user.click(trainButton);
    expect(runModel).not.toHaveBeenCalled();
  });

  it("disables Train and does not start when the current report blocks training", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockResolvedValue({
      status: "blocked",
      can_train: false,
      issues: [{ code: "single_class_target", blocking: true, message: "Only one class" }],
    });
    renderTraining();
    await saveTrainingConfig(user);

    expect(await screen.findByText("Only one class")).toBeInTheDocument();
    const trainButton = screen.getByRole("button", { name: "Train" });
    expect(trainButton).toBeDisabled();
    await user.click(trainButton);
    expect(runModel).not.toHaveBeenCalled();
  });

  it("allows the existing training flow with a valid current report", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    renderTraining();
    await saveTrainingConfig(user);

    const trainButton = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(trainButton).toBeEnabled());
    expect(getDatasetQualityReport).toHaveBeenCalledWith(
      "file-1",
      "sepal",
      "1",
      80,
      expect.any(AbortSignal),
    );
    await user.click(trainButton);
    await waitFor(() => expect(runModel).toHaveBeenCalledWith("demo", "p1"));
  });

  it("clears the live run when switching models", async () => {
    const user = userEvent.setup();
    const other = { id: 2, model_name: "other", created_on: "2026-01-02T00:00:00Z" };
    getTrainingHistory.mockResolvedValue([SAVED_MODEL, other]);
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    renderTraining();
    await saveTrainingConfig(user);

    const train = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(train).toBeEnabled());
    await user.click(train);
    expect(await screen.findByTestId("training-chart")).toHaveTextContent("job-1");

    await user.click(screen.getAllByRole("combobox")[0]);
    await user.click(await screen.findByRole("option", { name: /other/ }));

    await waitFor(() => {
      expect(screen.queryByTestId("training-chart")).not.toBeInTheDocument();
    });
  });

  it("ignores a Train response that resolves after switching models", async () => {
    const user = userEvent.setup();
    const other = { id: 2, model_name: "other", created_on: "2026-01-02T00:00:00Z" };
    getTrainingHistory.mockResolvedValue([SAVED_MODEL, other]);
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    let resolveRun;
    runModel.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRun = resolve;
        }),
    );
    renderTraining();
    await saveTrainingConfig(user);

    const train = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(train).toBeEnabled());
    await user.click(train);

    await user.click(screen.getAllByRole("combobox")[0]);
    await user.click(await screen.findByRole("option", { name: /other/ }));
    await act(async () => {
      resolveRun({ job_id: "old-model-job" });
    });

    await waitFor(() => {
      expect(screen.queryByTestId("training-chart")).not.toBeInTheDocument();
    });
  });

  it("refreshes a failed run with its checkpoint without reloading the page", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    const run = { job_id: "job-1", status: "running" };
    getTrainingJobs.mockResolvedValue({ data: { data: [run] } });
    renderTraining();
    await saveTrainingConfig(user);
    const train = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(train).toBeEnabled());
    await user.click(train);
    await screen.findByText("running (live)");
    getTrainingJobs.mockResolvedValue({
      data: { data: [{ ...run, status: "failed", resumable: true, checkpoint_epoch: 2 }] },
    });
    await user.click(screen.getByRole("button", { name: "Simulate interrupted run" }));
    expect(await screen.findByRole("button", { name: "Resume from epoch 2" })).toBeEnabled();
    getTrainingJobs.mockResolvedValue({ data: { data: [] } });
  });

  it("limits regression monitors to loss, MSE and available validation metrics", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);
    await pickOption(user, "Problem Type", "Linear Regression");
    await pickOption(user, "Result Metrics", "MSE");
    await user.click(screen.getByLabelText("Early stopping"));
    const options = async () => {
      await user.click(screen.getByLabelText("Early stopping monitor"));
      const items = within(await screen.findByRole("listbox")).getAllByRole("option");
      await user.keyboard("{Escape}");
      return items.map((item) => item.textContent);
    };
    expect(await options()).toEqual(["loss", "mse"]);
    await user.type(screen.getByPlaceholderText("e.g. 0.8"), "0.8");
    expect(await options()).toEqual(["val_loss", "val_mse", "loss", "mse"]);
  });

  it("sends advanced training controls when they are set", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    renderTraining();
    await saveTrainingConfig(user);

    await user.type(screen.getByLabelText("Learning rate"), "0.001");
    await user.click(screen.getByLabelText("Early stopping"));
    await user.clear(screen.getByLabelText("Patience"));
    await user.type(screen.getByLabelText("Patience"), "2");

    const trainButton = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(trainButton).toBeEnabled());
    await user.click(trainButton);

    await waitFor(() =>
      expect(runModel).toHaveBeenCalledWith(
        "demo",
        "p1",
        expect.objectContaining({
          lr: 0.001,
          early_stopping: true,
          early_stopping_patience: 2,
        }),
      ),
    );
  });

  it("invalidates the report and training gate when the saved configuration is edited", async () => {
    const user = userEvent.setup();
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    renderTraining();
    await saveTrainingConfig(user);
    const trainButton = await screen.findByRole("button", { name: "Train" });
    await waitFor(() => expect(trainButton).toBeEnabled());

    await user.type(screen.getByPlaceholderText("Select from list or enter field name"), "_new");

    expect(trainButton).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent("Save the current training configuration");
    await user.click(trainButton);
    expect(runModel).not.toHaveBeenCalled();
  });

  it("does not accept an in-flight save as current after the form changes", async () => {
    const user = userEvent.setup();
    let resolveSave;
    updateTrainingConfig
      .mockImplementationOnce(() => new Promise((resolve) => (resolveSave = resolve)))
      .mockResolvedValue({ success: true });
    getDatasetQualityReport.mockResolvedValue({
      status: "clean",
      can_train: true,
      summary: { rows: 3, columns: 2, missing_values: 0 },
      issues: [],
    });
    renderTraining();
    await saveTrainingConfig(user);

    expect(screen.getByRole("button", { name: "Saving Configuration..." })).toBeDisabled();
    await user.type(screen.getByPlaceholderText("Select from list or enter field name"), "_new");
    expect(screen.getByRole("button", { name: "Saving Configuration..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Train" })).toBeDisabled();
    expect(updateTrainingConfig).toHaveBeenCalledTimes(1);

    resolveSave({ success: true });
    const saveButton = await screen.findByRole("button", { name: "Save Configuration" });
    expect(saveButton).toBeEnabled();
    expect(screen.getByRole("status")).toHaveTextContent("Save the current training configuration");
    expect(screen.getByRole("button", { name: "Train" })).toBeDisabled();

    await user.click(saveButton);
    await waitFor(() => expect(updateTrainingConfig).toHaveBeenCalledTimes(2));
    await waitFor(() =>
      expect(getDatasetQualityReport).toHaveBeenCalledWith(
        "file-1",
        "sepal_new",
        "1",
        80,
        expect.any(AbortSignal),
      ),
    );
  });

  it("supports Image Classification (problem type 3) with ZIP dataset and omits target_field", async () => {
    const user = userEvent.setup();
    const ZIP_FILE = {
      file_id: "zip-1",
      file_name: "flowers",
      file_type: "zip",
      fields: [],
    };
    getAllFiles.mockResolvedValue([CSV_FILE, ZIP_FILE]);
    getDatasetQualityReport.mockResolvedValue({
      status: "not_applicable",
      can_train: true,
      summary: { rows: 0, columns: 0, missing_values: 0 },
      issues: [
        {
          code: "tabular_analysis_not_applicable",
          severity: "info",
          columns: [],
          blocking: false,
          message:
            "Tabular quality checks do not apply to image archive datasets. The image loader will validate this dataset when training starts.",
        },
      ],
      limitations: [],
    });

    renderTraining();
    await selectSavedModel(user);

    await pickOption(user, "Dataset File", "flowers.zip");
    await pickOption(user, "Problem Type", "Image Classification");
    await pickOption(user, "Result Metrics", "Accuracy");

    const targetInput = screen.getByPlaceholderText(/Target classes inferred from ZIP folders/i);
    expect(targetInput).toBeDisabled();

    await user.type(screen.getByPlaceholderText("Number of epochs"), "4");
    await user.type(screen.getByPlaceholderText("Batch size"), "16");
    await user.type(screen.getByPlaceholderText("e.g. 0.8"), "0.8");

    await user.click(screen.getByRole("button", { name: "Save Configuration" }));

    await waitFor(() => expect(updateTrainingConfig).toHaveBeenCalledTimes(1));
    expect(updateTrainingConfig.mock.calls[0][0]).toMatchObject({
      model_name: "demo",
      file_id: "zip-1",
      problem_type_id: 3,
      target_field: null,
      loss: "sparse_categorical_crossentropy",
    });
    await waitFor(() =>
      expect(getDatasetQualityReport).toHaveBeenCalledWith(
        "zip-1",
        null,
        "3",
        80,
        expect.any(AbortSignal),
      ),
    );
    expect(await screen.findByText("Tabular quality checks do not apply")).toBeInTheDocument();
    expect(screen.queryByText(/0 rows/i)).not.toBeInTheDocument();
    expect(
      screen.queryByText(/Tabular quality checks do not apply to image archive datasets/i),
    ).not.toBeInTheDocument();
  });

  it("flags incompatible CSV dataset when Image Classification problem type is selected", async () => {
    const user = userEvent.setup();
    renderTraining();
    await selectSavedModel(user);

    await pickOption(user, "Dataset File", "iris.csv");
    await pickOption(user, "Problem Type", "Image Classification");

    expect(
      screen.getByText(/Image classification requires a ZIP image archive/i),
    ).toBeInTheDocument();
  });

  it("detaches socket listeners on unmount without disconnecting the shared socket", () => {
    mockSocket.off.mockClear();
    mockSocket.disconnect.mockClear();

    const { unmount } = renderTraining();
    unmount();

    expect(mockSocket.off).toHaveBeenCalledWith("connect", expect.any(Function));
    expect(mockSocket.off).toHaveBeenCalledWith("connect_error", expect.any(Function));
    expect(mockSocket.off).toHaveBeenCalledWith("disconnect", expect.any(Function));
    expect(mockSocket.disconnect).not.toHaveBeenCalled();
  });
});

describe("Training History loss label formatting", () => {
  const SUPPORTED_LOSS_CASES = [
    ["sparse_categorical_crossentropy", "Sparse Categorical Crossentropy"],
    ["categorical_crossentropy", "Categorical Crossentropy"],
    ["binary_crossentropy", "Binary Crossentropy"],
    ["mean_squared_error", "Mean Squared Error"],
    ["mean_absolute_error", "Mean Absolute Error"],
    ["huber", "Huber"],
  ];

  beforeEach(() => {
    vi.clearAllMocks();
    getAllFiles.mockResolvedValue([CSV_FILE]);
    getTrainingJobs.mockResolvedValue({ data: { data: [] } });
  });

  it("formats all supported classification and regression losses in the Training History table", async () => {
    const historyRows = [
      ...SUPPORTED_LOSS_CASES.map(([loss], idx) => ({
        id: idx + 1,
        model_name: `model_${idx + 1}`,
        created_on: "2026-01-01T00:00:00Z",
        epochs: 10,
        optimizer: "adam",
        metric: "accuracy",
        loss,
        batch_size: 32,
        training_split: 0.8,
      })),
      {
        id: 99,
        model_name: "model_custom_loss",
        created_on: "2026-01-01T00:00:00Z",
        epochs: 5,
        optimizer: "adam",
        metric: "accuracy",
        loss: "cosine_similarity",
        batch_size: 16,
        training_split: 0.8,
      },
      {
        id: 100,
        model_name: "model_unset_loss",
        created_on: "2026-01-01T00:00:00Z",
        epochs: null,
        optimizer: null,
        metric: null,
        loss: null,
        batch_size: null,
        training_split: null,
      },
    ];
    getTrainingHistory.mockResolvedValue(historyRows);

    renderTraining();

    const table = await screen.findByRole("table", { name: "Training history" });
    for (const [idx, [rawLoss, expectedLabel]] of SUPPORTED_LOSS_CASES.entries()) {
      const row = within(table)
        .getByText(`model_${idx + 1}`)
        .closest("tr");
      const cells = within(row).getAllByRole("cell");
      expect(cells[5]).toHaveTextContent(expectedLabel);
      expect(cells[5].textContent).not.toContain("_");
      expect(cells[5].textContent).not.toBe(rawLoss);
    }

    const customRow = within(table).getByText("model_custom_loss").closest("tr");
    expect(within(customRow).getAllByRole("cell")[5]).toHaveTextContent("Cosine Similarity");

    const unsetRow = within(table).getByText("model_unset_loss").closest("tr");
    expect(within(unsetRow).getAllByRole("cell")[5]).toHaveTextContent("-");
  });

  it("falls back cleanly for unmapped snake_case and empty values in formatLossLabel", () => {
    for (const [rawLoss, expectedLabel] of SUPPORTED_LOSS_CASES) {
      expect(formatLossLabel(rawLoss)).toBe(expectedLabel);
    }
    expect(formatLossLabel("SPARSE_CATEGORICAL_CROSSENTROPY")).toBe(
      "Sparse Categorical Crossentropy",
    );
    expect(formatLossLabel("log_cosh_loss")).toBe("Log Cosh Loss");
    expect(formatLossLabel("")).toBe("-");
    expect(formatLossLabel("   ")).toBe("-");
    expect(formatLossLabel(null)).toBe("-");
    expect(formatLossLabel(undefined)).toBe("-");
  });
});

describe("Training page model delete button", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getTrainingHistory.mockResolvedValue([SAVED_MODEL]);
    getAllFiles.mockResolvedValue([CSV_FILE]);
    deleteModel.mockResolvedValue({ success: true });
  });

  it("opens the confirm dialog instead of selecting the model, then deletes it", async () => {
    const user = userEvent.setup();
    renderTraining();

    await user.click(await screen.findByRole("combobox"));
    await user.click(await screen.findByLabelText(/^Delete demo/));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Delete model")).toBeInTheDocument();
    expect(screen.queryByText("Loss Function")).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(deleteModel).toHaveBeenCalledWith(1));
  });
});
