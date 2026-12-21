import { render, screen, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { RecoilRoot, useSetRecoilState } from "recoil";
import PreprocessData from "../PreprocessData";
import {
  getBackupStatus,
  getCovMatrix,
  revertDataset,
  transformData,
} from "../../../services/FileServices";
import { projectFiles } from "../../../shared/atoms";

vi.mock("../../../services/FileServices", () => ({
  getBackupStatus: vi.fn(),
  getCovMatrix: vi.fn(),
  revertDataset: vi.fn(),
  transformData: vi.fn(),
}));

vi.mock("../TransformationCreator", () => ({
  default: ({ features, onAdd }) => (
    <div>
      <span data-testid="features-list">{features.join(",")}</span>
      <button
        data-testid="mock-add-transformation"
        onClick={() =>
          onAdd({ feature: features[0] || "colA", transformation: "One Hot Encoding" })
        }
      >
        Mock Add Transformation
      </button>
    </div>
  ),
}));

const FILE_1 = {
  file_id: "file-1",
  file_name: "iris.csv",
  file_type: "csv",
  fields: ["age", "income"],
  error: false,
};

const FILE_2 = {
  file_id: "file-2",
  file_name: "housing.csv",
  file_type: "csv",
  fields: ["colA", "colB"],
  error: false,
};

const ERROR_FILE = {
  file_id: "file-err",
  file_name: "broken.csv",
  file_type: "csv",
  fields: [],
  error: true,
};

function renderPreprocessData({ fileId, updateFileList = vi.fn(), initialFiles = [] }) {
  return render(
    <RecoilRoot
      initializeState={({ set }) => {
        set(projectFiles, initialFiles);
      }}
    >
      <PreprocessData fileId={fileId} updateFileList={updateFileList} />
    </RecoilRoot>,
  );
}

describe("PreprocessData Component", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getBackupStatus.mockResolvedValue({ has_backup: false, backup_size_bytes: null });
  });

  it("passes empty features and never calls getCovMatrix when fileId is null or empty", () => {
    renderPreprocessData({ fileId: null, initialFiles: [FILE_1] });

    expect(getCovMatrix).not.toHaveBeenCalled();
    expect(screen.getByTestId("features-list")).toHaveTextContent("");
  });

  it("reads column names from projectFiles without calling getCovMatrix", () => {
    renderPreprocessData({ fileId: "file-1", initialFiles: [FILE_1, FILE_2] });

    expect(getCovMatrix).not.toHaveBeenCalled();
    expect(screen.getByTestId("features-list")).toHaveTextContent("age,income");
  });

  it("passes empty features when fileId is not present in projectFiles", () => {
    renderPreprocessData({ fileId: "missing-id", initialFiles: [FILE_1] });

    expect(getCovMatrix).not.toHaveBeenCalled();
    expect(screen.getByTestId("features-list")).toHaveTextContent("");
  });

  it("displays an error message when the selected file failed to parse columns", () => {
    renderPreprocessData({ fileId: "file-err", initialFiles: [ERROR_FILE] });

    expect(getCovMatrix).not.toHaveBeenCalled();
    expect(screen.getByText("Unable to load columns for this dataset.")).toBeTruthy();
    expect(screen.getByTestId("features-list")).toHaveTextContent("");
  });

  it("resets transformations and updates columns when fileId prop changes", async () => {
    const user = userEvent.setup();
    const updateFileList = vi.fn();

    const { rerender } = renderPreprocessData({
      fileId: "file-1",
      updateFileList,
      initialFiles: [FILE_1, FILE_2],
    });

    expect(screen.getByTestId("features-list")).toHaveTextContent("age,income");

    // Add a transformation
    await user.click(screen.getByTestId("mock-add-transformation"));

    const applyBtn = screen.getByRole("button", { name: /apply transformations/i });
    expect(applyBtn).toBeEnabled();

    // Change fileId to file-2
    rerender(
      <RecoilRoot
        initializeState={({ set }) => {
          set(projectFiles, [FILE_1, FILE_2]);
        }}
      >
        <PreprocessData fileId="file-2" updateFileList={updateFileList} />
      </RecoilRoot>,
    );

    await waitFor(() => {
      expect(applyBtn).toBeDisabled();
    });
    expect(screen.getByTestId("features-list")).toHaveTextContent("colA,colB");
    expect(getCovMatrix).not.toHaveBeenCalled();
  });

  it("reactively updates columns when projectFiles atom is refreshed", () => {
    let setFilesRef;
    function Wrapper() {
      setFilesRef = useSetRecoilState(projectFiles);
      return <PreprocessData fileId="file-1" updateFileList={vi.fn()} />;
    }

    render(
      <RecoilRoot
        initializeState={({ set }) => {
          set(projectFiles, [FILE_1]);
        }}
      >
        <Wrapper />
      </RecoilRoot>,
    );

    expect(screen.getByTestId("features-list")).toHaveTextContent("age,income");

    act(() => {
      setFilesRef([{ ...FILE_1, fields: ["income", "age_normalized"] }]);
    });

    expect(screen.getByTestId("features-list")).toHaveTextContent("income,age_normalized");
    expect(getCovMatrix).not.toHaveBeenCalled();
  });

  it("submits transformations and calls updateFileList on success", async () => {
    const user = userEvent.setup();
    const updateFileList = vi.fn();
    transformData.mockResolvedValueOnce({
      success: true,
      message: "Dataset preprocessed successfully",
    });

    renderPreprocessData({
      fileId: "file-1",
      updateFileList,
      initialFiles: [FILE_1],
    });

    await user.click(screen.getByTestId("mock-add-transformation"));
    await user.click(screen.getByRole("button", { name: /apply transformations/i }));

    await waitFor(() => {
      expect(transformData).toHaveBeenCalledWith("file-1", [
        { feature: "age", transformation: "One Hot Encoding" },
      ]);
      expect(updateFileList).toHaveBeenCalledTimes(1);
    });
  });

  it("shows error feedback and skips updateFileList when transformData returns success: false", async () => {
    const user = userEvent.setup();
    const updateFileList = vi.fn();
    getCovMatrix.mockResolvedValue({ data_types: { colA: "int64" } });
    transformData.mockResolvedValueOnce({
      success: false,
      message: "One-hot column already exists",
    });

    renderPreprocessData({
      fileId: "file-1",
      updateFileList,
      initialFiles: [FILE_1],
    });
    await waitFor(() => {
      expect(screen.getByTestId("mock-add-transformation")).toBeTruthy();
    });

    await user.click(screen.getByTestId("mock-add-transformation"));
    await user.click(screen.getByRole("button", { name: /apply transformations/i }));

    await waitFor(() => {
      expect(screen.getByText("One-hot column already exists")).toBeInTheDocument();
    });
    expect(screen.queryByText("Success")).not.toBeInTheDocument();
    expect(updateFileList).not.toHaveBeenCalled();
  });

  it("shows success feedback and calls updateFileList when transformData succeeds", async () => {
    const user = userEvent.setup();
    const updateFileList = vi.fn();
    getCovMatrix.mockResolvedValue({ data_types: { colA: "int64" } });
    transformData.mockResolvedValueOnce({
      success: true,
      message: "Dataset transformed successfully",
    });

    renderPreprocessData({
      fileId: "file-1",
      updateFileList,
      initialFiles: [FILE_1],
    });
    await waitFor(() => {
      expect(screen.getByTestId("mock-add-transformation")).toBeTruthy();
    });

    await user.click(screen.getByTestId("mock-add-transformation"));
    await user.click(screen.getByRole("button", { name: /apply transformations/i }));

    await waitFor(() => {
      expect(screen.getByText("Dataset transformed successfully")).toBeInTheDocument();
    });
    expect(updateFileList).toHaveBeenCalledTimes(1);
  });

  it("disables Revert to Backup when no backup exists and reverts after confirmation", async () => {
    const user = userEvent.setup();
    const updateFileList = vi.fn();
    getCovMatrix.mockResolvedValue({
      data_types: { colA: "int64", colB: "float64" },
    });
    getBackupStatus
      .mockResolvedValueOnce({ has_backup: true, backup_size_bytes: 512 })
      .mockResolvedValueOnce({ has_backup: false, backup_size_bytes: null });
    revertDataset.mockResolvedValueOnce({
      success: true,
      message: "Dataset reverted to pre-processed state successfully",
    });

    renderPreprocessData({
      fileId: "file-1",
      updateFileList,
      initialFiles: [FILE_1],
    });

    const revertBtn = await screen.findByRole("button", { name: /revert to backup/i });
    await waitFor(() => {
      expect(revertBtn).toBeEnabled();
    });

    await user.click(revertBtn);
    expect(screen.getByText(/revert dataset to backup\?/i)).toBeInTheDocument();

    const confirmBtn = screen.getByRole("button", { name: /^revert$/i });
    await user.click(confirmBtn);

    await waitFor(() => {
      expect(revertDataset).toHaveBeenCalledWith("file-1");
      expect(updateFileList).toHaveBeenCalledTimes(1);
    });
    expect(
      await screen.findByText("Dataset reverted to pre-processed state successfully"),
    ).toBeInTheDocument();
  }, 15000);

  it("keeps Revert to Backup disabled when backup-status reports has_backup false", async () => {
    getCovMatrix.mockResolvedValueOnce({
      data_types: { colA: "int64" },
    });
    getBackupStatus.mockResolvedValueOnce({ has_backup: false, backup_size_bytes: null });

    renderPreprocessData({
      fileId: "file-1",
      updateFileList: vi.fn(),
      initialFiles: [FILE_1],
    });

    const revertBtn = await screen.findByRole("button", { name: /revert to backup/i });
    await waitFor(() => {
      expect(getBackupStatus).toHaveBeenCalledWith("file-1");
    });
    expect(revertBtn).toBeDisabled();
  });
});
