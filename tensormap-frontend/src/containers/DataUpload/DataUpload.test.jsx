import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { RecoilRoot } from "recoil";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import DataUpload from "./DataUpload";

vi.mock("../../services/FileServices", () => ({
  getAllFiles: vi.fn(),
  uploadFile: vi.fn(),
  deleteFile: vi.fn(),
  downloadCsvFile: vi.fn(),
  getDatasetQualityReport: vi.fn(),
}));

import { getAllFiles, uploadFile, deleteFile } from "../../services/FileServices";

const EXISTING_FILE = {
  file_id: "file-1",
  file_name: "iris",
  file_type: "csv",
  fields: ["sepal_length", "sepal_width", "target"],
  row_count: 150,
};

function renderDataUpload() {
  return render(
    <RecoilRoot>
      <MemoryRouter initialEntries={["/workspace/p1/dataset"]}>
        <Routes>
          <Route path="/workspace/:projectId/dataset" element={<DataUpload />} />
        </Routes>
      </MemoryRouter>
    </RecoilRoot>,
  );
}

async function pickReplacementFile(container) {
  await screen.findByText("iris.csv");
  const input = container.querySelector('input[type="file"]');
  const file = new File(["a,a\n1,2\n"], "duplicate_columns.csv", { type: "text/csv" });
  fireEvent.change(input, { target: { files: [file] } });
}

describe("DataUpload replace flow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getAllFiles.mockResolvedValue([EXISTING_FILE]);
  });

  it("keeps the existing dataset when the replacement upload fails", async () => {
    uploadFile.mockRejectedValue(new Error("CSV contains duplicate column names: 'a'."));
    const { container } = renderDataUpload();

    await pickReplacementFile(container);

    await waitFor(() => expect(uploadFile).toHaveBeenCalledTimes(1));
    await screen.findByText(/duplicate column names/);
    expect(deleteFile).not.toHaveBeenCalled();
    expect(screen.getByText("iris.csv")).toBeInTheDocument();
  });

  it("uploads the replacement before deleting the existing dataset", async () => {
    const calls = [];
    uploadFile.mockImplementation(async () => {
      calls.push("upload");
    });
    deleteFile.mockImplementation(async () => {
      calls.push("delete");
    });
    const { container } = renderDataUpload();

    await pickReplacementFile(container);

    await waitFor(() => expect(deleteFile).toHaveBeenCalledTimes(1));
    expect(calls).toEqual(["upload", "delete"]);
    expect(deleteFile).toHaveBeenCalledWith("file-1");
  });
});

describe("DataUpload remove confirmation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getAllFiles.mockResolvedValue([EXISTING_FILE]);
  });

  it("does not delete until the confirmation dialog is confirmed", async () => {
    const user = userEvent.setup();
    deleteFile.mockResolvedValue({});
    renderDataUpload();

    await user.click(await screen.findByRole("button", { name: "Remove" }));

    // the file must still be untouched while the dialog is open
    expect(deleteFile).not.toHaveBeenCalled();
    expect(await screen.findByText(/cannot be retrained/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(deleteFile).not.toHaveBeenCalled();
    expect(screen.getByText("iris.csv")).toBeInTheDocument();
  });

  it("deletes the dataset after confirmation", async () => {
    const user = userEvent.setup();
    deleteFile.mockResolvedValue({});
    renderDataUpload();

    await user.click(await screen.findByRole("button", { name: "Remove" }));
    // two Remove buttons exist once the dialog opens: card action + dialog confirm
    const buttons = screen.getAllByRole("button", { name: "Remove" });
    await user.click(buttons[buttons.length - 1]);

    await waitFor(() => expect(deleteFile).toHaveBeenCalledWith("file-1"));
  });
});
