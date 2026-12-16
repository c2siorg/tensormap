import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { RecoilRoot } from "recoil";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import DataUpload from "./DataUpload";
import { deleteFile, getAllFiles, uploadFile } from "../../services/FileServices";

vi.mock("../../services/FileServices", () => ({
  getAllFiles: vi.fn(),
  uploadFile: vi.fn(),
  deleteFile: vi.fn(),
  downloadCsvFile: vi.fn(),
}));

const renderDataUpload = () =>
  render(
    <RecoilRoot>
      <MemoryRouter initialEntries={["/projects/proj-1/upload"]}>
        <Routes>
          <Route path="/projects/:projectId/upload" element={<DataUpload />} />
        </Routes>
      </MemoryRouter>
    </RecoilRoot>,
  );

describe("DataUpload — replace and upload error handling", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("preserves existing dataset and shows error when replacement upload fails", async () => {
    getAllFiles.mockResolvedValue([
      { file_id: "file-old", file_name: "iris", file_type: "csv", fields: ["a", "b"], row_count: 10 },
    ]);
    uploadFile.mockRejectedValue(new Error("CSV contains duplicate column names"));

    const { container } = renderDataUpload();
    await screen.findByText("iris.csv");

    const fileInput = container.querySelector('input[type="file"]');
    const badFile = new File(["a,a\n1,2\n"], "bad.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByText("CSV contains duplicate column names")).toBeInTheDocument();
    });
    expect(deleteFile).not.toHaveBeenCalled();
  });

  it("uploads replacement before deleting previous dataset on success", async () => {
    const callOrder = [];
    getAllFiles
      .mockResolvedValueOnce([
        { file_id: "file-old", file_name: "old", file_type: "csv", fields: ["a"], row_count: 5 },
      ])
      .mockResolvedValueOnce([
        { file_id: "file-new", file_name: "new", file_type: "csv", fields: ["a", "b"], row_count: 8 },
      ]);
    uploadFile.mockImplementation(async () => {
      callOrder.push("upload");
      return true;
    });
    deleteFile.mockImplementation(async () => {
      callOrder.push("delete");
      return true;
    });

    const { container } = renderDataUpload();
    await screen.findByText("old.csv");

    const fileInput = container.querySelector('input[type="file"]');
    const newFile = new File(["a,b\n1,2\n"], "new.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [newFile] } });

    await waitFor(() => {
      expect(screen.getByText("Dataset replaced successfully")).toBeInTheDocument();
    });
    expect(callOrder).toEqual(["upload", "delete"]);
    expect(deleteFile).toHaveBeenCalledWith("file-old");
  });

  it("shows error feedback when initial upload returns false", async () => {
    getAllFiles.mockResolvedValue([]);
    uploadFile.mockResolvedValue(false);

    const { container } = renderDataUpload();
    await screen.findByText("Choose CSV File");

    const fileInput = container.querySelector('input[type="file"]');
    const file = new File(["a\n1\n"], "fail.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByText("Failed to upload file")).toBeInTheDocument();
    });
  });
});
