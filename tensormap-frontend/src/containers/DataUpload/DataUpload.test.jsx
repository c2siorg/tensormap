import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { RecoilRoot } from "recoil";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import DataUpload from "./DataUpload";
import * as FileServices from "../../services/FileServices";

vi.mock("../../services/FileServices", () => ({
  getAllFiles: vi.fn(),
  uploadFile: vi.fn(),
  deleteFile: vi.fn(),
  downloadCsvFile: vi.fn(),
}));

describe("DataUpload replace flow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    FileServices.getAllFiles.mockResolvedValue([
      {
        file_id: "file-1",
        file_name: "existing",
        file_type: "csv",
        fields: ["a", "b"],
        row_count: 10,
      },
    ]);
  });

  it("keeps existing dataset when replacement upload fails", async () => {
    FileServices.uploadFile.mockRejectedValue(new Error("Invalid CSV"));

    const { container } = render(
      <RecoilRoot>
        <MemoryRouter initialEntries={["/projects/proj-1/upload"]}>
          <Routes>
            <Route path="/projects/:projectId/upload" element={<DataUpload />} />
          </Routes>
        </MemoryRouter>
      </RecoilRoot>,
    );

    await waitFor(() => expect(screen.getByText("existing.csv")).toBeInTheDocument());

    const replaceBtn = screen.getByRole("button", { name: /replace/i });
    fireEvent.click(replaceBtn);

    const fileInput = container.querySelector('input[type="file"]');
    const badFile = new File(["bad"], "bad.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    await waitFor(() => expect(FileServices.uploadFile).toHaveBeenCalledWith(badFile, "proj-1"));
    expect(FileServices.deleteFile).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getByText("Invalid CSV")).toBeInTheDocument());
  });
});
