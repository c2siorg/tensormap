import { beforeEach, describe, expect, it, vi } from "vitest";
import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import { downloadCsvFile, uploadFile } from "./FileServices";

vi.mock("../shared/Axios");

describe("downloadCsvFile", () => {
  beforeEach(() => vi.clearAllMocks());

  it("requests the dataset download as a blob and reads its filename", async () => {
    const blob = new Blob(["feature,label\n1,yes\n"], { type: "text/csv" });
    axios.get.mockResolvedValue({
      data: blob,
      headers: { "content-disposition": "attachment; filename*=UTF-8''iris%20data.csv" },
    });

    const result = await downloadCsvFile("file-123");

    expect(axios.get).toHaveBeenCalledWith(`${urls.BACKEND_DOWNLOAD_FILE}file-123/download`, {
      responseType: "blob",
    });
    expect(result).toEqual({ blob, filename: "iris data.csv" });
  });
});

describe("uploadFile", () => {
  beforeEach(() => vi.clearAllMocks());

  it("returns true when the backend reports success", async () => {
    axios.post.mockResolvedValue({ data: { success: true } });
    const file = new File(["a,b\n1,2\n"], "sample.csv", { type: "text/csv" });

    await expect(uploadFile(file, "proj-1")).resolves.toBe(true);
  });

  it("throws when the backend returns success: false", async () => {
    axios.post.mockResolvedValue({ data: { success: false, message: "Invalid CSV" } });
    const file = new File(["bad"], "bad.csv", { type: "text/csv" });

    await expect(uploadFile(file, "proj-1")).rejects.toThrow("Invalid CSV");
  });
});
