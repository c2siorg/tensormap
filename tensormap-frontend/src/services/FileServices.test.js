import { beforeEach, describe, expect, it, vi } from "vitest";
import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import { downloadCsvFile, getBackupStatus, revertDataset } from "./FileServices";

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

describe("getBackupStatus and revertDataset", () => {
  beforeEach(() => vi.clearAllMocks());

  it("fetches backup status for a dataset", async () => {
    axios.get.mockResolvedValue({
      data: {
        success: true,
        data: { has_backup: true, backup_size_bytes: 1024 },
      },
    });

    const status = await getBackupStatus("file-123");

    expect(axios.get).toHaveBeenCalledWith(`${urls.BACKEND_BACKUP_STATUS}file-123`);
    expect(status).toEqual({ has_backup: true, backup_size_bytes: 1024 });
  });

  it("posts to revert endpoint and returns API response", async () => {
    axios.post.mockResolvedValue({
      data: {
        success: true,
        message: "Dataset reverted to pre-processed state successfully",
        data: { file_id: "file-123", columns: ["a", "b"] },
      },
    });

    const res = await revertDataset("file-123");

    expect(axios.post).toHaveBeenCalledWith(`${urls.BACKEND_REVERT_DATA}file-123`);
    expect(res.success).toBe(true);
    expect(res.data.columns).toEqual(["a", "b"]);
  });
});
