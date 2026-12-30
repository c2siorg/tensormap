import { beforeEach, describe, expect, it, vi } from "vitest";
import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import {
  downloadCsvFile,
  getBackupStatus,
  revertDataset,
  transformData,
  uploadFile,
} from "./FileServices";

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

describe("transformData", () => {
  beforeEach(() => vi.clearAllMocks());

  it("returns resp.data when resp.data.success is true", async () => {
    const payload = { success: true, message: "Dataset transformed" };
    axios.post.mockResolvedValue({ data: payload });

    await expect(transformData("file-1", [{ feature: "a" }])).resolves.toEqual(payload);
  });

  it("rejects with backend message when resp.data.success is false", async () => {
    axios.post.mockResolvedValue({
      data: { success: false, message: "Cannot drop the last column" },
    });

    await expect(transformData("file-1", [{ feature: "a" }])).rejects.toThrow(
      "Cannot drop the last column",
    );
  });
});

describe("uploadFile", () => {
  beforeEach(() => vi.clearAllMocks());

  it("returns true when resp.data.success is true", async () => {
    axios.post.mockResolvedValue({ data: { success: true, message: "Uploaded" } });
    const file = new File(["a,b\n1,2\n"], "test.csv", { type: "text/csv" });

    await expect(uploadFile(file, "proj-1")).resolves.toBe(true);
  });

  it("rejects with backend message when resp.data.success is false", async () => {
    axios.post.mockResolvedValue({
      data: { success: false, message: "CSV contains duplicate column names" },
    });
    const file = new File(["a,a\n1,2\n"], "dup.csv", { type: "text/csv" });

    await expect(uploadFile(file, "proj-1")).rejects.toThrow("CSV contains duplicate column names");
  });

  it("rejects with backend message when axios.post rejects with 4xx/5xx response", async () => {
    axios.post.mockRejectedValue({
      response: { data: { message: "Unsupported file format" } },
    });
    const file = new File(["bad"], "bad.txt", { type: "text/plain" });

    await expect(uploadFile(file, "proj-1")).rejects.toThrow("Unsupported file format");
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
