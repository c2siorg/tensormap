import { beforeEach, describe, expect, it, vi } from "vitest";
import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import { getAllProjects } from "./ProjectServices";
import { getAllFiles } from "./FileServices";
import { getAllModels, getTrainingHistory } from "./ModelServices";

vi.mock("../shared/Axios");

// Serves `total` rows the way the list endpoints do: offset/limit pages plus a pagination block.
const serve = (total, maxLimit = 100) => {
  axios.get.mockImplementation((_url, { params }) => {
    const limit = Math.min(params.limit, maxLimit);
    const data = Array.from(
      { length: Math.max(0, Math.min(limit, total - params.offset)) },
      (_, i) => ({
        id: params.offset + i,
      }),
    );
    return Promise.resolve({
      data: { success: true, data, pagination: { total, offset: params.offset, limit } },
    });
  });
};

describe("list services fetch every page", () => {
  beforeEach(() => vi.clearAllMocks());

  it("getAllProjects returns all 230 projects, not just the first page", async () => {
    serve(230);
    const resp = await getAllProjects();
    expect(resp.data.success).toBe(true);
    expect(resp.data.data).toHaveLength(230);
    expect(axios.get).toHaveBeenCalledTimes(3);
  });

  it.each([
    ["getAllFiles", () => getAllFiles("p1"), urls.BACKEND_GET_ALL_FILES],
    ["getAllModels", () => getAllModels("p1"), urls.BACKEND_GET_ALL_MODELS],
    ["getTrainingHistory", () => getTrainingHistory("p1"), urls.BACKEND_GET_TRAINING_HISTORY],
  ])("%s returns every row and keeps the project filter", async (_name, call, url) => {
    serve(120);
    const rows = await call();
    expect(rows).toHaveLength(120);
    expect(axios.get).toHaveBeenLastCalledWith(url, {
      params: { project_id: "p1", offset: 100, limit: 100 },
    });
  });

  it("reports a failure instead of a partial list when a later page fails", async () => {
    serve(230);
    const servePage = axios.get.getMockImplementation();
    axios.get.mockImplementation((url, config) =>
      config.params.offset === 100
        ? Promise.resolve({ data: { success: false, message: "boom", data: null } })
        : servePage(url, config),
    );
    const resp = await getAllProjects();
    expect(resp.data.success).toBe(false);
    expect(resp.data.message).toBe("boom");
  });

  it("returns an empty file list when the first page fails", async () => {
    axios.get.mockResolvedValue({ data: { success: false, message: "boom", data: null } });
    expect(await getAllFiles()).toEqual([]);
  });
});
