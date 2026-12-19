import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import DatasetSchemaPanel from "../DatasetSchemaPanel";
import { getDatasetSchema } from "@/services/schemaInferenceService";

vi.mock("@/services/schemaInferenceService", () => ({
  getDatasetSchema: vi.fn(),
}));

const schema = {
  total_columns: 2,
  total_rows: 100,
  semantic_counts: { numeric_continuous: 1, categorical: 1 },
  columns: [
    {
      name: "age",
      raw_dtype: "int64",
      semantic_type: "numeric_continuous",
      unique_count: 40,
      null_count: 2,
      sample_values: [21, 35],
      suggested_action: "standard_scale",
    },
    {
      name: "city",
      raw_dtype: "object",
      semantic_type: "categorical",
      unique_count: 5,
      null_count: 0,
      sample_values: ["Paris", "Lagos"],
      suggested_action: "one_hot_encode",
    },
  ],
};

describe("DatasetSchemaPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders semantic summary and column guidance", async () => {
    vi.mocked(getDatasetSchema).mockResolvedValue(schema);

    render(<DatasetSchemaPanel fileId="file-1" />);

    expect(await screen.findByText("2 columns · 100 rows")).toBeInTheDocument();
    expect(screen.getByText("numeric continuous: 1")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Inferred dataset schema" })).toBeInTheDocument();
    expect(screen.getByText("age")).toBeInTheDocument();
    expect(screen.getByText("one hot encode")).toBeInTheDocument();
  });

  it("shows the backend error", async () => {
    vi.mocked(getDatasetSchema).mockRejectedValue({
      message: "Request failed with status code 400",
      response: { data: { message: "Dataset CSV is empty" } },
    });

    render(<DatasetSchemaPanel fileId="file-1" />);

    expect(await screen.findByText("Dataset CSV is empty")).toBeInTheDocument();
  });
});
