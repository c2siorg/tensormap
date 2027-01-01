import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import ModelProfilePanel from "../ModelProfilePanel";
import { getModelProfile } from "@/services/modelProfileService";

vi.mock("@/services/modelProfileService", () => ({
  getModelProfile: vi.fn(),
}));

const profile = {
  total_layers: 2,
  total_params: 105,
  trainable_params: 100,
  non_trainable_params: 5,
  param_memory_mb: 0.01,
  estimated_activation_memory_mb: 0.02,
  layers: [
    {
      layer_name: "dense",
      layer_type: "Dense",
      trainable_params: 100,
      non_trainable_params: 5,
      total_params: 105,
      param_memory_kb: 0.41,
      output_shape: [null, 10],
    },
  ],
  warnings: [],
};

describe("ModelProfilePanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders the architecture summary and layer breakdown", async () => {
    vi.mocked(getModelProfile).mockResolvedValue(profile);

    render(<ModelProfilePanel modelId={7} />);

    expect(await screen.findByText("Layer breakdown")).toBeInTheDocument();
    expect(screen.getByText("dense")).toBeInTheDocument();
    expect(screen.getByText("0.41 KB")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Model layer profile" })).toBeInTheDocument();
  });

  it("shows the backend error", async () => {
    vi.mocked(getModelProfile).mockRejectedValue({
      message: "Request failed with status code 404",
      response: { data: { message: "Model architecture file not found" } },
    });

    render(<ModelProfilePanel modelId={7} />);

    expect(await screen.findByText("Model architecture file not found")).toBeInTheDocument();
  });
});
