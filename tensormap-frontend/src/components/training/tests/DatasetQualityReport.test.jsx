import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import DatasetQualityReport from "../DatasetQualityReport";

describe("DatasetQualityReport", () => {
  it("shows an accessible loading state", () => {
    render(<DatasetQualityReport loading />);
    expect(screen.getByRole("status")).toHaveTextContent("Analyzing the selected dataset");
  });

  it("shows a clean report", () => {
    render(
      <DatasetQualityReport
        report={{
          status: "clean",
          summary: { rows: 4, columns: 2 },
          issues: [],
          limitations: ["Duplicate CSV headers may be normalized by pandas during parsing."],
        }}
      />,
    );
    expect(screen.getByText("Dataset quality looks good")).toBeInTheDocument();
    expect(screen.getByText(/Checked 4 rows across 2 columns/)).toBeInTheDocument();
    expect(screen.getByText(/Duplicate CSV headers may be normalized/)).toBeInTheDocument();
  });

  it("distinguishes blocking findings from warnings and shows affected-column details", () => {
    render(
      <DatasetQualityReport
        report={{
          status: "blocked",
          summary: { rows: 3, columns: 2 },
          issues: [
            {
              code: "target_not_found",
              severity: "error",
              blocking: true,
              columns: ["label"],
              message: "Target column 'label' was not found.",
            },
            {
              code: "missing_values",
              severity: "warning",
              blocking: false,
              columns: ["feature"],
              count: 1,
              percentage: 33.33,
              message: "One feature value is missing.",
            },
          ],
          limitations: [],
        }}
      />,
    );
    expect(screen.getByText("Resolve blocking dataset issues before training")).toBeInTheDocument();
    expect(screen.getByText("Blocking error")).toBeInTheDocument();
    expect(screen.getByText("Warning")).toBeInTheDocument();
    expect(screen.getByText("Target column 'label' was not found.")).toBeInTheDocument();
    expect(screen.getByText("Affected columns: feature")).toBeInTheDocument();
    expect(screen.getByText("Missing values: 1 (33.33% of rows)")).toBeInTheDocument();
  });

  it("shows a single banner without zeroed tabular counters or duplicate disclaimer when not applicable", () => {
    render(
      <DatasetQualityReport
        report={{
          status: "not_applicable",
          can_train: true,
          summary: { rows: 0, columns: 0, missing_values: 0 },
          issues: [
            {
              code: "tabular_analysis_not_applicable",
              severity: "info",
              columns: [],
              blocking: false,
              message:
                "Tabular quality checks do not apply to image archive datasets. The image loader will validate this dataset when training starts.",
            },
          ],
          limitations: [],
        }}
      />,
    );
    expect(screen.getByText("Tabular quality checks do not apply")).toBeInTheDocument();
    expect(
      screen.getByText("Training will use the existing image dataset validation."),
    ).toBeInTheDocument();
    expect(screen.queryByText(/0 rows/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/0 columns/i)).not.toBeInTheDocument();
    expect(
      screen.queryByText(/Tabular quality checks do not apply to image archive datasets/i),
    ).not.toBeInTheDocument();
  });

  it("shows analysis failures without hiding existing training validation", () => {
    render(<DatasetQualityReport error="Please try again." />);
    expect(screen.getByText("Dataset quality could not be analyzed")).toBeInTheDocument();
    expect(screen.getByText(/Existing training validation still applies/)).toBeInTheDocument();
  });
});
