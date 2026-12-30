import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import TransformationCreator from "./TransformationCreator";
import TransformationList from "./TransformationList";

describe("TransformationCreator", () => {
  const sampleFeatures = ["sepal_length", "sepal_width", "petal_length"];

  it("renders feature and transformation dropdowns and disabled add button when unselected", () => {
    const handleAdd = vi.fn();
    render(<TransformationCreator features={[]} onAdd={handleAdd} />);
    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).toBeDisabled();
  });

  it("renders with default selections when features are provided", () => {
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);
    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).not.toBeDisabled();
  });

  it("calls onAdd with selected feature and transformation when clicked", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    const button = screen.getByRole("button", { name: /add transformation/i });
    await user.click(button);

    expect(handleAdd).toHaveBeenCalledTimes(1);
    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "One Hot Encoding",
    });
  });

  it("updates selectedFeature when features prop loads asynchronously", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    const { rerender } = render(<TransformationCreator features={[]} onAdd={handleAdd} />);

    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).toBeDisabled();

    rerender(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);
    expect(button).not.toBeDisabled();

    await user.click(button);
    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "One Hot Encoding",
    });
  });

  it("updates selectedFeature when features list changes to different columns", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    const { rerender } = render(
      <TransformationCreator features={sampleFeatures} onAdd={handleAdd} />,
    );

    rerender(<TransformationCreator features={["price", "bedrooms"]} onAdd={handleAdd} />);

    const button = screen.getByRole("button", { name: /add transformation/i });
    await user.click(button);

    expect(handleAdd).toHaveBeenCalledWith({
      feature: "price",
      transformation: "One Hot Encoding",
    });
  });

  it("handles Fill Missing Values with default auto strategy in parameters", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    // Select Fill Missing Values from dropdown
    const triggers = screen.getAllByRole("combobox");
    const transformTrigger = triggers[1];
    await user.click(transformTrigger);

    const option = await screen.findByRole("option", { name: "Fill Missing Values" });
    await user.click(option);

    const button = screen.getByRole("button", { name: /add transformation/i });
    await user.click(button);

    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "Fill Missing Values",
      params: { strategy: "auto" },
    });
  });

  it("requires non-empty value for constant fill strategy and resets after Add", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    // Select Fill Missing Values
    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Fill Missing Values" }));

    // Select Constant strategy
    const strategyTrigger = screen.getByLabelText("Fill Strategy");
    await user.click(strategyTrigger);
    await user.click(await screen.findByRole("option", { name: "Constant" }));

    // Button should be disabled until value is entered
    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).toBeDisabled();

    const valueInput = screen.getByLabelText("Constant Fill Value");
    await user.type(valueInput, "42");
    expect(button).not.toBeDisabled();

    await user.click(button);
    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "Fill Missing Values",
      params: { strategy: "constant", fill_value: "42" },
    });

    // State resets to auto after Add
    expect(screen.queryByLabelText("Constant Fill Value")).not.toBeInTheDocument();
  });

  it("displays constant fill value in TransformationList", () => {
    render(
      <TransformationList
        transformations={[
          {
            feature: "age",
            transformation: "Fill Missing Values",
            params: { strategy: "constant", fill_value: "42" },
          },
        ]}
        onDelete={vi.fn()}
      />,
    );
    expect(screen.getByText("Fill Missing Values (constant: 42)")).toBeInTheDocument();
  });

  it("handles Clip Outliers with default iqr method and factor", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Clip Outliers" }));

    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).not.toBeDisabled();
    await user.click(button);

    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "Clip Outliers",
      params: { method: "iqr", factor: 1.5 },
    });
  });

  it("validates Clip Outliers zscore threshold and submits custom value", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Clip Outliers" }));

    await user.click(screen.getByLabelText("Clip Method"));
    await user.click(await screen.findByRole("option", { name: "Z-Score" }));

    const thresholdInput = screen.getByLabelText("Z-Score Threshold");
    const button = screen.getByRole("button", { name: /add transformation/i });

    await user.clear(thresholdInput);
    await user.type(thresholdInput, "0");
    expect(button).toBeDisabled();
    expect(screen.getByText(/z-score threshold must be > 0/i)).toBeInTheDocument();

    await user.clear(thresholdInput);
    await user.type(thresholdInput, "2.5");
    expect(button).not.toBeDisabled();

    await user.click(button);
    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "Clip Outliers",
      params: { method: "zscore", threshold: 2.5 },
    });
  });

  it("validates Clip Outliers percentile bounds and displays params in TransformationList", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={sampleFeatures} onAdd={handleAdd} />);

    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Clip Outliers" }));

    await user.click(screen.getByLabelText("Clip Method"));
    await user.click(await screen.findByRole("option", { name: "Percentile" }));

    const lowInput = screen.getByLabelText("Lower Percentile");
    const highInput = screen.getByLabelText("Upper Percentile");
    const button = screen.getByRole("button", { name: /add transformation/i });

    await user.clear(lowInput);
    await user.type(lowInput, "95");
    await user.clear(highInput);
    await user.type(highInput, "90");
    expect(button).toBeDisabled();

    await user.clear(lowInput);
    await user.type(lowInput, "5");
    await user.clear(highInput);
    await user.type(highInput, "95");
    expect(button).not.toBeDisabled();

    await user.click(button);
    expect(handleAdd).toHaveBeenCalledWith({
      feature: "sepal_length",
      transformation: "Clip Outliers",
      params: { method: "percentile", lower_percentile: 5, upper_percentile: 95 },
    });

    render(
      <TransformationList
        transformations={[
          {
            feature: "sepal_length",
            transformation: "Clip Outliers",
            params: { method: "percentile", lower_percentile: 5, upper_percentile: 95 },
          },
        ]}
        onDelete={vi.fn()}
      />,
    );
    expect(screen.getByText("Clip Outliers (percentile: 5–95%)")).toBeInTheDocument();
  });

  it("handles Text Tokenization with default and custom vocab/length parameters", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={["review", "sentiment"]} onAdd={handleAdd} />);

    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Text Tokenization" }));

    const vocabInput = screen.getByLabelText("Max Vocab Size");
    const lengthInput = screen.getByLabelText("Max Sequence Length");
    expect(vocabInput).toHaveValue(1000);
    expect(lengthInput).toHaveValue(32);

    await user.clear(vocabInput);
    await user.type(vocabInput, "5000");
    await user.clear(lengthInput);
    await user.type(lengthInput, "128");

    const button = screen.getByRole("button", { name: /add transformation/i });
    expect(button).not.toBeDisabled();
    await user.click(button);

    expect(handleAdd).toHaveBeenCalledWith({
      feature: "review",
      transformation: "Text Tokenization",
      params: { max_vocab_size: 5000, max_length: 128 },
    });

    // Inputs reset to defaults after Add
    expect(screen.getByLabelText("Max Vocab Size")).toHaveValue(1000);
    expect(screen.getByLabelText("Max Sequence Length")).toHaveValue(32);
  });

  it("disables Add Transformation for invalid Text Tokenization parameters", async () => {
    const user = userEvent.setup();
    const handleAdd = vi.fn();
    render(<TransformationCreator features={["review"]} onAdd={handleAdd} />);

    const triggers = screen.getAllByRole("combobox");
    await user.click(triggers[1]);
    await user.click(await screen.findByRole("option", { name: "Text Tokenization" }));

    const lengthInput = screen.getByLabelText("Max Sequence Length");
    const button = screen.getByRole("button", { name: /add transformation/i });

    await user.clear(lengthInput);
    await user.type(lengthInput, "600");
    expect(button).toBeDisabled();
  });

  it("displays Text Tokenization params in TransformationList", () => {
    render(
      <TransformationList
        transformations={[
          {
            feature: "review",
            transformation: "Text Tokenization",
            params: { max_vocab_size: 5000, max_length: 128 },
          },
        ]}
        onDelete={vi.fn()}
      />,
    );
    expect(screen.getByText("Text Tokenization (vocab: 5000, length: 128)")).toBeInTheDocument();
  });
});
