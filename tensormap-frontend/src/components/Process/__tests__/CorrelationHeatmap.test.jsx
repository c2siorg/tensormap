import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import CorrelationHeatmap from "../CorrelationHeatmap";
import { getCorrelationMatrix } from "../../../services/FileServices";

vi.mock("../../../services/FileServices", () => ({
  getCorrelationMatrix: vi.fn(),
}));

function deferred() {
  let resolve;
  const promise = new Promise((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

describe("CorrelationHeatmap", () => {
  beforeEach(() => vi.clearAllMocks());

  it("ignores a response from the previously selected dataset", async () => {
    const first = deferred();
    const second = deferred();
    getCorrelationMatrix.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);

    const { rerender } = render(<CorrelationHeatmap fileId="file-a" />);
    fireEvent.click(screen.getByRole("button", { name: /show correlation heatmap/i }));

    rerender(<CorrelationHeatmap fileId="file-b" />);
    expect(screen.getByRole("button", { name: /show correlation heatmap/i })).toBeEnabled();

    await act(async () => {
      first.resolve({ columns: ["old_column"], matrix: [[1]] });
      await first.promise;
    });
    expect(screen.queryByText("old_column")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /show correlation heatmap/i })).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: /show correlation heatmap/i }));
    await act(async () => {
      second.resolve({ columns: ["new_column"], matrix: [[1]] });
      await second.promise;
    });
    expect(screen.getAllByText("new_column").length).toBeGreaterThan(0);
    expect(screen.queryByText("old_column")).not.toBeInTheDocument();
    expect(getCorrelationMatrix).toHaveBeenNthCalledWith(2, "file-b");
  });
});
