import { getModelGraph } from "@/services/ModelServices";
import axios from "@/shared/Axios";

export const ARCHITECTURE_METRICS = ["total_params", "flops", "size_bytes", "layer_count"] as const;

type ArchitectureMetric = (typeof ARCHITECTURE_METRICS)[number];

export type ArchitectureComparisonSummary = Record<
  `${ArchitectureMetric}_${"a" | "b" | "delta"}`,
  number
> & {
  valid_a: boolean;
  valid_b: boolean;
  complete_a: boolean;
  complete_b: boolean;
};

export async function compareSavedModelArchitectures(
  projectId: string,
  baseline: string,
  candidate: string,
  signal: AbortSignal,
): Promise<ArchitectureComparisonSummary> {
  async function loadGraph(modelName: string) {
    const response = await getModelGraph(modelName, projectId, signal);
    const graph = response?.data?.graph;
    if (response?.status === 404 || (response?.success && !graph?.nodes?.length)) {
      throw new Error(`No saved architecture graph is available for "${modelName}".`);
    }
    if (!response?.success || !Array.isArray(graph?.nodes)) {
      throw new Error(`Could not load the architecture graph for "${modelName}".`);
    }
    return graph;
  }

  const [graphA, graphB] = await Promise.all([loadGraph(baseline), loadGraph(candidate)]);
  signal.throwIfAborted();
  const response = await axios
    .post<{
      success: boolean;
      data?: { summary: ArchitectureComparisonSummary };
    }>(
      "/layers/compare-graphs",
      { graph_a: { canvas: graphA }, graph_b: { canvas: graphB } },
      { signal },
    )
    .catch(() => null);
  const summary = response?.data?.data?.summary;
  if (
    !response?.data?.success ||
    !summary ||
    ![summary.valid_a, summary.valid_b, summary.complete_a, summary.complete_b].every(
      (flag) => typeof flag === "boolean",
    ) ||
    !ARCHITECTURE_METRICS.every(
      (metric) =>
        Number.isFinite(summary[`${metric}_a`]) &&
        Number.isFinite(summary[`${metric}_b`]) &&
        Number.isFinite(summary[`${metric}_delta`]),
    )
  ) {
    throw new Error("Could not compare the saved architectures.");
  }
  return summary;
}
