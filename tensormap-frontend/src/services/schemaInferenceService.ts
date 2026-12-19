import axios from "../shared/Axios";

export interface ColumnInferenceDetail {
  name: string;
  raw_dtype: string;
  semantic_type: string;
  unique_count: number;
  null_count: number;
  sample_values: unknown[];
  suggested_action: string;
}

export interface DatasetSchema {
  total_columns: number;
  total_rows: number;
  columns: ColumnInferenceDetail[];
  semantic_counts: Record<string, number>;
}

export async function getDatasetSchema(fileId: string, sampleSize = 1000): Promise<DatasetSchema> {
  const response = await axios.get<{
    success: boolean;
    message: string;
    data: DatasetSchema | null;
  }>(`/data/process/schema/${fileId}`, { params: { sample_size: sampleSize } });

  if (!response.data?.success || !response.data.data) {
    throw new Error(response.data?.message || "Could not infer the dataset schema.");
  }
  return response.data.data;
}
