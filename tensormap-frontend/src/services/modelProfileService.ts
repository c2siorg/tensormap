import axios from "../shared/Axios";

export interface LayerProfileDetail {
  layer_name: string;
  layer_type: string;
  trainable_params: number;
  non_trainable_params: number;
  total_params: number;
  param_memory_kb: number;
  output_shape?: unknown[] | null;
}

export interface ArchitecturalWarning {
  category: string;
  layer_name: string;
  message: string;
}

export interface ModelComplexityProfile {
  total_layers: number;
  total_params: number;
  trainable_params: number;
  non_trainable_params: number;
  param_memory_mb: number;
  estimated_activation_memory_mb: number;
  layers: LayerProfileDetail[];
  warnings: ArchitecturalWarning[];
}

export async function getModelProfile(
  modelId: number,
  batchSize = 32,
): Promise<ModelComplexityProfile> {
  const response = await axios.get<{
    success: boolean;
    message: string;
    data: ModelComplexityProfile | null;
  }>(`/model/${modelId}/profile`, { params: { batch_size: batchSize } });

  if (!response.data?.success || !response.data.data) {
    throw new Error(response.data?.message || "Could not load the model profile.");
  }
  return response.data.data;
}
