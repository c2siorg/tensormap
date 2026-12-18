/**
 * Helper functions for model validation and JSON generation.
 *
 * Phase 1 Week 2 - Fully registry-driven validation.
 */

import { getLayerSpec, getAllLayerSpecs } from "../../hooks/useLayerRegistry";
import type { LayerSpec, ParamSpec, LayerRegistryResponse } from "../../types/registry";
import { LEGACY_TYPE_MAP } from "../../types/registry";

interface ModelData {
  nodes: any[];
  edges: any[];
}

interface ValidationError {
  nodeId: string;
  field: string;
  message: string;
}

/**
 * Get the registry type key from a node type (handles legacy types).
 */
function getRegistryTypeKey(nodeType: string): string {
  return LEGACY_TYPE_MAP[nodeType] || nodeType;
}

/**
 * Validate a scalar or multi-dimensional layer shape expression.
 * Accepts positive integers (e.g. 784), arrays (e.g. [28, 28, 3]), or
 * comma-separated integer strings (e.g. "28, 28, 3").
 */
export function validateShapeParam(
  paramName: string,
  value: unknown,
  min: number | null | undefined = 1,
  allowNegativeOne: boolean = false,
): string | null {
  const minBound = min ?? 1;

  if (value === null || value === undefined) {
    return `${paramName} must be an integer or comma-separated integers (e.g., 28,28,3)`;
  }

  if (typeof value === "number") {
    if (!Number.isInteger(value)) {
      return `${paramName} dimensions must be integers`;
    }
    if (allowNegativeOne && value === -1) {
      return null;
    }
    if (value < minBound) {
      return `${paramName} must be >= ${minBound}`;
    }
    return null;
  }

  const rawTokens = Array.isArray(value)
    ? value.map((v) => String(v).trim())
    : String(value)
        .trim()
        .replace(/^[(\[]|[)\]]$/g, "")
        .split(",")
        .map((s) => s.trim());

  const tokens =
    !Array.isArray(value) && rawTokens.length > 1 && rawTokens[rawTokens.length - 1] === ""
      ? rawTokens.slice(0, -1)
      : rawTokens;

  if (tokens.length === 0 || tokens.some((t) => t === "")) {
    return `${paramName} must be an integer or comma-separated integers (e.g., 28,28,3)`;
  }

  let negativeOneCount = 0;
  for (const token of tokens) {
    if (!/^-?\d+$/.test(token)) {
      return `${paramName} dimensions must be integers (e.g., 28,28,3)`;
    }
    const num = Number(token);
    if (allowNegativeOne && num === -1) {
      negativeOneCount += 1;
      if (negativeOneCount > 1) {
        return `${paramName} can contain at most one -1 wildcard dimension`;
      }
      continue;
    }
    if (num < minBound) {
      return `${paramName} dimensions must be >= ${minBound}`;
    }
  }

  return null;
}

/**
 * Validate a single parameter value against its spec.
 */
export function validateParamValue(paramName: string, value: any, spec: ParamSpec): string | null {
  // Check required
  if (spec.required && (value === null || value === undefined || value === "")) {
    return `${paramName} is required`;
  }

  // Skip further validation if empty and not required
  if (value === null || value === undefined || value === "") {
    return null;
  }

  // Shape parameters support scalar ints or multi-dimensional tuple/comma expressions
  if (paramName === "shape") {
    return validateShapeParam(paramName, value, spec.min ?? 1, false);
  }
  if (paramName === "target_shape") {
    return validateShapeParam(paramName, value, 1, true);
  }

  // Type-specific validation
  if (spec.type === "int") {
    if (typeof value === "boolean" || (typeof value === "string" && value.trim() === "")) {
      return `${paramName} must be an integer`;
    }
    const num = Number(value);
    if (!Number.isInteger(num)) {
      return `${paramName} must be an integer`;
    }
    if (spec.min !== undefined && spec.min !== null && num < spec.min) {
      return `${paramName} must be >= ${spec.min}`;
    }
    if (spec.max !== undefined && spec.max !== null && num > spec.max) {
      return `${paramName} must be <= ${spec.max}`;
    }
  }

  if (spec.type === "float") {
    if (typeof value === "boolean" || (typeof value === "string" && value.trim() === "")) {
      return `${paramName} must be a number`;
    }
    const num = Number(value);
    if (!Number.isFinite(num)) {
      return `${paramName} must be a number`;
    }
    if (spec.min !== undefined && spec.min !== null && num < spec.min) {
      return `${paramName} must be >= ${spec.min}`;
    }
    if (spec.max !== undefined && spec.max !== null && num > spec.max) {
      return `${paramName} must be <= ${spec.max}`;
    }
  }

  return null;
}

/**
 * Validate all parameters for a node.
 */
function validateNodeParams(node: any, layerSpec: LayerSpec): ValidationError[] {
  const errors: ValidationError[] = [];
  const params = node.data?.params || {};

  // Check each parameter in the spec
  for (const [paramName, paramSpec] of Object.entries(layerSpec.params)) {
    const value = params[paramName];
    const error = validateParamValue(paramName, value, paramSpec);
    if (error) {
      errors.push({
        nodeId: node.id,
        field: paramName,
        message: error,
      });
    }
  }

  return errors;
}

/**
 * Check if the graph is fully connected (no isolated nodes).
 */
function isGraphConnected(graph: ModelData): boolean {
  if (!graph.nodes || graph.nodes.length === 0) return false;
  if (graph.nodes.length === 1) return true; // Single node is considered connected

  const visited = new Set<string>();
  const firstNodeId = graph.nodes[0].id;
  const queue = [firstNodeId];
  visited.add(firstNodeId);

  while (queue.length > 0) {
    const currentNodeId = queue.shift()!;
    const adjacentNodes = graph.edges
      .filter((edge: any) => edge.source === currentNodeId || edge.target === currentNodeId)
      .map((edge: any) => (edge.source === currentNodeId ? edge.target : edge.source));

    for (const nodeId of adjacentNodes) {
      if (!visited.has(nodeId)) {
        queue.push(nodeId);
        visited.add(nodeId);
      }
    }
  }

  return visited.size === graph.nodes.length;
}

/**
 * Validate that merge layers (like Concatenate) have at least 2 incoming edges.
 */
function validateMergeLayerEdges(
  node: any,
  layerSpec: LayerSpec,
  edges: any[],
): ValidationError | null {
  if (!layerSpec.merge) return null;

  const incomingEdges = edges.filter((edge) => edge.target === node.id);
  if (incomingEdges.length < 2) {
    return {
      nodeId: node.id,
      field: "connections",
      message: `${layerSpec.display_name} requires at least 2 inputs, found ${incomingEdges.length}`,
    };
  }

  return null;
}

interface Connection {
  source: string | null;
  sourceHandle?: string | null;
  target: string | null;
  targetHandle?: string | null;
}

/**
 * Explain why a dragged connection must be refused, or return null when it is
 * allowed. Mirrors the topology rules the backend enforces in validate_ir_graph:
 * no self-loops, no duplicate edges, and one input per layer unless the layer's
 * registry spec is flagged `merge` (Concatenate).
 */
function createsCycle(source: string, target: string, edges: any[]): boolean {
  const adjacency = new Map<string, string[]>();
  for (const edge of edges) {
    const neighbors = adjacency.get(edge.source);
    if (neighbors) {
      neighbors.push(edge.target);
    } else {
      adjacency.set(edge.source, [edge.target]);
    }
  }

  const visited = new Set<string>([target]);
  const queue: string[] = [target];
  while (queue.length > 0) {
    const current = queue.shift()!;
    if (current === source) {
      return true;
    }
    for (const next of adjacency.get(current) ?? []) {
      if (!visited.has(next)) {
        visited.add(next);
        queue.push(next);
      }
    }
  }
  return false;
}

export function getConnectionError(
  connection: Connection,
  nodes: any[],
  edges: any[],
): string | null {
  const { source, target } = connection;
  if (!source || !target) return null;

  if (source === target) {
    return "A layer cannot connect to itself";
  }

  const targetNode = nodes.find((node) => node.id === target);
  if (targetNode) {
    const targetTypeKey = getRegistryTypeKey(targetNode.data?.layerType || targetNode.type);
    if (targetTypeKey === "input") {
      return "Input layers cannot have incoming connections";
    }
  }

  const sourceHandle = connection.sourceHandle ?? null;
  const targetHandle = connection.targetHandle ?? null;
  const isDuplicate = edges.some(
    (edge) =>
      edge.source === source &&
      edge.target === target &&
      (edge.sourceHandle ?? null) === sourceHandle &&
      (edge.targetHandle ?? null) === targetHandle,
  );
  if (isDuplicate) {
    return "These layers are already connected";
  }

  const hasInput = edges.some((edge) => edge.target === target);
  if (hasInput) {
    const targetNode = nodes.find((node) => node.id === target);
    const layerSpec = targetNode
      ? getLayerSpec(getRegistryTypeKey(targetNode.data?.layerType || targetNode.type))
      : null;
    if (!layerSpec?.merge) {
      const name = layerSpec?.display_name || targetNode?.data?.label || "This layer";
      return `${name} accepts only one input`;
    }
  }

  if (createsCycle(source, target, edges)) {
    return "This connection would create a cycle";
  }

  return null;
}

/**
 * Registry-driven validation function.
 * Returns { valid: boolean, errors: ValidationError[] }
 */
export function canSaveModel(
  modelName: string,
  modelData: ModelData,
  registry?: LayerRegistryResponse | null,
): { valid: boolean; errors: ValidationError[] } {
  const errors: ValidationError[] = [];

  // Check model name
  if (!modelName || modelName.trim() === "") {
    errors.push({
      nodeId: "model",
      field: "name",
      message: "Model name is required",
    });
    return { valid: false, errors };
  }

  if (!/^[A-Za-z0-9_-]+$/.test(modelName.trim())) {
    errors.push({
      nodeId: "model",
      field: "name",
      message: "Model name can only contain letters, numbers, hyphens, and underscores",
    });
    return { valid: false, errors };
  }

  // Check nodes exist
  if (!modelData.nodes || modelData.nodes.length === 0) {
    errors.push({
      nodeId: "model",
      field: "nodes",
      message: "Model must have at least one layer",
    });
    return { valid: false, errors };
  }

  // If registry not loaded yet, we can't validate params
  // This shouldn't happen in practice since registry loads on mount
  if (!registry) {
    // For backward compatibility, just check basic connectivity
    if (!isGraphConnected(modelData)) {
      errors.push({
        nodeId: "model",
        field: "connectivity",
        message: "All layers must be connected",
      });
    }
    return { valid: errors.length === 0, errors };
  }

  // Validate each node using registry
  for (const node of modelData.nodes) {
    const nodeType = node.data?.layerType || node.type;
    const registryType = getRegistryTypeKey(nodeType);
    const layerSpec = getLayerSpec(registryType);

    if (!layerSpec) {
      errors.push({
        nodeId: node.id,
        field: "type",
        message: `Unknown layer type: ${nodeType}`,
      });
      continue;
    }

    // Validate parameters
    const paramErrors = validateNodeParams(node, layerSpec);
    errors.push(...paramErrors);

    // Validate merge layer connections
    const mergeError = validateMergeLayerEdges(node, layerSpec, modelData.edges);
    if (mergeError) {
      errors.push(mergeError);
    }
  }

  // Check graph connectivity
  if (!isGraphConnected(modelData)) {
    errors.push({
      nodeId: "model",
      field: "connectivity",
      message: "All layers must be connected",
    });
  }

  return { valid: errors.length === 0, errors };
}

/**
 * Simplified boolean version for backward compatibility.
 * Uses the cached registry from useLayerRegistry for validation.
 */
export function canSaveModelSimple(modelName: string, modelData: ModelData): boolean {
  // Import the cached registry from the module-level cache
  const registry = getAllLayerSpecs().length > 0 ? buildRegistryFromSpecs() : null;
  const result = canSaveModel(modelName, modelData, registry);
  return result.valid;
}

/**
 * Helper to build LayerRegistryResponse from cached specs.
 */
function buildRegistryFromSpecs(): LayerRegistryResponse | null {
  const allSpecs = getAllLayerSpecs();
  if (allSpecs.length === 0) return null;

  const layersByCategory: Record<string, LayerSpec[]> = {};
  const categoriesSet = new Set<string>();

  for (const spec of allSpecs) {
    if (!layersByCategory[spec.category]) {
      layersByCategory[spec.category] = [];
    }
    layersByCategory[spec.category].push(spec);
    categoriesSet.add(spec.category);
  }

  return {
    categories: Array.from(categoriesSet).sort(),
    layers: layersByCategory,
  };
}

/**
 * Strips visual-only properties from a ReactFlow graph snapshot using
 * immutable operations (no destructive delete mutations).
 */
export function generateModelJSON(modelData: ModelData) {
  const nodes = modelData.nodes.map((node) => ({
    id: node.id,
    // Registry-driven nodes (GenericLayerNode) carry the layer type on
    // `data.layerType` (e.g. "dense", "input") while their ReactFlow `type`
    // is the generic "genericlayer". The backend identifies each node by its
    // `type`, so emit the layer type there; fall back to the legacy ReactFlow
    // node type (custominput, customdense, ...) when it is absent.
    type: node.data?.layerType || node.type,
    position: node.position,
    data: { params: node.data.params },
  }));

  const edges = modelData.edges.map((edge) => ({
    source: edge.source,
    target: edge.target,
    ...(edge.sourceHandle != null ? { sourceHandle: edge.sourceHandle } : {}),
    ...(edge.targetHandle != null ? { targetHandle: edge.targetHandle } : {}),
  }));

  return { nodes, edges };
}
