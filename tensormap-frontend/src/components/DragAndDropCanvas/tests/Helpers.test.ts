/**
 * Tests for Helpers module.
 *
 * Phase 1 Week 2 - Registry-driven validation tests.
 */

import { describe, it, expect, vi, beforeEach } from "vitest";
import {
  canSaveModel,
  generateModelJSON,
  getConnectionError,
  validateShapeParam,
  validateParamValue,
} from "../Helpers";
import * as registryHook from "../../../hooks/useLayerRegistry";
import type { LayerRegistryResponse, LayerSpec } from "../../../types/registry";

vi.mock("../../../hooks/useLayerRegistry");

const mockRegistryData: LayerRegistryResponse = {
  categories: ["core", "utility"],
  layers: {
    core: [
      {
        type_key: "input",
        display_name: "Input",
        category: "core",
        keras_class: "tf.keras.layers.InputLayer",
        merge: false,
        description: "Input layer",
        params: {
          shape: {
            name: "shape",
            type: "int" as const,
            required: true,
            default: null,
            min: 1,
            description: "Input shape",
          },
        },
      },
      {
        type_key: "dense",
        display_name: "Dense",
        category: "core",
        keras_class: "tf.keras.layers.Dense",
        merge: false,
        description: "Dense layer",
        params: {
          units: {
            name: "units",
            type: "int" as const,
            required: true,
            default: null,
            min: 1,
            description: "Number of units",
          },
          activation: {
            name: "activation",
            type: "enum" as const,
            required: false,
            default: "relu",
            values: ["relu", "sigmoid", "tanh"],
            description: "Activation function",
          },
        },
      },
    ],
    utility: [
      {
        type_key: "concatenate",
        display_name: "Concatenate",
        category: "utility",
        keras_class: "tf.keras.layers.Concatenate",
        merge: true,
        description: "Concatenate layer",
        params: {
          axis: {
            name: "axis",
            type: "int" as const,
            required: false,
            default: -1,
            description: "Concatenation axis",
          },
        },
      },
      {
        type_key: "add",
        display_name: "Add",
        category: "utility",
        keras_class: "tf.keras.layers.Add",
        merge: true,
        description: "Add layer",
        params: {},
      },
    ],
  },
};

describe("Helpers", () => {
  beforeEach(() => {
    vi.mocked(registryHook.getLayerSpec).mockImplementation((typeKey: string) => {
      for (const layerSpecs of Object.values(mockRegistryData.layers)) {
        const spec = layerSpecs.find((s) => s.type_key === typeKey);
        if (spec) return spec;
      }
      return null;
    });

    vi.mocked(registryHook.getAllLayerSpecs).mockReturnValue(
      Object.values(mockRegistryData.layers).flat(),
    );
  });

  describe("canSaveModel", () => {
    it("returns valid for correct Dense network", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "input",
              params: { shape: 784 },
            },
          },
          {
            id: "node-2",
            type: "genericlayer",
            data: {
              layerType: "dense",
              params: { units: 128, activation: "relu" },
            },
          },
        ],
        edges: [{ source: "node-1", target: "node-2" }],
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });

    it("catches missing required units", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "dense",
              params: { units: null, activation: "relu" },
            },
          },
        ],
        edges: [],
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      expect(result.errors).toHaveLength(1); // units required (single node is considered connected)
      expect(result.errors[0].field).toBe("units");
      expect(result.errors[0].message).toContain("required");
    });

    it("catches Concatenate with 1 edge", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "input",
              params: { shape: 784 },
            },
          },
          {
            id: "node-2",
            type: "genericlayer",
            data: {
              layerType: "concatenate",
              params: { axis: -1 },
            },
          },
        ],
        edges: [{ source: "node-1", target: "node-2" }],
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      const concatError = result.errors.find((e) => e.field === "connections");
      expect(concatError).toBeDefined();
      expect(concatError?.message).toContain("at least 2 inputs");
    });

    it("catches negative units value", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "dense",
              params: { units: -5, activation: "relu" },
            },
          },
        ],
        edges: [],
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      const unitsError = result.errors.find((e) => e.field === "units");
      expect(unitsError).toBeDefined();
      expect(unitsError?.message).toContain(">=");
    });

    it.each([0, -5])("catches invalid input shape value %s", (shape) => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "input",
              params: { shape },
            },
          },
        ],
        edges: [],
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      const shapeError = result.errors.find((e) => e.field === "shape");
      expect(shapeError).toBeDefined();
      expect(shapeError?.nodeId).toBe("node-1");
      expect(shapeError?.message).toContain(">=");
    });

    it("catches empty model name", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "dense",
              params: { units: 64, activation: "relu" },
            },
          },
        ],
        edges: [],
      };

      const result = canSaveModel("", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      const nameError = result.errors.find((e) => e.field === "name");
      expect(nameError).toBeDefined();
    });

    it("catches disconnected graph", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            data: {
              layerType: "input",
              params: { shape: 784 },
            },
          },
          {
            id: "node-2",
            type: "genericlayer",
            data: {
              layerType: "dense",
              params: { units: 128, activation: "relu" },
            },
          },
        ],
        edges: [], // No edges - disconnected
      };

      const result = canSaveModel("test-model", modelData, mockRegistryData);

      expect(result.valid).toBe(false);
      const connectivityError = result.errors.find((e) => e.field === "connectivity");
      expect(connectivityError).toBeDefined();
    });
  });

  describe("generateModelJSON", () => {
    it("strips visual properties and uses layerType as node type", () => {
      const modelData = {
        nodes: [
          {
            id: "node-1",
            type: "genericlayer",
            position: { x: 100, y: 200 },
            selected: true,
            data: {
              layerType: "dense",
              params: { units: 64, activation: "relu" },
              label: "Dense",
            },
          },
        ],
        edges: [
          {
            id: "edge-1",
            source: "node-1",
            target: "node-2",
            animated: true,
            style: { stroke: "red" },
          },
        ],
      };

      const result = generateModelJSON(modelData);

      expect(result.nodes[0]).toEqual({
        id: "node-1",
        // type is taken from data.layerType, not the ReactFlow genericlayer
        type: "dense",
        position: { x: 100, y: 200 },
        data: {
          params: { units: 64, activation: "relu" },
        },
      });

      expect(result.edges[0]).toEqual({
        source: "node-1",
        target: "node-2",
      });
    });

    it("falls back to node.type when layerType is absent (legacy nodes)", () => {
      const result = generateModelJSON({
        nodes: [
          {
            id: "n1",
            type: "customdense",
            position: { x: 0, y: 0 },
            data: { params: { units: 32 } },
          },
        ],
        edges: [],
      });

      expect(result.nodes[0].type).toBe("customdense");
    });

    it("preserves layerType on duplicated registry nodes (duplicate regression)", () => {
      // Simulates a node produced by duplicateNode: same genericlayer type,
      // copied params and label, and data.layerType carried over. If the
      // duplicate loses layerType, generateModelJSON would emit the
      // unrecognized "genericlayer" type and the save would fail with
      // "Model has no input layer".
      const result = generateModelJSON({
        nodes: [
          {
            id: "orig",
            type: "genericlayer",
            position: { x: 0, y: 0 },
            data: { layerType: "dense", params: { units: 32 } },
          },
          {
            id: "copy",
            type: "genericlayer",
            position: { x: 50, y: 50 },
            data: {
              label: "Dense",
              params: { units: 32 },
              layerType: "dense", // must survive duplication
            },
          },
        ],
        edges: [],
      });

      expect(result.nodes[1].type).toBe("dense");
    });
  });

  describe("getConnectionError", () => {
    const inputNode = {
      id: "in-1",
      type: "genericlayer",
      data: { layerType: "input", params: { shape: 784 } },
    };
    const denseNode = {
      id: "dense-1",
      type: "genericlayer",
      data: { layerType: "dense", params: { units: 64 } },
    };
    const concatNode = {
      id: "concat-1",
      type: "genericlayer",
      data: { layerType: "concatenate", params: { axis: -1 } },
    };

    it("rejects connection to an input layer", () => {
      const err = getConnectionError(
        { source: "dense-1", target: "in-1", sourceHandle: null, targetHandle: null },
        [inputNode, denseNode],
        [],
      );
      expect(err).toBe("Input layers cannot have incoming connections");
    });

    it("rejects self-loops", () => {
      const err = getConnectionError(
        { source: "dense-1", target: "dense-1", sourceHandle: null, targetHandle: null },
        [denseNode],
        [],
      );
      expect(err).toBe("A layer cannot connect to itself");
    });

    it("rejects duplicate edges", () => {
      const edge = { id: "e1", source: "in-1", target: "dense-1" };
      const err = getConnectionError(
        { source: "in-1", target: "dense-1", sourceHandle: null, targetHandle: null },
        [inputNode, denseNode],
        [edge],
      );
      expect(err).toBe("These layers are already connected");
    });

    it("rejects second input for non-merge layer", () => {
      const edge = { id: "e1", source: "in-1", target: "dense-1" };
      const err = getConnectionError(
        { source: "other-node", target: "dense-1", sourceHandle: null, targetHandle: null },
        [inputNode, denseNode],
        [edge],
      );
      expect(err).toBe("Dense accepts only one input");
    });

    it("allows multiple inputs for merge layer", () => {
      const edge = { id: "e1", source: "in-1", target: "concat-1", targetHandle: "input-0" };
      const err = getConnectionError(
        { source: "dense-1", target: "concat-1", sourceHandle: null, targetHandle: "input-1" },
        [inputNode, denseNode, concatNode],
        [edge],
      );
      expect(err).toBeNull();
    });

    it("rejects direct cycle connections", () => {
      const edge = { id: "e1", source: "concat-1", target: "dense-1" };
      const err = getConnectionError(
        { source: "dense-1", target: "concat-1", sourceHandle: null, targetHandle: "input-0" },
        [denseNode, concatNode],
        [edge],
      );
      expect(err).toBe("This connection would create a cycle");
    });

    it("rejects transitive cycle connections", () => {
      const dense2 = { ...denseNode, id: "dense-2" };
      const edges = [
        { id: "e1", source: "concat-1", target: "dense-1" },
        { id: "e2", source: "dense-1", target: "dense-2" },
      ];
      const err = getConnectionError(
        { source: "dense-2", target: "concat-1", sourceHandle: null, targetHandle: "input-0" },
        [concatNode, denseNode, dense2],
        edges,
      );
      expect(err).toBe("This connection would create a cycle");
    });

    it("allows valid skip connections without cycles", () => {
      const dense2 = { ...denseNode, id: "dense-2" };
      const edges = [
        { id: "e1", source: "in-1", target: "dense-1" },
        { id: "e2", source: "dense-1", target: "concat-1", targetHandle: "input-0" },
        { id: "e3", source: "in-1", target: "dense-2" },
      ];
      const err = getConnectionError(
        { source: "dense-2", target: "concat-1", sourceHandle: null, targetHandle: "input-1" },
        [inputNode, denseNode, dense2, concatNode],
        edges,
      );
      expect(err).toBeNull();
    });

    it("accepts multi-dimensional string and array shapes for input layer", () => {
      const stringRegistry: LayerRegistryResponse = {
        ...mockRegistryData,
        layers: {
          ...mockRegistryData.layers,
          core: [
            {
              ...mockRegistryData.layers.core[0],
              params: {
                ...mockRegistryData.layers.core[0].params,
                shape: {
                  ...mockRegistryData.layers.core[0].params.shape,
                  type: "string" as const,
                },
              },
            },
            mockRegistryData.layers.core[1],
          ],
        },
      };

      for (const validShape of ["28, 28, 3", [224, 224, 3], "50, 16", 784]) {
        const res = canSaveModel(
          "cnn-model",
          {
            nodes: [
              {
                id: "n1",
                type: "genericlayer",
                data: { layerType: "input", params: { shape: validShape } },
              },
              {
                id: "n2",
                type: "genericlayer",
                data: { layerType: "dense", params: { units: 10, activation: "relu" } },
              },
            ],
            edges: [{ source: "n1", target: "n2" }],
          },
          stringRegistry,
        );
        expect(res.valid).toBe(true);
      }

      for (const badShape of ["28, 0, 3", "28,,3", "abc", -4]) {
        const res = canSaveModel(
          "bad-cnn",
          {
            nodes: [
              {
                id: "n1",
                type: "genericlayer",
                data: { layerType: "input", params: { shape: badShape } },
              },
            ],
            edges: [],
          },
          stringRegistry,
        );
        expect(res.valid).toBe(false);
        expect(res.errors.some((e) => e.field === "shape")).toBe(true);
      }
    });

    it("rejects null and undefined shape values with a clear message", () => {
      const expected = "shape must be an integer or comma-separated integers (e.g., 28,28,3)";
      expect(validateShapeParam("shape", null)).toBe(expected);
      expect(validateShapeParam("shape", undefined)).toBe(expected);
    });

    it("rejects model names with invalid characters", () => {
      for (const badName of ["my model", "my/model", "model@1"]) {
        const res = canSaveModel(badName, { nodes: [], edges: [] }, mockRegistryData);
        expect(res.valid).toBe(false);
        expect(res.errors[0].field).toBe("name");
        expect(res.errors[0].message).toBe(
          "Model name can only contain letters, numbers, hyphens, and underscores",
        );
      }
    });
  });

  describe("validateParamValue", () => {
    it("rejects booleans, whitespace strings, and non-finite numbers for numeric params", () => {
      const intSpec = { name: "units", type: "int" as const, required: false, default: 32, min: 0 };
      const floatSpec = {
        name: "rate",
        type: "float" as const,
        required: false,
        default: 0.5,
        min: 0,
      };
      expect(validateParamValue("units", true, intSpec)).toBe("units must be an integer");
      expect(validateParamValue("units", "   ", intSpec)).toBe("units must be an integer");
      expect(validateParamValue("rate", false, floatSpec)).toBe("rate must be a number");
      expect(validateParamValue("rate", "   ", floatSpec)).toBe("rate must be a number");
      expect(validateParamValue("rate", Infinity, floatSpec)).toBe("rate must be a number");
    });
  });

  describe("generateModelJSON", () => {
    it("preserves sourceHandle and targetHandle when present and omits them when nullish", () => {
      const json = generateModelJSON({
        nodes: [
          {
            id: "in-1",
            type: "genericlayer",
            position: { x: 0, y: 0 },
            data: { layerType: "input", params: { shape: 10 } },
          },
          {
            id: "concat-1",
            type: "genericlayer",
            position: { x: 200, y: 0 },
            data: { layerType: "concatenate", params: { axis: -1 } },
          },
        ],
        edges: [
          { id: "e1", source: "in-1", target: "concat-1", targetHandle: "input-0" },
          {
            id: "e2",
            source: "in-1",
            target: "concat-1",
            sourceHandle: "out-0",
            targetHandle: "input-1",
          },
          { id: "e3", source: "in-1", target: "concat-1", sourceHandle: null, targetHandle: null },
        ],
      });

      expect(json.edges).toEqual([
        { source: "in-1", target: "concat-1", targetHandle: "input-0" },
        { source: "in-1", target: "concat-1", sourceHandle: "out-0", targetHandle: "input-1" },
        { source: "in-1", target: "concat-1" },
      ]);
    });
  });
});
