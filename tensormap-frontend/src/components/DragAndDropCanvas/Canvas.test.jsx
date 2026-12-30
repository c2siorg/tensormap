import { render, screen, fireEvent, act, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { RecoilRoot, useRecoilValue } from "recoil";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import Canvas from "./Canvas";
import { getAllModels, saveModel } from "../../services/ModelServices";
import { trainingHistory as trainingHistoryAtom, modelListSelector } from "../../shared/atoms";
import * as strings from "../../constants/Strings";
import {
  getMiniMapNodeColor,
  MINIMAP_NODE_COLORS,
  MINIMAP_FALLBACK_COLOR,
} from "../../constants/nodeColors";

// Mock ResizeObserver
window.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};

vi.mock("../../services/ModelServices", () => ({
  getAllModels: vi.fn().mockResolvedValue([]),
  getModelGraph: vi.fn().mockResolvedValue({ success: false }),
  saveModel: vi.fn(),
}));

// The canvas asks the backend to analyse the graph after every edit; these tests don't need it.
vi.mock("../../services/graphAnalysisService", () => ({
  analyzeGraph: vi.fn().mockResolvedValue({
    ok: true,
    complete: true,
    nodes: [],
    diagnostics: [],
    output_node_ids: [],
    total_params: 0,
    trainable_params: 0,
    non_trainable_params: 0,
    macs: 0,
    size_bytes: 0,
  }),
}));

// Only `merge` matters to the connection guard; Concatenate is the one layer
// the backend registry flags as accepting multiple inputs.
vi.mock("../../hooks/useLayerRegistry", async (importOriginal) => {
  const actual = await importOriginal();
  const specs = {
    input: { type_key: "input", display_name: "Input", merge: false, params: {} },
    dense: { type_key: "dense", display_name: "Dense", merge: false, params: {} },
    concatenate: { type_key: "concatenate", display_name: "Concatenate", merge: true, params: {} },
  };
  return { ...actual, getLayerSpec: (typeKey) => specs[typeKey] ?? null };
});

// Latest props the canvas handed to <ReactFlow>, so tests can drive the
// connection callbacks the way the library would.
const reactFlowProps = vi.hoisted(() => ({ current: null }));

vi.mock("reactflow", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    __esModule: true,
    // The real MiniMap measures the canvas through the ReactFlow store, which
    // jsdom cannot provide; record the props the canvas passes instead.
    MiniMap: (props) => (
      <div
        data-testid="rf__minimap"
        className={`react-flow__minimap ${props.className ?? ""}`}
        data-position={props.position}
        data-pannable={String(!!props.pannable)}
        data-zoomable={String(!!props.zoomable)}
        aria-label={props.ariaLabel}
      />
    ),
    default: (props) => {
      reactFlowProps.current = props;
      return renderMockReactFlow(props);
    },
  };
});

const renderMockReactFlow = (props) => (
  <div data-testid="mock-reactflow">
    <button
      data-testid="node-custominput"
      onMouseEnter={(e) =>
        props.onNodeMouseEnter(e, { id: "1", type: "custominput", position: { x: 0, y: 0 } })
      }
      onMouseLeave={(e) => props.onNodeMouseLeave(e, { id: "1", type: "custominput" })}
      onMouseMove={(e) => props.onNodeMouseMove?.(e)}
    >
      Node 1
    </button>
    <button
      data-testid="node-unknown"
      onMouseEnter={(e) =>
        props.onNodeMouseEnter(e, { id: "2", type: "unknown", position: { x: 0, y: 0 } })
      }
      onMouseLeave={(e) => props.onNodeMouseLeave(e, { id: "2", type: "unknown" })}
    >
      Node 2
    </button>
    {props.children}
  </div>
);

describe("Canvas Tooltip", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  const renderCanvas = () => {
    return render(
      <RecoilRoot>
        <MemoryRouter>
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );
  };

  it("shows tooltip after 250ms delay on node hover", async () => {
    renderCanvas();
    const node = screen.getByTestId("node-custominput");

    fireEvent.mouseEnter(node, { clientX: 100, clientY: 100 });

    // The role="tooltip" might be in the DOM with opacity-0 initially
    const tooltip = screen.getByRole("tooltip");
    expect(tooltip).toHaveClass("opacity-0");

    act(() => {
      vi.advanceTimersByTime(250);
    });

    // Now it should be visible
    expect(tooltip).toHaveClass("opacity-100");
    expect(tooltip).toHaveTextContent("Defines the shape and format of the input data.");

    fireEvent.mouseLeave(node);

    // State immediately updates to opacity-0
    expect(tooltip).toHaveClass("opacity-0");
  });

  it("does not flash tooltip if mouse leaves before 250ms", async () => {
    renderCanvas();
    const node = screen.getByTestId("node-custominput");

    fireEvent.mouseEnter(node);
    const tooltip = screen.getByRole("tooltip");
    expect(tooltip).toHaveClass("opacity-0");

    act(() => {
      vi.advanceTimersByTime(100);
    });

    fireEvent.mouseLeave(node);

    act(() => {
      vi.advanceTimersByTime(200);
    });

    // Should still be hidden (timeout was cleared)
    expect(tooltip).toHaveClass("opacity-0");
  });

  it("does not show tooltip for unknown node types", async () => {
    renderCanvas();
    const node = screen.getByTestId("node-unknown");

    fireEvent.mouseEnter(node);
    const tooltip = screen.getByRole("tooltip");

    act(() => {
      vi.advanceTimersByTime(300);
    });

    expect(tooltip).toHaveClass("opacity-0");
  });
});

describe("Canvas MiniMap", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("renders a pannable, zoomable minimap on an empty canvas", () => {
    render(
      <RecoilRoot>
        <MemoryRouter>
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );

    const minimap = screen.getByTestId("rf__minimap");
    expect(minimap).toBeInTheDocument();
    expect(minimap).toHaveAttribute("data-position", "bottom-right");
    expect(minimap).toHaveAttribute("data-pannable", "true");
    expect(minimap).toHaveAttribute("data-zoomable", "true");
  });

  it("hides the minimap when the canvas is too narrow to fit it beside the controls", () => {
    render(
      <RecoilRoot>
        <MemoryRouter>
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );

    expect(screen.getByTestId("rf__minimap")).toHaveClass("!hidden", "xl:!block");
  });

  it("returns a distinct color for every bespoke node type", () => {
    const types = Object.keys(MINIMAP_NODE_COLORS);
    expect(types).toHaveLength(7);

    const colors = types.map((type) => getMiniMapNodeColor({ type }));
    expect(new Set(colors).size).toBe(types.length);
    colors.forEach((color) => expect(color).not.toBe(MINIMAP_FALLBACK_COLOR));
  });

  it("falls back to a neutral color for registry-driven and unknown node types", () => {
    expect(getMiniMapNodeColor({ type: "genericlayer" })).toBe(MINIMAP_FALLBACK_COLOR);
    expect(getMiniMapNodeColor({ type: "lstm" })).toBe(MINIMAP_FALLBACK_COLOR);
    expect(getMiniMapNodeColor({})).toBe(MINIMAP_FALLBACK_COLOR);
  });
});

describe("Canvas undo for moved layers", () => {
  const DRAFT_KEY = "tensormap_draft_default";
  const START = { x: 0, y: 0 };
  const MOVED = { x: 120, y: 80 };
  const layer = (id) => ({
    id,
    type: "genericlayer",
    position: START,
    data: { layerType: "dense", params: {}, label: "dense" },
  });

  const renderCanvas = () => {
    localStorage.setItem(
      DRAFT_KEY,
      JSON.stringify({ modelName: "", nodes: [layer("n1"), layer("n2")], edges: [] }),
    );
    render(
      <RecoilRoot>
        <MemoryRouter>
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );
  };

  const positions = () => reactFlowProps.current.nodes.map((n) => n.position);
  const change = (changes) => act(() => reactFlowProps.current.onNodesChange(changes));

  // Replays what ReactFlow sends for a mouse gesture on the given layers. It ends every
  // gesture, also a plain click, with a position change that has no `position`.
  const mouseGesture = (ids, position, { box = false } = {}) => {
    const [startEvent, stopEvent] = box
      ? ["onSelectionDragStart", "onSelectionDragStop"]
      : ["onNodeDragStart", "onNodeDragStop"];
    const fire = (name) => {
      const dragged = reactFlowProps.current.nodes.filter((n) => ids.includes(n.id));
      act(() => reactFlowProps.current[name]?.({}, box ? dragged : dragged[0], dragged));
    };

    fire(startEvent);
    if (position) {
      change(ids.map((id) => ({ id, type: "position", dragging: true, position })));
    }
    change(ids.map((id) => ({ id, type: "position", dragging: false })));
    fire(stopEvent);
  };

  afterEach(() => {
    localStorage.removeItem(DRAFT_KEY);
    vi.clearAllMocks();
  });

  it("puts a dragged layer back in its old position", () => {
    renderCanvas();
    mouseGesture(["n1"], MOVED);
    expect(positions()).toEqual([MOVED, START]);

    fireEvent.click(screen.getByTitle(/^Undo/));
    expect(positions()).toEqual([START, START]);

    fireEvent.click(screen.getByTitle(/^Redo/));
    expect(positions()).toEqual([MOVED, START]);
  });

  it("puts box-selected layers back in their old positions", () => {
    renderCanvas();
    mouseGesture(["n1", "n2"], MOVED, { box: true });
    expect(positions()).toEqual([MOVED, MOVED]);

    fireEvent.click(screen.getByTitle(/^Undo/));
    expect(positions()).toEqual([START, START]);
  });

  it("puts a layer moved with the arrow keys back in its old position", () => {
    renderCanvas();
    change([{ id: "n1", type: "position", dragging: false, position: { x: 5, y: 0 } }]);

    fireEvent.click(screen.getByTitle(/^Undo/));
    expect(positions()).toEqual([START, START]);
  });

  it("keeps the undo and redo history when a layer is only clicked", () => {
    renderCanvas();
    act(() => reactFlowProps.current.onConnect({ source: "n1", target: "n2" }));
    fireEvent.click(screen.getByTitle(/^Undo/));
    expect(reactFlowProps.current.edges).toHaveLength(0);

    mouseGesture(["n1"], null);

    expect(screen.getByTitle(/^Undo/)).toBeDisabled();
    fireEvent.click(screen.getByTitle(/^Redo/));
    expect(reactFlowProps.current.edges).toHaveLength(1);
  });
});

describe("Canvas connection guard", () => {
  // Canvas restores this draft on mount (no projectId in MemoryRouter).
  const DRAFT_KEY = "tensormap_draft_default";
  const layer = (id, layerType) => ({
    id,
    type: "genericlayer",
    position: { x: 0, y: 0 },
    data: { layerType, params: {}, label: layerType },
  });
  const draft = {
    modelName: "",
    nodes: [
      layer("n1", "input"),
      layer("n2", "dense"),
      layer("n3", "dense"),
      layer("n4", "concatenate"),
    ],
    edges: [
      { id: "e1", source: "n1", target: "n2" },
      { id: "e2", source: "n1", target: "n4", targetHandle: "input-0" },
    ],
  };
  const connection = (source, target, targetHandle = null) => ({
    source,
    sourceHandle: null,
    target,
    targetHandle,
  });

  const renderCanvas = () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
    return render(
      <RecoilRoot>
        <MemoryRouter>
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );
  };

  const attempt = (conn) => {
    let result;
    act(() => {
      result = reactFlowProps.current.isValidConnection(conn);
    });
    return result;
  };

  afterEach(() => {
    localStorage.removeItem(DRAFT_KEY);
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  it("refuses a self-loop", () => {
    renderCanvas();
    expect(attempt(connection("n2", "n2"))).toBe(false);
    expect(screen.getByRole("alert")).toHaveTextContent("A layer cannot connect to itself");
  });

  it("refuses a duplicate edge", () => {
    renderCanvas();
    expect(attempt(connection("n1", "n2"))).toBe(false);
    expect(screen.getByRole("alert")).toHaveTextContent("These layers are already connected");
  });

  it("refuses an incoming connection to an input layer", () => {
    renderCanvas();
    expect(attempt(connection("n2", "n1"))).toBe(false);
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Input layers cannot have incoming connections",
    );
  });

  it("refuses a second input on a single-input layer", () => {
    renderCanvas();
    expect(attempt(connection("n3", "n2"))).toBe(false);
    expect(screen.getByRole("alert")).toHaveTextContent("Dense accepts only one input");
  });

  it("allows a second input on a merge layer", () => {
    renderCanvas();
    expect(attempt(connection("n3", "n4", "input-1"))).toBe(true);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("accepts a valid connection, adds the edge and pushes an undo snapshot", () => {
    renderCanvas();
    const undoButton = screen.getByTitle(/^Undo/);
    expect(undoButton).toBeDisabled();
    expect(reactFlowProps.current.edges).toHaveLength(2);

    const conn = connection("n2", "n3");
    expect(attempt(conn)).toBe(true);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    act(() => {
      reactFlowProps.current.onConnect(conn);
    });

    expect(reactFlowProps.current.edges).toHaveLength(3);
    expect(reactFlowProps.current.edges[2]).toMatchObject({ source: "n2", target: "n3" });
    expect(undoButton).toBeEnabled();
  });

  it("dismisses the notice after 3 seconds", () => {
    vi.useFakeTimers();
    renderCanvas();
    attempt(connection("n2", "n2"));
    expect(screen.getByRole("alert")).toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(2999);
    });
    expect(screen.getByRole("alert")).toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("clears the notice as soon as a valid connection is made", () => {
    renderCanvas();
    attempt(connection("n3", "n2"));
    expect(screen.getByRole("alert")).toBeInTheDocument();

    act(() => {
      reactFlowProps.current.onConnect(connection("n2", "n3"));
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});

describe("Canvas — trainingHistory atom shape after saveModel", () => {
  afterEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
  });

  it("stores raw model objects with model_name so modelListSelector derives valid options", async () => {
    saveModel.mockResolvedValue({ success: true, message: "Saved", data: {} });
    getAllModels
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([{ id: 7, model_name: "my_saved_model" }]);

    let latestHistory = [];
    let latestOptions = [];
    function HistoryProbe() {
      latestHistory = useRecoilValue(trainingHistoryAtom);
      latestOptions = useRecoilValue(modelListSelector);
      return null;
    }

    const savedGraph = {
      nodes: [
        { id: "n1", type: "inputNode", position: { x: 0, y: 0 }, data: { layerType: "input" } },
        { id: "n2", type: "denseNode", position: { x: 100, y: 0 }, data: { layerType: "dense" } },
      ],
      edges: [{ id: "e1", source: "n1", target: "n2" }],
      modelName: "my_saved_model",
    };
    localStorage.setItem("tensormap_draft_global", JSON.stringify(savedGraph));

    render(
      <RecoilRoot>
        <MemoryRouter>
          <HistoryProbe />
          <Canvas />
        </MemoryRouter>
      </RecoilRoot>,
    );

    act(() => {
      reactFlowProps.current.onInit({
        toObject: () => ({ nodes: savedGraph.nodes, edges: savedGraph.edges }),
      });
    });

    fireEvent.change(screen.getByPlaceholderText("Enter model name"), {
      target: { value: "my_saved_model" },
    });

    const saveButton = screen.getByRole("button", { name: /save/i });
    expect(saveButton).toBeEnabled();
    fireEvent.click(saveButton);

    await waitFor(() => {
      expect(latestHistory).toEqual([{ id: 7, model_name: "my_saved_model" }]);
    });

    expect(latestOptions).toEqual([
      {
        label: `my_saved_model${strings.MODEL_EXTENSION}`,
        value: "my_saved_model",
        id: 7,
      },
    ]);
  });
});

describe("Canvas — cross-project draft isolation", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
    localStorage.clear();
  });

  it("does not overwrite Project B's draft with Project A's nodes when switching projects", async () => {
    vi.useFakeTimers();

    const projectADraft = {
      nodes: [{ id: "node-a", type: "custominput", position: { x: 10, y: 20 }, data: {} }],
      edges: [],
      modelName: "model_a",
    };
    localStorage.setItem("tensormap_draft_project-a", JSON.stringify(projectADraft));

    // Keep Project B's DB lookup pending past the 500ms draft-save debounce.
    getAllModels.mockImplementation((pid) => {
      if (pid === "project-b") {
        return new Promise(() => {});
      }
      return Promise.resolve([]);
    });

    let navigateTo;
    function NavHelper() {
      navigateTo = useNavigate();
      return null;
    }

    render(
      <RecoilRoot>
        <MemoryRouter initialEntries={["/projects/project-a/canvas"]}>
          <NavHelper />
          <Routes>
            <Route path="/projects/:projectId/canvas" element={<Canvas />} />
          </Routes>
        </MemoryRouter>
      </RecoilRoot>,
    );

    // Project A's draft is loaded.
    expect(reactFlowProps.current.nodes).toHaveLength(1);
    expect(reactFlowProps.current.nodes[0].id).toBe("node-a");

    // Switch directly to Project B while Canvas remains mounted.
    act(() => {
      navigateTo("/projects/project-b/canvas");
    });

    // Advance past the 500ms draft-saver debounce while Project B is still loading.
    act(() => {
      vi.advanceTimersByTime(600);
    });

    expect(localStorage.getItem("tensormap_draft_project-b")).toBeNull();
    expect(reactFlowProps.current.nodes).toEqual([]);
    expect(JSON.parse(localStorage.getItem("tensormap_draft_project-a")).modelName).toBe("model_a");
  });
});
