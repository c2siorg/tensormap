import { useState, useRef, useCallback, useEffect, useMemo } from "react";
import { useParams } from "react-router-dom";
import { createPortal } from "react-dom";
import { Trash2, Undo2, Redo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import ReactFlow, {
  ReactFlowProvider,
  addEdge,
  useNodesState,
  useEdgesState,
  Controls,
  Background,
  BackgroundVariant,
  MiniMap,
  Panel,
} from "reactflow";
import { useRecoilState } from "recoil";
import * as strings from "../../constants/Strings";
import logger from "../../shared/logger";
import FeedbackDialog from "../shared/FeedbackDialog";
import "reactflow/dist/style.css";
import InputNode from "./CustomNodes/InputNode/InputNode";
import DenseNode from "./CustomNodes/DenseNode/DenseNode";
import FlattenNode from "./CustomNodes/FlattenNode/FlattenNode";
import ConvNode from "./CustomNodes/ConvNode/ConvNode";
import DropoutNode from "./CustomNodes/DropoutNode/DropoutNode";
import MaxPoolingNode from "./CustomNodes/MaxPoolingNode/MaxPoolingNode";
import GlobalAvgPoolNode from "./CustomNodes/GlobalAvgPoolNode/GlobalAvgPoolNode";
import GenericLayerNode from "../nodes/GenericLayerNode";
import Sidebar from "./Sidebar";
import NodePropertiesPanel from "./NodePropertiesPanel";
import { canSaveModelSimple, generateModelJSON, getConnectionError } from "./Helpers";
import ModelSummaryPanel from "./ModelSummaryPanel";
import GraphAnalysisPanel from "./GraphAnalysisPanel";
import { decorateNodes } from "./analysisView";
import { useGraphAnalysis } from "../../hooks/useGraphAnalysis";
import { getAllModels, getModelGraph, saveModel } from "../../services/ModelServices";
import { trainingHistory as trainingHistoryAtom } from "../../shared/atoms";
import ContextMenu from "./ContextMenu";
import useUndoRedo from "../../hooks/useUndoRedo";
import { useLayerRegistry, getLayerSpec, getAllLayerSpecs } from "../../hooks/useLayerRegistry";
import { LEGACY_TYPE_MAP } from "../../types/registry";
import { getMiniMapNodeColor } from "../../constants/nodeColors";

// How long the "connection refused" notice stays on the canvas.
const CONNECTION_NOTICE_MS = 3000;

const isMac =
  typeof navigator !== "undefined"
    ? navigator.userAgentData
      ? navigator.userAgentData.platform.toLowerCase().includes("mac")
      : /Mac/i.test(navigator.platform)
    : false;

// Every registry layer key must render through GenericLayerNode so models
// saved with the layer key as their node type (e.g. "dense", "input") still
// render correctly when reloaded from the backend. Built from the live layer
// registry so backend-added layer types are covered without manual updates.
function buildNodeTypes() {
  const registryNodeTypes = Object.fromEntries(
    getAllLayerSpecs().map((spec) => [spec.type_key, GenericLayerNode]),
  );
  return { ...staticNodeTypes, ...registryNodeTypes };
}

const staticNodeTypes = {
  custominput: InputNode,
  customdense: DenseNode,
  customflatten: FlattenNode,
  customconv: ConvNode,
  customdropout: DropoutNode,
  custommaxpool: MaxPoolingNode,
  customglobalavgpool: GlobalAvgPoolNode,
  genericlayer: GenericLayerNode, // New registry-driven node
};

// Keys MUST match nodeTypes above. Add a description when adding a node type.
const nodeDescriptions = {
  custominput: "Defines the shape and format of the input data.",
  customdense: "Applies a learned linear transformation to the input.",
  customflatten: "Reduces spatial dimensions to a 1D vector.",
  customconv: "Applies a convolution filter to extract spatial features.",
  customdropout: "Randomly drops a fraction of inputs during training to reduce overfitting.",
  custommaxpool: "Downsamples by taking the maximum value in each pooling window.",
  customglobalavgpool: "Averages each feature map down to a single value.",
};

const getTooltipStyle = (x, y) => {
  const tooltipWidth = 200;
  const tooltipHeight = 40;
  const margin = 8;
  const adjustedX =
    typeof window !== "undefined"
      ? Math.min(
          Math.max(x, tooltipWidth / 2 + margin),
          window.innerWidth - tooltipWidth / 2 - margin,
        )
      : x;
  const isNearTop = y < tooltipHeight + 20;
  const adjustedY = isNearTop ? y + 20 : y - 15;
  const transformY = isNearTop ? "translateY(0)" : "translateY(-100%)";
  return {
    top: adjustedY,
    left: adjustedX,
    transform: `translateX(-50%) ${transformY}`,
  };
};

function Canvas() {
  const { projectId } = useParams();
  const reactFlowWrapper = useRef(null);
  const [, setTrainingHistory] = useRecoilState(trainingHistoryAtom);
  const [nodes, setNodes, onNodesChange] = useNodesState([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const [reactFlowInstance, setReactFlowInstance] = useState(null);
  const [modelName, setModelName] = useState("");
  const [selectedNodeId, setSelectedNodeId] = useState(null);
  const [tooltip, setTooltip] = useState({ show: false, text: "", x: 0, y: 0 });
  const hoverTimeoutRef = useRef(null);
  const [modelSummary, setModelSummary] = useState(null);
  const [feedbackDialog, setFeedbackDialog] = useState({
    open: false,
    success: false,
    message: "",
    detail: "",
  });
  const [contextMenu, setContextMenu] = useState({ nodeId: null, x: 0, y: 0 });
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [nodeToDelete, setNodeToDelete] = useState(null);
  const [connectionNotice, setConnectionNotice] = useState(null);
  const connectionNoticeTimerRef = useRef(null);
  const defaultViewport = { x: 10, y: 15, zoom: 0.5 };

  // Hook to get layer registry (getLayerSpec uses the cached registry internally).
  // The returned `registry` object changes once the fetch resolves, which is what
  // rebuilds nodeTypes with the full set of registry layer keys.
  const { registry: layerRegistry } = useLayerRegistry();

  // Recomputed only when the registry loads/changes; stable otherwise so
  // ReactFlow isn't handed a fresh nodeTypes object on every render.
  // eslint-disable-next-line react-hooks/exhaustive-deps -- layerRegistry is read inside buildNodeTypes via the module cache
  const nodeTypes = useMemo(() => buildNodeTypes(), [layerRegistry]);

  const draftKey = `tensormap_draft_${projectId || "default"}`;
  const isLoaded = useRef(false);
  const loadedDraftKeyRef = useRef(null);
  const [hasDraft, setHasDraft] = useState(() => {
    try {
      return !!localStorage.getItem(draftKey);
    } catch (e) {
      return false;
    }
  });

  const nodesRef = useRef(nodes);
  const edgesRef = useRef(edges);

  useEffect(() => {
    nodesRef.current = nodes;
  }, [nodes]);

  useEffect(() => {
    edgesRef.current = edges;
  }, [edges]);

  const { takeSnapshot, undo, redo, resetHistory, canUndo, canRedo } = useUndoRedo(
    setNodes,
    setEdges,
    nodesRef,
    edgesRef,
  );

  /**
   * Guard flag that suppresses snapshot-taking while undo/redo is restoring
   * state. Set synchronously before calling undo/redo and cleared in a
   * useEffect after the React render cycle completes.
   */
  const isRestoringRef = useRef(false);

  // Reset the restoring flag after each render so that subsequent
  // onNodesChange / onEdgesChange callbacks triggered by the state update
  // are no longer suppressed.
  useEffect(() => {
    isRestoringRef.current = false;
  });

  const takeSnapshotAndUpdate = useCallback(
    (currentNodes, currentEdges) => {
      if (isRestoringRef.current) return;
      takeSnapshot(currentNodes, currentEdges);
    },
    [takeSnapshot],
  );

  const performUndo = useCallback(() => {
    isRestoringRef.current = true;
    undo();
  }, [undo]);

  const performRedo = useCallback(() => {
    isRestoringRef.current = true;
    redo();
  }, [redo]);

  const undoRef = useRef(performUndo);
  const redoRef = useRef(performRedo);

  useEffect(() => {
    undoRef.current = performUndo;
    redoRef.current = performRedo;
  }, [performUndo, performRedo]);

  useEffect(() => {
    const handleKeyDown = (event) => {
      const el = document.activeElement;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || el?.isContentEditable) return;

      const modKey = isMac ? event.metaKey : event.ctrlKey;

      if (modKey && !event.shiftKey && event.code === "KeyZ") {
        event.preventDefault();
        event.stopPropagation();
        undoRef.current();
      } else if (
        (modKey && event.code === "KeyY") ||
        (modKey && event.shiftKey && event.code === "KeyZ")
      ) {
        event.preventDefault();
        event.stopPropagation();
        redoRef.current();
      }
    };

    document.addEventListener("keydown", handleKeyDown, true);
    return () => document.removeEventListener("keydown", handleKeyDown, true);
  }, []);

  // Auto-load the project's first saved model or draft on mount or project switch
  useEffect(() => {
    let cancelled = false;
    isLoaded.current = false;
    loadedDraftKeyRef.current = null;
    setNodes([]);
    setEdges([]);
    setModelName("");
    resetHistory();
    try {
      setHasDraft(!!localStorage.getItem(draftKey));
    } catch {
      setHasDraft(false);
    }

    async function loadModel() {
      // 1. Try loading from draft first
      try {
        const draftStr = localStorage.getItem(draftKey);
        if (draftStr) {
          const draft = JSON.parse(draftStr);
          if (draft.nodes?.length > 0 || draft.edges?.length > 0 || draft.modelName) {
            if (!cancelled) {
              setNodes(draft.nodes || []);
              setEdges(draft.edges || []);
              setModelName(draft.modelName || "");
              setHasDraft(true);
              loadedDraftKeyRef.current = draftKey;
              isLoaded.current = true;
            }
            return;
          }
        }
      } catch (e) {
        logger.error("Failed to load draft:", e);
      }

      // 2. Fallback to loading from DB
      try {
        const modelObjects = await getAllModels(projectId);
        if (cancelled || !modelObjects || modelObjects.length === 0) {
          if (!cancelled) {
            loadedDraftKeyRef.current = draftKey;
            isLoaded.current = true;
          }
          return;
        }

        const result = await getModelGraph(modelObjects[0].model_name, projectId);

        if (cancelled || !result.success) {
          if (!cancelled) {
            loadedDraftKeyRef.current = draftKey;
            isLoaded.current = true;
          }
          return;
        }

        const { graph, model_name } = result.data;

        const loadedNodes = (graph.nodes || []).map((node, i) => ({
          id: node.id,
          type: node.type,
          position: node.position || { x: 100, y: i * 200 },
          data: {
            label: `${node.type} node`,
            // The saved node type is either a registry layer key ("dense") or a
            // legacy custom type ("customdense"); normalize to the registry key
            // so GenericLayerNode can look it up.
            layerType: LEGACY_TYPE_MAP[node.type] || node.type,
            params: node.data?.params || {},
          },
        }));

        const loadedEdges = (graph.edges || []).map((edge) => ({
          id: edge.id || `e-${edge.source}-${edge.target}`,
          source: edge.source,
          target: edge.target,
        }));

        if (!cancelled) {
          setNodes(loadedNodes);
          setEdges(loadedEdges);
          setModelName(model_name);
          loadedDraftKeyRef.current = draftKey;
          isLoaded.current = true;

          setTrainingHistory(modelObjects);
        }
      } catch (err) {
        logger.error("Failed to auto-load model:", err);
        if (!cancelled) {
          loadedDraftKeyRef.current = draftKey;
          isLoaded.current = true;
        }
      }
    }
    loadModel();
    return () => {
      cancelled = true;
    };
  }, [projectId, setNodes, setEdges, setTrainingHistory, draftKey, resetHistory]);

  // Handle debounced saving of draft
  useEffect(() => {
    if (!isLoaded.current || loadedDraftKeyRef.current !== draftKey) return;

    const timer = setTimeout(() => {
      if (nodes.length === 0 && edges.length === 0 && !modelName) {
        try {
          localStorage.removeItem(draftKey);
        } catch (e) {
          logger.error("Failed to remove draft:", e);
        }
        setHasDraft(false);
        return;
      }

      try {
        localStorage.setItem(draftKey, JSON.stringify({ nodes, edges, modelName }));
        setHasDraft(true);
      } catch (e) {
        logger.error("Failed to save draft:", e);
      }
    }, 500);

    return () => clearTimeout(timer);
  }, [nodes, edges, modelName, draftKey]);

  const handleDiscardDraft = useCallback(() => {
    try {
      localStorage.removeItem(draftKey);
    } catch (e) {
      logger.error("Failed to remove draft:", e);
    }
    setHasDraft(false);
    setNodes([]);
    setEdges([]);
    setModelName("");
    resetHistory();
  }, [draftKey, setNodes, setEdges, resetHistory]);

  const showConnectionNotice = useCallback((message) => {
    setConnectionNotice(message);
    if (connectionNoticeTimerRef.current) clearTimeout(connectionNoticeTimerRef.current);
    connectionNoticeTimerRef.current = setTimeout(
      () => setConnectionNotice(null),
      CONNECTION_NOTICE_MS,
    );
  }, []);

  const clearConnectionNotice = useCallback(() => {
    if (connectionNoticeTimerRef.current) clearTimeout(connectionNoticeTimerRef.current);
    connectionNoticeTimerRef.current = null;
    setConnectionNotice(null);
  }, []);

  useEffect(() => {
    return () => {
      if (connectionNoticeTimerRef.current) clearTimeout(connectionNoticeTimerRef.current);
    };
  }, []);

  // ReactFlow calls this on every pointer move near a handle while an edge is
  // being dragged, so the handle is marked invalid before the drop and the
  // notice names the reason. Reads the refs so the callback stays stable.
  const isValidConnection = useCallback(
    (connection) => {
      const error = getConnectionError(connection, nodesRef.current, edgesRef.current);
      if (error) showConnectionNotice(error);
      return !error;
    },
    [showConnectionNotice],
  );

  const onConnect = useCallback(
    (params) => {
      clearConnectionNotice();
      takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
      setEdges((eds) => addEdge(params, eds));
    },
    [setEdges, takeSnapshotAndUpdate, clearConnectionNotice],
  );

  const handleNodesChange = useCallback(
    (changes) => {
      const hasRemoval = changes.some((c) => c.type === "remove");
      // ReactFlow also ends every mouse drag and plain click with a position change, but
      // without a `position`. onNodeDragStop records those, with the state before the drag.
      const hasKeyboardMove = changes.some(
        (c) => c.type === "position" && c.position && !c.dragging,
      );
      if (hasRemoval || hasKeyboardMove) {
        takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
      }
      onNodesChange(changes);
    },
    [onNodesChange, takeSnapshotAndUpdate],
  );

  const handleEdgesChange = useCallback(
    (changes) => {
      const hasRemoval = changes.some((change) => change.type === "remove");
      if (hasRemoval) {
        takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
      }
      onEdgesChange(changes);
    },
    [onEdgesChange, takeSnapshotAndUpdate],
  );

  /**
   * Track per-node start positions for drag operations. On the first
   * onNodeDragStart in a gesture we capture a single snapshot of the
   * canvas state (snapshotNodes / snapshotEdges) and begin recording
   * each dragged node's original position. On each onNodeDragStop we
   * remove the node from the map and, once all nodes have been dropped,
   * commit the snapshot only if at least one node actually moved.
   */
  const dragStartStateRef = useRef(null);

  const onNodeDragStart = useCallback((_event, node) => {
    if (!dragStartStateRef.current) {
      // First node in this drag gesture — capture canvas snapshot
      dragStartStateRef.current = {
        snapshotNodes: nodesRef.current,
        snapshotEdges: edgesRef.current,
        starts: {},
      };
    }
    dragStartStateRef.current.starts[node.id] = { ...node.position };
  }, []);

  const onNodeDragStop = useCallback(
    (_event, node) => {
      const state = dragStartStateRef.current;
      if (!state) return;

      const startPos = state.starts[node.id];
      if (startPos) {
        const dx = Math.abs(node.position.x - startPos.x);
        const dy = Math.abs(node.position.y - startPos.y);
        if (dx > 0.5 || dy > 0.5) {
          state.moved = true;
        }
        delete state.starts[node.id];
      }

      // All dragged nodes have been dropped
      if (Object.keys(state.starts).length === 0) {
        if (state.moved) {
          takeSnapshotAndUpdate(state.snapshotNodes, state.snapshotEdges);
        }
        dragStartStateRef.current = null;
      }
    },
    [takeSnapshotAndUpdate],
  );

  const onDragOver = useCallback((event) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
  }, []);

  const modelData =
    reactFlowInstance === null ? { nodes: [], edges: [] } : reactFlowInstance.toObject();

  const selectedNode = selectedNodeId ? nodes.find((n) => n.id === selectedNodeId) : null;

  // Live static analysis: inferred shapes on the nodes and a list of problems below the canvas.
  const {
    analysis,
    loading: analysisLoading,
    error: analysisError,
    isStale: analysisIsStale,
  } = useGraphAnalysis(nodes, edges);
  const displayNodes = useMemo(() => decorateNodes(nodes, analysis), [nodes, analysis]);

  const focusNode = useCallback(
    (nodeId) => {
      setSelectedNodeId(nodeId);
      reactFlowInstance?.fitView({ nodes: [{ id: nodeId }], duration: 300, maxZoom: 1 });
    },
    [reactFlowInstance],
  );

  const onNodeClick = useCallback((_event, node) => {
    setSelectedNodeId(node.id);
  }, []);

  const closeContextMenu = useCallback(() => {
    setContextMenu({ nodeId: null, x: 0, y: 0 });
  }, []);

  const onPaneClick = useCallback(() => {
    setSelectedNodeId(null);
    closeContextMenu();
  }, [closeContextMenu]);

  const onNodeContextMenu = useCallback((event, node) => {
    event.preventDefault();
    setContextMenu({ nodeId: node.id, x: event.clientX, y: event.clientY });
  }, []);

  const onNodeMouseEnter = useCallback((event, node) => {
    if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    const description = nodeDescriptions[node.type];
    if (description) {
      const x = event.clientX;
      const y = event.clientY - 15;
      hoverTimeoutRef.current = setTimeout(() => {
        setTooltip({ show: true, text: description, x, y });
      }, 250);
    }
  }, []);

  const onNodeMouseMove = useCallback((event) => {
    setTooltip((prev) => {
      if (!prev.show) return prev;
      return { ...prev, x: event.clientX, y: event.clientY - 15 };
    });
  }, []);

  const onNodeMouseLeave = useCallback(() => {
    if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    setTooltip({ show: false, text: "", x: 0, y: 0 });
  }, []);

  useEffect(() => {
    return () => {
      if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    };
  }, []);

  const duplicateNode = useCallback(() => {
    takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
    setNodes((nds) => {
      const source = nds.find((n) => n.id === contextMenu.nodeId);
      if (!source) return nds;
      const duplicate = {
        id: crypto.randomUUID(),
        type: source.type,
        position: { x: source.position.x + 50, y: source.position.y + 50 },
        data: {
          label: source.data.label,
          params: { ...source.data.params },
          // Registry-driven nodes carry their real layer key only in
          // data.layerType; dropping it here would reproduce the
          // "Unknown layer type: genericlayer" save failure.
          ...(source.data.layerType !== undefined ? { layerType: source.data.layerType } : {}),
        },
      };
      return nds.concat(duplicate);
    });
    closeContextMenu();
  }, [contextMenu.nodeId, setNodes, closeContextMenu, takeSnapshotAndUpdate]);

  const deleteNode = useCallback(() => {
    setNodeToDelete(contextMenu.nodeId);
    setDeleteConfirmOpen(true);
    closeContextMenu();
  }, [contextMenu.nodeId, closeContextMenu]);

  const confirmDeleteNode = useCallback(() => {
    if (!nodeToDelete) return;
    takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
    setSelectedNodeId((prev) => (prev === nodeToDelete ? null : prev));
    setNodes((nds) => nds.filter((n) => n.id !== nodeToDelete));
    setEdges((eds) => eds.filter((e) => e.source !== nodeToDelete && e.target !== nodeToDelete));
    setDeleteConfirmOpen(false);
    setNodeToDelete(null);
  }, [nodeToDelete, setNodes, setEdges, takeSnapshotAndUpdate]);

  const onNodeUpdate = useCallback(
    (nodeId, newParams) => {
      takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
      setNodes((nds) =>
        nds.map((node) => {
          if (node.id === nodeId) {
            return { ...node, data: { ...node.data, params: newParams } };
          }
          return node;
        }),
      );
    },
    [setNodes, takeSnapshotAndUpdate],
  );

  const closeFeedback = () => {
    setFeedbackDialog((prev) => ({ ...prev, open: false }));
  };

  const handleClearAll = useCallback(() => {
    takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
    setNodes([]);
    setEdges([]);
    setModelName("");
    setSelectedNodeId(null);
    setClearConfirmOpen(false);
  }, [setNodes, setEdges, takeSnapshotAndUpdate]);

  const modelSaveHandler = () => {
    const data = {
      model: {
        ...generateModelJSON(reactFlowInstance.toObject()),
        model_name: modelName,
      },
      model_name: modelName,
      project_id: projectId || null,
    };

    saveModel(data)
      .then((resp) => {
        if (resp.success) {
          setModelSummary(resp.data?.summary || null);
          try {
            localStorage.removeItem(draftKey);
            setHasDraft(false);
          } catch (e) {
            logger.error("Failed to clear draft on save:", e);
          }
          // Re-fetch the model list so the new entry has its DB id
          getAllModels(projectId)
            .then((modelObjects) => {
              setTrainingHistory(modelObjects);
            })
            .catch(() => {});
        }
        setFeedbackDialog({
          open: true,
          success: resp.success,
          message: resp.success
            ? strings.MODEL_VALIDATION_MODAL_MESSAGE
            : strings.PROCESS_FAIL_MODEL_MESSAGE,
          detail: resp.message,
        });
      })
      .catch((error) => {
        logger.error(error);
        setModelSummary(null);
        setFeedbackDialog({
          open: true,
          success: false,
          message: strings.PROCESS_FAIL_MODEL_MESSAGE,
          detail: error.message || "Model save failed",
        });
      });
  };

  const onDrop = useCallback(
    (event) => {
      event.preventDefault();

      const reactFlowBounds = reactFlowWrapper.current.getBoundingClientRect();
      const typeKey = event.dataTransfer.getData("application/reactflow");

      if (typeof typeKey === "undefined" || !typeKey) {
        return;
      }

      const position = reactFlowInstance.project({
        x: event.clientX - reactFlowBounds.left,
        y: event.clientY - reactFlowBounds.top,
      });

      // Get layer spec from registry
      const layerSpec = getLayerSpec(typeKey);

      if (!layerSpec) {
        logger.error(`Unknown layer type: ${typeKey}`);
        return;
      }

      // Build default params from registry spec
      const defaultParams = {};
      Object.entries(layerSpec.params).forEach(([paramName, paramSpec]) => {
        defaultParams[paramName] = paramSpec.default ?? null;
      });

      const newNode = {
        id: crypto.randomUUID(),
        type: "genericlayer",
        position,
        data: {
          layerType: typeKey,
          params: defaultParams,
          label: layerSpec.display_name,
        },
      };

      takeSnapshotAndUpdate(nodesRef.current, edgesRef.current);
      setNodes((nds) => nds.concat(newNode));
    },
    [reactFlowInstance, setNodes, takeSnapshotAndUpdate],
  );

  return (
    <>
      <FeedbackDialog
        open={feedbackDialog.open}
        onClose={closeFeedback}
        success={feedbackDialog.success}
        message={feedbackDialog.message}
        detail={feedbackDialog.detail}
      />
      {createPortal(
        <div
          id="node-tooltip"
          role="tooltip"
          className={`fixed z-50 pointer-events-none px-3 py-2 text-sm text-white bg-gray-800 rounded shadow-lg max-w-xs transition-opacity duration-200 ${
            tooltip.show ? "opacity-100" : "opacity-0"
          }`}
          style={getTooltipStyle(tooltip.x, tooltip.y)}
        >
          {tooltip.text}
        </div>,
        document.body,
      )}
      <Dialog open={deleteConfirmOpen} onOpenChange={setDeleteConfirmOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete node</DialogTitle>
            <DialogDescription>
              This will remove the node and all its connections. You can undo with{" "}
              {isMac ? "⌘Z" : "Ctrl+Z"}.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteConfirmOpen(false)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={confirmDeleteNode}>
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <Dialog open={clearConfirmOpen} onOpenChange={setClearConfirmOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Clear canvas</DialogTitle>
            <DialogDescription>
              This will remove all {nodes.length} node{nodes.length !== 1 ? "s" : ""} and their
              connections. You can undo this with {isMac ? "⌘Z" : "Ctrl+Z"}.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setClearConfirmOpen(false)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={handleClearAll}>
              Clear All
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <div className="flex gap-4">
        <ReactFlowProvider>
          <Sidebar />
          <div className="flex flex-col flex-1 gap-2">
            <div className="flex justify-end">
              <Button
                variant="destructive"
                size="sm"
                disabled={nodes.length === 0}
                onClick={() => setClearConfirmOpen(true)}
              >
                <Trash2 className="mr-2 h-4 w-4" />
                Clear All
              </Button>
            </div>
            <div className="min-w-0 h-[62vh] flex-1 rounded-md border" ref={reactFlowWrapper}>
              <ReactFlow
                nodes={displayNodes}
                edges={edges}
                onNodesChange={handleNodesChange}
                onEdgesChange={handleEdgesChange}
                onConnect={onConnect}
                isValidConnection={isValidConnection}
                onInit={setReactFlowInstance}
                onDrop={onDrop}
                onDragOver={onDragOver}
                onNodeClick={onNodeClick}
                onPaneClick={onPaneClick}
                onNodeContextMenu={onNodeContextMenu}
                onNodeMouseEnter={onNodeMouseEnter}
                onNodeMouseLeave={onNodeMouseLeave}
                onNodeMouseMove={onNodeMouseMove}
                onNodeDragStart={onNodeDragStart}
                onNodeDragStop={onNodeDragStop}
                onSelectionDragStart={(event, dragged) => onNodeDragStart(event, dragged[0])}
                onSelectionDragStop={(event, dragged) => onNodeDragStop(event, dragged[0])}
                nodeTypes={nodeTypes}
                defaultViewport={defaultViewport}
              >
                <Panel position="top-left" className="flex gap-1">
                  <Button
                    variant="outline"
                    size="icon"
                    onClick={performUndo}
                    disabled={!canUndo}
                    title={`Undo (${isMac ? "⌘Z" : "Ctrl+Z"})`}
                    className="h-8 w-8"
                  >
                    <Undo2 className="h-4 w-4" />
                  </Button>
                  <Button
                    variant="outline"
                    size="icon"
                    onClick={performRedo}
                    disabled={!canRedo}
                    title={`Redo (${isMac ? "⌘⇧Z" : "Ctrl+Y"})`}
                    className="h-8 w-8"
                  >
                    <Redo2 className="h-4 w-4" />
                  </Button>
                </Panel>
                {connectionNotice && (
                  <Panel position="top-center">
                    <Alert
                      variant="destructive"
                      className="w-auto whitespace-nowrap bg-white px-3 py-2 shadow-md"
                    >
                      <AlertDescription>{connectionNotice}</AlertDescription>
                    </Alert>
                  </Panel>
                )}
                <Controls />
                {/* Hidden below xl: the sidebar and properties panel leave the
                    canvas narrower than the minimap's fixed 200px, which would
                    push it over the bottom-left Controls. */}
                <MiniMap
                  nodeColor={getMiniMapNodeColor}
                  pannable
                  zoomable
                  position="bottom-right"
                  maskColor="rgba(0, 0, 0, 0.1)"
                  nodeStrokeWidth={0}
                  ariaLabel="Model canvas minimap"
                  className="!hidden xl:!block"
                />
                {hasDraft && (
                  <Panel position="top-right">
                    <Button variant="destructive" onClick={handleDiscardDraft}>
                      Discard Draft
                    </Button>
                  </Panel>
                )}
                <Background
                  id="1"
                  gap={10}
                  color="#e5e5e5"
                  style={{ backgroundColor: "#fafafa" }}
                  variant={BackgroundVariant.Dots}
                />
              </ReactFlow>
            </div>
            <GraphAnalysisPanel
              analysis={analysis}
              loading={analysisLoading}
              error={analysisError}
              isStale={analysisIsStale}
              onSelectNode={focusNode}
            />
          </div>
          {contextMenu.nodeId && (
            <ContextMenu
              x={contextMenu.x}
              y={contextMenu.y}
              onDuplicate={duplicateNode}
              onDelete={deleteNode}
              onClose={closeContextMenu}
            />
          )}
          <div className="w-72 shrink-0">
            <NodePropertiesPanel
              selectedNode={selectedNode || null}
              modelName={modelName}
              onModelNameChange={setModelName}
              onSave={modelSaveHandler}
              canSave={canSaveModelSimple(modelName, modelData)}
              onNodeUpdate={onNodeUpdate}
            />
          </div>
        </ReactFlowProvider>
      </div>
      <ModelSummaryPanel summary={modelSummary} onClose={() => setModelSummary(null)} />
    </>
  );
}

export default Canvas;
