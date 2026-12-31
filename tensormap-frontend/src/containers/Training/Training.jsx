import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import { useParams } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { useRecoilState, useRecoilValue } from "recoil";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import logger from "../../shared/logger";
import FeedbackDialog from "../../components/shared/FeedbackDialog";
import Result from "../../components/ResultPanel/Result/Result";
import TrainingMetricsChart from "@/components/training/TrainingMetricsChart";
import TrainingRunsPanel from "@/components/training/TrainingRunsPanel";
import AdvancedTrainingSettings, {
  buildAdvancedTrainingPayload,
  defaultAdvancedTrainingConfig,
  trainingMonitors,
  validateAdvancedTraining,
} from "@/components/training/AdvancedTrainingSettings";
import DatasetQualityReport from "@/components/training/DatasetQualityReport";
import useDatasetQualityReport from "@/hooks/useDatasetQualityReport";
import ExportPanel from "@/components/export/ExportPanel";
import ReproducibilityDetails from "@/components/training/ReproducibilityDetails";
import {
  download_code,
  downloadTrainingProject,
  runModel,
  resumeModelTraining,
  getTrainingHistory,
  updateTrainingConfig,
  deleteModel,
} from "../../services/ModelServices";
import { getAllFiles } from "../../services/FileServices";
import { getTrainingJobs } from "../../services/comparisonService";
import { cancelJob, getTrainingSocket } from "../../services/socketService";
import {
  models as modelListAtom,
  trainingHistory as trainingHistoryAtom,
  modelListSelector,
} from "../../shared/atoms";
import { formatLossLabel, lossOptions } from "../../constants/lossOptions";

const optimizerOptions = [
  { key: "opt_1", label: "Adam", value: "adam" },
  { key: "opt_2", label: "SGD", value: "sgd" },
  { key: "opt_3", label: "RMSprop", value: "rmsprop" },
  { key: "opt_4", label: "Adagrad", value: "adagrad" },
  { key: "opt_5", label: "AdamW", value: "adamw" },
];

const metricOptions = [
  { key: "acc_1", label: "Accuracy", value: "accuracy", group: "Classification" },
  { key: "acc_2", label: "MSE", value: "mse", group: "Regression" },
];

const lossOptionGroups = ["Classification", "Regression"].map((group) => ({
  label: group,
  options: lossOptions.filter((o) => o.group === group),
}));

// defaultLoss is preselected when the problem type changes; the user can override it, but only with
// a loss from lossGroup (the backend rejects the others).
const problemTypeOptions = [
  {
    key: "prob_type_1",
    label: "Multi class classification",
    value: "1",
    defaultLoss: "sparse_categorical_crossentropy",
    lossGroup: "Classification",
  },
  {
    key: "prob_type_2",
    label: "Linear Regression",
    value: "2",
    defaultLoss: "mean_squared_error",
    lossGroup: "Regression",
  },
  {
    key: "prob_type_3",
    label: "Image Classification",
    value: "3",
    defaultLoss: "sparse_categorical_crossentropy",
    lossGroup: "Classification",
  },
];

const getTrainingConfigKey = (modelName, config) => JSON.stringify({ modelName, config });

export default function Training() {
  const { projectId } = useParams();
  const [, setModelList] = useRecoilState(modelListAtom);

  const [selectedModel, setSelectedModel] = useState(null);
  const [activeJobId, setActiveJobId] = useState(null);
  const [activeTotalEpochs, setActiveTotalEpochs] = useState(0);
  const [chartKey, setChartKey] = useState(0);
  const [recentRuns, setRecentRuns] = useState([]);
  const [runsLoading, setRunsLoading] = useState(false);
  const [runsError, setRunsError] = useState(null);
  const [runsBusyJobId, setRunsBusyJobId] = useState(null);
  const [runsVersion, setRunsVersion] = useState(0);
  const refreshRuns = useCallback(() => setRunsVersion((version) => version + 1), []);
  const [completedJobInfo, setCompletedJobInfo] = useState(null); // { jobId, modelName }
  const [resultValues, setResultValues] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isHistoryLoading, setIsHistoryLoading] = useState(true);
  const [connectionError, setConnectionError] = useState(null);
  const [deleteConfirm, setDeleteConfirm] = useState({ open: false, model: null });
  const [deleteFeedback, setDeleteFeedback] = useState({
    open: false,
    success: false,
    message: "",
  });
  const [isSavingConfig, setIsSavingConfig] = useState(false);
  const [downloadingProject, setDownloadingProject] = useState(false);
  const [downloadProjectError, setDownloadProjectError] = useState(null);
  const isSavingConfigRef = useRef(false);
  const socketRef = useRef(null);
  const timeoutRef = useRef(null);
  const fetchModelsRef = useRef(null);
  const fetchIdRef = useRef(0);
  const fetchFilesIdRef = useRef(0);
  const [trainingHistory, setTrainingHistory] = useRecoilState(trainingHistoryAtom);

  // Training config state
  const [fileList, setFileList] = useState([]);
  const [fileDetails, setFileDetails] = useState([]);
  const [fieldsList, setFieldsList] = useState([]);
  const [configSaved, setConfigSaved] = useState(false);
  const [savedConfigKey, setSavedConfigKey] = useState(null);
  const [trainingConfig, setTrainingConfig] = useState({
    file_id: "",
    target_field: "",
    problem_type_id: "",
    optimizer: "adam",
    loss: "",
    metric: "",
    epochs: "",
    batch_size: "",
    training_split: "",
    class_weight_mode: "none",
  });
  const [advancedSettings, setAdvancedConfig] = useState(defaultAdvancedTrainingConfig);
  const monitors = useMemo(
    () => trainingMonitors(trainingConfig.metric, trainingConfig.training_split),
    [trainingConfig.metric, trainingConfig.training_split],
  );
  const advancedConfig = useMemo(() => {
    const supported = (name) => (monitors.includes(name) ? name : monitors[0]);
    return {
      ...advancedSettings,
      earlyStoppingMonitor: supported(advancedSettings.earlyStoppingMonitor),
      reduceLrMonitor: supported(advancedSettings.reduceLrMonitor),
    };
  }, [advancedSettings, monitors]);
  const [advancedErrors, setAdvancedErrors] = useState({});
  // Until a problem type is chosen every loss is listed; afterwards only the ones that fit it.
  const problemLossGroup = problemTypeOptions.find(
    (o) => o.value === trainingConfig.problem_type_id,
  )?.lossGroup;
  const visibleLossGroups = problemLossGroup
    ? lossOptionGroups.filter((g) => g.label === problemLossGroup)
    : lossOptionGroups;
  const currentConfigKey = getTrainingConfigKey(selectedModel, trainingConfig);
  const isSavedConfigurationCurrent = configSaved && savedConfigKey === currentConfigKey;
  const downloadProjectKey = JSON.stringify([projectId, selectedModel]);
  const hasSavedTrainingProject = isSavedConfigurationCurrent
    ? trainingConfig.problem_type_id === "1"
    : trainingHistory.some(
        (model) => model.model_name === selectedModel && model.training_project_available,
      );
  const isImageProblem = trainingConfig.problem_type_id === "3";
  const qualityConfig = isSavedConfigurationCurrent ? trainingConfig : null;
  const datasetQuality = useDatasetQualityReport(
    qualityConfig?.file_id,
    qualityConfig?.problem_type_id === "3" ? null : qualityConfig?.target_field,
    qualityConfig?.problem_type_id,
    qualityConfig?.training_split ? Number(qualityConfig.training_split) * 100 : undefined,
  );
  const qualityReportLoading = isSavedConfigurationCurrent && datasetQuality.loading;
  const qualityReportBlocksTraining =
    isSavedConfigurationCurrent && datasetQuality.report?.can_train === false;
  // Validation state
  const [validationErrors, setValidationErrors] = useState({
    model: "",
    file_id: "",
    problem_type_id: "",
    optimizer: "",
    loss: "",
    metric: "",
    target_field: "",
    epochs: "",
    batch_size: "",
    training_split: "",
  });

  // Derived model list for the dropdown
  const modelList = useRecoilValue(modelListSelector);

  // Sync with global model list atom
  useEffect(() => {
    setModelList(modelList);
  }, [modelList, setModelList]);

  const fetchModels = useCallback(() => {
    const fetchId = ++fetchIdRef.current;

    // Fetch enriched training history
    setIsHistoryLoading(true);
    getTrainingHistory(projectId)
      .then((response) => {
        if (fetchId !== fetchIdRef.current) return;
        setTrainingHistory(response);
      })
      .catch((error) => {
        if (fetchId !== fetchIdRef.current) return;
        logger.error("Error loading training history:", error);
        setTrainingHistory([]);
      })
      .finally(() => {
        if (fetchId === fetchIdRef.current) {
          setIsHistoryLoading(false);
        }
      });
  }, [projectId, setTrainingHistory, setIsHistoryLoading]);

  const fetchFiles = useCallback(() => {
    const fetchId = ++fetchFilesIdRef.current;
    getAllFiles(projectId)
      .then((response) => {
        if (fetchId !== fetchFilesIdRef.current) return;
        const files = response.map((file) => ({
          label: `${file.file_name}.${file.file_type}`,
          value: String(file.file_id),
        }));
        setFileList(files);
        setFileDetails(response);
      })
      .catch((error) => {
        if (fetchId !== fetchFilesIdRef.current) return;
        logger.error("Error loading files:", error);
      });
  }, [projectId, setFileList, setFileDetails]);

  // Keep ref up to date to avoid stale closures in socket listener
  useEffect(() => {
    fetchModelsRef.current = fetchModels;
  }, [fetchModels]);

  useEffect(() => {
    const socket = getTrainingSocket();
    socketRef.current = socket;

    const onConnect = () => setConnectionError(null);
    const onConnectError = (err) => {
      logger.warn("Socket connection error:", err);
      setConnectionError("Lost connection to server");
    };
    const onDisconnect = (reason) => {
      if (reason === "io server disconnect") {
        socket.connect();
      }
    };

    socket.on("connect", onConnect);
    socket.on("connect_error", onConnectError);
    socket.on("disconnect", onDisconnect);
    if (!socket.connected) socket.connect();

    fetchModels();
    fetchFiles();

    return () => {
      clearTimeout(timeoutRef.current);
      socket.off("connect", onConnect);
      socket.off("connect_error", onConnectError);
      socket.off("disconnect", onDisconnect);
    };
  }, [projectId, fetchModels, fetchFiles, setModelList]);

  // Validation functions
  const validateEpochs = useCallback((value) => {
    if (!value || value.trim() === "") {
      return "Epochs is required";
    }
    const trimmed = value.trim();
    if (!/^\d+$/.test(trimmed)) {
      return "Epochs must be a positive integer";
    }
    const num = Number(trimmed);
    if (num <= 0) {
      return "Epochs must be a positive integer";
    }
    return "";
  }, []);

  const validateBatchSize = useCallback((value) => {
    if (!value || value.trim() === "") {
      return "Batch size is required";
    }
    const trimmed = value.trim();
    if (!/^\d+$/.test(trimmed)) {
      return "Batch size must be a positive integer";
    }
    const num = Number(trimmed);
    if (num <= 0) {
      return "Batch size must be a positive integer";
    }
    return "";
  }, []);

  const validateTrainingSplit = useCallback((value) => {
    const num = parseFloat(value);
    if (!value || value.trim() === "") {
      return "Training split is required";
    }
    if (isNaN(num) || num <= 0 || num >= 1) {
      return "Training split must be between 0 and 1 (exclusive)";
    }
    return "";
  }, []);

  const validateModel = useCallback((value) => {
    if (!value) {
      return "A model must be selected";
    }
    return "";
  }, []);

  const validateFile = useCallback(
    (value, problemTypeId = trainingConfig.problem_type_id) => {
      if (!value) {
        return "A dataset file must be selected";
      }
      const selectedFile = fileDetails.find((f) => String(f.file_id) === String(value));
      if (selectedFile?.file_type) {
        if (problemTypeId === "3" && selectedFile.file_type !== "zip") {
          return "Image classification requires a ZIP image archive";
        }
        if (problemTypeId && problemTypeId !== "3" && selectedFile.file_type !== "csv") {
          return "Tabular models require a CSV dataset";
        }
      }
      return "";
    },
    [fileDetails, trainingConfig.problem_type_id],
  );

  const validateProblemType = useCallback((value) => {
    if (!value) {
      return "Problem type must be selected";
    }
    return "";
  }, []);

  const validateOptimizer = useCallback((value) => {
    if (!value) {
      return "Optimizer must be selected";
    }
    return "";
  }, []);

  const validateLoss = useCallback((value) => {
    if (!value) {
      return "Loss function must be selected";
    }
    return "";
  }, []);

  const validateMetric = useCallback((value) => {
    if (!value) {
      return "Result metric must be selected";
    }
    return "";
  }, []);

  const validateTargetField = useCallback(
    (value, problemTypeId = trainingConfig.problem_type_id) => {
      if (problemTypeId === "3") {
        return "";
      }
      if (!value || value.trim() === "") {
        return "Target field must be specified";
      }
      return "";
    },
    [trainingConfig.problem_type_id],
  );

  // Real-time validation handler
  const updateValidationErrors = useCallback(
    (field, value, overrides = {}) => {
      let error = "";
      switch (field) {
        case "epochs":
          error = validateEpochs(value);
          break;
        case "batch_size":
          error = validateBatchSize(value);
          break;
        case "training_split":
          error = validateTrainingSplit(value);
          break;
        case "model":
          error = validateModel(value);
          break;
        case "file_id":
          error = validateFile(value, overrides.problem_type_id);
          break;
        case "problem_type_id":
          error = validateProblemType(value);
          break;
        case "optimizer":
          error = validateOptimizer(value);
          break;
        case "loss":
          error = validateLoss(value);
          break;
        case "metric":
          error = validateMetric(value);
          break;
        case "target_field":
          error = validateTargetField(value, overrides.problem_type_id);
          break;
        default:
          break;
      }
      setValidationErrors((prev) => ({ ...prev, [field]: error }));
    },
    [
      validateEpochs,
      validateBatchSize,
      validateTrainingSplit,
      validateModel,
      validateFile,
      validateProblemType,
      validateOptimizer,
      validateLoss,
      validateMetric,
      validateTargetField,
      setValidationErrors,
    ],
  );

  // Check if form has any validation errors
  const hasValidationErrors = () => {
    return Object.values(validationErrors).some((error) => error !== "");
  };

  // Validate all fields
  const validateAllFields = useCallback(() => {
    const errors = {
      model: validateModel(selectedModel),
      file_id: validateFile(trainingConfig.file_id),
      problem_type_id: validateProblemType(trainingConfig.problem_type_id),
      optimizer: validateOptimizer(trainingConfig.optimizer),
      loss: validateLoss(trainingConfig.loss),
      metric: validateMetric(trainingConfig.metric),
      target_field: validateTargetField(trainingConfig.target_field),
      epochs: validateEpochs(trainingConfig.epochs),
      batch_size: validateBatchSize(trainingConfig.batch_size),
      training_split: validateTrainingSplit(trainingConfig.training_split),
    };
    setValidationErrors(errors);
    return !Object.values(errors).some((error) => error !== "");
  }, [
    selectedModel,
    trainingConfig,
    validateModel,
    validateFile,
    validateProblemType,
    validateOptimizer,
    validateLoss,
    validateMetric,
    validateTargetField,
    validateEpochs,
    validateBatchSize,
    validateTrainingSplit,
    setValidationErrors,
  ]);

  const handleFileSelect = useCallback(
    (value) => {
      const normalizedValue = String(value);
      const selected = fileDetails.find((item) => String(item.file_id) === normalizedValue);
      if (selected && selected.fields && selected.fields.length > 0) {
        const fields = selected.fields.map((item, index) => ({
          label: item,
          value: item,
          key: index,
        }));
        setFieldsList(fields);
      } else {
        setFieldsList([]);
      }
      setTrainingConfig((prev) => ({ ...prev, file_id: value, target_field: "" }));
      setConfigSaved(false);
      updateValidationErrors("file_id", value);
      updateValidationErrors("target_field", "");
    },
    [fileDetails, updateValidationErrors, setFieldsList, setTrainingConfig],
  );

  const handleModelSelect = (value) => {
    setSelectedModel(value);
    setConfigSaved(false);
    updateValidationErrors("model", value);
  };

  const handleSaveConfig = useCallback(() => {
    if (!selectedModel || isSavingConfigRef.current) return;

    if (!validateAllFields()) {
      return;
    }

    const data = {
      model_name: selectedModel,
      file_id: trainingConfig.file_id,
      target_field:
        trainingConfig.problem_type_id === "3" ? null : trainingConfig.target_field || null,
      training_split: Number(trainingConfig.training_split) * 100,
      problem_type_id: Number(trainingConfig.problem_type_id),
      optimizer: trainingConfig.optimizer,
      loss: trainingConfig.loss,
      metric: trainingConfig.metric,
      epochs: Number(trainingConfig.epochs),
      batch_size: trainingConfig.batch_size ? Number(trainingConfig.batch_size) : 32,
      class_weight_mode: trainingConfig.class_weight_mode === "balanced" ? "balanced" : null,
      project_id: projectId || null,
    };
    const submittedConfigKey = getTrainingConfigKey(selectedModel, trainingConfig);
    isSavingConfigRef.current = true;
    setIsSavingConfig(true);
    setConfigSaved(false);

    Promise.resolve()
      .then(() => updateTrainingConfig(data))
      .then((resp) => {
        if (resp.success) {
          setSavedConfigKey(submittedConfigKey);
          setConfigSaved(true);
          fetchModels();
        } else {
          logger.error("Failed to save training config:", resp.message);
        }
      })
      .catch((error) => {
        logger.error("Error saving training config:", error);
      })
      .finally(() => {
        isSavingConfigRef.current = false;
        setIsSavingConfig(false);
      });
  }, [selectedModel, trainingConfig, projectId, fetchModels, validateAllFields]);

  const isConfigValid =
    selectedModel &&
    trainingConfig.file_id &&
    trainingConfig.problem_type_id &&
    trainingConfig.optimizer &&
    trainingConfig.loss &&
    trainingConfig.metric &&
    trainingConfig.epochs &&
    trainingConfig.batch_size &&
    trainingConfig.training_split &&
    (isImageProblem || trainingConfig.target_field) &&
    !hasValidationErrors();

  const handleDownload = useCallback(() => {
    if (selectedModel) {
      download_code(selectedModel, projectId).catch((error) => logger.error(error));
    }
  }, [selectedModel, projectId]);

  const handleTrainingProjectDownload = async () => {
    setDownloadingProject(true);
    setDownloadProjectError(null);
    try {
      await downloadTrainingProject(selectedModel, projectId);
    } catch (error) {
      setDownloadProjectError({
        key: downloadProjectKey,
        message: error.message || "Could not download the training project.",
      });
    } finally {
      setDownloadingProject(false);
    }
  };

  const handleRun = useCallback(() => {
    if (!selectedModel) return;
    if (!isSavedConfigurationCurrent || qualityReportLoading || qualityReportBlocksTraining) return;

    if (!validateAllFields()) {
      return;
    }

    const advancedValidationErrors = validateAdvancedTraining(advancedConfig);
    if (Object.keys(advancedValidationErrors).length > 0) {
      setAdvancedErrors(advancedValidationErrors);
      return;
    }
    setAdvancedErrors({});
    const advancedOverrides = buildAdvancedTrainingPayload(advancedConfig);

    if (!socketRef.current?.connected) {
      setResultValues([
        "Cannot start training: not connected to server. Please wait and try again.",
      ]);
      return;
    }

    setResultValues([]);
    setIsLoading(true);
    setActiveJobId(null);
    setActiveTotalEpochs(Number(trainingConfig.epochs) || 0);
    setCompletedJobInfo(null); // Clear previous completed job

    timeoutRef.current = setTimeout(() => {
      setIsLoading(false);
      setActiveJobId(null);
      setResultValues(["Training timed out. The model may still be running on the server."]);
    }, 300000);

    const trainingRequest =
      Object.keys(advancedOverrides).length > 0
        ? runModel(selectedModel, projectId, advancedOverrides)
        : runModel(selectedModel, projectId);

    trainingRequest
      .then((job) => {
        clearTimeout(timeoutRef.current);
        setActiveJobId(job.job_id);
        setRunsVersion((value) => value + 1);
        setIsLoading(false);
      })
      .catch((error) => {
        clearTimeout(timeoutRef.current);
        logger.error(error);
        const message =
          error.response?.data?.message ??
          (Array.isArray(error.response?.data?.detail)
            ? error.response.data.detail.map((d) => d.msg).join("; ")
            : error.response?.data?.detail) ??
          error.message ??
          "An error occurred";
        setResultValues([message]);
        setIsLoading(false);
        setActiveJobId(null);
      });
  }, [
    selectedModel,
    projectId,
    validateAllFields,
    isSavedConfigurationCurrent,
    qualityReportLoading,
    qualityReportBlocksTraining,
    trainingConfig.epochs,
    advancedConfig,
  ]);

  const handleClear = () => {
    setResultValues([]);
    setIsLoading(false);
    setActiveJobId(null);
    setCompletedJobInfo(null); // Also clear completed job info
  };

  useEffect(() => {
    if (!selectedModel) {
      setRecentRuns([]);
      setRunsError(null);
      setRunsLoading(false);
      return;
    }

    let cancelled = false;
    setRunsLoading(true);
    setRunsError(null);
    getTrainingJobs(selectedModel)
      .then((resp) => {
        if (!cancelled) setRecentRuns(resp.data?.data ?? []);
      })
      .catch((error) => {
        if (!cancelled) {
          logger.error("Failed to load recent runs:", error);
          setRunsError(error.response?.data?.message ?? "Failed to load recent runs.");
        }
      })
      .finally(() => {
        if (!cancelled) setRunsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedModel, runsVersion]);

  const handleResumeRun = useCallback(
    async (run) => {
      setRunsBusyJobId(run.job_id);
      setRunsError(null);
      try {
        await resumeModelTraining(run.job_id);
        setResultValues([]);
        setCompletedJobInfo(null);
        setActiveTotalEpochs(Number(run.hyperparams?.epochs) || Number(trainingConfig.epochs) || 0);
        setActiveJobId(run.job_id);
        setChartKey((value) => value + 1);
        setRunsVersion((value) => value + 1);
      } catch (error) {
        setRunsError(
          error.response?.data?.message ?? error.message ?? "Could not resume training.",
        );
      } finally {
        setRunsBusyJobId(null);
      }
    },
    [trainingConfig.epochs],
  );

  const handleCancelRun = useCallback(async (run) => {
    setRunsBusyJobId(run.job_id);
    setRunsError(null);
    try {
      await cancelJob(run.job_id);
      setRunsVersion((value) => value + 1);
    } catch (error) {
      setRunsError(error.response?.data?.message ?? error.message ?? "Could not cancel training.");
    } finally {
      setRunsBusyJobId(null);
    }
  }, []);

  const handleDeleteClick = (model, e) => {
    e.stopPropagation();
    setDeleteConfirm({ open: true, model });
  };

  const handleDeleteConfirm = useCallback(() => {
    const { model } = deleteConfirm;
    setDeleteConfirm({ open: false, model: null });
    deleteModel(model.id)
      .then((resp) => {
        if (resp.success) {
          setTrainingHistory((prev) => prev.filter((m) => m.id !== model.id));
          if (selectedModel === model.value) {
            setSelectedModel(null);
            setConfigSaved(false);
          }
        } else {
          logger.error("Failed to delete model:", resp.message);
          setDeleteFeedback({
            open: true,
            success: false,
            message: resp.message || "Failed to delete model",
          });
        }
      })
      .catch((error) => {
        logger.error("Error deleting model:", error);
        setDeleteFeedback({
          open: true,
          success: false,
          message: error.message || "An unexpected error occurred",
        });
      });
  }, [
    deleteConfirm,
    selectedModel,
    setTrainingHistory,
    setDeleteConfirm,
    setSelectedModel,
    setConfigSaved,
    setDeleteFeedback,
  ]);

  return (
    <div className="space-y-6">
      <FeedbackDialog
        open={deleteFeedback.open}
        onClose={() => setDeleteFeedback((prev) => ({ ...prev, open: false }))}
        success={deleteFeedback.success}
        message={deleteFeedback.message}
      />
      <Dialog
        open={deleteConfirm.open}
        onOpenChange={(open) => !open && setDeleteConfirm({ open: false, model: null })}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete model</DialogTitle>
            <DialogDescription>
              Are you sure you want to delete <strong>{deleteConfirm.model?.label}</strong>? This
              action cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setDeleteConfirm({ open: false, model: null })}
            >
              Cancel
            </Button>
            <Button variant="destructive" onClick={handleDeleteConfirm}>
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Card>
        <CardHeader>
          <CardTitle>Model Training</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap items-center gap-4">
            <div className="space-y-1">
              <Select
                onValueChange={handleModelSelect}
                value={selectedModel ?? ""}
                disabled={modelList.length === 0}
              >
                <SelectTrigger className={`w-64 ${validationErrors.model ? "border-red-500" : ""}`}>
                  <SelectValue
                    placeholder={modelList.length === 0 ? "No models created" : "Select a model"}
                  />
                </SelectTrigger>
                <SelectContent>
                  {modelList.map((model) => (
                    <SelectItem key={model.id} value={model.value}>
                      <span className="flex items-center justify-between gap-2 w-full">
                        <span>{model.label}</span>
                        <button
                          type="button"
                          className="ml-auto text-destructive hover:text-destructive/80"
                          // Radix SelectItem selects on pointerup (mouse), which closes the menu before click fires
                          onPointerUp={(e) => e.stopPropagation()}
                          onClick={(e) => handleDeleteClick(model, e)}
                          aria-label={`Delete ${model.label}`}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {validationErrors.model && (
                <p className="text-sm text-red-500">{validationErrors.model}</p>
              )}
            </div>
            <Button
              onClick={handleDownload}
              disabled={!selectedModel || !configSaved}
              variant="outline"
            >
              Download Code
            </Button>
            {hasSavedTrainingProject && (
              <Button
                onClick={handleTrainingProjectDownload}
                disabled={isSavingConfig || downloadingProject}
                variant="outline"
              >
                {downloadingProject ? "Downloading..." : "Download Training Project"}
              </Button>
            )}
            <Button
              onClick={handleRun}
              disabled={
                !selectedModel ||
                !isSavedConfigurationCurrent ||
                isLoading ||
                hasValidationErrors() ||
                qualityReportLoading ||
                qualityReportBlocksTraining
              }
            >
              {qualityReportLoading ? "Checking dataset..." : isLoading ? "Starting..." : "Train"}
            </Button>
            <Button
              onClick={handleClear}
              disabled={
                resultValues.length === 0 && !activeJobId && !completedJobInfo && !isLoading
              }
              variant="secondary"
            >
              Clear
            </Button>
          </div>
          {downloadProjectError?.key === downloadProjectKey && (
            <p role="alert" className="mt-2 text-sm text-destructive">
              {downloadProjectError.message}
            </p>
          )}
        </CardContent>
      </Card>

      {selectedModel && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Training Configuration</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
              <div className="space-y-1">
                <Label>Dataset File</Label>
                <Select onValueChange={handleFileSelect} value={trainingConfig.file_id || ""}>
                  <SelectTrigger className={validationErrors.file_id ? "border-red-500" : ""}>
                    <SelectValue placeholder="Select a file" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    {fileList.map((f) => (
                      <SelectItem key={f.value} value={f.value}>
                        {f.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {validationErrors.file_id && (
                  <p className="text-sm text-red-500">{validationErrors.file_id}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Problem Type</Label>
                <Select
                  value={trainingConfig.problem_type_id || ""}
                  onValueChange={(v) => {
                    const selectedProb = problemTypeOptions.find((o) => o.value === v);
                    const defaultLoss = selectedProb?.defaultLoss ?? "";
                    const nextTarget = v === "3" ? "" : trainingConfig.target_field;
                    const metricAllowed = metricOptions.some(
                      (m) =>
                        m.value === trainingConfig.metric && m.group === selectedProb?.lossGroup,
                    );
                    const nextMetric = metricAllowed ? trainingConfig.metric : "";
                    setTrainingConfig((prev) => ({
                      ...prev,
                      problem_type_id: v,
                      loss: defaultLoss,
                      metric: nextMetric,
                      target_field: v === "3" ? "" : prev.target_field,
                    }));
                    updateValidationErrors("problem_type_id", v);
                    updateValidationErrors("loss", defaultLoss);
                    if (!metricAllowed) {
                      updateValidationErrors("metric", "");
                    }
                    updateValidationErrors("file_id", trainingConfig.file_id, {
                      problem_type_id: v,
                    });
                    updateValidationErrors("target_field", nextTarget, {
                      problem_type_id: v,
                    });
                    setConfigSaved(false);
                  }}
                >
                  <SelectTrigger
                    className={validationErrors.problem_type_id ? "border-red-500" : ""}
                  >
                    <SelectValue placeholder="Select problem type" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    {problemTypeOptions.map((o) => (
                      <SelectItem key={o.key} value={o.value}>
                        {o.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {validationErrors.problem_type_id && (
                  <p className="text-sm text-red-500">{validationErrors.problem_type_id}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Target Field</Label>
                <div className="relative">
                  <Input
                    type="text"
                    disabled={isImageProblem}
                    placeholder={
                      isImageProblem
                        ? "Target classes inferred from ZIP folders"
                        : fieldsList.length === 0 && trainingConfig.file_id
                          ? "Enter target field name (e.g. species, class, target)"
                          : fieldsList.length === 0
                            ? "Select a dataset file first or enter field name"
                            : "Select from list or enter field name"
                    }
                    value={isImageProblem ? "" : trainingConfig.target_field}
                    className={validationErrors.target_field ? "border-red-500" : ""}
                    onChange={(e) => {
                      const value = e.target.value;
                      setTrainingConfig((prev) => ({ ...prev, target_field: value }));
                      updateValidationErrors("target_field", value);
                      setConfigSaved(false);
                    }}
                    list={!isImageProblem && fieldsList.length > 0 ? "target-fields" : undefined}
                  />
                  {!isImageProblem && fieldsList.length > 0 && (
                    <datalist id="target-fields">
                      {fieldsList.map((f) => (
                        <option key={f.value} value={f.value}>
                          {f.label}
                        </option>
                      ))}
                    </datalist>
                  )}
                </div>
                {isImageProblem ? (
                  <p className="text-xs text-gray-500">
                    Class labels are inferred automatically from subdirectories inside the ZIP
                    archive.
                  </p>
                ) : (
                  fieldsList.length > 0 && (
                    <p className="text-xs text-gray-500">
                      Available fields: {fieldsList.map((f) => f.label).join(", ")}
                    </p>
                  )
                )}
                {validationErrors.target_field && (
                  <p className="text-sm text-red-500">{validationErrors.target_field}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Optimizer</Label>
                <Select
                  value={trainingConfig.optimizer}
                  onValueChange={(v) => {
                    setTrainingConfig((prev) => ({ ...prev, optimizer: v }));
                    updateValidationErrors("optimizer", v);
                    setConfigSaved(false);
                  }}
                >
                  <SelectTrigger className={validationErrors.optimizer ? "border-red-500" : ""}>
                    <SelectValue placeholder="Select optimizer" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    {optimizerOptions.map((o) => (
                      <SelectItem key={o.key} value={o.value}>
                        {o.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {validationErrors.optimizer && (
                  <p className="text-sm text-red-500">{validationErrors.optimizer}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Loss Function</Label>
                <Select
                  value={trainingConfig.loss || ""}
                  onValueChange={(v) => {
                    setTrainingConfig((prev) => ({ ...prev, loss: v }));
                    updateValidationErrors("loss", v);
                    setConfigSaved(false);
                  }}
                >
                  <SelectTrigger className={validationErrors.loss ? "border-red-500" : ""}>
                    <SelectValue placeholder="Select loss function" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    {visibleLossGroups.map((group) => (
                      <SelectGroup key={group.label}>
                        <SelectLabel>{group.label}</SelectLabel>
                        {group.options.map((o) => (
                          <SelectItem key={o.value} value={o.value}>
                            {o.label}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    ))}
                  </SelectContent>
                </Select>
                {validationErrors.loss && (
                  <p className="text-sm text-red-500">{validationErrors.loss}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Result Metrics</Label>
                <Select
                  value={trainingConfig.metric || ""}
                  onValueChange={(v) => {
                    setTrainingConfig((prev) => ({ ...prev, metric: v }));
                    updateValidationErrors("metric", v);
                    setConfigSaved(false);
                  }}
                >
                  <SelectTrigger className={validationErrors.metric ? "border-red-500" : ""}>
                    <SelectValue placeholder="Select metric" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    {metricOptions
                      .filter((o) => !problemLossGroup || o.group === problemLossGroup)
                      .map((o) => (
                        <SelectItem key={o.key} value={o.value}>
                          {o.label}
                        </SelectItem>
                      ))}
                  </SelectContent>
                </Select>
                {validationErrors.metric && (
                  <p className="text-sm text-red-500">{validationErrors.metric}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Epochs</Label>
                <Input
                  type="number"
                  min="1"
                  placeholder="Number of epochs"
                  value={trainingConfig.epochs}
                  className={validationErrors.epochs ? "border-red-500" : ""}
                  onChange={(e) => {
                    const value = e.target.value;
                    setTrainingConfig((prev) => ({ ...prev, epochs: value }));
                    updateValidationErrors("epochs", value);
                    setConfigSaved(false);
                  }}
                />
                {validationErrors.epochs && (
                  <p className="text-sm text-red-500">{validationErrors.epochs}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Batch Size</Label>
                <Input
                  type="number"
                  min="1"
                  placeholder="Batch size"
                  value={trainingConfig.batch_size}
                  className={validationErrors.batch_size ? "border-red-500" : ""}
                  onChange={(e) => {
                    const value = e.target.value;
                    setTrainingConfig((prev) => ({ ...prev, batch_size: value }));
                    updateValidationErrors("batch_size", value);
                    setConfigSaved(false);
                  }}
                />
                {validationErrors.batch_size && (
                  <p className="text-sm text-red-500">{validationErrors.batch_size}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Train:Test Ratio</Label>
                <Input
                  type="number"
                  min="0"
                  max="1"
                  step="0.1"
                  placeholder="e.g. 0.8"
                  value={trainingConfig.training_split}
                  className={validationErrors.training_split ? "border-red-500" : ""}
                  onChange={(e) => {
                    const value = e.target.value;
                    setTrainingConfig((prev) => ({ ...prev, training_split: value }));
                    updateValidationErrors("training_split", value);
                    setConfigSaved(false);
                  }}
                />
                {validationErrors.training_split && (
                  <p className="text-sm text-red-500">{validationErrors.training_split}</p>
                )}
              </div>

              <div className="space-y-1">
                <Label>Class Weighting</Label>
                <Select
                  value={trainingConfig.class_weight_mode || "none"}
                  onValueChange={(v) => {
                    setTrainingConfig((prev) => ({ ...prev, class_weight_mode: v }));
                    setConfigSaved(false);
                  }}
                >
                  <SelectTrigger aria-label="Class Weighting">
                    <SelectValue placeholder="Select class weighting" />
                  </SelectTrigger>
                  <SelectContent className="z-[9999] bg-white shadow-lg border backdrop-blur-sm">
                    <SelectItem value="none">None (Standard)</SelectItem>
                    <SelectItem value="balanced">Balanced (Inverse Frequency)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <AdvancedTrainingSettings
              monitors={monitors}
              value={advancedConfig}
              errors={advancedErrors}
              onChange={(patch) => {
                setAdvancedConfig((prev) => ({ ...prev, ...patch }));
                setAdvancedErrors({});
              }}
            />

            <section className="mt-6 space-y-2" aria-labelledby="dataset-quality-heading">
              <h3 id="dataset-quality-heading" className="text-sm font-semibold">
                Dataset Quality Before Training
              </h3>
              {isSavedConfigurationCurrent ? (
                <DatasetQualityReport
                  loading={qualityReportLoading}
                  error={datasetQuality.error}
                  report={datasetQuality.report}
                />
              ) : (
                <div className="rounded-md border p-4 text-sm text-muted-foreground" role="status">
                  Save the current training configuration to analyze the exact dataset, target, and
                  split that will be used for training.
                </div>
              )}
            </section>

            <Button
              className="mt-4"
              onClick={handleSaveConfig}
              disabled={!isConfigValid || isSavingConfig}
            >
              {isSavingConfig
                ? "Saving Configuration..."
                : isSavedConfigurationCurrent
                  ? "Configuration Saved"
                  : "Save Configuration"}
            </Button>
          </CardContent>
        </Card>
      )}

      {connectionError && (
        <div className="rounded-md border border-destructive/50 bg-destructive/10 px-4 py-3 text-sm text-destructive">
          {connectionError}
        </div>
      )}

      {isLoading && !activeJobId && (
        <Card>
          <CardContent className="flex items-center justify-center py-16 text-muted-foreground">
            Starting training, please wait...
          </CardContent>
        </Card>
      )}

      {/* NEW: Live Training Metrics Chart */}
      {activeJobId && (
        <TrainingMetricsChart
          key={`${activeJobId}-${chartKey}`}
          jobId={activeJobId}
          totalEpochs={activeTotalEpochs || Number(trainingConfig.epochs) || 0}
          onInterrupted={refreshRuns}
          onResumed={() => {
            setChartKey((value) => value + 1);
            refreshRuns();
          }}
          onComplete={(jobId) => {
            setCompletedJobInfo({ jobId, modelName: selectedModel });
            setActiveJobId(null);
            setRunsVersion((value) => value + 1);
          }}
        />
      )}

      {/* Export Panel & Reproducibility (shown when training completes) */}
      {completedJobInfo && (
        <>
          <ExportPanel jobId={completedJobInfo.jobId} modelName={completedJobInfo.modelName} />
          <ReproducibilityDetails jobId={completedJobInfo.jobId} />
        </>
      )}

      {selectedModel && (
        <TrainingRunsPanel
          runs={recentRuns}
          loading={runsLoading}
          error={runsError}
          busyJobId={runsBusyJobId}
          activeJobId={activeJobId}
          projectId={projectId}
          modelName={selectedModel}
          onResume={handleResumeRun}
          onCancel={handleCancelRun}
        />
      )}

      {/* Legacy text output for errors */}
      {!activeJobId && resultValues.length > 0 && (
        <div className="space-y-2">
          {resultValues.map((item, index) => (
            <Result result={item} key={index} />
          ))}
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Training History</CardTitle>
        </CardHeader>
        <CardContent>
          {isHistoryLoading ? (
            <div className="text-center text-muted-foreground py-8">Loading history...</div>
          ) : trainingHistory.length === 0 ? (
            <div className="text-center text-muted-foreground py-8">
              No training history available.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table
                className="w-full text-sm text-left border-collapse"
                aria-label="Training history"
              >
                <caption className="sr-only">
                  Training history table showing model info, epochs, optimizer, and metrics
                </caption>
                <thead className="bg-muted text-muted-foreground">
                  <tr>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Model Name
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Date
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Epochs
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Optimizer
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Metric
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Loss
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Batch Size
                    </th>
                    <th scope="col" className="px-4 py-3 font-medium border-b">
                      Training Split
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {trainingHistory.map((model) => (
                    <tr key={model.id} className="hover:bg-muted/50">
                      <td className="px-4 py-3 font-medium">{model.model_name}</td>
                      <td className="px-4 py-3 text-muted-foreground">
                        {model.created_on
                          ? new Date(model.created_on).toLocaleString(undefined, {
                              timeZone: "UTC",
                              timeZoneName: "short",
                            })
                          : "-"}
                      </td>
                      <td className="px-4 py-3">{model.epochs ?? "-"}</td>
                      <td className="px-4 py-3 capitalize">{model.optimizer || "-"}</td>
                      <td className="px-4 py-3 capitalize">{model.metric || "-"}</td>
                      <td className="px-4 py-3">{formatLossLabel(model.loss)}</td>
                      <td className="px-4 py-3">{model.batch_size ?? "-"}</td>
                      <td className="px-4 py-3">
                        {model.training_split != null
                          ? `${(model.training_split > 1 ? model.training_split : model.training_split * 100).toFixed(0)}%`
                          : "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
