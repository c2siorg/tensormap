/**
 * Backend API and WebSocket URL constants.
 *
 * `base_URL` and `WS_DL_RESULTS` are configurable via Vite env vars;
 * all other exports are path suffixes appended to `base_URL` by Axios.
 * @module
 */

export const base_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:4300/api/v1";
export const BACKEND_GET_ALL_FILES = "/data/upload/file";
export const BACKEND_GET_ALL_MODELS = "/model/model-list";
export const BACKEND_GET_TRAINING_HISTORY = "/model/training-history";
export const BACKEND_DOWNLOAD_CODE = "/model/code";
export const BACKEND_RUN_MODEL = "/model/run";
export const BACKEND_TRAINING_JOB = "/model/training-job";
export const BACKEND_FILE_UPLOAD = "/data/upload/file";
export const BACKEND_DOWNLOAD_FILE = "/data/upload/file/";
export const WS_DL_RESULTS = import.meta.env.VITE_WS_URL || "http://localhost:4300/dl-result";
export const BACKEND_VALIDATE_MODEL = "/model/validate";
export const BACKEND_GET_COV_MATRIX = "/data/process/data_metrics/";
export const BACKEND_GET_CORRELATION = "/data/process/correlation/";
export const BACKEND_GET_VIF = "/data/process/vif/";
export const BACKEND_GET_FILE_DATA = "/data/process/file/";
export const BACKEND_TRANSFORM_DATA = "/data/process/preprocess/";
export const BACKEND_BACKUP_STATUS = "/data/process/backup/";
export const BACKEND_REVERT_DATA = "/data/process/revert/";
export const BACKEND_DELETE_FILE = "/data/upload/file/";
export const BACKEND_GET_MODEL_GRAPH = "/model";
export const BACKEND_SAVE_MODEL = "/model/save";
export const BACKEND_UPDATE_TRAINING_CONFIG = "/model/training-config";
export const BACKEND_DELETE_MODEL = "/model";
export const BACKEND_MODEL_EXPORT = "/model/export";
export const BACKEND_PROJECT = "/project";
export const BACKEND_MODEL_ANALYSIS = "/model/analysis";
export const BACKEND_GET_COLUMN_STATS = "/data/process/stats/";
export const BACKEND_GET_FEATURE_DISTRIBUTION = "/data/process/distribution/";
export const BACKEND_GET_DATASET_QUALITY = "/data/process/quality/";
export const BACKEND_GET_CLASS_IMBALANCE = "/data/process/class-imbalance/";
export const BACKEND_GET_DATASET_DRIFT = "/data/process/drift/";
export const BACKEND_IMAGE_PROCESS = "/data/process/image/";
export const BACKEND_MODEL_TUNING = "/model/tuning";
export const BACKEND_ANALYZE_GRAPH = "/layers/analyze-graph";
