import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import * as strings from "../constants/Strings";
import logger from "../shared/logger";
import { fetchAllPages } from "../shared/fetchAllPages";

/**
 * Sends a model graph and training config to the backend for validation.
 *
 * On network error, returns a fallback `{ success: false }` object
 * instead of throwing, so callers always receive a response shape.
 *
 * @param {object} data - Payload with `code`, `model`, and `project_id`.
 * @returns {Promise<{ success: boolean, message: string }>}
 */
export const validateModel = async (data) =>
  axios
    .post(urls.BACKEND_VALIDATE_MODEL, data)
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error(err);
      if (err.response && err.response.data) {
        return err.response.data;
      }
      return { success: false, message: "Unknown error occured" };
    });

/**
 * Fetches the list of validated model objects, optionally scoped to a project.
 *
 * @param {string} [projectId]
 * @returns {Promise<Array<{ id: number, model_name: string }>>} Array of model objects.
 */
export const getAllModels = async (projectId) => {
  const params = projectId ? { project_id: projectId } : {};
  return fetchAllPages(urls.BACKEND_GET_ALL_MODELS, params)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      return [];
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });
};

/**
 * Fetches the enriched training history for models, optionally scoped to a project.
 *
 * @param {string} [projectId]
 * @returns {Promise<Array<object>>} Array of enriched model objects.
 */
export const getTrainingHistory = async (projectId) => {
  const params = projectId ? { project_id: projectId } : {};
  return fetchAllPages(urls.BACKEND_GET_TRAINING_HISTORY, params)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      return [];
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });
};

/**
 * Deletes a saved model by its database ID.
 *
 * @param {number} modelId
 * @returns {Promise<{ success: boolean, message: string }>}
 */
export const deleteModel = async (modelId) =>
  axios
    .delete(`${urls.BACKEND_DELETE_MODEL}/${modelId}`)
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error(err);
      if (err.response && err.response.data) {
        return err.response.data;
      }
      return { success: false, message: "Unknown error occurred" };
    });

/**
 * Downloads the generated Python training script for a model.
 *
 * Creates a temporary download link, triggers the browser download,
 * and cleans up the object URL afterwards.
 *
 * @param {string} model_name
 * @param {string} [projectId]
 * @returns {Promise<void>}
 */
export const download_code = async (model_name, projectId) => {
  const data = { model_name, ...(projectId && { project_id: projectId }) };
  return axios
    .post(urls.BACKEND_DOWNLOAD_CODE, data)
    .then((resp) => {
      const link = document.createElement("a");
      link.href = window.URL.createObjectURL(
        new Blob([resp.data], { type: "application/octet-stream" }),
      );
      link.download = data.model_name + strings.MODEL_EXTENSION;

      document.body.appendChild(link);

      link.click();

      setTimeout(() => {
        window.URL.revokeObjectURL(link.href);
        document.body.removeChild(link);
      }, 200);
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });
};

export const downloadTrainingProject = async (modelName, projectId) => {
  let response;
  try {
    response = await axios.post(
      urls.BACKEND_DOWNLOAD_TRAINING_PROJECT,
      { model_name: modelName, project_id: projectId },
      { responseType: "blob" },
    );
  } catch (error) {
    const body = error.response?.data;
    if (body instanceof Blob) {
      const payload = await body
        .text()
        .then(JSON.parse)
        .catch(() => null);
      if (typeof payload?.message === "string") throw new Error(payload.message, { cause: error });
    }
    throw error;
  }

  const url = window.URL.createObjectURL(response.data);
  const link = document.createElement("a");
  link.href = url;
  link.download = "training-project.zip";
  document.body.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
    window.setTimeout(() => window.URL.revokeObjectURL(url), 0);
  }
};

/**
 * Starts a training run for a validated model on the backend.
 *
 * Training progress is delivered separately via the Socket.IO
 * `/dl-result` namespace.
 *
 * @param {string} modelName
 * @param {string} [projectId]
 * @returns {Promise<string>} Success message from the API.
 */
export const saveModel = async (data) =>
  axios
    .post(urls.BACKEND_SAVE_MODEL, data)
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error(err);
      if (err.response && err.response.data) {
        return err.response.data;
      }
      return { success: false, message: "Unknown error occurred" };
    });

export const updateTrainingConfig = async (data) =>
  axios
    .patch(urls.BACKEND_UPDATE_TRAINING_CONFIG, data)
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error(err);
      if (err.response && err.response.data) {
        return err.response.data;
      }
      return { success: false, message: "Unknown error occurred" };
    });

/**
 * Fetches the full ReactFlow graph for a saved model.
 *
 * @param {string} modelName
 * @param {string} [projectId]
 * @returns {Promise<{ success: boolean, data?: { model_name: string, graph: object } }>}
 */
export const getModelGraph = async (modelName, projectId) => {
  const params = projectId ? { project_id: projectId } : {};
  return axios
    .get(`${urls.BACKEND_GET_MODEL_GRAPH}/${encodeURIComponent(modelName)}/graph`, { params })
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error(err);
      return { success: false };
    });
};

// Starts a training run. The backend returns 202 immediately with the created
// job descriptor ({ job_id, status }); progress then streams over Socket.IO.
export const runModel = async (modelName, projectId, overrides = {}) => {
  const data = {
    model_name: modelName,
    ...(projectId && { project_id: projectId }),
    ...overrides,
  };

  return axios
    .post(urls.BACKEND_RUN_MODEL, data)
    .then((resp) => {
      if (resp.data.success === true && resp.data.data?.job_id) {
        return resp.data.data; // { job_id, status }
      }
      throw new Error(resp.data?.message ?? JSON.stringify(resp.data));
    })
    .catch((err) => {
      throw err;
    });
};

/**
 * Reads a training job's status and resume metadata.
 *
 * @param {string} jobId
 * @returns {Promise<{resumable?: boolean, checkpoint_epoch?: number|null}>}
 */
export const getTrainingJob = async (jobId) =>
  axios
    .get(`${urls.BACKEND_TRAINING_JOB}/${jobId}`)
    .then((resp) => resp.data?.data ?? null)
    .catch((err) => {
      logger.error(err);
      throw err;
    });

const RESUME_RETRY_ATTEMPTS = 10;
const RESUME_RETRY_DELAY_MS = 1000;

/**
 * Continues a failed/cancelled job from its latest checkpoint.
 *
 * A cancelled worker exits at the next epoch/batch boundary, so the backend can
 * answer "still stopping" for a moment. Only that response is retried; a
 * changed dataset/config must surface immediately.
 *
 * @param {string} jobId
 * @returns {Promise<object>} Response body from POST /model/training-job/{id}/resume
 */
export const resumeModelTraining = async (jobId) => {
  for (let attempt = 1; ; attempt += 1) {
    try {
      const response = await axios.post(`${urls.BACKEND_TRAINING_JOB}/${jobId}/resume`);
      return response.data;
    } catch (error) {
      const status = error?.response?.status;
      const message = error?.response?.data?.message ?? "";
      const stillStopping = status === 409 && message.toLowerCase().includes("still stopping");
      if (!stillStopping || attempt >= RESUME_RETRY_ATTEMPTS) {
        throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, RESUME_RETRY_DELAY_MS));
    }
  }
};
