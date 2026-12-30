import axios from "../shared/Axios";
import * as urls from "../constants/Urls";
import logger from "../shared/logger";
import { fetchAllPages } from "../shared/fetchAllPages";

/**
 * Fetches the list of uploaded files, optionally scoped to a project.
 *
 * @param {string} [projectId] - Project ID to filter by.
 * @returns {Promise<Array>} Array of file objects from the API.
 */
export const getAllFiles = async (projectId) => {
  const params = projectId ? { project_id: projectId } : {};
  return fetchAllPages(urls.BACKEND_GET_ALL_FILES, params)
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
 * Uploads a CSV file to the backend.
 *
 * @param {File} file - Browser File object to upload.
 * @param {string} [projectId] - Project to associate the file with.
 * @returns {Promise<boolean>} `true` on success.
 */
export const uploadFile = async (file, projectId) => {
  const formData = new FormData();
  formData.append("data", file);
  if (projectId) {
    formData.append("project_id", projectId);
  }

  return axios
    .post(urls.BACKEND_FILE_UPLOAD, formData, {
      headers: { "Content-Type": "multipart/form-data" },
    })
    .then((resp) => {
      if (resp.data?.success === true) {
        return true;
      }
      throw new Error(resp.data?.message || "Failed to upload file");
    })
    .catch((err) => {
      logger.error(err);
      const backendMessage = err.response?.data?.message;
      if (backendMessage) {
        throw new Error(backendMessage);
      }
      throw err;
    });
};

/** Downloads the current saved CSV contents for a dataset. */
export const downloadCsvFile = async (fileId) => {
  try {
    const response = await axios.get(`${urls.BACKEND_DOWNLOAD_FILE}${fileId}/download`, {
      responseType: "blob",
    });
    const disposition = response.headers?.["content-disposition"] || "";
    const encodedFilename = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
    const plainFilename = disposition.match(/filename\s*=\s*"?([^";]+)"?/i)?.[1];
    let filename = encodedFilename || plainFilename || null;
    if (encodedFilename) {
      try {
        filename = decodeURIComponent(encodedFilename);
      } catch {
        filename = encodedFilename;
      }
    }
    return { blob: response.data, filename };
  } catch (error) {
    logger.error(error);
    throw error;
  }
};

/**
 * Fetches the correlation matrix, data types, and metrics for a file.
 *
 * @param {string} file_id - ID of the uploaded file.
 * @returns {Promise<object>} Object with correlation_matrix, data_types, and metric.
 */
export const getCovMatrix = async (file_id) =>
  axios
    .get(urls.BACKEND_GET_COV_MATRIX + file_id)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      throw new Error(resp.data.message || "Failed to fetch data metrics");
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });

/**
 * Fetches the pairwise correlation matrix for all numeric columns in a file.
 *
 * @param {string} file_id - ID of the uploaded file.
 * @returns {Promise<{columns: string[], matrix: (number|null)[][]}>}
 */
export const getCorrelationMatrix = async (file_id) =>
  axios
    .get(urls.BACKEND_GET_CORRELATION + file_id)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      throw new Error(resp.data.message || "Failed to fetch correlation matrix");
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });

/**
 * Fetches the Variance Inflation Factor (VIF) and multicollinearity diagnostics for a file.
 *
 * @param {string} file_id - ID of the uploaded file.
 * @returns {Promise<{vif_scores: Array, constant_columns: Array, summary: object}>}
 */
export const getVIFMetrics = async (file_id) =>
  axios
    .get(urls.BACKEND_GET_VIF + file_id)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      throw new Error(resp.data.message || "Failed to fetch VIF metrics");
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });

/**
 * Fetches the raw data content of a file as a JSON string.
 *
 * @param {string} file_id - ID of the uploaded file.
 * @param {number} page - Page number.
 * @param {number} pageSize - Number of rows per page.
 * @param {AbortSignal} [signal] - Optional AbortController signal to cancel the request.
 * @returns {Promise<object>} Response data containing data array and pagination metadata.
 */
export const getFileData = async (file_id, page = 1, pageSize = 50, signal) => {
  try {
    const params = { page, page_size: pageSize };
    const response = await axios.get(urls.BACKEND_GET_FILE_DATA + file_id, { params, signal });
    return response.data;
  } catch (error) {
    logger.error(error);
    throw error;
  }
};

/**
 * Applies column transformations to a dataset and creates a new file.
 *
 * @param {string} file_id - ID of the source file.
 * @param {Array} transformations - List of transformation descriptors.
 * @returns {Promise<object>} API response with success status and message.
 */
export const transformData = async (file_id, transformations) => {
  const data = {
    file_id: file_id,
    transformations,
  };

  return axios
    .post(urls.BACKEND_TRANSFORM_DATA + file_id, data)
    .then((resp) => {
      if (resp.data?.success === true) {
        return resp.data;
      }
      throw new Error(resp.data?.message || "Transformation failed");
    })
    .catch((err) => {
      logger.error(err);
      throw err.response?.data || err;
    });
};

/**
 * Fetches per-column descriptive statistics for a file.
 *
 * @param {string} file_id - ID of the uploaded file.
 * @returns {Promise<Array>} Array of stat objects, one per column.
 */
export const getColumnStats = async (file_id) =>
  axios
    .get(urls.BACKEND_GET_COLUMN_STATS + file_id)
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

/** Fetch a read-only quality report for a saved dataset configuration. */
export const getDatasetQualityReport = async (
  file_id,
  target_field,
  problem_type_id,
  training_split,
  signal,
) => {
  try {
    const response = await axios.get(`${urls.BACKEND_GET_DATASET_QUALITY}${file_id}`, {
      params: {
        target_field: target_field || undefined,
        problem_type_id: problem_type_id || undefined,
        training_split: training_split ?? undefined,
      },
      signal,
    });
    if (response.data.success === true) return response.data.data;
    throw new Error(response.data.message || "Failed to analyze dataset quality");
  } catch (error) {
    logger.error(error);
    throw error;
  }
};

/**
 * Fetches feature distributions, histograms, and outlier metrics for a dataset.
 *
 * @param {string} file_id - File UUID.
 * @returns {Promise<Object>} Distribution data object with total_rows, total_cols, and columns.
 */
export const getFeatureDistribution = async (file_id) =>
  axios
    .get(urls.BACKEND_GET_FEATURE_DISTRIBUTION + file_id)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      return null;
    })
    .catch((err) => {
      logger.error(err);
      throw err;
    });

/**
 * Deletes an uploaded file by ID.
 *
 * @param {string} fileId
 * @returns {Promise<object>} API response.
 */
export const deleteFile = async (fileId) => {
  return axios
    .delete(urls.BACKEND_DELETE_FILE + fileId)
    .then((response) => {
      return response.data;
    })
    .catch((error) => {
      logger.error("Error:", error);
      throw error;
    });
};

/**
 * Fetches dataset drift and covariate shift profiling report for a file.
 *
 * @param {string} fileId - ID of the target dataset.
 * @param {Object} [options] - Options including baseline_file_id, training_split, seed, alpha.
 * @returns {Promise<Object>} Drift analysis report object.
 */
export const getDatasetDrift = async (fileId, options = {}) => {
  return axios
    .get(`${urls.BACKEND_GET_DATASET_DRIFT}${fileId}`, { params: options })
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      return null;
    })
    .catch((err) => {
      logger.error("Error fetching dataset drift:", err);
      throw err;
    });
};

/**
 * Fetches preprocessing properties, discovered classes, and sample counts for an image ZIP dataset.
 *
 * @param {string} fileId - ID of the ZIP dataset.
 * @returns {Promise<Object>} Image dataset properties payload.
 */
export const getImageProperties = async (fileId) => {
  return axios
    .get(`${urls.BACKEND_IMAGE_PROCESS}${fileId}`)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      return null;
    })
    .catch((err) => {
      logger.error("Error fetching image properties:", err);
      throw err;
    });
};

/**
 * Updates preprocessing properties for an image ZIP dataset.
 *
 * @param {string} fileId - ID of the ZIP dataset.
 * @param {Object} properties - Partial or full update ({ image_size, batch_size, color_mode, label_mode }).
 * @returns {Promise<Object>} Updated image dataset properties payload.
 */
export const updateImageProperties = async (fileId, properties) => {
  return axios
    .patch(`${urls.BACKEND_IMAGE_PROCESS}${fileId}`, properties)
    .then((resp) => {
      if (resp.data.success === true) {
        return resp.data.data;
      }
      throw new Error(resp.data.message || "Failed to update image properties");
    })
    .catch((err) => {
      logger.error("Error updating image properties:", err);
      throw err;
    });
};

/**
 * Checks whether a preprocessing backup exists for a CSV dataset.
 *
 * @param {string} fileId - ID of the CSV dataset.
 * @returns {Promise<{ has_backup: boolean, backup_size_bytes: number | null }>}
 */
export const getBackupStatus = async (fileId) => {
  return axios
    .get(`${urls.BACKEND_BACKUP_STATUS}${fileId}`)
    .then((resp) => {
      if (resp.data?.success === true && resp.data.data) {
        return resp.data.data;
      }
      return { has_backup: false, backup_size_bytes: null };
    })
    .catch((err) => {
      logger.error("Error fetching backup status:", err);
      throw err;
    });
};

/**
 * Reverts a CSV dataset to its pre-processed backup state.
 *
 * @param {string} fileId - ID of the CSV dataset.
 * @returns {Promise<object>} API response with success status, message, and restored columns.
 */
export const revertDataset = async (fileId) => {
  return axios
    .post(`${urls.BACKEND_REVERT_DATA}${fileId}`)
    .then((resp) => resp.data)
    .catch((err) => {
      logger.error("Error reverting dataset:", err);
      throw err.response?.data || err;
    });
};
