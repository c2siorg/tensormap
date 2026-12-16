import { useState, useEffect, useMemo } from "react";
import PropTypes from "prop-types";
import { useRecoilValue } from "recoil";
import { Button } from "@/components/ui/button";
import { transformData } from "../../services/FileServices";
import { projectFiles } from "../../shared/atoms";
import TransformationCreator from "./TransformationCreator";
import TransformationList from "./TransformationList";
import FeedbackDialog from "../shared/FeedbackDialog";
import logger from "../../shared/logger";

/**
 * CSV data preprocessing panel.
 *
 * Reads column names from the cached project files list and lets users build
 * a list of per-column transformations, then submits them to the backend.
 *
 * @param {{ fileId?: string, updateFileList: () => void }} props
 */
function PreprocessData({ fileId, updateFileList }) {
  const files = useRecoilValue(projectFiles);
  const [transformations, setTransformations] = useState([]);
  const [disableButton, setDisableButton] = useState(true);
  const [modalOpen, setModalOpen] = useState(false);
  const [modalOpenDuplicateFeature, setModalOpenDuplicateFeature] = useState(false);
  const [datasetCreatedSuccesfully, setDatasetCreatedSuccesfully] = useState(true);
  const [message, setMessage] = useState("");

  const selectedFile = useMemo(() => {
    if (!fileId) {
      return null;
    }
    return files.find((f) => String(f.file_id) === String(fileId)) ?? null;
  }, [files, fileId]);

  const features = useMemo(
    () => (Array.isArray(selectedFile?.fields) ? selectedFile.fields : []),
    [selectedFile],
  );

  const hasColumnError = Boolean(selectedFile?.error && features.length === 0);

  useEffect(() => {
    setTransformations([]);
  }, [fileId]);

  useEffect(() => {
    setDisableButton(transformations.length === 0);
  }, [transformations]);

  const handleAddTransformation = (transformation) => {
    if (transformations.some((t) => t.feature === transformation.feature)) {
      setModalOpenDuplicateFeature(true);
    } else setTransformations((prev) => [...prev, transformation]);
  };

  const handleDeleteTransformation = (index) => {
    setTransformations((prev) => prev.filter((_, i) => i !== index));
  };

  const handleSubmit = async () => {
    try {
      const dataTransformed = await transformData(fileId, transformations);
      if (dataTransformed?.success === true) {
        setDatasetCreatedSuccesfully(true);
        setMessage(dataTransformed.message);
        setModalOpen(true);
        updateFileList();
      } else {
        setDatasetCreatedSuccesfully(false);
        setMessage(dataTransformed?.message || "Transformation failed");
        setModalOpen(true);
      }
    } catch (e) {
      logger.error("Error transforming data:", e);
      setDatasetCreatedSuccesfully(false);
      setMessage(e.message || "An error occurred during transformation");
      setModalOpen(true);
    }
  };

  return (
    <div>
      <FeedbackDialog
        open={modalOpenDuplicateFeature}
        onClose={() => setModalOpenDuplicateFeature(false)}
        success={false}
        message="Multiple Transformations for the same feature found"
      />
      <FeedbackDialog
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        success={datasetCreatedSuccesfully}
        message={message}
      />
      {hasColumnError && (
        <div className="mb-4 text-sm text-destructive">
          Unable to load columns for this dataset.
        </div>
      )}
      <TransformationCreator features={features} onAdd={handleAddTransformation} />
      {transformations.length > 0 && (
        <TransformationList
          transformations={transformations}
          onDelete={handleDeleteTransformation}
        />
      )}
      <Button onClick={handleSubmit} disabled={disableButton} className="mt-4">
        Apply Transformations
      </Button>
    </div>
  );
}

PreprocessData.propTypes = {
  fileId: PropTypes.string,
  updateFileList: PropTypes.func.isRequired,
};

export default PreprocessData;
