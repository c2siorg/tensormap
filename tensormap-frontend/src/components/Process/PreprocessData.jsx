import { useState, useEffect, useMemo, useCallback, useRef } from "react";
import PropTypes from "prop-types";
import { useRecoilValue } from "recoil";
import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { getBackupStatus, revertDataset, transformData } from "../../services/FileServices";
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
 * Supports reverting to the last pre-processed backup when available.
 *
 * @param {{ fileId?: string, updateFileList: () => void }} props
 */
function PreprocessData({ fileId, updateFileList }) {
  const files = useRecoilValue(projectFiles);
  const [transformations, setTransformations] = useState([]);
  const [disableButton, setDisableButton] = useState(true);
  const [hasBackup, setHasBackup] = useState(false);
  const [isReverting, setIsReverting] = useState(false);
  const [confirmRevertOpen, setConfirmRevertOpen] = useState(false);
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

  const currentFileIdRef = useRef(fileId);
  currentFileIdRef.current = fileId;

  const loadDatasetMetadata = useCallback(async (targetFileId, isCancelled = () => false) => {
    try {
      const backup = await getBackupStatus(targetFileId);
      if (!isCancelled() && currentFileIdRef.current === targetFileId) {
        setHasBackup(Boolean(backup?.has_backup));
      }
    } catch (e) {
      logger.error("Failed to fetch backup status:", e);
      if (!isCancelled() && currentFileIdRef.current === targetFileId) {
        setHasBackup(false);
      }
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    setTransformations([]);
    setHasBackup(false);
    if (!fileId) {
      return;
    }
    loadDatasetMetadata(fileId, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [fileId, loadDatasetMetadata]);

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
        setTransformations([]);
        await loadDatasetMetadata(fileId);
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

  const handleConfirmRevert = async () => {
    setConfirmRevertOpen(false);
    setIsReverting(true);
    try {
      const result = await revertDataset(fileId);
      if (result?.success) {
        setDatasetCreatedSuccesfully(true);
        setMessage(result.message || "Dataset reverted to pre-processed state successfully");
        if (currentFileIdRef.current === fileId) {
          setTransformations([]);
          setHasBackup(false);
        }
        await loadDatasetMetadata(fileId);
        updateFileList();
      } else {
        setDatasetCreatedSuccesfully(false);
        setMessage(result?.message || "Failed to revert dataset");
      }
    } catch (e) {
      logger.error("Error reverting dataset:", e);
      setDatasetCreatedSuccesfully(false);
      setMessage(e.message || "An error occurred while reverting the dataset");
    } finally {
      setIsReverting(false);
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
      <Dialog open={confirmRevertOpen} onOpenChange={setConfirmRevertOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Revert Dataset to Backup?</DialogTitle>
            <DialogDescription>
              This will restore the dataset to its state before the last preprocessing step and
              remove the saved backup. Any transformations queued below will be cleared.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirmRevertOpen(false)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={handleConfirmRevert} disabled={isReverting}>
              {isReverting ? "Reverting..." : "Revert"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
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
      <div className="mt-4 flex flex-wrap items-center gap-2">
        <Button onClick={handleSubmit} disabled={disableButton || isReverting}>
          Apply Transformations
        </Button>
        <Button
          variant="outline"
          onClick={() => setConfirmRevertOpen(true)}
          disabled={!hasBackup || isReverting}
        >
          <RotateCcw className="mr-2 h-4 w-4" />
          {isReverting ? "Reverting..." : "Revert to Backup"}
        </Button>
      </div>
    </div>
  );
}

PreprocessData.propTypes = {
  fileId: PropTypes.string,
  updateFileList: PropTypes.func.isRequired,
};

export default PreprocessData;
