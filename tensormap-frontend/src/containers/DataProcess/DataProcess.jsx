import { useState, useEffect } from "react";
import { useRecoilState } from "recoil";
import { useParams } from "react-router-dom";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import ColumnStatsPanel from "../../components/Process/ColumnStatsPanel";
import DisplayDataset from "../../components/Process/DisplayDataset";
import DownloadCsvButton from "../../components/Process/DownloadCsvButton";
import SelectFileModal from "../../components/Process/SelectFileModal";
import PreprocessData from "../../components/Process/PreprocessData";
import CorrelationHeatmap from "../../components/Process/CorrelationHeatmap";
import FeatureDistributionPanel from "../../components/Process/FeatureDistributionPanel";
import DatasetDriftPanel from "../../components/Process/DatasetDriftPanel";
import DatasetSchemaPanel from "../../components/Process/DatasetSchemaPanel";
import VIFMulticollinearityPanel from "../../components/Process/VIFMulticollinearityPanel";
import ImagePropertiesPanel from "../../components/Process/ImagePropertiesPanel";
import { getAllFiles } from "../../services/FileServices";
import { projectFiles } from "../../shared/atoms";
import logger from "../../shared/logger";

/**
 * Data preprocessing page. Displays dataset preview, statistics, and
 * preprocessing tools. Supports multiple datasets per project.
 */
function DataProcess() {
  const { projectId } = useParams();
  const [files, setFiles] = useRecoilState(projectFiles);
  const [selectedFileId, setSelectedFileId] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [datasetVersion, setDatasetVersion] = useState(0);

  useEffect(() => {
    if (files.length === 0) {
      setSelectedFileId(null);
    } else if (
      !selectedFileId ||
      !files.some((f) => String(f.file_id) === String(selectedFileId))
    ) {
      const firstCsv = files.find((f) => f.file_type === "csv");
      setSelectedFileId(String(firstCsv ? firstCsv.file_id : files[0].file_id));
    }
    setIsLoading(false);
  }, [files, selectedFileId]);

  const refreshFiles = () => {
    setDatasetVersion((v) => v + 1);
    getAllFiles(projectId)
      .then((response) => {
        setFiles(response);
        if (response.length === 0) {
          setSelectedFileId(null);
        } else if (
          !selectedFileId ||
          !response.some((f) => String(f.file_id) === String(selectedFileId))
        ) {
          const firstCsv = response.find((f) => f.file_type === "csv");
          setSelectedFileId(String(firstCsv ? firstCsv.file_id : response[0].file_id));
        }
      })
      .catch((error) => {
        logger.error("Error loading files:", error);
        setFiles([]);
        setSelectedFileId(null);
      });
  };

  const selectedFile = files.find((f) => String(f.file_id) === String(selectedFileId));
  const isNonCsv = selectedFile && selectedFile.file_type && selectedFile.file_type !== "csv";

  return (
    <div className="space-y-6">
      {isLoading ? (
        <div className="flex h-48 items-center justify-center">
          <span className="text-muted-foreground">Loading...</span>
        </div>
      ) : files.length === 0 ? (
        <SelectFileModal />
      ) : (
        <div className="space-y-6">
          {/* Dataset selector */}
          <div className="flex items-center gap-4">
            <label htmlFor="file-select" className="font-medium text-gray-700">
              Select Dataset:
            </label>
            <select
              id="file-select"
              value={selectedFileId || ""}
              onChange={(e) => setSelectedFileId(e.target.value)}
              className="px-3 py-2 border rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
            >
              <option value="" disabled>
                Choose a dataset
              </option>
              {files.map((file) => (
                <option key={file.file_id} value={String(file.file_id)}>
                  {file.file_name}
                  {file.file_type && file.file_type !== "csv"
                    ? ` (${file.file_type.toUpperCase()} - Image Dataset)`
                    : ""}
                </option>
              ))}
            </select>
          </div>

          {isNonCsv ? (
            <div className="space-y-6">
              <Card className="border-amber-200 bg-amber-50/50">
                <CardHeader>
                  <CardTitle className="text-base font-semibold text-amber-800">
                    Image Dataset Selected
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-sm text-amber-700">
                  <p>
                    The selected file <strong>{selectedFile.file_name}</strong> is an image dataset
                    archive ({selectedFile.file_type?.toUpperCase() || "ZIP"}). Tabular
                    operations—such as CSV data preview, column statistics, correlation heatmaps,
                    and preprocessing transformations—only apply to tabular CSV datasets.
                  </p>
                  <p>
                    Configure image dimensions, color channels, batch size, and label encoding below
                    or visit the <strong>Deep Learning</strong> canvas to design a CNN architecture.
                  </p>
                </CardContent>
              </Card>
              <ImagePropertiesPanel fileId={selectedFileId} />
            </div>
          ) : (
            selectedFileId && (
              <div className="space-y-6">
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                  <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0">
                      <CardTitle>Dataset Preview</CardTitle>
                      <DownloadCsvButton
                        fileId={selectedFileId}
                        fileName={selectedFile?.file_name}
                        fileType={selectedFile?.file_type}
                      />
                    </CardHeader>
                    <CardContent>
                      <DisplayDataset
                        key={`preview-${selectedFileId}-${datasetVersion}`}
                        fileId={selectedFileId}
                      />
                    </CardContent>
                  </Card>
                  <Card>
                    <CardHeader>
                      <CardTitle>Preprocessing</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <PreprocessData fileId={selectedFileId} updateFileList={refreshFiles} />
                    </CardContent>
                  </Card>
                </div>
                <Card>
                  <CardContent className="pt-4">
                    <ColumnStatsPanel
                      key={`stats-${selectedFileId}-${datasetVersion}`}
                      fileId={selectedFileId}
                    />
                  </CardContent>
                </Card>
                <Card>
                  <CardContent className="pt-4">
                    <FeatureDistributionPanel
                      key={`dist-${selectedFileId}-${datasetVersion}`}
                      fileId={selectedFileId}
                    />
                  </CardContent>
                </Card>
                {selectedFile?.file_type === "csv" && (
                  <Card>
                    <CardHeader>
                      <CardTitle>Dataset Schema Advisor</CardTitle>
                    </CardHeader>
                    <CardContent>
                      <DatasetSchemaPanel fileId={selectedFileId} />
                    </CardContent>
                  </Card>
                )}
                <Card>
                  <CardHeader>
                    <CardTitle>Correlation Heatmap</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <CorrelationHeatmap
                      key={`corr-${selectedFileId}-${datasetVersion}`}
                      fileId={selectedFileId}
                    />
                  </CardContent>
                </Card>
                <DatasetDriftPanel
                  key={`drift-${selectedFileId}-${datasetVersion}`}
                  fileId={selectedFileId}
                  files={files}
                />
                <Card>
                  <CardHeader>
                    <CardTitle>Multicollinearity & VIF Analysis</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <VIFMulticollinearityPanel
                      key={`vif-${selectedFileId}-${datasetVersion}`}
                      fileId={selectedFileId}
                    />
                  </CardContent>
                </Card>
              </div>
            )
          )}
        </div>
      )}
    </div>
  );
}

export default DataProcess;
