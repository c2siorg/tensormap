import { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

function getClipValidationError(
  clipMethod,
  clipFactor,
  clipThreshold,
  lowerPercentile,
  upperPercentile,
) {
  if (clipMethod === "iqr") {
    const val = Number(clipFactor);
    if (clipFactor.trim() === "" || !Number.isFinite(val) || val < 0) {
      return "IQR factor must be >= 0";
    }
    return "";
  }
  if (clipMethod === "zscore") {
    const val = Number(clipThreshold);
    if (clipThreshold.trim() === "" || !Number.isFinite(val) || val <= 0) {
      return "Z-score threshold must be > 0";
    }
    return "";
  }
  if (clipMethod === "percentile") {
    const low = Number(lowerPercentile);
    const high = Number(upperPercentile);
    if (
      lowerPercentile.trim() === "" ||
      upperPercentile.trim() === "" ||
      !Number.isFinite(low) ||
      !Number.isFinite(high) ||
      low < 0 ||
      high > 100 ||
      low >= high
    ) {
      return "Percentiles must satisfy 0 <= lower < upper <= 100";
    }
    return "";
  }
  return "";
}

function TransformationCreator({ features, onAdd }) {
  const transformations = [
    "One Hot Encoding",
    "Categorical to Numerical",
    "Drop Column",
    "Min-Max Normalization",
    "Z-score Standardization",
    "Log Transform",
    "Square Root Transform",
    "Clip Outliers",
    "Drop Missing Rows",
    "Fill Missing Values",
    "Text to Sequences",
  ];
  const [selectedFeature, setSelectedFeature] = useState(features[0] || "");
  const [selectedTransformation, setSelectedTransformation] = useState(transformations[0]);
  const [fillStrategy, setFillStrategy] = useState("auto");
  const [fillValue, setFillValue] = useState("");
  const [clipMethod, setClipMethod] = useState("iqr");
  const [clipFactor, setClipFactor] = useState("1.5");
  const [clipThreshold, setClipThreshold] = useState("3.0");
  const [lowerPercentile, setLowerPercentile] = useState("1.0");
  const [upperPercentile, setUpperPercentile] = useState("99.0");
  const [maxVocabSize, setMaxVocabSize] = useState(20000);
  const [sequenceLength, setSequenceLength] = useState(100);
  const [sequencePadding, setSequencePadding] = useState("pre");
  const [sequenceTruncation, setSequenceTruncation] = useState("post");
  const [disabledButton, setDisabledButton] = useState(true);

  const resetParams = () => {
    setFillStrategy("auto");
    setFillValue("");
    setClipMethod("iqr");
    setClipFactor("1.5");
    setClipThreshold("3.0");
    setLowerPercentile("1.0");
    setUpperPercentile("99.0");
    setMaxVocabSize(20000);
    setSequenceLength(100);
    setSequencePadding("pre");
    setSequenceTruncation("post");
  };

  useEffect(() => {
    if (features.length > 0) {
      if (!selectedFeature || !features.includes(selectedFeature)) {
        setSelectedFeature(features[0]);
      }
    } else {
      setSelectedFeature("");
    }
  }, [features, selectedFeature]);

  const clipError =
    selectedTransformation === "Clip Outliers"
      ? getClipValidationError(
          clipMethod,
          clipFactor,
          clipThreshold,
          lowerPercentile,
          upperPercentile,
        )
      : "";

  useEffect(() => {
    const missingConstant =
      selectedTransformation === "Fill Missing Values" &&
      fillStrategy === "constant" &&
      fillValue.trim() === "";
    const invalidTextParams =
      selectedTransformation === "Text to Sequences" &&
      (!Number.isInteger(maxVocabSize) ||
        maxVocabSize < 2 ||
        maxVocabSize > 100000 ||
        !Number.isInteger(sequenceLength) ||
        sequenceLength < 1 ||
        sequenceLength > 10000);
    if (
      selectedFeature &&
      selectedTransformation &&
      !missingConstant &&
      !clipError &&
      !invalidTextParams
    ) {
      setDisabledButton(false);
    } else {
      setDisabledButton(true);
    }
  }, [
    selectedFeature,
    selectedTransformation,
    fillStrategy,
    fillValue,
    clipError,
    maxVocabSize,
    sequenceLength,
  ]);

  const handleTransformationChange = (value) => {
    setSelectedTransformation(value);
    resetParams();
  };

  const handleAdd = () => {
    const item = { feature: selectedFeature, transformation: selectedTransformation };
    if (selectedTransformation === "Fill Missing Values") {
      item.params = { strategy: fillStrategy };
      if (fillStrategy === "constant" && fillValue.trim() !== "") {
        item.params.fill_value = fillValue.trim();
      }
    } else if (selectedTransformation === "Clip Outliers") {
      if (clipMethod === "iqr") {
        item.params = { method: "iqr", factor: Number(clipFactor) };
      } else if (clipMethod === "zscore") {
        item.params = { method: "zscore", threshold: Number(clipThreshold) };
      } else if (clipMethod === "percentile") {
        item.params = {
          method: "percentile",
          lower_percentile: Number(lowerPercentile),
          upper_percentile: Number(upperPercentile),
        };
      }
    }
    if (selectedTransformation === "Text to Sequences") {
      item.params = {
        max_vocab_size: maxVocabSize,
        sequence_length: sequenceLength,
        padding: sequencePadding,
        truncation: sequenceTruncation,
      };
    }
    onAdd(item);
    resetParams();
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="w-[40%] min-w-[160px] flex-1">
          <Select value={selectedFeature} onValueChange={(value) => setSelectedFeature(value)}>
            <SelectTrigger>
              <SelectValue placeholder="Feature" />
            </SelectTrigger>
            <SelectContent>
              {features.map((feature) => (
                <SelectItem key={feature} value={feature}>
                  {feature}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="w-[40%] min-w-[180px] flex-1">
          <Select value={selectedTransformation} onValueChange={handleTransformationChange}>
            <SelectTrigger>
              <SelectValue placeholder="Transformation" />
            </SelectTrigger>
            <SelectContent>
              {transformations.map((transformation) => (
                <SelectItem key={transformation} value={transformation}>
                  {transformation}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {selectedTransformation === "Fill Missing Values" && (
          <div className="flex items-center gap-2">
            <div className="w-28">
              <Select value={fillStrategy} onValueChange={(val) => setFillStrategy(val)}>
                <SelectTrigger aria-label="Fill Strategy">
                  <SelectValue placeholder="Strategy" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">Auto</SelectItem>
                  <SelectItem value="mean">Mean</SelectItem>
                  <SelectItem value="median">Median</SelectItem>
                  <SelectItem value="mode">Mode</SelectItem>
                  <SelectItem value="constant">Constant</SelectItem>
                </SelectContent>
              </Select>
            </div>
            {fillStrategy === "constant" && (
              <Input
                type="text"
                aria-label="Constant Fill Value"
                placeholder="Value"
                value={fillValue}
                onChange={(e) => setFillValue(e.target.value)}
                className="w-24"
              />
            )}
          </div>
        )}
        {selectedTransformation === "Clip Outliers" && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="w-32">
              <Select value={clipMethod} onValueChange={(val) => setClipMethod(val)}>
                <SelectTrigger aria-label="Clip Method">
                  <SelectValue placeholder="Method" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="iqr">IQR</SelectItem>
                  <SelectItem value="zscore">Z-Score</SelectItem>
                  <SelectItem value="percentile">Percentile</SelectItem>
                </SelectContent>
              </Select>
            </div>
            {clipMethod === "iqr" && (
              <Input
                type="number"
                aria-label="IQR Factor"
                placeholder="Factor"
                step="0.1"
                min="0"
                value={clipFactor}
                onChange={(e) => setClipFactor(e.target.value)}
                className="w-24"
              />
            )}
            {clipMethod === "zscore" && (
              <Input
                type="number"
                aria-label="Z-Score Threshold"
                placeholder="Threshold"
                step="0.1"
                min="0.1"
                value={clipThreshold}
                onChange={(e) => setClipThreshold(e.target.value)}
                className="w-24"
              />
            )}
            {clipMethod === "percentile" && (
              <>
                <Input
                  type="number"
                  aria-label="Lower Percentile"
                  placeholder="Low %"
                  step="0.5"
                  min="0"
                  max="100"
                  value={lowerPercentile}
                  onChange={(e) => setLowerPercentile(e.target.value)}
                  className="w-20"
                />
                <Input
                  type="number"
                  aria-label="Upper Percentile"
                  placeholder="High %"
                  step="0.5"
                  min="0"
                  max="100"
                  value={upperPercentile}
                  onChange={(e) => setUpperPercentile(e.target.value)}
                  className="w-20"
                />
              </>
            )}
          </div>
        )}
        <Button onClick={handleAdd} disabled={disabledButton}>
          Add Transformation
        </Button>
      </div>
      {clipError && <p className="text-xs text-destructive">{clipError}</p>}
      {selectedTransformation === "Text to Sequences" && (
        <div className="grid grid-cols-2 gap-3 rounded-md border p-3">
          <label className="space-y-1 text-sm">
            <span>Maximum vocabulary size</span>
            <Input
              type="number"
              min="2"
              max="100000"
              value={maxVocabSize}
              onChange={(event) =>
                setMaxVocabSize(event.target.value === "" ? "" : Number(event.target.value))
              }
              aria-label="Maximum vocabulary size"
            />
          </label>
          <label className="space-y-1 text-sm">
            <span>Sequence length</span>
            <Input
              type="number"
              min="1"
              max="10000"
              value={sequenceLength}
              onChange={(event) =>
                setSequenceLength(event.target.value === "" ? "" : Number(event.target.value))
              }
              aria-label="Sequence length"
            />
          </label>
          <label className="space-y-1 text-sm">
            <span>Padding</span>
            <Select value={sequencePadding} onValueChange={setSequencePadding}>
              <SelectTrigger aria-label="Sequence padding">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="pre">Pre</SelectItem>
                <SelectItem value="post">Post</SelectItem>
              </SelectContent>
            </Select>
          </label>
          <label className="space-y-1 text-sm">
            <span>Truncation</span>
            <Select value={sequenceTruncation} onValueChange={setSequenceTruncation}>
              <SelectTrigger aria-label="Sequence truncation">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="pre">Pre</SelectItem>
                <SelectItem value="post">Post</SelectItem>
              </SelectContent>
            </Select>
          </label>
          <p className="col-span-2 text-xs text-muted-foreground">
            Token IDs use 0 for padding and 1 for out-of-vocabulary words. Set the canvas Embedding
            layer&apos;s input_dim to the maximum vocabulary size.
          </p>
        </div>
      )}
    </div>
  );
}

TransformationCreator.propTypes = {
  features: PropTypes.arrayOf(PropTypes.string).isRequired,
  onAdd: PropTypes.func.isRequired,
};

export default TransformationCreator;
