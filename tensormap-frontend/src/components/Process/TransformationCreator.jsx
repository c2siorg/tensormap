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
    "Text Tokenization",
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
  const [maxVocabSize, setMaxVocabSize] = useState("1000");
  const [maxLength, setMaxLength] = useState("32");
  const [disabledButton, setDisabledButton] = useState(true);

  const resetParams = () => {
    setFillStrategy("auto");
    setFillValue("");
    setClipMethod("iqr");
    setClipFactor("1.5");
    setClipThreshold("3.0");
    setLowerPercentile("1.0");
    setUpperPercentile("99.0");
    setMaxVocabSize("1000");
    setMaxLength("32");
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

  const tokenizationError =
    selectedTransformation === "Text Tokenization" &&
    (!/^\d+$/.test(maxVocabSize.trim()) ||
      Number(maxVocabSize) < 10 ||
      !/^\d+$/.test(maxLength.trim()) ||
      Number(maxLength) < 1 ||
      Number(maxLength) > 512)
      ? "Vocab size must be >= 10 and sequence length must be between 1 and 512"
      : "";

  useEffect(() => {
    const missingConstant =
      selectedTransformation === "Fill Missing Values" &&
      fillStrategy === "constant" &&
      fillValue.trim() === "";
    if (
      selectedFeature &&
      selectedTransformation &&
      !missingConstant &&
      !clipError &&
      !tokenizationError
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
    tokenizationError,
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
    } else if (selectedTransformation === "Text Tokenization") {
      item.params = {
        max_vocab_size: Number(maxVocabSize),
        max_length: Number(maxLength),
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
        {selectedTransformation === "Text Tokenization" && (
          <div className="flex items-center gap-2">
            <Input
              type="number"
              aria-label="Max Vocab Size"
              placeholder="Vocab (1000)"
              min={10}
              value={maxVocabSize}
              onChange={(e) => setMaxVocabSize(e.target.value)}
              className="w-28"
            />
            <Input
              type="number"
              aria-label="Max Sequence Length"
              placeholder="Length (32)"
              min={1}
              max={512}
              value={maxLength}
              onChange={(e) => setMaxLength(e.target.value)}
              className="w-28"
            />
          </div>
        )}
        <Button onClick={handleAdd} disabled={disabledButton}>
          Add Transformation
        </Button>
      </div>
      {(clipError || tokenizationError) && (
        <p className="text-xs text-destructive">{clipError || tokenizationError}</p>
      )}
    </div>
  );
}

TransformationCreator.propTypes = {
  features: PropTypes.arrayOf(PropTypes.string).isRequired,
  onAdd: PropTypes.func.isRequired,
};

export default TransformationCreator;
