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
  const [maxVocabSize, setMaxVocabSize] = useState(20000);
  const [sequenceLength, setSequenceLength] = useState(100);
  const [sequencePadding, setSequencePadding] = useState("post");
  const [sequenceTruncation, setSequenceTruncation] = useState("post");
  const [disabledButton, setDisabledButton] = useState(true);

  useEffect(() => {
    if (features.length > 0) {
      if (!selectedFeature || !features.includes(selectedFeature)) {
        setSelectedFeature(features[0]);
      }
    } else {
      setSelectedFeature("");
    }
  }, [features, selectedFeature]);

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
    if (selectedFeature && selectedTransformation && !missingConstant && !invalidTextParams) {
      setDisabledButton(false);
    } else {
      setDisabledButton(true);
    }
  }, [
    selectedFeature,
    selectedTransformation,
    fillStrategy,
    fillValue,
    maxVocabSize,
    sequenceLength,
  ]);

  const handleTransformationChange = (value) => {
    setSelectedTransformation(value);
    setFillStrategy("auto");
    setFillValue("");
    setMaxVocabSize(20000);
    setSequenceLength(100);
    setSequencePadding("post");
    setSequenceTruncation("post");
  };

  const handleAdd = () => {
    const item = { feature: selectedFeature, transformation: selectedTransformation };
    if (selectedTransformation === "Fill Missing Values") {
      item.params = { strategy: fillStrategy };
      if (fillStrategy === "constant" && fillValue.trim() !== "") {
        item.params.fill_value = fillValue.trim();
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
    setFillStrategy("auto");
    setFillValue("");
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-4">
        <div className="w-[40%]">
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
        <div className="w-[40%]">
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
        <Button onClick={handleAdd} disabled={disabledButton}>
          Add Transformation
        </Button>
      </div>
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
