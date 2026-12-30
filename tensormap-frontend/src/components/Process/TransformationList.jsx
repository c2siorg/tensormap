import PropTypes from "prop-types";
import { Button } from "@/components/ui/button";

function formatTransformationParams(params) {
  if (!params) return "";
  if (params.strategy) {
    return params.strategy === "constant" && params.fill_value !== undefined
      ? ` (${params.strategy}: ${params.fill_value})`
      : ` (${params.strategy})`;
  }
  if (params.method === "iqr") {
    return ` (iqr: factor=${params.factor ?? 1.5})`;
  }
  if (params.method === "zscore") {
    return ` (zscore: threshold=${params.threshold ?? 3.0})`;
  }
  if (params.method === "percentile") {
    return ` (percentile: ${params.lower_percentile ?? 1}–${params.upper_percentile ?? 99}%)`;
  }
  if (params.max_vocab_size !== undefined) {
    return ` (vocabulary: ${params.max_vocab_size}, length: ${params.sequence_length}, padding: ${params.padding}, truncation: ${params.truncation})`;
  }
  return "";
}

function TransformationList({ transformations, onDelete }) {
  return (
    <div className="my-4 overflow-auto">
      <table className="w-full border-collapse">
        <thead>
          <tr className="border-b">
            <th className="border px-3 py-2 text-left font-semibold">Feature</th>
            <th className="border px-3 py-2 text-left font-semibold">Transformation</th>
            <th className="border px-3 py-2 text-center font-semibold">Delete Transformation</th>
          </tr>
        </thead>
        <tbody>
          {transformations.map((transformation, index) => (
            <tr key={index} className="border-b">
              <td className="border px-3 py-2">{transformation.feature}</td>
              <td className="border px-3 py-2">
                {transformation.transformation}
                {formatTransformationParams(transformation.params)}
              </td>
              <td className="border px-3 py-2 text-center">
                <Button variant="destructive" size="sm" onClick={() => onDelete(index)}>
                  Delete
                </Button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

TransformationList.propTypes = {
  transformations: PropTypes.arrayOf(
    PropTypes.shape({
      feature: PropTypes.string.isRequired,
      transformation: PropTypes.string.isRequired,
      params: PropTypes.object,
    }),
  ).isRequired,
  onDelete: PropTypes.func.isRequired,
};

export default TransformationList;
