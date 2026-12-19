import { useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { getDatasetSchema, DatasetSchema } from "@/services/schemaInferenceService";

function humanize(value: string): string {
  return value.replaceAll("_", " ");
}

function formatSample(value: unknown): string {
  if (value === null || value === undefined) return "";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export default function DatasetSchemaPanel({ fileId }: { fileId: string }) {
  const [schema, setSchema] = useState<DatasetSchema | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    getDatasetSchema(fileId)
      .then((result) => {
        if (!cancelled) setSchema(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err.response?.data?.message || err.message || "Could not infer the dataset schema.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [fileId]);

  if (loading) {
    return <p className="py-4 text-sm text-muted-foreground">Analyzing column semantics...</p>;
  }

  if (error) {
    return (
      <div className="flex items-center gap-2 text-sm text-destructive">
        <AlertCircle className="h-4 w-4" />
        {error}
      </div>
    );
  }

  if (!schema) return null;

  const sampleRows = Math.min(1000, schema.total_rows);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="text-muted-foreground">
          {schema.total_columns} columns · {schema.total_rows.toLocaleString()} rows
        </span>
        {Object.entries(schema.semantic_counts).map(([type, count]) => (
          <Badge key={type} variant="secondary">
            {humanize(type)}: {count}
          </Badge>
        ))}
      </div>

      <p className="text-xs text-muted-foreground">
        Sample statistics based on the first {sampleRows.toLocaleString()} rows.
      </p>

      <div className="overflow-x-auto">
        <table
          className="w-full border-collapse text-left text-sm"
          aria-label="Inferred dataset schema"
        >
          <thead className="bg-muted text-muted-foreground">
            <tr>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Column
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Semantic type
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Dtype
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Unique
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Missing
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Suggested action
              </th>
              <th scope="col" className="border-b px-3 py-2 font-medium">
                Samples
              </th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {schema.columns.map((column) => (
              <tr key={column.name}>
                <td className="px-3 py-2 font-medium">{column.name}</td>
                <td className="px-3 py-2 capitalize">{humanize(column.semantic_type)}</td>
                <td className="px-3 py-2 font-mono text-xs">{column.raw_dtype}</td>
                <td className="px-3 py-2">{column.unique_count}</td>
                <td className="px-3 py-2">{column.null_count}</td>
                <td className="px-3 py-2">{humanize(column.suggested_action)}</td>
                <td className="px-3 py-2 text-muted-foreground">
                  {column.sample_values.map((value) => formatSample(value)).join(", ")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
