import { useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { getModelProfile, ModelComplexityProfile } from "@/services/modelProfileService";

function formatCount(value: number): string {
  return value.toLocaleString();
}

function formatShapePart(part: unknown): string {
  if (Array.isArray(part)) return `[${part.map(formatShapePart).join(", ")}]`;
  return part === null || part === undefined ? "None" : String(part);
}

function formatShape(shape: unknown[] | null | undefined): string {
  if (!Array.isArray(shape) || shape.length === 0) return "-";
  return shape.map(formatShapePart).join(" × ");
}

export default function ModelProfilePanel({ modelId }: { modelId: number }) {
  const [profile, setProfile] = useState<ModelComplexityProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    getModelProfile(modelId)
      .then((result) => {
        if (!cancelled) setProfile(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err.response?.data?.message || err.message || "Could not load the model profile.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [modelId]);

  if (loading) {
    return (
      <p className="py-8 text-center text-sm text-muted-foreground">Loading model profile...</p>
    );
  }

  if (error) {
    return (
      <div className="flex items-center gap-2 rounded-md border border-destructive/40 p-4 text-sm text-destructive">
        <AlertCircle className="h-4 w-4" />
        {error}
      </div>
    );
  }

  if (!profile) return null;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              Total parameters
            </CardTitle>
          </CardHeader>
          <CardContent className="text-2xl font-semibold">
            {formatCount(profile.total_params)}
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">Trainable</CardTitle>
          </CardHeader>
          <CardContent className="text-2xl font-semibold">
            {formatCount(profile.trainable_params)}
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">Layers</CardTitle>
          </CardHeader>
          <CardContent className="text-2xl font-semibold">{profile.total_layers}</CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              Parameter memory
            </CardTitle>
          </CardHeader>
          <CardContent className="text-2xl font-semibold">
            {profile.param_memory_mb.toFixed(2)} MB
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              Activation memory (batch 32)
            </CardTitle>
          </CardHeader>
          <CardContent className="text-2xl font-semibold">
            {profile.estimated_activation_memory_mb.toFixed(2)} MB
          </CardContent>
        </Card>
      </div>

      {profile.warnings.length > 0 && (
        <div className="space-y-1 rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
          {profile.warnings.map((warning) => (
            <p key={`${warning.layer_name}-${warning.category}`}>{warning.message}</p>
          ))}
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Layer breakdown</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table
              className="w-full border-collapse text-left text-sm"
              aria-label="Model layer profile"
            >
              <thead className="bg-muted text-muted-foreground">
                <tr>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Layer
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Type
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Output shape
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Parameters
                  </th>
                  <th scope="col" className="border-b px-3 py-2 font-medium">
                    Memory
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {profile.layers.map((layer) => (
                  <tr key={layer.layer_name}>
                    <td className="px-3 py-2 font-medium">{layer.layer_name}</td>
                    <td className="px-3 py-2">{layer.layer_type}</td>
                    <td className="px-3 py-2 font-mono text-xs">
                      {formatShape(layer.output_shape)}
                    </td>
                    <td className="px-3 py-2">{formatCount(layer.total_params)}</td>
                    <td className="px-3 py-2">{layer.param_memory_kb.toFixed(2)} KB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
