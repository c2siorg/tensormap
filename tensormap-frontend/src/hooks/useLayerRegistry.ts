/**
 * Custom hook for fetching and caching the layer registry from the backend.
 *
 * The registry is fetched once on mount and cached in module-level state,
 * preventing redundant API calls when multiple components use the registry.
 *
 * Usage:
 *   const { registry, isLoading, error } = useLayerRegistry();
 *   const layerSpec = getLayerSpec('dense');
 */

import { useState, useEffect } from "react";
import type { LayerRegistryResponse, LayerSpec } from "../types/registry";
import { base_URL } from "../constants/Urls";
import logger from "../shared/logger";

// Share the pending request and the cached registry across consumers.
let cachedRegistry: LayerRegistryResponse | null = null;
let registryRequest: Promise<LayerRegistryResponse> | null = null;

async function fetchRegistry(): Promise<LayerRegistryResponse> {
  try {
    const apiKey = import.meta.env.VITE_API_KEY;
    const response = await fetch(`${base_URL}/layers`, {
      headers: apiKey ? { "X-API-Key": apiKey } : undefined,
    });

    if (!response.ok) {
      throw new Error(`Failed to fetch layer registry: ${response.statusText}`);
    }

    const rawData: LayerSpec[] = await response.json();

    // Transform flat array into categorized structure
    const layersByCategory: Record<string, LayerSpec[]> = {};
    const categoriesSet = new Set<string>();

    for (const layer of rawData) {
      if (!layersByCategory[layer.category]) {
        layersByCategory[layer.category] = [];
      }
      layersByCategory[layer.category].push(layer);
      categoriesSet.add(layer.category);
    }

    cachedRegistry = {
      categories: Array.from(categoriesSet).sort(),
      layers: layersByCategory,
    };
    return cachedRegistry;
  } catch (error) {
    logger.error("Error fetching layer registry:", error);
    throw error;
  }
}

/**
 * React hook for accessing the layer registry.
 *
 * @returns Object containing:
 *   - registry: The complete registry data (null if not loaded)
 *   - isLoading: True while fetching
 *   - error: Error object if fetch failed
 */
export function useLayerRegistry() {
  const [registry, setRegistry] = useState<LayerRegistryResponse | null>(cachedRegistry);
  const [isLoading, setIsLoading] = useState<boolean>(!cachedRegistry);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    if (cachedRegistry) {
      setRegistry(cachedRegistry);
      setIsLoading(false);
      return;
    }

    let cancelled = false;
    setIsLoading(true);
    registryRequest ??= fetchRegistry().finally(() => {
      registryRequest = null;
    });
    registryRequest
      .then((data) => {
        if (cancelled) return;
        setRegistry(data);
        setError(null);
      })
      .catch((err) => {
        if (!cancelled) setError(err);
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { registry, isLoading, error };
}

/**
 * Get a specific layer specification by its type key.
 *
 * @param typeKey - The unique identifier for the layer (e.g., 'dense', 'lstm')
 * @returns LayerSpec if found, null otherwise
 */
export function getLayerSpec(typeKey: string): LayerSpec | null {
  if (!cachedRegistry) {
    return null;
  }

  // Search through all categories
  for (const layerSpecs of Object.values(cachedRegistry.layers)) {
    const spec = layerSpecs.find((s) => s.type_key === typeKey);
    if (spec) {
      return spec;
    }
  }

  return null;
}

/**
 * Get all layer specifications as a flat array.
 * Useful for searching and filtering across all layers.
 */
export function getAllLayerSpecs(): LayerSpec[] {
  if (!cachedRegistry) {
    return [];
  }

  return Object.values(cachedRegistry.layers).flat();
}

/**
 * Clear the module-level cache.
 * Primarily used for testing.
 */
export function clearRegistryCache(): void {
  cachedRegistry = null;
}
