import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";

describe("useLayerRegistry", () => {
  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("fetches layers from the shared backend base_URL (port 4300 default) rather than port 5000", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "");
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => [
        {
          type_key: "dense",
          display_name: "Dense",
          category: "core",
          keras_class: "tf.keras.layers.Dense",
          merge: false,
          description: "Dense layer",
          params: {},
        },
      ],
    });
    vi.stubGlobal("fetch", fetchMock);

    const { useLayerRegistry } = await import("../useLayerRegistry");
    const { result } = renderHook(() => useLayerRegistry());

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const requestedUrl = String(fetchMock.mock.calls[0][0]);
    expect(requestedUrl).toContain(":4300/api/v1/layers");
    expect(requestedUrl).not.toContain(":5000/");
  });

  it("sends the configured API key with the layer registry request", async () => {
    vi.stubEnv("VITE_API_KEY", "secret-key");
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => [],
    });
    vi.stubGlobal("fetch", fetchMock);

    const { useLayerRegistry } = await import("../useLayerRegistry");
    const { result } = renderHook(() => useLayerRegistry());

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    expect(fetchMock).toHaveBeenCalledWith(expect.stringContaining("/layers"), {
      headers: { "X-API-Key": "secret-key" },
    });
  });

  it("resolves every concurrent consumer with the same cached registry", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => [] });
    vi.stubGlobal("fetch", fetchMock);
    const { useLayerRegistry } = await import("../useLayerRegistry");
    const { result } = renderHook(() => [
      useLayerRegistry(),
      useLayerRegistry(),
      useLayerRegistry(),
    ]);

    await waitFor(() => {
      expect(result.current[0].registry).not.toBeNull();
      for (const state of result.current) {
        expect(state.isLoading).toBe(false);
        expect(state.registry).toBe(result.current[0].registry);
        expect(state.error).toBeNull();
      }
    });

    const later = renderHook(() => useLayerRegistry());
    expect(later.result.current.registry).toBe(result.current[0].registry);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("reports a failed request to every concurrent consumer and retries on a later mount", async () => {
    const failure = new Error("Network unavailable");
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(failure)
      .mockResolvedValueOnce({ ok: true, json: async () => [] });
    vi.stubGlobal("fetch", fetchMock);
    const { useLayerRegistry } = await import("../useLayerRegistry");
    const { result } = renderHook(() => [
      useLayerRegistry(),
      useLayerRegistry(),
      useLayerRegistry(),
    ]);

    await waitFor(() => {
      for (const state of result.current) {
        expect(state.isLoading).toBe(false);
        expect(state.error).toBe(failure);
        expect(state.registry).toBeNull();
      }
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const later = renderHook(() => useLayerRegistry());
    await waitFor(() => expect(later.result.current.registry).not.toBeNull());
    expect(later.result.current.error).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("reuses a pending request when its first consumer unmounts", async () => {
    let resolveRequest!: (response: Response) => void;
    const fetchMock = vi.fn().mockReturnValue(
      new Promise<Response>((resolve) => {
        resolveRequest = resolve;
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const { useLayerRegistry } = await import("../useLayerRegistry");
    const first = renderHook(() => useLayerRegistry());
    expect(fetchMock).toHaveBeenCalledTimes(1);
    first.unmount();

    const { result } = renderHook(() => useLayerRegistry());
    expect(result.current.isLoading).toBe(true);

    resolveRequest(new Response("[]"));
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.registry).toEqual({ categories: [], layers: {} });
    expect(result.current.error).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
