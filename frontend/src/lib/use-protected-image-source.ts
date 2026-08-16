import { useEffect, useState } from 'react';

export interface ProtectedImageSource {
  src?: string;
  loading: boolean;
  failed: boolean;
}

/**
 * Resolves a protected API image to a short-lived Blob URL when the optional
 * development Header session is active. Normal Cookie sessions keep the
 * controlled URL so browsers can load and cache it directly.
 */
export function useProtectedImageSource(
  sourceUrl: string | undefined,
  developmentSessionId?: string,
): ProtectedImageSource {
  const needsAuthenticatedFetch = Boolean(sourceUrl && developmentSessionId && !sourceUrl.startsWith('blob:'));
  const [resolved, setResolved] = useState<ProtectedImageSource>(() => ({
    src: needsAuthenticatedFetch ? undefined : sourceUrl,
    loading: needsAuthenticatedFetch,
    failed: false,
  }));

  useEffect(() => {
    if (!sourceUrl || !developmentSessionId || sourceUrl.startsWith('blob:')) {
      setResolved({ src: sourceUrl, loading: false, failed: false });
      return undefined;
    }

    const controller = new AbortController();
    let objectUrl: string | undefined;
    setResolved({ src: undefined, loading: true, failed: false });

    void fetch(sourceUrl, {
      credentials: 'include',
      headers: { 'X-Session-ID': developmentSessionId },
      signal: controller.signal,
    }).then(async (response) => {
      if (!response.ok) throw new Error(`Protected image request failed: ${response.status}`);
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(blob);
      setResolved({ src: objectUrl, loading: false, failed: false });
    }).catch((error: unknown) => {
      if (controller.signal.aborted || (error instanceof DOMException && error.name === 'AbortError')) return;
      setResolved({ src: undefined, loading: false, failed: true });
    });

    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [developmentSessionId, sourceUrl]);

  return resolved;
}
