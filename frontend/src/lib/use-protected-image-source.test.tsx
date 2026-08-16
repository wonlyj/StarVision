import { renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useProtectedImageSource } from './use-protected-image-source';

describe('useProtectedImageSource', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('keeps the controlled URL unchanged in normal Cookie session mode', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    const { result } = renderHook(() => useProtectedImageSource('http://api.test/api/v1/assets/a/preview'));

    expect(result.current).toEqual({ src: 'http://api.test/api/v1/assets/a/preview', loading: false, failed: false });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('loads protected images with the development session header and releases the Blob URL', async () => {
    const imageBlob = new Blob(['image'], { type: 'image/png' });
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, blob: vi.fn().mockResolvedValue(imageBlob) });
    const createObjectURL = vi.fn().mockReturnValue('blob:authenticated-image');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: revokeObjectURL });

    const { result, unmount } = renderHook(() => useProtectedImageSource(
      'http://api.test/api/v1/artifacts/a/content',
      'development-session',
    ));

    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.src).toBe('blob:authenticated-image'));
    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/artifacts/a/content', expect.objectContaining({
      credentials: 'include',
      headers: { 'X-Session-ID': 'development-session' },
      signal: expect.any(AbortSignal),
    }));
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:authenticated-image');
  });
});
