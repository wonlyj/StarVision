import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { EvidencePreview } from './EvidencePreview';

const file = (name: string) => new File(['image'], name, { type: 'image/png' });

describe('EvidencePreview', () => {
  it('shows one selected image in the evidence preview', () => {
    const { container } = render(<EvidencePreview evidenceMode="single" slots={[file('scene.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(screen.getByText('scene.png')).toBeTruthy();
  });

  it('renders two labelled frames for temporal evidence', () => {
    const { container } = render(<EvidencePreview evidenceMode="temporal" slots={[file('before.png'), file('after.png')]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('before.png')).toBeTruthy();
    expect(screen.getByText('after.png')).toBeTruthy();
  });

  it('renders an empty temporal frame when only the before image is available', () => {
    const { container } = render(<EvidencePreview evidenceMode="temporal" slots={[file('before.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(container.querySelector('.evidence-empty-frame')).toBeTruthy();
    expect(screen.getByText('before.png')).toBeTruthy();
  });

  it('pins a temporal annotation to its declared source image', () => {
    const { container } = render(<EvidencePreview
      evidenceMode="temporal"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'object_counting', annotations: [{ label: 'plane 1', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const annotation = screen.getByLabelText('plane 1');
    const afterFrame = container.querySelectorAll('.evidence-image-frame')[1];
    expect(annotation.closest('.evidence-image-frame')).toBe(afterFrame);
  });

  it('does not reuse React keys for temporal annotations with the same label', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    render(<EvidencePreview
      evidenceMode="temporal"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'object_counting', annotations: [
        { label: 'plane', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] },
        { label: 'plane', imageIndex: 1, box: [0.4, 0.5, 0.2, 0.1] },
      ] }}
    />);

    expect(consoleError).not.toHaveBeenCalledWith(expect.stringContaining('same key'));
    consoleError.mockRestore();
  });

  it('falls back to a file notice when the browser cannot decode the selected image', () => {
    const { container } = render(<EvidencePreview evidenceMode="single" slots={[file('scene.tif'), null]} onSelectSlot={vi.fn()} />);

    const image = container.querySelector('.evidence-image-viewport img:not(.evidence-mask)');
    expect(image).toBeTruthy();
    fireEvent.error(image!);
    expect(container.querySelector('.evidence-image-fallback')).toBeTruthy();
    expect(screen.getAllByText('scene.tif')).not.toHaveLength(0);
  });

  it('creates an object URL for each local image and releases it when the file is replaced or unmounted', () => {
    const createObjectURL = vi.fn()
      .mockReturnValueOnce('blob:scene-one')
      .mockReturnValueOnce('blob:scene-two');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL });

    const { container, rerender, unmount } = render(<EvidencePreview evidenceMode="single" slots={[file('one.png'), null]} onSelectSlot={vi.fn()} />);
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-one');

    rerender(<EvidencePreview evidenceMode="single" slots={[file('two.png'), null]} onSelectSlot={vi.fn()} />);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-one');
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-two');

    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-two');
    vi.unstubAllGlobals();
  });

  it('renders a change mask only from the controlled artifact content endpoint in the image viewport', () => {
    const { container, rerender } = render(<EvidencePreview
      evidenceMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'http://api.example/api/v1/artifacts/mask-1/content', annotations: [{ label: 'change', box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const mask = container.querySelector('.evidence-mask');
    const annotation = screen.getByLabelText('change');
    expect(mask?.getAttribute('src')).toBe('http://api.example/api/v1/artifacts/mask-1/content');
    expect(mask?.closest('.evidence-image-viewport')).toBe(annotation.closest('.evidence-image-viewport'));

    rerender(<EvidencePreview
      evidenceMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/assets/asset-1/content' }}
    />);
    expect(container.querySelector('.evidence-mask')?.getAttribute('src')).toBe('/api/v1/assets/asset-1/content');
  });

  it('does not render Base64 or non-controlled server paths as a mask', () => {
    const { container, rerender } = render(<EvidencePreview
      evidenceMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'data:image/png;base64,private-mask' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();

    rerender(<EvidencePreview
      evidenceMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'file:///C:/models/mask.png', maskDataUrl: 'data:image/png;base64,private-mask' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();
  });
});
