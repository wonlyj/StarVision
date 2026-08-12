import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { EvidencePreview } from './EvidencePreview';

const file = (name: string) => new File(['image'], name, { type: 'image/png' });

describe('EvidencePreview', () => {
  it('shows one selected image in the evidence preview', () => {
    const { container } = render(<EvidencePreview displayMode="single" slots={[file('scene.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(screen.getByText('scene.png')).toBeTruthy();
  });

  it('renders two labelled frames for temporal evidence', () => {
    const { container } = render(<EvidencePreview displayMode="explicit-temporal" slots={[file('before.png'), file('after.png')]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('before.png')).toBeTruthy();
    expect(screen.getByText('after.png')).toBeTruthy();
  });

  it('renders an empty temporal frame when only the before image is available', () => {
    const { container } = render(<EvidencePreview displayMode="explicit-temporal" slots={[file('before.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(container.querySelector('.evidence-empty-frame')).toBeTruthy();
    expect(screen.getByText('before.png')).toBeTruthy();
  });

  it('pins a temporal annotation to its declared source image', () => {
    const { container } = render(<EvidencePreview
      displayMode="explicit-temporal"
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
      displayMode="explicit-temporal"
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
    const { container } = render(<EvidencePreview displayMode="single" slots={[file('scene.tif'), null]} onSelectSlot={vi.fn()} />);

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

    const { container, rerender, unmount } = render(<EvidencePreview displayMode="single" slots={[file('one.png'), null]} onSelectSlot={vi.fn()} />);
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-one');

    rerender(<EvidencePreview displayMode="single" slots={[file('two.png'), null]} onSelectSlot={vi.fn()} />);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-one');
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-two');

    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-two');
    vi.unstubAllGlobals();
  });

  it('renders a change mask only from the controlled artifact content endpoint in the image viewport', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="http://api.example"
      presentation={{ module: 'change_detection', maskUrl: 'http://api.example/api/v1/artifacts/mask-1/content', annotations: [{ label: 'change', box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const mask = container.querySelector('.evidence-mask');
    const annotation = screen.getByLabelText('change');
    expect(mask?.getAttribute('src')).toBe('http://api.example/api/v1/artifacts/mask-1/content');
    expect(mask?.closest('.evidence-image-viewport')).toBe(annotation.closest('.evidence-image-viewport'));

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="http://api.example"
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/assets/asset-1/preview' }}
    />);
    expect(container.querySelector('.evidence-mask')).toBeNull();
  });

  it('does not render Base64 or non-controlled server paths as a mask', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'data:image/png;base64,private-mask' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'file:///C:/models/mask.png' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();
  });

  it('rejects a controlled-looking absolute URL from an origin other than the configured API', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="https://api.trusted.test"
      presentation={{ module: 'change_detection', maskUrl: 'https://evil.test/api/v1/artifacts/mask-1/content' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="https://api.trusted.test"
      presentation={{ module: 'change_detection', maskUrl: 'https://api.trusted.test/api/v1/artifacts/mask-1/content' }}
    />);
    expect(container.querySelector('.evidence-mask')?.getAttribute('src')).toBe('https://api.trusted.test/api/v1/artifacts/mask-1/content');
  });

  it('uses an authorized uploaded asset preview before creating a local object URL', () => {
    const createObjectURL = vi.fn();
    class TestURL extends URL {
      static createObjectURL = createObjectURL;
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);

    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['https://api.trusted.test/api/v1/assets/asset-1/preview', null]}
      apiBaseUrl="https://api.trusted.test"
      onSelectSlot={vi.fn()}
    />);

    expect(createObjectURL).not.toHaveBeenCalled();
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).toBe('https://api.trusted.test/api/v1/assets/asset-1/preview');

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['https://api.trusted.test/api/v1/artifacts/mask-1/content', null]}
      apiBaseUrl="https://api.trusted.test"
      onSelectSlot={vi.fn()}
    />);
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).not.toBe('https://api.trusted.test/api/v1/artifacts/mask-1/content');
    vi.unstubAllGlobals();
  });

  it('rejects the asset content endpoint because uploads only expose the preview URL', () => {
    const { container } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/asset-1/content', null]}
      onSelectSlot={vi.fn()}
    />);

    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).not.toBe('/api/v1/assets/asset-1/content');
  });

  it('keeps landscape and portrait image overlays in their shared cover stages', () => {
    const { container } = render(<>
      <EvidencePreview
        displayMode="single"
        slots={[file('landscape-200x100.png'), null]}
        assetPreviews={['/api/v1/assets/landscape/preview', null]}
        onSelectSlot={vi.fn()}
        presentation={{ module: 'semantic_segmentation', maskUrl: '/api/v1/artifacts/segment-1/content', annotations: [{ label: 'landscape', box: [0.1, 0.2, 0.3, 0.4] }] }}
      />
      <EvidencePreview
        displayMode="single"
        slots={[file('portrait-100x200.png'), null]}
        assetPreviews={['/api/v1/assets/portrait/preview', null]}
        onSelectSlot={vi.fn()}
        presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/change-1/content', annotations: [{ label: 'portrait', point: [0.5, 0.5] }] }}
      />
    </>);

    const stages = container.querySelectorAll('.evidence-image-stage[data-image-fit="cover"]');
    expect(stages).toHaveLength(2);
    stages.forEach((stage) => {
      expect(stage.querySelector('.evidence-source-image')).toBeTruthy();
      expect(stage.querySelector('.evidence-mask')).toBeTruthy();
      expect(stage.querySelector('.evidence-annotation-box, .evidence-annotation-point')).toBeTruthy();
    });
    expect(container.querySelector('.evidence-mask')?.getAttribute('alt')).toBe('\u8bed\u4e49\u5206\u5272\u63a9\u819c');
  });

  it('shows one generic frame without describing one automatic upload as temporal', () => {
    const { container } = render(<EvidencePreview displayMode="generic" slots={[file('scene.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(screen.getByText('scene.png')).toBeTruthy();
    expect(container.textContent).not.toContain('双时相');
  });

  it('shows exactly two numbered generic frames for two automatic uploads', () => {
    const { container } = render(<EvidencePreview displayMode="generic" slots={[file('one.png'), file('two.png')]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(container.textContent).not.toContain('双时相');
  });

  it('places an automatic change mask on the second generic source slot', () => {
    const { container } = render(<EvidencePreview
      displayMode="generic"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/change-mask/content' }}
    />);

    const frames = container.querySelectorAll('.evidence-image-frame');
    expect(container.querySelector('.evidence-mask')?.closest('.evidence-image-frame')).toBe(frames[1]);
  });

  it('keeps a generic second-slot image and its original annotation index', () => {
    const onSelectSlot = vi.fn();
    const onRemoveSlot = vi.fn();
    const { container } = render(<EvidencePreview
      displayMode="generic"
      slots={[null, file('slot-two.png')]}
      assetPreviews={[null, '/api/v1/assets/slot-two/preview']}
      onSelectSlot={onSelectSlot}
      onRemoveSlot={onRemoveSlot}
      presentation={{ module: 'object_counting', annotations: [{ label: 'slot two target', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(screen.getByText('slot-two.png')).toBeTruthy();
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).toBe('/api/v1/assets/slot-two/preview');
    expect(screen.getByLabelText('slot two target').closest('.evidence-image-frame')).toBe(container.querySelector('.evidence-image-frame'));
    fireEvent.click(screen.getByRole('button', { name: '更换' }));
    fireEvent.click(screen.getByRole('button', { name: '移除输入影像' }));
    expect(onSelectSlot).toHaveBeenCalledWith(1);
    expect(onRemoveSlot).toHaveBeenCalledWith(1);
  });
});
