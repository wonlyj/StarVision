import { describe, expect, it } from 'vitest';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('does not expose unreferenced legacy artwork', () => {
    expect(localAssets).not.toHaveProperty('evidence');
    expect(localAssets).not.toHaveProperty('rightFloor');
    expect(localAssets).not.toHaveProperty('currentStep');
    expect(localAssets).not.toHaveProperty('checkmark');
  });
});
