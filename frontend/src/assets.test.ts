import { describe, expect, it } from 'vitest';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('does not register deprecated zero-reference design assets', () => {
    for (const name of ['evidence', 'rightFloor', 'currentStep', 'checkmark']) {
      expect(name in localAssets).toBe(false);
    }
  });
});
