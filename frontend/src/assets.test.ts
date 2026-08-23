import { describe, expect, it } from 'vitest';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('registers the execution current-step background and omits unused assets', () => {
    expect(localAssets.currentStep).toBe('/local-assets/current-step.png');
    for (const name of ['evidence', 'rightFloor', 'checkmark']) {
      expect(name in localAssets).toBe(false);
    }
  });
});
