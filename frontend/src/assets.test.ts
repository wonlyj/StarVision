import { describe, expect, it } from 'vitest';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('keeps the four restored design assets available from the registry', () => {
    expect(localAssets.evidence).toBe('/local-assets/evidence.png');
    expect(localAssets.rightFloor).toBe('/local-assets/right-floor.png');
    expect(localAssets.currentStep).toBe('/local-assets/current-step.png');
    expect(localAssets.checkmark).toBe('/local-assets/checkmark.png');
  });
});
