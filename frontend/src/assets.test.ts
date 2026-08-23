import { describe, expect, it } from 'vitest';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('registers the execution current-step background and the eight shortcut icons', () => {
    expect(localAssets.currentStep).toBe('/local-assets/current-step.png');
    for (const name of [
      'shortcutChangeDetection', 'shortcutChangeCaptioning', 'shortcutImageCaptioning', 'shortcutVisualQa',
      'shortcutVisualGrounding', 'shortcutObjectCounting', 'shortcutSceneClassification', 'shortcutSemanticSegmentation',
    ]) {
      expect(localAssets[name as keyof typeof localAssets]).toBe(`/local-assets/${name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`).replace('shortcut-', 'shortcut-')}.svg`);
    }
    expect(localAssets.uploadIcon).toBe('/local-assets/upload-icon.png');
    for (const name of ['evidence', 'rightFloor', 'checkmark', 'sidebarChange', 'sidebarCount', 'sidebarVqa']) {
      expect(name in localAssets).toBe(false);
    }
  });
});
