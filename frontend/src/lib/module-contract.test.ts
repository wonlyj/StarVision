import { describe, expect, it } from 'vitest';
import { assetRolesFor, moduleFormFor, parametersFor } from './module-contract';

describe('eight-module form contract', () => {
  it('maps temporal assets in chronological order', () => {
    expect(assetRolesFor('change_detection', ['ast_t1', 'ast_t2'])).toEqual([
      { asset_id: 'ast_t1', role: 'image_t1' },
      { asset_id: 'ast_t2', role: 'image_t2' },
    ]);
  });

  it.each(['change_detection', 'change_captioning'] as const)(
    'rejects an incomplete temporal input for %s',
    (moduleName) => {
      expect(() => assetRolesFor(moduleName, ['ast_t1'])).toThrow('需要前时相与后时相两张影像');
    },
  );

  it.each([
    'image_captioning',
    'visual_qa',
    'visual_grounding',
    'object_counting',
    'scene_classification',
    'semantic_segmentation',
  ] as const)('maps a single image role for %s', (moduleName) => {
    expect(assetRolesFor(moduleName, ['ast_1'])).toEqual([{ asset_id: 'ast_1', role: 'image' }]);
    expect(() => assetRolesFor(moduleName, ['ast_1', 'ast_2'])).toThrow('该模块需要一张输入影像');
  });

  it('provides every specified module default', () => {
    expect(moduleFormFor('change_detection')).toMatchObject({
      evidenceMode: 'temporal',
      defaults: { return_mask_image: true, confidence_threshold: 0.5 },
    });
    expect(moduleFormFor('change_captioning').defaults).toEqual({ language: 'zh', detailed: true });
    expect(moduleFormFor('image_captioning').defaults).toEqual({ language: 'zh', style: 'detailed' });
    expect(moduleFormFor('scene_classification').defaults).toEqual({ top_k: 5 });
    expect(moduleFormFor('semantic_segmentation').defaults).toEqual({});
  });

  it('makes object type a visible required counting field', () => {
    expect(moduleFormFor('object_counting')).toMatchObject({
      fields: [{ name: 'object_type', required: true }],
      defaults: { counting_mode: 'overall' },
    });
  });

  it('uses trimmed instructions only for explicit question and referring-expression fields', () => {
    expect(parametersFor('visual_qa', '  港区中有几艘船？  ', {})).toEqual({
      language: 'zh',
      question: '港区中有几艘船？',
    });
    expect(parametersFor('visual_grounding', '  红色屋顶建筑  ', {})).toEqual({
      referring_expression: '红色屋顶建筑',
    });
  });

  it('never guesses object type from the instruction', () => {
    expect(parametersFor('object_counting', '请统计图中的飞机数量', {})).toEqual({
      counting_mode: 'overall',
      object_type: '',
    });
    expect(parametersFor('object_counting', '请统计图中的飞机数量', { object_type: '  飞机 ' })).toEqual({
      counting_mode: 'overall',
      object_type: '飞机',
    });
  });
});
