/** The stable front-end contract for every module exposed by the v1 API. */
export type ModuleName =
  | 'change_detection'
  | 'change_captioning'
  | 'image_captioning'
  | 'visual_qa'
  | 'visual_grounding'
  | 'object_counting'
  | 'scene_classification'
  | 'semantic_segmentation';

export type EvidenceMode = 'single' | 'temporal';

export interface AssetReference {
  asset_id: string;
  role: 'image' | 'image_t1' | 'image_t2';
}

export interface ModuleFormField {
  name: string;
  label: string;
  required: boolean;
  defaultValue?: string | number | boolean;
}

export interface ModuleForm {
  evidenceMode: EvidenceMode;
  fields: ModuleFormField[];
  defaults: Record<string, string | number | boolean>;
}

const moduleForms: Record<ModuleName, ModuleForm> = {
  change_detection: {
    evidenceMode: 'temporal',
    fields: [],
    defaults: { return_mask_image: true, confidence_threshold: 0.5 },
  },
  change_captioning: {
    evidenceMode: 'temporal',
    fields: [],
    defaults: { language: 'zh', detailed: true },
  },
  image_captioning: {
    evidenceMode: 'single',
    fields: [],
    defaults: { language: 'zh', style: 'detailed' },
  },
  visual_qa: {
    evidenceMode: 'single',
    fields: [],
    defaults: { language: 'zh' },
  },
  visual_grounding: {
    evidenceMode: 'single',
    fields: [],
    defaults: {},
  },
  object_counting: {
    evidenceMode: 'single',
    fields: [{ name: 'object_type', label: '目标类型', required: true }],
    defaults: { counting_mode: 'overall' },
  },
  scene_classification: {
    evidenceMode: 'single',
    fields: [],
    defaults: { top_k: 5 },
  },
  semantic_segmentation: {
    evidenceMode: 'single',
    fields: [],
    defaults: {},
  },
};

export function moduleFormFor(moduleName: ModuleName): ModuleForm {
  return moduleForms[moduleName];
}

export function assetRolesFor(moduleName: ModuleName, assetIds: string[]): AssetReference[] {
  if (moduleFormFor(moduleName).evidenceMode === 'temporal') {
    if (assetIds.length !== 2) throw new Error('需要前时相与后时相两张影像');
    return [
      { asset_id: assetIds[0], role: 'image_t1' },
      { asset_id: assetIds[1], role: 'image_t2' },
    ];
  }

  if (assetIds.length !== 1) throw new Error('该模块需要一张输入影像');
  return [{ asset_id: assetIds[0], role: 'image' }];
}

export function parametersFor(
  moduleName: ModuleName,
  content: string,
  values: Record<string, string>,
): Record<string, unknown> {
  const defaults = moduleFormFor(moduleName).defaults;
  const trimmedContent = content.trim();

  if (moduleName === 'visual_qa') {
    return { ...defaults, question: trimmedContent };
  }
  if (moduleName === 'visual_grounding') {
    return { ...defaults, referring_expression: trimmedContent };
  }
  if (moduleName === 'object_counting') {
    return { ...defaults, object_type: (values.object_type ?? '').trim() };
  }

  return { ...defaults };
}
