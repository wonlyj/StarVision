import type { EvidenceMode, ModuleName } from './module-contract';

export type { EvidenceMode } from './module-contract';

export type HomeTaskKey = 'change' | 'count' | 'vqa';
export interface HomeTask {
  key: HomeTaskKey;
  module: ModuleName;
  evidenceMode: EvidenceMode;
  title: string;
  prompt: string;
}

export const homeTasks = {
  change: {
    key: 'change',
    module: 'change_captioning',
    evidenceMode: 'temporal',
    title: '新建双时相变化分析任务',
    prompt: '对比两期港区影像，标出新增建筑，并生成变化描述。',
  },
  count: {
    key: 'count',
    module: 'object_counting',
    evidenceMode: 'single',
    title: '新建目标定位与计数任务',
    prompt: '统计图中飞机数量，并在右侧影像中标注位置。',
  },
  vqa: {
    key: 'vqa',
    module: 'visual_qa',
    evidenceMode: 'single',
    title: '新建影像问答任务',
    prompt: '这张卫星图中主要是什么地物？判断依据是什么？',
  },
} satisfies Record<HomeTaskKey, HomeTask>;

export const defaultHomeTask = homeTasks.change;

export const additionalModules: ModuleName[] = [
  'image_captioning',
  'visual_grounding',
  'scene_classification',
  'semantic_segmentation',
];

const explicitChangeDetectionIntent = /变化检测|检测变化|掩膜|变化区域|\bchange\s+detection\b|\bmask\b/i;

/** Resolve the direct local-model hint without bypassing unsupported task guards. */
export function resolveHomeTaskModelHint(
  task: HomeTask,
  instruction: string,
): Extract<ModuleName, 'image_captioning' | 'change_captioning' | 'change_detection'> | undefined {
  if (task.key !== 'change' || task.evidenceMode !== 'temporal') return undefined;
  return explicitChangeDetectionIntent.test(instruction) ? 'change_detection' : 'change_captioning';
}
