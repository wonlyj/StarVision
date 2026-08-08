import { describe, expect, it } from 'vitest';
import { additionalModules, defaultHomeTask, homeTasks, resolveHomeTaskModelHint } from './home-task';

describe('home task configuration', () => {
  it('maps each home task to its module and evidence requirement', () => {
    expect(defaultHomeTask).toBe(homeTasks.change);
    expect(homeTasks.change).toMatchObject({
      key: 'change',
      module: 'change_captioning',
      evidenceMode: 'temporal',
    });
    expect(homeTasks.count).toMatchObject({
      key: 'count',
      module: 'object_counting',
      evidenceMode: 'single',
      title: '新建目标定位与计数任务',
      prompt: '统计图中飞机数量，并在右侧影像中标注位置。',
    });
    expect(homeTasks.vqa).toMatchObject({
      key: 'vqa',
      module: 'visual_qa',
      evidenceMode: 'single',
    });
  });

  it('keeps the three Chinese quick-task semantics and exposes the four additional modules', () => {
    expect(homeTasks.change.title).toBe('新建双时相变化分析任务');
    expect(homeTasks.count.title).toBe('新建目标定位与计数任务');
    expect(homeTasks.vqa.title).toBe('新建影像问答任务');
    expect(additionalModules).toEqual([
      'image_captioning',
      'visual_grounding',
      'scene_classification',
      'semantic_segmentation',
    ]);
  });

  it('uses change captioning for ordinary change descriptions', () => {
    expect(resolveHomeTaskModelHint(homeTasks.change, '比较两期影像并描述新增建筑')).toBe('change_captioning');
  });

  it.each([
    '请进行变化检测并输出变化掩膜',
    '检测变化区域',
    'run change detection for these images',
    'generate a change mask',
  ])('routes explicit change-detection intent to change_detection: %s', (instruction) => {
    expect(resolveHomeTaskModelHint(homeTasks.change, instruction)).toBe('change_detection');
  });

  it('keeps non-change task model guards unchanged', () => {
    expect(resolveHomeTaskModelHint(homeTasks.count, '统计飞机数量')).toBeUndefined();
    expect(resolveHomeTaskModelHint(homeTasks.vqa, '这是什么地物？')).toBeUndefined();
  });
});
