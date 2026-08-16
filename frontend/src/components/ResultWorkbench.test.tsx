import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { ResultWorkbench } from './ResultWorkbench';

describe('ResultWorkbench', () => {
  it('uses honest simulated and neutral result labels', () => {
    const presentation = { module: 'image_captioning', status: 'success', summary: '完成影像描述。', text: '港区影像。' } as const;
    const { rerender } = render(<ResultWorkbench presentation={presentation} instruction="描述影像" resultOrigin="mock" />);

    expect(screen.getByText(/模拟模型结果/)).toBeTruthy();
    expect(screen.queryByText(/REAL MODEL RESULT/)).toBeNull();

    rerender(<ResultWorkbench presentation={presentation} instruction="描述影像" resultOrigin="unknown" />);
    expect(screen.getByText(/模型结果/)).toBeTruthy();
    expect(screen.queryByText(/REAL MODEL RESULT/)).toBeNull();

    rerender(<ResultWorkbench presentation={presentation} instruction="描述影像" resultOrigin={'real' as never} />);
    expect(screen.getByText(/模型结果/)).toBeTruthy();
    expect(screen.queryByText(/真实模型结果/)).toBeNull();
  });

  it('renders a caption result without empty visual-evidence cards', () => {
    render(<ResultWorkbench presentation={{ module: 'image_captioning', status: 'success', summary: '完成影像描述。', text: '港区与水域相邻。' }} instruction="描述影像" />);

    expect(screen.getByText('港区与水域相邻。')).toBeTruthy();
    expect(screen.queryByText('变化掩膜')).toBeNull();
  });

  it('renders detector metrics and mask status when returned', () => {
    render(<ResultWorkbench presentation={{ module: 'change_detection', status: 'success', summary: '检测完成。', text: '检测完成。', maskUrl: 'http://api/artifacts/art_1/content', metrics: [{ label: 'MIoU', value: '0.82' }] }} instruction="检测变化" />);

    expect(screen.getByText('MIoU')).toBeTruthy();
    expect(screen.getByRole('img', { name: '变化掩膜' })).toBeTruthy();
  });

  it('renders scene top-k entries returned by the backend', () => {
    render(<ResultWorkbench presentation={{
      module: 'scene_classification', status: 'success', summary: '场景分类完成。', text: 'harbor',
      topK: [{ label: 'harbor', confidence: 0.95 }, { label: 'airport', confidence: 0.03 }],
    }} instruction="识别场景" />);

    expect(screen.getByText('候选场景')).toBeTruthy();
    const topK = screen.getByLabelText('候选场景');
    expect(within(topK).getByText('harbor')).toBeTruthy();
    expect(within(topK).getByText('95.0%')).toBeTruthy();
  });

  it('renders segmentation metadata and an authorized mask preview', () => {
    render(<ResultWorkbench presentation={{
      module: 'semantic_segmentation', status: 'success', summary: '语义分割完成。', maskUrl: 'http://api/artifacts/seg/content',
      classStatistics: [{ label: 'building', pixels: 123, ratio: 0.25 }],
    }} instruction="分割地物" />);

    expect(screen.getByText('类别统计')).toBeTruthy();
    expect(screen.getByText('building')).toBeTruthy();
    expect(screen.getByRole('img', { name: '语义分割掩膜' }).getAttribute('src')).toBe('http://api/artifacts/seg/content');
  });

  it('visibly marks a visual QA refusal instead of a completed answer', () => {
    render(<ResultWorkbench presentation={{
      module: 'visual_qa', status: 'success', summary: '模型拒绝回答。',
      text: '无法从当前影像可靠判断。', refusal: true,
    }} instruction="图中有多少架飞机？" />);

    expect(screen.getByText('模型拒答')).toBeTruthy();
    expect(screen.getByText('无法从当前影像可靠判断。')).toBeTruthy();
  });
});
