import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { TaskSnapshot } from '../lib/api';
import { TaskArtboard } from './TaskArtboard';

const snapshot = (overrides: Partial<TaskSnapshot> = {}): TaskSnapshot => ({
  task_id: 'task-live', conversation_id: 'cnv-live', content: '请描述港区影像', assets: [], state: 'running', stage: 'task_started',
  cancel_requested: false, created_at: 'now', updated_at: 'now', result: null, source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
  ...overrides,
});

describe('TaskArtboard', () => {
  it('renders the live backend instruction and requested module while a task is running', () => {
    render(<TaskArtboard snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('请描述港区影像')).toBeTruthy();
    expect(screen.getAllByText('image_captioning')).toHaveLength(2);
  });

  it('selects the requested module from a real nested ExecutionOutcome result', () => {
    render(<TaskArtboard snapshot={snapshot({
      state: 'completed', stage: 'completed',
      result: {
        response: '任务完成', results: [
          { module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '不应显示' }, artifacts: [] },
          { module_name: 'image_captioning', status: 'success', summary: '影像描述完成', data: { caption: '港区与货轮相邻。' }, artifacts: [] },
        ],
      },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('港区与货轮相邻。')).toBeTruthy();
    expect(screen.queryByText('正在执行任务')).toBeNull();
  });

  it('renders every standard module result for an automatic multi-step outcome', () => {
    render(<TaskArtboard snapshot={snapshot({
      state: 'completed', requested_module: null,
      result: { response: '任务完成', results: [
        { module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] },
        { module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '可见货轮' }, artifacts: [] },
      ] },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('港区影像')).toBeTruthy();
    expect(screen.getByText('可见货轮')).toBeTruthy();
    expect(screen.getByLabelText('模块结果：image_captioning')).toBeTruthy();
    expect(screen.getByLabelText('模块结果：visual_qa')).toBeTruthy();
  });

  it('shows an explicit empty-result state when an outcome has no usable module result', () => {
    render(<TaskArtboard snapshot={snapshot({ state: 'completed', result: { response: '任务完成', results: [] } })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('没有可展示的模块结果。')).toBeTruthy();
  });
});
