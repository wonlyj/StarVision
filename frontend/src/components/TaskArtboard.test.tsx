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

  it('renders a normalized completed result instead of the simulated execution card', () => {
    render(<TaskArtboard snapshot={snapshot({
      state: 'completed', stage: 'completed',
      result: {
        module_name: 'image_captioning', status: 'success', summary: '影像描述完成',
        data: { caption: '港区与货轮相邻。' }, artifacts: [],
      },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('港区与货轮相邻。')).toBeTruthy();
    expect(screen.queryByText('正在执行任务')).toBeNull();
  });
});
