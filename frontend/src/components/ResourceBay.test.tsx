import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ResourceBay } from './ResourceBay';

const modules = [
  { name: 'image_captioning', display_name: '影像描述', enabled: true, runtime_state: 'ready' },
  { name: 'visual_qa', display_name: '视觉问答', enabled: false, runtime_state: 'offline' },
];

describe('ResourceBay', () => {
  it('renders live module capability fields and an explicit empty evidence state', () => {
    render(<ResourceBay modules={modules} evidence={[]} onLoadHistory={vi.fn()} onSelectTask={vi.fn()} />);

    expect(screen.getByText('image_captioning')).toBeTruthy();
    expect(screen.getByText('ready')).toBeTruthy();
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getByText('当前任务没有后端持久化影像。')).toBeTruthy();
  });

  it('loads history only on its first activation and dispatches the selected task', async () => {
    const onLoadHistory = vi.fn().mockResolvedValue([
      { taskId: 'task-2', title: '港区变化', state: 'completed', updatedAt: '2026-08-12T10:00:00Z' },
    ]);
    const onSelectTask = vi.fn();
    render(<ResourceBay modules={modules} evidence={[]} onLoadHistory={onLoadHistory} onSelectTask={onSelectTask} />);

    const historyTab = screen.getByRole('tab', { name: '历史任务' });
    fireEvent.click(historyTab);
    expect(screen.getByRole('status').textContent).toContain('正在读取');
    await screen.findByText('港区变化');
    fireEvent.click(screen.getByRole('tab', { name: '模块状态' }));
    fireEvent.click(historyTab);
    expect(onLoadHistory).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: /港区变化/ }));
    expect(onSelectTask).toHaveBeenCalledWith('task-2');
  });

  it('shows a failed history request and retries it on demand', async () => {
    const onLoadHistory = vi.fn()
      .mockRejectedValueOnce(new Error('network down'))
      .mockResolvedValueOnce([]);
    render(<ResourceBay modules={modules} evidence={[]} onLoadHistory={onLoadHistory} onSelectTask={vi.fn()} />);

    fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
    expect((await screen.findByRole('alert')).textContent).toContain('历史任务加载失败');
    fireEvent.click(screen.getByRole('button', { name: '重试' }));

    await waitFor(() => expect(onLoadHistory).toHaveBeenCalledTimes(2));
    expect(await screen.findByText('暂无后端历史任务。')).toBeTruthy();
  });
});
