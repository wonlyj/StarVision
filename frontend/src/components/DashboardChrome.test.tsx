import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { DashboardHeader, DashboardSidebar } from './DashboardChrome';
import { ResourceBay } from './ResourceBay';

describe('DashboardSidebar module shortcuts', () => {
  const shortcuts = [
    ['change_detection', '变化检测'],
    ['change_captioning', '变化描述'],
    ['image_captioning', '影像描述'],
    ['visual_qa', '视觉问答'],
    ['visual_grounding', '视觉定位'],
    ['object_counting', '目标计数'],
    ['scene_classification', '场景分类'],
    ['semantic_segmentation', '语义分割'],
  ] as const;

  it('keeps the eight-module navigation instead of legacy simulated task progress', () => {
    render(<DashboardSidebar />);

    const moduleButtons = shortcuts.map(([, label]) => screen.getByRole('button', { name: `选择${label}模块` }));
    expect(moduleButtons).toHaveLength(8);
    expect(screen.getByRole('button', { name: '新建遥感任务' })).not.toBe(moduleButtons[0]);
    expect(screen.queryByText('68%')).toBeNull();
    expect(screen.queryByText(/^运行中 ·/)).toBeNull();
  });

  it('announces selection and dispatches the selected module', () => {
    const onModuleSelect = vi.fn();
    render(<DashboardSidebar selectedModule="visual_grounding" onModuleSelect={onModuleSelect} />);

    const selected = screen.getByRole('button', { name: '选择视觉定位模块' });
    expect(selected.getAttribute('aria-pressed')).toBe('true');
    expect(selected.getAttribute('data-module')).toBe('visual_grounding');

    fireEvent.click(screen.getByRole('button', { name: '选择语义分割模块' }));
    expect(onModuleSelect).toHaveBeenCalledWith('semantic_segmentation');
  });

  it('keeps deterministic icon sizing hooks for count and visual question answering', () => {
    const { container } = render(<DashboardSidebar />);

    expect(container.querySelector('.scene-icon--count')).not.toBeNull();
    expect(container.querySelector('.scene-icon--vqa')).not.toBeNull();
  });
});

describe('DashboardHeader resource status', () => {
  it('opens and closes a non-blocking panel containing the provided live resource bay', () => {
    render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" resourceBay={<p>后端实时资源</p>} />);
    const trigger = screen.getByRole('button', { name: '资源舱' });

    fireEvent.click(trigger);

    const dialog = screen.getByRole('dialog', { name: '资源舱' });
    expect(dialog.textContent).toContain('后端实时资源');
    expect(trigger.getAttribute('aria-controls')).toBe(dialog.id);

    fireEvent.click(screen.getByRole('button', { name: '关闭资源舱' }));
    expect(screen.queryByRole('dialog', { name: '资源舱' })).toBeNull();
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(trigger);
  });

  it('moves focus into the panel and restores it to the trigger after Escape', () => {
    render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" />);
    const trigger = screen.getByRole('button', { name: '资源舱' });

    trigger.focus();
    fireEvent.click(trigger);
    const closeButton = screen.getByRole('button', { name: '关闭资源舱' });
    expect(document.activeElement).toBe(closeButton);

    fireEvent.keyDown(closeButton, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: '资源舱' })).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('keeps the resource bay history cache mounted across close and reopen', async () => {
    const onLoadHistory = vi.fn().mockResolvedValue([{ taskId: 'task-1', title: '历史变化任务', state: 'completed', updatedAt: 'now' }]);
    render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" resourceBay={<ResourceBay modules={[]} evidence={[]} onLoadHistory={onLoadHistory} onSelectTask={vi.fn()} />} />);

    const trigger = screen.getByRole('button', { name: '资源舱' });
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
    await screen.findByText('历史变化任务');
    fireEvent.click(screen.getByRole('button', { name: '关闭资源舱' }));
    fireEvent.click(trigger);

    expect(screen.getByText('历史变化任务')).toBeTruthy();
    expect(onLoadHistory).toHaveBeenCalledTimes(1);
  });
});
