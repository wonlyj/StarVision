import { useEffect, useRef, useState } from 'react';
import { localAssets } from '../assets';
import { quickModuleEntries } from '../lib/home-task';
import type { ModuleName } from '../lib/module-contract';

interface DashboardHeaderProps {
  subtitle: string;
  connectionLabel: string;
  taskTitle?: string;
  selectedFileCount?: number;
}

const resourceStatuses = [
  ['image_captioning', '已连接'],
  ['change_captioning', '已连接'],
  ['change_detection', '已连接'],
  ['visual_qa', '待接入'],
  ['visual_grounding', '待接入'],
  ['object_counting', '待接入'],
] as const;

export function DashboardHeader({ subtitle, connectionLabel, taskTitle = '当前遥感任务', selectedFileCount = 0 }: DashboardHeaderProps) {
  const [resourceOpen, setResourceOpen] = useState(false);
  const resourceTriggerRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef(false);
  const closeResourcePanel = () => {
    restoreFocusRef.current = true;
    setResourceOpen(false);
  };

  useEffect(() => {
    if (resourceOpen) {
      closeButtonRef.current?.focus();
    } else if (restoreFocusRef.current) {
      resourceTriggerRef.current?.focus();
      restoreFocusRef.current = false;
    }
  }, [resourceOpen]);

  return (
    <header className="dashboard-header">
      <div className="brand"><img src={localAssets.logo} alt="StarVision" /><strong>StarVision</strong><span>{subtitle}</span></div>
      <div className="header-actions"><span className="connection"><img src={localAssets.statusDot} alt="" />{connectionLabel}</span><button ref={resourceTriggerRef} className="resource-button" type="button" aria-haspopup="dialog" aria-expanded={resourceOpen} onClick={() => setResourceOpen((open) => !open)}><img src={localAssets.resource} alt="" />资源舱</button></div>
      {resourceOpen ? <section className="resource-status-panel" role="dialog" aria-label="资源状态" aria-modal="false" onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); closeResourcePanel(); } }}>
        <header className="resource-status-heading"><div><small>资源舱</small><h2>资源状态</h2></div><button ref={closeButtonRef} type="button" aria-label="关闭资源状态" onClick={closeResourcePanel}>×</button></header>
        <dl className="resource-context"><div><dt>当前任务</dt><dd>{taskTitle}</dd></div><div><dt>已选择影像{' '}</dt><dd>{selectedFileCount} 个</dd></div></dl>
        <ul className="resource-status-list">{resourceStatuses.map(([module, status]) => <li key={module}><code>{module}</code><span className={status === '已连接' ? 'is-connected' : 'is-pending'}>{status}</span></li>)}</ul>
      </section> : null}
    </header>
  );
}

type SidebarMode = 'home' | 'task';
interface DashboardSidebarProps {
  mode: SidebarMode;
  onNewTask?: () => void;
  selectedModule?: ModuleName | 'auto';
  onModuleSelect?: (module: ModuleName) => void;
}

const iconFor = { change: localAssets.sidebarChange, count: localAssets.sidebarCount, vqa: localAssets.sidebarVqa };
const moduleIconFor: Record<ModuleName, string> = {
  change_detection: iconFor.change,
  change_captioning: iconFor.change,
  image_captioning: iconFor.vqa,
  visual_qa: iconFor.vqa,
  visual_grounding: iconFor.count,
  object_counting: iconFor.count,
  scene_classification: iconFor.vqa,
  semantic_segmentation: iconFor.change,
};

export function DashboardSidebar({ mode, onNewTask, selectedModule = 'auto', onModuleSelect }: DashboardSidebarProps) {
  const taskMode = mode === 'task';
  return (
    <aside className="dashboard-sidebar" aria-label="任务导航">
      <button className="new-task-button" type="button" onClick={onNewTask}><img src={localAssets.newTask} alt="" />新建遥感任务</button>
      <p className="sidebar-caption">{taskMode ? '正在进行' : '场景快速入口'}</p>
      {taskMode ? <button className="scene-entry is-selected" type="button" aria-pressed="true"><img src={iconFor.change} alt="" /><span>港区双时相变化分析<small>● 运行中 · 68%</small></span></button> : <nav aria-label="模块快捷入口" style={{ maxHeight: '544px', overflowY: 'auto' }}>{quickModuleEntries.map((entry) => <button
        aria-label={`选择${entry.label}模块`}
        aria-pressed={selectedModule === entry.module}
        className={`scene-entry ${selectedModule === entry.module ? 'is-active' : ''}`}
        data-module={entry.module}
        type="button"
        key={entry.module}
        onClick={() => onModuleSelect?.(entry.module)}
      ><img className={entry.module === 'object_counting' ? 'scene-icon--count' : entry.module === 'visual_qa' ? 'scene-icon--vqa' : undefined} src={moduleIconFor[entry.module]} alt="" /><span>{entry.label}<small>{entry.detail}</small></span></button>)}</nav>}
      <div className="sidebar-divider" />
      <p className="sidebar-caption">{taskMode ? '最近完成' : '最近对话'}</p>
      <div className={`recent-list ${taskMode ? 'with-icons' : ''}`}>
        <div>{taskMode && <img src={iconFor.count} alt="" />}<span>{taskMode ? '机场目标统计' : '港区变化检测'}<small>{taskMode ? '已完成' : '2 分钟前'}</small></span></div>
        <div>{taskMode && <img src={iconFor.vqa} alt="" />}<span>{taskMode ? '林区影像问答' : '机场目标统计'}<small>{taskMode ? '已完成' : '昨天'}</small></span></div>
        {!taskMode && <div className="text-only"><span>林区覆盖问答<small>07 月 18 日</small></span></div>}
      </div>
      {!taskMode && <button className="all-conversations" type="button">查看全部对话 <b>→</b></button>}
      <div className="workspace-label"><img src={localAssets.workspace} alt="" />团队工作区 · 本地部署 <b>→</b></div>
    </aside>
  );
}
