import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { localAssets } from '../assets';
import { quickModuleEntries } from '../lib/home-task';
import type { ModuleName } from '../lib/module-contract';

interface DashboardHeaderProps {
  subtitle: string;
  connectionLabel: string;
  taskTitle?: string;
  selectedFileCount?: number;
  resourceBay?: ReactNode;
}

export function DashboardHeader({ subtitle, connectionLabel, resourceBay }: DashboardHeaderProps) {
  const [resourceOpen, setResourceOpen] = useState(false);
  const resourceTriggerRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef(false);
  const panelId = useId();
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
      <div className="header-actions"><span className="connection"><img src={localAssets.statusDot} alt="" />{connectionLabel}</span><button ref={resourceTriggerRef} className="resource-button" type="button" aria-haspopup="dialog" aria-expanded={resourceOpen} aria-controls={panelId} onClick={() => setResourceOpen((open) => !open)}><img src={localAssets.resource} alt="" />资源舱</button></div>
      <section id={panelId} hidden={!resourceOpen} className="resource-status-panel" role="dialog" aria-label="资源舱" aria-modal="false" onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); closeResourcePanel(); } }}>
        <header className="resource-status-heading"><div><small>资源舱</small><h2>真实资源状态</h2></div><button ref={closeButtonRef} type="button" aria-label="关闭资源舱" onClick={closeResourcePanel}>×</button></header>
        {resourceBay ?? <p className="resource-empty">暂无后端资源数据。</p>}
      </section>
    </header>
  );
}

interface DashboardSidebarProps {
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

export function DashboardSidebar({ onNewTask, selectedModule = 'auto', onModuleSelect }: DashboardSidebarProps) {
  return (
    <aside className="dashboard-sidebar" aria-label="任务导航">
      <button className="new-task-button" type="button" onClick={onNewTask}><img src={localAssets.newTask} alt="" />新建遥感任务</button>
      <p className="sidebar-caption">场景快速入口</p>
      <nav aria-label="模块快捷入口" style={{ maxHeight: '544px', overflowY: 'auto' }}>{quickModuleEntries.map((entry) => <button
        aria-label={`选择${entry.label}模块`}
        aria-pressed={selectedModule === entry.module}
        className={`scene-entry ${selectedModule === entry.module ? 'is-active' : ''}`}
        data-module={entry.module}
        type="button"
        key={entry.module}
        onClick={() => onModuleSelect?.(entry.module)}
      ><img className={entry.module === 'object_counting' ? 'scene-icon--count' : entry.module === 'visual_qa' ? 'scene-icon--vqa' : undefined} src={moduleIconFor[entry.module]} alt="" /><span>{entry.label}<small>{entry.detail}</small></span></button>)}</nav>
      <div className="sidebar-divider" />
      <p className="sidebar-caption">最近对话</p>
      <div className="recent-list">
        <div><span>港区变化检测<small>2 分钟前</small></span></div>
        <div><span>机场目标统计<small>昨天</small></span></div>
        <div className="text-only"><span>林区覆盖问答<small>07 月 18 日</small></span></div>
      </div>
      <button className="all-conversations" type="button">查看全部对话 <b>→</b></button>
      <div className="workspace-label"><img src={localAssets.workspace} alt="" />团队工作区 · 本地部署 <b>→</b></div>
    </aside>
  );
}
