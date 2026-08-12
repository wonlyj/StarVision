import { useEffect, useId, useState } from 'react';
import type { AssetReference, ModuleCapability } from '../lib/api';
import type { TaskState } from '../lib/task-state';

export interface ResourceEvidenceItem {
  assetId: string;
  role: AssetReference['role'];
  previewUrl: string;
  filename?: string;
  taskId?: string;
}

export interface ResourceHistoryItem {
  taskId: string;
  title: string;
  state: TaskState;
  updatedAt: string;
}

interface ResourceBayProps {
  modules: ModuleCapability[];
  evidence: ResourceEvidenceItem[];
  moduleError?: string | null;
  onLoadHistory: () => Promise<ResourceHistoryItem[]>;
  onSelectTask: (taskId: string) => void;
}

type Tab = 'modules' | 'evidence' | 'history';

export function ResourceBay({ modules, evidence, moduleError, onLoadHistory, onSelectTask }: ResourceBayProps) {
  const [tab, setTab] = useState<Tab>('modules');
  const [history, setHistory] = useState<ResourceHistoryItem[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const panelId = useId();

  const loadHistory = async () => {
    setLoading(true);
    setError(null);
    try { setHistory(await onLoadHistory()); }
    catch { setError('历史任务加载失败，请重试。'); }
    finally { setLoading(false); }
  };

  useEffect(() => {
    if (tab === 'history' && history === null && !loading && !error) void loadHistory();
  }, [tab]);

  return <div className="resource-bay">
    <div className="resource-tabs" role="tablist" aria-label="资源类型">
      <button role="tab" aria-selected={tab === 'modules'} aria-controls={panelId} onClick={() => setTab('modules')}>模块状态</button>
      <button role="tab" aria-selected={tab === 'evidence'} aria-controls={panelId} onClick={() => setTab('evidence')}>当前影像</button>
      <button role="tab" aria-selected={tab === 'history'} aria-controls={panelId} onClick={() => setTab('history')}>历史任务</button>
    </div>
    <div id={panelId} role="tabpanel" className="resource-tabpanel">
      {tab === 'modules' && <>{moduleError && <p className="resource-empty" role="alert">{moduleError}</p>}{modules.length ? <ul className="resource-status-list">{modules.map((module) => <li key={module.name}><div><code>{module.name}</code>{module.display_name && <small>{module.display_name}</small>}</div><span className={module.enabled ? 'is-connected' : 'is-pending'}>{module.runtime_state ?? (module.enabled ? 'enabled' : 'disabled')}</span></li>)}</ul> : !moduleError && <p className="resource-empty">暂无后端模块状态。</p>}</>}
      {tab === 'evidence' && (evidence.length ? <ul className="resource-evidence-list">{evidence.map((item) => <li key={`${item.taskId ?? ''}-${item.assetId}-${item.role}`}><img src={item.previewUrl} alt={item.filename ?? `${item.role} 影像`} /><div><strong>{item.filename ?? item.assetId}</strong><small>{item.role}</small></div></li>)}</ul> : <p className="resource-empty">当前任务没有后端持久化影像。</p>)}
      {tab === 'history' && <>{loading && <p className="resource-empty" role="status">正在读取历史任务…</p>}{error && <div className="resource-error" role="alert"><p>{error}</p><button type="button" onClick={() => void loadHistory()}>重试</button></div>}{!loading && !error && history?.length === 0 && <p className="resource-empty">暂无后端历史任务。</p>}{!loading && !error && history && history.length > 0 && <ul className="resource-history-list">{history.map((item) => <li key={item.taskId}><button type="button" onClick={() => onSelectTask(item.taskId)} aria-label={`${item.title}，打开任务`}><strong>{item.title}</strong><span>{item.state}</span><small>{item.updatedAt}</small></button></li>)}</ul>}</>}
    </div>
  </div>;
}
