import { useEffect, useState } from 'react';
import { localAssets } from '../assets';
import type { TaskSnapshot } from '../lib/api';
import type { ModuleName } from '../lib/module-contract';
import { toResultPresentation, type ModuleResult } from '../lib/result-presentation';
import { describeStage, isTerminal, statusColor, taskRunState } from '../lib/task-state';
import { DashboardHeader, DashboardSidebar } from './DashboardChrome';
import { EvidencePreview, type EvidenceSlots } from './EvidencePreview';
import { ResultWorkbench } from './ResultWorkbench';

interface TaskArtboardProps {
  snapshot: TaskSnapshot | null;
  onCancel: () => Promise<void>;
  feedback: string | null;
  apiBaseUrl?: string;
}
const stages = ['接收任务', '校验影像与参数', '解析意图并生成执行计划', '执行遥感分析', '生成任务结论', '整理结果与证据'];
const moduleNames = new Set<ModuleName>(['change_detection', 'change_captioning', 'image_captioning', 'visual_qa', 'visual_grounding', 'object_counting', 'scene_classification', 'semantic_segmentation']);

function asModuleResult(value: unknown): ModuleResult | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const result = value as Record<string, unknown>;
  if (typeof result.module_name !== 'string' || !moduleNames.has(result.module_name as ModuleName)) return null;
  if (typeof result.status !== 'string' || typeof result.summary !== 'string') return null;
  if (!result.data || typeof result.data !== 'object' || Array.isArray(result.data) || !Array.isArray(result.artifacts)) return null;
  return result as unknown as ModuleResult;
}

/** ExecutionOutcome stores one or more normalized step results under results[]. */
function outcomeModuleResults(value: unknown, requestedModule: string | null | undefined): ModuleResult[] {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
  const results = (value as Record<string, unknown>).results;
  if (!Array.isArray(results)) return [];
  const candidates = results.flatMap((item) => {
    const result = asModuleResult(item);
    return result ? [result] : [];
  });
  if (requestedModule) {
    const selected = candidates.find((result) => result.module_name === requestedModule);
    return selected ? [selected] : [];
  }
  return candidates;
}

function taskEvidence(snapshot: TaskSnapshot | null, apiBaseUrl: string): {
  evidenceMode: 'single' | 'temporal';
  slots: EvidenceSlots;
  assetPreviews: [string | null, string | null];
} {
  const assets = snapshot?.assets ?? [];
  const before = assets.find((asset) => asset.role === 'image_t1');
  const after = assets.find((asset) => asset.role === 'image_t2');
  const single = assets.find((asset) => asset.role === 'image');
  const temporal = Boolean(before || after);
  const assetFile = (assetId: string | undefined): File | null => assetId ? new File([], assetId, { type: 'image/*' }) : null;
  const previewUrl = (assetId: string | undefined): string | null => assetId
    ? apiBaseUrl.replace(/\/$/, '') + '/api/v1/assets/' + encodeURIComponent(assetId) + '/preview'
    : null;

  return temporal
    ? {
      evidenceMode: 'temporal',
      slots: [assetFile(before?.asset_id), assetFile(after?.asset_id)],
      assetPreviews: [previewUrl(before?.asset_id), previewUrl(after?.asset_id)],
    }
    : {
      evidenceMode: 'single',
      slots: [assetFile(single?.asset_id), null],
      assetPreviews: [previewUrl(single?.asset_id), null],
    };
}

function evidencePresentation(results: ModuleResult[], apiBaseUrl: string) {
  const presentations = results.map((result) => toResultPresentation(result, apiBaseUrl));
  return presentations.find((presentation) => presentation.maskUrl || presentation.annotations?.length) ?? presentations[0] ?? null;
}

export function TaskArtboard({ snapshot, onCancel, feedback, apiBaseUrl = '' }: TaskArtboardProps) {
  const [cancelling, setCancelling] = useState(false);
  const results = outcomeModuleResults(snapshot?.result, snapshot?.requested_module);
  const presentation = evidencePresentation(results, apiBaseUrl);
  const evidence = taskEvidence(snapshot, apiBaseUrl);
  const moduleName = results[0]?.module_name ?? snapshot?.requested_module ?? '遥感任务';
  const phase = taskRunState(snapshot?.state ?? 'accepted');
  const current = describeStage(snapshot?.stage ?? 'queued', snapshot?.state);
  const cancel = async () => { if (!snapshot || cancelling || snapshot.cancel_requested || isTerminal(snapshot.state)) return; setCancelling(true); try { await onCancel(); } finally { setCancelling(false); } };
  useEffect(() => { document.title = snapshot ? `StarVision · ${snapshot.state}` : 'StarVision · 任务执行中'; }, [snapshot]);

  return <main className="dashboard task-dashboard" aria-label="StarVision 任务执行中">
    <DashboardHeader subtitle="任务执行中" connectionLabel="SSE 实时连接" />
    <div className="dashboard-grid">
      <DashboardSidebar mode="task" onNewTask={() => { window.history.pushState({}, '', '/'); window.dispatchEvent(new PopStateEvent('popstate')); }} />
      <section className="task-main-column">
        <section className="hero-card task-hero"><img src={localAssets.heroSatellite} alt="卫星观测地球" /><div><h1>{moduleName}</h1><p>{snapshot?.content || '正在等待后端返回任务说明。'}</p><small>{snapshot?.assets.map((asset) => `${asset.role}: ${asset.asset_id}`).join('　·　') || '任务证据正在同步'}</small></div><code>{snapshot?.task_id ?? 'task_01J4XR9A7K2C'}</code></section>
        {snapshot && isTerminal(snapshot.state) && results.length ? <section className="result-workbench-list" aria-label="任务模块结果">{results.map((result, index) => <ResultWorkbench key={result.step_id ?? `${result.module_name}-${index}`} presentation={toResultPresentation(result, apiBaseUrl)} instruction={snapshot.content} />)}</section> : snapshot && isTerminal(snapshot.state) ? <section className="result-empty" role="status">没有可展示的模块结果。</section> : <section className="execution-card"><div className="execution-heading"><h2>{phase === 'failed' ? '任务执行失败' : phase === 'cancelled' ? '任务已停止' : '正在执行任务'}</h2><strong>{phase === 'succeeded' ? '100%' : phase === 'running' ? '68%' : '12%'}</strong></div><div className="progress-track"><i /></div>
          <ol className="stage-list">{stages.map((label, index) => { const active = phase === 'running' && index === 3; const done = index < 3 || phase === 'succeeded'; return <li className={done ? 'done' : active ? 'active' : ''} key={label}><span>{done && <img src={localAssets.checkmark} alt="已完成" />}</span><b>{label}</b><em>{done ? ['received', 'validating', 'planning', 'step_running'][index] : active ? snapshot?.stage ?? 'running' : 'queued'}</em><time>{done ? `00:0${index * 2 + 2}` : '--:--'}</time></li>; })}</ol>
          <div className="current-step"><img src={localAssets.currentStep} alt="" /><small>当前步骤</small><p><i className={`runtime-dot ${statusColor(snapshot?.state ?? 'queued')}`} />{current}</p></div>
        </section>}
        {!isTerminal(snapshot?.state ?? '') ? <><div className="task-warning">ⓘ　停止后会先进入“正在停止”，待 Worker 安全结束当前推理。</div><button className="stop-task-button" type="button" onClick={cancel} disabled={!snapshot || cancelling || snapshot.cancel_requested}>{cancelling ? '停止中…' : '停止任务'}</button></> : null}
        <section className="follow-up"><p>任务运行期间可继续输入补充指令，将在当前任务结束后处理…</p><button type="button">➤　加入后续指令</button></section>
        {feedback && <p className="task-feedback" role="status">{feedback}</p>}
      </section>
      <aside className="task-evidence-column"><div className="task-evidence-bg"><img src={localAssets.rightBackground} alt="" /></div><section className="temporal-evidence"><h2>任务证据</h2><div className="evidence-tabs"><button className="is-current">并排对比</button><button>叠加视图</button><button>结果图层</button></div><EvidencePreview evidenceMode={evidence.evidenceMode} slots={evidence.slots} assetPreviews={evidence.assetPreviews} apiBaseUrl={apiBaseUrl} presentation={presentation} onSelectSlot={() => undefined} /><p>任务状态与结果证据以服务端快照为准</p></section><section className="execution-info"><h2>执行信息</h2><dl><dt>任务状态</dt><dd>{phase === 'running' ? '运行中' : phase === 'succeeded' ? '已完成' : phase === 'failed' ? '失败' : phase === 'cancelled' ? '已停止' : '等待中'}</dd><dt>模型模块</dt><dd>{moduleName}</dd><dt>执行设备</dt><dd>由后端任务调度决定</dd><dt>数据来源</dt><dd className="truth">真实任务</dd></dl></section></aside>
    </div>
  </main>;
}
