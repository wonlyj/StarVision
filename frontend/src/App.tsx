import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { HomeArtboard, type HomeTaskSubmitRequest } from './components/HomeArtboard';
import { TaskArtboard } from './components/TaskArtboard';
import {
  ApiError,
  cancelTask,
  createConversation,
  createMessageTask,
  createSession,
  executeModule,
  getTask,
  getCurrentSession,
  listConversations,
  makeClientRequestId,
  streamTaskEvents,
  uploadAsset,
  type ApiConfig,
  type AssetReference,
  type TaskSnapshot,
} from './lib/api';
import { assetRolesFor, parametersFor } from './lib/module-contract';
import { applyTaskEvent, isTerminal } from './lib/task-state';
import { getHomeLayoutMode, getWideHomeColumns } from './lib/layout';
import { getViewportTransform } from './lib/viewport';

const bootstrapConfig: ApiConfig = {
  baseUrl: import.meta.env.VITE_API_BASE_URL ?? '',
  conversationId: '',
  ...(import.meta.env.VITE_DEVELOPMENT_SESSION_ID
    ? { developmentSessionId: import.meta.env.VITE_DEVELOPMENT_SESSION_ID }
    : {}),
};

function taskIdFromPath(): string | null {
  const match = window.location.pathname.match(/^\/tasks\/([^/]+)$/);
  return match ? decodeURIComponent(match[1]) : null;
}

function getBrowserViewport() {
  const visual = window.visualViewport;
  return {
    width: visual?.width ?? window.innerWidth,
    height: visual?.height ?? window.innerHeight,
  };
}

function autoAssetRoles(assetIds: string[]): AssetReference[] {
  if (assetIds.length === 1) return [{ asset_id: assetIds[0], role: 'image' }];
  if (assetIds.length === 2) {
    return [
      { asset_id: assetIds[0], role: 'image_t1' },
      { asset_id: assetIds[1], role: 'image_t2' },
    ];
  }
  throw new Error('自动路由需要上传 1 或 2 张影像。');
}

export default function App() {
  const [taskId, setTaskId] = useState(taskIdFromPath);
  const [snapshot, setSnapshot] = useState<TaskSnapshot | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const cancelRequestedRef = useRef(false);
  const [viewportTransform, setViewportTransform] = useState(() => getViewportTransform(window.innerWidth, window.innerHeight));
  const [homeLayout, setHomeLayout] = useState(() => getHomeLayoutMode(getBrowserViewport().width));
  const [homeColumns, setHomeColumns] = useState(() => getWideHomeColumns(getBrowserViewport().width));
  const isTaskPage = Boolean(taskId);
  const taskConfig = useMemo<ApiConfig | null>(() => conversationId
    ? { ...bootstrapConfig, conversationId }
    : null, [conversationId]);

  useEffect(() => {
    const handle = () => setTaskId(taskIdFromPath());
    window.addEventListener('popstate', handle);
    return () => window.removeEventListener('popstate', handle);
  }, []);

  useEffect(() => {
    const updateScale = () => {
      const viewport = getBrowserViewport();
      setViewportTransform(getViewportTransform(window.innerWidth, window.innerHeight));
      setHomeLayout(getHomeLayoutMode(viewport.width));
      setHomeColumns(getWideHomeColumns(viewport.width));
    };
    window.addEventListener('resize', updateScale);
    window.visualViewport?.addEventListener('resize', updateScale);
    return () => {
      window.removeEventListener('resize', updateScale);
      window.visualViewport?.removeEventListener('resize', updateScale);
    };
  }, []);

  useEffect(() => {
    let disposed = false;
    const bootstrap = async () => {
      try {
        let session;
        try {
          session = await getCurrentSession(bootstrapConfig);
        } catch (error) {
          if (!(error instanceof ApiError) || (error.status !== 401 && error.status !== 404)) throw error;
          session = await createSession(bootstrapConfig);
        }
        const conversations = await listConversations(bootstrapConfig);
        const conversation = conversations.items[0] ?? await createConversation(bootstrapConfig, 'StarVision 首页');
        if (disposed) return;
        setSessionId(session.session_id);
        setConversationId(conversation.conversation_id);
        setBootstrapError(null);
      } catch (error) {
        if (disposed) return;
        setBootstrapError(error instanceof ApiError ? error.message : '无法建立后端会话，请检查 API 服务。');
      }
    };
    void bootstrap();
    return () => { disposed = true; };
  }, []);

  const submitHomeTask = useCallback(async (request: HomeTaskSubmitRequest) => {
    if (!taskConfig || !sessionId) throw new Error(bootstrapError ?? '正在建立服务会话，请稍后再发送任务。');
    const files = request.slots.filter((file): file is File => file !== null);
    const assets = await Promise.all(files.map((file) => uploadAsset(taskConfig, file)));
    const assetIds = assets.map((asset) => asset.asset_id);
    const accepted = request.moduleName === 'auto'
      ? await createMessageTask(taskConfig, {
        content: request.content,
        assets: autoAssetRoles(assetIds),
        clientRequestId: makeClientRequestId(),
      })
      : await executeModule(taskConfig, request.moduleName, {
        clientRequestId: makeClientRequestId(),
        conversationId: taskConfig.conversationId,
        assets: assetRolesFor(request.moduleName, assetIds),
        parameters: parametersFor(request.moduleName, request.content, request.parameterValues),
      });

    window.history.pushState({}, '', `/tasks/${encodeURIComponent(accepted.task_id)}`);
    setTaskId(accepted.task_id);
    return {
      taskId: accepted.task_id,
      assetPreviews: [assets[0]?.preview_url ?? null, assets[1]?.preview_url ?? null] as [string | null, string | null],
    };
  }, [bootstrapError, sessionId, taskConfig]);

  useEffect(() => {
    if (!taskId) { setSnapshot(null); return; }
    cancelRequestedRef.current = false;
    const controller = new AbortController();
    let lastEventId: number | undefined;
    let reconnectAttempts = 0;
    const load = async () => {
      setFeedback('正在读取任务快照…');
      try {
        let current = await getTask(bootstrapConfig, taskId);
        setSnapshot(current);
        setFeedback(isTerminal(current.state) ? '任务状态已同步。' : '已连接任务状态流。');
        let streamError: unknown;
        while (!controller.signal.aborted && !isTerminal(current.state) && current.state !== 'cancel_requested' && !current.cancel_requested && !cancelRequestedRef.current) {
          try {
            await streamTaskEvents(bootstrapConfig, taskId, (event) => {
              const update = applyTaskEvent(current, event, lastEventId);
              if (!update.accepted) return;
              current = update.snapshot;
              lastEventId = update.lastEventId;
              setSnapshot(current);
              setFeedback(`已收到后台事件：${event.type}`);
            }, controller.signal, lastEventId);
            if (controller.signal.aborted) return;
            current = await getTask(bootstrapConfig, taskId);
            setSnapshot(current);
          } catch (error) {
            if (controller.signal.aborted) return;
            streamError = error;
            current = await getTask(bootstrapConfig, taskId);
            setSnapshot(current);
          }
          if (isTerminal(current.state) || current.state === 'cancel_requested' || current.cancel_requested || cancelRequestedRef.current) break;
          if (reconnectAttempts < 1) {
            reconnectAttempts += 1;
            setFeedback('任务状态流连接中断，正在使用最近事件续连…');
            continue;
          }
          streamError ??= new Error('SSE stream ended before the task reached a terminal state');
          break;
        }
        if (controller.signal.aborted) return;
        current = await getTask(bootstrapConfig, taskId);
        setSnapshot(current);
        setFeedback(streamError ? '任务状态流重连失败，已回读最新任务快照。' : '任务状态已同步。');
      } catch (error) {
        if (controller.signal.aborted) return;
        setFeedback(error instanceof ApiError ? error.message : '任务状态流连接失败，请确认 API 与网络。');
      }
    };
    void load();
    return () => controller.abort();
  }, [taskId]);

  const cancel = useCallback(async () => {
    if (!taskId) return;
    setFeedback('正在请求停止任务…');
    try {
      const next = await cancelTask(bootstrapConfig, taskId);
      cancelRequestedRef.current = next.cancel_requested || next.state === 'cancel_requested' || next.state === 'cancelled';
      setSnapshot(next);
      setFeedback(next.cancel_requested ? '已向后端提交停止请求，Worker 会在安全边界结束。' : '任务已停止。');
    } catch (error) {
      setFeedback(error instanceof ApiError ? error.message : '停止请求未能发送。');
    }
  }, [taskId]);

  const screen = useMemo(() => isTaskPage
    ? <TaskArtboard snapshot={snapshot} onCancel={cancel} feedback={feedback} apiBaseUrl={bootstrapConfig.baseUrl} />
    : <HomeArtboard onSubmitTask={submitHomeTask} />, [cancel, feedback, isTaskPage, snapshot, submitHomeTask]);
  if (!isTaskPage) {
    return <div className="page-shell responsive-shell" data-home-layout={homeLayout} style={{ '--home-sidebar': `${homeColumns.sidebar}px`, '--home-main': `${homeColumns.main}px`, '--home-evidence': `${homeColumns.evidence}px`, '--home-gap': `${homeColumns.gap}px`, '--home-right-inset': `${homeColumns.rightInset}px` } as CSSProperties}>{screen}</div>;
  }

  return <div className="page-shell legacy-artboard-shell" style={{ '--artboard-scale': viewportTransform.x } as CSSProperties}>
    <div className="artboard-stage">{screen}</div>
  </div>;
}
