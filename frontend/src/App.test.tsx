import { fireEvent, render, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const session = { session_id: 'session-live', locale: 'zh-CN', created_at: 'now', expires_at: 'later' };
const conversation = { conversation_id: 'cnv-live', title: 'StarVision 首页', created_at: 'now', updated_at: 'now' };
const accepted = (taskId: string) => ({ task_id: taskId, state: 'queued', snapshot_url: `/api/v1/tasks/${taskId}`, events_url: `/api/v1/tasks/${taskId}/events` });
const snapshot = (taskId: string, state = 'completed') => ({
  task_id: taskId, conversation_id: 'cnv-live', content: 'describe image', assets: [], state, stage: state,
  cancel_requested: false, created_at: 'now', updated_at: 'now', result: {}, source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
});

function sse(block: string) {
  const encoder = new TextEncoder();
  return new Response(new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(encoder.encode(block)); controller.close(); },
  }), { status: 200 });
}

function openSse() {
  return new Response(new ReadableStream<Uint8Array>({ start() {} }), { status: 200 });
}

function selectModule(container: HTMLElement, moduleName: string) {
  fireEvent.change(container.querySelector<HTMLSelectElement>('select[name="module"]')!, { target: { value: moduleName } });
}

function upload(container: HTMLElement, files: File[]) {
  fireEvent.change(container.querySelector<HTMLInputElement>('input[type="file"]')!, { target: { files } });
}

function send(container: HTMLElement, content: string) {
  fireEvent.change(container.querySelector<HTMLTextAreaElement>('textarea')!, { target: { value: content } });
  fireEvent.click(container.querySelector<HTMLButtonElement>('button.send-task-button')!);
}

function backendForSubmission(taskId: string) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith('/api/v1/sessions')) return response(session, 201);
    if (url.endsWith('/api/v1/conversations')) return response(conversation, 201);
    if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
    if (url.includes('/executions') || url.includes('/messages')) return response(accepted(taskId), 202);
    if (url.endsWith(`/api/v1/tasks/${taskId}`)) return response(snapshot(taskId));
    throw new Error(`unexpected request ${url}`);
  });
}

describe('StarVision front-end task workflow', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    window.history.replaceState({}, '', '/');
  });

  it('bootstraps a real session and conversation before explicit module execution', async () => {
    const fetchMock = backendForSubmission('task-1');
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    selectModule(container, 'image_captioning');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'describe image');

    await waitFor(() => expect(window.location.pathname).toBe('/tasks/task-1'));
    const execution = fetchMock.mock.calls.find(([url]) => String(url).includes('/modules/image_captioning/executions')) as unknown as [RequestInfo | URL, RequestInit];
    expect(JSON.parse(execution[1].body as string)).toMatchObject({
      conversation_id: 'cnv-live',
      assets: [{ asset_id: 'asset-1', role: 'image' }],
      parameters: { language: 'zh', style: 'detailed' },
    });
    const sessionRequest = fetchMock.mock.calls[0] as unknown as [RequestInfo | URL, RequestInit];
    expect(sessionRequest[1].headers).not.toHaveProperty('X-Session-ID');
  });

  it('uses the bootstrapped conversation for automatic natural-language tasks', async () => {
    const fetchMock = backendForSubmission('task-auto');
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    selectModule(container, 'auto');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'what is visible in this image?');

    await waitFor(() => expect(window.location.pathname).toBe('/tasks/task-auto'));
    const message = fetchMock.mock.calls.find(([url]) => String(url).includes('/conversations/cnv-live/messages')) as unknown as [RequestInfo | URL, RequestInit];
    expect(JSON.parse(message[1].body as string)).toMatchObject({
      content: 'what is visible in this image?',
      assets: [{ asset_id: 'asset-1', role: 'image' }],
    });
  });

  it('recovers a snapshot and reconnects SSE using the last accepted event id', async () => {
    window.history.replaceState({}, '', '/tasks/task-live');
    let taskReads = 0;
    let streamReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/v1/sessions')) return response(session, 201);
      if (url.endsWith('/api/v1/conversations')) return response(conversation, 201);
      if (url.endsWith('/api/v1/tasks/task-live')) {
        taskReads += 1;
        return response(snapshot('task-live', taskReads < 3 ? 'running' : 'completed'));
      }
      if (url.endsWith('/api/v1/tasks/task-live/events')) {
        streamReads += 1;
        return streamReads === 1
          ? sse('id: 7\nevent: task_started\ndata: {"state":"running"}\n\n')
          : sse('id: 8\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    await waitFor(() => expect(streamReads).toBe(2));
    const reconnect = fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/events'))[1] as unknown as [RequestInfo | URL, RequestInit];
    expect(reconnect[1].headers).toMatchObject({ 'Last-Event-ID': '7' });
    await waitFor(() => expect(taskReads).toBeGreaterThanOrEqual(3));
  });

  it('cancels a running backend task through its owned task endpoint', async () => {
    window.history.replaceState({}, '', '/tasks/task-cancel');
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/v1/sessions')) return response(session, 201);
      if (url.endsWith('/api/v1/conversations')) return response(conversation, 201);
      if (url.endsWith('/api/v1/tasks/task-cancel')) return response(snapshot('task-cancel', 'running'));
      if (url.endsWith('/api/v1/tasks/task-cancel/events')) return openSse();
      if (url.endsWith('/api/v1/tasks/task-cancel/cancel')) return response({ ...snapshot('task-cancel', 'cancel_requested'), cancel_requested: true });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    const stop = container.querySelector<HTMLButtonElement>('button.stop-task-button')!;
    await waitFor(() => expect(stop.disabled).toBe(false));
    fireEvent.click(stop);

    await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/tasks/task-cancel/cancel'))).toBe(true));
  });
});
