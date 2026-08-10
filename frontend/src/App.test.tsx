import { fireEvent, render, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const completedSnapshot = (taskId: string) => ({
  task_id: taskId, conversation_id: 'starvision-home', content: 'describe image', assets: [], state: 'completed', stage: 'completed', cancel_requested: false,
  created_at: 'now', updated_at: 'now', result: {}, source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
});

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

describe('StarVision front-end task workflow', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    window.history.replaceState({}, '', '/');
  });

  it('uploads evidence then executes an explicit module and opens its task', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201))
      .mockResolvedValueOnce(response({ task_id: 'task-1', state: 'queued', snapshot_url: '/api/v1/tasks/task-1', events_url: '/api/v1/tasks/task-1/events' }, 202))
      .mockResolvedValueOnce(response(completedSnapshot('task-1')));
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    selectModule(container, 'image_captioning');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'describe image');

    await waitFor(() => expect(window.location.pathname).toBe('/tasks/task-1'));
    expect(fetchMock.mock.calls[0][0]).toContain('/api/v1/assets');
    expect(fetchMock.mock.calls[1][0]).toContain('/api/v1/modules/image_captioning/executions');
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).toMatchObject({
      assets: [{ asset_id: 'asset-1', role: 'image' }],
      parameters: { language: 'zh', style: 'detailed' },
    });
  });

  it('keeps automatic mode as a natural-language message task instead of guessing a module in the UI', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201))
      .mockResolvedValueOnce(response({ task_id: 'task-auto', state: 'queued', snapshot_url: '/api/v1/tasks/task-auto', events_url: '/api/v1/tasks/task-auto/events' }, 202))
      .mockResolvedValueOnce(response(completedSnapshot('task-auto')));
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    selectModule(container, 'auto');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'what is visible in this image?');

    await waitFor(() => expect(window.location.pathname).toBe('/tasks/task-auto'));
    expect(fetchMock.mock.calls[1][0]).toContain('/api/v1/conversations/starvision-home/messages');
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).toMatchObject({
      content: 'what is visible in this image?',
      assets: [{ asset_id: 'asset-1', role: 'image' }],
    });
    expect(fetchMock.mock.calls[1][0]).not.toContain('/executions');
  });
});
