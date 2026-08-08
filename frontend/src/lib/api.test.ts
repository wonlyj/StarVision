import { describe, expect, it, vi } from 'vitest';
import {
  cancelTask,
  createConversation,
  createMessageTask,
  createSession,
  createTask,
  executeModule,
  listModules,
  uploadAsset,
} from './api';

const config = { baseUrl: 'http://api.test', sessionId: 'session-1', conversationId: 'demo' };
const jsonResponse = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

describe('StarVision API client', () => {
  it('creates a task with the backend-required session header and request body', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      task_id: 'task-1', state: 'queued', snapshot_url: '/api/v1/tasks/task-1', events_url: '/api/v1/tasks/task-1/events',
    }), { status: 202 }));
    vi.stubGlobal('fetch', fetchMock);

    await createTask(config, {
      content: '比较两期港区影像', assets: [], clientRequestId: 'request-1',
    });

    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/conversations/demo/messages',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
        credentials: 'include',
      }),
    );
  });

  it('sends a cancellation request to the owned task endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ task_id: 'task-1', state: 'cancel_requested' })));
    vi.stubGlobal('fetch', fetchMock);

    await cancelTask(config, 'task-1');

    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/tasks/task-1/cancel',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
        credentials: 'include',
      }),
    );
  });

  it('uploads a file then executes one explicit module with asset ids', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ asset_id: 'ast_1', preview_url: '/api/v1/assets/ast_1/preview' }, 201))
      .mockResolvedValueOnce(jsonResponse({ task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events' }, 202));
    vi.stubGlobal('fetch', fetchMock);

    const asset = await uploadAsset(config, new File(['x'], 'image.png', { type: 'image/png' }));
    await executeModule(config, 'scene_classification', {
      clientRequestId: 'req-1',
      conversationId: 'demo',
      assets: [{ asset_id: asset.asset_id, role: 'image' }],
      parameters: { top_k: 5 },
    });

    expect(fetchMock.mock.calls[0][0]).toBe('http://api.test/api/v1/assets');
    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({
      method: 'POST',
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
      body: expect.any(FormData),
    }));
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/api/v1/modules/scene_classification/executions');
    expect(fetchMock.mock.calls[1][1]).toEqual(expect.objectContaining({
      method: 'POST',
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1', 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        client_request_id: 'req-1',
        conversation_id: 'demo',
        assets: [{ asset_id: 'ast_1', role: 'image' }],
        parameters: { top_k: 5 },
      }),
    }));
  });

  it('creates a session and conversation before sending an automatic task', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ session_id: 'session-1', locale: 'zh-CN', created_at: 'now', expires_at: 'later' }, 201))
      .mockResolvedValueOnce(jsonResponse({ conversation_id: 'cnv_1', title: '港区变化', created_at: 'now', updated_at: 'now' }, 201))
      .mockResolvedValueOnce(jsonResponse({ task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events' }, 202));
    vi.stubGlobal('fetch', fetchMock);

    await createSession(config);
    const conversation = await createConversation(config, '港区变化');
    await createMessageTask({ ...config, conversationId: conversation.conversation_id }, {
      content: '比较两期港区影像',
      clientRequestId: 'req-1',
      assets: [
        { asset_id: 'ast_before', role: 'image_t1' },
        { asset_id: 'ast_after', role: 'image_t2' },
      ],
    });

    expect(fetchMock.mock.calls[0]).toEqual([
      'http://api.test/api/v1/sessions',
      expect.objectContaining({
        method: 'POST',
        credentials: 'include',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1', 'Content-Type': 'application/json' }),
        body: JSON.stringify({ client_name: 'starvision-web', locale: 'zh-CN' }),
      }),
    ]);
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/api/v1/conversations');
    expect(fetchMock.mock.calls[2]).toEqual([
      'http://api.test/api/v1/conversations/cnv_1/messages',
      expect.objectContaining({
        method: 'POST',
        credentials: 'include',
        body: expect.any(String),
      }),
    ]);
    expect(JSON.parse(fetchMock.mock.calls[2][1].body as string)).toEqual({
          content: '比较两期港区影像',
          client_request_id: 'req-1',
          assets: [
            { asset_id: 'ast_before', role: 'image_t1' },
            { asset_id: 'ast_after', role: 'image_t2' },
          ],
        });
  });

  it('lists the backend module catalog for the current session', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [{ name: 'visual_qa', enabled: true }] }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(listModules(config)).resolves.toEqual({ items: [{ name: 'visual_qa', enabled: true }] });
    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/modules', expect.objectContaining({
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
    }));
  });

  it('keeps an API error envelope message visible to callers', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ error: { message: '缺少目标类型' } }, 422)));

    await expect(executeModule(config, 'object_counting', {
      clientRequestId: 'r', assets: [], parameters: {},
    })).rejects.toThrow('缺少目标类型');
  });

  it('omits conversation_id when an explicit module execution has no conversation', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events',
    }, 202));
    vi.stubGlobal('fetch', fetchMock);

    await executeModule(config, 'scene_classification', {
      clientRequestId: 'req-1',
      assets: [{ asset_id: 'ast_1', role: 'image' }],
      parameters: {},
    });

    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({
      client_request_id: 'req-1',
      assets: [{ asset_id: 'ast_1', role: 'image' }],
      parameters: {},
    });
  });
});
