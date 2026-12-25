export interface RelatedTopic {
  id: string;
  topic: string;
  question: string;
  level: string;
}

export interface HistoryTurn {
  role: 'user' | 'assistant';
  content: string;
  topic_id?: string | null;
  mode?: string | null;
}

export type ChatStatus =
  | 'answer'
  | 'clarify'
  | 'not_found'
  | 'greeting'
  | 'off_topic'
  | 'invalid';

export type ChatMode =
  | 'kb_exact'
  | 'debug_traceback'
  | 'synthesized'
  | 'clarify'
  | 'not_found'
  | 'off_topic'
  | 'greeting'
  | 'invalid';

export type ChatSource = 'verified_kb' | 'error_diagnosis' | 'synthesized' | 'system';

export interface ChatResponse {
  status: ChatStatus;
  mode: ChatMode;
  source: ChatSource;
  source_badge: string | null;
  message: string;
  entry_id: string | null;
  topic: string | null;
  level: string | null;
  python_version: string | null;
  question: string | null;
  answer: string | null;
  code: string | null;
  raises_error: boolean;
  expected_error: string | null;
  source_url: string | null;
  related: RelatedTopic[];
  suggestions: RelatedTopic[];
  approach_used: string | null;
  is_follow_up: boolean;
  rewritten_query: string | null;
  llm_unavailable?: boolean;
  latency_ms: number;
}

export interface ChatRequestPayload {
  question: string;
  code_snippet?: string | null;
  last_topic_id?: string | null;
  history?: HistoryTurn[];
  log_unanswered?: boolean;
  allow_llm?: boolean;
  force_synthesize?: boolean;
}

export interface TopicSummary {
  id: string;
  topic: string;
  level: string;
  question: string;
  python_version: string;
}

export interface TopicDetail extends TopicSummary {
  variations: string[];
  answer: string;
  code: string;
  raises_error: boolean;
  expected_error: string | null;
  related: RelatedTopic[];
  source_url: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  kb_count: number;
  active_approach: string;
  semantic_ready: boolean;
  llm_provider: string;
  llm_enabled: boolean;
  llm_available?: boolean;
  sandbox_enabled: boolean;
  python_version: string;
}

const API_BASE = import.meta.env.VITE_API_BASE ?? '';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === 'string') {
        detail = body.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function fetchTopics(query?: string): Promise<TopicSummary[]> {
  const qs = query && query.trim() ? `?q=${encodeURIComponent(query.trim())}` : '';
  return requestJson<TopicSummary[]>(`/api/topics${qs}`);
}

export function fetchTopicDetail(id: string): Promise<TopicDetail> {
  return requestJson<TopicDetail>(`/api/topics/${encodeURIComponent(id)}`);
}

export function sendChatQuestion(payload: ChatRequestPayload): Promise<ChatResponse> {
  return requestJson<ChatResponse>('/api/chat', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export interface StreamHandlers {
  onStatus?: (stage: string) => void;
  onMeta?: (meta: Partial<ChatResponse>) => void;
  onDelta?: (text: string) => void;
  onDone?: (finalResponse: ChatResponse) => void;
}

export async function streamChatQuestion(
  payload: ChatRequestPayload,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const dispatchBlock = (block: string) => {
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const rawLine of block.split(/\r?\n/)) {
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim();
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join('\n'));
    if (eventName === 'status') {
      handlers.onStatus?.(parsed.stage ?? 'searching_kb');
    } else if (eventName === 'meta') {
      handlers.onMeta?.(parsed as Partial<ChatResponse>);
    } else if (eventName === 'delta') {
      handlers.onDelta?.(parsed.text ?? '');
    } else if (eventName === 'done') {
      handlers.onDone?.(parsed as ChatResponse);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? '';
    for (const part of parts) {
      if (part.trim()) dispatchBlock(part);
    }
  }
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}
