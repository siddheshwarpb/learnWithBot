import { useEffect, useRef, useState } from 'react';
import {
  Menu,
  Moon,
  Send,
  Sun,
  Trash2,
  WifiOff,
  RefreshCw,
  Terminal,
  Code2,
  Square,
  Cpu,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import {
  fetchHealth,
  fetchTopicDetail,
  fetchTopics,
  streamChatQuestion,
  type HealthResponse,
  type HistoryTurn,
  type RelatedTopic,
  type TopicSummary,
} from '../api/client';
import { MessageBubble, type ChatMessage } from '../components/MessageBubble';
import { TopicSidebar } from '../components/TopicSidebar';
import { readMigratedStorage, STORAGE_KEYS } from '../utils/storage';

const MAX_INPUT_LEN = 500;
const MAX_CODE_LEN = 4000;

const STARTER_QUESTIONS = [
  'What is a list in Python?',
  'How do I sort a dictionary by value?',
  'What do *args and **kwargs mean?',
  'UnboundLocalError: cannot access local variable',
];

const STAGE_LABELS: Record<string, string> = {
  searching_kb: 'Searching verified Python knowledge base...',
  analyzing_traceback: 'Analyzing code and Python traceback...',
  synthesizing: 'Generating grounded answer with local LLM...',
};

export function ChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      const saved = readMigratedStorage(STORAGE_KEYS.messages);
      return saved ? (JSON.parse(saved) as ChatMessage[]) : [];
    } catch {
      return [];
    }
  });
  const [darkMode, setDarkMode] = useState<boolean>(
    () => readMigratedStorage(STORAGE_KEYS.darkMode) === 'true',
  );
  const [logUnanswered, setLogUnanswered] = useState<boolean>(
    () => readMigratedStorage(STORAGE_KEYS.logUnanswered) === 'true',
  );
  const [allowLlm, setAllowLlm] = useState<boolean>(
    () => readMigratedStorage(STORAGE_KEYS.allowLlm) === 'true',
  );

  const [input, setInput] = useState('');
  const [codeSnippet, setCodeSnippet] = useState('');
  const [showCodeDrawer, setShowCodeDrawer] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [streamStage, setStreamStage] = useState<string>('searching_kb');
  const [lastTopicId, setLastTopicId] = useState<string | null>(null);
  const [topics, setTopics] = useState<TopicSummary[]>([]);
  const [topicsLoading, setTopicsLoading] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const feedEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
    localStorage.setItem(STORAGE_KEYS.darkMode, String(darkMode));
  }, [darkMode]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEYS.logUnanswered, String(logUnanswered));
  }, [logUnanswered]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEYS.allowLlm, String(allowLlm));
  }, [allowLlm]);

  useEffect(() => {
    try {
      const persisted = messages.filter((m) => !m.isStreaming);
      localStorage.setItem(STORAGE_KEYS.messages, JSON.stringify(persisted));
    } catch {
      // Ignore quota errors
    }
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isSending]);

  const loadBackendMetadata = async () => {
    setTopicsLoading(true);
    try {
      const [h, t] = await Promise.all([fetchHealth(), fetchTopics()]);
      setHealth(h);
      setTopics(t);
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    } finally {
      setTopicsLoading(false);
    }
  };

  useEffect(() => {
    void loadBackendMetadata();
  }, []);

  const buildHistory = (msgs: ChatMessage[]): HistoryTurn[] => {
    return msgs
      .filter((m) => !m.isError && !m.isStreaming)
      .slice(-8)
      .map((m) => ({
        role: m.sender === 'user' ? 'user' : 'assistant',
        content: m.text.slice(0, 1000),
        topic_id: m.response?.entry_id ?? null,
        mode: m.response?.mode ?? null,
      }));
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
  };

  const handleSend = async (
    overrideText?: string,
    options?: { forceSynthesize?: boolean },
  ) => {
    const text = (overrideText ?? input).trim();
    const snippet = overrideText ? '' : codeSnippet.trim();
    if (isSending) return;

    if (!text && !snippet) {
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-invalid`,
          sender: 'bot',
          text: 'Please type a Python question or paste a code snippet/traceback before sending.',
        },
      ]);
      return;
    }

    if (text.length > MAX_INPUT_LEN) {
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-toolong`,
          sender: 'bot',
          text: `Please keep your question under ${MAX_INPUT_LEN} characters (currently ${text.length}).`,
        },
      ]);
      return;
    }

    if (snippet.length > MAX_CODE_LEN) {
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-codetoolong`,
          sender: 'bot',
          text: `Please keep pasted code/tracebacks under ${MAX_CODE_LEN} characters.`,
        },
      ]);
      return;
    }

    const displayQuestion = text || 'Analyze this Python code / traceback';
    const historySnapshot = buildHistory(messages);
    const userMsg: ChatMessage = {
      id: `${Date.now()}-u`,
      sender: 'user',
      text: displayQuestion,
      codeSnippet: snippet || undefined,
    };
    const botId = `${Date.now()}-b`;

    setMessages((prev) => [
      ...prev,
      userMsg,
      {
        id: botId,
        sender: 'bot',
        text: '',
        isStreaming: true,
      },
    ]);
    if (!overrideText) {
      setInput('');
      if (snippet) {
        setCodeSnippet('');
        setShowCodeDrawer(false);
      }
    }

    setIsSending(true);
    setStreamStage(snippet ? 'analyzing_traceback' : 'searching_kb');

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      let streamedText = '';
      await streamChatQuestion(
        {
          question: text,
          code_snippet: snippet || null,
          last_topic_id: lastTopicId,
          history: historySnapshot,
          log_unanswered: logUnanswered,
          allow_llm: allowLlm,
          force_synthesize: Boolean(options?.forceSynthesize),
        },
        {
          onStatus: (stage) => setStreamStage(stage),
          onMeta: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === botId ? { ...m, response: meta } : m,
              ),
            );
          },
          onDelta: (delta) => {
            streamedText += delta;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === botId ? { ...m, text: streamedText } : m,
              ),
            );
          },
          onDone: (finalRes) => {
            if (finalRes.entry_id) {
              setLastTopicId(finalRes.entry_id);
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === botId
                  ? {
                      ...m,
                      text: finalRes.message,
                      response: finalRes,
                      isStreaming: false,
                    }
                  : m,
              ),
            );
          },
        },
        controller.signal,
      );
      setBackendOffline(false);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId
              ? {
                  ...m,
                  text: m.text || 'Generation stopped.',
                  isStreaming: false,
                }
              : m,
          ),
        );
      } else {
        setBackendOffline(true);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId
              ? {
                  ...m,
                  isError: true,
                  isStreaming: false,
                  text: 'Could not reach the learnWithBot backend server. Make sure FastAPI is running on port 8000, then try again.',
                }
              : m,
          ),
        );
      }
    } finally {
      abortRef.current = null;
      setIsSending(false);
      textareaRef.current?.focus();
    }
  };

  const handleOpenTopicById = async (topic: RelatedTopic | TopicSummary) => {
    const userMsg: ChatMessage = {
      id: `${Date.now()}-u`,
      sender: 'user',
      text: topic.question,
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsSending(true);
    setStreamStage('searching_kb');
    try {
      const detail = await fetchTopicDetail(topic.id);
      setBackendOffline(false);
      setLastTopicId(detail.id);
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-b`,
          sender: 'bot',
          text: detail.answer,
          response: {
            status: 'answer',
            mode: 'kb_exact',
            source: 'verified_kb',
            source_badge: 'Verified KB',
            message: detail.answer,
            entry_id: detail.id,
            topic: detail.topic,
            level: detail.level,
            python_version: detail.python_version,
            question: detail.question,
            answer: detail.answer,
            code: detail.code,
            raises_error: detail.raises_error,
            expected_error: detail.expected_error,
            source_url: detail.source_url,
            related: detail.related,
            suggestions: [],
            approach_used: health?.active_approach ?? null,
            is_follow_up: false,
            rewritten_query: null,
            latency_ms: 0,
          },
        },
      ]);
    } catch {
      setBackendOffline(true);
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-err`,
          sender: 'bot',
          isError: true,
          text: 'Unable to fetch that topic while the backend is offline.',
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleClearChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setLastTopicId(null);
    localStorage.removeItem(STORAGE_KEYS.messages);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  };

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[var(--bg-page)] text-[var(--text-primary)]">
      <TopicSidebar
        topics={topics}
        loading={topicsLoading}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onSelectTopic={(t) => void handleOpenTopicById(t)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open topic browser"
              className="rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent-blue)] text-white">
                <Terminal className="h-4 w-4" />
              </div>
              <div>
                <h1 className="text-base font-bold leading-tight tracking-tight">
                  learnWithBot
                </h1>
                <p className="text-xs text-[var(--text-secondary)]">
                  Ask in plain words. Learn Python clearly.
                </p>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setAllowLlm((prev) => !prev)}
              aria-pressed={allowLlm}
              title="Toggle optional local Ollama fallback for topics outside the verified KB"
              className={`hidden items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition sm:inline-flex ${
                allowLlm
                  ? 'border-teal-500/50 bg-teal-50 text-teal-900 dark:bg-teal-950/60 dark:text-teal-200'
                  : 'border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              {allowLlm
                ? health && health.llm_available === false
                  ? 'KB + LLM (offline)'
                  : 'KB + Local LLM'
                : 'KB Only'}
            </button>

            <label
              className="hidden cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] md:inline-flex"
              title="Locally save unanswered questions to help expand the knowledge base"
            >
              <input
                type="checkbox"
                checked={logUnanswered}
                onChange={(e) => setLogUnanswered(e.target.checked)}
                className="accent-[var(--accent-blue)]"
              />
              Log missed Qs
            </label>

            <button
              type="button"
              onClick={handleClearChat}
              disabled={messages.length === 0}
              aria-label="Clear chat history"
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Clear</span>
            </button>

            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              className="rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {backendOffline && (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 border-b border-amber-300 bg-amber-50 px-4 py-2 text-xs text-amber-950 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-100"
          >
            <div className="flex items-center gap-2">
              <WifiOff className="h-4 w-4 shrink-0" />
              <span>
                Backend offline. Start the FastAPI server to answer questions and browse topics.
              </span>
            </div>
            <button
              type="button"
              onClick={() => void loadBackendMetadata()}
              className="inline-flex items-center gap-1 rounded-md border border-amber-400 px-2.5 py-1 font-medium hover:bg-amber-100 dark:border-amber-700 dark:hover:bg-amber-900"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </button>
          </div>
        )}

        <main className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-4">
            {messages.length === 0 ? (
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 shadow-sm">
                <span className="inline-block rounded-full bg-[var(--accent-yellow-bg)] px-3 py-1 text-xs font-medium text-[var(--text-primary)]">
                  Verified Python Knowledge Base
                  {health ? ` • ${health.kb_count} topics` : ''}
                </span>
                <h2 className="mt-3 text-xl font-bold tracking-tight">
                  Welcome to learnWithBot
                </h2>
                <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
                  Ask Python questions in plain language, follow up across turns, or paste a traceback to diagnose errors. Verified knowledge-base cards are always prioritized and clearly labeled.
                </p>
                <div className="mt-5">
                  <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                    Try asking
                  </p>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {STARTER_QUESTIONS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => void handleSend(q)}
                        className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-page)] px-3.5 py-2.5 text-left text-sm font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-blue)] hover:text-[var(--accent-blue)]"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              messages.map((msg, idx) => {
                const prevUser =
                  msg.sender === 'bot' && idx > 0 && messages[idx - 1]?.sender === 'user'
                    ? messages[idx - 1].text
                    : undefined;
                return (
                  <MessageBubble
                    key={msg.id}
                    message={msg}
                    darkMode={darkMode}
                    allowLlm={allowLlm}
                    previousUserQuestion={prevUser}
                    onSelectTopic={(t) => void handleOpenTopicById(t)}
                    onAskFollowUp={(prompt) => void handleSend(prompt)}
                    onForceSynthesize={(q) =>
                      void handleSend(q, { forceSynthesize: true })
                    }
                  />
                );
              })
            )}

            {isSending && (
              <div className="flex items-center justify-between gap-2" aria-live="polite">
                <div className="inline-flex items-center gap-1.5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs text-[var(--text-secondary)]">
                  <span className="h-2 w-2 animate-bounce rounded-full bg-[var(--accent-blue)] [animation-delay:-0.2s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-[var(--accent-blue)] [animation-delay:-0.1s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-[var(--accent-blue)]" />
                  <span className="ml-1">
                    {STAGE_LABELS[streamStage] || 'Searching Python knowledge base...'}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleStopStreaming}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-red-600"
                >
                  <Square className="h-3 w-3 fill-current" />
                  Stop generating
                </button>
              </div>
            )}
            <div ref={feedEndRef} />
          </div>
        </main>

        <footer className="border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
            className="mx-auto max-w-3xl"
          >
            <div className="mb-2 flex items-center justify-between">
              <button
                type="button"
                onClick={() => setShowCodeDrawer((prev) => !prev)}
                aria-expanded={showCodeDrawer}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-page)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--accent-blue)] hover:text-[var(--accent-blue)]"
              >
                <Code2 className="h-3.5 w-3.5" />
                Paste code / traceback
                {showCodeDrawer ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
              {codeSnippet.trim() && (
                <span className="text-[11px] font-medium text-[var(--accent-blue)]">
                  Code attached ({codeSnippet.length}/{MAX_CODE_LEN})
                </span>
              )}
            </div>

            {showCodeDrawer && (
              <div className="mb-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-page)] p-2">
                <textarea
                  rows={4}
                  value={codeSnippet}
                  onChange={(e) => setCodeSnippet(e.target.value)}
                  placeholder="Paste Python code or a full Traceback here..."
                  aria-label="Paste code or traceback"
                  className="w-full resize-y bg-transparent font-mono text-xs leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:outline-none"
                />
                <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                  <span>Multi-line tracebacks & snippets are matched for errors automatically.</span>
                  <button
                    type="button"
                    onClick={() => setCodeSnippet('')}
                    className="hover:text-[var(--text-primary)]"
                  >
                    Clear snippet
                  </button>
                </div>
              </div>
            )}

            <div className="flex items-end gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-page)] p-2 focus-within:border-[var(--accent-blue)]">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask a Python question..."
                aria-label="Ask a Python question"
                className="max-h-32 min-h-[42px] flex-1 resize-y bg-transparent px-2 py-2 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={isSending}
                aria-label="Send question"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[var(--accent-blue)] px-3.5 text-sm font-medium text-white transition hover:bg-[var(--accent-blue-hover)] disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                <span className="hidden sm:inline">Send</span>
              </button>
            </div>
            <div className="mt-1.5 flex items-center justify-between px-1 text-[11px] text-[var(--text-secondary)]">
              <span>
                Mode: {allowLlm ? 'KB + Local LLM fallback' : 'Verified KB + Error Match'}.{' '}
                <span className="hidden sm:inline">Enter to send, Shift+Enter for new line.</span>
              </span>
              <span className={input.length > MAX_INPUT_LEN ? 'font-semibold text-red-600' : ''}>
                {input.length}/{MAX_INPUT_LEN}
              </span>
            </div>
          </form>
        </footer>
      </div>
    </div>
  );
}
