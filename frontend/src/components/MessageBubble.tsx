import {
  ExternalLink,
  BookOpen,
  HelpCircle,
  Sparkles,
  Bug,
  Cpu,
} from 'lucide-react';
import type { ChatResponse, RelatedTopic } from '../api/client';
import { CodeBlock } from './CodeBlock';

export interface ChatMessage {
  id: string;
  sender: 'user' | 'bot';
  text: string;
  codeSnippet?: string;
  response?: Partial<ChatResponse>;
  isError?: boolean;
  isStreaming?: boolean;
}

interface MessageBubbleProps {
  message: ChatMessage;
  darkMode: boolean;
  allowLlm: boolean;
  onSelectTopic: (topic: RelatedTopic) => void;
  onAskFollowUp: (prompt: string) => void;
  onForceSynthesize: (originalQuestion: string) => void;
  previousUserQuestion?: string;
}

function renderFormattedProse(text: string) {
  // Safely split inline `code` segments without using dangerouslySetInnerHTML
  const parts = text.split(/(`[^`]+`)/g);
  return parts.map((part, index) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code
          key={index}
          className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[0.875em] font-medium text-[var(--accent-blue)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={index}>{part}</span>;
  });
}

export function MessageBubble({
  message,
  darkMode,
  allowLlm,
  onSelectTopic,
  onAskFollowUp,
  onForceSynthesize,
  previousUserQuestion,
}: MessageBubbleProps) {
  if (message.sender === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-[var(--accent-blue)] px-4 py-2.5 text-sm leading-relaxed text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap break-words">{message.text}</p>
          {message.codeSnippet && (
            <pre className="mt-2 overflow-x-auto rounded-lg bg-black/25 p-2.5 text-xs leading-relaxed text-white/95">
              <code>{message.codeSnippet}</code>
            </pre>
          )}
        </div>
      </div>
    );
  }

  const res = message.response;
  const isAnswer = res?.status === 'answer';
  const isSynthesized = res?.source === 'synthesized';
  const isErrorDiagnosis = res?.source === 'error_diagnosis';
  const canAskAiFallback =
    allowLlm &&
    !message.isStreaming &&
    !res?.llm_unavailable &&
    (res?.status === 'clarify' || res?.status === 'not_found') &&
    Boolean(previousUserQuestion);

  return (
    <div className="flex justify-start">
      <div
        className={`w-full max-w-[92%] rounded-2xl rounded-bl-sm border px-4 py-3.5 shadow-sm sm:max-w-[82%] ${
          message.isError
            ? 'border-red-300 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200'
            : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
        }`}
      >
        {(isAnswer || res?.source_badge) && res && (
          <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
            {isSynthesized ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-teal-500/40 bg-teal-50 px-2.5 py-0.5 font-medium text-teal-900 dark:bg-teal-950/60 dark:text-teal-200">
                <Cpu className="h-3 w-3" />
                {res.source_badge || 'Local LLM Draft'}
              </span>
            ) : isErrorDiagnosis ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/50 bg-amber-100 px-2.5 py-0.5 font-medium text-amber-950 dark:bg-amber-950/60 dark:text-amber-200">
                <Bug className="h-3 w-3" />
                {res.source_badge || 'Error Match'}
              </span>
            ) : res.topic ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-yellow-border)]/40 bg-[var(--accent-yellow-bg)] px-2.5 py-0.5 font-medium text-[var(--text-primary)]">
                <BookOpen className="h-3 w-3" />
                {res.source_badge || 'Verified KB'} • {res.topic}
              </span>
            ) : null}

            {res.topic && (isSynthesized || isErrorDiagnosis) && (
              <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 font-medium text-[var(--text-secondary)]">
                {res.topic}
              </span>
            )}
            {res.level && (
              <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 capitalize text-[var(--text-secondary)]">
                {res.level}
              </span>
            )}
            {res.python_version && (
              <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[var(--text-secondary)]">
                Python {res.python_version}
              </span>
            )}
            {res.is_follow_up && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-[var(--text-secondary)]">
                <Sparkles className="h-3 w-3" />
                Follow-up
              </span>
            )}
          </div>
        )}

        {res?.rewritten_query && (
          <p className="mb-1.5 text-[11px] italic text-[var(--text-secondary)]">
            Contextualized as: {res.rewritten_query}
          </p>
        )}

        <p className="whitespace-pre-wrap break-words text-[15px] leading-relaxed">
          {renderFormattedProse(message.text)}
          {message.isStreaming && (
            <span className="ml-1 inline-block h-4 w-1.5 animate-pulse bg-[var(--accent-blue)] align-middle" />
          )}
        </p>

        {res?.code && (
          <CodeBlock
            code={res.code}
            darkMode={darkMode}
            raisesError={res.raises_error}
            expectedError={res.expected_error}
          />
        )}

        {res?.suggestions && res.suggestions.length > 0 && (
          <div className="mt-3">
            <p className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
              <HelpCircle className="h-3.5 w-3.5" />
              {res.status === 'clarify'
                ? 'Did you mean one of these?'
                : 'Close topics in the knowledge base:'}
            </p>
            <div className="flex flex-wrap gap-2">
              {res.suggestions.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectTopic(item)}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-3 py-1.5 text-left text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-blue)] hover:text-[var(--accent-blue)]"
                >
                  <span className="font-semibold">{item.topic}:</span> {item.question}
                </button>
              ))}
            </div>
          </div>
        )}

        {res?.llm_unavailable && (
          <p className="mt-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--text-secondary)]">
            To enable local LLM synthesis, start Ollama (<code className="font-mono">ollama serve</code>) and pull a model (e.g. <code className="font-mono">ollama pull qwen2.5-coder:3b</code>).
          </p>
        )}

        {canAskAiFallback && previousUserQuestion && (
          <div className="mt-3">
            <button
              type="button"
              onClick={() => onForceSynthesize(previousUserQuestion)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 bg-teal-50 px-3 py-1.5 text-xs font-medium text-teal-900 transition hover:bg-teal-100 dark:bg-teal-950/50 dark:text-teal-200 dark:hover:bg-teal-900/60"
            >
              <Cpu className="h-3.5 w-3.5" />
              Ask AI to synthesize anyway
            </button>
          </div>
        )}

        {isAnswer && res && !message.isStreaming && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2.5">
            <div className="flex flex-wrap items-center gap-1.5">
              {(['Explain more', 'Show example', 'Edge cases', 'Quiz me'] as const).map(
                (label) => (
                  <button
                    key={label}
                    type="button"
                    onClick={() => onAskFollowUp(label.toLowerCase())}
                    className="rounded-md bg-[var(--bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--accent-blue)]"
                  >
                    {label}
                  </button>
                ),
              )}
            </div>
            {res.source_url && (
              <a
                href={res.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-[var(--accent-blue)] hover:underline"
              >
                Official Python Docs
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        )}

        {res?.related && res.related.length > 0 && !message.isStreaming && (
          <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-[var(--text-secondary)]">Related:</span>
            {res.related.map((rel) => (
              <button
                key={rel.id}
                type="button"
                onClick={() => onSelectTopic(rel)}
                className="rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-xs font-medium text-[var(--accent-blue)] transition hover:bg-[var(--bg-subtle)]"
              >
                {rel.topic}: {rel.question}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
