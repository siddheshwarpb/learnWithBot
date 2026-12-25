import { useState } from 'react';
import { Highlight, themes } from 'prism-react-renderer';
import { Check, Copy, AlertTriangle } from 'lucide-react';

interface CodeBlockProps {
  code: string;
  darkMode: boolean;
  raisesError?: boolean;
  expectedError?: string | null;
}

export function CodeBlock({
  code,
  darkMode,
  raisesError = false,
  expectedError,
}: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback if clipboard API is unavailable
    }
  };

  return (
    <div className="mt-3 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[#f7f5f0] dark:bg-[#0b1220]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3 py-1.5 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-mono font-medium text-[var(--text-secondary)]">
            python
          </span>
          {raisesError && (
            <span className="inline-flex items-center gap-1 rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-900 dark:bg-amber-950 dark:text-amber-200">
              <AlertTriangle className="h-3 w-3" />
              Intentionally raises {expectedError || 'an error'}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy code example"
          className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium text-[var(--text-secondary)] transition hover:bg-black/5 hover:text-[var(--text-primary)] dark:hover:bg-white/10"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
              Copied
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              Copy
            </>
          )}
        </button>
      </div>
      <Highlight
        theme={darkMode ? themes.nightOwl : themes.github}
        code={code.trimEnd()}
        language="python"
      >
        {({ className, style, tokens, getLineProps, getTokenProps }) => (
          <pre
            className={`${className} overflow-x-auto p-3 text-sm leading-relaxed`}
            style={{ ...style, backgroundColor: 'transparent', margin: 0 }}
          >
            {tokens.map((line, i) => (
              <div key={i} {...getLineProps({ line })}>
                {line.map((token, key) => (
                  <span key={key} {...getTokenProps({ token })} />
                ))}
              </div>
            ))}
          </pre>
        )}
      </Highlight>
    </div>
  );
}
