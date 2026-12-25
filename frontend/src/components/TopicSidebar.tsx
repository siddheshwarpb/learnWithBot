import { useMemo, useState } from 'react';
import { Search, X, BookMarked } from 'lucide-react';
import type { TopicSummary } from '../api/client';

interface TopicSidebarProps {
  topics: TopicSummary[];
  loading: boolean;
  isOpen: boolean;
  onClose: () => void;
  onSelectTopic: (topic: TopicSummary) => void;
}

export function TopicSidebar({
  topics,
  loading,
  isOpen,
  onClose,
  onSelectTopic,
}: TopicSidebarProps) {
  const [search, setSearch] = useState('');
  const [levelFilter, setLevelFilter] = useState<string>('all');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return topics.filter((t) => {
      if (levelFilter !== 'all' && t.level !== levelFilter) return false;
      if (!q) return true;
      return (
        t.topic.toLowerCase().includes(q) ||
        t.question.toLowerCase().includes(q) ||
        t.level.toLowerCase().includes(q)
      );
    });
  }, [topics, search, levelFilter]);

  const grouped = useMemo(() => {
    const map = new Map<string, TopicSummary[]>();
    for (const item of filtered) {
      const list = map.get(item.topic) ?? [];
      list.push(item);
      map.set(item.topic, list);
    }
    return Array.from(map.entries());
  }, [filtered]);

  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside
        aria-label="Topic browser"
        className={`fixed inset-y-0 left-0 z-40 flex w-80 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-transform duration-200 lg:static lg:z-0 lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
          <div className="flex items-center gap-2">
            <BookMarked className="h-4 w-4 text-[var(--accent-blue)]" />
            <h2 className="text-sm font-semibold">Knowledge Base</h2>
            <span className="rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 text-xs text-[var(--text-secondary)]">
              {topics.length}
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close topic browser"
            className="rounded-md p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-2 border-b border-[var(--border-subtle)] p-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-[var(--text-secondary)]" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Python topics..."
              aria-label="Search Python topics"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-page)] py-1.5 pl-8 pr-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:border-[var(--accent-blue)] focus:outline-none"
            />
          </div>
          <div className="flex gap-1" role="group" aria-label="Filter by level">
            {(['all', 'beginner', 'intermediate', 'advanced'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setLevelFilter(lvl)}
                className={`flex-1 rounded-md px-1.5 py-1 text-[11px] font-medium capitalize transition ${
                  levelFilter === lvl
                    ? 'bg-[var(--accent-blue)] text-white'
                    : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {lvl}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-3">
          {loading ? (
            <p className="py-6 text-center text-xs text-[var(--text-secondary)]">
              Loading topics...
            </p>
          ) : grouped.length === 0 ? (
            <p className="py-6 text-center text-xs text-[var(--text-secondary)]">
              No matching topics found.
            </p>
          ) : (
            <div className="space-y-4">
              {grouped.map(([groupName, items]) => (
                <div key={groupName}>
                  <h3 className="mb-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                    {groupName}
                  </h3>
                  <ul className="space-y-1">
                    {items.map((item) => (
                      <li key={item.id}>
                        <button
                          type="button"
                          onClick={() => {
                            onSelectTopic(item);
                            onClose();
                          }}
                          className="w-full rounded-lg px-2.5 py-2 text-left text-xs leading-snug text-[var(--text-primary)] transition hover:bg-[var(--bg-subtle)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-blue)]"
                        >
                          {item.question}
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
