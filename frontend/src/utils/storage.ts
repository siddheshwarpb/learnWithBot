export const STORAGE_KEYS = {
  messages: 'learnwithbot_chat_history_v1',
  darkMode: 'learnwithbot_dark_mode',
  logUnanswered: 'learnwithbot_log_unanswered',
  allowLlm: 'learnwithbot_allow_llm',
} as const;

const LEGACY_KEYS: Record<string, string> = {
  [STORAGE_KEYS.messages]: 'pypal_chat_history_v1',
  [STORAGE_KEYS.darkMode]: 'pypal_dark_mode',
  [STORAGE_KEYS.logUnanswered]: 'pypal_log_unanswered',
};

/**
 * Read a persisted value from localStorage, migrating legacy `pypal_*` keys once if present.
 */
export function readMigratedStorage(key: string): string | null {
  try {
    const current = localStorage.getItem(key);
    if (current !== null) {
      return current;
    }
    const legacyKey = LEGACY_KEYS[key];
    if (legacyKey) {
      const legacyVal = localStorage.getItem(legacyKey);
      if (legacyVal !== null) {
        localStorage.setItem(key, legacyVal);
        localStorage.removeItem(legacyKey);
        return legacyVal;
      }
    }
  } catch {
    // Ignore storage access errors
  }
  return null;
}
