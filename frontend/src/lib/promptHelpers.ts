export const PROMPT_WEIGHT_MIN = 0.5;
export const PROMPT_WEIGHT_MAX = 1.8;
export const PROMPT_WEIGHT_STEP = 0.1;

export const PROMPT_HISTORY_STORAGE_KEY = 'forge_prompt_history_v1';
export const PROMPT_HISTORY_MAX_ITEMS = 12;

export const STYLE_OPTICS_CHIPS: readonly string[] = [
  '35mm film',
  'volumetric lighting',
  '85mm f/1.4 bokeh',
  'chiaroscuro',
  'architectural photography',
  'cinematic color grading',
  'editorial studio lighting',
  'macro detail',
];

export interface WildcardTemplate {
  label: string;
  template: string;
}

export const WILDCARD_TEMPLATES: readonly WildcardTemplate[] = [
  {
    label: 'Lighting',
    template: '{golden hour|blue hour|studio rim light|overcast softbox}',
  },
  {
    label: 'Optics',
    template: '{35mm film|85mm portrait|24mm wide angle|macro lens}',
  },
  {
    label: 'Setting',
    template: '{cyberpunk alley|brutalist concrete|misty alpine ridge|minimalist gallery}',
  },
  {
    label: 'Mood',
    template: '{cinematic film grain|editorial lookbook|architectural digest|fine art portrait}',
  },
];

export interface WildcardExpansionResult {
  expanded: string;
  replacements: number;
}

export interface SelectionRange {
  start: number;
  end: number;
}

export interface WeightAdjustmentResult {
  prompt: string;
  selectionStart: number;
  selectionEnd: number;
  changed: boolean;
  weight: number | null;
}

export interface ParsedWeightedToken {
  phrase: string;
  weight: number;
}

export interface PromptHistoryItem {
  id: string;
  prompt: string;
  negative_prompt: string;
  savedAt: number;
}

/**
 * Clamp a prompt attention weight to [0.5, 1.8] rounded to 1 decimal place.
 */
export function clampPromptWeight(value: number): number {
  const rounded = Math.round(value * 10) / 10;
  return Math.min(PROMPT_WEIGHT_MAX, Math.max(PROMPT_WEIGHT_MIN, rounded));
}

function hasBalancedParens(text: string): boolean {
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '(') {
      depth++;
    } else if (ch === ')') {
      depth--;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

/**
 * Parse a `(phrase:weight)` token if balanced and syntactically valid.
 */
export function parseWeightedToken(token: string): ParsedWeightedToken | null {
  const trimmed = token.trim();
  const match = /^\(([\s\S]+):(\d+(?:\.\d+)?)\)$/.exec(trimmed);
  if (!match) return null;

  const phrase = match[1].trim();
  if (!phrase || !hasBalancedParens(phrase)) return null;

  const weight = Number.parseFloat(match[2]);
  if (!Number.isFinite(weight)) return null;

  return { phrase, weight };
}

/**
 * Format a phrase and weight into `(phrase:1.1)` or unwrap at 1.0.
 */
export function formatWeightedToken(phrase: string, weight: number): string {
  const clamped = clampPromptWeight(weight);
  if (Math.abs(clamped - 1.0) < 1e-6) {
    return phrase;
  }
  return `(${phrase}:${clamped.toFixed(1)})`;
}

/**
 * Locate the last non-empty comma-separated phrase in a prompt,
 * respecting parentheses so existing weighted groups stay intact.
 */
export function findLastPhraseRange(prompt: string): SelectionRange | null {
  let end = prompt.length;
  while (end > 0 && /[\s,]/.test(prompt[end - 1])) {
    end--;
  }
  if (end === 0) return null;

  let depth = 0;
  let commaBoundary = 0;
  for (let i = end - 1; i >= 0; i--) {
    const ch = prompt[i];
    if (ch === ')') {
      depth++;
    } else if (ch === '(') {
      if (depth > 0) depth--;
    } else if (ch === ',' && depth === 0) {
      commaBoundary = i + 1;
      break;
    }
  }

  let start = commaBoundary;
  while (start < end && /\s/.test(prompt[start])) {
    start++;
  }

  if (start >= end) return null;
  return { start, end };
}

/**
 * Resolve the effective target range from a textarea selection,
 * expanding to an enclosing `(phrase:weight)` if only the inner phrase is selected,
 * or falling back to the last comma-separated phrase when collapsed/unset.
 */
export function resolveWeightTargetRange(
  prompt: string,
  selectionStart?: number | null,
  selectionEnd?: number | null
): SelectionRange | null {
  if (
    selectionStart != null &&
    selectionEnd != null &&
    selectionEnd > selectionStart
  ) {
    let start = Math.max(0, Math.min(selectionStart, prompt.length));
    let end = Math.max(0, Math.min(selectionEnd, prompt.length));

    while (start < end && /[\s,]/.test(prompt[start])) {
      start++;
    }
    while (end > start && /[\s,]/.test(prompt[end - 1])) {
      end--;
    }

    if (start < end) {
      // If user selected only the inner phrase inside `(phrase:1.1)`, expand to the full token
      if (start > 0 && prompt[start - 1] === '(') {
        const suffixMatch = /^:(\d+(?:\.\d+)?)\)/.exec(prompt.slice(end));
        if (suffixMatch) {
          const candidateStart = start - 1;
          const candidateEnd = end + suffixMatch[0].length;
          if (parseWeightedToken(prompt.slice(candidateStart, candidateEnd))) {
            return { start: candidateStart, end: candidateEnd };
          }
        }
      }
      return { start, end };
    }
  }

  return findLastPhraseRange(prompt);
}

/**
 * Adjust the attention weight of the selected range (or last comma-separated phrase)
 * by `delta` (e.g. +0.1 or -0.1), clamped to [0.5, 1.8].
 */
export function adjustPromptWeight(
  prompt: string,
  delta: number,
  selectionStart?: number | null,
  selectionEnd?: number | null
): WeightAdjustmentResult {
  const range = resolveWeightTargetRange(prompt, selectionStart, selectionEnd);
  if (!range) {
    const fallbackPos = selectionEnd ?? prompt.length;
    return {
      prompt,
      selectionStart: fallbackPos,
      selectionEnd: fallbackPos,
      changed: false,
      weight: null,
    };
  }

  const target = prompt.slice(range.start, range.end);
  const parsed = parseWeightedToken(target);
  const phrase = parsed ? parsed.phrase : target;
  const currentWeight = parsed ? parsed.weight : 1.0;
  const nextWeight = clampPromptWeight(currentWeight + delta);
  const replacement = formatWeightedToken(phrase, nextWeight);

  const nextPrompt =
    prompt.slice(0, range.start) + replacement + prompt.slice(range.end);

  return {
    prompt: nextPrompt,
    selectionStart: range.start,
    selectionEnd: range.start + replacement.length,
    changed: nextPrompt !== prompt,
    weight: nextWeight,
  };
}

/**
 * Split a prompt by top-level commas (outside parentheses).
 */
function splitTopLevelSegments(prompt: string): string[] {
  const segments: string[] = [];
  let depth = 0;
  let segStart = 0;

  for (let i = 0; i < prompt.length; i++) {
    const ch = prompt[i];
    if (ch === '(') {
      depth++;
    } else if (ch === ')') {
      if (depth > 0) depth--;
    } else if (ch === ',' && depth === 0) {
      segments.push(prompt.slice(segStart, i));
      segStart = i + 1;
    }
  }
  segments.push(prompt.slice(segStart));
  return segments;
}

function unwrapSegmentText(segment: string): string {
  const trimmed = segment.trim();
  const parsed = parseWeightedToken(trimmed);
  return (parsed ? parsed.phrase : trimmed).trim().toLowerCase();
}

/**
 * Check whether a style/optics tag already exists in the prompt (plain or weighted).
 */
export function hasPromptTag(prompt: string, tag: string): boolean {
  const normalizedTag = tag.trim().toLowerCase();
  if (!normalizedTag) return false;

  return splitTopLevelSegments(prompt).some(
    (segment) => unwrapSegmentText(segment) === normalizedTag
  );
}

/**
 * Toggle a curated tag in the prompt without introducing duplicates or stray commas.
 */
export function togglePromptTag(prompt: string, tag: string): string {
  const cleanTag = tag.trim();
  if (!cleanTag) return prompt;

  if (hasPromptTag(prompt, cleanTag)) {
    const normalizedTag = cleanTag.toLowerCase();
    const kept = splitTopLevelSegments(prompt)
      .map((s) => s.trim())
      .filter((s) => s.length > 0 && unwrapSegmentText(s) !== normalizedTag);
    return kept.join(', ');
  }

  const trimmedEnd = prompt.trimEnd();
  if (!trimmedEnd) {
    return cleanTag;
  }
  if (trimmedEnd.endsWith(',')) {
    return `${trimmedEnd} ${cleanTag}`;
  }
  return `${trimmedEnd}, ${cleanTag}`;
}

function getSafeStorage(
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null {
  if (storage) return storage;
  if (typeof window !== 'undefined' && window.localStorage) {
    return window.localStorage;
  }
  return null;
}

function persistPromptHistory(
  items: PromptHistoryItem[],
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): void {
  const targetStorage = getSafeStorage(storage);
  if (!targetStorage) return;
  try {
    targetStorage.setItem(
      PROMPT_HISTORY_STORAGE_KEY,
      JSON.stringify(items.slice(0, PROMPT_HISTORY_MAX_ITEMS))
    );
  } catch (err) {
    console.warn('Failed to persist prompt history:', err);
  }
}

/**
 * Load saved prompt history entries from localStorage (`forge_prompt_history_v1`).
 */
export function loadPromptHistory(
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): PromptHistoryItem[] {
  const targetStorage = getSafeStorage(storage);
  if (!targetStorage) return [];

  try {
    const raw = targetStorage.getItem(PROMPT_HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    return parsed
      .filter((item): item is PromptHistoryItem => {
        if (!item || typeof item !== 'object') return false;
        const candidate = item as Record<string, unknown>;
        return (
          typeof candidate.id === 'string' &&
          typeof candidate.prompt === 'string' &&
          candidate.prompt.trim().length > 0 &&
          typeof candidate.negative_prompt === 'string' &&
          typeof candidate.savedAt === 'number'
        );
      })
      .slice(0, PROMPT_HISTORY_MAX_ITEMS);
  } catch (err) {
    console.warn('Failed to load prompt history:', err);
    return [];
  }
}

/**
 * Insert or promote a unique (positive + negative) prompt snapshot to the top of history,
 * capped at 12 entries and persisted in localStorage.
 */
export function savePromptHistoryEntry(
  current: PromptHistoryItem[],
  prompt: string,
  negativePrompt: string,
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): PromptHistoryItem[] {
  const trimmedPrompt = prompt.trim();
  const trimmedNegative = negativePrompt.trim();
  if (!trimmedPrompt) return current;

  const deduped = current.filter(
    (item) =>
      !(
        item.prompt.trim() === trimmedPrompt &&
        item.negative_prompt.trim() === trimmedNegative
      )
  );

  const nextEntry: PromptHistoryItem = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    prompt: trimmedPrompt,
    negative_prompt: trimmedNegative,
    savedAt: Date.now(),
  };

  const next = [nextEntry, ...deduped].slice(0, PROMPT_HISTORY_MAX_ITEMS);
  persistPromptHistory(next, storage);
  return next;
}

/**
 * Delete a single saved prompt entry by id and update localStorage.
 */
export function deletePromptHistoryEntry(
  current: PromptHistoryItem[],
  id: string,
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): PromptHistoryItem[] {
  const next = current.filter((item) => item.id !== id);
  persistPromptHistory(next, storage);
  return next;
}

/**
 * Clear all saved prompt history entries from localStorage.
 */
export function clearPromptHistory(
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
): PromptHistoryItem[] {
  const targetStorage = getSafeStorage(storage);
  if (targetStorage) {
    try {
      targetStorage.removeItem(PROMPT_HISTORY_STORAGE_KEY);
    } catch (err) {
      console.warn('Failed to clear prompt history:', err);
    }
  }
  return [];
}

/**
 * Format a timestamp into a compact relative age label for the history popover.
 */
export function formatRelativeTimestamp(
  timestamp: number,
  now: number = Date.now()
): string {
  const diffSeconds = Math.max(0, Math.floor((now - timestamp) / 1000));
  if (diffSeconds < 60) return 'just now';
  const diffMinutes = Math.floor(diffSeconds / 60);
  if (diffMinutes < 60) return `${diffMinutes}m ago`;
  const diffHours = Math.floor(diffMinutes / 60);
  if (diffHours < 24) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  return `${diffDays}d ago`;
}

const WILDCARD_GROUP_RE = /\{([^{}]+)\}/g;

function parseWildcardOptions(inner: string): string[] | null {
  if (!inner.includes('|')) return null;
  const options = inner
    .split('|')
    .map((opt) => opt.trim())
    .filter((opt) => opt.length > 0);
  return options.length >= 2 ? options : null;
}

/**
 * Count the number of valid `{option1|option2|...}` wildcard groups in a prompt.
 */
export function countPromptWildcards(text: string): number {
  let count = 0;
  for (const match of text.matchAll(WILDCARD_GROUP_RE)) {
    if (parseWildcardOptions(match[1])) {
      count++;
    }
  }
  return count;
}

/**
 * Detect whether a prompt contains at least one `{option1|option2|...}` wildcard group
 * with at least two `|`-separated choices.
 */
export function hasPromptWildcards(text: string): boolean {
  return countPromptWildcards(text) > 0;
}

/**
 * Replace each `{option1|option2|...}` wildcard group with a randomly selected
 * trimmed option, returning the expanded prompt and replacement count.
 */
export function expandPromptWildcards(
  text: string,
  rng: () => number = Math.random
): WildcardExpansionResult {
  let replacements = 0;
  const expanded = text.replace(WILDCARD_GROUP_RE, (fullMatch, inner: string) => {
    const options = parseWildcardOptions(inner);
    if (!options) {
      return fullMatch;
    }
    const raw = rng();
    const safeUnit = Number.isFinite(raw)
      ? Math.min(0.999999999999, Math.max(0, raw))
      : 0;
    const index = Math.floor(safeUnit * options.length);
    replacements++;
    return options[index];
  });

  return { expanded, replacements };
}
