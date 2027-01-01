import React, { useEffect, useRef, useState } from 'react';
import {
  Aperture,
  BookmarkPlus,
  Check,
  ChevronDown,
  ChevronRight,
  Dices,
  EyeOff,
  History,
  Minus,
  Plus,
  Sparkles,
  Tag,
  Trash2,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';
import {
  PROMPT_HISTORY_MAX_ITEMS,
  PROMPT_WEIGHT_STEP,
  PromptHistoryItem,
  STYLE_OPTICS_CHIPS,
  SelectionRange,
  WILDCARD_TEMPLATES,
  adjustPromptWeight,
  clearPromptHistory,
  countPromptWildcards,
  deletePromptHistoryEntry,
  expandPromptWildcards,
  formatRelativeTimestamp,
  hasPromptTag,
  hasPromptWildcards,
  loadPromptHistory,
  savePromptHistoryEntry,
  togglePromptTag,
} from '../lib/promptHelpers';

export const PromptComposer: React.FC = () => {
  const {
    prompt,
    setPrompt,
    negative_prompt,
    setNegativePrompt,
    setCopilotOpen,
    loras,
    loraVault,
  } = useStudioStore();

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const selectionRef = useRef<SelectionRange | null>(null);
  const lastWeightPromptRef = useRef<string | null>(null);
  const historyContainerRef = useRef<HTMLDivElement | null>(null);
  const snapshotTimerRef = useRef<number | null>(null);

  const [styleOpticsOpen, setStyleOpticsOpen] = useState(true);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyItems, setHistoryItems] = useState<PromptHistoryItem[]>(() =>
    loadPromptHistory()
  );
  const [snapshotSaved, setSnapshotSaved] = useState(false);

  const negativePresets = [
    {
      label: 'Standard Baseline',
      text: 'blurry, low quality, distorted, deformed, watermark, oversaturated',
    },
    {
      label: 'Photorealism',
      text: 'cgi, 3d render, plastic skin, cartoon, anime, illustration, oversaturated, blurry, bad anatomy',
    },
    {
      label: 'Illustration / Anime',
      text: 'photorealistic, real photo, 3d, noisy, grainy, distorted hands, bad eyes',
    },
  ];

  const promptLimit = 4000;
  const isPromptTooLong = prompt.length > promptLimit;

  // Clear stale selection if prompt was replaced externally (preset, clear, history restore)
  useEffect(() => {
    if (
      prompt !== lastWeightPromptRef.current &&
      document.activeElement !== textareaRef.current
    ) {
      selectionRef.current = null;
    }
    lastWeightPromptRef.current = null;
  }, [prompt]);

  // Close History popover on outside click or Escape key
  useEffect(() => {
    if (!historyOpen) return;

    const handleMouseDown = (e: MouseEvent) => {
      if (
        historyContainerRef.current &&
        !historyContainerRef.current.contains(e.target as Node)
      ) {
        setHistoryOpen(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setHistoryOpen(false);
      }
    };

    document.addEventListener('mousedown', handleMouseDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleMouseDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [historyOpen]);

  useEffect(() => {
    return () => {
      if (snapshotTimerRef.current !== null) {
        window.clearTimeout(snapshotTimerRef.current);
      }
    };
  }, []);

  const syncSelectionFromElement = (el: HTMLTextAreaElement) => {
    selectionRef.current = {
      start: el.selectionStart ?? 0,
      end: el.selectionEnd ?? 0,
    };
  };

  const handleAdjustWeight = (delta: number) => {
    const activeEl = textareaRef.current;
    const isFocused = activeEl && document.activeElement === activeEl;
    const currentSelection = isFocused
      ? {
          start: activeEl.selectionStart ?? 0,
          end: activeEl.selectionEnd ?? 0,
        }
      : selectionRef.current;

    const result = adjustPromptWeight(
      prompt,
      delta,
      currentSelection?.start,
      currentSelection?.end
    );

    if (!result.changed && result.weight === null) return;

    lastWeightPromptRef.current = result.prompt;
    selectionRef.current = {
      start: result.selectionStart,
      end: result.selectionEnd,
    };

    if (result.changed) {
      setPrompt(result.prompt);
    }

    if (isFocused && activeEl) {
      const { selectionStart, selectionEnd } = result;
      window.requestAnimationFrame(() => {
        if (textareaRef.current) {
          textareaRef.current.setSelectionRange(selectionStart, selectionEnd);
        }
      });
    }
  };

  const handleSaveToHistory = (
    positiveText: string,
    negativeText: string,
    showFeedback = false
  ) => {
    if (!positiveText.trim()) return;
    setHistoryItems((prev) =>
      savePromptHistoryEntry(prev, positiveText, negativeText)
    );
    if (showFeedback) {
      setSnapshotSaved(true);
      if (snapshotTimerRef.current !== null) {
        window.clearTimeout(snapshotTimerRef.current);
      }
      snapshotTimerRef.current = window.setTimeout(() => {
        setSnapshotSaved(false);
      }, 1500);
    }
  };

  const handleRestoreHistory = (item: PromptHistoryItem) => {
    selectionRef.current = null;
    setPrompt(item.prompt);
    setNegativePrompt(item.negative_prompt);
    setHistoryOpen(false);
  };

  const handleDeleteHistory = (
    e: React.MouseEvent<HTMLButtonElement>,
    id: string
  ) => {
    e.stopPropagation();
    setHistoryItems((prev) => deletePromptHistoryEntry(prev, id));
  };

  const handleClearHistory = () => {
    setHistoryItems(clearPromptHistory());
  };

  const activeStyleCount = STYLE_OPTICS_CHIPS.filter((chip) =>
    hasPromptTag(prompt, chip)
  ).length;
  const hasWildcards = hasPromptWildcards(prompt);
  const wildcardSlotCount = hasWildcards ? countPromptWildcards(prompt) : 0;

  const handleRollWildcards = () => {
    if (!hasWildcards) return;
    // Persist the original wildcard template before randomizing in-place
    handleSaveToHistory(prompt, negative_prompt);
    const { expanded, replacements } = expandPromptWildcards(prompt);
    if (replacements > 0) {
      selectionRef.current = null;
      setPrompt(expanded);
    }
  };

  const handleInsertWildcardTemplate = (template: string) => {
    selectionRef.current = null;
    if (hasPromptTag(prompt, template) || !prompt.includes(template)) {
      setPrompt(togglePromptTag(prompt, template));
      return;
    }
    const cleaned = prompt
      .replace(template, '')
      .replace(/\s*,\s*,+/g, ', ')
      .replace(/^[\s,]+|[\s,]+$/g, '')
      .replace(/\s{2,}/g, ' ');
    setPrompt(cleaned);
  };

  return (
    <div className="space-y-4">
      {/* Positive Prompt */}
      <div className="space-y-1.5">
        <div
          ref={historyContainerRef}
          className="relative flex flex-wrap items-center justify-between gap-2"
        >
          <div className="flex items-center gap-2">
            <label className="text-xs font-semibold uppercase tracking-wider text-text-muted flex items-center gap-1.5">
              Prompt
            </label>
            <div
              className="inline-flex items-center rounded-md border border-border-subtle bg-surface-elevated overflow-hidden"
              role="group"
              aria-label="Prompt attention weight controls"
            >
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleAdjustWeight(-PROMPT_WEIGHT_STEP)}
                disabled={!prompt.trim()}
                title="Decrease selected or last phrase weight (-0.1, min 0.5)"
                aria-label="Decrease prompt phrase weight"
                className="inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] font-mono text-text-muted hover:text-text-primary hover:bg-surface-hover disabled:opacity-40 disabled:cursor-not-allowed transition-colors border-r border-border-subtle focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
              >
                <Minus className="w-2.5 h-2.5" />
                Weight
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleAdjustWeight(PROMPT_WEIGHT_STEP)}
                disabled={!prompt.trim()}
                title="Increase selected or last phrase weight (+0.1, max 1.8)"
                aria-label="Increase prompt phrase weight"
                className="inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] font-mono text-text-muted hover:text-accent hover:bg-surface-hover disabled:opacity-40 disabled:cursor-not-allowed transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
              >
                <Plus className="w-2.5 h-2.5" />
                Weight
              </button>
            </div>
          </div>

          <div className="flex items-center flex-wrap gap-1.5">
            <span
              className={`text-[10px] font-mono ${
                isPromptTooLong ? 'text-status-error font-bold' : 'text-text-dim'
              }`}
            >
              {prompt.length} / {promptLimit}
            </span>

            {hasWildcards && (
              <div className="inline-flex items-center gap-1">
                <span
                  title={`${wildcardSlotCount} wildcard ${
                    wildcardSlotCount === 1 ? 'slot' : 'slots'
                  } detected`}
                  aria-label={`${wildcardSlotCount} wildcard ${
                    wildcardSlotCount === 1 ? 'slot' : 'slots'
                  } detected`}
                  className="text-[10px] font-mono px-1.5 py-0.5 rounded-md bg-accent/10 border border-accent/30 text-accent"
                >
                  {wildcardSlotCount} {wildcardSlotCount === 1 ? 'slot' : 'slots'}
                </span>
                <button
                  type="button"
                  onClick={handleRollWildcards}
                  title="Save template to history and roll random options for all wildcard slots"
                  aria-label="Roll wildcards in prompt"
                  className="text-[10px] font-mono px-1.5 py-0.5 rounded-md border bg-accent/15 border-accent/40 text-accent hover:bg-accent/25 hover:border-accent/60 inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
                >
                  <Dices className="w-2.5 h-2.5" />
                  Roll Wildcards
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => handleSaveToHistory(prompt, negative_prompt, true)}
              disabled={!prompt.trim()}
              title="Save prompt snapshot to local history"
              aria-label="Save prompt snapshot"
              className={`text-[10px] font-mono px-1.5 py-0.5 rounded-md border inline-flex items-center gap-1 transition-colors disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
                snapshotSaved
                  ? 'bg-status-success/15 border-status-success/40 text-status-success'
                  : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary hover:border-border-strong'
              }`}
            >
              {snapshotSaved ? (
                <>
                  <Check className="w-2.5 h-2.5" />
                  Saved
                </>
              ) : (
                <>
                  <BookmarkPlus className="w-2.5 h-2.5" />
                  Snapshot
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setHistoryOpen((prev) => !prev)}
              aria-expanded={historyOpen}
              aria-haspopup="dialog"
              aria-label="Open local prompt history"
              className={`text-[10px] font-mono px-1.5 py-0.5 rounded-md border inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
                historyOpen
                  ? 'bg-accent/15 border-accent/40 text-accent'
                  : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary hover:border-border-strong'
              }`}
            >
              <History className="w-2.5 h-2.5" />
              History
              {historyItems.length > 0 && (
                <span className="text-[9px] px-1 rounded bg-surface border border-border-subtle text-text-dim">
                  {historyItems.length}
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={() => setCopilotOpen(true)}
              className="text-xs text-accent hover:underline flex items-center gap-1 font-medium"
            >
              <Sparkles className="w-3 h-3" />
              Copilot Suggest
            </button>

            {prompt && (
              <button
                type="button"
                onClick={() => {
                  selectionRef.current = null;
                  setPrompt('');
                }}
                className="text-xs text-text-dim hover:text-status-error transition-colors p-1 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                title="Clear prompt"
                aria-label="Clear positive prompt text"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            )}
          </div>

          {/* Local Prompt History Popover */}
          {historyOpen && (
            <div
              role="dialog"
              aria-label="Local prompt history"
              className="absolute right-0 top-full mt-1.5 z-40 w-80 max-w-[calc(100vw-3rem)] rounded-xl bg-surface border border-border-strong shadow-2xl overflow-hidden"
            >
              <div className="flex items-center justify-between px-3 py-2 bg-surface-elevated border-b border-border-subtle">
                <div className="flex items-center gap-1.5">
                  <History className="w-3.5 h-3.5 text-accent" />
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-text-primary">
                    Prompt History
                  </span>
                  <span className="text-[10px] font-mono text-text-dim">
                    {historyItems.length}/{PROMPT_HISTORY_MAX_ITEMS}
                  </span>
                </div>
                {historyItems.length > 0 && (
                  <button
                    type="button"
                    onClick={handleClearHistory}
                    className="text-[10px] font-mono text-text-dim hover:text-status-error transition-colors"
                  >
                    Clear all
                  </button>
                )}
              </div>

              {historyItems.length === 0 ? (
                <div className="px-3 py-5 text-center text-xs text-text-dim">
                  No saved prompts yet. Edit a prompt and blur the field or click
                  Snapshot.
                </div>
              ) : (
                <ul className="max-h-72 overflow-y-auto divide-y divide-border-subtle">
                  {historyItems.map((item) => (
                    <li
                      key={item.id}
                      className="flex items-start gap-2 px-3 py-2 hover:bg-surface-hover transition-colors"
                    >
                      <button
                        type="button"
                        onClick={() => handleRestoreHistory(item)}
                        className="flex-1 min-w-0 text-left space-y-1 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent rounded"
                      >
                        <p className="text-xs text-text-primary line-clamp-2 leading-snug">
                          {item.prompt}
                        </p>
                        {item.negative_prompt && (
                          <p className="text-[10px] font-mono text-text-dim truncate">
                            Neg: {item.negative_prompt}
                          </p>
                        )}
                        <span className="block text-[10px] font-mono text-text-dim">
                          {formatRelativeTimestamp(item.savedAt)}
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={(e) => handleDeleteHistory(e, item.id)}
                        title="Delete saved prompt"
                        aria-label="Delete saved prompt"
                        className="p-1 rounded text-text-dim hover:text-status-error hover:bg-surface-elevated transition-colors shrink-0 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        <textarea
          ref={textareaRef}
          value={prompt}
          onChange={(e) => {
            syncSelectionFromElement(e.currentTarget);
            setPrompt(e.target.value);
          }}
          onSelect={(e) => syncSelectionFromElement(e.currentTarget)}
          onClick={(e) => syncSelectionFromElement(e.currentTarget)}
          onKeyUp={(e) => syncSelectionFromElement(e.currentTarget)}
          onBlur={() => handleSaveToHistory(prompt, negative_prompt)}
          placeholder="Describe your subject, lighting, optics, and aesthetic composition..."
          rows={4}
          maxLength={4500}
          className={`w-full bg-surface-elevated text-text-primary text-sm rounded-xl p-3.5 border transition-all resize-none placeholder:text-text-dim focus:outline-none focus:ring-1 ${
            isPromptTooLong
              ? 'border-status-error focus:border-status-error focus:ring-status-error'
              : 'border-border-subtle focus:border-accent focus:ring-accent'
          }`}
        />

        {/* Collapsible Style & Optics Quick-Chips */}
        <div className="rounded-lg border border-border-subtle bg-surface/60">
          <button
            type="button"
            onClick={() => setStyleOpticsOpen((prev) => !prev)}
            aria-expanded={styleOpticsOpen}
            className="w-full flex items-center justify-between px-2.5 py-1.5 text-left hover:bg-surface-elevated/60 transition-colors rounded-lg focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent"
          >
            <span className="text-[10px] font-mono uppercase tracking-wider text-text-muted flex items-center gap-1.5">
              <Aperture className="w-3 h-3 text-accent" />
              Style &amp; Optics
              {activeStyleCount > 0 && (
                <span className="px-1.5 py-0.2 rounded bg-accent/15 border border-accent/30 text-accent font-medium">
                  {activeStyleCount} active
                </span>
              )}
            </span>
            {styleOpticsOpen ? (
              <ChevronDown className="w-3.5 h-3.5 text-text-dim" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 text-text-dim" />
            )}
          </button>

          {styleOpticsOpen && (
            <div className="px-2.5 pb-2 pt-0.5 space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {STYLE_OPTICS_CHIPS.map((chip) => {
                  const isActive = hasPromptTag(prompt, chip);
                  return (
                    <button
                      key={chip}
                      type="button"
                      onClick={() => setPrompt(togglePromptTag(prompt, chip))}
                      aria-pressed={isActive}
                      aria-label={`${isActive ? 'Remove' : 'Add'} ${chip}`}
                      className={`text-[10px] px-2 py-0.5 rounded-md border font-mono inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
                        isActive
                          ? 'bg-accent/20 border-accent/40 text-accent font-medium hover:bg-accent/25'
                          : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary hover:border-border-strong'
                      }`}
                    >
                      {isActive ? (
                        <Check className="w-2.5 h-2.5" />
                      ) : (
                        <span>+</span>
                      )}
                      {chip}
                    </button>
                  );
                })}
              </div>

              {/* Wildcard Slots Row */}
              <div className="pt-1.5 border-t border-border-subtle/70 flex items-center flex-wrap gap-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-text-dim flex items-center gap-1 mr-0.5">
                  <Dices className="w-2.5 h-2.5 text-accent" />
                  Wildcard Slots:
                </span>
                {WILDCARD_TEMPLATES.map((item) => {
                  const isInserted =
                    hasPromptTag(prompt, item.template) ||
                    prompt.includes(item.template);
                  return (
                    <button
                      key={item.label}
                      type="button"
                      onClick={() => handleInsertWildcardTemplate(item.template)}
                      aria-pressed={isInserted}
                      title={`${isInserted ? 'Remove' : 'Insert'} ${item.template}`}
                      aria-label={`${isInserted ? 'Remove' : 'Insert'} ${item.label} wildcard slot`}
                      className={`text-[10px] px-2 py-0.5 rounded-md border font-mono inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
                        isInserted
                          ? 'bg-accent/20 border-accent/40 text-accent font-medium hover:bg-accent/25'
                          : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary hover:border-border-strong'
                      }`}
                    >
                      {isInserted ? (
                        <Check className="w-2.5 h-2.5" />
                      ) : (
                        <span>+</span>
                      )}
                      {`{${item.label}}`}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* LoRA Trigger Words Insertion Chips */}
        {loras.length > 0 && (() => {
          const triggers = loras.flatMap((l) => {
            const v = loraVault.find((item) => item.filename === l.name || item.name === l.name);
            return v?.trigger_words || [];
          }).filter((tw, idx, arr) => arr.indexOf(tw) === idx && tw.trim() !== '');

          if (triggers.length === 0) return null;

          return (
            <div className="flex items-center gap-1.5 flex-wrap pt-1">
              <span className="text-[10px] uppercase font-mono text-text-dim flex items-center gap-1 shrink-0">
                <Tag className="w-3 h-3 text-accent" />
                LoRA Triggers:
              </span>
              {triggers.map((tw) => {
                const inPrompt = prompt.toLowerCase().includes(tw.toLowerCase());
                return (
                  <button
                    key={tw}
                    type="button"
                    onClick={() => {
                      if (!inPrompt) {
                        setPrompt(prompt ? `${prompt.trim()}, ${tw}` : tw);
                      }
                    }}
                    disabled={inPrompt}
                    aria-label={`Insert ${tw} into prompt`}
                    className={`text-[10px] px-2 py-0.5 rounded-md border font-mono transition-colors ${
                      inPrompt
                        ? 'bg-surface border-border-subtle text-text-dim opacity-60 cursor-default'
                        : 'bg-accent/15 border-accent/30 text-accent font-medium hover:bg-accent/25 hover:border-accent/50 cursor-pointer'
                    }`}
                  >
                    {inPrompt ? `✓ ${tw}` : `+ ${tw}`}
                  </button>
                );
              })}
            </div>
          );
        })()}
      </div>

      {/* Negative Prompt */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <label className="text-xs font-semibold uppercase tracking-wider text-text-muted flex items-center gap-1.5">
            <EyeOff className="w-3.5 h-3.5 text-text-dim" />
            Negative Prompt
          </label>
          <div className="flex items-center space-x-2">
            <span className="text-[10px] font-mono text-text-dim">
              {negative_prompt.length} / {promptLimit}
            </span>
            {negative_prompt && (
              <button
                type="button"
                onClick={() => setNegativePrompt('')}
                className="text-xs text-text-dim hover:text-status-error transition-colors p-1 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                title="Clear negative prompt"
                aria-label="Clear negative prompt text"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>

        <textarea
          value={negative_prompt}
          onChange={(e) => setNegativePrompt(e.target.value)}
          placeholder="Unwanted artifacts (e.g. blurry, distorted, bad hands, oversaturated)..."
          rows={2}
          maxLength={4500}
          className="w-full bg-surface-elevated text-text-primary text-sm rounded-xl p-3 border border-border-subtle focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent transition-all resize-none placeholder:text-text-dim"
        />

        {/* Contradiction Warning (e.g. Asking for photo but negative prompt excludes photo) */}
        {(() => {
          const isPhotoPrompt = /\b(photo|photograph|photorealistic|dslr|portrait|camera|kodak|hyper-realistic)\b/i.test(prompt);
          const hasPhotoNegative = /\b(photo|photorealistic|real photo)\b/i.test(negative_prompt);
          if (isPhotoPrompt && hasPhotoNegative) {
            return (
              <div className="p-2 rounded-lg bg-status-warning/15 border border-status-warning/30 text-status-warning text-xs flex items-center justify-between gap-2">
                <span className="truncate">
                  ⚠️ Negative prompt bans "real photo / photorealistic", removing photographic textures.
                </span>
                <button
                  type="button"
                  onClick={() => setNegativePrompt(negativePresets[1].text)}
                  className="px-2 py-0.5 rounded bg-status-warning/20 hover:bg-status-warning/30 text-status-warning font-semibold text-[11px] whitespace-nowrap transition-colors border border-status-warning/40 shrink-0"
                >
                  Fix for Photorealism
                </button>
              </div>
            );
          }
          return null;
        })()}

        {/* Quick Negative Presets */}
        <div className="flex items-center gap-1.5 pt-1 overflow-x-auto pb-1">
          <span className="text-[10px] uppercase font-mono text-text-dim shrink-0 flex items-center gap-1">
            <Tag className="w-3 h-3" />
            Presets:
          </span>
          {negativePresets.map((preset) => {
            const isSelected = negative_prompt === preset.text;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => setNegativePrompt(preset.text)}
                aria-label={`Apply ${preset.label} negative prompt preset`}
                className={`text-[10px] px-2 py-0.5 rounded-md border shrink-0 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  isSelected
                    ? 'bg-accent/20 border-accent/40 text-accent font-medium'
                    : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary hover:border-border-strong'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
