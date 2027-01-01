import React, { useEffect, useState } from 'react';
import {
  RotateCcw,
  ArrowRightCircle,
  Download,
  Calendar,
  Layers,
  Sparkles,
  Search,
  X,
  Trash2,
  Copy,
  Check,
  Clock,
  Sliders,
  ExternalLink,
  FileJson,
  AlertTriangle,
  RefreshCw,
  Ban,
  Paintbrush,
  Target,
  Bookmark,
  BarChart3,
  ChevronDown,
  ChevronUp,
  Columns2,
  ArrowLeftRight,
  Star,
  CheckSquare,
  Archive,
  Maximize2,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';
import { GenerationResponse } from '../types';

interface UpscaleResult {
  generation_id: string;
  image_url: string;
  filename: string;
  original_width: number;
  original_height: number;
  width: number;
  height: number;
  scale_factor: number;
  method: string;
  file_size_kb: number;
}

interface AnalyticsSummary {
  total_generations: number;
  completed_count: number;
  failed_count: number;
  success_rate_pct: number;
  avg_duration_ms: number;
  top_model: string | null;
  top_sampler: string | null;
  mode_breakdown: {
    txt2img: number;
    img2img: number;
    inpaint: number;
    controlnet: number;
  };
  avg_steps: number;
}

export const GalleryView: React.FC = () => {
  const { reuseSettings, sendToImg2Img, sendToInpaint, sendToControlNet, setActiveNav } = useStudioStore();
  const [generations, setGenerations] = useState<GenerationResponse[]>([]);
  const [selected, setSelected] = useState<GenerationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [modeFilter, setModeFilter] = useState<'all' | 'txt2img' | 'img2img' | 'inpaint' | 'controlnet'>('all');
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedNegative, setCopiedNegative] = useState(false);
  const [copyPresetOpen, setCopyPresetOpen] = useState(false);
  const [copyPresetName, setCopyPresetName] = useState('');
  const [copyPresetSuccess, setCopyPresetSuccess] = useState(false);

  // Studio Analytics Summary state
  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null);
  const [analyticsLoading, setAnalyticsLoading] = useState(true);
  const [analyticsExpanded, setAnalyticsExpanded] = useState(true);

  // Side-by-Side Comparison state
  const [compareMode, setCompareMode] = useState(false);
  const [compareItems, setCompareItems] = useState<GenerationResponse[]>([]);
  const [comparePanelOpen, setComparePanelOpen] = useState(false);
  const [diffsOnly, setDiffsOnly] = useState(false);

  // Multi-Select & Batch ZIP Export state
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [exportingZip, setExportingZip] = useState(false);
  const [zipExportError, setZipExportError] = useState<string | null>(null);

  // Inspector 1-Click Upscale 2x state
  const [upscalingId, setUpscalingId] = useState<string | null>(null);
  const [upscaleResult, setUpscaleResult] = useState<UpscaleResult | null>(null);
  const [upscaleError, setUpscaleError] = useState<string | null>(null);

  useEffect(() => {
    fetchGenerations();
  }, [searchQuery, modeFilter, favoritesOnly]);

  useEffect(() => {
    fetchAnalytics();
  }, []);

  useEffect(() => {
    setUpscaleError(null);
  }, [selected?.id]);

  const fetchAnalytics = async () => {
    setAnalyticsLoading(true);
    try {
      const res = await fetch('/api/analytics/summary');
      if (res.ok) {
        const data: AnalyticsSummary = await res.json();
        setAnalytics(data);
      } else {
        setAnalytics(null);
      }
    } catch {
      setAnalytics(null);
    } finally {
      setAnalyticsLoading(false);
    }
  };

  const handleRefreshAll = () => {
    fetchGenerations();
    fetchAnalytics();
  };

  const fetchGenerations = async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ limit: '60' });
      if (searchQuery.trim()) params.append('search', searchQuery.trim());
      if (modeFilter !== 'all') params.append('mode', modeFilter);
      if (favoritesOnly) params.append('favorites_only', 'true');

      const res = await fetch(`/api/generations?${params.toString()}`);
      if (res.ok) {
        const data: GenerationResponse[] = await res.json();
        setGenerations(data);
        setSelectedIds((prev) => prev.filter((id) => data.some((d) => d.id === id)));
        if (data.length > 0 && (!selected || !data.some((d) => d.id === selected.id))) {
          setSelected(data[0]);
        } else if (data.length === 0) {
          setSelected(null);
        }
      }
    } catch (err) {
      console.error('Failed to fetch gallery items:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = (gen: GenerationResponse) => {
    if (!gen.image_url) return;
    const a = document.createElement('a');
    a.href = gen.image_url;
    a.download = `forge_${gen.id.slice(0, 8)}_${gen.seed ?? 'rnd'}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleDownloadMetadata = (gen: GenerationResponse) => {
    const metadata = {
      prompt: gen.prompt,
      negative_prompt: gen.negative_prompt,
      checkpoint: gen.model,
      loras: gen.loras,
      width: gen.width,
      height: gen.height,
      steps: gen.steps,
      cfg_scale: gen.cfg_scale,
      sampler: gen.sampler,
      seed: gen.seed,
      denoise: gen.denoise,
      source_mode: gen.mode,
      mask_image_path: gen.mask_image_path,
      controlnet_type: gen.controlnet_type,
      controlnet_model: gen.controlnet_model,
      controlnet_strength: gen.controlnet_strength,
      controlnet_start_percent: gen.controlnet_start_percent,
      controlnet_end_percent: gen.controlnet_end_percent,
      controlnet_preprocessor: gen.controlnet_preprocessor,
      duration_ms: gen.duration_ms,
      timestamp: gen.created_at,
      completed_at: gen.completed_at,
      comfy_prompt_id: gen.comfy_prompt_id,
    };
    const blob = new Blob([JSON.stringify(metadata, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `forge_${gen.id.slice(0, 8)}_metadata.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleDelete = async (gen: GenerationResponse) => {
    if (!confirm('Are you sure you want to delete this generation from your local history?')) {
      return;
    }
    try {
      const res = await fetch(`/api/generations/${gen.id}`, { method: 'DELETE' });
      if (res.ok) {
        setGenerations((prev) => prev.filter((g) => g.id !== gen.id));
        setSelectedIds((prev) => prev.filter((id) => id !== gen.id));
        setCompareItems((prev) => {
          const next = prev.filter((item) => item.id !== gen.id);
          if (next.length < 2) setComparePanelOpen(false);
          return next;
        });
        if (selected?.id === gen.id) {
          const remaining = generations.filter((g) => g.id !== gen.id);
          setSelected(remaining.length > 0 ? remaining[0] : null);
        }
        fetchAnalytics();
      }
    } catch (err) {
      console.error('Failed to delete generation:', err);
    }
  };

  const copyToClipboard = (text: string, type: 'prompt' | 'negative') => {
    navigator.clipboard.writeText(text);
    if (type === 'prompt') {
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 2000);
    } else {
      setCopiedNegative(true);
      setTimeout(() => setCopiedNegative(false), 2000);
    }
  };

  const handleToggleFavorite = async (gen: GenerationResponse) => {
    const previousFavorite = Boolean(gen.is_favorite);
    const nextFavorite = !previousFavorite;

    const applyFavoriteState = (fav: boolean) => {
      setGenerations((prev) =>
        prev.map((item) => (item.id === gen.id ? { ...item, is_favorite: fav } : item))
      );
      setSelected((prev) => (prev && prev.id === gen.id ? { ...prev, is_favorite: fav } : prev));
      setCompareItems((prev) =>
        prev.map((item) => (item.id === gen.id ? { ...item, is_favorite: fav } : item))
      );
    };

    applyFavoriteState(nextFavorite);

    try {
      const res = await fetch(`/api/generations/${gen.id}/favorite`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ is_favorite: nextFavorite }),
      });
      if (res.ok) {
        const data: { id: string; is_favorite: boolean } = await res.json();
        applyFavoriteState(data.is_favorite);
        if (favoritesOnly && !data.is_favorite) {
          setGenerations((prev) => prev.filter((item) => item.id !== gen.id));
        }
      } else {
        applyFavoriteState(previousFavorite);
      }
    } catch (err) {
      console.error('Failed to toggle favorite:', err);
      applyFavoriteState(previousFavorite);
    }
  };

  const toggleCompareMode = () => {
    if (compareMode) {
      setCompareMode(false);
      setCompareItems([]);
      setComparePanelOpen(false);
    } else {
      setSelectMode(false);
      setSelectedIds([]);
      setZipExportError(null);
      setCompareMode(true);
    }
  };

  const toggleSelectMode = () => {
    if (selectMode) {
      setSelectMode(false);
      setSelectedIds([]);
      setZipExportError(null);
    } else {
      setCompareMode(false);
      setCompareItems([]);
      setComparePanelOpen(false);
      setZipExportError(null);
      setSelectMode(true);
    }
  };

  const completedGenerations = generations.filter(
    (g) => g.status === 'completed' && Boolean(g.image_url)
  );

  const handleSelectAll = () => {
    setZipExportError(null);
    setSelectedIds(completedGenerations.slice(0, 50).map((g) => g.id));
  };

  const handleClearSelection = () => {
    setSelectedIds([]);
    setZipExportError(null);
  };

  const handleExportZip = async () => {
    if (selectedIds.length === 0 || exportingZip) return;
    setExportingZip(true);
    setZipExportError(null);
    try {
      const res = await fetch('/api/generations/export-zip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ generation_ids: selectedIds.slice(0, 50) }),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(detail?.detail || `ZIP export failed (${res.status})`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'forge_export.zip';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Failed to export ZIP:', err);
      setZipExportError(err instanceof Error ? err.message : 'Failed to export ZIP archive');
    } finally {
      setExportingZip(false);
    }
  };

  const handleUpscale2x = async (gen: GenerationResponse) => {
    if (gen.status !== 'completed' || !gen.image_url || upscalingId) return;
    setUpscalingId(gen.id);
    setUpscaleError(null);
    try {
      const res = await fetch('/api/postprocess/upscale', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          generation_id: gen.id,
          scale_factor: 2.0,
          method: 'lanczos_sharpen',
        }),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        throw new Error(detail?.detail || `Upscale failed (${res.status})`);
      }
      const data: Omit<UpscaleResult, 'generation_id'> = await res.json();
      setUpscaleResult({
        generation_id: gen.id,
        ...data,
      });
    } catch (err) {
      console.error('Failed to upscale generation:', err);
      setUpscaleError(err instanceof Error ? err.message : 'Failed to upscale image');
    } finally {
      setUpscalingId(null);
    }
  };

  const handleCardClick = (gen: GenerationResponse) => {
    if (selectMode) {
      if (gen.status !== 'completed' || !gen.image_url) {
        return;
      }
      setSelected(gen);
      setSelectedIds((prev) => {
        if (prev.includes(gen.id)) {
          return prev.filter((id) => id !== gen.id);
        }
        if (prev.length >= 50) {
          return prev;
        }
        return [...prev, gen.id];
      });
      return;
    }

    if (!compareMode) {
      setSelected(gen);
      return;
    }

    if (gen.status !== 'completed' || !gen.image_url) {
      return;
    }

    setSelected(gen);
    setCompareItems((prev) => {
      const exists = prev.some((item) => item.id === gen.id);
      if (exists) {
        const next = prev.filter((item) => item.id !== gen.id);
        if (next.length < 2) setComparePanelOpen(false);
        return next;
      }
      if (prev.length < 2) {
        const next = [...prev, gen];
        if (next.length === 2) setComparePanelOpen(true);
        return next;
      }
      const next = [prev[0], gen];
      setComparePanelOpen(true);
      return next;
    });
  };

  const formatLoras = (gen: GenerationResponse) => {
    if (!gen.loras || gen.loras.length === 0) return 'None';
    return gen.loras.map((l) => `${l.name} (${l.strength.toFixed(2)}x)`).join(', ');
  };

  const formatDuration = (ms?: number | null) => {
    if (ms === null || ms === undefined || ms <= 0) return 'N/A';
    return `${(ms / 1000).toFixed(1)}s`;
  };

  const compareItemA = compareItems[0] || null;
  const compareItemB = compareItems[1] || null;
  const comparisonRows =
    compareItemA && compareItemB
      ? [
          {
            label: 'Seed',
            valA: compareItemA.seed !== null && compareItemA.seed !== undefined ? String(compareItemA.seed) : 'Random',
            valB: compareItemB.seed !== null && compareItemB.seed !== undefined ? String(compareItemB.seed) : 'Random',
            differs: (compareItemA.seed ?? null) !== (compareItemB.seed ?? null),
            delta: null as string | null,
          },
          {
            label: 'Steps',
            valA: String(compareItemA.steps),
            valB: String(compareItemB.steps),
            differs: compareItemA.steps !== compareItemB.steps,
            delta:
              compareItemA.steps !== compareItemB.steps
                ? `${compareItemB.steps - compareItemA.steps > 0 ? '+' : ''}${compareItemB.steps - compareItemA.steps}`
                : null,
          },
          {
            label: 'CFG Scale',
            valA: compareItemA.cfg_scale.toFixed(1),
            valB: compareItemB.cfg_scale.toFixed(1),
            differs: Math.abs(compareItemA.cfg_scale - compareItemB.cfg_scale) > 0.001,
            delta:
              Math.abs(compareItemA.cfg_scale - compareItemB.cfg_scale) > 0.001
                ? `${compareItemB.cfg_scale - compareItemA.cfg_scale > 0 ? '+' : ''}${(
                    compareItemB.cfg_scale - compareItemA.cfg_scale
                  ).toFixed(1)}`
                : null,
          },
          {
            label: 'Sampler',
            valA: compareItemA.sampler,
            valB: compareItemB.sampler,
            differs: compareItemA.sampler !== compareItemB.sampler,
            delta: null,
          },
          {
            label: 'Dimensions',
            valA: `${compareItemA.width} × ${compareItemA.height}`,
            valB: `${compareItemB.width} × ${compareItemB.height}`,
            differs: compareItemA.width !== compareItemB.width || compareItemA.height !== compareItemB.height,
            delta: null,
          },
          {
            label: 'LoRAs',
            valA: formatLoras(compareItemA),
            valB: formatLoras(compareItemB),
            differs: formatLoras(compareItemA) !== formatLoras(compareItemB),
            delta: null,
          },
          {
            label: 'Model',
            valA: compareItemA.model,
            valB: compareItemB.model,
            differs: compareItemA.model !== compareItemB.model,
            delta: null,
          },
          {
            label: 'Mode',
            valA: compareItemA.mode.toUpperCase(),
            valB: compareItemB.mode.toUpperCase(),
            differs: compareItemA.mode !== compareItemB.mode,
            delta: null,
          },
        ]
      : [];

  return (
    <div className="flex-1 flex overflow-hidden select-none bg-background">
      {/* 1. Main Gallery Grid Area */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Gallery Toolbar: Title, Search, Compare Toggle, and Mode Filter */}
        <div className="p-6 border-b border-border-subtle bg-surface flex flex-col xl:flex-row xl:items-center justify-between gap-4 shrink-0">
          <div>
            <h2 className="text-lg font-semibold text-text-primary tracking-tight flex items-center gap-2">
              Studio Gallery & History
              <span className="text-[11px] font-mono font-normal px-2 py-0.5 rounded bg-surface-elevated text-accent border border-border-subtle">
                {generations.length} records
              </span>
            </h2>
            <p className="text-xs text-text-muted mt-0.5">
              Reproducible SQLite archives with embedded prompt metadata
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Search Input */}
            <div className="relative w-52 md:w-60">
              <Search className="w-3.5 h-3.5 absolute left-3 top-3 text-text-dim" />
              <input
                type="text"
                placeholder="Filter by prompt keyword..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full bg-surface-elevated text-text-primary text-xs rounded-lg pl-8 pr-7 py-2 border border-border-subtle focus:border-accent focus:outline-none placeholder:text-text-dim"
              />
              {searchQuery && (
                <button
                  onClick={() => setSearchQuery('')}
                  className="absolute right-2.5 top-2.5 text-text-dim hover:text-text-primary"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {/* Mode Filter Selector */}
            <div className="flex items-center bg-surface-elevated p-1 rounded-lg border border-border-subtle text-xs">
              {(['all', 'txt2img', 'img2img', 'inpaint', 'controlnet'] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setModeFilter(m)}
                  className={`px-2 py-1 rounded capitalize font-medium transition-colors ${
                    modeFilter === m
                      ? 'bg-surface text-accent font-semibold shadow-sm'
                      : 'text-text-muted hover:text-text-primary'
                  }`}
                >
                  {m === 'all'
                    ? 'All'
                    : m === 'txt2img'
                    ? 'Txt2Img'
                    : m === 'img2img'
                    ? 'Img2Img'
                    : m === 'inpaint'
                    ? 'Inpaint'
                    : 'ControlNet'}
                </button>
              ))}
            </div>

            {/* Favorites Filter Pill */}
            <button
              type="button"
              onClick={() => setFavoritesOnly((prev) => !prev)}
              aria-pressed={favoritesOnly}
              className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors flex items-center gap-1.5 ${
                favoritesOnly
                  ? 'bg-amber-400/15 border-amber-400/60 text-amber-300 font-semibold'
                  : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary'
              }`}
              title="Filter to starred favorite generations"
            >
              <Star className={`w-3.5 h-3.5 ${favoritesOnly ? 'fill-amber-400 text-amber-400' : ''}`} />
              <span>Favorites</span>
            </button>

            {/* Multi-Select Mode Toggle Button */}
            <button
              type="button"
              onClick={toggleSelectMode}
              aria-pressed={selectMode}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors flex items-center gap-1.5 ${
                selectMode
                  ? 'bg-accent/15 border-accent text-accent font-semibold'
                  : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary'
              }`}
              title="Select multiple completed renders for batch ZIP export"
            >
              <CheckSquare className="w-3.5 h-3.5" />
              <span>{selectMode ? `Select (${selectedIds.length})` : 'Select'}</span>
            </button>

            {/* Compare (Select 2) Toggle Button */}
            <button
              type="button"
              onClick={toggleCompareMode}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors flex items-center gap-1.5 ${
                compareMode
                  ? 'bg-accent/15 border-accent text-accent font-semibold'
                  : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary'
              }`}
              title="Select up to 2 completed renders for side-by-side comparison"
            >
              <Columns2 className="w-3.5 h-3.5" />
              <span>
                {compareMode ? `Compare (${compareItems.length}/2)` : 'Compare (Select 2)'}
              </span>
            </button>

            {compareMode && compareItems.length === 2 && !comparePanelOpen && (
              <button
                type="button"
                onClick={() => setComparePanelOpen(true)}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-accent text-background hover:bg-accent-hover transition-colors shadow-sm"
              >
                Open Side-by-Side
              </button>
            )}

            <button
              type="button"
              onClick={handleRefreshAll}
              className="p-2 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-accent transition-colors"
              title="Refresh gallery and analytics"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading || analyticsLoading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        {/* Multi-Select & Batch ZIP Export Action Bar */}
        {selectMode && (
          <div className="border-b border-border-subtle bg-surface-elevated/80 px-6 py-2.5 shrink-0 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 text-xs">
              <span className="font-mono text-accent font-semibold">
                {selectedIds.length} selected
              </span>
              <span className="text-text-dim text-[11px]">
                Click completed renders to include in ZIP export (max 50)
              </span>
              {zipExportError && (
                <span className="text-[11px] font-mono text-status-error">
                  {zipExportError}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleSelectAll}
                disabled={completedGenerations.length === 0}
                className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface border border-border-subtle text-text-muted hover:text-text-primary disabled:opacity-40 transition-colors"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={handleClearSelection}
                disabled={selectedIds.length === 0}
                className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface border border-border-subtle text-text-muted hover:text-text-primary disabled:opacity-40 transition-colors"
              >
                Clear
              </button>
              <button
                type="button"
                onClick={handleExportZip}
                disabled={selectedIds.length === 0 || exportingZip}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-accent text-background hover:bg-accent-hover disabled:opacity-40 transition-colors flex items-center gap-1.5 shadow-sm"
              >
                {exportingZip ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Archive className="w-3.5 h-3.5" />
                )}
                <span>
                  {exportingZip ? 'Exporting...' : `Export ZIP (${selectedIds.length})`}
                </span>
              </button>
            </div>
          </div>
        )}

        {/* Studio Analytics Strip (Collapsible) */}
        <div className="border-b border-border-subtle bg-surface/60 px-6 py-2.5 shrink-0">
          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={() => setAnalyticsExpanded((prev) => !prev)}
              className="flex items-center gap-2 text-xs font-medium text-text-muted hover:text-text-primary transition-colors"
            >
              <BarChart3 className="w-3.5 h-3.5 text-accent" />
              <span className="uppercase tracking-wider text-[11px] font-semibold">Studio Analytics</span>
              {!analyticsExpanded && analytics && (
                <span className="font-mono text-[11px] text-text-dim ml-2">
                  {analytics.total_generations} renders · {analytics.success_rate_pct.toFixed(1)}% success ·{' '}
                  {formatDuration(analytics.avg_duration_ms)} avg
                </span>
              )}
              {analyticsExpanded ? (
                <ChevronUp className="w-3.5 h-3.5 text-text-dim" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5 text-text-dim" />
              )}
            </button>

            {compareMode && (
              <div className="flex items-center gap-2 text-[11px] font-mono text-accent">
                <span>
                  {compareItems.length === 0
                    ? 'Select 2 completed images to compare'
                    : compareItems.length === 1
                    ? '1 selected — select 1 more completed image'
                    : '2 selected'}
                </span>
                {compareItems.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setCompareItems([]);
                      setComparePanelOpen(false);
                    }}
                    className="text-text-dim hover:text-text-primary underline"
                  >
                    Clear
                  </button>
                )}
              </div>
            )}
          </div>

          {analyticsExpanded && (
            <div className="mt-2.5">
              {analytics ? (
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                  <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                    <span className="text-[10px] uppercase tracking-wider text-text-dim block">
                      Total Renders
                    </span>
                    <div className="flex items-baseline justify-between mt-0.5">
                      <span className="text-base font-mono font-semibold text-text-primary">
                        {analytics.total_generations}
                      </span>
                      <span className="text-[10px] font-mono text-text-muted">
                        {analytics.completed_count} ok · {analytics.failed_count} err
                      </span>
                    </div>
                  </div>

                  <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                    <span className="text-[10px] uppercase tracking-wider text-text-dim block">
                      Success Rate
                    </span>
                    <div className="flex items-baseline justify-between mt-0.5">
                      <span
                        className={`text-base font-mono font-semibold ${
                          analytics.success_rate_pct >= 80 ? 'text-status-success' : 'text-accent'
                        }`}
                      >
                        {analytics.success_rate_pct.toFixed(1)}%
                      </span>
                      <span className="text-[10px] font-mono text-text-muted">
                        ~{analytics.avg_steps.toFixed(0)} avg steps
                      </span>
                    </div>
                  </div>

                  <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                    <span className="text-[10px] uppercase tracking-wider text-text-dim block">
                      Avg Render Time
                    </span>
                    <div className="flex items-baseline justify-between mt-0.5">
                      <span className="text-base font-mono font-semibold text-text-primary">
                        {formatDuration(analytics.avg_duration_ms)}
                      </span>
                      <span className="text-[10px] font-mono text-text-muted truncate ml-2">
                        t2i {analytics.mode_breakdown.txt2img} · i2i {analytics.mode_breakdown.img2img}
                      </span>
                    </div>
                  </div>

                  <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                    <span className="text-[10px] uppercase tracking-wider text-text-dim block">
                      Top Model / Sampler
                    </span>
                    <div className="mt-0.5 flex items-center justify-between gap-2">
                      <span
                        className="text-xs font-mono font-semibold text-text-primary truncate"
                        title={analytics.top_model || 'None'}
                      >
                        {analytics.top_model ? analytics.top_model.replace('.safetensors', '') : 'None'}
                      </span>
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-surface border border-border-subtle text-accent shrink-0">
                        {analytics.top_sampler || 'None'}
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-1.5 text-[11px] font-mono text-text-dim">
                  {analyticsLoading
                    ? 'Loading studio analytics...'
                    : 'Studio analytics summary unavailable (offline or not yet populated).'}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Main Body: Side-by-Side Comparison Panel OR Image Grid */}
        <div className="flex-1 p-6 overflow-y-auto">
          {comparePanelOpen && compareItemA && compareItemB ? (
            <div className="space-y-5 max-w-6xl mx-auto">
              {/* Comparison Panel Header */}
              <div className="flex flex-wrap items-center justify-between gap-3 p-4 rounded-xl bg-surface border border-border-subtle">
                <div className="flex items-center gap-2.5">
                  <Columns2 className="w-4 h-4 text-accent" />
                  <div>
                    <h3 className="text-sm font-semibold text-text-primary">
                      Side-by-Side Parameter & Visual Comparison
                    </h3>
                    <p className="text-[11px] text-text-muted">
                      {comparisonRows.filter((r) => r.differs).length} differing parameters highlighted between Render A and Render B
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setCompareItems([compareItemB, compareItemA])}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface-elevated border border-border-subtle text-text-muted hover:text-text-primary flex items-center gap-1.5 transition-colors"
                  >
                    <ArrowLeftRight className="w-3.5 h-3.5" />
                    <span>Swap A ↔ B</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setComparePanelOpen(false)}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface-elevated border border-border-subtle text-text-muted hover:text-text-primary transition-colors"
                  >
                    Change Selection
                  </button>
                  <button
                    type="button"
                    onClick={toggleCompareMode}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface-elevated border border-border-subtle text-text-dim hover:text-status-error transition-colors"
                  >
                    Exit Compare
                  </button>
                </div>
              </div>

              {/* Dual Image Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {[
                  { label: 'A', item: compareItemA },
                  { label: 'B', item: compareItemB },
                ].map(({ label, item }) => (
                  <div
                    key={`${label}-${item.id}`}
                    className="rounded-xl bg-surface border border-border-subtle overflow-hidden flex flex-col"
                  >
                    <div className="px-4 py-2.5 border-b border-border-subtle bg-surface-elevated/40 flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span className="w-5 h-5 rounded-md bg-accent text-background font-mono font-bold flex items-center justify-center text-[11px]">
                          {label}
                        </span>
                        <span className="font-mono text-text-primary">{item.id.slice(0, 8)}</span>
                        <span className="text-[10px] uppercase font-mono text-text-dim px-1.5 py-0.5 rounded bg-surface border border-border-subtle">
                          {item.mode}
                        </span>
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[11px] text-text-muted">
                        <span>{formatDuration(item.duration_ms)}</span>
                        <button
                          type="button"
                          onClick={() => reuseSettings(item)}
                          className="text-accent hover:underline flex items-center gap-1 font-sans text-[11px]"
                          title="Load these settings into studio form"
                        >
                          <RotateCcw className="w-3 h-3" />
                          Load
                        </button>
                      </div>
                    </div>

                    <div className="bg-background flex items-center justify-center p-3 min-h-[260px]">
                      {item.image_url && (
                        <img
                          src={item.image_url}
                          alt={`Render ${label}: ${item.prompt}`}
                          className="max-h-80 w-full object-contain rounded-lg"
                        />
                      )}
                    </div>

                    <div className="p-3 border-t border-border-subtle bg-surface-elevated/30 text-[11px] text-text-muted line-clamp-2 select-text">
                      {item.prompt}
                    </div>
                  </div>
                ))}
              </div>

              {/* Parameter Differences Matrix */}
              <div className="rounded-xl bg-surface border border-border-subtle overflow-hidden">
                <div className="px-4 py-3 border-b border-border-subtle bg-surface-elevated/40 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-3.5 h-3.5 text-accent" />
                    <span className="text-xs font-semibold uppercase tracking-wider text-text-muted">
                      Parameter Diff Matrix
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setDiffsOnly((prev) => !prev)}
                    className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                      diffsOnly
                        ? 'bg-accent/15 border-accent text-accent font-semibold'
                        : 'bg-surface border-border-subtle text-text-muted hover:text-text-primary'
                    }`}
                  >
                    {diffsOnly ? 'Showing Diffs Only' : 'Show Diffs Only'}
                  </button>
                </div>

                <div className="divide-y divide-border-subtle">
                  <div className="grid grid-cols-12 px-4 py-2 text-[10px] font-mono uppercase text-text-dim bg-surface-elevated/20">
                    <div className="col-span-3">Parameter</div>
                    <div className="col-span-4">Render A</div>
                    <div className="col-span-4">Render B</div>
                    <div className="col-span-1 text-right">Status</div>
                  </div>

                  {comparisonRows
                    .filter((row) => !diffsOnly || row.differs)
                    .map((row) => (
                      <div
                        key={row.label}
                        className={`grid grid-cols-12 px-4 py-2.5 text-xs items-center ${
                          row.differs ? 'bg-accent/10' : ''
                        }`}
                      >
                        <div className="col-span-3 font-medium text-text-muted flex items-center gap-1.5">
                          <span>{row.label}</span>
                          {row.delta && (
                            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-accent/20 text-accent font-semibold">
                              {row.delta}
                            </span>
                          )}
                        </div>
                        <div
                          className={`col-span-4 font-mono text-[11px] pr-2 break-words ${
                            row.differs ? 'text-text-primary font-semibold' : 'text-text-muted'
                          }`}
                        >
                          {row.valA}
                        </div>
                        <div
                          className={`col-span-4 font-mono text-[11px] pr-2 break-words ${
                            row.differs ? 'text-accent font-semibold' : 'text-text-muted'
                          }`}
                        >
                          {row.valB}
                        </div>
                        <div className="col-span-1 text-right">
                          <span
                            className={`text-[9px] font-mono uppercase px-1.5 py-0.5 rounded border ${
                              row.differs
                                ? 'bg-accent/20 text-accent border-accent/40 font-bold'
                                : 'bg-surface-elevated text-text-dim border-border-subtle'
                            }`}
                          >
                            {row.differs ? 'DIFF' : 'MATCH'}
                          </span>
                        </div>
                      </div>
                    ))}

                  {diffsOnly && comparisonRows.every((r) => !r.differs) && (
                    <div className="px-4 py-6 text-center text-xs text-text-dim font-mono">
                      All compared parameters match identically between Render A and Render B.
                    </div>
                  )}

                  {compareItemA.prompt !== compareItemB.prompt && (
                    <div className="p-4 bg-accent/10 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-semibold text-accent uppercase tracking-wider">
                          Prompt Difference
                        </span>
                        <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 rounded bg-accent/20 text-accent border border-accent/40 font-bold">
                          DIFF
                        </span>
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
                        <div className="p-2.5 rounded-lg bg-surface border border-border-subtle text-text-primary select-text">
                          <span className="text-[9px] font-mono uppercase text-text-dim block mb-1">
                            Prompt A
                          </span>
                          {compareItemA.prompt}
                        </div>
                        <div className="p-2.5 rounded-lg bg-surface border border-accent/30 text-text-primary select-text">
                          <span className="text-[9px] font-mono uppercase text-accent block mb-1">
                            Prompt B
                          </span>
                          {compareItemB.prompt}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : loading ? (
            <div className="text-center py-24 text-text-dim text-xs flex flex-col items-center gap-2">
              <div className="w-5 h-5 border-2 border-accent border-t-transparent rounded-full animate-spin" />
              <span>Querying local generation archives...</span>
            </div>
          ) : generations.length === 0 ? (
            <div className="text-center py-24 max-w-sm mx-auto space-y-4">
              <div className="w-16 h-16 rounded-2xl bg-surface-elevated border border-border-subtle mx-auto flex items-center justify-center text-accent">
                <Sparkles className="w-8 h-8 opacity-60" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-text-primary">
                  {searchQuery || modeFilter !== 'all' || favoritesOnly
                    ? 'No Matching Generations Found'
                    : 'No Generations in Vault'}
                </h3>
                <p className="text-xs text-text-muted leading-relaxed">
                  {searchQuery
                    ? `No prompt matches "${searchQuery}". Try clearing search filters.`
                    : favoritesOnly
                    ? 'No starred favorites match the current filters. Star renders in the gallery to bookmark them.'
                    : modeFilter !== 'all'
                    ? `No ${modeFilter} generations found. Try clearing filters.`
                    : 'Execute a generation in Forge Studio to persist outputs and reproduction recipes to SQLite.'}
                </p>
              </div>
              {searchQuery || modeFilter !== 'all' || favoritesOnly ? (
                <button
                  onClick={() => {
                    setSearchQuery('');
                    setModeFilter('all');
                    setFavoritesOnly(false);
                  }}
                  className="px-4 py-2 rounded-lg bg-surface-elevated hover:bg-surface-hover text-accent border border-border-subtle text-xs font-medium"
                >
                  Clear Filters
                </button>
              ) : (
                <button
                  onClick={() => setActiveNav('generate')}
                  className="px-4 py-2 rounded-lg bg-accent text-background text-xs font-semibold hover:bg-accent-hover transition-colors shadow"
                >
                  Create Your First Generation
                </button>
              )}
            </div>
          ) : (
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4">
              {generations.map((gen) => {
                const isSelected = selected?.id === gen.id;
                const compareIndex = compareItems.findIndex((item) => item.id === gen.id);
                const isCompared = compareIndex !== -1;
                const isBatchSelected = selectedIds.includes(gen.id);
                const isComparable = gen.status === 'completed' && Boolean(gen.image_url);
                const isSelectionRestricted = (compareMode || selectMode) && !isComparable;

                return (
                  <div
                    key={gen.id}
                    onClick={() => handleCardClick(gen)}
                    title={
                      isSelectionRestricted
                        ? compareMode
                          ? 'Only completed renders with images can be compared'
                          : 'Only completed renders with images can be selected for ZIP export'
                        : undefined
                    }
                    className={`group relative rounded-xl overflow-hidden border transition-all aspect-square bg-surface-elevated shadow-sm ${
                      isSelectionRestricted
                        ? 'opacity-45 cursor-not-allowed border-border-subtle'
                        : isCompared || isBatchSelected
                        ? 'cursor-pointer border-accent shadow-lg shadow-accent/20 ring-2 ring-accent'
                        : isSelected && !compareMode && !selectMode
                        ? 'cursor-pointer border-accent shadow-lg shadow-accent/15 ring-2 ring-accent'
                        : 'cursor-pointer border-border-subtle hover:border-border-strong hover:shadow-md'
                    }`}
                  >
                    {gen.image_url ? (
                      <img
                        src={gen.image_url}
                        alt={gen.prompt}
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                        loading="lazy"
                      />
                    ) : gen.status === 'failed' ? (
                      <div className="w-full h-full flex flex-col items-center justify-center text-status-error text-xs font-mono p-2 text-center bg-status-error/5">
                        <AlertTriangle className="w-6 h-6 text-status-error mb-1.5" />
                        <span className="font-semibold text-[11px]">Failed</span>
                      </div>
                    ) : gen.status === 'cancelled' ? (
                      <div className="w-full h-full flex flex-col items-center justify-center text-text-dim text-xs font-mono p-2 text-center">
                        <Ban className="w-6 h-6 text-text-dim mb-1.5" />
                        <span className="text-[11px]">Canceled</span>
                      </div>
                    ) : (
                      <div className="w-full h-full flex flex-col items-center justify-center text-accent text-xs font-mono p-2 text-center">
                        <Sparkles className="w-6 h-6 text-accent mb-1.5 animate-spin" />
                        <span className="font-semibold text-[11px]">Running</span>
                      </div>
                    )}

                    {/* Top-left Favorite Star Toggle & Status / Mode tag pill */}
                    <div className="absolute top-2 left-2 z-20 flex items-center gap-1">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleToggleFavorite(gen);
                        }}
                        aria-label={gen.is_favorite ? 'Remove from favorites' : 'Bookmark as favorite'}
                        title={gen.is_favorite ? 'Remove from favorites' : 'Star as favorite'}
                        className={`w-6 h-6 rounded-md flex items-center justify-center border backdrop-blur-sm transition-all ${
                          gen.is_favorite
                            ? 'bg-amber-400/20 border-amber-400/70 text-amber-400 opacity-100 shadow-sm'
                            : 'bg-background/80 border-border-subtle/60 text-text-muted hover:text-amber-300 hover:border-amber-400/50 opacity-0 group-hover:opacity-100'
                        }`}
                      >
                        <Star className={`w-3.5 h-3.5 ${gen.is_favorite ? 'fill-amber-400 text-amber-400' : ''}`} />
                      </button>

                      <div
                        className={`px-1.5 py-0.5 rounded text-[9px] font-mono backdrop-blur-sm border uppercase ${
                          gen.status === 'completed'
                            ? 'bg-background/80 text-text-muted border-border-subtle/60'
                            : gen.status === 'failed'
                            ? 'bg-status-error/90 text-background border-status-error font-bold'
                            : gen.status === 'cancelled'
                            ? 'bg-background/80 text-text-dim border-border-subtle'
                            : 'bg-accent text-background border-accent font-bold animate-pulse'
                        }`}
                      >
                        {gen.status === 'completed' ? gen.mode : gen.status}
                      </div>
                    </div>

                    {/* Multi-Select Checkbox Badge */}
                    {selectMode && isComparable && (
                      <div
                        className={`absolute top-2 right-2 z-20 w-6 h-6 rounded-md flex items-center justify-center border transition-all ${
                          isBatchSelected
                            ? 'bg-accent text-background border-accent shadow-md'
                            : 'bg-background/80 text-text-muted border-border-subtle group-hover:border-accent'
                        }`}
                      >
                        {isBatchSelected && <Check className="w-3.5 h-3.5 stroke-[2.5]" />}
                      </div>
                    )}

                    {/* Compare Selection Badge */}
                    {compareMode && isComparable && (
                      <div
                        className={`absolute top-2 right-2 z-20 w-6 h-6 rounded-md font-mono text-xs font-bold flex items-center justify-center border transition-all ${
                          isCompared
                            ? 'bg-accent text-background border-accent shadow-md'
                            : 'bg-background/80 text-text-muted border-border-subtle group-hover:border-accent'
                        }`}
                      >
                        {isCompared ? (compareIndex === 0 ? 'A' : 'B') : '+'}
                      </div>
                    )}

                    {/* Hover detail overlay */}
                    <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-background/90 via-background/20 to-transparent opacity-0 group-hover:opacity-100 transition-opacity p-3 flex flex-col justify-end">
                      <p className="text-[11px] text-text-primary line-clamp-2 font-medium">
                        {gen.prompt}
                      </p>
                      <div className="flex items-center justify-between mt-1 text-[10px] font-mono text-accent">
                        <span>{gen.width}×{gen.height}</span>
                        <span>{gen.steps} steps</span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* 2. Selected Item Inspector Drawer (Persistent on right when not in full comparison view) */}
      {selected && !comparePanelOpen && (
        <aside className="w-96 bg-surface border-l border-border-subtle flex flex-col shrink-0 overflow-y-auto">
          {/* Top Inspector Bar */}
          <div className="p-4 border-b border-border-subtle flex items-center justify-between bg-surface-elevated/30">
            <span className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Metadata & Parameters
            </span>
            <div className="flex items-center space-x-1.5">
              <button
                type="button"
                onClick={() => handleToggleFavorite(selected)}
                aria-label={selected.is_favorite ? 'Remove from favorites' : 'Bookmark as favorite'}
                className={`p-1.5 rounded-lg border transition-colors ${
                  selected.is_favorite
                    ? 'bg-amber-400/15 border-amber-400/60 text-amber-400'
                    : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-amber-300'
                }`}
                title={selected.is_favorite ? 'Remove from favorites' : 'Bookmark as favorite'}
              >
                <Star className={`w-3.5 h-3.5 ${selected.is_favorite ? 'fill-amber-400 text-amber-400' : ''}`} />
              </button>
              <button
                onClick={() => reuseSettings(selected)}
                className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-text-primary transition-colors"
                title="Load these settings into generation form"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              {selected.image_url && (
                <button
                  onClick={() => sendToImg2Img(selected.image_url!)}
                  className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-accent transition-colors"
                  title="Send to Image-to-Image"
                >
                  <ArrowRightCircle className="w-3.5 h-3.5" />
                </button>
              )}
              {selected.image_url && (
                <button
                  onClick={() => sendToInpaint(selected.image_url!)}
                  className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-accent transition-colors"
                  title="Send to Inpainting"
                >
                  <Paintbrush className="w-3.5 h-3.5" />
                </button>
              )}
              {selected.image_url && (
                <button
                  onClick={() => sendToControlNet(selected.image_url!)}
                  className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-accent transition-colors"
                  title="Send to ControlNet"
                >
                  <Target className="w-3.5 h-3.5" />
                </button>
              )}
              {selected.image_url && (
                <button
                  onClick={() => handleDownloadMetadata(selected)}
                  className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-text-primary transition-colors"
                  title="Export generation metadata JSON"
                >
                  <FileJson className="w-3.5 h-3.5" />
                </button>
              )}
              {selected.image_url && (
                <button
                  onClick={() => handleDownload(selected)}
                  className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-muted hover:text-text-primary transition-colors"
                  title="Export PNG"
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
              )}
              <button
                onClick={() => handleDelete(selected)}
                className="p-1.5 rounded-lg bg-surface-elevated border border-border-subtle text-text-dim hover:text-status-error transition-colors"
                title="Delete record"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <div className="p-5 space-y-5 text-xs">
            {/* Full-view Image Canvas */}
            {selected.image_url && (
              <div className="rounded-xl overflow-hidden border border-border-subtle bg-background flex items-center justify-center shadow-inner">
                <img
                  src={selected.image_url}
                  alt={selected.prompt}
                  className="w-full max-h-72 object-contain"
                />
              </div>
            )}

            {/* Prompt with Copy Button */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[10px] uppercase font-semibold text-text-dim">
                <span>Prompt</span>
                <button
                  onClick={() => copyToClipboard(selected.prompt, 'prompt')}
                  className="text-accent hover:underline flex items-center gap-1 font-sans"
                >
                  {copiedPrompt ? <Check className="w-3 h-3 text-status-success" /> : <Copy className="w-3 h-3" />}
                  <span>{copiedPrompt ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
              <p className="text-xs text-text-primary leading-relaxed bg-surface-elevated p-3 rounded-xl border border-border-subtle select-text">
                {selected.prompt}
              </p>
            </div>

            {/* Negative Prompt (if any) */}
            {selected.negative_prompt && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[10px] uppercase font-semibold text-text-dim">
                  <span>Negative Prompt</span>
                  <button
                    onClick={() => copyToClipboard(selected.negative_prompt, 'negative')}
                    className="text-accent hover:underline flex items-center gap-1 font-sans"
                  >
                    {copiedNegative ? <Check className="w-3 h-3 text-status-success" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedNegative ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <p className="text-xs text-text-muted leading-relaxed bg-surface-elevated p-3 rounded-xl border border-border-subtle select-text">
                  {selected.negative_prompt}
                </p>
              </div>
            )}

            {/* Failed Generation Callout Banner with Retry */}
            {selected.status === 'failed' && (
              <div className="p-3.5 rounded-xl bg-status-error/10 border border-status-error/30 space-y-2">
                <div className="flex items-center gap-2 text-status-error font-semibold text-xs">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>Generation Failed</span>
                </div>
                <p className="text-[11px] text-text-muted leading-relaxed font-mono">
                  {selected.error_message || 'An error occurred during workflow execution in ComfyUI.'}
                </p>
                <button
                  onClick={() => {
                    reuseSettings(selected);
                    setActiveNav('generate');
                  }}
                  className="w-full py-2 px-3 rounded-lg font-semibold text-xs bg-status-error/20 text-status-error hover:bg-status-error/30 border border-status-error/40 transition-colors flex items-center justify-center space-x-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Load Parameters & Retry</span>
                </button>
              </div>
            )}

            {/* Cancelled Generation Notice */}
            {selected.status === 'cancelled' && (
              <div className="p-3 rounded-xl bg-surface-elevated border border-border-subtle flex items-center justify-between text-xs text-text-dim">
                <span className="flex items-center gap-1.5 font-mono">
                  <Ban className="w-3.5 h-3.5" />
                  <span>Generation was cancelled</span>
                </span>
                <button
                  onClick={() => {
                    reuseSettings(selected);
                    setActiveNav('generate');
                  }}
                  className="text-accent text-[11px] hover:underline"
                >
                  Retry in Studio
                </button>
              </div>
            )}

            {/* Reproducibility Grid */}
            <div className="space-y-2">
              <span className="text-[10px] font-semibold uppercase text-text-dim block">
                Technical Blueprint
              </span>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Mode & Status</span>
                  <div className="flex items-center gap-1.5 mt-0.5">
                    <span className="text-accent uppercase font-semibold text-[10px]">{selected.mode}</span>
                    <span className="text-text-dim">•</span>
                    <span className={`capitalize text-[10px] ${
                      selected.status === 'completed' ? 'text-status-success' :
                      selected.status === 'failed' ? 'text-status-error' :
                      selected.status === 'cancelled' ? 'text-text-dim' : 'text-accent'
                    }`}>{selected.status}</span>
                  </div>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Model Checkpoint</span>
                  <span className="text-text-primary truncate block font-medium" title={selected.model}>{selected.model}</span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Resolution</span>
                  <span className="text-text-primary font-medium">{selected.width} × {selected.height}</span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Sampler & Steps</span>
                  <span className="text-text-primary font-medium">{selected.sampler} ({selected.steps})</span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Seed</span>
                  <span className="text-text-primary font-medium">{selected.seed ?? 'Random'}</span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">CFG & Denoise</span>
                  <span className="text-text-primary font-medium">
                    CFG {selected.cfg_scale}{selected.mode === 'img2img' ? ` / Den ${selected.denoise}` : ''}
                  </span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">Inference Time</span>
                  <span className="text-text-primary font-medium">
                    {selected.duration_ms ? `${(selected.duration_ms / 1000).toFixed(1)}s` : 'N/A'}
                  </span>
                </div>

                <div className="p-2.5 rounded-lg bg-surface-elevated border border-border-subtle">
                  <span className="text-text-dim block text-[9px] uppercase font-sans">ComfyUI Prompt ID</span>
                  <span className="text-accent truncate block font-medium" title={selected.comfy_prompt_id || 'Direct Job'}>
                    {selected.comfy_prompt_id ? selected.comfy_prompt_id.slice(0, 10) + '...' : 'Direct Job'}
                  </span>
                </div>

                {selected.mode === 'controlnet' && (
                  <div className="col-span-2 p-2.5 rounded-lg bg-surface-elevated border border-border-subtle space-y-1">
                    <span className="text-text-dim block text-[9px] uppercase font-sans">ControlNet Conditioning</span>
                    <div className="flex items-center justify-between text-accent font-medium">
                      <span>Type: {selected.controlnet_type?.toUpperCase() || 'CANNY'}</span>
                      <span>Str: {selected.controlnet_strength ?? 1.0}</span>
                      <span>Range: {Math.round((selected.controlnet_start_percent ?? 0) * 100)}%–{Math.round((selected.controlnet_end_percent ?? 1) * 100)}%</span>
                    </div>
                    {selected.controlnet_model && (
                      <span className="text-[10px] text-text-muted truncate block">
                        Model: {selected.controlnet_model}
                      </span>
                    )}
                  </div>
                )}

                {selected.mode === 'inpaint' && (
                  <div className="col-span-2 p-2.5 rounded-lg bg-surface-elevated border border-border-subtle space-y-1">
                    <span className="text-text-dim block text-[9px] uppercase font-sans">Inpaint Configuration</span>
                    <div className="flex items-center justify-between text-accent font-medium">
                      <span>Mask: Applied</span>
                      <span>Denoise: {selected.denoise}</span>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Inpaint Mask Thumbnail if available */}
            {selected.mask_image_url && (
              <div className="p-3 rounded-xl bg-surface-elevated border border-border-subtle space-y-1.5">
                <span className="text-text-dim block text-[10px] uppercase font-sans font-medium">
                  Inpaint Mask Overlay
                </span>
                <div className="rounded-lg overflow-hidden border border-border-subtle bg-black max-h-36 flex items-center justify-center p-1">
                  <img
                    src={selected.mask_image_url}
                    alt="Mask preview"
                    className="max-h-32 object-contain"
                  />
                </div>
              </div>
            )}

            {/* LoRAs applied chip strip */}
            {selected.loras && selected.loras.length > 0 && (
              <div className="p-3 rounded-xl bg-surface-elevated border border-border-subtle space-y-1.5">
                <span className="text-text-dim block text-[10px] uppercase font-sans font-medium">
                  LoRA Weights Applied
                </span>
                <div className="flex flex-wrap gap-1.5 font-mono text-[11px]">
                  {selected.loras.map((l) => (
                    <span
                      key={l.name}
                      className="px-2 py-0.5 rounded bg-surface text-accent border border-border-subtle"
                    >
                      {l.name} ({l.strength}x)
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Primary Action Buttons */}
            <div className="space-y-2 pt-2">
              <button
                onClick={() => reuseSettings(selected)}
                aria-label="Load generation parameters into studio form"
                className="w-full py-2.5 px-4 rounded-xl font-semibold text-xs bg-accent text-background hover:bg-accent-hover transition-colors flex items-center justify-center space-x-2 shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Load Settings into Form</span>
              </button>

              {/* Reproduce Snapshot Button */}
              <button
                onClick={async () => {
                  try {
                    const res = await fetch(`/api/generations/${selected.id}/reproduce`);
                    if (res.ok) {
                      const data = await res.json();
                      const cfg = data.reproduction_config;
                      useStudioStore.setState({
                        prompt: cfg.prompt,
                        negative_prompt: cfg.negative_prompt,
                        model: cfg.model,
                        width: cfg.width,
                        height: cfg.height,
                        steps: cfg.steps,
                        cfg_scale: cfg.cfg_scale,
                        sampler: cfg.sampler,
                        seed: cfg.seed,
                        denoise: cfg.denoise,
                        loras: cfg.loras || [],
                        mode: cfg.mode,
                        activeNav: 'generate',
                      });
                    }
                  } catch (e) {
                    console.error('Failed to reproduce generation:', e);
                  }
                }}
                className="w-full py-2 px-4 rounded-xl font-medium text-xs bg-surface-elevated hover:bg-surface text-text-primary border border-border-subtle transition-colors flex items-center justify-center space-x-2"
                title="Reproduce exact parameters from stored settings snapshot"
              >
                <RefreshCw className="w-3.5 h-3.5 text-accent" />
                <span>Reproduce Exact Generation</span>
              </button>

              {/* Copy As Preset Button */}
              <button
                onClick={() => {
                  setCopyPresetName(selected.preset_name || `Preset from ${selected.mode}`);
                  setCopyPresetOpen(true);
                }}
                className="w-full py-2 px-4 rounded-xl font-medium text-xs bg-surface-elevated hover:bg-surface text-text-primary border border-border-subtle transition-colors flex items-center justify-center space-x-2"
                title="Save this generation's exact snapshot as a user preset"
              >
                <Bookmark className="w-3.5 h-3.5 text-accent" />
                <span>Copy as Preset</span>
              </button>

              {selected.image_url && (
                <button
                  onClick={() => sendToImg2Img(selected.image_url!)}
                  aria-label="Send image to image-to-image canvas"
                  className="w-full py-2.5 px-4 rounded-xl font-medium text-xs bg-surface-elevated hover:bg-surface-hover text-accent border border-border-subtle transition-colors flex items-center justify-center space-x-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  <ArrowRightCircle className="w-3.5 h-3.5" />
                  <span>Send to Image-to-Image Canvas</span>
                </button>
              )}

              {selected.status === 'completed' && selected.image_url && (
                <button
                  type="button"
                  onClick={() => handleUpscale2x(selected)}
                  disabled={upscalingId === selected.id}
                  className="w-full py-2 px-4 rounded-xl font-medium text-xs bg-surface-elevated hover:bg-surface text-text-primary border border-border-subtle transition-colors flex items-center justify-center space-x-2 disabled:opacity-50"
                  title="Upscale image 2x using Lanczos + Sharpen"
                >
                  {upscalingId === selected.id ? (
                    <RefreshCw className="w-3.5 h-3.5 text-accent animate-spin" />
                  ) : (
                    <Maximize2 className="w-3.5 h-3.5 text-accent" />
                  )}
                  <span>{upscalingId === selected.id ? 'Upscaling 2x...' : 'Upscale 2x'}</span>
                </button>
              )}

              {upscaleError && (
                <div className="p-2.5 rounded-xl bg-status-error/10 border border-status-error/30 text-[11px] font-mono text-status-error">
                  {upscaleError}
                </div>
              )}

              {upscaleResult && upscaleResult.generation_id === selected.id && (
                <div className="p-3 rounded-xl bg-surface-elevated border border-accent/40 flex items-center justify-between gap-2">
                  <div className="space-y-0.5 min-w-0">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-accent">
                      Upscaled 2x Ready
                    </div>
                    <div className="text-xs font-mono text-text-primary">
                      {upscaleResult.width} × {upscaleResult.height}
                      <span className="text-text-dim ml-1.5 text-[10px]">
                        ({upscaleResult.file_size_kb.toFixed(1)} KB)
                      </span>
                    </div>
                  </div>
                  <a
                    href={upscaleResult.image_url}
                    download={upscaleResult.filename || `forge_${selected.id.slice(0, 8)}_2x.png`}
                    className="px-2.5 py-1.5 rounded-lg bg-accent text-background hover:bg-accent-hover text-[11px] font-semibold flex items-center gap-1 shrink-0 transition-colors"
                  >
                    <Download className="w-3 h-3" />
                    <span>Download</span>
                  </a>
                </div>
              )}
            </div>

            {/* Copy As Preset Dialog Modal */}
            {copyPresetOpen && (
              <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-background/80 backdrop-blur-sm">
                <div className="w-full max-w-sm bg-surface border border-border-subtle rounded-2xl p-5 space-y-3 shadow-2xl">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-text-primary">Copy as Workflow Preset</h3>
                    <button
                      onClick={() => setCopyPresetOpen(false)}
                      className="text-text-dim hover:text-text-primary"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                  <p className="text-xs text-text-muted">
                    Save the parameters from generation <code className="font-mono text-accent">{selected.id.slice(0, 8)}</code> as a preset.
                  </p>
                  <div>
                    <input
                      type="text"
                      value={copyPresetName}
                      onChange={(e) => setCopyPresetName(e.target.value)}
                      placeholder="Preset Name"
                      className="w-full bg-surface-elevated text-text-primary text-xs rounded-lg p-2.5 border border-border-subtle focus:border-accent focus:outline-none font-mono"
                    />
                  </div>
                  {copyPresetSuccess && (
                    <div className="text-xs text-status-success font-mono flex items-center gap-1">
                      <Check className="w-3.5 h-3.5" />
                      <span>Preset saved successfully!</span>
                    </div>
                  )}
                  <div className="flex justify-end space-x-2 pt-2">
                    <button
                      type="button"
                      onClick={() => setCopyPresetOpen(false)}
                      className="px-3 py-1.5 rounded-lg text-xs text-text-muted hover:bg-surface-elevated"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        if (!copyPresetName.trim()) return;
                        try {
                          const res = await fetch(`/api/generations/${selected.id}/copy-as-preset`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({
                              name: copyPresetName.trim(),
                              description: `Preset copied from generation ${selected.id.slice(0, 8)}`,
                            }),
                          });
                          if (res.ok) {
                            setCopyPresetSuccess(true);
                            useStudioStore.getState().loadPresets();
                            setTimeout(() => {
                              setCopyPresetSuccess(false);
                              setCopyPresetOpen(false);
                            }, 1200);
                          }
                        } catch (e) {
                          console.error('Failed to copy preset:', e);
                        }
                      }}
                      className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-accent text-background hover:bg-accent-hover"
                    >
                      Save Preset
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
};
