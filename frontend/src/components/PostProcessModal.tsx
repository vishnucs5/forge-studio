import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FileImage,
  Info,
  Send,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';

type PostProcessTab = 'upscale' | 'inspect';
type UpscaleSourceMode = 'active' | 'upload';
type UpscaleMethod = 'lanczos_sharpen' | 'crisp_detail' | 'bicubic';
type ScaleFactor = 1.5 | 2.0 | 4.0;

interface UpscaleResult {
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

interface PngInspectResult {
  width: number;
  height: number;
  format: string;
  has_metadata: boolean;
  prompt: string | null;
  negative_prompt: string | null;
  model: string | null;
  steps: number | null;
  cfg_scale: number | null;
  sampler: string | null;
  seed: number | null;
  raw_chunks: Record<string, string>;
}

interface PostProcessModalProps {
  isOpen: boolean;
  onClose: () => void;
  onParametersApplied?: (summary: string) => void;
}

const SCALE_OPTIONS: { value: ScaleFactor; label: string }[] = [
  { value: 1.5, label: '1.5x' },
  { value: 2.0, label: '2x' },
  { value: 4.0, label: '4x' },
];

const METHOD_OPTIONS: { value: UpscaleMethod; label: string; description: string }[] = [
  {
    value: 'lanczos_sharpen',
    label: 'Lanczos + Sharpen',
    description: 'High-precision resampling with unsharp mask',
  },
  {
    value: 'crisp_detail',
    label: 'Crisp Detail',
    description: 'Enhanced micro-contrast and edge definition',
  },
  {
    value: 'bicubic',
    label: 'Bicubic',
    description: 'Smooth classic interpolation',
  },
];

export const PostProcessModal: React.FC<PostProcessModalProps> = ({
  isOpen,
  onClose,
  onParametersApplied,
}) => {
  const {
    activeGeneration,
    setPrompt,
    setNegativePrompt,
    setDimensions,
    setSteps,
    setCfgScale,
    setSampler,
    setSeed,
    setErrorMessage,
  } = useStudioStore();

  const hasCompletedActive = Boolean(
    activeGeneration?.image_url && activeGeneration?.status === 'completed'
  );

  const [activeTab, setActiveTab] = useState<PostProcessTab>('upscale');

  // Upscale Studio state
  const [sourceMode, setSourceMode] = useState<UpscaleSourceMode>(
    hasCompletedActive ? 'active' : 'upload'
  );
  const [uploadedDataUrl, setUploadedDataUrl] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState<string | null>(null);
  const [uploadedDims, setUploadedDims] = useState<{ width: number; height: number } | null>(null);
  const [scaleFactor, setScaleFactor] = useState<ScaleFactor>(2.0);
  const [method, setMethod] = useState<UpscaleMethod>('lanczos_sharpen');
  const [sharpenAmount, setSharpenAmount] = useState<number>(1.2);
  const [isUpscaling, setIsUpscaling] = useState(false);
  const [upscaleError, setUpscaleError] = useState<string | null>(null);
  const [upscaleResult, setUpscaleResult] = useState<UpscaleResult | null>(null);
  const [upscaleDragOver, setUpscaleDragOver] = useState(false);

  // PNG Info Reader state
  const [inspectFileName, setInspectFileName] = useState<string | null>(null);
  const [inspectPreviewUrl, setInspectPreviewUrl] = useState<string | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [inspectResult, setInspectResult] = useState<PngInspectResult | null>(null);
  const [rawChunksOpen, setRawChunksOpen] = useState(false);
  const [inspectDragOver, setInspectDragOver] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const upscaleInputRef = useRef<HTMLInputElement | null>(null);
  const inspectInputRef = useRef<HTMLInputElement | null>(null);

  // Sync default source mode when modal opens
  useEffect(() => {
    if (!isOpen) return;
    setUpscaleError(null);
    setInspectError(null);
    if (hasCompletedActive) {
      setSourceMode((prev) => (uploadedDataUrl ? prev : 'active'));
    } else {
      setSourceMode('upload');
    }
  }, [isOpen, hasCompletedActive, uploadedDataUrl]);

  // Close on Escape
  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  // Clean up object URL for inspected PNG preview
  useEffect(() => {
    return () => {
      if (inspectPreviewUrl) {
        URL.revokeObjectURL(inspectPreviewUrl);
      }
    };
  }, [inspectPreviewUrl]);

  if (!isOpen) return null;

  const activeSourceDims =
    sourceMode === 'active' && activeGeneration
      ? { width: activeGeneration.width, height: activeGeneration.height }
      : uploadedDims;

  const estimatedTargetDims = activeSourceDims
    ? {
        width: Math.min(4096, Math.round(activeSourceDims.width * scaleFactor)),
        height: Math.min(4096, Math.round(activeSourceDims.height * scaleFactor)),
      }
    : null;

  const handleUpscaleFileSelect = (file: File) => {
    if (!file.type.startsWith('image/')) {
      const msg = 'Please select a valid PNG, JPEG, or WebP image file.';
      setUpscaleError(msg);
      return;
    }
    setUpscaleError(null);
    setUpscaleResult(null);
    setUploadedName(file.name);
    setSourceMode('upload');

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : null;
      setUploadedDataUrl(dataUrl);
      if (dataUrl) {
        const img = new Image();
        img.onload = () => {
          setUploadedDims({ width: img.naturalWidth, height: img.naturalHeight });
        };
        img.src = dataUrl;
      }
    };
    reader.onerror = () => {
      setUpscaleError('Failed to read image file from disk.');
    };
    reader.readAsDataURL(file);
  };

  const handleRunUpscale = async () => {
    if (sourceMode === 'active' && !hasCompletedActive) {
      setUpscaleError('No completed active generation available. Upload an image instead.');
      return;
    }
    if (sourceMode === 'upload' && !uploadedDataUrl) {
      setUpscaleError('Please upload or drop a source image first.');
      return;
    }

    setIsUpscaling(true);
    setUpscaleError(null);

    try {
      const res = await fetch('/api/postprocess/upscale', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          generation_id: sourceMode === 'active' && activeGeneration ? activeGeneration.id : null,
          image_data_url: sourceMode === 'upload' ? uploadedDataUrl : null,
          scale_factor: scaleFactor,
          method,
          sharpen_amount: sharpenAmount,
        }),
      });

      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const detail = data?.detail || `Upscale request failed (${res.status})`;
        throw new Error(detail);
      }

      setUpscaleResult(data as UpscaleResult);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to upscale image.';
      setUpscaleError(msg);
      setErrorMessage(msg);
    } finally {
      setIsUpscaling(false);
    }
  };

  const handleDownloadUpscaled = () => {
    if (!upscaleResult) return;
    const a = document.createElement('a');
    a.href = upscaleResult.image_url;
    a.download = upscaleResult.filename || 'forge_upscaled.png';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleInspectFileSelect = async (file: File) => {
    const isPng =
      file.type === 'image/png' || file.name.toLowerCase().endsWith('.png');
    if (!isPng) {
      const msg = 'PNG Info Reader expects a .png file with PNG metadata chunks.';
      setInspectError(msg);
      return;
    }

    setInspectError(null);
    setIsInspecting(true);
    setInspectFileName(file.name);
    setRawChunksOpen(false);
    setCopiedPrompt(false);

    if (inspectPreviewUrl) {
      URL.revokeObjectURL(inspectPreviewUrl);
    }
    setInspectPreviewUrl(URL.createObjectURL(file));

    try {
      const formData = new FormData();
      formData.append('file', file);

      const res = await fetch('/api/postprocess/inspect-png', {
        method: 'POST',
        body: formData,
      });

      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const detail = data?.detail || `PNG inspection failed (${res.status})`;
        throw new Error(detail);
      }

      setInspectResult(data as PngInspectResult);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to inspect PNG metadata.';
      setInspectResult(null);
      setInspectError(msg);
      setErrorMessage(msg);
    } finally {
      setIsInspecting(false);
    }
  };

  const handleCopyInspectedPrompt = async () => {
    if (!inspectResult?.prompt) return;
    try {
      await navigator.clipboard.writeText(inspectResult.prompt);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 2000);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  };

  const handleSendParametersToForm = () => {
    if (!inspectResult) return;

    const appliedFields: string[] = [];

    if (inspectResult.prompt !== null && inspectResult.prompt !== undefined) {
      setPrompt(inspectResult.prompt);
      appliedFields.push('prompt');
    }
    if (inspectResult.negative_prompt !== null && inspectResult.negative_prompt !== undefined) {
      setNegativePrompt(inspectResult.negative_prompt);
      appliedFields.push('negative prompt');
    }
    if (inspectResult.width > 0 && inspectResult.height > 0) {
      setDimensions(inspectResult.width, inspectResult.height);
      appliedFields.push(`${inspectResult.width}×${inspectResult.height}`);
    }
    if (inspectResult.steps !== null && inspectResult.steps !== undefined) {
      setSteps(inspectResult.steps);
      appliedFields.push(`${inspectResult.steps} steps`);
    }
    if (inspectResult.cfg_scale !== null && inspectResult.cfg_scale !== undefined) {
      setCfgScale(inspectResult.cfg_scale);
      appliedFields.push(`CFG ${inspectResult.cfg_scale}`);
    }
    if (inspectResult.sampler !== null && inspectResult.sampler !== undefined) {
      setSampler(inspectResult.sampler);
      appliedFields.push(inspectResult.sampler);
    }
    if (inspectResult.seed !== null && inspectResult.seed !== undefined) {
      setSeed(inspectResult.seed);
      appliedFields.push(`seed ${inspectResult.seed}`);
    }

    setInspectError(null);
    onParametersApplied?.(
      appliedFields.length > 0
        ? `Applied ${appliedFields.length} PNG parameters to Studio Form`
        : 'Applied PNG dimensions to Studio Form'
    );
    onClose();
  };

  const rawChunkEntries = inspectResult
    ? Object.entries(inspectResult.raw_chunks || {})
    : [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#11110F]/85 backdrop-blur-sm animate-in fade-in duration-150"
      role="dialog"
      aria-modal="true"
      aria-labelledby="postprocess-modal-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl bg-surface border border-border-subtle rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="px-6 py-4 border-b border-border-subtle bg-surface-elevated/60 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center space-x-3">
            <div className="p-2 rounded-xl bg-accent/15 border border-accent/35 text-accent">
              <Wand2 className="w-4 h-4" />
            </div>
            <div>
              <h2
                id="postprocess-modal-title"
                className="text-sm font-semibold text-text-primary tracking-tight"
              >
                Darkroom Post-Process &amp; PNG Info
              </h2>
              <p className="text-[11px] text-text-muted">
                High-res image upscaling and embedded ComfyUI / A1111 metadata inspection
              </p>
            </div>
          </div>

          {/* Tab Switcher + Close */}
          <div className="flex items-center space-x-3">
            <div
              role="tablist"
              aria-label="Post-process tools"
              className="flex items-center p-1 rounded-xl bg-[#11110F] border border-border-subtle"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'upscale'}
                onClick={() => setActiveTab('upscale')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors ${
                  activeTab === 'upscale'
                    ? 'bg-surface-elevated text-accent border border-border-subtle shadow-sm'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
                <span>Upscale Studio</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'inspect'}
                onClick={() => setActiveTab('inspect')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors ${
                  activeTab === 'inspect'
                    ? 'bg-surface-elevated text-accent border border-border-subtle shadow-sm'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                <FileImage className="w-3.5 h-3.5" />
                <span>PNG Info Reader</span>
              </button>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close post-process modal"
              className="p-1.5 rounded-lg text-text-muted hover:text-text-primary hover:bg-surface-elevated transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-6">
          {activeTab === 'upscale' ? (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Left Controls Column */}
              <div className="lg:col-span-5 space-y-5">
                {/* Source Selection */}
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono uppercase tracking-wider text-text-muted font-semibold">
                      Source Image
                    </span>
                    <div className="flex items-center bg-[#11110F] p-0.5 rounded-lg border border-border-subtle">
                      <button
                        type="button"
                        disabled={!hasCompletedActive}
                        onClick={() => {
                          setSourceMode('active');
                          setUpscaleError(null);
                        }}
                        className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${
                          sourceMode === 'active'
                            ? 'bg-surface-elevated text-accent'
                            : hasCompletedActive
                            ? 'text-text-muted hover:text-text-primary'
                            : 'text-text-dim cursor-not-allowed opacity-50'
                        }`}
                      >
                        Active Render
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setSourceMode('upload');
                          setUpscaleError(null);
                        }}
                        className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${
                          sourceMode === 'upload'
                            ? 'bg-surface-elevated text-accent'
                            : 'text-text-muted hover:text-text-primary'
                        }`}
                      >
                        Upload File
                      </button>
                    </div>
                  </div>

                  {sourceMode === 'active' && hasCompletedActive && activeGeneration ? (
                    <div className="p-3 rounded-xl bg-surface-elevated border border-border-subtle flex items-center gap-3">
                      <img
                        src={activeGeneration.image_url!}
                        alt={activeGeneration.prompt}
                        className="w-14 h-14 rounded-lg object-cover border border-border-subtle shrink-0 bg-[#11110F]"
                      />
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-text-primary truncate">
                            Active Viewport Render
                          </span>
                          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#11110F] text-accent border border-border-subtle shrink-0">
                            {activeGeneration.width} × {activeGeneration.height}
                          </span>
                        </div>
                        <p className="text-[11px] text-text-dim font-mono truncate">
                          ID {activeGeneration.id.slice(0, 8)} • Seed {activeGeneration.seed ?? 'Random'}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setUpscaleDragOver(true);
                      }}
                      onDragLeave={() => setUpscaleDragOver(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setUpscaleDragOver(false);
                        const dropped = e.dataTransfer.files?.[0];
                        if (dropped) handleUpscaleFileSelect(dropped);
                      }}
                      onClick={() => upscaleInputRef.current?.click()}
                      className={`p-4 rounded-xl border border-dashed transition-colors cursor-pointer ${
                        upscaleDragOver
                          ? 'border-accent bg-accent/10'
                          : 'border-border-strong bg-surface-elevated/60 hover:border-accent/50'
                      }`}
                    >
                      <input
                        ref={upscaleInputRef}
                        type="file"
                        accept="image/png,image/jpeg,image/webp"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) handleUpscaleFileSelect(f);
                          e.target.value = '';
                        }}
                      />
                      {uploadedDataUrl ? (
                        <div className="flex items-center gap-3">
                          <img
                            src={uploadedDataUrl}
                            alt={uploadedName || 'Uploaded source'}
                            className="w-14 h-14 rounded-lg object-cover border border-border-subtle bg-[#11110F] shrink-0"
                          />
                          <div className="min-w-0 flex-1 space-y-1">
                            <p className="text-xs font-medium text-text-primary truncate">
                              {uploadedName || 'Uploaded Image'}
                            </p>
                            <p className="text-[11px] font-mono text-text-muted">
                              {uploadedDims
                                ? `${uploadedDims.width} × ${uploadedDims.height}`
                                : 'Ready to upscale'}{' '}
                              • Click or drop to replace
                            </p>
                          </div>
                        </div>
                      ) : (
                        <div className="py-3 text-center space-y-1.5">
                          <Upload className="w-5 h-5 text-accent mx-auto" />
                          <p className="text-xs font-medium text-text-primary">
                            Drop an image or click to browse
                          </p>
                          <p className="text-[11px] text-text-dim font-mono">
                            PNG, JPG, or WebP
                          </p>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Scale Factor */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="uppercase tracking-wider text-text-muted font-semibold">
                      Scale Factor
                    </span>
                    {estimatedTargetDims && (
                      <span className="text-accent">
                        {activeSourceDims?.width}×{activeSourceDims?.height} →{' '}
                        {estimatedTargetDims.width}×{estimatedTargetDims.height}
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    {SCALE_OPTIONS.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setScaleFactor(opt.value)}
                        className={`py-2 rounded-xl border text-xs font-mono font-semibold transition-colors ${
                          scaleFactor === opt.value
                            ? 'bg-accent/15 border-accent/50 text-accent'
                            : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Upscale Method */}
                <div className="space-y-2">
                  <span className="block text-[11px] font-mono uppercase tracking-wider text-text-muted font-semibold">
                    Resampling Method
                  </span>
                  <div className="space-y-1.5">
                    {METHOD_OPTIONS.map((m) => {
                      const selected = method === m.value;
                      return (
                        <button
                          key={m.value}
                          type="button"
                          onClick={() => setMethod(m.value)}
                          className={`w-full text-left px-3 py-2 rounded-xl border transition-colors ${
                            selected
                              ? 'bg-accent/15 border-accent/50 text-text-primary'
                              : 'bg-surface-elevated border-border-subtle text-text-muted hover:text-text-primary'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className={`text-xs font-medium ${selected ? 'text-accent' : ''}`}>
                              {m.label}
                            </span>
                            <span className="text-[10px] font-mono text-text-dim">{m.value}</span>
                          </div>
                          <p className="text-[11px] text-text-dim mt-0.5">{m.description}</p>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Sharpen Amount Slider */}
                <div className="space-y-2 p-3.5 rounded-xl bg-surface-elevated border border-border-subtle">
                  <div className="flex items-center justify-between text-xs">
                    <label
                      htmlFor="upscale-sharpen-slider"
                      className="font-mono text-[11px] uppercase tracking-wider text-text-muted font-semibold"
                    >
                      Sharpen Amount
                    </label>
                    <span className="font-mono text-accent font-semibold">
                      {sharpenAmount.toFixed(1)}
                    </span>
                  </div>
                  <input
                    id="upscale-sharpen-slider"
                    type="range"
                    min={0}
                    max={3}
                    step={0.1}
                    value={sharpenAmount}
                    onChange={(e) => setSharpenAmount(parseFloat(e.target.value))}
                    className="w-full accent-[#D7A85C] cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] font-mono text-text-dim">
                    <span>0.0 (Off)</span>
                    <span>1.5</span>
                    <span>3.0 (Strong)</span>
                  </div>
                </div>

                {upscaleError && (
                  <div className="p-3 rounded-xl bg-status-error/15 border border-status-error/40 text-xs text-status-error flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{upscaleError}</span>
                  </div>
                )}

                <button
                  type="button"
                  onClick={handleRunUpscale}
                  disabled={
                    isUpscaling ||
                    (sourceMode === 'active' ? !hasCompletedActive : !uploadedDataUrl)
                  }
                  className="w-full py-2.5 px-4 rounded-xl bg-accent text-background hover:bg-accent-hover disabled:opacity-50 disabled:cursor-not-allowed text-xs font-semibold flex items-center justify-center gap-2 transition-colors shadow-sm"
                >
                  {isUpscaling ? (
                    <>
                      <span className="w-3.5 h-3.5 border-2 border-background border-t-transparent rounded-full animate-spin" />
                      <span>Upscaling Image...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>Run {scaleFactor}x Upscale</span>
                    </>
                  )}
                </button>
              </div>

              {/* Right Preview Column */}
              <div className="lg:col-span-7 flex flex-col rounded-2xl bg-[#11110F] border border-border-subtle overflow-hidden min-h-[360px]">
                <div className="px-4 py-3 border-b border-border-subtle bg-surface-elevated/40 flex items-center justify-between">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-text-muted font-semibold">
                    Upscale Output
                  </span>
                  {upscaleResult && (
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-surface-elevated border border-border-subtle text-accent">
                        {upscaleResult.original_width} × {upscaleResult.original_height} →{' '}
                        {upscaleResult.width} × {upscaleResult.height}
                      </span>
                      <span className="text-[11px] font-mono text-text-muted">
                        {upscaleResult.file_size_kb.toFixed(1)} KB
                      </span>
                    </div>
                  )}
                </div>

                <div className="flex-1 p-4 flex items-center justify-center">
                  {upscaleResult ? (
                    <div className="w-full space-y-4">
                      <div className="flex items-center justify-center rounded-xl bg-surface/50 border border-border-subtle p-2 max-h-[360px] overflow-hidden">
                        <img
                          src={upscaleResult.image_url}
                          alt={`Upscaled ${upscaleResult.width}x${upscaleResult.height}`}
                          className="max-h-[340px] max-w-full object-contain rounded-lg"
                        />
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-xl bg-surface-elevated border border-border-subtle">
                        <div className="space-y-0.5 font-mono text-[11px]">
                          <div className="text-text-primary font-semibold">
                            {upscaleResult.original_width} × {upscaleResult.original_height}{' '}
                            <ArrowRight className="w-3 h-3 inline text-accent mx-1" />
                            <span className="text-accent">
                              {upscaleResult.width} × {upscaleResult.height}
                            </span>
                          </div>
                          <div className="text-text-dim text-[10px]">
                            {upscaleResult.filename} • {upscaleResult.file_size_kb.toFixed(1)} KB •{' '}
                            {upscaleResult.method}
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={handleDownloadUpscaled}
                          className="px-3.5 py-2 rounded-xl bg-accent text-background hover:bg-accent-hover text-xs font-semibold flex items-center gap-1.5 transition-colors"
                        >
                          <Download className="w-3.5 h-3.5" />
                          <span>Download PNG</span>
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="text-center max-w-xs space-y-2 text-text-dim py-12">
                      <Wand2 className="w-8 h-8 text-accent/60 mx-auto" />
                      <p className="text-xs font-medium text-text-muted">
                        Ready to Upscale
                      </p>
                      <p className="text-[11px] leading-relaxed">
                        Choose a scale factor and resampling method, then click{' '}
                        <span className="text-accent font-medium">Run Upscale</span> to generate a
                        downloadable high-resolution PNG.
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (
            /* Tab 2: PNG Info Reader */
            <div className="space-y-5">
              {/* Dropzone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setInspectDragOver(true);
                }}
                onDragLeave={() => setInspectDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setInspectDragOver(false);
                  const dropped = e.dataTransfer.files?.[0];
                  if (dropped) handleInspectFileSelect(dropped);
                }}
                onClick={() => inspectInputRef.current?.click()}
                className={`p-5 rounded-2xl border border-dashed transition-colors cursor-pointer ${
                  inspectDragOver
                    ? 'border-accent bg-accent/10'
                    : 'border-border-strong bg-surface-elevated/60 hover:border-accent/50'
                }`}
              >
                <input
                  ref={inspectInputRef}
                  type="file"
                  accept=".png,image/png"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleInspectFileSelect(f);
                    e.target.value = '';
                  }}
                />
                <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
                  <div className="flex items-center gap-3.5">
                    <div className="p-2.5 rounded-xl bg-[#11110F] border border-border-subtle text-accent">
                      <FileImage className="w-5 h-5" />
                    </div>
                    <div>
                      <p className="text-xs font-semibold text-text-primary">
                        {inspectFileName
                          ? `Selected: ${inspectFileName}`
                          : 'Drop a PNG file here or click to inspect'}
                      </p>
                      <p className="text-[11px] text-text-muted mt-0.5">
                        Reads ComfyUI prompt graphs, A1111 parameters, and Forge metadata chunks
                      </p>
                    </div>
                  </div>
                  <span className="px-3 py-1.5 rounded-lg bg-[#11110F] border border-border-subtle text-[11px] font-mono text-accent shrink-0">
                    {isInspecting ? 'Inspecting...' : 'Choose .png'}
                  </span>
                </div>
              </div>

              {inspectError && (
                <div className="p-3 rounded-xl bg-status-error/15 border border-status-error/40 text-xs text-status-error flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{inspectError}</span>
                </div>
              )}

              {isInspecting ? (
                <div className="py-12 flex flex-col items-center justify-center space-y-2 text-text-muted">
                  <div className="w-6 h-6 border-2 border-accent border-t-transparent rounded-full animate-spin" />
                  <span className="font-mono text-xs">Parsing PNG chunks...</span>
                </div>
              ) : inspectResult ? (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                  {/* Thumbnail + Quick Stats */}
                  <div className="lg:col-span-4 space-y-3">
                    {inspectPreviewUrl && (
                      <div className="p-2 rounded-xl bg-[#11110F] border border-border-subtle flex items-center justify-center">
                        <img
                          src={inspectPreviewUrl}
                          alt={inspectFileName || 'Inspected PNG'}
                          className="max-h-56 w-auto object-contain rounded-lg"
                        />
                      </div>
                    )}

                    <div className="p-3 rounded-xl bg-surface-elevated border border-border-subtle space-y-2 font-mono text-[11px]">
                      <div className="flex items-center justify-between">
                        <span className="text-text-dim">Format</span>
                        <span className="text-text-primary font-semibold">
                          {inspectResult.format} • {inspectResult.width} × {inspectResult.height}
                        </span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-text-dim">Metadata</span>
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                            inspectResult.has_metadata
                              ? 'bg-status-success/15 text-status-success border-status-success/30'
                              : 'bg-[#11110F] text-text-dim border-border-subtle'
                          }`}
                        >
                          {inspectResult.has_metadata ? 'Metadata Found' : 'No Embedded Metadata'}
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={handleSendParametersToForm}
                      className="w-full py-2.5 px-4 rounded-xl bg-accent text-background hover:bg-accent-hover text-xs font-semibold flex items-center justify-center gap-2 transition-colors shadow-sm"
                    >
                      <Send className="w-3.5 h-3.5" />
                      <span>Send Parameters to Form</span>
                    </button>
                  </div>

                  {/* Extracted Fields & Raw Chunks */}
                  <div className="lg:col-span-8 space-y-4">
                    {/* Prompt */}
                    <div className="p-3.5 rounded-xl bg-surface-elevated border border-border-subtle space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-mono uppercase tracking-wider text-text-dim font-semibold">
                          Positive Prompt
                        </span>
                        {inspectResult.prompt && (
                          <button
                            type="button"
                            onClick={handleCopyInspectedPrompt}
                            className="text-[11px] text-accent hover:underline flex items-center gap-1"
                          >
                            {copiedPrompt ? (
                              <Check className="w-3 h-3 text-status-success" />
                            ) : (
                              <Copy className="w-3 h-3" />
                            )}
                            <span>{copiedPrompt ? 'Copied' : 'Copy'}</span>
                          </button>
                        )}
                      </div>
                      <p className="text-xs text-text-primary font-mono whitespace-pre-wrap break-words leading-relaxed">
                        {inspectResult.prompt ?? (
                          <span className="text-text-dim italic">Not present in PNG metadata</span>
                        )}
                      </p>
                    </div>

                    {/* Negative Prompt */}
                    <div className="p-3.5 rounded-xl bg-surface-elevated border border-border-subtle space-y-1.5">
                      <span className="block text-[10px] font-mono uppercase tracking-wider text-text-dim font-semibold">
                        Negative Prompt
                      </span>
                      <p className="text-xs text-text-muted font-mono whitespace-pre-wrap break-words leading-relaxed">
                        {inspectResult.negative_prompt ?? (
                          <span className="text-text-dim italic">Not present in PNG metadata</span>
                        )}
                      </p>
                    </div>

                    {/* Parameter Grid */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 font-mono text-[11px]">
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          Model
                        </span>
                        <span
                          className="text-text-primary font-medium truncate block mt-0.5"
                          title={inspectResult.model || undefined}
                        >
                          {inspectResult.model ?? '—'}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          Dimensions
                        </span>
                        <span className="text-accent font-semibold block mt-0.5">
                          {inspectResult.width} × {inspectResult.height}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          Sampler
                        </span>
                        <span className="text-text-primary font-medium truncate block mt-0.5">
                          {inspectResult.sampler ?? '—'}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          Steps
                        </span>
                        <span className="text-text-primary font-medium block mt-0.5">
                          {inspectResult.steps ?? '—'}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          CFG Scale
                        </span>
                        <span className="text-text-primary font-medium block mt-0.5">
                          {inspectResult.cfg_scale ?? '—'}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-xl bg-surface-elevated border border-border-subtle">
                        <span className="block text-[10px] font-sans uppercase text-text-dim">
                          Seed
                        </span>
                        <span className="text-text-primary font-medium block mt-0.5">
                          {inspectResult.seed ?? '—'}
                        </span>
                      </div>
                    </div>

                    {/* Collapsible Raw Chunks Viewer */}
                    <div className="rounded-xl bg-[#11110F] border border-border-subtle overflow-hidden">
                      <button
                        type="button"
                        onClick={() => setRawChunksOpen((prev) => !prev)}
                        className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs bg-surface-elevated/40 hover:bg-surface-elevated/70 transition-colors"
                      >
                        <span className="flex items-center gap-2 font-mono text-[11px] text-text-muted">
                          <Info className="w-3.5 h-3.5 text-accent" />
                          <span>raw_chunks ({rawChunkEntries.length})</span>
                        </span>
                        {rawChunksOpen ? (
                          <ChevronUp className="w-4 h-4 text-text-muted" />
                        ) : (
                          <ChevronDown className="w-4 h-4 text-text-muted" />
                        )}
                      </button>

                      {rawChunksOpen && (
                        <div className="p-3.5 border-t border-border-subtle space-y-2.5 max-h-56 overflow-y-auto">
                          {rawChunkEntries.length === 0 ? (
                            <p className="text-[11px] font-mono text-text-dim">
                              No raw PNG text chunks found.
                            </p>
                          ) : (
                            rawChunkEntries.map(([key, value]) => (
                              <div
                                key={key}
                                className="p-2.5 rounded-lg bg-surface border border-border-subtle space-y-1"
                              >
                                <span className="block text-[10px] font-mono font-semibold text-accent">
                                  {key}
                                </span>
                                <pre className="text-[11px] font-mono text-text-muted whitespace-pre-wrap break-all">
                                  {value}
                                </pre>
                              </div>
                            ))
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-12 text-center text-text-dim space-y-2">
                  <FileImage className="w-8 h-8 text-accent/60 mx-auto" />
                  <p className="text-xs font-medium text-text-muted">
                    No PNG Inspected Yet
                  </p>
                  <p className="text-[11px] max-w-md mx-auto leading-relaxed">
                    Drop any Forge Studio, ComfyUI, or Automatic1111 PNG above to inspect embedded
                    prompts, sampler settings, and raw PNG chunks.
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
