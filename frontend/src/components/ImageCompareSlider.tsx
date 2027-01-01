import React, { useRef, useState } from 'react';
import { ChevronsLeftRight } from 'lucide-react';

interface ImageCompareSliderProps {
  sourceUrl: string;
  resultUrl: string;
  alt?: string;
  zoomMode?: 'contain' | 'cover';
  initialPosition?: number;
}

const clampPosition = (value: number): number => Math.min(100, Math.max(0, value));

export const ImageCompareSlider: React.FC<ImageCompareSliderProps> = ({
  sourceUrl,
  resultUrl,
  alt = 'Generated result comparison',
  zoomMode = 'contain',
  initialPosition = 50,
}) => {
  const [position, setPosition] = useState<number>(() => clampPosition(initialPosition));
  const [isDragging, setIsDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const updateFromClientX = (clientX: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(clampPosition(pct));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    setIsDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setPosition((prev) => clampPosition(Math.round((prev - step) * 10) / 10));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setPosition((prev) => clampPosition(Math.round((prev + step) * 10) / 10));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setPosition(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setPosition(100);
    }
  };

  const fitClass = zoomMode === 'cover' ? 'object-cover' : 'object-contain';

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      className="relative max-h-full max-w-full flex items-center justify-center rounded-xl overflow-hidden shadow-2xl border border-border-subtle bg-background select-none touch-none cursor-ew-resize"
    >
      {/* Base layer: Generated Result */}
      <img
        src={resultUrl}
        alt={alt}
        draggable={false}
        className={`block max-h-[calc(100vh-230px)] max-w-full pointer-events-none select-none ${
          zoomMode === 'cover' ? 'w-full h-full object-cover' : 'object-contain'
        }`}
      />

      {/* Clipped overlay layer: Source Image */}
      <img
        src={sourceUrl}
        alt="Source reference"
        draggable={false}
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        className={`absolute inset-0 w-full h-full pointer-events-none select-none ${fitClass}`}
      />

      {/* Pill labels */}
      <span className="absolute top-3 left-3 px-2.5 py-0.5 rounded-full bg-background/85 backdrop-blur-md border border-border-subtle text-[11px] font-mono text-text-primary shadow-md pointer-events-none">
        Source
      </span>
      <span className="absolute top-3 right-3 px-2.5 py-0.5 rounded-full bg-background/85 backdrop-blur-md border border-accent/40 text-[11px] font-mono text-accent shadow-md pointer-events-none">
        Result
      </span>

      {/* Vertical split line & interactive handle */}
      <div
        style={{ left: `${position}%` }}
        className="absolute inset-y-0 -translate-x-1/2 flex flex-col items-center justify-center pointer-events-none"
      >
        <div className="w-0.5 h-full bg-accent shadow-[0_0_12px_rgba(215,168,92,0.65)]" />
        <div
          role="slider"
          tabIndex={0}
          aria-label="Before and after comparison split position"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(position)}
          onKeyDown={handleKeyDown}
          onPointerDown={(e) => {
            e.currentTarget.focus();
          }}
          className={`pointer-events-auto absolute top-1/2 -translate-y-1/2 w-8 h-8 rounded-full bg-surface-elevated/95 border border-accent text-accent shadow-xl flex items-center justify-center cursor-ew-resize transition-transform focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background ${
            isDragging ? 'scale-110' : 'hover:scale-105'
          }`}
        >
          <ChevronsLeftRight className="w-4 h-4" />
        </div>
        {isDragging && (
          <span className="absolute bottom-3 px-2 py-0.5 rounded bg-background/85 border border-border-subtle text-[10px] font-mono text-accent whitespace-nowrap">
            {Math.round(position)}%
          </span>
        )}
      </div>
    </div>
  );
};
