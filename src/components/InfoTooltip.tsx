import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Info } from 'lucide-react';

interface TooltipCoords {
  top: number;
  left: number;
  placement: 'top' | 'bottom';
  arrowLeft: number;
}

export interface SettingTipProps {
  title?: string;
  tip: string;
  hint?: string;
  children: React.ReactNode;
  className?: string;
  block?: boolean;
}

const TOOLTIP_MAX_WIDTH = 292;
const VIEWPORT_MARGIN = 12;

export const SettingTip: React.FC<SettingTipProps> = ({
  title,
  tip,
  hint,
  children,
  className = '',
  block = false,
}) => {
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<TooltipCoords | null>(null);

  const computeCoords = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const estimatedW = Math.min(TOOLTIP_MAX_WIDTH, vw - VIEWPORT_MARGIN * 2);
    const centerX = rect.left + rect.width / 2;
    const clampedLeft = Math.max(
      VIEWPORT_MARGIN,
      Math.min(vw - estimatedW - VIEWPORT_MARGIN, centerX - estimatedW / 2)
    );
    const arrowLeft = Math.max(14, Math.min(estimatedW - 14, centerX - clampedLeft));

    // Prefer above trigger; flip below if near the top edge of viewport
    const preferTop = rect.top > 135;
    setCoords({
      top: preferTop ? rect.top - 8 : rect.bottom + 8,
      left: clampedLeft,
      placement: preferTop ? 'top' : 'bottom',
      arrowLeft,
    });
  }, []);

  const handleOpen = useCallback(() => {
    computeCoords();
    setOpen(true);
  }, [computeCoords]);

  const handleClose = useCallback(() => {
    setOpen(false);
  }, []);

  useEffect(() => {
    if (!open) return;
    const onScrollOrResize = () => setOpen(false);
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('resize', onScrollOrResize);
    return () => {
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('resize', onScrollOrResize);
    };
  }, [open]);

  return (
    <span
      ref={triggerRef}
      onMouseEnter={handleOpen}
      onMouseLeave={handleClose}
      onFocus={handleOpen}
      onBlur={handleClose}
      className={`${block ? 'block' : 'inline-flex'} ${className}`}
    >
      {children}
      {open &&
        coords &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            role="tooltip"
            style={{
              position: 'fixed',
              top: coords.top,
              left: coords.left,
              width: Math.min(TOOLTIP_MAX_WIDTH, window.innerWidth - VIEWPORT_MARGIN * 2),
              transform: coords.placement === 'top' ? 'translateY(-100%)' : 'translateY(0)',
              zIndex: 9999,
            }}
            className="pointer-events-none border border-emerald-500/45 bg-[#070B11] px-3 py-2.5 text-left shadow-2xl shadow-black/80"
          >
            {/* Subtle directional notch */}
            <span
              style={{ left: coords.arrowLeft }}
              className={`absolute h-2 w-2 -translate-x-1/2 rotate-45 border-emerald-500/45 bg-[#070B11] ${
                coords.placement === 'top'
                  ? '-bottom-[5px] border-b border-r'
                  : '-top-[5px] border-l border-t'
              }`}
            />
            {title && (
              <div className="mb-1 font-mono text-[11px] font-semibold tracking-wide text-emerald-300">
                {title}
              </div>
            )}
            <p className="text-[11px] leading-relaxed text-slate-200">{tip}</p>
            {hint && (
              <p className="mt-1.5 border-t border-[#1C2633] pt-1 font-mono text-[10px] leading-snug text-amber-300/90">
                {hint}
              </p>
            )}
          </div>,
          document.body
        )}
    </span>
  );
};

interface FieldLabelProps {
  label: React.ReactNode;
  title?: string;
  tip: string;
  hint?: string;
  className?: string;
  compact?: boolean;
}

export const FieldLabel: React.FC<FieldLabelProps> = ({
  label,
  title,
  tip,
  hint,
  className = '',
  compact = false,
}) => (
  <SettingTip title={title} tip={tip} hint={hint} className={className}>
    <span
      className={`inline-flex cursor-help items-center gap-1 border-b border-dotted border-slate-600/80 transition-colors hover:border-emerald-400/70 hover:text-slate-200 ${
        compact ? 'font-mono text-[11px] text-slate-400' : 'text-xs font-medium text-slate-400'
      }`}
    >
      <span>{label}</span>
      <Info className="h-3 w-3 shrink-0 text-slate-500" />
    </span>
  </SettingTip>
);
