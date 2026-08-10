import { useEffect, useState } from 'react';
import { localAssets } from '../assets';
import type { EvidenceMode } from '../lib/home-task';
import type { ResultAnnotation } from '../lib/model-test';
import type { ResultPresentation } from '../lib/result-presentation';

export type EvidenceSlots = [File | null, File | null];

interface EvidencePreviewProps {
  evidenceMode: EvidenceMode;
  slots: EvidenceSlots;
  presentation?: ResultPresentation | null;
  onSelectSlot: (index: 0 | 1) => void;
  onRemoveSlot?: (index: 0 | 1) => void;
}

function AnnotationLayer({ annotation }: { annotation: ResultAnnotation }) {
  if (annotation.box) {
    const [x, y, width, height] = annotation.box;
    return <span className="evidence-annotation-box" aria-label={annotation.label} style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${width * 100}%`, height: `${height * 100}%` }} />;
  }
  if (annotation.point) {
    const [x, y] = annotation.point;
    return <span className="evidence-annotation-point" aria-label={annotation.label} style={{ left: `${x * 100}%`, top: `${y * 100}%` }} />;
  }
  return null;
}

function ImageFrame({
  file,
  label,
  annotations,
  maskDataUrl,
  onSelect,
  onRemove,
}: {
  file: File;
  label: string;
  annotations: ResultAnnotation[];
  maskDataUrl?: string;
  onSelect: () => void;
  onRemove?: () => void;
}) {
  const [url, setUrl] = useState('');
  const [previewFailed, setPreviewFailed] = useState(false);

  useEffect(() => {
    setPreviewFailed(false);
    if (typeof URL.createObjectURL !== 'function') return undefined;
    const nextUrl = URL.createObjectURL(file);
    setUrl(nextUrl);
    return () => URL.revokeObjectURL(nextUrl);
  }, [file]);

  return <figure className="evidence-image-frame">
    <div className="evidence-image-viewport">
      {url && !previewFailed ? <img src={url} alt={`${label}输入影像`} onError={() => setPreviewFailed(true)} /> : <div className="evidence-image-fallback"><span>当前浏览器无法直接预览此文件</span><small>{file.name}</small></div>}
      {maskDataUrl ? <img className="evidence-mask" src={maskDataUrl} alt="变化检测掩膜" /> : null}
      {annotations.map((annotation, index) => <AnnotationLayer key={`${annotation.label}-${index}`} annotation={annotation} />)}
    </div>
    <figcaption><b>{label}</b><span>{file.name}</span><div className="evidence-frame-actions"><button type="button" onClick={onSelect}>更换</button>{onRemove ? <button type="button" onClick={onRemove} aria-label={`移除${label}`}>移除</button> : null}</div></figcaption>
  </figure>;
}

function EmptyFrame({ label, onSelect }: { label: string; onSelect: () => void }) {
  return <figure className="evidence-image-frame evidence-empty-frame">
    <button type="button" className="evidence-empty-action" onClick={onSelect} aria-label={`上传${label}`}>
      <img className="drop-zone-target" src={localAssets.uploadIcon} alt="" />
      <b>{label}</b><span>待上传</span><em>选择文件</em>
    </button>
  </figure>;
}

export function EvidencePreview({ evidenceMode, slots, presentation, onSelectSlot, onRemoveSlot }: EvidencePreviewProps) {
  const temporal = evidenceMode === 'temporal';
  const maskUrl = controlledContentUrl(presentation?.maskUrl);
  const visibleSlots: Array<[File | null, string, 0 | 1]> = temporal
    ? [[slots[0], '前时相', 0], [slots[1], '后时相', 1]]
    : [[slots[0], '输入影像', 0]];
  const maskImageIndex = temporal ? 1 : 0;

  return <section className={`evidence-preview evidence-preview--${temporal ? 'dual' : 'single'}`} aria-label="输入影像预览">
    <header className="evidence-preview-header">
      <div><small>已加载证据</small><strong>{temporal ? '双时相输入影像' : '输入影像'}</strong></div>
    </header>
    <div className="evidence-preview-images">
      {visibleSlots.map(([file, label, index]) => file ? <ImageFrame
        key={index}
        file={file}
        label={label}
        annotations={(presentation?.annotations ?? []).filter((annotation) => (annotation.imageIndex ?? (temporal ? -1 : 0)) === index)}
        maskDataUrl={maskUrl && index === maskImageIndex ? maskUrl : undefined}
        onSelect={() => onSelectSlot(index)}
        onRemove={onRemoveSlot ? () => onRemoveSlot(index) : undefined}
      /> : <EmptyFrame key={index} label={label} onSelect={() => onSelectSlot(index)} />)}
    </div>
    {maskUrl && <p className="evidence-layer-label">变化掩膜</p>}
  </section>;
}

function controlledContentUrl(value: string | undefined): string | undefined {
  if (!value) return undefined;
  try {
    const url = new URL(value, 'http://starvision.local');
    const isContentEndpoint = /^\/api\/v1\/(?:assets|artifacts)\/[^/]+\/content$/.test(url.pathname);
    const isHttp = url.protocol === 'http:' || url.protocol === 'https:';
    return isHttp && !url.username && !url.password && !url.search && !url.hash && isContentEndpoint ? value : undefined;
  } catch {
    return undefined;
  }
}
