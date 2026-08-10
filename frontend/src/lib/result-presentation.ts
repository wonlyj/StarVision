import type { ModuleName } from './module-contract';
import type { ModelTestResult, ResultAnnotation as LegacyAnnotation } from './model-test';

export interface ResultMetric {
  label: string;
  value: string | number;
}

export type ResultAnnotation = LegacyAnnotation;

export interface ResultArtifact {
  artifact_id: string;
  kind: string;
  media_type?: string;
  width?: number;
  height?: number;
}

/** One browser-safe, normalized Worker result from the v1 task snapshot. */
export interface ModuleResult {
  module_name: ModuleName;
  status: string;
  summary: string;
  data: Record<string, unknown>;
  artifacts: ResultArtifact[];
  step_id?: string;
  schema_version?: string;
}

export interface TopKItem {
  label: string;
  confidence?: number;
}

export interface ClassStatistic {
  label: string;
  pixels?: number;
  ratio?: number;
  [key: string]: unknown;
}

/** Display-only model result contract shared by all eight modules. */
export interface ResultPresentation {
  module: ModuleName;
  status?: string;
  summary?: string;
  text?: string;
  maskUrl?: string;
  /** @deprecated Use maskUrl. Kept until the evidence preview migrates. */
  maskDataUrl?: string;
  metrics?: ResultMetric[];
  annotations?: ResultAnnotation[];
  topK?: TopKItem[];
  classStatistics?: ClassStatistic[];
  artifacts?: ResultArtifact[];
  inferenceTimeMs?: number;
}

/**
 * Convert a Worker result into safe display data. Artifact URLs are intentionally
 * constructed from an artifact identifier rather than trusting a server-supplied
 * path, so the browser only ever requests the authorized v1 content endpoint.
 */
export function toResultPresentation(result: ModuleResult, apiBaseUrl: string): ResultPresentation;
/** @deprecated Transitional compatibility for the retired local model-test API. */
export function toResultPresentation(result: ModelTestResult, apiBaseUrl?: string): ResultPresentation;
export function toResultPresentation(
  result: ModuleResult | ModelTestResult,
  apiBaseUrl = '',
): ResultPresentation {
  if (!isModuleResult(result)) return legacyPresentation(result);

  const data = result.data;
  const classStatistics = classStatisticsFrom(data);
  const mask = result.artifacts.find((artifact) => (
    artifact.kind === 'change_mask' || artifact.kind === 'segmentation_mask'
  ));

  const maskUrl = mask ? artifactContentUrl(apiBaseUrl, mask.artifact_id) : undefined;
  return compactPresentation({
    module: result.module_name,
    status: result.status,
    summary: result.summary,
    text: resultText(result.module_name, data, result.summary),
    maskUrl,
    maskDataUrl: maskUrl,
    metrics: metricsFrom(data, classStatistics),
    annotations: annotationsFrom(data),
    topK: topKFrom(data),
    classStatistics,
    artifacts: result.artifacts,
    inferenceTimeMs: numberValue(data.inference_time_ms),
  });
}

function isModuleResult(result: ModuleResult | ModelTestResult): result is ModuleResult {
  return 'module_name' in result;
}

function legacyPresentation(result: ModelTestResult): ResultPresentation {
  return compactPresentation({
    module: result.model as ModuleName,
    status: 'success',
    summary: result.text,
    text: result.text,
    maskUrl: result.mask_data_url ?? undefined,
    maskDataUrl: result.mask_data_url ?? undefined,
    metrics: result.metrics,
    annotations: result.annotations as ResultAnnotation[] | undefined,
    inferenceTimeMs: result.inference_time_ms,
  });
}

function compactPresentation(presentation: ResultPresentation): ResultPresentation {
  return {
    ...presentation,
    ...(presentation.metrics?.length ? {} : { metrics: undefined }),
    ...(presentation.annotations?.length ? {} : { annotations: undefined }),
    ...(presentation.topK?.length ? {} : { topK: undefined }),
    ...(presentation.classStatistics?.length ? {} : { classStatistics: undefined }),
    ...(presentation.artifacts?.length ? {} : { artifacts: undefined }),
  };
}

function artifactContentUrl(apiBaseUrl: string, artifactId: string): string {
  return `${apiBaseUrl.replace(/\/$/, '')}/api/v1/artifacts/${encodeURIComponent(artifactId)}/content`;
}

function resultText(moduleName: ModuleName, data: Record<string, unknown>, summary: string): string {
  if (moduleName === 'image_captioning' || moduleName === 'change_captioning') {
    return stringValue(data.caption) ?? summary;
  }
  if (moduleName === 'visual_qa') return stringValue(data.answer) ?? summary;
  if (moduleName === 'scene_classification') return stringValue(data.label) ?? summary;
  return summary;
}

function metricsFrom(data: Record<string, unknown>, classStatistics: ClassStatistic[]): ResultMetric[] {
  const metrics: ResultMetric[] = [];
  appendMetric(metrics, '置信度', data.confidence);
  appendMetric(metrics, '定位置信度', data.iou_confidence);
  appendMetric(metrics, '目标数量', data.count);
  appendMetric(metrics, 'MIoU', data.estimated_miou);

  for (const statistic of classStatistics) {
    if (statistic.pixels !== undefined) metrics.push({ label: `${statistic.label} 像素`, value: statistic.pixels });
    if (statistic.ratio !== undefined) metrics.push({ label: `${statistic.label} 占比`, value: statistic.ratio });
  }
  return metrics;
}

function appendMetric(metrics: ResultMetric[], label: string, rawValue: unknown): void {
  const value = numberValue(rawValue);
  if (value !== undefined) metrics.push({ label, value });
}

function topKFrom(data: Record<string, unknown>): TopKItem[] {
  if (!Array.isArray(data.top_k)) return [];
  return data.top_k.flatMap((item) => {
    if (!isRecord(item) || typeof item.label !== 'string') return [];
    const confidence = numberValue(item.confidence);
    return [{ label: item.label, ...(confidence === undefined ? {} : { confidence }) }];
  });
}

function classStatisticsFrom(data: Record<string, unknown>): ClassStatistic[] {
  const rawStatistics = Array.isArray(data.class_statistics)
    ? data.class_statistics
    : Array.isArray(data.classes)
      ? data.classes
      : [];
  return rawStatistics.flatMap((item) => {
    if (!isRecord(item)) return [];
    const label = stringValue(item.label) ?? stringValue(item.class_name) ?? stringValue(item.name);
    if (!label) return [];
    const pixels = numberValue(item.pixels) ?? numberValue(item.pixel_count);
    const ratio = numberValue(item.ratio) ?? numberValue(item.proportion);
    return [{ label, ...(pixels === undefined ? {} : { pixels }), ...(ratio === undefined ? {} : { ratio }) }];
  });
}

/** Use only explicit backend geometry; never manufacture annotations from labels or counts. */
function annotationsFrom(data: Record<string, unknown>): ResultAnnotation[] {
  const annotations = Array.isArray(data.annotations)
    ? data.annotations.flatMap(annotationFrom)
    : [];
  if (annotations.length) return annotations;

  const box = xyxyBoxValue(data.bbox) ?? xywhBoxValue(data.box);
  if (box) return [{ label: '', box }];
  const point = pointValue(data.point);
  if (point) return [{ label: '', point }];
  return detectionAnnotations(data.detection_details);
}

function annotationFrom(raw: unknown): ResultAnnotation[] {
  if (!isRecord(raw)) return [];
  const box = xywhBoxValue(raw.box) ?? xyxyBoxValue(raw.bbox);
  const point = pointValue(raw.point);
  if (!box && !point) return [];
  const label = stringValue(raw.label) ?? '';
  const imageIndex = numberValue(raw.image_index);
  return [{
    label,
    ...(imageIndex === undefined ? {} : { imageIndex }),
    ...(box === undefined ? {} : { box }),
    ...(point === undefined ? {} : { point }),
  }];
}

function detectionAnnotations(value: unknown): ResultAnnotation[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (!isRecord(item)) return [];
    const box = xyxyBoxValue(item.bbox);
    return box ? [{ label: '', box }] : [];
  });
}

function xywhBoxValue(value: unknown): [number, number, number, number] | undefined {
  if (!isFiniteQuad(value)) return undefined;
  const [x, y, width, height] = value;
  return width > 0 && height > 0 ? [x, y, width, height] : undefined;
}

function xyxyBoxValue(value: unknown): [number, number, number, number] | undefined {
  if (!isFiniteQuad(value)) return undefined;
  const [x1, y1, x2, y2] = value;
  const width = x2 - x1;
  const height = y2 - y1;
  return width > 0 && height > 0 ? [x1, y1, width, height] : undefined;
}

function isFiniteQuad(value: unknown): value is [number, number, number, number] {
  return Array.isArray(value)
    && value.length === 4
    && value.every((item) => typeof item === 'number' && Number.isFinite(item));
}

function pointValue(value: unknown): [number, number] | undefined {
  return Array.isArray(value) && value.length === 2 && value.every((item) => typeof item === 'number' && Number.isFinite(item))
    ? value as [number, number]
    : undefined;
}

function stringValue(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value : undefined;
}

function numberValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
