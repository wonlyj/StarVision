import { describe, expect, it } from 'vitest';
import { toResultPresentation } from './result-presentation';

describe('toResultPresentation', () => {
  it('maps an eight-module change detector result and turns its authorized mask into a content URL', () => {
    expect(toResultPresentation({
      module_name: 'change_detection',
      status: 'success',
      summary: '变化检测完成，已生成变化掩膜。',
      data: { estimated_miou: 0.82 },
      artifacts: [{ artifact_id: 'art_change_1', kind: 'change_mask', media_type: 'image/png' }],
    }, 'http://127.0.0.1:8000/')).toEqual(expect.objectContaining({
      module: 'change_detection',
      text: '变化检测完成，已生成变化掩膜。',
      maskUrl: 'http://127.0.0.1:8000/api/v1/artifacts/art_change_1/content',
      metrics: [{ label: 'MIoU', value: 0.82 }],
    }));
  });

  it('uses caption or answer as the primary text while retaining the backend summary as fallback', () => {
    expect(toResultPresentation({
      module_name: 'image_captioning',
      status: 'success',
      summary: '生成影像描述。',
      data: { caption: '港区与水域相邻。' },
      artifacts: [],
    }, 'http://api.example')).toMatchObject({
      module: 'image_captioning',
      text: '港区与水域相邻。',
      summary: '生成影像描述。',
    });

    expect(toResultPresentation({
      module_name: 'visual_qa',
      status: 'success',
      summary: '完成视觉问答。',
      data: { answer: '图中有两艘船。', confidence: 0.91 },
      artifacts: [],
    }, 'http://api.example')).toMatchObject({
      module: 'visual_qa',
      text: '图中有两艘船。',
      metrics: [{ label: '置信度', value: 0.91 }],
    });
  });

  it('keeps only annotations returned by a grounding or counting module', () => {
    const presentation = toResultPresentation({
      module_name: 'visual_grounding',
      status: 'success',
      summary: '已完成目标定位。',
      data: { bbox: [0.1, 0.2, 0.3, 0.4], confidence: 0.8 },
      artifacts: [],
    }, 'http://api.example');

    expect(presentation.annotations?.[0]?.box?.[0]).toBeCloseTo(0.1);
    expect(presentation.annotations?.[0]?.box?.[1]).toBeCloseTo(0.2);
    expect(presentation.annotations?.[0]?.box?.[2]).toBeCloseTo(0.2);
    expect(presentation.annotations?.[0]?.box?.[3]).toBeCloseTo(0.2);
    expect(toResultPresentation({
      module_name: 'object_counting',
      status: 'success',
      summary: '目标计数完成。',
      data: { count: 3 },
      artifacts: [],
    }, 'http://api.example').annotations).toBeUndefined();
  });

  it('maps scene top-k and segmentation class statistics without inventing visual regions', () => {
    const scene = toResultPresentation({
      module_name: 'scene_classification',
      status: 'success',
      summary: '场景分类完成。',
      data: {
        label: 'harbor',
        confidence: 0.95,
        top_k: [{ label: 'harbor', confidence: 0.95 }, { label: 'airport', confidence: 0.03 }],
      },
      artifacts: [],
    }, 'http://api.example');

    expect(scene.text).toBe('harbor');
    expect(scene.topK).toEqual([{ label: 'harbor', confidence: 0.95 }, { label: 'airport', confidence: 0.03 }]);

    const segmentation = toResultPresentation({
      module_name: 'semantic_segmentation',
      status: 'success',
      summary: '语义分割完成。',
      data: { class_statistics: [{ label: 'building', pixels: 123, ratio: 0.25 }] },
      artifacts: [{ artifact_id: 'art_seg_1', kind: 'segmentation_mask', media_type: 'image/png' }],
    }, 'http://api.example');

    expect(segmentation.maskUrl).toBe('http://api.example/api/v1/artifacts/art_seg_1/content');
    expect(segmentation.classStatistics).toEqual([{ label: 'building', pixels: 123, ratio: 0.25 }]);
    expect(segmentation.annotations).toBeUndefined();
  });

  it('maps the semantic segmentation worker classes payload into class statistics and metrics', () => {
    const segmentation = toResultPresentation({
      module_name: 'semantic_segmentation',
      status: 'success',
      summary: '语义分割完成。',
      data: { classes: [{ class_id: 2, label: 'building', pixel_count: 512, ratio: 0.25 }] },
      artifacts: [],
    }, 'http://api.example');

    expect(segmentation.classStatistics).toEqual([{ label: 'building', pixels: 512, ratio: 0.25 }]);
    expect(segmentation.metrics).toEqual(expect.arrayContaining([
      { label: 'building 像素', value: 512 },
      { label: 'building 占比', value: 0.25 },
    ]));
  });

  it('maps changed-object metrics and pixel-space bbox lists using the returned mask dimensions', () => {
    const detection = toResultPresentation({
      module_name: 'change_detection',
      status: 'success',
      summary: '变化检测完成。',
      data: {
        change_mask_data: { mask_array_shape: [100, 200] },
        changed_objects: [{
          class_name: 'building',
          count: 2,
          bbox_list: [[20, 10, 80, 50]],
          total_area_pixels: 2400,
        }],
      },
      artifacts: [],
    }, 'http://api.example');

    expect(detection.metrics).toEqual(expect.arrayContaining([
      { label: 'building 变化目标', value: 2 },
      { label: 'building 变化像素', value: 2400 },
    ]));
    expect(detection.annotations?.[0]?.label).toBe('building');
    expect(detection.annotations?.[0]?.box?.[0]).toBeCloseTo(0.1);
    expect(detection.annotations?.[0]?.box?.[1]).toBeCloseTo(0.1);
    expect(detection.annotations?.[0]?.box?.[2]).toBeCloseTo(0.3);
    expect(detection.annotations?.[0]?.box?.[3]).toBeCloseTo(0.4);
  });

  it('treats a unit-sized changed-object bbox as pixels when mask dimensions are present', () => {
    const detection = toResultPresentation({
      module_name: 'change_detection',
      status: 'success',
      summary: '变化检测完成。',
      data: {
        change_mask_data: { mask_array_shape: [100, 200] },
        changed_objects: [{ class_name: 'road', count: 1, bbox_list: [[0, 0, 1, 1]] }],
      },
      artifacts: [],
    }, 'http://api.example');

    expect(detection.annotations?.[0]?.box?.[0]).toBeCloseTo(0);
    expect(detection.annotations?.[0]?.box?.[1]).toBeCloseTo(0);
    expect(detection.annotations?.[0]?.box?.[2]).toBeCloseTo(0.005);
    expect(detection.annotations?.[0]?.box?.[3]).toBeCloseTo(0.01);
  });

  it('ignores changed-object bbox lists when the backend does not provide mask dimensions', () => {
    const detection = toResultPresentation({
      module_name: 'change_detection',
      status: 'success',
      summary: '变化检测完成。',
      data: { changed_objects: [{ class_name: 'road', count: 1, bbox_list: [[0, 0, 1, 1]] }] },
      artifacts: [],
    }, 'http://api.example');

    expect(detection.annotations).toBeUndefined();
  });

  it('preserves a visual QA refusal instead of presenting it as a normal answer', () => {
    const qa = toResultPresentation({
      module_name: 'visual_qa',
      status: 'success',
      summary: '模型拒绝回答。',
      data: { answer: '无法从当前影像可靠判断。', refusal: true, confidence: 0.2 },
      artifacts: [],
    }, 'http://api.example');

    expect(qa.refusal).toBe(true);
    expect(qa.text).toBe('无法从当前影像可靠判断。');
  });

  it('converts normalized xyxy counting detections into evidence boxes without creating absent detections', () => {
    const counting = toResultPresentation({
      module_name: 'object_counting',
      status: 'success',
      summary: '目标计数完成。',
      data: {
        count: 1,
        detection_details: [{ bbox: [0.1, 0.2, 0.5, 0.7], confidence: 0.88 }],
      },
      artifacts: [],
    }, 'http://api.example');

    expect(counting.annotations?.[0]?.box?.[0]).toBeCloseTo(0.1);
    expect(counting.annotations?.[0]?.box?.[1]).toBeCloseTo(0.2);
    expect(counting.annotations?.[0]?.box?.[2]).toBeCloseTo(0.4);
    expect(counting.annotations?.[0]?.box?.[3]).toBeCloseTo(0.5);
    expect(counting.annotations).toHaveLength(1);
  });

  it('converts visual grounding xyxy output into the xywh coordinates required by the evidence layer', () => {
    const grounding = toResultPresentation({
      module_name: 'visual_grounding',
      status: 'success',
      summary: '已完成目标定位。',
      data: { bbox: [0.2, 0.1, 0.8, 0.6], iou_confidence: 0.9 },
      artifacts: [],
    }, 'http://api.example');

    expect(grounding.annotations?.[0]?.box?.[0]).toBeCloseTo(0.2);
    expect(grounding.annotations?.[0]?.box?.[1]).toBeCloseTo(0.1);
    expect(grounding.annotations?.[0]?.box?.[2]).toBeCloseTo(0.6);
    expect(grounding.annotations?.[0]?.box?.[3]).toBeCloseTo(0.5);
  });

  it('ignores non-positive xyxy boxes while retaining explicitly returned annotations', () => {
    const counting = toResultPresentation({
      module_name: 'object_counting',
      status: 'success',
      summary: '目标计数完成。',
      data: {
        detection_details: [{ bbox: [0.3, 0.4, 0.3, 0.8], confidence: 0.88 }],
        annotations: [{ label: '后端标注', box: [0.1, 0.2, 0.3, 0.4] }],
      },
      artifacts: [],
    }, 'http://api.example');

    expect(counting.annotations).toEqual([{ label: '后端标注', box: [0.1, 0.2, 0.3, 0.4] }]);
    expect(toResultPresentation({
      module_name: 'object_counting',
      status: 'success',
      summary: '目标计数完成。',
      data: { detection_details: [{ bbox: [0.3, 0.4, 0.3, 0.8], confidence: 0.88 }] },
      artifacts: [],
    }, 'http://api.example').annotations).toBeUndefined();
  });

  it.each([
    'change_detection',
    'change_captioning',
    'image_captioning',
    'visual_qa',
    'visual_grounding',
    'object_counting',
    'scene_classification',
    'semantic_segmentation',
  ] as const)('accepts the normalized contract for %s', (module_name) => {
    expect(toResultPresentation({
      module_name,
      status: 'success',
      summary: '模块完成。',
      data: {},
      artifacts: [],
    }, 'http://api.example').module).toBe(module_name);
  });
});
