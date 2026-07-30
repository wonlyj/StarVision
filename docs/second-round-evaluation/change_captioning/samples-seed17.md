# change_captioning seed17 真实推理样本对

以下样本均来自本次真实权重推理；图像路径相对项目根目录。

## 样本 1: `test_000166.png`

```json
{
  "id": "test_000166.png",
  "inference_time_ms": 6998.403,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000166.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000166.png"
  },
  "ground_truth": [
    "there is no difference .",
    "the two scenes seem identical .",
    "the scene is the same as before .",
    "no change has occurred .",
    "almost nothing has changed ."
  ],
  "prediction": "the scene is the same as before ."
}
```

## 样本 2: `test_000211.png`

```json
{
  "id": "test_000211.png",
  "inference_time_ms": 1463.913,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000211.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000211.png"
  },
  "ground_truth": [
    "two completed villas are constructed at the bottom left corner .",
    "two buildings replace trees in the bottom left corner .",
    "several buildings have been built in the corner of the scene .",
    "two buildings are surrounded by forests .",
    "two houses show up in the forest ."
  ],
  "prediction": "two houses appear in the lower-left corner of the scene ."
}
```

## 样本 3: `test_000265.png`

```json
{
  "id": "test_000265.png",
  "inference_time_ms": 1261.986,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000265.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000265.png"
  },
  "ground_truth": [
    "some trees on the left are removed and a row of buildings appear on the right .",
    "some trees are removed and buildings appear in the right .",
    "a row of villas has been built at the edge of the scene .",
    "a row of houses appears on the right of the scene .",
    "most of the plants have been replaced by desert and a row of houses ."
  ],
  "prediction": "a row of houses is built in the woods ."
}
```

## 样本 4: `test_000304.png`

```json
{
  "id": "test_000304.png",
  "inference_time_ms": 1044.606,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000304.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000304.png"
  },
  "ground_truth": [
    "a ring of houses appears surrounding the square .",
    "some villas are built around the road .",
    "several villas have been built beside the road .",
    "some houses are built in a circle .",
    "some houses show up around a road ."
  ],
  "prediction": "some houses are built along the road ."
}
```

## 样本 5: `test_000326.png`

```json
{
  "id": "test_000326.png",
  "inference_time_ms": 1380.657,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000326.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000326.png"
  },
  "ground_truth": [
    "many buildings are scattered on the bareland .",
    "the road on the left is rebuilt into a road with villas neatly built along and the trees on the left are replaced by some buildings .",
    "many villas are constructed beside the road .",
    "some houses are built near the corner of the road .",
    "few separate houses appear in the desert and the road is reconstructed ."
  ],
  "prediction": "a road with houses built along appears in the desert ."
}
```

## 样本 6: `test_000455.png`

```json
{
  "id": "test_000455.png",
  "inference_time_ms": 1705.53,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000455.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000455.png"
  },
  "ground_truth": [
    "a road runs across a residential area in place of the trees .",
    "most plants are removed and a cross road with villas neatly built along appears .",
    "the vegetation has been removed and a road with many villas on both sides of it has been constructed .",
    "forests are removed and a residential area has been built .",
    "rows of buildings and roads replace the forest ."
  ],
  "prediction": "trees are removed and a turning road with villas built along appears ."
}
```

## 样本 7: `test_000654.png`

```json
{
  "id": "test_000654.png",
  "inference_time_ms": 1465.577,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000654.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000654.png"
  },
  "ground_truth": [
    "a residential area with many houses and roads appears .",
    "many detached houses and roads appear on the bareland .",
    "residential area with several houses and roads are built .",
    "several buildings and a t-shaped road and a road appear .",
    "a large residential area with several roads and many houses has appeared on bareland ."
  ],
  "prediction": "many houses are built along the road in the open space ."
}
```

## 样本 8: `test_000676.png`

```json
{
  "id": "test_000676.png",
  "inference_time_ms": 1457.271,
  "input": {
    "image_t1": "datasets/Levir-CC-dataset/images/test/A/test_000676.png",
    "image_t2": "datasets/Levir-CC-dataset/images/test/B/test_000676.png"
  },
  "ground_truth": [
    "three houses appear along the roads and a building with a parking lot is built on the bottom side of the scene .",
    "some detached houses are constructed beside the road on the bareland .",
    "some constructions have been built .",
    "three buildings have been built and a road appears and a building appears on the lower-right .",
    "a parking lot and several houses are built on bareland ."
  ],
  "prediction": "a parking lot is built at the bottom of the scene ."
}
```
