# Question groups

Evaluation and training read JSON lines, one group per line. A group holds one image or one video clip, the objects
shown in it, and one or more questions about these objects (variants of the same question, such as reordered or added
options, are questions of the same group).

```json
{
  "group_id": "refcoco_val_8210",
  "modality": "image",
  "evidence": {
    "path": "coco/train2014/COCO_train2014_000000140667.jpg",
    "regions": {
      "p0": {"bbox": [358.0, 0.0, 264.0, 523.0], "frame": null},
      "p3": {"bbox": [114.0, 291.0, 125.0, 232.0], "frame": null}
    }
  },
  "questions": [
    {
      "id": "refcoco_val_8210/base",
      "variant": "base",
      "input": {
        "query": "guy wearing staff shirt. Select every offered object that this describes or asks for; select none if no offered object does.",
        "query_regions": {},
        "choices": [{"id": "p3", "region": "p3"}, {"id": "p0", "region": "p0"}]
      },
      "gold": {"answer": ["p0"]}
    }
  ]
}
```

- `evidence.path` is relative to `--root`. For a video, `path` is a video file and `evidence` also holds `start_frame`,
  `end_frame` and `fps`; 8 frames are sampled uniformly between `start_frame` and `end_frame`.
- `regions` are boxes `[x, y, w, h]` in pixels. `frame` is `null` for an image and the frame number of the box for a
  video; it must be one of the sampled frame numbers.
- `query_regions` maps a reference label used in the query (for example `A`) to a region.
- `choices` are visual options (`{"id", "region"}`) or text options (`{"id", "text"}`). `gold.answer` lists the ids of
  the correct options, sorted; it may be empty for visual options.
- Visual options are selected when P(yes) ≥ 0.5; for text options the most probable one is selected.
