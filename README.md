# Objev: A Unified Object-Centric Decision Model

Kaining Ying, Henghui Ding<sup>✉</sup><br>
*Fudan University*

[![Project Page](https://img.shields.io/badge/Project-Page-514579?logo=googlechrome&logoColor=white)](https://fudancvl.github.io/robotics/objev/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](Objev.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffd21e)](https://huggingface.co/FudanCVL/Objev)
[![Objev-Bench](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Objev--Bench-ffd21e)](https://huggingface.co/datasets/FudanCVL/Objev-Bench)

![Objev](assets/teaser.png)

> **TL;DR:** One model that scores every candidate mask, box, or track in a single forward pass to select one, several, or no objects, across image referring, reasoning segmentation, video track selection, and object association.

## Release

- [x] Paper ([Objev.pdf](Objev.pdf))
- [x] Model weights for Objev-0.8B, Objev-4B and Objev-9B on [Hugging Face](https://huggingface.co/FudanCVL/Objev), under CC BY-NC-SA 4.0
- [x] Inference, evaluation and training code (Apache-2.0)
- [x] [Objev-Bench](https://huggingface.co/datasets/FudanCVL/Objev-Bench) (dev, test and the caption and association test sets), under CC BY-NC-SA 4.0

## Installation

```bash
git clone https://github.com/FudanCVL/Objev.git
cd Objev
pip install -e .
# Optional, for faster Qwen3.5 linear-attention layers on GPU
pip install flash-linear-attention causal-conv1d
```

The released models are LoRA adapters on [Qwen3.5](https://huggingface.co/Qwen) (0.8B, 4B, 9B); the base model and the Objev files are downloaded from Hugging Face on first use.

## Quick Start

Objev does not detect or segment objects. Give it the candidates of any detector, segmenter or tracker as boxes, and it returns P(yes) for every candidate, all in one forward pass.

```python
from urllib.request import urlopen
from PIL import Image
from objev import Objev

model = Objev.from_pretrained("Objev-4B").cuda().eval()   # or Objev-0.8B, Objev-9B
image = Image.open(urlopen("http://images.cocodataset.org/train2014/COCO_train2014_000000140667.jpg"))
boxes = [[114, 291, 125, 232], [211, 345, 64, 178], [358, 0, 264, 523], [358, 200, 66, 170], [0, 300, 53, 136]]  # [x, y, w, h]
question = ("guy wearing staff shirt. Select every offered object that this describes or asks for; "
            "select none if no offered object does.")
probabilities = model.score([image], question, options=[{"box": b} for b in boxes])
selected = [i for i, p in enumerate(probabilities) if p >= 0.5]   # [2]; an empty list means no target
```

The same call covers the other tasks of the paper:

```python
# Video track selection: frames in time order, each track given by its box in the last frame
model.score(frames, question, options=[{"box": b} for b in last_frame_boxes], times=[0.0, 0.5, ...])

# Association: a reference object in the first frame, candidates in the last frame
model.score(frames, "Follow the object marked A in the first frame. Which offered object in the last frame is that same object?",
            options=[{"box": b} for b in candidates], references={"A": {"box": box_a}}, times=times)

# Text options about objects: pick the most probable option
model.score([image], "What is A holding?", options=["a cup", "a phone", "nothing"], references={"A": {"box": box_a}})
```

An object may also name its frame explicitly, `{"box": [x, y, w, h], "frame": i}`. By default options refer to the last frame and references to the first. Videos are given as 8 sampled frames in the paper. [demo.py](demo.py) runs the example above.

## Evaluation

Questions are stored as groups in JSON lines ([docs/DATA.md](docs/DATA.md)). Download [Objev-Bench](https://huggingface.co/datasets/FudanCVL/Objev-Bench) and lay out the source images and videos as its dataset card describes, then evaluate a released model on 8 GPUs and summarize exact-set and group accuracy:

```bash
huggingface-cli download FudanCVL/Objev-Bench --repo-type dataset --local-dir objev-bench
torchrun --nproc-per-node 8 scripts/evaluate.py run --model Objev-4B --groups objev-bench/test.jsonl --root <media root> --out out/test
python scripts/evaluate.py summarize --groups objev-bench/test.jsonl --out out/test
```

Objev-4B reaches 64.6 exact-set and 40.1 group accuracy on the test split.

## Training

Training uses one yes/no cross-entropy term per answer option and the same group format. The released models were trained in two stages with an effective batch of 32 questions:

```bash
# Stage 1: from the Qwen3.5 backbone (16 GPUs x 2 accumulation steps)
torchrun --nproc-per-node 8 --nnodes 2 ... scripts/train.py --base Qwen/Qwen3.5-4B --groups train.jsonl --root <media root> \
    --out runs/stage1 --steps 13400 --grad-accum 2
# Stage 2: continue on questions offering every candidate of the pool (8 GPUs x 4 accumulation steps)
torchrun --nproc-per-node 8 scripts/train.py --init runs/stage1/step13400 --groups train_full_candidates.jsonl \
    --root <media root> --out runs/stage2 --steps 2000 --grad-accum 4
```

Checkpoints written by `scripts/train.py` load with `Objev.from_pretrained(<directory>)`.

## License

The code is released under the [Apache-2.0 License](LICENSE). The model weights and Objev-Bench are licensed under a [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) License and are released for non-commercial research purpose only. Users must also comply with the licenses of the Qwen3.5 base models and of the original datasets that the weights are trained on and that Objev-Bench incorporates.

## Citation

```bibtex
@article{ying2026objev,
  title   = {Objev: A Unified Object-Centric Decision Model},
  author  = {Ying, Kaining and Ding, Henghui},
  journal = {arXiv preprint},
  year    = {2026}
}
```
