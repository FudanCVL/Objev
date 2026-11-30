# Objev: A Unified Object-Centric Decision Model

Kaining Ying, Henghui Ding<sup>✉</sup> · Fudan University

[Project Page](https://fudancvl.github.io/robotics/objev/) · [Paper](Objev.pdf) · [Hugging Face](https://huggingface.co/FudanCVL/Objev)

![Objev](assets/teaser.png)

Objev takes an image or video, a question, and candidate masks, boxes, or tracks from an external generator, and outputs a probability for every candidate in one forward pass to select one, several, or no instances. Each candidate enters a vision-language model as a hybrid instance, a token pooled from the model's own visual features followed by its box as text, and a Yes/No readout scores all candidates without generating an answer. One checkpoint per scale (0.8B, 4B, and 9B) is trained on all tasks.

We also introduce **Objev-Bench**, groups of related image and video questions whose answers must stay fixed when options are reordered or added, and must change when the question, the referenced instance, or the target changes. Objev-4B achieves 64.6% exact-set accuracy on Objev-Bench test, against at most 18.2% for released decision models.

## Release

- [x] Paper ([Objev.pdf](Objev.pdf))
- [x] Model weights for Objev-0.8B, Objev-4B and Objev-9B on [Hugging Face](https://huggingface.co/FudanCVL/Objev), under CC BY-NC 4.0
- [ ] Inference and evaluation code
- [ ] Training code
- [ ] Objev-Bench

## Citation

```bibtex
@article{ying2026objev,
  title   = {Objev: A Unified Object-Centric Decision Model},
  author  = {Ying, Kaining and Ding, Henghui},
  journal = {arXiv preprint},
  year    = {2026}
}
```
