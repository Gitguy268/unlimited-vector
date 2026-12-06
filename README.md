<div align="center">

# unlimited-vector

Turn simple chart images into editable SVG.

[![CI](https://github.com/Gitguy268/unlimited-vector/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/unlimited-vector/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector)

</div>

A post-trained derivative of Baidu Unlimited-SVG for image-to-SVG reconstruction. It adds a learned chart readout to Baidu’s visual backbone. The readout proposes editable SVG rectangles, polylines, and circles for simple square charts. At inference, the model renders each proposed chart and compares it with the input image and the original decoder’s reconstruction. This lets it retain the original decoder output on icons and other inputs. Non-square images go directly through Baidu’s decoder.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector), with [GGUF](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Unlimited-Vector --include "checkpoint/*" --include "chart-head.safetensors" --local-dir .
```

## Convert an image

On this Mac, run inference in the same private Modal workspace from the project directory. The following command uses uv and your existing Modal profile.

```sh
uvx --python 3.12 --from modal==1.6.4 modal run cloud.py::vectorize --input-file input.png --output-file output.svg
```

For local inference on a BF16-capable NVIDIA GPU, use Python 3.11 and the Cairo system library. From this directory run

```sh
python -m pip install -r requirements.txt
python predict.py input.png output.svg
```

The Python entry point loads the complete private checkpoint from `checkpoint/`. No base weight download or adapter merge is required. The base decoder uses the original 2048-pixel input resolution and the script defaults to 8,192 new tokens. Use `--max-new-tokens` to change this budget. The project includes the custom model implementation used by Transformers. The model’s upstream-style `infer(..., eval_mode=True, image_file=...)` interface also applies chart selection to the returned text. Low-level `generate()` returns the original decoder candidate for use in custom pipelines.

## Post-training

The base revision is `b639846504cd82058351bd2db65da17c4a848b6c`. Training used Baidu’s frozen image encoder and projected vision tokens at 512 × 512 pixels to learn a chart-layout classifier. Two regressors learn corrections to stroke-edge estimates for bar heights and line-marker positions. The readout uses 60,587 trained parameters. It considers chart layouts with three through six values, a single data series, and a shared axis layout. The fill color is estimated from the input. The system compares raster candidates using foreground overlap and mean RGB error.

Training used 632 generated chart images and 120 normalized icons from lucide-static 0.468.0. Eight separate images were used for validation. The synthetic training and evaluation charts share a generator and layout conventions. Photographs, dense illustrations, text-heavy diagrams, and general chart styles are outside the measured benchmark.

## Reproduce the release on Modal

Install `modal==1.6.4`, configure access to your workspace, and run these commands from this directory. The private Modal volume is `unlimited-vector-models`. A repeat run writes to the same release paths.

```sh
modal run cloud.py::prepare
modal run cloud.py::train_head
modal run cloud.py::confirm
modal run cloud.py::export_release
```

The pretrained weights and chart head are integrated into the single sharded Transformers checkpoint. The seven shards are each smaller than 1 GB so they fit on FAT32. The remote release is stored under `/release/unlimited-vector`.

## Results

On 32 fresh inputs, mean foreground IoU rose from 0.9353 to 0.9692 and mean RGB SSIM rose from 0.9721 to 0.9812. Both models produced 32 renderable vectors. Chart IoU rose from 0.9322 to 1.0000. Icon IoU tied at 0.9384. The comparison sheet shows every test input.

On four published Observable Plot fixtures outside the training layouts, both models tied at 0.7633 mean foreground IoU and 0.8748 mean SSIM. All four outputs rendered. The release retained the original decoder output on all four. The fixtures, license, and scores are in `evaluation-published/`. The evaluation uses the light color theme and the SVG’s explicit width and height.

## Evidence

`training.json` records the release training run. `confirmation.jsonl` contains 16 source-distinct icons and 16 previously unseen charts. Half of the chart examples use a palette transformation. Each input is a 512 × 512 rendering on white. Both models receive the same input and a 1,536-token greedy decoder budget. The trained head can additionally propose structured SVGs. Scores include SSIM on three color channels and intersection-over-union of foreground pixels after rendering at 256 × 256. Invalid or incomplete outputs and embedded raster images score zero. `benchmark.json` contains per-image scores and candidate selections. `evaluation/` contains the exact generated outputs.

An initial rank-16 LoRA experiment reduced validation cross-entropy but produced a lower foreground IoU on its separate 16-image evaluation. The files under `experiments/lora/` preserve its adapter, training history, and benchmark. The released checkpoint uses the trained chart head and the original decoder weights.

The original 264-pair corpus is in `pairs.jsonl`. To reconstruct both manifests, run `python build_data.py lucide-static-0.468.0.tgz` with that npm release archive. The additional 512 training charts are generated deterministically by `refit.py`. Baidu’s MIT notice and the Lucide package’s license are included.
