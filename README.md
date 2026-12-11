# Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models

Code for the AAAI-27 paper by Mahyar Ghazanfari, Milad Heidari Sorkhehdizaj and Peng Wei.

## Summary

Vision-language models keep attending to image tokens while they generate. We ask what that
generation-time attention adds once the prompt has been read. The tool is a phase-resolved
attention knockout installed in the decoder: the image tokens are made invisible either to the
generated tokens only (**generation-blind**) or to every text token after the image
(**prompt-blind**). The prompt, the model and greedy decoding stay the same, so every changed
answer is caused by the knockout.

On option-based visual question answering (MMStar, MathVista, MMMU), across ten VLMs from 2B to 32B:

* Generation-blinding changes about a third of the answers, but the changes that alter
  correctness are nearly as likely to help as to hurt. Prompt-blinding makes most of them harmful.
* Pooled over the ten models, 87% of the image's accuracy gain is already secured when only the
  prompt can see the image.
* Generation does integrate what it reads (another image's keys and values hurt more than none),
  but the content is largely redundant: corruption tracing and a cross-image state transplant
  place the prompt-time encoding in mid-depth question-token states.
* The redundancy shrinks the more the output must specify. On the same A-OKVQA images,
  multiple-choice answers keep about all of the gain at the prompt, detailed descriptions about a
  third. In captioning, generation-blinding raises object hallucination fourfold on average.

## Repository layout

```
src/            shared library
  fusion_knockout.py   the attention knockout (custom eager attention, per-module state)
  runner.py            model loading, generation, answer extraction, teacher-forced scoring
  data.py              benchmark loaders (MMStar, MathVista, MMMU)
  chair.py             CHAIR object-hallucination metric (rule based, no model judge)
  blindness.py         detector for "I cannot see the image" statements
  text_features.py     text-derived features stored in the compact core results
  paths.py             local data locations ($LWS_DATA, default ./data)
experiments/    GPU scripts, one per experiment; each writes per-item records under results/
analysis/       CPU scripts: numbers and LaTeX tables from the records
figures/        CPU scripts: the paper figures (style.py holds the shared style)
data/           download_data.py (COCO annotations, A-OKVQA, dataset pre-caching)
results/        compact per-item records of every run in the paper (no generated text)
outputs/        created on demand: tables, figures, logs (not tracked)
```

Every script starts with a docstring giving what it computes, the paper item it backs, its
inputs and outputs, and an example command with the settings used in the paper.

## Setup

Python 3.10 and one CUDA GPU for the experiments; the analyses and figures run on CPU.

```bash
conda create -n lws python=3.10 -y && conda activate lws
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130   # pick the build for your CUDA
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper. `bitsandbytes` is needed only for the
4-bit runs of the two larger models. The figures use Times New Roman when its `.ttf` files are
available (set `TNR_FONT_DIR`, default `/usr/share/fonts/truetype/msttcorefonts/`) and fall back to
the default serif font otherwise.

## Data

The benchmarks are read from the Hugging Face Hub on first use and cached under `$HF_HOME`:
MMStar (`Lin-Chen/MMStar`, val), MathVista (`AI4Math/MathVista`, testmini, multiple-choice items),
MMMU (`MMMU/MMMU`, validation, single-image multiple-choice items of the 30 subjects), Karpathy test
splits of COCO (`nlphuji/mscoco_2014_5k_test_image_text_retrieval`) and Flickr30k
(`nlphuji/flickr30k`), and A-OKVQA (`HuggingFaceM4/A-OKVQA`, validation).

A few files come from the original releases (COCO 2014 annotations for CHAIR and the caption
references, A-OKVQA metadata for the format test):

```bash
python data/download_data.py               # pre-caches the Hub datasets, fetches the annotation files into ./data
python data/download_data.py --coco-images # also COCO val2014 images (about 6 GB; only for the qualitative examples)
```

Set `LWS_DATA` to keep the files elsewhere.

## Models

| Tag (results/) | Hugging Face id | Notes |
|---|---|---|
| `qwen25_3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | aligned six |
| `qwen25_7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | aligned six |
| `internvl2b` | `OpenGVLab/InternVL3-2B-hf` | aligned six |
| `internvl8b` | `OpenGVLab/InternVL3-8B-hf` | aligned six |
| `idefics2_8b` | `HuggingFaceM4/idefics2-8b` | aligned six |
| `onevision` | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | aligned six; `MAX_IMAGE_SIDE=384` |
| `gemma3_4b` | `google/gemma-3-4b-it` | Table 1 |
| `gemma3_12b` | `google/gemma-3-12b-it` | Table 1 |
| `internvl14b` | `OpenGVLab/InternVL3-14B-hf` | larger models; `QUANT_4BIT=1` |
| `qwen25_32b` | `Qwen/Qwen2.5-VL-32B-Instruct` | larger models; `QUANT_4BIT=1` |

The "aligned six" are the models used for the mechanistic experiments (flip anatomy, path
controls, corruption tracing, transplant, entropy and attention analyses).

## Running the core knockout

One model on one benchmark, all three conditions (sighted, generation-blind, prompt-blind), greedy
decoding with chain of thought:

```bash
python experiments/core_knockout.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
    --n 99999 --max-new 768 --out results/core_qwen25_7b_mmstar
```

`--n 99999` runs the full split (MMStar 1500, MathVista 540, MMMU 801 items). The run resumes if
interrupted. For the larger models the paper uses the first 600 MMStar items and the full MathVista
and MMMU sets:

```bash
QUANT_4BIT=1 python experiments/core_knockout.py --model Qwen/Qwen2.5-VL-32B-Instruct --dataset mmstar \
    --n 600 --max-new 768 --out results/core_qwen25_32b_mmstar
QUANT_4BIT=1 MMMU_SHUFFLE=1 python experiments/core_knockout.py --model Qwen/Qwen2.5-VL-32B-Instruct \
    --dataset mmmu --n 99999 --max-new 768 --out results/core_qwen25_32b_mmmu
```

Then, on CPU, `python analysis/make_tables.py` rebuilds Tables 1 and 2 from whatever core runs are
present, and `python analysis/paper_numbers.py` the numbers quoted in the text.

The knockout itself is in `src/fusion_knockout.py`: a custom attention function registered with the
`transformers` AttentionInterface on the text decoder only. For the chosen query rows it sets the
attention logits to the image keys to the dtype minimum before the softmax, so the remaining weight
renormalizes over the text keys. The same module implements the controls used in the appendix
(delayed onset, value zeroing without renormalization, mean values, and key/value swap with another
image).

Environment variables read by `src/runner.py` and `src/data.py`:

| Variable | Effect |
|---|---|
| `QUANT_4BIT=1` | load the language model in 4-bit NF4 with bfloat16 compute (14B and 32B) |
| `GPU_MEM_CAP_GB` | optional per-process cap on GPU memory |
| `MAX_IMAGE_SIDE` | longest image side before preprocessing (default 768; 384 for LLaVA-OneVision) |
| `MMMU_SHUFFLE=1` | same MMMU items in a seeded random order (used for the 14B and 32B MMMU runs) |

## Hardware

* 2B to 12B models: one 32 GB GPU in bfloat16 (Gemma3-12B needs about 26 GB). The knockout needs
  eager attention, which uses more memory than fused kernels; LLaVA-OneVision runs with
  `MAX_IMAGE_SIDE=384` for this reason.
* InternVL3-14B and Qwen2.5-VL-32B: 4-bit NF4 language model (`QUANT_4BIT=1`); the 32B model peaks
  at about 28 GB.
* Everything under `analysis/` and `figures/` runs on CPU in a few minutes.

## Reproducing the tables and figures from the shipped results

`results/` holds compact per-item records of every run in the paper: letters, correctness flags,
per-step entropies, logit-lens readouts and attention summaries, but no generated text. From the
repository root, on CPU:

```bash
python analysis/appendix_numbers.py       # -> results/numbers/appendix_numbers.json
python analysis/make_tables.py            # Tables 1-2 and six appendix tables -> outputs/tables/
python analysis/make_appendix_tables.py   # remaining appendix tables -> outputs/tables/
python analysis/paper_numbers.py          # numbers quoted in the text -> outputs/paper_numbers.json
python analysis/tracing_baseline.py       # tracing-baseline table -> outputs/tracing_baseline.json
python analysis/analyze_controls.py       # path-control anatomy -> results/numbers/path_controls.json
python analysis/entropy_summary.py        # onset-locked entropy -> results/entropy_summary.json
for f in figures/fig*.py; do python "$f"; done   # all figures -> outputs/figures/
```

`figures/fig1_overview.py` downloads one MMStar image on its first run. Set `TABLES_OUT`,
`FIG_OUT` or `LWS_OUTPUTS` to write elsewhere; `FIG_GRID=0` removes the pale grid.

Three analyses score generated text and need full outputs: the A-OKVQA format test (Table 3,
`analysis/analyze_format_factorial.py` and the `factorial` section of `appendix_numbers.py`), the
caption metrics (`analysis/caption_metrics.py`) and caption quality by blinding onset (the
`caption_onset` section). On the compact files `appendix_numbers.py` skips those two sections and
keeps their stored values; the caption metrics are shipped as `results/caption_pilot/metrics_*.json`.
The qualitative examples (`analysis/make_qual_boxes.py`) also need full outputs.

## Paper item to code map

GPU experiments write to `results/`; CPU scripts read from there. Output file names match the ones
included by the paper.

### Main paper

| Item | Experiment (GPU) | Analysis or plot (CPU) | Output |
|---|---|---|---|
| Table 1: accuracy and change under each knockout | `core_knockout.py` | `analysis/make_tables.py` | `main_tab1_accuracy.tex` |
| Table 2: flip-level anatomy | `core_knockout.py` | `analysis/make_tables.py` (also `analysis/flip_anatomy.py`) | `main_tab2_flip_anatomy.tex` |
| Table 3: share kept by output format (A-OKVQA) | `format_factorial.py` | `analysis/appendix_numbers.py factorial` | `appendix_numbers.json` (`factorial`) |
| Figure 1: overview (schematic) | none | `figures/fig1_overview.py` | `main_fig0_overview.pdf` |
| Figure 2: flip directionality | `core_knockout.py` | `figures/fig_flip_directionality.py` | `main_fig1_flip_directionality.pdf` |
| Figure 3: corruption tracing over depth | `corruption_depth.py` | `figures/fig_image_in_text_tokens.py` | `main_fig3_image_in_text_tokens.pdf` |
| Figure 4: task boundary (QA vs captioning) | `core_knockout.py`, `caption_knockout.py` | `analysis/caption_metrics.py`, `figures/fig_task_boundary.py` | `main_fig6_task_boundary.pdf` |
| Figure 5: onset-locked entropy contrast | `entropy_vqa.py`, `entropy_caption.py` | `analysis/entropy_summary.py`, `figures/fig_task_boundary.py` | `main_fig7_entropy_contrast.pdf` |
| Numbers in the text | all of the above | `analysis/paper_numbers.py`, `analysis/tracing_baseline.py` | `paper_numbers.json`, `tracing_baseline.json` |

### Technical appendix

`appendix_numbers.py <section>` writes `results/numbers/appendix_numbers.json`, from which
`make_appendix_tables.py` typesets the `tab_*.tex` tables.

| Item | Experiment (GPU) | Analysis or plot (CPU) | Output |
|---|---|---|---|
| Churn schematic | none | `figures/fig_churn_schematic.py` | `appendix_fig_churn_schematic.pdf` |
| Share kept per model and benchmark, with CIs | `core_knockout.py` | `appendix_numbers.py cells`, `make_appendix_tables.py` | `tab_sharekept_cells.tex` |
| Image vs strength-matched random-text knockout | `random_text_control.py` | `make_tables.py` | `appendix_tab1_randomtext_control.tex` |
| Random-text survival; item overlap | `random_text_control.py` | `appendix_numbers.py randtext` | `tab_randtext_survival.tex`, `tab_randtext_overlap.tex` |
| Per-model flips and anchoring | `core_knockout.py` | `make_tables.py` | `appendix_tab2_per_model_flips.tex` |
| Family trend; lateral flips; fixed population | `core_knockout.py` | `appendix_numbers.py core` | `tab_family_trend.tex`, `tab_lateral.tex`, `tab_population.tex` |
| Landing rate per model | `core_knockout.py` | `figures/fig_landing_per_model.py` | `appendix_fig10_landing_permodel.pdf` |
| Answer transition matrices | `core_knockout.py` | `figures/fig_selective_onset_transition.py` | `appendix_fig9_transition_matrix.pdf` |
| Path controls (eviction, mean value, swap) | `path_controls.py --conds vz,mv,swap` | `appendix_numbers.py controls` (also `analyze_controls.py`) | `tab_pathcontrols.tex` |
| Attended vs ignored image halves | `path_controls.py --conds rel_half,irr_half` | `appendix_numbers.py rothalves` | `tab_halves.tex` |
| Layer bands | `path_controls.py --conds band_early,band_mid,band_late` | `appendix_numbers.py controls` | `tab_bands.tex` |
| Format test per model; sighted scores | `format_factorial.py` | `appendix_numbers.py factorial` | `tab_factorial.tex`, `tab_factorial_base.tex` |
| Option rotation | `option_rotation.py` | `appendix_numbers.py rothalves` | `tab_rotation.tex` |
| Effect by chain length and entropy tertile | `core_knockout.py`, `entropy_vqa.py` | `appendix_numbers.py core` | `tab_length_entropy.tex` |
| Larger models | `core_knockout.py` (14B, 32B) | `appendix_numbers.py core` | `tab_larger.tex` |
| Tracing baseline (question-blind vs fully blind) | `corruption_sites.py`, `core_knockout.py` | `analysis/tracing_baseline.py` | `tracing_baseline.json` |
| Corruption sites by depth | `corruption_sites.py` | `make_tables.py` | `appendix_tab3_corruption_sites.tex` |
| Cross-image transplant (with and without blocking) | `transplant.py`, `transplant_block.py` | `appendix_numbers.py transplant` | `tab_transplant.tex`, `tab_transplant_depth.tex` |
| Chain-of-thought gain; lock-in depth curves | `cot_logitlens.py`, `cot_precommit.py` | `figures/fig_cot_lockin.py` | `appendix_fig1_cot_gain.pdf`, `appendix_fig2_lockin_curves.pdf` |
| MMStar categories; fine categories | `core_knockout.py` | `make_tables.py`; `appendix_numbers.py core` | `appendix_tab4_mmstar_categories.tex`, `tab_finecats.tex` |
| Delayed blinding | `delayed_blinding.py` | `figures/fig_delayed_blinding.py` | `appendix_fig4_delayed_blinding.pdf` |
| Survival probe | `core_knockout.py` | `figures/fig_text_corpus.py` | `main_fig5_survival_probe.pdf` |
| Risk-coverage of the survival probe | `delayed_blinding.py`, `core_knockout.py` | `figures/fig_selective_onset_transition.py` | `appendix_fig7_risk_coverage.pdf` |
| Survival probe vs final-layer confidence | `core_knockout.py`, `cot_logitlens.py` | `analysis/paper_numbers.py` (`msp`) | `paper_numbers.json` |
| Survival probe vs self-consistency | `path_controls.py --conds sample1,...` | `appendix_numbers.py controls` | `tab_selfconsistency.tex` |
| KV-cache share of image tokens | `random_text_control.py`, `core_knockout.py` | `appendix_numbers.py randtext` | `tab_kvcache.tex` |
| Confabulated seeing; divergence position | `core_knockout.py` | `figures/fig_text_corpus.py` | `main_fig4_confabulation.pdf`, `appendix_fig3_divergence.pdf` |
| Qualitative examples (VQA and captions) | `core_knockout.py`, `caption_knockout.py` | `analysis/make_qual_boxes.py` (full outputs) | LaTeX boxes and images |
| Caption metrics, COCO and Flickr30k | `caption_knockout.py` | `analysis/caption_metrics.py` (full outputs), `make_tables.py` | `appendix_tab5_captioning.tex` |
| Caption quality by blinding onset | `entropy_caption.py` | `appendix_numbers.py caption_onset` (full outputs) | `tab_caption_onset.tex` |
| Onset-locked entropy response | `entropy_vqa.py`, `entropy_caption.py` | `entropy_summary.py`, `make_tables.py` | `appendix_tab6_entropy_response.tex` |
| Excess entropy aligned to the onset | `entropy_vqa.py`, `entropy_caption.py` | `figures/fig_selective_onset_transition.py` | `appendix_fig8_onset_trajectory.pdf` |
| Where generation-time attention is aimed | `attention_trajectory.py` | `figures/fig_attention_aim.py` | `appendix_fig12_attention_aim.pdf` |
| Attention mass on the image during generation | `attention_trajectory.py` | `figures/fig_flip_directionality.py` | `main_fig2_attention_generation.pdf` |
| Entropy of image attention | `attention_trajectory.py` | `figures/fig_attention_entropy.py` | `appendix_fig5_attention_entropy.pdf` |
| Next-token entropy over the generation | `entropy_vqa.py` | `figures/fig_generation_entropy.py` | `appendix_fig6_generation_entropy.pdf` |

### Experiment settings used in the paper

All runs use greedy decoding and seed 0. "Six" means the aligned six models above.

| Experiment | Models | Items | Main options |
|---|---|---|---|
| `core_knockout.py` | all ten | full splits (14B, 32B: MMStar first 600) | `--max-new 768` |
| `random_text_control.py` | six | MMStar 1500 | `--frac 0.25` (calibrate once with `--calibrate`) |
| `delayed_blinding.py` | six | MMStar 600 | `--keeps 16,48,128` |
| `path_controls.py` | six; 14B, 32B for vz, mv, swap | MMStar: vz, mv, swap 600 (14B 300, 32B 200); halves 300; bands 600 (2-3B) or 300 (7-8B); samples 600 (2-3B) | `--conds ...` |
| `option_rotation.py` | six | MMStar 300 | |
| `corruption_sites.py` | six (+ Gemma3-4B on MMStar) | MMStar and MathVista, 500 each | `--max-new 512` |
| `corruption_depth.py` | six + Gemma3-4B | MMStar 300 | `--n-layers-probe 13 --max-new 512` |
| `transplant.py` | six; 14B; 32B | MMStar 300 (32B 200) | `--layer-fracs 0.5,0.75` |
| `transplant_block.py` | six; 14B; 32B | MMStar 300 or 200 | `--layer-frac 0.5` |
| `cot_logitlens.py` | six + Gemma3-4B | MMStar and MathVista, 400 each | `--max-new 512` |
| `cot_precommit.py` | six | MMStar and MathVista, 400 each | |
| `format_factorial.py` | six; 14B; 32B | A-OKVQA val: 600 (long arm 300) for 2-3B, 400 (long arm 150) for 7-8B and 14B; 32B: 300, long arm 150 run separately and merged with `analysis/merge_format_arms.py` | see the script docstring |
| `caption_knockout.py` | six | COCO 5000, Flickr30k 1000 (Karpathy test) | |
| `entropy_vqa.py` | six | MMStar 600 | |
| `entropy_caption.py` | six | COCO 500 | |
| `attention_trajectory.py` | six + Gemma3-4B | MMStar 300 | `--max-new 192` |

The docstring of each script gives the exact command.

## Full outputs and the compact results

The experiments write full records, including every generated text, into `results/`. The compact
files shipped here were made from them with

```bash
mv results results_full
python analysis/compact_results.py --src results_full --dst results
```

which drops the generated texts, keeps the few text-derived features the corpus analyses need
(`src/text_features.py`), reduces the per-step attention maps to what the figures use, and copies
the aggregated JSON files. Every analysis accepts either form; `src/text_features.py` computes the
features from the text when a record still has it.

## Citation

```bibtex
@inproceedings{ghazanfari2027looking,
  title     = {Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models},
  author    = {Ghazanfari, Mahyar and Heidari Sorkhehdizaj, Milad and Wei, Peng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE).
