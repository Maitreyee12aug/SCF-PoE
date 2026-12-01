# SCF-PoE: Scene–Context–Forensic Product of Experts

Code for the paper

> **SCF-PoE: A Scene–Context–Forensic Product of Experts for Reliable Detection of AI-Generated Disaster Images**
> Maitreyee Ganguly, Paramita Dey. *Submitted to Expert Systems with Applications.*

SCF-PoE decides whether the image in a disaster post on social media is a real photograph or AI-generated. It combines three experts in log-odds space:

- a **scene expert** on frozen CLIP ViT-L/14 and ViT-B/32 image features,
- a **context expert** on the CLIP text features of the caption and DistilSARE features,
- a **forensic expert**, a fine-tuned ResNet-50.

The fused output is calibrated by temperature scaling, and the least confident posts are deferred to a human analyst.

The code also contains the **format audit**: a content-blind detector that tests whether real and AI-generated images can be told apart by their file format alone. All images in the benchmark are stored in a single format (224×224, JPEG quality 90), so a detector can succeed only by looking at the image content.

## Repository structure

```
SCF-PoE/
├── src/
│   ├── dd.py           data loading, format-matched image cache, models, training, prediction
│   └── ddstats.py      splits (grouped by photo), metrics, calibration, conformal sets, tests
├── notebooks/
│   └── SCF-PoE_pipeline.ipynb   the full pipeline, in run order (Google Colab)
├── splits/             image lists of every split (see splits/README.md)
├── tools/
│   └── manifest_to_csv.py       writes the split files from split_manifest.json
├── requirements.txt
└── LICENSE
```

## Pipeline and paper sections

| Notebook section | Cells | Paper |
|---|---|---|
| 1. Setup and data | 0a, 1, 1c, 0, 3 (or 3L) | Sections 3.1–3.3 |
| 2. Format audit | 4, 4c | Section 3.3, Results 4.1 |
| 3. Baselines and the proposed detector | 4b, 5, 6, 7, 8 | Results 4.2–4.3 |
| 4. Calibration, conformal sets, deferral | 9, 10, R2 | Results 4.4–4.5 |
| 5. Significance, ablation, overlap check | 11, R7, X | Results 4.2–4.3 |
| 6. Robustness to post-processing | R1, R1b, R5 | Results 4.6 |
| 7. Confident errors | R3 | Results 4.7 |
| 8. Tables and figures | 12, 13, F0–F6 | all tables and figures |

Each cell starts with a short header that says what it does, what it needs and how long it runs.

## Requirements

The experiments were run on Google Colab with an NVIDIA T4 GPU. Training (Cells 4b, 6, 7 and R1–R5) needs a GPU; the analysis cells run on a CPU.

```
pip install -r requirements.txt
```

Last recorded versions: Python 3.13, PyTorch 2.14, transformers 5.22, diffusers 0.42, timm 1.0.31, scikit-learn 1.6.1.

## Data

The code expects the following folder on Google Drive. The paths are set in `src/dd.py` (`ROOT`).

```
MyDrive/DisasterDetect/
├── code/                         dd.py and ddstats.py (copied by Cell 0a)
├── cache/
│   ├── synthetic_images/
│   │   ├── large_scale_samples.json      real images and captions used
│   │   ├── detector_train_fakes_224/     SD v1.5 and SD v1.4 images (224×224, JPEG q90)
│   │   ├── sdxl/                         SDXL images (test only)
│   │   └── sdxl_results.json
│   └── sare_features/large_scale_features.npz   record list (rebuilt by Cell 0)
├── checkpoints/distilsare_disaster_best.pt      DistilSARE student
└── final_fm/                     all results (created by the notebook)
```

- **Real images and captions:** the public [CrisisMMD v2.0](https://crisisnlp.qcri.org/crisismmd) dataset (Alam et al., 2018). Cell 1 downloads it; Cell 1c is an alternative download from Hugging Face (`QCRI/CrisisMMD`). Please follow the CrisisMMD terms of use.
- **Synthetic images and the DistilSARE checkpoint:** these are too large for GitHub and are available from the authors on request. Each synthetic image was generated from the caption of its real post (paper Section 3.2).

## How to run

1. Open `notebooks/SCF-PoE_pipeline.ipynb` in Google Colab and choose a GPU runtime.
2. In Cell 0a, set `REPO_URL` to the address of this repository and run it.
3. Run Section 1 once per session. Cell 3 builds the splits and writes `final_fm/split_manifest.json`; Cell 3L starts a lighter session from that file.
4. Run the other sections in order. Every result is saved to `final_fm/` (predictions, JSON summaries, LaTeX tables and figures), so later cells can be run in a new session without training again.

The splits are fixed (seed 42) and are made over photos: all posts that share a real photo, together with their synthetic counterparts, are in the same split. The three training seeds are 8925, 65457 and 77395.

## Citation

If you use this code, please cite the paper (reference will be updated on publication):

```bibtex
@article{ganguly2026scfpoe,
  author  = {Ganguly, Maitreyee and Dey, Paramita},
  title   = {{SCF-PoE}: A Scene--Context--Forensic Product of Experts for Reliable Detection of {AI}-Generated Disaster Images},
  journal = {Expert Systems with Applications},
  note    = {Under review},
  year    = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). CrisisMMD is subject to its own terms of use.
