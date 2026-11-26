# Heart Sound Signal Extraction with Central Filters and Adam

مشروع منظم لمعالجة وتصنيف أصوات القلب الحقيقية باستخدام الفلاتر المركزية، نطاقات التدريب، والبصمات المحلية، مع نسخة محسنة تستخدم Adam لضبط الأوزان والمقاييس.

## Project summary

This repository contains the complete progression from the original synthetic-signal notebook to a real-audio pipeline:

1. The original notebook with four synthetic filters and local-signature voting.
2. A real-audio notebook that loads 1,000 WAV recordings, performs a stratified train/test split, and builds five real reference filters.
3. An enhanced notebook that cleans and aligns recordings around approximately three heart beats, builds central/min/max/robust filter bands from training data, and trains a small classifier with Adam.

The five classes are:

- `AS`: Aortic Stenosis
- `MR`: Mitral Regurgitation
- `MS`: Mitral Stenosis
- `MVP`: Mitral Valve Prolapse
- `N`: Normal

## Main result

The executed experiment used 800 training files and 200 held-out test files, with 40 test files per class.

| Method | Test accuracy |
|---|---:|
| Interval filter scores only | 41.0% |
| Adam-optimized classifier | **78.5%** |

The training accuracy after Adam was 96.4%. The gap is reported deliberately: it suggests overfitting and motivates patient-level splitting and cross-validation in future work. This is a research result and must not be interpreted as a clinical diagnosis.

## Repository layout

```text
heart-sound-signal-extraction-adam/
├── notebooks/
│   ├── 01_original_synthetic.ipynb
│   ├── 02_real_audio_filters.ipynb
│   ├── 02_real_audio_filters_executed.ipynb
│   ├── 03_adam_optimized_real_audio.ipynb
│   └── 03_adam_optimized_real_audio_executed.ipynb
├── data/
│   ├── archives/                 # original RAR archives and code archive
│   ├── original_code/
│   └── README.md
├── results/                       # metrics, manifests, reports, Adam history
├── docs/algorithm.md              # detailed algorithm explanation
├── scripts/
│   ├── extract_dataset.sh
│   └── run_adam_notebook.sh
├── src/README.md
├── requirements.txt
└── README.md
```

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/<YOUR_USERNAME>/heart-sound-signal-extraction-adam.git
cd heart-sound-signal-extraction-adam
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m ipykernel install --user --name heart-sound-adam
```

## Prepare the dataset

The five RAR archives are in `data/archives/`. Extract them with a RAR-compatible extractor:

```bash
bash scripts/extract_dataset.sh
```

The expected result is 1,000 WAV files under `data/extracted/`, 200 per class. On Windows, use WinRAR or another current RAR extractor, then set the data path as described below.

## Run the notebooks

Start Jupyter:

```bash
jupyter lab
```

Open `notebooks/03_adam_optimized_real_audio.ipynb`. The notebook uses `/home/ubuntu/heart_sound_real_data` in the execution environment, but on another computer set the dataset path through:

```bash
export HEART_SOUND_DATA_ROOT="$PWD/data/extracted"
```

On Windows PowerShell:

```powershell
$env:HEART_SOUND_DATA_ROOT = "$PWD\\data\\extracted"
```

The notebook automatically performs cleaning, onset detection, rhythm measurement, temporal normalization, filter-band construction, Adam training, plots, confusion matrix, and CSV/JSON export.

To execute it from the command line:

```bash
bash scripts/run_adam_notebook.sh
```

## Method in brief

Each recording is converted to mono, normalized, detrended, and passed through a smoothed energy envelope. The first sustained active region defines the sound onset. Envelope peaks estimate the beat period and BPM; the first approximately three periods are cropped and resampled to 512 points.

Training recordings are overlaid by class. The central filter is the pointwise mean. The minimum and maximum curves define the full observed class range, while the 5th and 95th percentile curves provide a robust view. A baseline interval score is then compared with an Adam-trained model that uses shape, filter scores, BPM, three-beat duration, dominant frequency, and amplitude.

See [`docs/algorithm.md`](docs/algorithm.md) for the detailed mathematical and operational explanation.

## Provenance and citation

The original dataset and code were obtained from:

- Original repository: https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-
- Original paper: Yaseen, Son, and Kwon, “Classification of Heart Sound Signal Using Multiple Features,” *Applied Sciences*, 2018, 8(12), 2344. https://doi.org/10.3390/app8122344
- Heart-sound segmentation reference used by the original code: https://physionet.org/content/hss/

Please review the original repository and paper for attribution and redistribution terms before using the dataset in a new study.

## License and medical disclaimer

The repository preserves third-party archives and references. No new license is asserted over third-party data. Respect the original authors’ licenses and citation requirements. This software is for research and education only; it is not a medical device and does not provide a diagnosis.
