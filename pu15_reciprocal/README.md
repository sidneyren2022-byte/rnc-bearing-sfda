# PU15 reciprocal bearing evaluation

**False alarms on held-out bearings after source-free adaptation with frequency masking**

Zhimin Ren and Yi Bao · Research code for manuscript V6

A target bearing can provide unlabeled windows during adaptation or remain completely outside that fit. This project exchanges two target triplets and scores the same test recordings in both roles. The change in healthy-window false alarms under masking averages −0.29 percentage points on adaptation bearings and +11.54 points on held-out bearings. These are exploratory comparisons on five healthy specimens. They do not estimate field alarm rates.

[Experimental design](PROTOCOL.md) · [CSV dictionary and contrasts](ESM_2/README.md) · [Code provenance](PROVENANCE.md)

## Check the paper first

From this directory on Linux, with Python 3.10 or later, run

```bash
sha256sum -c MANIFEST.sha256
bash reproduce.sh verify
work=$(mktemp -d)
bash reproduce.sh verify --out "$work/derived"
```

The first command checks this release. The second checks the 31 archived CSVs without third-party libraries. The third creates a temporary workspace. The fourth also regenerates files 16–31. A PASS establishes consistency with the exported values. The archive has no raw windows, individual probabilities or checkpoints. Verification cannot independently reconstruct AUC rankings, break voting ties or compare original model tensors.

## Install for independent runs

Use a new Python 3.10–3.12 environment. The following example selects CPU wheels. For a compatible NVIDIA installation, substitute https://download.pytorch.org/whl/cu121 for the CPU index. Run one wheel installation only.

```bash
python3 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -m unittest -v test_protocol
bash reproduce.sh plan
bash reproduce.sh smoke --out "$work/synthetic"
bash reproduce.sh plots --out "$work/plots"
```

Smoke uses synthetic inputs, one source epoch and one adaptation epoch, pairs 1 and 6, seed 0 and P0 to P1. Expect 66 states, 132 panels and 396 decisions. The plots command produces PDF and PNG heatmaps from file 08 for two masking effects. They are independent diagnostic plots. Journal page layouts and conceptual diagrams are outside this package.

## Supply the original recordings

Obtain the 15 specimens in [the group table](ESM_2/02_groups.csv) from the [Paderborn Bearing DataCenter](https://groups.uni-paderborn.de/kat/BearingDataCenter/). Follow the provider's terms and cite the dataset. Extract the 20 MAT recordings of each specimen under each of N15_M07_F10, N09_M07_F10 and N15_M01_F10. Put the 900 files under a dedicated input folder, retaining official names such as N15_M07_F10_K001_1.mat. Subfolders are allowed. The loader takes vibration_1 at 64 kHz and selects 20 evenly spaced complete blocks of 2,048 samples per recording. It checks all three waveform fingerprints before training.

Existing processed inputs are supported. Point --data to the folder containing pu15_0.npz, pu15_1.npz and pu15_2.npz or its project root with data/processed. Each file contains X_train, y_train, src_train and the corresponding test arrays. X has 4,200 training or 1,800 test rows of length 2,048. Tags such as K001_N15_M07_F10_1 identify contiguous 20-row blocks. Labels are 0, 1, 2 for healthy, outer and inner. Auto mode prefers a complete processed set. A failed validation stops the run. Use --mode raw to select extracted MAT input explicitly.

```bash
DATA=/path/to/PU15
bash reproduce.sh check --data "$DATA"
bash reproduce.sh fig3 --data "$DATA" --out "$work/fig3"
bash reproduce.sh run --device cuda --data "$DATA" --pairs 1 --seeds 0 --out "$work/one"
# All ten pairs, three seeds, four transfers. This is a full retraining job.
bash reproduce.sh run --device cuda --data "$DATA" --out "$work/full"
```

Select cpu if needed. Figure 3 uses a hash-checked P0 development batch and CPU random streams. Input validation reads the three domains. The example uses only recordings 1–14 for drawing. Each output directory must be new and outside the code and data trees. Choose a separate workspace with sufficient free space. Independent runs do not resume historical jobs. Use separate pair/seed invocations to bound the cost of interruption.

## Schedules

Use --stage N with run or smoke. The default 5 trains the entire final design directly. No earlier invocation is required. Stages 1–4 are optional cold reruns of development controls. Their populations overlap. Do not sum the rows across stages.

| Stage | Scope | Source states | Other states | Scored panels |
|---|---|---:|---:|---:|
| 1 | Five pairs, one pool, three methods, two rates | 45 | 360 | 840 |
| 2 | Pool exchange, same-condition source test and controls | 45 | 840 | 1,890 |
| 3 | KL, BN and five randomized block assignments | 45 | 1,320 | 2,760 |
| 4 | Ten pairs, five additional settings on pairs 1–5 | 90 | 3,240 | 6,720 |
| 5 | Final design including 600 additional states on pairs 6–10 | 90 | 3,840 | 7,920 |

Stages 1–3 use pairs 1–5. Development exports keep internal method names and learning rates. The final export maps names in reproduce.py to file 03. Source training uses Adam, 50 epochs, cosine decay from 0.001, weight decay 0.0001, smoothing 0.1 and the later checkpoint on a validation tie. Adaptation freezes the classifier. Gradient-based final settings use 30 epochs at 13 full batches of 64 per epoch and initial rate 0.0001. AdaBN and clean recalibration do not use target optimizer steps. One source state serves both adaptation pools, and both tests use clean windows. P1 KA04 recording 18 duplicates 17. The primary scoring mask drops its 20 windows after checking all reference hashes. Other unrecognized duplicates stop the run.

The final run writes panel scores (04), decisions (05), non-buffer comparisons (15), settings, curves and selected effects. Files 04, 05 and 15 follow the archived columns. Row order and numeric precision may differ. Use --weights and/or --predictions only for stage 5 to retain tensors or window predictions locally. The effects file uses percentage points. Healthy votes measure false alarms, fault votes measure detection, and ring votes measure correct localization. The bundled verify and plots commands always use the archive, independently of fresh runs. Do not replace archived files with fresh scores.

Software is provided under the included MIT license. It does not grant rights to the original Paderborn signals. Cite the study and the dataset when using these materials.
