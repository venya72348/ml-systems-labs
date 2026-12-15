# ML Systems Labs

Veniamin Vyrovyi, student ID 72348

## Setup

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Lab 1

```
python lab01/src/print_versions.py
python lab01/src/train_and_measure.py
```

## Labs 6-7 (GPU build of PyTorch)

```
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python lab06/src/studies.py all      # Lab 6: see lab06/README.md and lab06/PROPOSAL.md
python lab07/src/run_all.py          # Lab 7: see lab07/README.md
```

## Lab 8 (quantization and export, CPU)

```
python lab08/src/run_all.py          # Lab 8: see lab08/README.md
```

## Lab 9 (benchmarking, CPU)

```
python lab09/src/run_all.py          # Lab 9: see lab09/PROTOCOL.md and lab09/README.md (on AC power, other apps closed)
```

## Lab 10 (deployment and MLOps)

```
python lab10/src/run_all.py          # Lab 10: export, pytest, Locust load test, drift demo; see lab10/README.md
pytest lab10/tests                   # the tests that CI runs (.github/workflows/lab10-ci.yml)
uvicorn app:app --app-dir lab10/src --port 8010     # run the service
```

## Lab 11 (robust, secure and responsible AI)

```
python lab11/src/run_all.py          # Lab 11: corruptions, FGSM + adversarial training, Adult fairness; see lab11/README.md
```

## Individual project: keyword spotting (Speech Commands v2)

```
pip install torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python project/src/data_pipeline.py  # download/extract the dataset first, see project/README.md
python project/src/train.py          # trains the DS-CNN baseline (GPU + AMP), writes project/results/metrics.json
python project/src/bench.py          # Lab 9 protocol latency vs the proposal constraints
python project/src/robustness.py     # Lab 11 hardening: corruption test + error slices, see project/HARDENING.md
uvicorn serve:app --app-dir project/src --port 8020   # deployed prototype (serves the hardened model)
pytest project/tests
```
