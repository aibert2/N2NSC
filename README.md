# NGSF

**Node-text and Graph-structure Semantic Fusion** for text-attributed graph anomaly detection.

## Requirements

```bash
pip install torch transformers numpy scipy pandas scikit-learn torch-geometric
```

## Data

Download datasets from [Google Drive](https://drive.google.com/drive/folders/1Suws6A-v0jBQpKeMphD0CEgxBjK-72AC) and organize as:

```
{DATA_ROOT}/{Dataset}/{Dataset}.mat
{DATA_ROOT}/{Dataset}/{Dataset}.csv
```

Supported: Citeseer, Pubmed, History, Photo, Computers, Children, Arxiv, CitationV8.

## Usage

```bash
export DATASET=Citeseer
export DATA_ROOT=/path/to/cmucl_data
export BASE_MODEL=/path/to/Qwen3-8B
export CUDA_VISIBLE_DEVICES=0
```

**Prepare data:**

```bash
python data.py \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --out-dir "data/${DATASET}" \
  --device cuda:0
```

**Train:**

```bash
python train.py \
  --data-dir "data/${DATASET}" \
  --output-dir "outputs/${DATASET}" \
  --base-model "$BASE_MODEL" \
  --device cuda:0
```

**Evaluate:**

```bash
python evaluate.py \
  --model "outputs/${DATASET}/best" \
  --base-model "$BASE_MODEL" \
  --data-dir "data/${DATASET}" \
  --out "outputs/${DATASET}/eval" \
  --device cuda:0
```
