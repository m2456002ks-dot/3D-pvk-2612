## 論文投稿のためのコード管理  

title:Machine-Learning-Generated Structural Descriptors for Composition-Based Band Gap Prediction and Interpretation in Halide Perovskites

## Repository Structure

- `scripts/`: Python scripts used in the study
- `data/`: The input data files required for the calculations were provided by Nakajima et al. (https://doi.org/10.1021/acs.jpclett.7b02203).

## Computational Environment

The calculations were performed using Docker with the following environment:

- Docker image: `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`
- PyTorch: 1.13.1
- CUDA: 11.6
- Python


## How to Run

### 1. Start the Docker container

From the project root directory, run:

```bash
sudo docker run -it --rm --gpus=all \
  -v "$(pwd)":/usr/src/app \
  pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime \
  /bin/bash
```

### 2. Move to the project directory

```bash
cd /usr/src/app/scripts
```

### 3. Prepare environments

Some scripts may require additional Python libraries. In such cases, please execute the installation commands specified in the comments at the beginning of each script before running it.

### 4. Run the Python scripts

Execute the scripts in the following order:

1. `seg2_mkdata.py`
2. `kan_cv.py`
3. `kan_cvplot.py`
4. `kan_cvmodel.py`
5. `seg3A_cv.py`
6. `features.py`

The execution commands are described below.

```bash
python filename.py
```

## Script-specific Instructions

Before execution, check the input file paths, output directory paths, and model parameters defined in each Python script.

- `seg2_mkdata.py`: Data preparation
- `kan_cv.py`: KAN Model training and generate structural features
- `kan_cvplot.py`: Accuracy visualization
- `kan_cvmodel.py`: Model training
- `seg3A_cv.py`: plot kan model(perovskite) detail
- `features.py`: plot true structural features vs band gap
## Data Availability

Input data used in this study are provided in the `data/` directory, subject to applicable data-sharing permissions.

## Reproducibility

The scripts and computational environment are provided to facilitate reproduction of the results reported in this study.