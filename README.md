# SSO Federated Orbit Error Correction (LANDSAT / SENTINEL)

Federated Attention‑LSTM framework for learning and correcting SGP4 orbit prediction errors of sun‑synchronous Earth‑observation satellites (LANDSAT‑8/9, SENTINEL‑2A/2B/3A) from real TLE data in the RTN frame. [file:3][file:4][web:12]

## Features

### Real TLE + SGP4 for SSO
- Downloads 90‑day enhanced TLE histories for LANDSAT and SENTINEL missions from Space‑Track. [web:12]
- Uses SGP4 + skyfield to generate Mars‑centric (Earth‑centric here) state time series.
- Builds Tang‑style 14‑D features per TLE pair:
  - Time offset, initial and propagated position/velocity, ballistic term. [file:3]

### RTN Error Dataset for High‑Quality TLEs
- Converts to RTN frame and computes 3‑D position error between prediction and reference.
- Assembles 14‑D input / 3‑D output samples.
- 90% training / 10% validation split tailored to limited SSO data.

### Orbital‑Similarity & DTW Clustering
- Computes orbital‑element distances (altitude, inclination, eccentricity).
- Computes DTW distances between lat–lon ground tracks for each satellite pair.
- Blends both distances into a combined similarity matrix.
- Clusters:
  - Cluster 0: SENTINEL‑2A/2B/3A
  - Cluster 1: LANDSAT‑8/9

### Federated Attention‑LSTM
- One client model per SSO cluster.
- Cosine‑annealed AdamW training, gradient clipping, and FedAvg aggregation.
- Loss recorded per FL round (MSE in km²).

### Evaluation & Visualization
- Baseline vs residual RMS per RTN direction.
- PM per direction and mean PM over [R,T,N]. [file:3]
- Per‑satellite table:
  - Baseline and residual RMS\(_T\)
  - PM\(_T\) and mean PM.
- Plots:
  - Orbital‑element distance, DTW distance, and combined similarity heatmaps.
  - 3D orbital‑element cluster visualization.
  - Training‑progress curves.
  - Error‑norm histograms and PM bar charts.

## Tech Stack

- Python 3 + Jupyter
- PyTorch (Attention‑LSTM, FL)
- SGP4, skyfield [web:12]
- NumPy, Pandas, Matplotlib
- SciPy / scikit‑learn (clustering, DTW)

## Requirements

- Python 3.9+
- Space‑Track credentials.
- Packages listed in `requirements.txt`.

## How to Run

1. **Clone and install**
2. **Configure TLE access**
- Open `sso_federated_tle.ipynb`.
- Enter Space‑Track username/password.
3. **Run notebook**
- Execute all ~32 cells to:
  - Download TLEs
  - Build the RTN dataset
  - Cluster satellites
  - Train the FL model
  - Generate metrics and plots.

4. **Review outputs**
- Check PM tables in the final cells.
- Inspect saved figures in the repo folder.

## Customization

- Swap or extend the SSO satellite list.
- Change prediction horizon or max TLE time‑offset.
- Adjust clustering strategy (thresholds, number of clusters).
- Tune Attention‑LSTM depth/width and training hyperparameters.

This project highlights how federated learning behaves on high‑accuracy SSO TLEs with relatively small baseline errors.
