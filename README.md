# Predicting Song Popularity on Spotify

Can basic track metadata predict how popular a song is? This project tests that on Spotify's top 1,000 tracks with three approaches: regression (popularity score 0–100), classification (four popularity tiers) and clustering.

## Data

`data/original_data/spotify_top_1000_tracks.csv`: track name, artist, album, release date, duration and Spotify popularity score.

Features used: artist, album and track name (label-encoded), release year and duration in minutes.
Classification tiers: Low (≤60), Medium (61–75), High (76–90), Very High (91–100).
Split: 80% train / 20% test (stratified for classification), features standardized.

## Results

**Regression** (test set):

| Model | RMSE | R² |
|:---|---:|---:|
| Linear Regression | 20.23 | 0.115 |
| SVM | 20.47 | 0.093 |
| KNN | 20.71 | 0.072 |
| Neural Network (MLP) | 20.91 | 0.054 |
| Random Forest | 21.41 | 0.009 |
| Decision Tree | 26.97 | −0.573 |

**Classification** (4 tiers, test set):

| Model | Accuracy | F1 |
|:---|---:|---:|
| Random Forest | 0.514 | 0.505 |
| SVM | 0.492 | 0.457 |
| KNN | 0.486 | 0.465 |
| Naive Bayes | 0.480 | 0.443 |
| Neural Network (MLP) | 0.452 | 0.445 |
| Logistic Regression | 0.435 | 0.396 |
| Decision Tree | 0.424 | 0.424 |

<p align="center">
  <img src="visualizations/regression/regression_performance.png" alt="R² of each regression model" width="49%">
  <img src="visualizations/classification/classification_performance.png" alt="Accuracy of each classification model" width="49%">
</p>

**Clustering**: K-Means for k = 2–10; silhouette scores stayed around 0.19–0.21, so the tracks do not form clearly separated groups on these features.

Most important features (Random Forest regressor): duration (0.31), artist (0.19), release year (0.18), track name (0.17), album (0.15).

<p align="center">
  <img src="visualizations/regression/feature_importance.png" alt="Random Forest feature importance" width="49%">
  <img src="visualizations/clustering/cluster_pca.png" alt="K-Means clusters projected with PCA" width="49%">
</p>

## Findings and limitations

- Metadata alone explains little of a song's popularity: the best R² is 0.115. Classification into tiers is more useful, with Random Forest reaching 51% accuracy across four classes.
- Label-encoding names (artist, album, track) gives arbitrary numbers, so models can't learn real meaning from them. Target encoding, artist-level statistics or text embeddings would be better.
- The dataset has no audio features (danceability, energy, tempo…) and covers only the top 1,000 tracks, which narrows the popularity range.
- Next steps: add Spotify audio features, try gradient boosting with cross-validation, and treat popularity as a ranking problem.

## Run it

```bash
pip install -r requirements.txt
python Predicting-Song-Popularity-on-Spotify.py
```

Outputs go to `results/` (metrics and predictions) and `visualizations/` (EDA plots, confusion matrices, prediction plots, cluster PCA).

## Report

The full write-up is in [`report/`](report/).
