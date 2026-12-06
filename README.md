# Can You Predict A Genre Based On Audio Features?

Author: Samantha Chiang

## Introduction

Music has always been present in civilization, before people called music “music,” whether it was used for entertainment, religion, rituals, or just for emotional expression. In modern society, music surrounds our daily lives, whether it is part of the ambiance of a cafe, being disruptive in a commercial, or when one uses their go-to streaming service. After many developments in society, an uncountable number of genres have been created from people identifying with different cultures. With so many genres, some of which will sound very similar to each other, I wonder if computers can classify them using their audio features. I analyzed one dataset containing 114,000 tracks spanning 114 genres from Spotify Web API to see how well genres could be classified within a set of genres. 

**Question:** Within your chosen genres, which audio features best separate one genre from another?

**chosen_genres** = ['k-pop', 'mandopop', 'j-pop', 'jazz', 'metal']

**audio_features** = ['explicit', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness',
       'instrumentalness', 'liveness', 'valence', 'tempo', 'time_signature']

**audio_features_short** = ['energy', 'key', 'acousticness', 'valence']

**Null**: For a given audio feature f (continuous or discrete) and a chosen genre g, the distribution of feature f is identical for tracks in genre g and tracks in the rest of the chosen genres. 
Genres  include 'k-pop', 'mandopop', 'j-pop', 'jazz', and 'metal', and features currently include 'energy', 'acousticness', and 'valence'. 

**Alt**: The distribution of feature f differs between genre g and the rest of the chosen genres.

**Test Statistic**: Total Variation Distance (TVD)

## Data Cleaning and Exploratory Analysis

1. Filter tracks to only include chosen_genres.
2. Replaced one row of tempo = 0.0 and time_signature = 0 with np.nan.
3. Dropped one row that had artists = NaN.
4. Cleaned release_date to only include year.
5. Added tempo_missing boolean column.

After data cleaning, the dataset has 4999 rows and 23 columns. The columns are 'Unnamed: 0', 'track_id', 'artists', 'album_name', 'track_name', 'popularity', 'duration_ms', 'release_date', 'explicit', 'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'time_signature', 'track_genre', 'tempo_missing'.

<iframe
  src="assets/energy_dist.html"
  width="800"
  height="420"
  frameborder="0"
></iframe>

Energy is left-skewed with few tracks having energy below 0.15 and the most common values being 0.9-0.95. Most tracks in the chosen five genres are moderate to highly energetic, with a small bump around 0.5.

<iframe
  src="assets/energy_acousticness_scatter.html"
  width="800"
  height="420"
  frameborder="0"
></iframe>

Energy and acousticness have a clear negative relationship: tracks with high acousticness almost always have low to moderate energy, and high-energy tracks have acousticness near zero. Genres occupy different regions, with the easily differentiable Metal at high energy with near-zero acousticness and Jazz at low energy with high acousticness. Mandopop leans toward the same low-energy, acoustic region as jazz, while J-pop and K-pop spread across the middle and high energy range. This large overlap helps explain why energy and acousticness separate some genres better than others.

**Share of tracks with missing tempo, by genre and energy level**

| Genre | Low energy | Mid energy | High energy |
|---|---|---|---|
| j-pop | 0.29 | 0.17 | 0.08 |
| jazz | 0.38 | 0.31 | 0.24 |
| k-pop | 0.29 | 0.16 | 0.11 |
| mandopop | 0.31 | 0.27 | 0.18 |
| metal | 0.17 | 0.08 | 0.04 |


*Energy levels are terciles computed within each genre.*

Within every genre, the share of tracks with a missing tempo falls as energy rises (for example, j-pop goes from 0.29 for low-energy tracks to 0.08 for high-energy ones). Jazz has the highest missing rates overall and metal the lowest, so tempo missingness depends on both genre and energy.

## Missingness

There is one track with artist, album_name, track_name missing, likely because it was removed from Spotify. You do not see anything when you search it up by track_id. This row is removed from the dataset.

There are 1024 missing tempos.

**Features**: Genre, energy, acousticness, release_date, time_signature, duration_ms

**Null Hypothesis**: The distribution of features for missing tempos is the same as the distribution of features for not missing tempos.

**Alt Hypothesis**: The distribution of features for missing tempos is different from that of not missing tempos.

<style>
  .wide th, .wide td { white-space: nowrap; vertical-align: middle; }
</style>

<table class="wide" align="center">
  <thead>
    <tr><th>Column</th><th>Binning</th><th>TVD</th><th>Null center</th><th>p-value</th><th>Plot</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Energy</b></td><td>Quantile bins (10)</td><td>0.285</td><td>~0.04</td><td>&lt;0.001</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/energy_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Acousticness</b></td><td>Quantile bins (10)</td><td>0.231</td><td>~0.04</td><td>&lt;0.001</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/acousticness_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Genre</b></td><td>Used as categories</td><td>0.192</td><td>~0.02</td><td>&lt;0.001</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/genre_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Release decade</b></td><td>Binned by decade</td><td>0.076</td><td>~0.03</td><td>&lt;0.001</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/release_decade_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Duration_ms</b></td><td>Quantile bins (10)</td><td>0.068</td><td>~0.04</td><td>0.011</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/duration_ms_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Time_signature</b></td><td>Used as categories</td><td>0.037</td><td>~0.01</td><td>&lt;0.001</td>
      <td><div style="width:416px; height:280px; overflow:hidden;"><iframe src="assets/time_signature_null.html" width="640" height="430" frameborder="0" style="transform: scale(0.65); transform-origin: 0 0;"></iframe></div></td>
    </tr>
  </tbody>
</table>

I tested whether tempo missingness depends on other columns with permutation tests, using TVD as the test statistic. For each column I compared the distribution of that column when tempo is missing against when it is present, and shuffled the missingness labels 1,000 times to get the null distribution. Continuous columns (energy, acousticness, duration) were cut into 10 quantile bins, release date was grouped by decade, and genre and time signature were used as categories.

Permutation testing for energy, acousticness, genre, release decade, and time signature reject independence from these columns, so tempo is not MCAR. Duration shows a small but statistically detectable difference (TVD = 0.068, p = 0.011) at the 0.05 level, with missingness being higher for shorter tracks (0.29 in the bottom 5% vs 0.20 overall).

Tracks with missing tempo are concentrated among low-energy, high-acousticness songs, so the missingness of tempo is not MCAR. I believe tempo is either NMAR or MAR depending on energy, and the data cannot tell these apart. Among tracks with a tempo, low-energy songs average about 14 bpm slower than high-energy ones (116 vs 130), so missingness could be dependent on tempo, such as slower or beat-ambiguous tracks being harder for Spotify to estimate. However, the missing rate also falls with energy within every genre, which is consistent with MAR on energy. Scraping the true tempos of the missing tracks from a site like Songbpm.com would show whether missing tempos tend to be slower, which would point to NMAR. 

## Hypothesis Testing

To identify which audio features separate my selected genres best, I have opted to exclude tempo from the audio features tested and test the following audio features: ['energy', 'key', 'acousticness', 'valence'].

**TVD for Genre vs. Feature:**

*All other cells have p < 0.001 (1,000 permutations). Bold marks the largest TVD in each genre row.*

| Genre (vs. other 4) | Energy | Key | Acousticness | Valence |
|---|---|---|---|---|
| K-pop | **0.306** | 0.047 (p = 0.489) | 0.159 | 0.216 |
| Mandopop | **0.406** | 0.084 (p = 0.001) | 0.325 | 0.344 |
| J-pop | **0.169** | 0.067 (p = 0.038) | 0.150 | 0.157 |
| Jazz | 0.563 | 0.209 | **0.574** | 0.133 |
| Metal | 0.529 | 0.144 | **0.660** | 0.152 |


<iframe
  src="assets/kpop_energy_tvd.html"
  width="800"
  height="420"
  frameborder="0"
></iframe>



*Null distribution of TVD for k-pop vs. the other four genres on energy. The dashed line is the observed TVD.*

Energy is the most distinguishing feature for k-pop and mandopop, and slightly ahead of the other features for j-pop, whose genre separates weakly on every feature. Acousticness best distinguishes metal, and jazz is separated about equally well by acousticness and energy. Key separates genres least. Key is significant at the 0.05 level for j-pop (p = 0.038) but not after a Bonferroni correction for 20 tests (threshold 0.0025); mandopop's key result (p = 0.001) does pass it. K-pop vs. key is the only cell with no evidence of a difference.

## Framing A Prediction Problem

**Prediction Problem:** Predict track_genre from energy and acousticness. It's a multiclass classification with 5 classes (k-pop, mandopop, j-pop, jazz, metal).

## Baseline Model

I used a standard scaler to transform columns energy and acousticness, and then used a logistic regression model to predict the genre. This is a model with 2 quantitative, 0 ordinal, and 0 nominal features. This gives the results:

train accuracy: 0.460865216304076

test accuracy:  0.463

test macro F1:  0.4152397655877985

<iframe
  src="assets/baseline_cm.html"
  width="800"
  height="420"
  frameborder="0"
></iframe>

The model’s results agree with my hypothesis testing, with metal and jazz being the most separable with energy and acousticness. Mando-pop songs are getting classified as jazz, likely from being similar in low energy and acousticness. I don’t consider this a good model as it is only about 2x better than guessing at random. Many J-pop and K-pop songs are getting classified as metal.

## Final Model

The final model is a random forest classifier with features energy, acousticness, and valence, as well as two engineered features, energy x valence and acousticness - energy.

Energy x Valence describes a track’s mood (calm and sad, calm and happy), distinguishing more between genres like mandopop and metal. Acousticness - energy should help separate jazz from metal.

To observe the differences in adding the engineered features, I made a model with energy acousticness, and valence and the final model with the previous features and the engineered features. 

I chose a random forest because the baseline's linear decision boundaries couldn't separate genres that overlap on energy and acousticness. I tuned n_estimators, max_depth and min_samples_leaf with 5-fold cross-validation (GridSearchCV, scoring macro F1) over n_estimators ∈ {100, 300}, max_depth ∈ {5, 8, 10, None} and min_samples_leaf ∈ {1, 5, 10, 20}. I tuned depth and leaf size because the forest fits the training data much better than held-out data. The best settings were min_samples_leaf=5, max_depth=None, n_estimators=300.

<table class="wide" align="center">
  <thead>
    <tr><th>Model</th><th>Train accuracy</th><th>Test accuracy</th><th>Test macro F1</th><th>Confusion matrix (test set)</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Baseline</b></td><td>0.461</td><td>0.463</td><td>0.415</td>
      <td><div style="width:444px; height:318px; overflow:hidden;"><iframe src="assets/baseline_cm.html" width="740" height="530" frameborder="0" style="transform: scale(0.6); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>No engineered features</b></td><td>0.747</td><td>0.605</td><td>0.595</td>
      <td><div style="width:444px; height:318px; overflow:hidden;"><iframe src="assets/finalmodel_cm_noengineered.html" width="740" height="530" frameborder="0" style="transform: scale(0.6); transform-origin: 0 0;"></iframe></div></td>
    </tr>
    <tr>
      <td><b>Final model</b></td><td>0.771</td><td>0.605</td><td>0.592</td>
      <td><div style="width:444px; height:318px; overflow:hidden;"><iframe src="assets/finalmodel_cm.html" width="740" height="530" frameborder="0" style="transform: scale(0.6); transform-origin: 0 0;"></iframe></div></td>
    </tr>
  </tbody>
</table>

On the same held-out test set used for the baseline, the final model reaches test accuracy 0.605 and macro F1 0.592, compared with 0.463 and 0.415 for the baseline. The confusion matrix shows gains for k-pop, mandopop and jazz, while j-pop remains hard to predict (recall about 0.26), consistent with its small differences from other genres in Step 4. The model still fits the training data better than test data (train accuracy 0.771), so some overfitting remains. The gain over the baseline comes mainly from the random forest's ability to model non-linear relationships and from adding valence. A random forest with valence but without the engineered features reached the same test accuracy (0.605) and nearly the same macro F1 (0.595 vs. 0.592), so energy × valence and acousticness − energy added no measurable benefit. This is plausible, because tree-based models can learn such interactions from the raw columns themselves.

## Fairness Analysis

**Question**: Does the final model perform worse for less-popular tracks than for more-popular tracks? This matters if the classifier were used to organize or recommend music, since a model that works only for well-known artists would serve smaller artists poorly.

**Groups**: Group X is tracks with popularity below the median (n = 488 in the test set), and Group Y is tracks at or above it (n = 512).

**Metric**: Accuracy. The five genres are balanced, so accuracy is a reasonable summary, and it is easy to compare between groups.

**Null Hypothesis**: The model is fair. Its accuracy for less-popular and more-popular tracks is roughly the same, and any difference is due to random chance.

**Alternative Hypothesis**: The model's accuracy for less-popular tracks is lower than for more-popular tracks.

**Test**: Permutation test with the difference in accuracy (X − Y) as the test statistic, shuffling the group labels 5,000 times, at a significance level of 0.05.

**Result**: The observed difference was +0.047 (accuracy 0.629 for less-popular tracks and 0.582 for more-popular tracks), with a p-value of 0.936. We fail to reject the null hypothesis and do not find evidence that the model performs worse for less-popular tracks. In this test set, it was in fact slightly more accurate for them. This does not prove the model is fair, since the test can only detect fairly large differences with about 500 tracks per group, and the model could still behave differently for other groups or metrics.


<iframe
  src="assets/accuracy_diff_popularity.html"
  width="800"
  height="420"
  frameborder="0"
></iframe>