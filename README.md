# 🏎️ F1 Pit Strategy Optimizer

**Can a machine learning model work out the optimal Formula 1 pit stop strategy — before the race even starts?**

This project builds a tyre degradation model from seven seasons of real F1 telemetry, then brute-forces every legal pit strategy to find the fastest one. It was then tested against what actual Grand Prix winners did on track.

**At the Red Bull Ring, the model's #1 ranked strategy out of 18,430 possibilities was exactly the strategy George Russell used to win the 2024 Austrian Grand Prix.**

<p align="center">
  <img src="assets/cross_track_synthesis.png" width="90%" alt="Cross-track model performance comparison">
</p>

---

## 📌 The Problem

A pit stop costs you about 20 seconds. Staying out on worn tyres costs you time too — a little bit on every single lap. Pit too early and you burn a stop you didn't need; pit too late and you crawl around on dead rubber. Somewhere in between there is an optimum, and F1 teams spend enormous simulation budgets trying to find it.

The catch is that you can't just read tyre wear off the timing sheets. **A raw lap time tells you almost nothing about tyre condition.** Lap 60 is usually *faster* than lap 5 even on badly worn tyres, because the car has burned ~85 kg of fuel and shed roughly 2.5 seconds of lap time in dead weight.

Train a model on raw lap times and it learns the fuel-burn trend, not the tyre. The degradation curve comes out backwards.

## 🔧 The Approach

Three stages: strip the confounds out of the data, learn the degradation curve, then search the strategy space.

### 1. Physical isolation — build a clean target variable

Rather than predicting lap time, the pipeline constructs `Deg_Delta`: the time a driver loses **purely to tyre wear**, relative to their own fresh-tyre pace. Four sequential corrections:

| Step | Correction | Why it's needed |
|:--|:--|:--|
| 1 | **Year pace factor** | 2018 cars were 1–2 s/lap slower than 2024 cars. Left uncorrected, regulation changes masquerade as tyre wear. |
| 2 | **Fuel weight** | Adds back `(110 kg − 1.54 kg/lap) × 0.03 s/kg`, removing ~3.0 s of monotonic fuel-burn gain across a race. |
| 3 | **Driver baseline** | Each driver is anchored to their *own* median pace at tyre age 3–8 laps, so a fast driver's raw speed isn't misread as tyre performance. |
| 4 | **Degradation delta** | What's left is the target: `0` = fresh-tyre pace, positive = wear-induced time loss. Physically interpretable. |

Safety Car and VSC laps are filtered out entirely (`TrackStatus` 4, 6, 7), and 2018's HYPERSOFT/ULTRASOFT/SUPERSOFT compounds are remapped onto the modern Soft/Medium/Hard scale by relative hardness.

### 2. Model selection — three candidates, honest cross-validation

Ridge Regression, Gradient Boosting, and XGBoost compete under **leave-one-race-out cross-validation** — each fold holds out an entire season, so the model is always scored on a race it has never seen. Features: tyre age, tyre age squared, normalised track temperature, compound one-hots, and compound × tyre-age interaction terms.

### 3. Strategy search — enumerate everything, score everything

Every legal 1-stop and 2-stop strategy is generated (compound rules enforced, realistic maximum stint lifespans per compound), then scored by summing predicted degradation across each stint and adding the circuit's real pit lane time loss. For a 70-lap race that's **18,488 candidate strategies**, each simulated lap by lap.

## 📊 Results

### Gradient Boosting wins at every circuit

| Circuit | Ridge MAE | **GBR MAE** | XGB MAE | Ridge R² | **GBR R²** | XGB R² |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| Hungaroring | 2.492 s | **2.155 s** | 2.332 s | 0.107 | **0.416** | 0.289 |
| Red Bull Ring | 1.785 s | **1.387 s** | 1.504 s | 0.147 | **0.542** | 0.499 |
| COTA | 2.549 s | **1.855 s** | 2.061 s | 0.153 | **0.534** | 0.453 |
| **Mean** | 2.275 s | **1.799 s** | 1.966 s | 0.136 | **0.497** | 0.414 |

Gradient Boosting cuts mean error by **21%** against Ridge and delivers **3.7× the R²**. The ordering is identical at all three circuits — slow and technical (Hungary), short and fast (Austria), long and abrasive (COTA) — which is the real finding here. It isn't a quirk of one track's data: tyre degradation is genuinely non-linear, and linear models can't fit it even with a squared term bolted on.

### Tested against real race winners

| Circuit | Race | Winner | Model's optimal | What they actually ran | Winner's rank |
|:--|:--|:--|:--|:--|:--|
| 🇦🇹 Red Bull Ring | 2024 Austrian GP | Russell | `MEDIUM → HARD` | `MEDIUM → HARD` | **1st of 18,430** ✅ |
| 🇺🇸 COTA | 2023 United States GP | Verstappen | `HARD → SOFT` | `MEDIUM → HARD` | 11th of 15,758 (+1.75 s) |
| 🇭🇺 Hungaroring | 2024 Hungarian GP | Piastri | `SOFT → HARD` | `MEDIUM → HARD → MEDIUM` | 793rd of 18,488 (+45.0 s) |

**Austria** is the clean hit — a green-flag race from lap 5 onwards, and the model landed on the winning strategy exactly.

**COTA** ranks the winner's actual choice 11th out of 15,758, only 1.75 s off the theoretical optimum. That gap is smaller than the model's own lap-level uncertainty, so the two strategies are effectively tied.

**Hungary** is the honest miss, and it's instructive. Piastri ran a three-stop; the model only enumerates 1- and 2-stop strategies and explicitly excludes Safety Car laps from training. The 2024 race had a Safety Car. The model is answering a green-flag question about a race that wasn't run under green flags — a scope limitation rather than a modelling error.

### Diagnostics

Each circuit produces a five-panel diagnostic figure — fuel correction verification, cross-validated error distributions, degradation curves by compound, and residual analysis.

<p align="center">
  <img src="assets/redbullring_diagnostics.png" width="90%" alt="Red Bull Ring model diagnostics">
  <br><em>Red Bull Ring — the strongest-performing circuit model</em>
</p>

<details>
<summary><strong>See the other two circuits</strong></summary>
<br>
<p align="center">
  <img src="assets/hungaroring_diagnostics.png" width="90%" alt="Hungaroring model diagnostics">
  <br><em>Hungaroring — slow, technical, high lateral tyre load</em>
</p>
<p align="center">
  <img src="assets/cota_diagnostics.png" width="90%" alt="COTA model diagnostics">
  <br><em>COTA — abrasive surface, thermal blistering, only four training seasons</em>
</p>
</details>

## ⚠️ Known limitations

Worth being upfront about what this model does not do:

- **TRT is a relative index, not a race duration.** It sums predicted degradation deltas plus pit loss, so values can be negative. Only *differences* between strategies carry meaning.
- **Stint order doesn't affect the score.** `SOFT → HARD` and `HARD → SOFT` come out numerically identical, because the model has no term for track position, traffic, or overtaking difficulty. In reality, which tyre you run first matters a great deal at a circuit like the Hungaroring.
- **Green flag only.** Safety Cars are filtered from training and absent from the simulation. A well-timed Safety Car stop can beat any strategy this model produces.
- **1-stop and 2-stop only.** Three-stop strategies are outside the enumerated space.
- **Moderate R² (0.42–0.54).** After physical isolation, the residual variance is largely traffic, DRS, driver micro-adjustments, and thermal noise — none of it learnable from tyre age, compound, and track temperature alone. Good enough to *rank* strategies in aggregate; not a lap-by-lap prediction engine.

## 🚀 Run it yourself

The notebook renders in full on GitHub — **[open it here](notebook/f1_pit_strategy_optimizer.ipynb)** to read the code and every output without installing a thing.

To execute it:

```bash
git clone https://github.com/Bhooorya/f1-pit-strategy-optimizer.git
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook notebook/f1_pit_strategy_optimizer.ipynb
```

The first run downloads telemetry from the FastF1 API and caches it locally, so expect several minutes. Subsequent runs read from the cache and are much faster.

## 📁 Repository layout

```
├── notebook/    Full analysis — pipeline, models, simulator, all outputs
├── report/      Written report (PDF)
├── assets/      Diagnostic figures
└── requirements.txt
```

## 🛠️ Built with

`Python` · `FastF1` · `scikit-learn` · `XGBoost` · `pandas` · `NumPy` · `Matplotlib` · `seaborn`

Telemetry data courtesy of the [FastF1](https://github.com/theOehrly/Fast-F1) project.

## 📄 About

Final project for **ME228 — Machine Learning for Mechanical Engineering**, IIT Bombay.

Released under the [MIT License](LICENSE).
