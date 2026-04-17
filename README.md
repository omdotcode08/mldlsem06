# MLDL Lab — 10 Experiments

A complete Machine Learning & Deep Learning laboratory covering 10 experiments using Python, scikit-learn, and TensorFlow/Keras.

---

## 📁 Structure

```
mldllab/
├── requirements.txt                           ← Install all dependencies here
├── Experiment_01_Linear_Logistic_Regression/  ← Linear & Logistic Regression
├── Experiment_02_Multi_Lasso_Ridge_Regression/ ← Multiple, Lasso, Ridge
├── Experiment_03_Decision_Tree_Random_Forest/ ← Decision Tree + Random Forest
├── Experiment_04_KNN/                         ← K-Nearest Neighbours
├── Experiment_05_SVM/                         ← SVM + GridSearchCV
├── Experiment_06_KMeans_Hierarchical_Clustering/ ← K-Means + Hierarchical
├── Experiment_07_ANN_Keras/                   ← ANN (Keras/TensorFlow)
├── Experiment_08_CNN_Image/                   ← CNN on CIFAR-10
├── Experiment_09_RNN_LSTM/                    ← LSTM + GRU on IMDB
└── Experiment_10_Autoencoder_Denoising/       ← Conv Autoencoder (MNIST)
```

---

## ⚙️ Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows

# Install all dependencies
pip install -r requirements.txt
```

---

## 🚀 Running Experiments

Navigate into any experiment folder and run the Python script:

```bash
cd Experiment_01_Linear_Logistic_Regression
python experiment01.py
```

Each script:
- Automatically downloads/loads the dataset
- Trains the model(s)
- Prints metrics to the console
- Saves plots as `.png` files in the same folder

---

## 📊 Experiment Summary

| # | Experiment | Dataset | Algorithm(s) |
|---|------------|---------|-------------|
| 01 | Linear & Logistic Regression | California Housing + Breast Cancer | `LinearRegression`, `LogisticRegression` |
| 02 | Multi / Lasso / Ridge Regression | Diabetes | `LinearRegression`, `Ridge`, `Lasso` |
| 03 | Decision Tree & Random Forest | Wine | `DecisionTreeClassifier`, `RandomForestClassifier` |
| 04 | K-Nearest Neighbours | Digits (MNIST subset) | `KNeighborsClassifier` |
| 05 | SVM + Hyperparameter Tuning | Breast Cancer | `SVC`, `GridSearchCV` |
| 06 | K-Means & Hierarchical Clustering | Iris | `KMeans`, `AgglomerativeClustering` |
| 07 | Artificial Neural Network (ANN) | MNIST | Keras Dense layers |
| 08 | Convolutional Neural Network (CNN) | CIFAR-10 | Keras Conv2D |
| 09 | RNN / LSTM for Sentiment Analysis | IMDB Reviews | Keras LSTM + GRU |
| 10 | Conv Autoencoder for Image Denoising | MNIST | Keras Conv2D / Conv2DTranspose |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data manipulation |
| `matplotlib`, `seaborn` | Visualization |
| `scikit-learn` | ML algorithms |
| `tensorflow` | Deep learning (Keras) |
| `scipy` | Hierarchical clustering |

---

## 📝 Notes

- All datasets are either built into scikit-learn / TensorFlow Keras or automatically downloaded on first run.
- Deep learning experiments (07–10) benefit from a GPU but run on CPU too.
- Plots are saved as `.png` files inside each experiment folder.
