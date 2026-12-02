<div align="center">

# 🧠 Neural Networks, from a Hand-Coded Perceptron to Deep MLPs

**A perceptron written from scratch in NumPy for tumour classification, then Keras neural networks on the Adult Census Income dataset, with a hard look at overfitting.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](reseaux_de_neurones_perceptron_adult_income.ipynb)

<img src="assets/model_comparison.png" width="90%" alt="ROC curves, test metrics and validation loss of the two networks"/>

</div>

---

## ✨ Highlights

| Part | Model | Result |
|---|---|---|
| 🩺 Breast cancer (569 tumours, benign / malignant) | Perceptron coded **from scratch** (sigmoid + BCE + gradient descent) | **112 / 114** correct on the test set (**98.2 %**): 0 false positives, 2 false negatives |
| 💼 Adult Census Income (> 50K $?) | MLP 1: 25 → 15 neurons | **AUC 0.902** |
| 💼 Adult Census Income | MLP 2: 256 → 128 → 64 → 32 neurons | AUC 0.876: the bigger network **overfits** (validation loss diverges) |

**Takeaway:** more capacity is not better. The small network generalises better, which the validation curves show clearly.

## 🔬 Part 1: Perceptron from scratch

- Data preparation: class balance, stratified split, standardisation
- Sigmoid forward pass, **binary cross-entropy**, weight initialisation
- **Gradient descent written by hand** (500 epochs)
- Learning-rate study: 0.001 vs 0.1 vs 1.0
- Evaluation: accuracy, confusion matrix, prediction on a new patient

<table>
<tr>
<td><img src="assets/learning_rate_comparison.png" alt="Loss curves for three learning rates"/></td>
<td><img src="assets/perceptron_confusion_matrix.png" width="80%" alt="Perceptron confusion matrix"/></td>
</tr>
<tr>
<td align="center"><sub>Effect of the learning rate on convergence</sub></td>
<td align="center"><sub>Test confusion matrix: 72 / 0 / 2 / 40</sub></td>
</tr>
</table>

## 🏗️ Part 2: Deep networks on Adult Census Income

- Exploration and preprocessing: encoding the categorical variables, scaling
- Two Keras architectures, compiled and trained with validation tracking
- Evaluation: confusion matrix, **ROC / AUC**, precision, recall, F1
- Side-by-side comparison and an overfitting diagnosis

<table>
<tr>
<td><img src="assets/mlp1_roc.png" alt="Model 1 confusion matrix and ROC"/></td>
<td><img src="assets/mlp2_training.png" alt="Model 2 training curves showing overfitting"/></td>
</tr>
<tr>
<td align="center"><sub>Model 1: AUC 0.902</sub></td>
<td align="center"><sub>Model 2: validation loss climbs while training loss falls (overfitting)</sub></td>
</tr>
</table>

## 🚀 Run it

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
jupyter notebook reseaux_de_neurones_perceptron_adult_income.ipynb
```

## 👥 Authors

**Abderrahmane Larhouil** & **Mohammed Said Adiouane**, École Mohammadia d'Ingénieurs, Modelling & Scientific Computing (2026).

> The notebook is written in French.
