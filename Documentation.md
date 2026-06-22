# 🧠 Deep Learning — Travaux Pratiques

> **Module :** Deep Learning  
> **Auteur :** Si Ibrahim  
> **Repo :** [Kadiss-Ibrahim/Deep-Learning-Academic-Projects](https://github.com/Kadiss-Ibrahim/Deep-Learning-Academic-Projects)  
> **Langage :** Python · Jupyter Notebook  
> **Frameworks :** TensorFlow / Keras · PyTorch

---

## 📁 Structure du repo

```
Deep-Learning-Academic-Projects/
├── TP1_FashionMNIST-CNN-Densenet/
├── TP2_Prediction-Consommation-Electrique-Stacked-LSTM/
├── TP3_LSTM_FuelConsumption/
└── TP4_Transformers_NLP/
```

---

## TP1 — Classification d'images : CNN & DenseNet sur Fashion-MNIST

**📂 Dossier :** `TP1_FashionMNIST-CNN-Densenet/`

### Objectif
Construire et comparer des architectures de réseaux convolutifs (CNN classique et DenseNet) pour la classification d'images de vêtements sur le dataset **Fashion-MNIST**.

### Dataset
- **Fashion-MNIST** (Zalando) — 70 000 images en niveaux de gris (28×28 px)
- 10 classes : T-shirt, Pantalon, Pull, Robe, Manteau, Sandale, Chemise, Sneaker, Sac, Bottine
- Split : 60 000 entraînement / 10 000 test

### Architectures implémentées
| Architecture | Description |
|---|---|
| CNN classique | Couches Conv2D + MaxPooling + Dense |
| DenseNet | Blocs denses avec connexions résiduelles |

### Concepts clés
- Convolution 2D, pooling, flatten
- Batch Normalization, Dropout
- Connexions denses (Dense Blocks)
- Courbes d'apprentissage, matrice de confusion

### Technologies
`PyTorch` · `torchvision` · `matplotlib` · `sklearn`

---

## TP2 — Prédiction de consommation électrique : Stacked LSTM

**📂 Dossier :** `TP2_Prediction-Consommation-Electrique-Stacked-LSTM/`

### Objectif
Prédire la **consommation électrique** future à partir de séries temporelles historiques en utilisant un réseau **LSTM empilé** (Stacked LSTM).

### Dataset
- Données de consommation électrique horaire ou journalière
- Tâche : régression sur séries temporelles

### Architecture
```
Entrée (séquence temporelle)
       ↓
 [LSTM — couche 1, return_sequences=True]
       ↓
 [LSTM — couche 2, return_sequences=True]
       ↓
 [LSTM — couche 3]
       ↓
 [Dense — sortie scalaire]
```

### Concepts clés
- Fenêtrage temporel (sliding window)
- Stacked LSTM pour capturer des dépendances longues
- Normalisation MinMax sur les séries
- Métriques : MAE, RMSE, R²

### Technologies
`PyTorch` · `numpy` · `pandas` · `matplotlib` · `sklearn`

---

## TP3 — Prédiction de consommation de carburant : LSTM TinyML

**📂 Dossier :** `TP3_LSTM_FuelConsumption/`

### Objectif
Prédire la **consommation de carburant** (L/100 km) à partir des attributs d'un véhicule avec un LSTM ultra-léger, conçu pour un déploiement **TinyML** sur microcontrôleur.

### Dataset
- **Vehicle Attributes and Emissions** — Kaggle (`krupadharamshi/fuelconsumption`)
- Variables d'entrée : `ENGINE SIZE`, `CYLINDERS`, `COEMISSIONS`
- Cible : `FUEL CONSUMPTION` (L/100 km)

### Architecture
```
Entrée (3 timesteps × 1 feature)
       ↓
 [LSTM  12 unités, return_sequences=True]
       ↓
 [LSTM  12 unités]
       ↓
 [Dense 32 unités, ReLU]
       ↓
 [Dense  1 unité,  linéaire]   ← L/100 km
```

| Paramètre | Valeur |
|---|---|
| Nombre de paramètres | ~2 300 |
| Taille mémoire | ~9 ko |
| Optimiseur | Adamax |
| Fonction de perte | MAE |
| Époques | 300 |

### Pipeline
1. Chargement & nettoyage des données (NaN, doublons)
2. EDA : pairplot, matrice de corrélation Spearman
3. Standardisation (fit sur train uniquement)
4. Reshape pour LSTM : `(N, 3, 1)`
5. Entraînement avec validation split 20%
6. Évaluation : MAE, RMSE, R²
7. Analyse des résidus
8. Export TinyML → `model_tinyml.h` (C embarqué)

### Technologies
`TensorFlow / Keras` · `sklearn` · `pandas` · `seaborn` · `kagglehub` · `eloquent_tensorflow`

---

## TP4 — NLP & Transformers

**📂 Dossier :** `TP4_Transformers_NLP/`

### Objectif
Appliquer les architectures **Transformer** au traitement du langage naturel (NLP) — classification de texte, analyse de sentiments, ou génération.

### Concepts clés
- Mécanisme d'attention (Self-Attention, Multi-Head Attention)
- Architecture Encoder / Decoder
- Embeddings contextuels
- Fine-tuning de modèles pré-entraînés (BERT, DistilBERT, etc.)
- Tokenisation (WordPiece, BPE)

### Pipeline
1. Prétraitement du texte et tokenisation
2. Construction ou chargement d'un modèle Transformer
3. Entraînement / fine-tuning
4. Évaluation : accuracy, F1-score, courbes d'apprentissage

### Technologies
`PyTorch` · `HuggingFace Transformers` · `tokenizers` · `datasets` · `sklearn`

---

## 🛠️ Installation

```bash
# Cloner le repo
git clone https://github.com/Kadiss-Ibrahim/Deep-Learning-Academic-Projects.git
cd Deep-Learning-Academic-Projects

# Installer les dépendances
pip install torch torchvision tensorflow keras \
            transformers datasets scikit-learn \
            pandas numpy matplotlib seaborn kagglehub
```

Chaque TP est autonome — ouvrir le notebook `.ipynb` dans Jupyter ou Google Colab.

---

## 📊 Récapitulatif

| TP | Sujet | Tâche | Framework | Modèle |
|---|---|---|---|---|
| TP1 | Fashion-MNIST | Classification d'images | PyTorch | CNN / DenseNet |
| TP2 | Consommation électrique | Régression temporelle | PyTorch | Stacked LSTM |
| TP3 | Consommation carburant | Régression TinyML | TensorFlow/Keras | LSTM léger |
| TP4 | NLP | Classification de texte | PyTorch + HuggingFace | Transformer |

---

## 📄 Licence

Projets académiques — usage éducatif uniquement.
