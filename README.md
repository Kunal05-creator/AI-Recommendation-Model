# AI-Based Clinical Drug Recommendation System with Explainability and Safety Constraints

## Overview

This project presents an AI-based clinical drug recommendation system developed as part of an Integrated B.Tech + M.Tech dissertation in Computer Science and Engineering with a specialization in Artificial Intelligence and Robotics.

The system predicts medications using a patient's longitudinal clinical history extracted from Electronic Health Records (EHR). It combines diagnoses, procedures, previous medications, age, and gender to generate multi-label drug recommendations. An attention mechanism is used to improve the interpretability of predictions by identifying the most influential clinical visits.

The project is implemented using PyTorch and trained on processed data derived from the MIMIC-III clinical database.

---

## Features

- Multi-label clinical drug recommendation
- Patient history based prediction
- Attention-based explainability
- Diagnosis, procedure and medication embeddings
- Age and gender feature integration
- Bidirectional GRU based sequence modeling
- RETAIN-style attention mechanism
- Automatic threshold optimization
- Class imbalance handling using positive class weights
- Weighted oversampling for rare drug samples
- Learning rate scheduling
- Gradient accumulation and gradient clipping
- Early stopping
- Evaluation using multiple performance metrics

---

## Project Structure

```text
AI-Recommendation-Model
│
├── data/
│   ├── train_sequences.pkl
│   ├── val_sequences.pkl
│   ├── test_sequences.pkl
│   ├── diag_vocab.pkl
│   ├── proc_vocab.pkl
│   ├── drug_vocab.pkl
│   └── visit_dataset.csv
│
├── demo/
│   ├── clinical_assistant.py
│   ├── clinical_explainer.py
│   ├── explainable_recommendation.py
│   └── evaluation/
│
├── models/
│   ├── model.py
│   ├── longitudinal_transformer.py
│   ├── graph_encoders.py
│   ├── kg_encoder.py
│   └── rl_model.py
│
├── preprocessing/
│   ├── build_sequences.py
│   ├── build_vocab.py
│   ├── build_visit_dataset.py
│   ├── build_ddi_matrix.py
│   ├── build_drug_graph.py
│   └── build_ddi_and_graph.py
│
├── training/
│   └── train.py
│
├── .gitignore
└── README.md
```

---

## Dataset

The project is based on the MIMIC-III clinical database.

The dataset includes:

- Patient demographics
- Hospital admissions
- Diagnoses
- Procedures
- Prescriptions
- Longitudinal patient history

The original MIMIC-III dataset is **not included** in this repository due to licensing restrictions. Users must obtain access through PhysioNet before reproducing the experiments.

---

## Model Architecture

The recommendation model consists of the following stages:

1. Diagnosis Embedding
2. Procedure Embedding
3. Previous Drug Embedding
4. Age Embedding
5. Gender Embedding
6. Visit Feature Projection
7. Two-layer Bidirectional GRU
8. RETAIN-style Attention Layer
9. Drug Recommendation Layer

The attention mechanism assigns importance scores to previous visits, allowing the model to explain which historical medical events contributed to the final prediction.

---

## Training Pipeline

The model is trained using several techniques to improve prediction quality and stability.

### Loss Function

- Binary Cross Entropy with Logits Loss

### Optimizer

- AdamW

### Learning Rate Scheduler

- ReduceLROnPlateau

### Training Techniques

- Positive class weighting for class imbalance
- Weighted oversampling for rare drugs
- Gradient accumulation
- Gradient clipping
- Early stopping
- Automatic threshold optimization during validation

---

## Evaluation Metrics

Model performance is evaluated using:

- Precision
- Recall
- F1 Score
- Jaccard Score
- Precision-Recall Area Under Curve (PRAUC)

The best performing model is automatically saved based on validation performance.

---

## Explainability

The model incorporates a RETAIN-style attention mechanism to improve transparency.

Attention weights indicate which previous clinical visits contributed most to each prediction, helping users better understand the reasoning behind the recommended medications.

---

## Installation

Clone the repository.

```bash
git clone https://github.com/Kunal05-creator/AI-Recommendation-Model.git
```

Move into the project directory.

```bash
cd AI-Recommendation-Model
```

Install the required dependencies.

```bash
pip install torch numpy pandas scikit-learn
```

---

## Training

Run the training script.

```bash
python training/train.py
```

The best model checkpoint will be saved automatically during training.

---

## Repository Workflow

1. Prepare the MIMIC-III dataset.
2. Build vocabularies.
3. Generate patient visit sequences.
4. Train the recommendation model.
5. Validate model performance.
6. Save the best checkpoint.
7. Evaluate the trained model.
8. Generate explainable drug recommendations.

---

## Future Work

Potential improvements include:

- Drug dosage prediction
- Knowledge graph integration
- Drug-drug interaction aware learning
- Transformer-based sequence modeling
- Integration of laboratory test results
- Web-based clinical decision support system

---

## Disclaimer

This project has been developed for academic and research purposes only.

It should not be used for real-world medical diagnosis or treatment without validation by qualified healthcare professionals.

---

## Citation

If you use this work in your research, please cite the corresponding dissertation.

---

## Author

**Kunal Bansal**

Integrated B.Tech + M.Tech

Computer Science and Engineering

Specialization in Artificial Intelligence and Robotics

Gautam Buddha University

GitHub: https://github.com/Kunal05-creator

---

## License

This project is intended for academic and research purposes.