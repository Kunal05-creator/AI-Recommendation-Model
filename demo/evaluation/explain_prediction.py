import torch
import numpy as np
import matplotlib.pyplot as plt

def explain_prediction(model, sample, drug_vocab, top_k=5):
    """
    model: trained DrugRecommendationModel
    sample: dict with "history" (list of visits) and "target_drugs" (list of ints)
    """
    model.eval()
    with torch.no_grad():
        logits, _, attn_weights = model(sample["history"])
    probs = torch.sigmoid(logits).squeeze().numpy()
    # Get top‑k recommended drugs
    top_indices = np.argsort(probs)[-top_k:][::-1]
    # Map indices to drug names (reverse drug_vocab)
    idx2drug = {v: k for k, v in drug_vocab.items()}
    recommendations = [(idx2drug[i], probs[i]) for i in top_indices if probs[i] > 0.1]
    # Attention over visits
    attn = attn_weights.squeeze().numpy()
    print(f"Most important visits (index, weight): {list(enumerate(attn))}")
    # Plot attention
    plt.bar(range(len(attn)), attn)
    plt.xlabel("Visit index (0 = oldest)")
    plt.ylabel("Attention weight")
    plt.title("Visit‑level importance for prediction")
    plt.show()
    return recommendations