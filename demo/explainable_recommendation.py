import pickle
import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.model import DrugRecommendationModel
from demo.clinical_explainer import ClinicalExplainer

def load_vocab(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def main():
    # Paths
    diag_path = "data/diag_vocab.pkl"
    proc_path = "data/proc_vocab.pkl"
    drug_path = "data/drug_vocab.pkl"
    model_path = "data/model.pt"
    test_seq_path = "data/test_sequences.pkl"

    # Load vocabularies
    diag_vocab = load_vocab(diag_path)
    proc_vocab = load_vocab(proc_path)
    drug_vocab = load_vocab(drug_path)

    # Model parameters (must match training)
    diag_size = len(diag_vocab)
    proc_size = len(proc_vocab)
    drug_size = len(drug_vocab)

    model = DrugRecommendationModel(
        diag_size, proc_size, drug_size,
        embed_dim=128, hidden_dim=256,
        drug_graph=None, ddi_matrix=None, substructure_vectors=None
    )
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # Load test sequences
    with open(test_seq_path, "rb") as f:
        test_sequences = pickle.load(f)

    # Take a sample patient
    sample = test_sequences[0]
    history = sample["history"]
    target_drugs = sample["target_drugs"]

    # Forward pass
    with torch.no_grad():
        drug_logits, _, attn_weights = model(history)
        probs = torch.sigmoid(drug_logits).squeeze()

    # Choose highest probability drug
    drug_id = torch.argmax(probs).item()

    # Create explainer
    explainer = ClinicalExplainer(drug_vocab, diag_vocab)

    # Generate explanation
    explanation = explainer.explain_recommendation(history, drug_id, model, attn_weights)

    # Print
    print("=== Explainable Recommendation Demo ===")
    print(f"Patient has {len(history)} visit(s).")
    print(f"Top recommended drug: {explanation['drug']} (probability {explanation['probability']:.3f})")
    print(f"Key diagnoses: {explanation['key_diagnoses']}")
    print(f"Most important visits (index): {explanation['relevant_visits']}")
    print(f"Reasoning: {explanation['reasoning']}")
    print(f"Actual prescribed drugs: {[list(drug_vocab.keys())[list(drug_vocab.values()).index(d)] for d in target_drugs[:5]]}...")  # show first 5

if __name__ == "__main__":
    main()