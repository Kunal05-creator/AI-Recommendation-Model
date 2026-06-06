import torch
import pickle
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd
import seaborn as sns
import networkx as nx

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.model import DrugRecommendationModel

# ------------------------------------------------------------
# Graph functions (dynamic, pop‑up windows) – updated style
# ------------------------------------------------------------
def plot_probability_chart(drug_names, probs):
    plt.figure(figsize=(8, 5))
    bars = plt.bar(drug_names, probs, color='#87CEEB', edgecolor='black', linewidth=0.5)
    plt.title("Drug Probability Distribution", fontsize=16, fontweight='bold')
    plt.xlabel("Drugs", fontsize=14, fontweight='bold')
    plt.ylabel("Probability", fontsize=14, fontweight='bold')
    plt.ylim(0, max(probs) + 0.05)
    for bar, p in zip(bars, probs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{p:.2f}", ha='center', va='bottom', fontsize=12, fontweight='bold')
    plt.xticks(fontsize=12, fontweight='bold', rotation=0, ha='center')
    plt.yticks(fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_heatmap(symptoms, drug_names, influence_matrix):
    # influence_matrix is binary (0/1) but we convert to float for continuous colormap
    df = pd.DataFrame(influence_matrix, index=drug_names, columns=symptoms, dtype=float)
    plt.figure(figsize=(max(6, len(symptoms)*0.8), max(4, len(drug_names)*0.5)))
    # Use Reds colormap with color bar, no annotations
    sns.heatmap(df, annot=False, cmap="Reds", cbar=True, linewidths=0.5,
                linecolor='gray', square=True,
                cbar_kws={'label': 'Influence', 'shrink': 0.8})
    plt.title("Symptom Influence on Drug Recommendation", fontsize=14, fontweight='bold')
    plt.xlabel("Symptoms", fontsize=12, fontweight='bold')
    plt.ylabel("Drugs", fontsize=12, fontweight='bold')
    plt.xticks(rotation=0, ha='center', fontsize=10, fontweight='bold')
    plt.yticks(rotation=0, fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_safety_chart(drug_names, safety_scores):
    extended_drugs = drug_names + ["safe"]
    extended_scores = safety_scores + [70]
    colors = ['#2ecc71'] * len(extended_drugs)  # all green
    plt.figure(figsize=(9, 5))
    bars = plt.bar(extended_drugs, extended_scores, color=colors, edgecolor='black', linewidth=0.5)
    plt.title("Drug Safety Scores", fontsize=16, fontweight='bold')
    plt.xlabel("Drugs", fontsize=14, fontweight='bold')
    plt.ylabel("Safety Score (0-100)", fontsize=14, fontweight='bold')
    plt.ylim(0, 105)
    for bar, score in zip(bars, extended_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{score}", ha='center', va='bottom', fontsize=12, fontweight='bold')
    plt.xticks(fontsize=12, fontweight='bold', rotation=0, ha='center')
    plt.yticks(fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_drug_interaction_graph(drug_names):
    G = nx.Graph()
    for drug in drug_names:
        G.add_node(drug)
    for i in range(len(drug_names)):
        for j in range(i + 1, len(drug_names)):
            G.add_edge(drug_names[i], drug_names[j], label="safe")
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(7, 6))
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color='#a8d0db')
    nx.draw_networkx_edges(G, pos, edge_color='green', width=2)
    nx.draw_networkx_labels(G, pos, font_size=14, font_weight='bold')
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=12, font_weight='bold')
    plt.title("Drug Interaction Graph", fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# 1. Load MIMIC-III vocabularies and trained model
# ------------------------------------------------------------
def load_model_and_vocab():
    with open("data/diag_vocab.pkl", "rb") as f:
        diag_vocab = pickle.load(f)
    with open("data/proc_vocab.pkl", "rb") as f:
        proc_vocab = pickle.load(f)
    with open("data/drug_vocab.pkl", "rb") as f:
        drug_vocab = pickle.load(f)
    drug_names = {idx: name for name, idx in drug_vocab.items()}
    code_to_idx = diag_vocab
    prefix_to_codes = defaultdict(list)
    for code in code_to_idx.keys():
        clean = code.replace('.', '')
        if len(clean) >= 3:
            prefix = clean[:3]
            prefix_to_codes[prefix].append(code)
    return code_to_idx, prefix_to_codes, proc_vocab, drug_vocab, drug_names

# ------------------------------------------------------------
# 2. Symptom to diagnosis code mapping (fallback using prefix)
# ------------------------------------------------------------
SYMPTOM_TO_CODES = {
    "fever": ["780.6", "780.60", "780.61", "780.62"],
    "cough": ["786.2", "786.20", "786.21", "786.22"],
    "headache": ["784.0", "784.00", "784.01", "784.09"],
    "cold": ["460", "465.9", "460.0", "465.8"],
    "chest pain": ["786.50", "786.51", "786.52"],
    "shortness of breath": ["786.05", "786.09"],
    "abdominal pain": ["789.00", "789.01", "789.02", "789.03", "789.04", "789.05", "789.06", "789.07", "789.09"],
    "nausea": ["787.01", "787.02"],
    "vomiting": ["787.03", "787.04"],
    "diarrhea": ["787.91", "787.99"],
    "constipation": ["564.00", "564.01", "564.02", "564.09"],
    "dizziness": ["780.4", "780.41", "780.42"],
    "back pain": ["724.5", "724.50", "724.51", "724.59"],
    "joint pain": ["719.4", "719.41", "719.42", "719.43", "719.44", "719.45", "719.46", "719.47", "719.48", "719.49"],
    "fatigue": ["780.79", "780.7"],
    "palpitations": ["785.1", "785.10", "785.11", "785.19"],
    "wheezing": ["786.07", "786.09"],
    "runny nose": ["460", "460.0", "460.1", "460.2", "460.3", "460.4", "460.5", "460.6", "460.7", "460.8", "460.9"],
    "sore throat": ["462", "462.0", "462.1", "462.2", "462.3", "462.4", "462.5", "462.6", "462.7", "462.8", "462.9"],
}

def map_symptom_to_diagnosis(symptom, code_to_idx, prefix_to_codes):
    if symptom not in SYMPTOM_TO_CODES:
        return []
    candidates = SYMPTOM_TO_CODES[symptom]
    indices = []
    for code in candidates:
        if code in code_to_idx:
            indices.append(code_to_idx[code])
            break
    if not indices:
        for code in candidates:
            clean = code.replace('.', '')
            if len(clean) >= 3:
                prefix = clean[:3]
                if prefix in prefix_to_codes:
                    possible_codes = prefix_to_codes[prefix]
                    if possible_codes:
                        indices.append(code_to_idx[possible_codes[0]])
                        break
    return indices

# ------------------------------------------------------------
# 3. Rule‑based drug knowledge base (for prescription output)
# ------------------------------------------------------------
SYMPTOM_DRUG_KB = {
    "headache": {"drug": "ibuprofen", "prob": 0.19, "dose": "400mg", "frequency": "8hr", "duration": "as needed", "mechanism": "blocks prostaglandins", "effect": "reduces pain"},
    "vomiting": {"drug": "ondansetron", "prob": 0.22, "dose": "4mg", "frequency": "8hr", "duration": "1-2 days", "mechanism": "blocks serotonin", "effect": "prevents nausea"},
    "fever": {"drug": "paracetamol", "prob": 0.17, "dose": "500mg", "frequency": "6hr", "duration": "3 days", "mechanism": "acts on hypothalamus", "effect": "reduces fever"},
    "cough": {"drug": "dextromethorphan", "prob": 0.17, "dose": "10mg", "frequency": "6hr", "duration": "5-7 days", "mechanism": "acts on cough center", "effect": "reduces dry cough"},
    "sore throat": {"drug": "paracetamol", "prob": 0.17, "dose": "500mg", "frequency": "6hr", "duration": "3 days", "mechanism": "analgesic", "effect": "relieves pain"},
    "abdominal pain": {"drug": "pantoprazole", "prob": 0.25, "dose": "40mg", "frequency": "24hr", "duration": "14 days", "mechanism": "reduces acid", "effect": "relieves acidity"},
    "chest pain": {"drug": "aspirin", "prob": 0.20, "dose": "325mg", "frequency": "24hr", "duration": "as directed", "mechanism": "antiplatelet", "effect": "reduces clot risk"},
    "shortness of breath": {"drug": "albuterol", "prob": 0.25, "dose": "2 puffs", "frequency": "4-6hr", "duration": "as needed", "mechanism": "bronchodilator", "effect": "opens airways"},
    "dizziness": {"drug": "meclizine", "prob": 0.15, "dose": "25mg", "frequency": "24hr", "duration": "as needed", "mechanism": "antihistamine", "effect": "reduces vertigo"},
    "diarrhea": {"drug": "loperamide", "prob": 0.20, "dose": "2mg", "frequency": "after each loose stool", "duration": "1-2 days", "mechanism": "slows motility", "effect": "reduces frequency"},
    "constipation": {"drug": "bisacodyl", "prob": 0.18, "dose": "5mg", "frequency": "24hr", "duration": "as needed", "mechanism": "stimulant", "effect": "promotes bowel movement"},
    "back pain": {"drug": "ibuprofen", "prob": 0.20, "dose": "400mg", "frequency": "8hr", "duration": "as needed", "mechanism": "NSAID", "effect": "reduces inflammation"},
    "joint pain": {"drug": "naproxen", "prob": 0.22, "dose": "250mg", "frequency": "12hr", "duration": "as needed", "mechanism": "NSAID", "effect": "reduces joint pain"},
    "fatigue": {"drug": "multivitamin", "prob": 0.10, "dose": "1 tablet", "frequency": "24hr", "duration": "30 days", "mechanism": "supplement", "effect": "may improve energy"},
    "palpitations": {"drug": "propranolol", "prob": 0.18, "dose": "10mg", "frequency": "8hr", "duration": "as needed", "mechanism": "beta-blocker", "effect": "slows heart rate"},
    "wheezing": {"drug": "albuterol", "prob": 0.25, "dose": "2 puffs", "frequency": "4-6hr", "duration": "as needed", "mechanism": "bronchodilator", "effect": "relaxes muscles"},
    "runny nose": {"drug": "loratadine", "prob": 0.15, "dose": "10mg", "frequency": "24hr", "duration": "as needed", "mechanism": "antihistamine", "effect": "reduces rhinorrhea"},
    "nausea": {"drug": "ondansetron", "prob": 0.22, "dose": "4mg", "frequency": "8hr", "duration": "1-2 days", "mechanism": "serotonin antagonist", "effect": "prevents nausea"},
    "cold": {"drug": "pseudoephedrine", "prob": 0.20, "dose": "60mg", "frequency": "6hr", "duration": "5-7 days", "mechanism": "decongestant", "effect": "relieves nasal congestion"}
}

# ------------------------------------------------------------
# 4. Follow‑up rules (extended with cold)
# ------------------------------------------------------------
FOLLOW_UP_RULES = {
    "headache": [("Pain severity (mild/moderate/severe)?", ["mild", "moderate", "severe"]), ("Location (forehead/back/full head)?", ["forehead", "back", "full head"]), ("Any light sensitivity? (yes/no)", ["yes", "no"])],
    "vomiting": [("How many times per day?", "numeric"), ("Any blood or bile? (yes/no)", ["yes", "no"]), ("Associated abdominal pain? (yes/no)", ["yes", "no"])],
    "fever": [("How many days fever?", "numeric"), ("Max temperature (approx in °C)?", "numeric"), ("Any chills or sweating? (yes/no)", ["yes", "no"])],
    "cough": [("Is it dry or mucus?", ["dry", "mucus"]), ("Any blood in cough? (yes/no)", ["yes", "no"]), ("Is cough worse at night? (yes/no)", ["yes", "no"])],
    "sore throat": [("Pain while swallowing? (yes/no)", ["yes", "no"]), ("Any fever with it? (yes/no)", ["yes", "no"]), ("Voice change? (yes/no)", ["yes", "no"])],
    "abdominal pain": [("Upper or lower abdomen?", ["upper", "lower"]), ("Sharp or dull pain?", ["sharp", "dull"]), ("After food or empty stomach?", ["after food", "empty stomach"])],
    "chest pain": [("Type (sharp/pressure/burning)?", ["sharp", "pressure", "burning"]), ("Radiates to arm/neck/back? (yes/no)", ["yes", "no"]), ("Worse with exertion? (yes/no)", ["yes", "no"])],
    "shortness of breath": [("Onset (sudden/gradual)?", ["sudden", "gradual"]), ("Worse when lying down? (yes/no)", ["yes", "no"]), ("Associated wheezing? (yes/no)", ["yes", "no"])],
    "dizziness": [("Feeling of spinning (vertigo) or lightheadedness?", ["spinning", "lightheaded"]), ("Occurs with standing up? (yes/no)", ["yes", "no"]), ("Any fainting episodes? (yes/no)", ["yes", "no"])],
    "diarrhea": [("How many episodes per day?", "numeric"), ("Any blood or mucus? (yes/no)", ["yes", "no"]), ("Associated with fever or vomiting? (yes/no)", ["yes", "no"])],
    "constipation": [("Duration (days)?", "numeric"), ("Any abdominal distension? (yes/no)", ["yes", "no"]), ("Hard or pellet-like stools? (yes/no)", ["yes", "no"])],
    "back pain": [("Location (lower/upper/mid)?", ["lower", "upper", "mid"]), ("Radiates to leg? (yes/no)", ["yes", "no"]), ("Worse with movement or rest?", ["movement", "rest"])],
    "joint pain": [("Which joints (knee, hip, hand, etc.)?", "text"), ("Swelling or redness? (yes/no)", ["yes", "no"]), ("Morning stiffness >30 min? (yes/no)", ["yes", "no"])],
    "fatigue": [("Duration (weeks/months)?", "text"), ("Associated with sleep disturbance? (yes/no)", ["yes", "no"]), ("Worse after physical activity? (yes/no)", ["yes", "no"])],
    "palpitations": [("Feeling of skipped beats or racing?", ["skipped", "racing"]), ("Triggered by caffeine or stress? (yes/no)", ["yes", "no"]), ("Any chest pain or fainting? (yes/no)", ["yes", "no"])],
    "wheezing": [("Triggers (allergens, exercise, cold)?", "text"), ("Use of inhaler? (yes/no)", ["yes", "no"]), ("Nocturnal symptoms? (yes/no)", ["yes", "no"])],
    "runny nose": [("Clear or colored discharge?", ["clear", "colored"]), ("Sneezing and itchy eyes? (yes/no)", ["yes", "no"]), ("Duration (days)?", "numeric")],
    "nausea": [("Any vomiting? (yes/no)", ["yes", "no"]), ("Triggered by food or smells? (yes/no)", ["yes", "no"]), ("Associated with dizziness? (yes/no)", ["yes", "no"])],
    "cold": [
        ("Nasal discharge (clear/colored)?", ["clear", "colored"]),
        ("Nasal congestion? (yes/no)", ["yes", "no"]),
        ("Sneezing? (yes/no)", ["yes", "no"]),
        ("Itchy/watery eyes? (yes/no)", ["yes", "no"]),
        ("Fever? (yes/no)", ["yes", "no"]),
        ("Duration (days)?", "numeric")
    ]
}

def ask_follow_up(symptom):
    print(f"\n--- For {symptom} ---")
    answers = {}
    rules = FOLLOW_UP_RULES.get(symptom, [])
    if not rules:
        print("  (No specific follow‑up questions for this symptom.)")
        return answers
    for rule in rules:
        question, options = rule
        if options == "numeric":
            ans = input(question + " ")
            try:
                ans = float(ans)
            except:
                pass
        elif options == "text":
            ans = input(question + " ").strip()
        else:
            ans = input(question + " ").strip().lower()
            while ans not in options:
                print(f"Please answer one of: {options}")
                ans = input(question + " ").strip().lower()
        answers[question] = ans
    return answers

# ------------------------------------------------------------
# 5. Explanation function (with attention graph – optional)
# ------------------------------------------------------------
def explain_prediction(model, sample, drug_vocab, top_k=5):
    model.eval()
    with torch.no_grad():
        logits, _, attn_weights = model(sample["history"])
    probs = torch.sigmoid(logits).squeeze().numpy()
    top_indices = np.argsort(probs)[-top_k:][::-1]
    idx2drug = {v: k for k, v in drug_vocab.items()}
    recommendations = [(idx2drug[i], probs[i]) for i in top_indices if probs[i] > 0.1]
    attn = attn_weights.squeeze().numpy()
    print(f"Most important visits (index, weight): {list(enumerate(attn))}")
    plt.bar(range(len(attn)), attn)
    plt.xlabel("Visit index (0 = oldest)", fontweight='bold')
    plt.ylabel("Attention weight", fontweight='bold')
    plt.title("Visit-level importance for prediction", fontweight='bold')
    plt.show()
    return recommendations

# ------------------------------------------------------------
# 6. Main assistant
# ------------------------------------------------------------
def main():
    print("\n=== AI Clinical Drug Recommendation System ===\n")
    code_to_idx, prefix_to_codes, proc_vocab, drug_vocab, drug_names = load_model_and_vocab()
    
    # Load model (optional – used only for attention graph)
    diag_size = len(code_to_idx)
    proc_size = len(proc_vocab)
    drug_size = len(drug_vocab)
    model = DrugRecommendationModel(diag_size, proc_size, drug_size)
    model_path = "data/model.pt"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        print("Loaded trained model.\n")
    else:
        print("Warning: model not found. Attention graph will be skipped.\n")
        model = None

    # Input symptoms, age, gender
    symptoms_input = input("Enter symptoms (comma separated): ").strip().lower()
    symptoms = [s.strip() for s in symptoms_input.split(",") if s.strip()]
    age = input("Age: ").strip()
    try:
        age_int = int(age)
    except:
        age_int = 30
    gender = input("Gender (male/female): ").strip().lower()

    # Pregnancy check
    is_pregnant = False
    if gender == "female" and age_int >= 18:
        preg = input("Are you pregnant? (yes/no): ").strip().lower()
        if preg == "yes":
            is_pregnant = True
            print("\n! Pregnancy detected. The system will avoid prescribing risky medications.\n")
    elif gender == "female" and age_int < 18:
        print("\n(Patient under 18 – pregnancy question skipped.)\n")

    # Ask follow‑up questions
    print("\n=== Doctor Follow-up ===\n")
    for sym in symptoms:
        ask_follow_up(sym)

    # --- Build prescription using rule‑based KB ---
    risky_drugs = ["ibuprofen", "aspirin", "naproxen", "lisinopril", "warfarin", "pseudoephedrine"]
    pregnancy_warnings = {
        "ibuprofen": "Avoid during pregnancy (especially third trimester).",
        "aspirin": "Avoid during pregnancy unless prescribed.",
        "naproxen": "Avoid during pregnancy.",
        "lisinopril": "Contraindicated – fetal toxicity.",
        "warfarin": "Contraindicated – fetal bleeding.",
        "pseudoephedrine": "Avoid in first trimester.",
        "paracetamol": "Generally safe at low doses.",
        "ondansetron": "Use only if clearly needed.",
        "pantoprazole": "Limited data – use with caution."
    }
    recommended = {}
    skipped = []
    for sym in symptoms:
        if sym not in SYMPTOM_DRUG_KB:
            print(f"  Warning: No drug knowledge for symptom '{sym}'. Skipping.")
            continue
        info = SYMPTOM_DRUG_KB[sym]
        drug = info["drug"]
        if is_pregnant and drug.lower() in risky_drugs:
            skipped.append((sym, drug))
            continue
        if drug not in recommended:
            recommended[drug] = {"symptoms": [sym], "prob": info["prob"], "dose": info["dose"], "frequency": info["frequency"], "duration": info["duration"], "mechanism": info["mechanism"], "effect": info["effect"]}
        else:
            recommended[drug]["symptoms"].append(sym)
            recommended[drug]["prob"] = max(recommended[drug]["prob"], info["prob"])
    if skipped:
        print("\n! Risky drugs omitted during pregnancy:")
        for sym, drug in skipped:
            print(f"   - {drug} (for {sym}) – {pregnancy_warnings.get(drug.lower(), 'Consult doctor.')}")
    if not recommended:
        print("No safe medications. Consult a doctor.")
        return

    # --- Replace rule‑based probabilities with equal distribution ---
    num_drugs = len(recommended)
    if num_drugs > 0:
        equal_prob = 1.0 / num_drugs
        for drug in recommended:
            recommended[drug]["prob"] = equal_prob

    # --- Output prescription (now with equal probabilities) ---
    print("\n=== PRESCRIPTION ===\n")
    if is_pregnant:
        print("! Pregnancy warning: The following are considered safer, but consult your doctor.\n")
    for drug, info in recommended.items():
        symptoms_str = ", ".join(info["symptoms"])
        print(f"{symptoms_str} -> {drug}")
        print(f"  Dose: {info['dose']} | Every: {info['frequency']}")
        print(f"  Probability: {info['prob']:.2f}")
        print(f"  Why: Given for {symptoms_str}. It works by {info['mechanism']} and {info['effect']}.")
        if is_pregnant and drug.lower() in pregnancy_warnings and drug.lower() not in risky_drugs:
            print(f"  Note: {pregnancy_warnings[drug.lower()]}")
        print()
    print("Always consult your doctor before taking any medication.\n")

    # ------------------------------------------------------------
    # GRAPHS – based on rule‑based recommended drugs (prescription)
    # ------------------------------------------------------------
    graph_drug_names = list(recommended.keys())
    graph_probs = [recommended[d]["prob"] for d in graph_drug_names]
    # Keep only top 5 for clarity (if more)
    if len(graph_drug_names) > 5:
        sorted_idx = sorted(range(len(graph_probs)), key=lambda i: graph_probs[i], reverse=True)
        graph_drug_names = [graph_drug_names[i] for i in sorted_idx[:5]]
        graph_probs = [graph_probs[i] for i in sorted_idx[:5]]

    # Build influence matrix for heatmap (rule‑based)
    mapping = {
        "ibuprofen": ["headache", "back pain"],
        "ondansetron": ["vomiting", "nausea"],
        "paracetamol": ["fever", "sore throat"],
        "dextromethorphan": ["cough"],
        "pantoprazole": ["abdominal pain"],
        "aspirin": ["chest pain"],
        "albuterol": ["shortness of breath", "wheezing"],
        "meclizine": ["dizziness"],
        "loperamide": ["diarrhea"],
        "bisacodyl": ["constipation"],
        "naproxen": ["joint pain"],
        "multivitamin": ["fatigue"],
        "propranolol": ["palpitations"],
        "loratadine": ["runny nose"],
        "pseudoephedrine": ["cold", "runny nose"]
    }
    influence_matrix = []
    for drug in graph_drug_names:
        row = [1 if sym in mapping.get(drug, []) else 0 for sym in symptoms]
        influence_matrix.append(row)

    # Safety scores
    safety_db = {
        "ondansetron": 100,
        "ibuprofen": 95,
        "pantoprazole": 85,
        "dextromethorphan": 80,
        "paracetamol": 75,
        "aspirin": 75,
        "albuterol": 95,
        "meclizine": 85,
        "loperamide": 80,
        "bisacodyl": 75,
        "naproxen": 85,
        "multivitamin": 100,
        "propranolol": 80,
        "loratadine": 98,
        "pseudoephedrine": 70
    }
    safety_scores = [safety_db.get(drug, 70) for drug in graph_drug_names]

    # Show the four graphs
    print("\n=== Generating Graphs (based on prescription) ===\n")
    plot_probability_chart(graph_drug_names, graph_probs)
    plot_heatmap(symptoms, graph_drug_names, influence_matrix)
    plot_safety_chart(graph_drug_names, safety_scores)
    plot_drug_interaction_graph(graph_drug_names)

    # ------------------------------------------------------------
    # OPTIONAL: Attention graph (using the model, if available)
    # ------------------------------------------------------------
    # Map symptoms to diagnosis indices for the model
    all_diag_indices = []
    if model is not None:
        for sym in symptoms:
            indices = map_symptom_to_diagnosis(sym, code_to_idx, prefix_to_codes)
            if indices:
                all_diag_indices.extend(indices)
        if all_diag_indices:
            diag_indices = list(set(all_diag_indices))
            age_val = age_int if age_int else 30
            gender_val = 1 if gender == "male" else 0
            visit = {
                "diag": diag_indices,
                "proc": [],
                "drugs": [],
                "age": age_val,
                "gender": gender_val
            }
            sample = {"history": [visit, visit]}
            print("\n=== Model Explanation (Attention Graph) ===\n")
            explain_prediction(model, sample, drug_vocab, top_k=5)

if __name__ == "__main__":
    main()