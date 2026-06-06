import torch

class ClinicalExplainer:
    def __init__(self, drug_vocab, diag_vocab, drug_to_class=None):
        # vocab: name -> idx
        self.drug_vocab = drug_vocab
        self.diag_vocab = diag_vocab
        # reverse mappings
        self.idx_to_drug = {idx: name for name, idx in drug_vocab.items()}
        self.idx_to_diag = {idx: code for code, idx in diag_vocab.items()}
        self.drug_to_class = drug_to_class or {}

    def explain_recommendation(self, patient_history, drug_id, model, attention_weights):
        # Handle attention weights (could be scalar for single visit)
        attn = attention_weights.squeeze()
        if attn.dim() == 0:
            attn = attn.unsqueeze(0)
        n_visits = len(attn)
        top_visits = attn.topk(min(3, n_visits)).indices.tolist() if n_visits > 0 else []

        # Get top diagnoses (simplified: use last visit's diagnoses)
        top_diags = self._get_last_visit_diagnoses(patient_history)

        drug_name = self.idx_to_drug.get(drug_id, "Unknown Drug")

        with torch.no_grad():
            logits, _, _ = model(patient_history)
            prob = torch.sigmoid(logits)[0, drug_id].item()

        return {
            'drug': drug_name,
            'probability': prob,
            'key_diagnoses': [self.idx_to_diag.get(d, "Unknown") for d in top_diags[:3]],
            'relevant_visits': top_visits,
            'ddi_warnings': self._check_ddi(drug_id, patient_history[-1].get("drugs", []) if patient_history else []),
            'reasoning': self._template_reasoning(drug_name, top_diags),
            'confidence': prob
        }

    def _get_last_visit_diagnoses(self, patient_history):
        if patient_history and patient_history[-1].get("diag"):
            return patient_history[-1]["diag"][:3]
        return []

    def _check_ddi(self, drug_id, current_meds):
        # TODO: implement DDI check if matrix available
        return []

    def _template_reasoning(self, drug_name, top_diags):
        templates = {
            'warfarin': "Anticoagulation recommended for {diag}",
            'metoprolol': "Beta-blocker indicated for heart rate control in {diag}",
            'furosemide': "Diuretic therapy for fluid overload in {diag}",
        }
        diag_name = self.idx_to_diag.get(top_diags[0], "patient condition") if top_diags else "patient condition"
        return templates.get(drug_name, "Recommended based on {diag}").format(diag=diag_name)