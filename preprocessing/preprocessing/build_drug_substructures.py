import pickle
import numpy as np
import sys

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("RDKit not installed. Using random substructure vectors.")

# Load drug vocabulary
with open("data/drug_vocab.pkl", "rb") as f:
    drug_vocab = pickle.load(f)

# You need a mapping from drug name to SMILES.
# For MIMIC, you can create a file `data/drug_smiles.pkl` with {drug_name: smiles}.
# If you don't have it, we will use random fingerprints.
smiles_path = "data/drug_smiles.pkl"
if RDKIT_AVAILABLE and os.path.exists(smiles_path):
    with open(smiles_path, "rb") as f:
        drug_smiles = pickle.load(f)
    print("Loaded drug SMILES from file.")
else:
    drug_smiles = None
    print("No SMILES file found. Using random fingerprints.")

substruct_dim = 256
substructure_vectors = np.zeros((len(drug_vocab), substruct_dim))

for drug_name, idx in drug_vocab.items():
    if RDKIT_AVAILABLE and drug_smiles and drug_name in drug_smiles:
        smiles = drug_smiles[drug_name]
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=substruct_dim)
            arr = np.zeros((1,), dtype=int)
            # Convert bit vector to numpy array
            substructure_vectors[idx] = np.array(list(fp.ToBitString()), dtype=np.float32)
        else:
            substructure_vectors[idx] = np.random.randn(substruct_dim) * 0.01
    else:
        substructure_vectors[idx] = np.random.randn(substruct_dim) * 0.01

# Save
with open("data/drug_substructures.pkl", "wb") as f:
    pickle.dump(substructure_vectors, f)
print(f"Saved drug substructures: {substructure_vectors.shape}")