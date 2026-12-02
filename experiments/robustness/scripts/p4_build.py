"""Step 1: extract compact per-atom arrays from the saved Phase 2B/3 masks and compute molecular descriptors.
No explainer is run. Output: cache/atoms.npz (not shipped; regenerable) and results/molecule_descriptors.csv."""
import csv, os, time, numpy as np, torch
from rdkit import Chem
from rdkit.Chem import GraphDescriptors
from p4_common import *
t0 = time.time(); A = {}
sizes = None
for t in TASKS:
    for e in EXPL:
        ex = torch.load(os.path.join(UPSTREAM, "out", f"{t}_{e}.pt"), weights_only=False)["explanations"]
        n = np.array([x.x.shape[0] for x in ex])
        if sizes is None: sizes = n
        assert (n == sizes).all()                       # same 5,000 split-0 test molecules, same order, in every cell
        sc, sa = [], []
        for x in ex:
            m = torch.nan_to_num(x.node_mask.detach())
            if m.dim() == 2:                              # exactly what evaluate_explanations.get_node_importance does
                sc.append(m.sum(-1).numpy()); sa.append(m.abs().sum(-1).numpy())
            else:
                sc.append(m.numpy())                 # native dtype (PGMExplainer masks are float64)
        A[f"score|{t}|{e}"] = np.concatenate(sc)        # native dtype kept: float32 or float64, as the evaluator sees it
        if sa: A[f"sumabs|{t}|{e}"] = np.concatenate(sa)
        if e == EXPL[0]:
            A[f"gt|{t}"] = np.concatenate([x.gt_node_mask.numpy().astype(bool) for x in ex])
            A[f"y|{t}"] = np.array([int(x.y.flatten()[0]) for x in ex])
            A[f"pred|{t}"] = np.array([int(x.pred.flatten().argmax()) for x in ex])
        print(t, e, A[f"score|{t}|{e}"].dtype, f"{time.time() - t0:.0f}s", flush=True)
A["sizes"] = sizes
np.savez_compressed(os.path.join(CACHE, "atoms.npz"), **A)
rows = list(csv.DictReader(open(os.path.join(UPSTREAM, "data", "data.csv"))))
test_idx = [i for i, r in enumerate(rows) if r["split_0"] == "test"]
suppl = Chem.SDMolSupplier(os.path.join(UPSTREAM, "data", "explanations.sdf"))
with open(os.path.join(RES, "molecule_descriptors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_position", "dataset_index", "chembl_id", "n_atoms", "n_hetero", "hetero_frac", "n_rings", "n_aromatic_atoms",
                "aromatic_frac", "n_elements", "n_bonds", "bertz_ct"])
    for pos, i in enumerate(test_idx):
        mol = suppl[i]; n = mol.GetNumAtoms(); assert n == sizes[pos], (pos, n, sizes[pos])
        sym = [a.GetSymbol() for a in mol.GetAtoms()]; het = sum(s != "C" for s in sym); aro = sum(a.GetIsAromatic() for a in mol.GetAtoms())
        w.writerow([pos, i, rows[i]["ChEMBL ID"], n, het, f"{het / n:.6f}", mol.GetRingInfo().NumRings(), aro, f"{aro / n:.6f}",
                    len(set(sym)), mol.GetNumBonds(), f"{GraphDescriptors.BertzCT(mol):.3f}"])
print("done", f"{time.time() - t0:.0f}s")
