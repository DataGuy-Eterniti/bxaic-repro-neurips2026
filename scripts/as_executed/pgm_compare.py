"""Compare two fixes for the PGMExplainer argpartition crash on the 50-molecule PAINS benchmark,
with matched per-graph seeds (seed = 123 + dataset index). NOT a reproduction result.
 A 'clamp'  : kth clamped to len-1 inside argpartition -> candidate set = all n nodes (authors' intent).
 B 'nminus1': max_subgraph_size = n_nodes - 1 (Phase 2B timing workaround)."""
import json, time, numpy as np, torch
import torch_geometric.contrib.explain.pgm_explainer as pgm_mod
from torch_geometric.contrib.explain import PGMExplainer
from torch_geometric.nn.conv import MessagePassing
from bxaic import XAIMolecularDataset
from train_model import get_model, set_seed
from extract_explanations import Wrap
from evaluate_explanations import no_outliers
from sklearn.metrics import roc_auc_score
from pgm_shim import install_clamp, uninstall_clamp

ck = torch.load("models_weights/PAINS_0_GIN.pt", map_location="cpu", weights_only=False)
ds = XAIMolecularDataset("data", "PAINS"); _, _, te = ds.get_splits(0)
y = torch.tensor([int(ds[i].y) for i in te.tolist()]); rs = np.random.RandomState(123)
pos = np.sort(rs.choice(te[y == 1].numpy(), 25, replace=False)); neg = np.sort(rs.choice(te[y == 0].numpy(), 25, replace=False))
idx = np.concatenate([pos, neg]).tolist()
model = get_model(**ck["model_args"]); model.load_state_dict(ck["state_dict"])
for m in model.modules():
    if isinstance(m, MessagePassing) and not hasattr(m, "in_channels"):
        m.in_channels = m.nn.channel_list[0]; m.out_channels = m.nn.channel_list[-1]
model.eval(); wrapper = Wrap(model)
mc = dict(mode="multiclass_classification", task_level="graph", return_type="probs")
ec = dict(explanation_type="phenomenon", node_mask_type="object", edge_mask_type=None)
def run(variant):
    out = []
    for i in idx:
        data = ds[i]; n = data.x.shape[0]; set_seed(123 + i); t = time.time()
        ex = PGMExplainer(perturbation_mode="zero", num_samples=100, max_subgraph_size=n if variant == "clamp" else n - 1)
        ex.connect(model_config=mc, explainer_config=ec)
        e = ex(wrapper, data.x, data.edge_index, target=data.y); dt = time.time() - t
        mask = torch.nan_to_num(1 - e.pgm_stats).float(); gt = data.expl_node_mask
        kind, score = ("NE", no_outliers(mask)) if gt.min() == gt.max() else ("SE", float(roc_auc_score(gt, mask)))
        out.append(dict(dataset_idx=int(i), y=int(data.y), n_nodes=n, seconds=dt, kind=kind, score=score, node_mask=mask.tolist()))
    return out
install_clamp(); A = run("clamp"); uninstall_clamp(); B = run("nminus1")
def summ(r):
    return {k: dict(n=sum(x["kind"] == k for x in r), mean=float(np.mean([x["score"] for x in r if x["kind"] == k]))) for k in ("NE", "SE")} | dict(mean_s=float(np.mean([x["seconds"] for x in r])))
diff = [float(np.abs(np.array(a["node_mask"]) - np.array(b["node_mask"])).max()) for a, b in zip(A, B)]
ndiff = [int((np.abs(np.array(a["node_mask"]) - np.array(b["node_mask"])) > 1e-6).sum()) for a, b in zip(A, B)]
res = dict(clamp=summ(A), nminus1=summ(B), graphs_with_identical_masks=int(sum(d < 1e-6 for d in diff)), max_abs_mask_diff=max(diff),
           mean_nodes_differing=float(np.mean(ndiff)), score_changes=int(sum(abs(a["score"] - b["score"]) > 1e-9 for a, b in zip(A, B))))
print(json.dumps(res, indent=1)); json.dump(dict(summary=res, clamp=A, nminus1=B), open("out/pgm_compare_PAINS50.json", "w"))
