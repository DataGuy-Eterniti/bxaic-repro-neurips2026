"""PGMExplainer feasibility benchmark (NOT a reproduction result).
Mirrors the PGMExplainer branch of extract_explanations.py (lines 179-208) on 50 PAINS test
molecules: 25 positive + 25 negative, sampled with numpy RandomState(123) from split_0 test."""
import time, json, resource, numpy as np, torch
from torch_geometric.contrib.explain import PGMExplainer
from torch_geometric.nn.conv import MessagePassing
from bxaic import XAIMolecularDataset
from train_model import get_model, set_seed
from extract_explanations import Wrap
from evaluate_explanations import no_outliers
from sklearn.metrics import roc_auc_score
set_seed(123)
# Authors' call uses max_subgraph_size = n_nodes, which raises "kth out of bounds" in PyG 2.5.3
# (pgm_explainer.py:224). For TIMING ONLY we use n_nodes - 1. This is a deviation, not the authors' config.
import os; MSS_OFFSET = int(os.environ.get("MSS_OFFSET", "0"))
ck = torch.load("models_weights/PAINS_0_GIN.pt", map_location="cpu", weights_only=False)
ds = XAIMolecularDataset("data", "PAINS"); _, _, te = ds.get_splits(0)
y = torch.tensor([int(ds[i].y) for i in te.tolist()])
rs = np.random.RandomState(123)
pos = np.sort(rs.choice(te[y == 1].numpy(), 25, replace=False)); neg = np.sort(rs.choice(te[y == 0].numpy(), 25, replace=False))
idx = np.concatenate([pos, neg]).tolist()
model = get_model(**ck["model_args"]); model.load_state_dict(ck["state_dict"])
for m in model.modules():
    if isinstance(m, MessagePassing) and not hasattr(m, "in_channels"):
        m.in_channels = m.nn.channel_list[0]; m.out_channels = m.nn.channel_list[-1]
model.eval(); wrapper = Wrap(model)
model_config = dict(mode="multiclass_classification", task_level="graph", return_type="probs")
explainer_config = dict(explanation_type="phenomenon", node_mask_type="object", edge_mask_type=None)
rows = []
for i in idx:
    data = ds[i]; t = time.time()
    ex = PGMExplainer(perturbation_mode="zero", num_samples=100, max_subgraph_size=data.x.shape[0] - MSS_OFFSET)
    ex.connect(model_config=model_config, explainer_config=explainer_config)
    e = ex(wrapper, data.x, data.edge_index, target=data.y)
    dt = time.time() - t
    mask = torch.nan_to_num(1 - e.pgm_stats).float(); gt = data.expl_node_mask
    if gt.min() == gt.max(): kind, score = "NE", no_outliers(mask)
    else: kind, score = "SE", float(roc_auc_score(gt, mask))
    rows.append(dict(dataset_idx=int(i), y=int(data.y), n_nodes=int(data.x.shape[0]), seconds=dt, kind=kind, score=score, node_mask=mask.tolist()))
    print(i, int(data.y), data.x.shape[0], f"{dt:.2f}s", kind, score, flush=True)
secs = np.array([r["seconds"] for r in rows])
summ = dict(n=len(rows), mean_s=float(secs.mean()), median_s=float(np.median(secs)), max_s=float(secs.max()), total_s=float(secs.sum()),
            peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, mean_nodes=float(np.mean([r["n_nodes"] for r in rows])))
print(summ); json.dump(dict(summary=summ, rows=rows), open(f"out/pgm_bench_PAINS50_mssoffset{MSS_OFFSET}.json", "w"))
