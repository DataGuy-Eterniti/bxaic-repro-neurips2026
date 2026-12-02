"""Runtime fix for torch_geometric 2.5.3 contrib PGMExplainer (pgm_explainer.py:224-225):
    candidate_nodes = np.argpartition(p_values, self.max_subgraph_size)[0:self.max_subgraph_size]
raises 'kth out of bounds' when max_subgraph_size == num_nodes (the B-XAIC authors' setting).
The shim clamps kth to len(p_values)-1, so the slice returns ALL nodes as candidates, which is what
max_subgraph_size == num_nodes asks for. Equivalent source patch: patches/pyg-2.5.3-pgm_explainer.patch.
site-packages is left untouched."""
import numpy as _np
import torch_geometric.contrib.explain.pgm_explainer as _m

class _NP:
    def __getattr__(self, k): return getattr(_np, k)
    @staticmethod
    def argpartition(a, kth, *args, **kw):
        return _np.argpartition(a, min(int(kth), len(a) - 1), *args, **kw)

def install_clamp(): _m.np = _NP()
def uninstall_clamp(): _m.np = _np
