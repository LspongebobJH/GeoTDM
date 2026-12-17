"""Geometry-dynamics targets for GeoTDM self-supervised pretraining.

A clip is a trajectory of a single molecule.  For every frame t we sample a
velocity field V^t = u^t + sigma * eps^t from the finite-difference velocity
u^t = x^{t+1} - x^t, roll the positions out as X_k^t = X_0^t + k V^t for
k = 0..tau-1, and describe every atom by M = 3 SE(3)-invariant features:
mean incident bond length, mean centered 3-body angle and mean cosine of the
dihedral angles of the bonded 4-atom paths that contain the atom.
"""
import torch
from torch_scatter import scatter

EPS = 1e-8
N_FEATURES = 3


def build_geometry_structure(edge_index, edge_attr, n_atoms):
    """Build local bond/angle/dihedral index tables for one molecular graph.

    :param edge_index: [2, E] graph edges (directed, both directions)
    :param edge_attr: [E, He] hop one-hot; hop 0 marks direct bonds
    :param n_atoms: number of atoms N
    :return: dict with CPU tensors:
        'bond': [E_b, 2] directed direct-bond edges
        'angle': [A, 3] (i, j, k) with j the center atom (i < k in atom index)
        'dihedral': [D, 4] (i, j, k, l) along bonded paths i-j-k-l
        'n_atoms': int N
    """
    edge_index = edge_index.detach().cpu().long()
    edge_attr = edge_attr.detach().cpu()
    bond_mask = edge_attr[:, 0] > 0
    bond = edge_index[:, bond_mask].t().contiguous()  # [E_b, 2]

    adj = [[] for _ in range(n_atoms)]
    for i, j in bond.tolist():
        if j not in adj[i]:
            adj[i].append(j)
    for i in range(n_atoms):
        adj[i].sort()

    angles = []
    for j in range(n_atoms):
        nbrs = adj[j]
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                angles.append((nbrs[a], j, nbrs[b]))

    dihedrals = []
    for j in range(n_atoms):
        for k in adj[j]:
            for i in adj[j]:
                if i == k:
                    continue
                for l in adj[k]:
                    if l == j or l == i:
                        continue
                    dihedrals.append((i, j, k, l))

    return {
        'bond': bond,
        'angle': torch.tensor(angles, dtype=torch.long).view(-1, 3),
        'dihedral': torch.tensor(dihedrals, dtype=torch.long).view(-1, 4),
        'n_atoms': int(n_atoms),
    }


def move_structure(structure, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in structure.items()}


def _expand_batched(local_idx, batch, n_atoms):
    """Repeat per-graph local indices over a PyG batch. [K, r] -> [B*K, r]."""
    n_graphs = int(batch.max().item()) + 1
    offsets = torch.arange(n_graphs, device=local_idx.device, dtype=local_idx.dtype) * n_atoms
    return (local_idx.unsqueeze(0) + offsets[:, None, None]).reshape(-1, local_idx.size(1))


def compute_geometry_features(x, structure, batch):
    """Per-atom geometric features of one set of positions.

    :param x: [BN, 3, T] coordinates (PyG batched nodes)
    :param structure: output of :func:`build_geometry_structure`
    :param batch: [BN] graph id of each node
    :return: [BN, T, 3] features (bond length, angle, dihedral cosine)
    """
    n_atoms = structure['n_atoms']
    n_nodes = x.size(0)
    n_graphs = n_nodes // n_atoms
    assert n_graphs * n_atoms == n_nodes, 'all graphs must have the same number of atoms'

    # bonds: mean incident bond length
    bond = _expand_batched(structure['bond'], batch, n_atoms)  # [B*E_b, 2]
    row, col = bond[:, 0], bond[:, 1]
    d = (x[row] - x[col]).norm(dim=1)  # [B*E_b, T]
    bond_feat = scatter(d, row, dim=0, dim_size=n_nodes, reduce='mean')

    # angles: mean angle centered at the atom
    angle = _expand_batched(structure['angle'], batch, n_atoms)  # [B*A, 3]
    v1 = x[angle[:, 0]] - x[angle[:, 1]]
    v2 = x[angle[:, 2]] - x[angle[:, 1]]
    cos = (v1 * v2).sum(dim=1) / (v1.norm(dim=1) * v2.norm(dim=1) + EPS)
    theta = torch.acos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    angle_feat = scatter(theta, angle[:, 1], dim=0, dim_size=n_nodes, reduce='mean')

    # dihedrals: mean cosine over bonded paths containing the atom
    dih = _expand_batched(structure['dihedral'], batch, n_atoms)  # [B*D, 4]
    b1 = x[dih[:, 1]] - x[dih[:, 0]]
    b2 = x[dih[:, 2]] - x[dih[:, 1]]
    b3 = x[dih[:, 3]] - x[dih[:, 2]]
    n1 = torch.cross(b1, b2, dim=1)
    n2 = torch.cross(b2, b3, dim=1)
    cos_d = (n1 * n2).sum(dim=1) / (n1.norm(dim=1) * n2.norm(dim=1) + EPS)
    cos_d = cos_d.clamp(-1.0, 1.0)  # [B*D, T]
    idx4 = dih.reshape(-1)  # [4*B*D]
    val4 = cos_d.unsqueeze(1).repeat(1, 4, 1).reshape(-1, x.size(-1))  # [4*B*D, T]
    dih_feat = scatter(val4, idx4, dim=0, dim_size=n_nodes, reduce='mean')

    return torch.stack((bond_feat, angle_feat, dih_feat), dim=-1)  # [BN, T, 3]


def compute_temporal_geometry(x, v, structure, batch, tau, sigma=0.0, noise=None):
    """Dynamic geometric representation X_geom of a batch of clips.

    :param x: [BN, 3, T] clean positions x_0
    :param v: [BN, 3, T] finite-difference velocities u
    :param structure: geometry structure of the molecule
    :param batch: [BN] graph id of each node
    :param tau: number of pseudo steps / states k = 0..tau-1
    :param sigma: Gaussian velocity perturbation scale (same unit as v)
    :param noise: optional [BN, 3, T] standard-normal tensor
    :return: [BN, T, tau, 3] X_geom
    """
    if noise is None:
        noise = torch.randn_like(v)
    velocity = v + sigma * noise
    states = []
    for k in range(tau):
        x_k = x + k * velocity
        states.append(compute_geometry_features(x_k, structure, batch))
    return torch.stack(states, dim=2)  # [BN, T, tau, 3]
