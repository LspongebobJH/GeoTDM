import unittest

import torch

from datasets.md17 import MD17Traj
from models.geometry import (
    build_geometry_structure,
    compute_geometry_features,
    compute_temporal_geometry,
)
from models.pretrain import GeometryHead, load_pretrained_backbone

DATA_ROOT = 'data/md17'
DATA_KW = dict(root=DATA_ROOT, molecule_name='uracil', with_h=True,
               down_sample_every=10, span=30, project=False)


class TestSubset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = MD17Traj(mode='train', **DATA_KW)

    def test_lengths(self):
        for ratio, expected in [(1.0, 5000), (0.9, 4500), (0.5, 2500), (0.1, 500)]:
            ds = MD17Traj(mode='train', subset_ratio=ratio, subset_seed=7, **DATA_KW)
            self.assertEqual(len(ds), expected)

    def test_nested_and_seeded(self):
        ids = {}
        for ratio in [1.0, 0.9, 0.5, 0.1]:
            ds = MD17Traj(mode='train', subset_ratio=ratio, subset_seed=7, **DATA_KW)
            ids[ratio] = ds._subset_indices
            ds2 = MD17Traj(mode='train', subset_ratio=ratio, subset_seed=7, **DATA_KW)
            if ids[ratio] is not None:
                self.assertTrue(torch.equal(ids[ratio], ds2._subset_indices))
        # nested prefixes
        for big, small in [(0.9, 0.5), (0.5, 0.1)]:
            self.assertTrue(torch.equal(ids[big][:len(ids[small])], ids[small]))
        # full ratio is the identity order
        ds_full = MD17Traj(mode='train', subset_ratio=1.0, subset_seed=7, **DATA_KW)
        self.assertIsNone(ds_full._subset_indices)

    def test_item_shapes(self):
        ds = MD17Traj(mode='train', subset_ratio=0.1, subset_seed=7, **DATA_KW)
        item = ds[0]
        self.assertEqual(item.x.shape, (12, 3, 30))
        self.assertTrue(torch.isfinite(item.x).all())


class TestGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = MD17Traj(mode='train', **DATA_KW)
        item = ds[0]
        cls.x = item.x  # [N, 3, T]
        cls.v = item.v
        cls.structure = build_geometry_structure(item.edge_index, item.edge_attr, item.h.size(0))
        cls.batch = torch.zeros(cls.x.size(0), dtype=torch.long)

    def test_structure_counts(self):
        s = self.structure
        self.assertEqual(s['n_atoms'], 12)
        self.assertEqual(s['bond'].shape, (24, 2))
        self.assertEqual(s['angle'].shape, (18, 3))
        self.assertEqual(s['dihedral'].shape, (48, 4))
        # every atom has at least one bond and one dihedral, degree<2 atoms get angle 0
        covered_bond = set(s['bond'].reshape(-1).tolist())
        covered_dih = set(s['dihedral'].reshape(-1).tolist())
        self.assertEqual(covered_bond, set(range(12)))
        self.assertEqual(covered_dih, set(range(12)))

    def test_features_shape_finite(self):
        feat = compute_geometry_features(self.x, self.structure, self.batch)
        self.assertEqual(feat.shape, (12, 30, 3))
        self.assertTrue(torch.isfinite(feat).all())
        # angle feature is exactly zero for degree-1 atoms
        deg = torch.bincount(self.structure['bond'][:, 0], minlength=12)
        for atom in range(12):
            if deg[atom] < 2:
                self.assertTrue((feat[atom, :, 1] == 0).all())

    def test_se3_invariance(self):
        torch.manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = torch.randn(1, 3, 1)
        x_rot = torch.einsum('ij,njt->nit', q, self.x) + t
        f0 = compute_geometry_features(self.x, self.structure, self.batch)
        f1 = compute_geometry_features(x_rot, self.structure, self.batch)
        self.assertTrue(torch.allclose(f0, f1, atol=1e-4))

    def test_rollout_consistency(self):
        tau = 4
        geom = compute_temporal_geometry(self.x, self.v, self.structure, self.batch,
                                         tau=tau, sigma=0.0)
        self.assertEqual(geom.shape, (12, 30, tau, 3))
        f0 = compute_geometry_features(self.x, self.structure, self.batch)
        self.assertTrue(torch.allclose(geom[:, :, 0], f0, atol=1e-6))
        f1 = compute_geometry_features(self.x + self.v, self.structure, self.batch)
        self.assertTrue(torch.allclose(geom[:, :, 1], f1, atol=1e-5))
        f3 = compute_geometry_features(self.x + 3 * self.v, self.structure, self.batch)
        self.assertTrue(torch.allclose(geom[:, :, 3], f3, atol=1e-5))

    def test_velocity_noise(self):
        torch.manual_seed(1)
        tau = 3
        g0 = compute_temporal_geometry(self.x, self.v, self.structure, self.batch, tau, sigma=0.0)
        g1 = compute_temporal_geometry(self.x, self.v, self.structure, self.batch, tau, sigma=0.0)
        self.assertTrue(torch.equal(g0, g1))
        g2 = compute_temporal_geometry(self.x, self.v, self.structure, self.batch, tau, sigma=0.01)
        # k=0 state is unperturbed
        self.assertTrue(torch.allclose(g2[:, :, 0], g0[:, :, 0], atol=1e-6))
        self.assertFalse(torch.allclose(g2[:, :, 1], g0[:, :, 1], atol=1e-6))

    def test_batched_matches_single(self):
        # two copies of the same clip in a batch
        x = torch.cat([self.x, self.x], dim=0)
        v = torch.cat([self.v, self.v], dim=0)
        batch = torch.cat([torch.zeros(12, dtype=torch.long), torch.ones(12, dtype=torch.long)])
        torch.manual_seed(2)
        geom = compute_temporal_geometry(x, v, self.structure, batch, tau=2, sigma=0.0)
        single = compute_temporal_geometry(self.x, self.v, self.structure, self.batch, tau=2, sigma=0.0)
        self.assertTrue(torch.allclose(geom[:12], single, atol=1e-6))
        self.assertTrue(torch.allclose(geom[12:], single, atol=1e-6))


class TestGeometryHead(unittest.TestCase):
    def test_output_shape_and_grad(self):
        torch.manual_seed(0)
        head = GeometryHead(hidden_dim=128, tau=4, n_features=3, head_dim=128)
        h = torch.randn(24, 128, 20, requires_grad=True)
        out = head(h)
        self.assertEqual(out.shape, (24, 20, 4, 3))
        out.square().mean().backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in head.parameters()))


class TestCheckpointLoad(unittest.TestCase):
    def test_load_pretrained_backbone(self):
        import tempfile, os
        from models.EGTN import EGTN
        model_cfg = dict(n_layers=1, node_dim=30, edge_dim=4, hidden_dim=16,
                         time_emb_dim=8, act_fn='silu', learn_ref_frame=False,
                         n_layers_ref=1, num_w=20)
        torch.manual_seed(0)
        src = EGTN(**model_cfg)
        head = GeometryHead(hidden_dim=16, tau=4, n_features=3, head_dim=16)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ckpt.pt')
            torch.save({'backbone': src.state_dict(), 'head': head.state_dict()}, path)
            dst = EGTN(**model_cfg)
            load_pretrained_backbone(dst, path)
            for k, v in src.state_dict().items():
                self.assertTrue(torch.equal(v, dst.state_dict()[k]))


if __name__ == '__main__':
    unittest.main()
