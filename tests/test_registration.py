"""Data-free checks of the released estimator and metric conventions."""
import numpy as np
from gaussalign import GaussianCloud, Sim3, register_gaussian_aware, registration_errors
from gaussalign.settings import Settings


def test_full_pipeline_known_similarity():
    rng = np.random.default_rng(89)
    xyz = rng.normal(size=(220, 3)) * np.array([1., .5, .27])
    axes = rng.uniform(.02, .065, size=xyz.shape)
    cov = np.eye(3)[None] * axes[:, None, :]**2
    rgb = rng.random(xyz.shape)
    opacity = rng.uniform(.71,.98,len(xyz))
    source = GaussianCloud(xyz, cov, rgb, opacity, axes)
    gt = Sim3(1.18, np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]),np.array([.2,-.1,.05]))
    target = GaussianCloud(gt.apply(xyz),gt.transform_covariances(cov),rgb,opacity,
                           gt.scale*axes).subset(rng.permutation(len(xyz)))
    estimate, info = register_gaussian_aware(source,target,seed=29,settings=Settings())
    err = registration_errors(estimate,gt)
    assert err['rre_deg'] < .01 and err['rte'] < 1e-4 and err['rse_percent'] < .01
    assert info['selected_hypothesis'] == 'single_gaussian'


def test_center_only_retains_geometry_and_center_channels():
    from gaussalign.descriptors import build_descriptors
    rng = np.random.default_rng(51)
    xyz = rng.normal(size=(50, 3))
    axes = rng.uniform(.01, .05, size=xyz.shape)
    cloud = GaussianCloud(xyz, np.eye(3)[None] * axes[:, None, :]**2,
                          rng.random(xyz.shape), rng.random(len(xyz)), axes)
    target = cloud.subset(rng.permutation(len(xyz)))
    for k in (16, 24):
        full = build_descriptors(cloud, target, k=k)
        reduced = build_descriptors(cloud, target, k=k, patch_attributes=False)
        for original, centers in zip(full, reduced):
            assert original.shape == (50, 37) and centers.shape == (50, 16)
            np.testing.assert_allclose(centers, original[:, [*range(12), 21, 25, 26, 27]])


def test_fusion_weights_apply_after_normalization():
    from gaussalign.descriptors import build_descriptors
    rng = np.random.default_rng(17)
    xyz = rng.normal(size=(70, 3))
    axes = rng.uniform(.02, .04, xyz.shape)
    cloud = GaussianCloud(xyz, np.eye(3)[None] * axes[:, None, :]**2,
                          rng.random(xyz.shape), rng.random(len(xyz)), axes)
    target = cloud.subset(np.arange(12, 70))
    default = build_descriptors(cloud, target)
    variant = build_descriptors(cloud, target, rgb_weight=2.0, covariance_weight=0.)
    for full, test in zip(default, variant):
        np.testing.assert_allclose(full[:, :9], test[:, :9])
        np.testing.assert_allclose(full[:, 9:21] * .8, test[:, 9:21])
        np.testing.assert_allclose(full[:, 21:25], test[:, 21:25])
        np.testing.assert_array_equal(test[:, 25:], 0.)
        assert np.any(full[:, 25:])
