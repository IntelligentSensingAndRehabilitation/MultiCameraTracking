"""``multi_camera.analysis.so3``: rotation vectors against SciPy, and finite gradients at zero angle."""

import jax
import numpy as np
import pytest
from jax import numpy as jnp
from scipy.spatial.transform import Rotation

from multi_camera.analysis import so3
from multi_camera.analysis.calibration import shift_calibration
from multi_camera.analysis.camera import get_checkboard_3d, get_extrinsic

ANGLES = [0.0, 1e-6, 1e-3, 0.3, 1.5, 3.0, np.pi - 1e-3]


def _rvecs(angle, n=64):
    axes = np.random.default_rng(0).normal(size=(n, 3))
    return (axes / np.linalg.norm(axes, axis=1, keepdims=True) * angle).astype(np.float32)


@pytest.mark.parametrize("angle", ANGLES)
def test_exp_matches_scipy(angle):
    rvecs = _rvecs(angle)
    expected = Rotation.from_rotvec(rvecs.astype(np.float64)).as_matrix()
    np.testing.assert_allclose(jax.vmap(so3.exp)(jnp.asarray(rvecs)), expected, atol=2e-6)


@pytest.mark.parametrize("angle", ANGLES)
def test_log_inverts_exp(angle):
    rvecs = _rvecs(angle)
    recovered = jax.vmap(lambda r: so3.log(so3.exp(r)))(jnp.asarray(rvecs))
    # Near pi the vector is recovered through a square root of a small pivot difference.
    np.testing.assert_allclose(recovered, rvecs, atol=2e-3 if angle > 3.1 else 2e-5)


def test_log_of_a_half_turn_is_finite_and_a_rotation_vector():
    for axis in np.eye(3, dtype=np.float32):
        rvec = np.asarray(so3.log(jnp.asarray(Rotation.from_rotvec(axis * np.pi).as_matrix(), jnp.float32)))
        np.testing.assert_allclose(np.abs(rvec), axis * np.pi, atol=1e-3)


def test_gradients_are_finite_and_right_at_zero_angle():
    zero = jnp.zeros(3)
    d_exp = jax.jacfwd(so3.exp)(zero)
    # d exp(r) / d r_k at r = 0 is the k-th generator.
    generators = np.zeros((3, 3, 3))
    generators[2, 1, 0] = generators[0, 2, 1] = generators[1, 0, 2] = 1.0
    generators[1, 2, 0] = generators[2, 0, 1] = generators[0, 1, 2] = -1.0
    np.testing.assert_allclose(d_exp, generators, atol=1e-7)
    np.testing.assert_allclose(jax.jacrev(so3.exp)(zero), generators, atol=1e-7)
    np.testing.assert_allclose(jax.jacfwd(lambda r: so3.log(so3.exp(r)))(zero), np.eye(3), atol=1e-6)
    np.testing.assert_allclose(jax.jacrev(lambda r: so3.log(so3.exp(r)))(zero), np.eye(3), atol=1e-6)
    assert np.isfinite(jax.grad(lambda r: jnp.sum(so3.rigid_matrix(r, jnp.ones(3))))(zero)).all()


def test_compose_is_the_matrix_product():
    a, b = (Rotation.from_rotvec(_rvecs(angle, 1)[0].astype(np.float64)).as_matrix() for angle in (0.7, 2.1))
    np.testing.assert_allclose(so3.compose(jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)), a @ b, atol=1e-6)


def _camera_params(n=4):
    rng = np.random.default_rng(1)
    return {"rvec": _rvecs(2.0, n), "tvec": rng.normal(size=(n, 3)).astype(np.float32)}


def test_get_extrinsic_is_the_rodrigues_transform_in_millimetres():
    params = _camera_params()
    extrinsic = np.asarray(get_extrinsic(params, 2))
    np.testing.assert_allclose(
        extrinsic[:3, :3], Rotation.from_rotvec(params["rvec"][2].astype(np.float64)).as_matrix(), atol=2e-6
    )
    np.testing.assert_allclose(extrinsic[:3, 3], params["tvec"][2] * 1000.0, rtol=1e-6)
    np.testing.assert_array_equal(extrinsic[3], [0.0, 0.0, 0.0, 1.0])


def test_get_checkboard_3d_rotates_then_translates():
    rng = np.random.default_rng(2)
    rvec, tvec, points = (
        _rvecs(1.2, 1)[0],
        rng.normal(size=3).astype(np.float32),
        rng.normal(size=(20, 3)).astype(np.float32),
    )
    expected = points @ Rotation.from_rotvec(rvec.astype(np.float64)).as_matrix().T + tvec * 1000.0
    np.testing.assert_allclose(
        get_checkboard_3d(jnp.asarray(rvec), jnp.asarray(tvec), jnp.asarray(points)), expected, rtol=1e-5, atol=1e-3
    )


def test_shift_calibration_moves_the_world_frame():
    params = _camera_params()
    world_rotation = Rotation.from_rotvec([0.2, -0.4, 0.9]).as_matrix()
    offset = np.array([120.0, -50.0, 30.0])
    shifted = shift_calibration(params, offset, rotation=world_rotation)
    cameras = Rotation.from_rotvec(params["rvec"].astype(np.float64)).as_matrix()
    np.testing.assert_allclose(
        Rotation.from_rotvec(np.asarray(shifted["rvec"], np.float64)).as_matrix(), cameras @ world_rotation.T, atol=5e-6
    )
    np.testing.assert_allclose(shifted["tvec"], params["tvec"] + cameras @ (offset / 1000.0), atol=1e-5)
