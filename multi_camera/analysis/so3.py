"""Rotation vectors (Rodrigues, ``rvec``) to and from rotation matrices in JAX.

Written with elementwise products only, so a GPU computes them at full float precision, and with
series forms near zero angle, so values and gradients are finite there.
"""

from jax import numpy as jnp

_SMALL_ANGLE_SQUARED = 1e-8


def exp(rvec):
    """(3,) rotation vector to a (3, 3) rotation matrix."""
    theta2 = jnp.sum(rvec * rvec)
    small = theta2 < _SMALL_ANGLE_SQUARED
    safe = jnp.where(small, 1.0, theta2)
    theta = jnp.sqrt(safe)
    a = jnp.where(small, 1.0 - theta2 / 6.0, jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta2 / 24.0, (1.0 - jnp.cos(theta)) / safe)
    x, y, z = rvec
    zero = jnp.zeros_like(x)
    skew = jnp.stack([jnp.stack([zero, -z, y]), jnp.stack([z, zero, -x]), jnp.stack([-y, x, zero])])
    # skew @ skew == outer(rvec, rvec) - theta2 * I
    return jnp.eye(3, dtype=rvec.dtype) + a * skew + b * (rvec[:, None] * rvec[None, :] - theta2 * jnp.eye(3))


def log(rotation):
    """(3, 3) rotation matrix to its (3,) rotation vector, angle in ``[0, pi]``."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    # Quaternion (w, x, y, z) from the largest of the four pivots; the unselected square roots are floored.
    s = 2.0 * jnp.sqrt(
        jnp.maximum(
            jnp.stack([1.0 + trace, 1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1.0 + m[1, 1] - m[0, 0] - m[2, 2],
                       1.0 + m[2, 2] - m[0, 0] - m[1, 1]]),
            1e-12,
        )
    )  # fmt: skip
    candidates = jnp.stack(
        [
            jnp.stack([0.25 * s[0], (m[2, 1] - m[1, 2]) / s[0], (m[0, 2] - m[2, 0]) / s[0], (m[1, 0] - m[0, 1]) / s[0]]),
            jnp.stack([(m[2, 1] - m[1, 2]) / s[1], 0.25 * s[1], (m[0, 1] + m[1, 0]) / s[1], (m[0, 2] + m[2, 0]) / s[1]]),
            jnp.stack([(m[0, 2] - m[2, 0]) / s[2], (m[0, 1] + m[1, 0]) / s[2], 0.25 * s[2], (m[1, 2] + m[2, 1]) / s[2]]),
            jnp.stack([(m[1, 0] - m[0, 1]) / s[3], (m[0, 2] + m[2, 0]) / s[3], (m[1, 2] + m[2, 1]) / s[3], 0.25 * s[3]]),
        ]
    )  # fmt: skip
    q = candidates[jnp.argmax(s)]
    q = jnp.where(q[0] < 0.0, -q, q)
    w, v = q[0], q[1:]
    v2 = jnp.sum(v * v)
    small = v2 < _SMALL_ANGLE_SQUARED
    v_norm = jnp.sqrt(jnp.where(small, 1.0, v2))
    scale = jnp.where(small, (2.0 / w) * (1.0 - v2 / (3.0 * w * w)), 2.0 * jnp.arctan2(v_norm, w) / v_norm)
    return v * scale


def compose(first, second):
    """``first @ second`` for (3, 3) matrices, at full float precision on a GPU."""
    return jnp.sum(first[:, :, None] * second[None, :, :], axis=1)


def rigid_matrix(rvec, tvec):
    """The (4, 4) homogeneous transform that rotates by ``rvec`` and then translates by ``tvec``."""
    top = jnp.concatenate([exp(rvec), tvec[:, None]], axis=1)
    return jnp.concatenate([top, jnp.array([[0.0, 0.0, 0.0, 1.0]], dtype=top.dtype)], axis=0)


def rigid_apply(rvec, tvec, point):
    """``point`` (3,) rotated by ``rvec`` and then translated by ``tvec``."""
    return jnp.sum(exp(rvec) * point[None, :], axis=1) + tvec
