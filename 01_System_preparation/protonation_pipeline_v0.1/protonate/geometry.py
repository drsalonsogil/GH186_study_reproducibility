from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def as_array(xyz) -> np.ndarray:
    return np.asarray(xyz, dtype=float)


def norm(v) -> float:
    return float(np.linalg.norm(v))


def unit(v) -> np.ndarray:
    v = as_array(v)
    n = norm(v)

    if n < 1.0e-12:
        raise ValueError("Cannot normalize a near-zero vector.")

    return v / n


def orthonormal_perpendicular(axis) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic perpendicular basis to *axis*."""
    e = unit(axis)

    basis = np.eye(3)
    seed = basis[int(np.argmin(np.abs(basis @ e)))]

    u = unit(np.cross(e, seed))
    v = unit(np.cross(e, u))

    return u, v


def rotate_polar_hydrogen(
    donor_xyz,
    parent_xyz,
    bond_length_A: float,
    parent_donor_h_angle_deg: float,
    azimuth_deg: float,
) -> np.ndarray:
    """Place H around a parent-donor bond.

    The requested angle is parent-donor-H, e.g. C-O-H.
    """
    donor = as_array(donor_xyz)
    parent = as_array(parent_xyz)

    axis = unit(parent - donor)
    u, v = orthonormal_perpendicular(axis)

    theta = math.radians(parent_donor_h_angle_deg)
    phi = math.radians(azimuth_deg)

    h_dir = (
        math.cos(theta) * axis
        + math.sin(theta) * (
            math.cos(phi) * u
            + math.sin(phi) * v
        )
    )

    return donor + bond_length_A * unit(h_dir)


def place_internal_coordinate(
    atom_a_xyz,
    atom_b_xyz,
    atom_c_xyz,
    bond_length_cd_A: float,
    angle_bcd_deg: float,
    dihedral_abcd_deg: float,
) -> np.ndarray:
    """Place atom D from A-B-C-D internal coordinates.

    A-B-C define the reference plane. D is bonded to C.
    """
    a = as_array(atom_a_xyz)
    b = as_array(atom_b_xyz)
    c = as_array(atom_c_xyz)

    bc = unit(b - c)

    normal = np.cross(b - a, c - b)

    if norm(normal) < 1.0e-10:
        # Deterministic fallback for near-collinear reference atoms.
        u, _ = orthonormal_perpendicular(bc)
        normal = u
    else:
        normal = unit(normal)

    in_plane = unit(np.cross(normal, bc))

    theta = math.radians(angle_bcd_deg)

    # Convert the requested physical A-B-C-D torsion into the local
    # azimuth used by this construction basis. Without this conversion,
    # requesting 0 degrees produces an actual 180-degree torsion.
    phi = math.radians(180.0 - dihedral_abcd_deg)

    d_dir = (
        math.cos(theta) * bc
        + math.sin(theta) * (
            math.cos(phi) * in_plane
            + math.sin(phi) * normal
        )
    )

    return c + bond_length_cd_A * unit(d_dir)


def place_planar_nh(
    nitrogen_xyz,
    neighbor1_xyz,
    neighbor2_xyz,
    bond_length_A: float = 1.01,
) -> np.ndarray:
    """Place an sp2 N-H approximately in the ring plane.

    The H direction is opposite the vector sum of the two N-neighbor
    bond directions.
    """
    n = as_array(nitrogen_xyz)
    u1 = unit(as_array(neighbor1_xyz) - n)
    u2 = unit(as_array(neighbor2_xyz) - n)

    direction = -(u1 + u2)

    if norm(direction) < 1.0e-10:
        plane_normal = np.cross(u1, u2)
        if norm(plane_normal) < 1.0e-10:
            direction, _ = orthonormal_perpendicular(u1)
        else:
            plane_normal = unit(plane_normal)
            direction = unit(np.cross(plane_normal, u1))

    return n + bond_length_A * unit(direction)


def fibonacci_sphere(n: int) -> list[np.ndarray]:
    if n < 1:
        raise ValueError("n must be >= 1")

    points = []
    golden = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        phi = i * golden

        points.append(
            np.array(
                [
                    radius * math.cos(phi),
                    radius * math.sin(phi),
                    z,
                ],
                dtype=float,
            )
        )

    return points


def water_orientations(
    oxygen_xyz,
    n_axis_directions: int = 24,
    n_azimuthal: int = 3,
    oh_length_A: float = 0.9572,
    hoh_angle_deg: float = 104.52,
):
    """Generate a deterministic approximate SO(3) grid for a water.

    H1 is placed along Fibonacci-sphere directions. H2 is placed at
    the fixed H-O-H angle with multiple azimuths about H1.
    """
    oxygen = as_array(oxygen_xyz)
    theta = math.radians(hoh_angle_deg)

    candidates = []

    for axis_index, h1_dir in enumerate(
        fibonacci_sphere(n_axis_directions)
    ):
        h1_dir = unit(h1_dir)
        u, v = orthonormal_perpendicular(h1_dir)

        for az_index in range(n_azimuthal):
            phi = 2.0 * math.pi * az_index / n_azimuthal

            h2_dir = (
                math.cos(theta) * h1_dir
                + math.sin(theta) * (
                    math.cos(phi) * u
                    + math.sin(phi) * v
                )
            )

            h1 = oxygen + oh_length_A * h1_dir
            h2 = oxygen + oh_length_A * unit(h2_dir)

            candidates.append(
                {
                    "axis_index": axis_index,
                    "azimuth_index": az_index,
                    "h1": h1,
                    "h2": h2,
                }
            )

    return candidates


def dihedral_deg(a, b, c, d) -> float:
    """Signed A-B-C-D dihedral in degrees, in [-180, 180]."""
    p0 = as_array(a)
    p1 = as_array(b)
    p2 = as_array(c)
    p3 = as_array(d)

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1 = unit(b1)

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    nv = norm(v)
    nw = norm(w)

    if nv < 1.0e-12 or nw < 1.0e-12:
        raise ValueError("Dihedral undefined for collinear reference atoms.")

    v = v / nv
    w = w / nw

    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))

    return math.degrees(math.atan2(y, x))


def angle_deg(a, b, c) -> float:
    """Angle A-B-C in degrees."""
    a = as_array(a)
    b = as_array(b)
    c = as_array(c)

    ba = unit(a - b)
    bc = unit(c - b)

    cosang = float(np.clip(np.dot(ba, bc), -1.0, 1.0))
    return math.degrees(math.acos(cosang))


def distance_A(a, b) -> float:
    return norm(as_array(a) - as_array(b))


def xyz_list(xyz, ndigits: int = 6) -> list[float]:
    arr = as_array(xyz)
    return [round(float(x), ndigits) for x in arr]
