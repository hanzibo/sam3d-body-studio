# SPDX-License-Identifier: GPL-3.0-only
"""Smooth InstantHMR's body-local mesh and camera translation independently."""
from studio.core.one_euro import OneEuroFilter


class InstantMeshFilter:
    def __init__(self, min_cutoff, beta, d_cutoff):
        self.mesh = OneEuroFilter(min_cutoff, beta, d_cutoff, vector_speed=True)
        self.translation = OneEuroFilter(min_cutoff, beta, d_cutoff, vector_speed=True)

    def reset(self):
        self.mesh.reset()
        self.translation.reset()

    def __call__(self, vertices, translation, stamp):
        previous = self.mesh.stamp
        if previous is not None and (stamp <= previous or stamp - previous > 0.5):
            self.reset()
        return self.mesh(vertices, stamp), self.translation(translation, stamp)
