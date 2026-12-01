# SPDX-License-Identifier: GPL-3.0-only
"""Causal smoothing of FAB camera-space preview meshes."""
import numpy as np

from studio.core.one_euro import OneEuroFilter


class FabMeshFilter:
    def __init__(self, min_cutoff, beta, d_cutoff):
        self.parameters = (min_cutoff, beta, d_cutoff)
        self.reset()

    def reset(self):
        self.stamp = self.geometry = self.boxes = None
        self.filters = []

    def __call__(self, people, stamp, geometry):
        if (self.stamp is not None and
                (not 0 < stamp - self.stamp <= .5 or self.geometry != geometry)):
            self.reset()
        boxes = np.asarray([person['box'] for person in people]).reshape(-1, 4)
        history = {}
        if self.boxes is not None and len(boxes) == len(self.boxes):
            old = self.boxes
            low = np.maximum(boxes[:, None, :2], old[None, :, :2])
            high = np.minimum(boxes[:, None, 2:], old[None, :, 2:])
            intersection = np.maximum(high - low, 0).prod(axis=2)
            area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
            old_area = (old[:, 2:] - old[:, :2]).prod(axis=1)
            matches = intersection >= .3 * np.maximum(area[:, None] + old_area - intersection, 1e-9)
            unique = matches & (matches.sum(axis=1, keepdims=True) == 1) & (matches.sum(axis=0) == 1)
            history = {i: self.filters[j] for i, j in zip(*unique.nonzero())}
        active, vertices = [], []
        for i, person in enumerate(people):
            mesh_filter = history.get(i)
            if mesh_filter is None:
                mesh_filter = OneEuroFilter(*self.parameters, vector_speed=True)
            active.append(mesh_filter)
            vertices.append(mesh_filter(person['vertices'], stamp))
        self.stamp, self.geometry, self.boxes, self.filters = stamp, geometry, boxes, active
        return vertices
