"""Incremental radius graph and spherical leader baseline for normal streams."""

import numpy as np

RADIUS = 0.2
SUPPORT = 3


class Leaders:
    def __init__(self, radius=RADIUS):
        self.radius = radius
        self.members = []
        self.sums = []
        self.centers = []

    def add(self, vector, token):
        v = vector / np.linalg.norm(vector)
        if self.centers:
            dist = 1 - np.array(self.centers) @ v
            j = int(dist.argmin())
        if not self.centers or dist[j] > self.radius:
            j = len(self.centers)
            self.centers.append(v)
            self.sums.append(np.zeros_like(v))
            self.members.append([])
        self.members[j].append(token)
        self.sums[j] += v
        self.centers[j] = self.sums[j] / np.linalg.norm(self.sums[j])
        return j, len(self.members[j]) == SUPPORT

    def active(self):
        return [np.array(m) for m in self.members if len(m) >= SUPPORT]


def enroll(x, ids, radius=RADIUS):
    model = Leaders(radius)
    events = []
    for step, i in enumerate(ids, 1):
        j, confirmed = model.add(x[i], i)
        if confirmed:
            events.append((step, j))
    return model, events


LINK = 0.05


class LinkedBanks:
    """Keep normalized descriptors. Only the arriving image initiates edges."""

    def __init__(self, capacity, dim, radius=LINK):
        self.vectors = np.empty((capacity, dim), np.float32)
        self.assignment = np.empty(capacity, int)
        self.count = 0
        self.radius = radius
        self.banks = {}
        self.events = []

    def add(self, vector, token):
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Expected a finite nonzero descriptor")
        v = vector / norm
        n = self.count
        if n == len(self.vectors):
            extra = max(1, n)
            self.vectors = np.pad(self.vectors, ((0, extra), (0, 0)))
            self.assignment = np.pad(self.assignment, (0, extra))
        near = np.flatnonzero(1 - self.vectors[:n] @ v <= self.radius)
        ids = np.unique(self.assignment[near])
        parent = int(ids[0]) if len(ids) else n
        self.vectors[n] = v
        self.assignment[n] = parent
        self.count += 1
        if not len(ids):
            self.banks[parent] = []
        trusted = any(len(self.banks[j]) >= SUPPORT for j in ids)
        for j in ids[1:]:
            self.assignment[:n][self.assignment[:n] == j] = parent
            self.banks[parent].extend(self.banks.pop(j))
        self.banks[parent].append(token)
        if not trusted and len(self.banks[parent]) >= SUPPORT:
            self.events.append((n + 1, parent))
        return parent

    def active(self):
        return [np.array(sorted(b)) for b in self.banks.values() if len(b) >= SUPPORT]


def linked(x, ids, radius=LINK):
    model = LinkedBanks(len(ids), x.shape[1], radius)
    for i in ids:
        model.add(x[i], i)
    return model
