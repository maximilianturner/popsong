# runtime/attractors.py
from __future__ import annotations
import os, json, time
import numpy as np

class Navigator:
    """
    Keeps a small set of attractors (anchor vectors) and steers q toward them
    with cooldown/repulsion to avoid stagnation.
    State persisted at data/attractors.json.
    """
    def __init__(self, save_path="data/attractors.json", n_attractors=8, alpha=0.06, cooldown_tiles=24, repel=0.15):
        self.save_path = save_path
        self.n = int(n_attractors)
        self.alpha = float(alpha)           # blend toward target per step
        self.cooldown_tiles = int(cooldown_tiles)
        self.repel = float(repel)           # push away from last targets
        self.attractors = None              # (n,d)
        self.last_idx = []                  # recent indices for repulsion
        self._load()

    def _load(self):
        if os.path.exists(self.save_path):
            try:
                data = json.load(open(self.save_path))
                self.attractors = np.asarray(data["attractors"], dtype=np.float32)
                self.last_idx = list(data.get("last_idx", []))
            except Exception:
                pass

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            json.dump({"attractors": self.attractors.tolist(), "last_idx": self.last_idx, "ts": time.time()}, open(self.save_path,"w"))
        except Exception:
            pass

    def init_from_embeddings(self, X: np.ndarray, rng: np.random.Generator):
        """
        Initialize attractors as local hubs: pick seeds, take neighbor means.
        X assumed L2-normalized. """
        if X.shape[0] < self.n:
            idx = np.arange(X.shape[0])
        else:
            idx = rng.choice(X.shape[0], size=self.n, replace=False)
        A = []
        for i in idx:
            # local hub = mean of 256 nearest by cosine (dot since normalized)
            sims = X @ X[i]
            nn = np.argpartition(-sims, kth=min(256, X.shape[0]-1))[:min(256, X.shape[0])]
            c = X[nn].mean(axis=0)
            c /= (np.linalg.norm(c) + 1e-9)
            A.append(c.astype(np.float32))
        self.attractors = np.stack(A, axis=0)
        self.last_idx = []
        self._save()

    def pick_next_idx(self, rng: np.random.Generator) -> int:
        if self.attractors is None or len(self.attractors)==0:
            return 0
        # avoid last few choices (cooldown)
        banned = set(self.last_idx[-self.cooldown_tiles:])
        choices = [i for i in range(len(self.attractors)) if i not in banned] or list(range(len(self.attractors)))
        return int(rng.choice(choices))

    def steer(self, q: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray,int]:
        """
        Return new q steered toward chosen attractor with light repulsion from recent.
        """
        if self.attractors is None:
            return q, -1
        idx = self.pick_next_idx(rng)
        a = self.attractors[idx]
        # small repulsion away from recent targets
        repel_vec = np.zeros_like(q)
        for j in self.last_idx[-self.cooldown_tiles:]:
            repel_vec += self.attractors[j]
        if np.linalg.norm(repel_vec) > 0:
            repel_vec /= (np.linalg.norm(repel_vec)+1e-9)
            q = q - self.repel * repel_vec
        # pull toward current target
        q = (1.0 - self.alpha) * q + self.alpha * a
        q = q / (np.linalg.norm(q) + 1e-9)
        # update history
        self.last_idx.append(idx)
        if len(self.last_idx) > 512:
            self.last_idx = self.last_idx[-512:]
        return q, idx