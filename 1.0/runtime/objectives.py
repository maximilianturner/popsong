from __future__ import annotations
import os, pickle, numpy as np

def load_seed_artifacts(artifacts_dir: str):
    with open(os.path.join(artifacts_dir, "timbre_kde.pkl"), "rb") as f:
        timbre = pickle.load(f)  # {pca, kde, n_components}
    # form_manifold available if you want; not strictly needed for MVP scoring
    form = None
    fm_path = os.path.join(artifacts_dir, "form_manifold.pkl")
    if os.path.exists(fm_path):
        with open(fm_path, "rb") as f:
            form = pickle.load(f)
    return {"timbre": timbre, "form": form}

def timbre_likelihood(emb, timbre_art):
    # project embedding through SEED PCA and score KDE
    pca = timbre_art["pca"]; kde = timbre_art["kde"]
    z = pca.transform(emb.reshape(1, -1))
    ll = float(kde.score_samples(z)[0])  # log-likelihood
    return ll

def novelty_vs_recent(emb, recent_list, k=32):
    if not recent_list: return 1.0
    R = np.stack(recent_list, axis=0)
    a = emb / (np.linalg.norm(emb)+1e-9)
    b = R  / (np.linalg.norm(R, axis=1, keepdims=True)+1e-9)
    cos = b @ a
    return float(1.0 - np.max(cos))

def negation_pressure(fam_timbre, novelty, alpha=1.0):
    # higher novelty increases pressure; higher familiarity decreases
    return 1.0 / (1.0 + np.exp(-alpha * (novelty - 0.5*fam_timbre)))