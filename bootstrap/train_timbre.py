import os, yaml, pickle
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

def _mfcc_mu_from_file_group(g: pd.DataFrame) -> np.ndarray:
    # rough timbre proxy: PCA over embeddings, or mean MFCC proxy from centroid
    # Simpler: use embedding PCA (2–4 dims) as "timbre axes"
    E = np.stack(g["emb"].apply(lambda x: np.array(x, dtype=np.float32)).values)
    p = min(8, E.shape[1])
    pca = PCA(n_components=p, random_state=0).fit(E)
    # use low-dim coordinates distribution as timbre manifold
    Z = pca.transform(E)
    return Z, pca

def run(conf_path: str):
    frames = pd.read_parquet("./artifacts/seed/frames.parquet")
    # concatenate all frame embeddings and fit PCA + KDE
    E = np.stack(frames["emb"].apply(lambda x: np.array(x, dtype=np.float32)).values)
    p = min(8, E.shape[1])
    pca = PCA(n_components=p, random_state=0).fit(E)
    Z = pca.transform(E)
    kde = KernelDensity(kernel="gaussian", bandwidth=0.2).fit(Z)  # global timbre density

    artifact = {"pca": pca, "kde": kde, "n_components": p}
    os.makedirs("./artifacts/seed", exist_ok=True)
    with open("./artifacts/seed/timbre_kde.pkl", "wb") as f:
        pickle.dump(artifact, f)