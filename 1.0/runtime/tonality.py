import numpy as np

_KK_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=np.float32)
_KK_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=np.float32)
_KK_MAJOR /= _KK_MAJOR.sum(); _KK_MINOR /= _KK_MINOR.sum()

class TonicModel:
    def __init__(self, decay=0.985):
        self.mu = None
        self.decay = float(decay)
    def pcp(self, y, sr):
        import librosa, numpy as np
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) + 1e-9
        chroma = librosa.feature.chroma_stft(S=S, sr=sr)
        v = chroma.mean(axis=1); v = v / (v.sum() + 1e-9)
        return v.astype(np.float32)
    def update(self, v):
        self.mu = v if self.mu is None else (self.decay*self.mu + (1-self.decay)*v)
    def best_shift(self, v):
        # try all rotations against both major/minor templates fused with mu
        cand = []
        for k in range(12):
            vrot = np.roll(v, -k)
            score_maj = float(vrot @ _KK_MAJOR)
            score_min = float(vrot @ _KK_MINOR)
            if self.mu is not None:
                score_maj += 0.35*float(vrot @ self.mu)
                score_min += 0.35*float(vrot @ self.mu)
            sc = max(score_maj, score_min)
            cand.append((sc, k))
        k = max(cand)[1]
        # return nearest in [-6, +6]
        return k if k <= 6 else k - 12
