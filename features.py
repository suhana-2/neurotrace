"""Live voice feature extraction with Praat (Parselmouth)."""
import numpy as np, parselmouth
from parselmouth.praat import call

# Only the UCI features that Praat can compute from a raw clip.
# (RPDE, DFA, spread1/2, D2, PPE cannot, so the model is trained without them.)
FEATURES = ['MDVP:Fo(Hz)','MDVP:Fhi(Hz)','MDVP:Flo(Hz)','MDVP:Jitter(%)','MDVP:Jitter(Abs)',
            'MDVP:RAP','MDVP:PPQ','Jitter:DDP','MDVP:Shimmer','MDVP:Shimmer(dB)',
            'Shimmer:APQ3','Shimmer:APQ5','MDVP:APQ','Shimmer:DDA','NHR','HNR']

def extract(path):
    snd = parselmouth.Sound(path)
    f0 = snd.to_pitch(pitch_floor=75, pitch_ceiling=500).selected_array['frequency']
    f0 = f0[f0 > 0]
    if len(f0) < 10:
        raise ValueError("Voice not detected. Record a clear, sustained 'aaah' for 4+ seconds.")
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    j = lambda name: call(pp, name, 0, 0, 0.0001, 0.02, 1.3)
    s = lambda name: call([snd, pp], name, 0, 0, 0.0001, 0.02, 1.3, 1.6)
    hnr = call(snd.to_harmonicity(), "Get mean", 0, 0)
    return {
        'MDVP:Fo(Hz)': f0.mean(), 'MDVP:Fhi(Hz)': f0.max(), 'MDVP:Flo(Hz)': f0.min(),
        'MDVP:Jitter(%)': j("Get jitter (local)"), 'MDVP:Jitter(Abs)': j("Get jitter (local, absolute)"),
        'MDVP:RAP': j("Get jitter (rap)"), 'MDVP:PPQ': j("Get jitter (ppq5)"), 'Jitter:DDP': j("Get jitter (ddp)"),
        'MDVP:Shimmer': s("Get shimmer (local)"), 'MDVP:Shimmer(dB)': s("Get shimmer (local_dB)"),
        'Shimmer:APQ3': s("Get shimmer (apq3)"), 'Shimmer:APQ5': s("Get shimmer (apq5)"),
        'MDVP:APQ': s("Get shimmer (apq11)"), 'Shimmer:DDA': s("Get shimmer (dda)"),
        'NHR': 10 ** (-hnr / 10), 'HNR': hnr,
    }
