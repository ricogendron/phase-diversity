"""
Smoke test of the installed package (used by the CI):

    pip install .
    cd /tmp && MPLBACKEND=Agg python <repo>/test/smoke_install.py

Simulates two defocused PSFs with a known astigmatism, retrieves the phase
with search_phase() and checks the retrieved amplitude.
"""
import numpy as np
from phase_diversity import diversity as div
from phase_diversity import zernike as zer

N, defoc_z = 64, [-0.01, 0.01]
args = (None, None, None, defoc_z, 0, 1.0, 0.28, 0.0, 0, 0.0, [], [], [1.0, 0, 0, 0],
        800e-9, 30.0, 7.4e-6, 3.0, 0.7, "gaussian", "eigen", 12)
sim = div.Opticsetup(np.zeros((2, N, N)), *args)
truth_nm = 60.0  # astigmatism (Noll 5)
phi = truth_nm * 1e-9 * 2 * np.pi / sim.wvl * zer.zer(sim.r, sim.theta, 5)
a4 = sim.defoc_z / sim.rad2z
tf_obj = sim.tf_pixobj * sim.compute_tf_object(0.7, "gaussian")
imgs = []
for i in range(sim.nbim):
    E = sim.mappy(sim.pupillum * np.exp(1j * (sim.defoc * a4[i] + phi)))
    psf = np.fft.fft2(np.fft.ifft2(np.abs(np.fft.ifft2(E)) ** 2) * tf_obj).real
    imgs.append(np.fft.fftshift(np.clip(psf, 0, None) / psf.sum() * 1e6))
fit = div.Opticsetup(np.array(imgs), *args)
fit.search_phase()
phase_nm = fit.phase_generator(fit.phase, tiptilt=False, defoc=False) * fit.wvl / (2 * np.pi) * 1e9
rms = float(np.std(phase_nm))
print(f"retrieved phase rms: {rms:.1f} nm (injected {truth_nm} nm rms)")
assert 0.8 * truth_nm < rms < 1.2 * truth_nm, rms
