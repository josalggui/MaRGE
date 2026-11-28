"""Configuration owned by the Ubuntu local workflow."""

RPK_DOCKER_IMAGE = "ghcr.io/mrilab-i3m/rare-recon:v2"
RPK_RECONSTRUCTION_SCRIPT = "stream_recon_RARE.py"
RPK_CP_BATCH_SIZE = 1000

# ---------------------------------------------------------------------------
# SNRAware local denoising (single echo): what the model receives
# ---------------------------------------------------------------------------
# Factor applied to the real image-noise sigma passed to the model (q-corrected,
# k-filtered, sqrt(pF) for partial Fourier). 1.0 = exactly the measured noise;
# lower -> more texture/grain, higher -> smoother. Chosen with ACR 741 + knee T1 sweeps.
SNRAWARE_SIGMA_FACTOR = 0.95
# Gaussian k-space filter applied before the model, h = exp(-sigma^2 x^2 / 2) with x = +-1 at the
# k-space edge: same meaning as --kspace-filter.sigma in tep_workflow/configs/denoising.yml (1.0).
# Larger = stronger filter; 0 disables it.
KSPACE_FILTER_SIGMA = 1.0
