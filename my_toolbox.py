import os
import glob
import pandas as pd
import numpy as np
import nibabel as nib
import random
from scipy import stats, ndimage
from scipy.signal import convolve
from scipy.linalg import toeplitz
from statsmodels.stats.multitest import multipletests

def fit_fmriprep(fmriprep_dir, subj_name, run_num, task, session, fsl_ev_list, fwhm, mask=None):
    """
    fmriprep_dir : str. Root directory of fmriprep preprocessed files
    subj_name : str. Subject name (e.g., 'sub-01')
    run_num : str or None. Run number (e.g., 'run-01'). Use None or empty string if unavailable.
    task : str. Task name (e.g., 'task-itc')
    session : str or None. Session number (e.g., 'ses-scan1'). Use None or empty string if unavailable.
    fsl_ev_list : list. List of event inputs (passed directly to fitMRGLM)
    fwhm : float. Smoothing FWHM in mm.
    mask : np.array, optional. External mask. If None, uses the run-specific mask.
    """
    
    img_data, var, vox_size, TR, native_mask = fmriprep_load_vars(fmriprep_dir, subj_name, run_num, task, session)
    if mask is None:
        mask = native_mask # If no additional mask input is provided, use the run mask

    # Extract covariates of interest
    all_var_names = var.columns.tolist()
    prefix_matches = [name for name in all_var_names if name.startswith('cosine')] # Find variables that start with prefix 'cosine'
    valid_exact = [name for name in ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z'] if name in all_var_names] 
    covariates = var[prefix_matches + valid_exact].values # Select columns

    # Smoothing
    if fwhm != 0:
        sigma_mm = fwhm / 2.355
        sigma_vox = sigma_mm / np.array(vox_size)
        for t in range(img_data.shape[3]):
            img_data[..., t] = ndimage.gaussian_filter(img_data[..., t], sigma=sigma_vox, mode='nearest',  truncate=2)

    masked_data = img_data[mask.astype(bool),:]
    masked_data = masked_data.T 
    coef, r2 = fitMRGLM(fsl_ev_list, masked_data, covariates, TR)
    return coef, r2, masked_data, covariates


def fmriprep_load_vars(fmriprep_dir, subj_name, run_num, task, session):
    parts_raw = [subj_name, session, task, run_num]
    name_parts = [p for p in parts_raw if p]
    address = os.path.join(fmriprep_dir, subj_name,session,'func', "_".join(name_parts))
    img_obj = nib.load(get_only_file(address + '_space*desc-preproc_bold.nii*')) # Load 4D image
    img_data = img_obj.get_fdata() # Automatically handles slope/inter scaling
    img_data = img_data.astype(np.float64)
    header = img_obj.header
    vox_size = header.get_zooms()[:3]
    tr = header.get_zooms()[3]

    mask_obj = nib.load(get_only_file(address + '_space*desc-brain_mask.nii*')) # Load corresponding brain mask
    mask_data = mask_obj.get_fdata()
    temp_vals = img_data[mask_data != 0,:] # get just the voxels inside the mask
    grand_mean = np.abs(np.median(temp_vals)) # Median of all voxels at all timepoints, within the brain mask
    img_data = img_data * (10000 / grand_mean) # Set the median to be 10000
    var = pd.read_csv(get_only_file(address + '_desc-confounds*.tsv'), sep='\t', na_values='n/a') # Read confounds table
    
    return img_data, var, vox_size, tr, mask_data


def get_only_file(file_pattern):
    """Get file using approximate file name, assert only one exists."""
    files = glob.glob(file_pattern)
    if len(files) == 0:
        raise ValueError(f"No file found for pattern: {file_pattern}")
    if len(files) > 1:
        raise ValueError(f"Multiple files found for pattern: {file_pattern}")
    return files[0]

def simBOLD(TR, nvol, fslEV):
    """
    Simulates BOLD response based on a FSL-style three-column regressor.
        TR: Repetition time (seconds)
        nvol: Total number of volumes
        fslEV: n-by-3 matrix (onset, duration, modulation)
    """
    dt = 0.05  # high temporal resolution
    t = np.arange(0, TR*nvol + dt, dt) # time series for boxcar
    boxcar_y = fslEV[:, 2] @ ((t >= fslEV[:, [0]]) & (t < fslEV[:, [0]] + fslEV[:, [1]]))
    hrf = stats.gamma.pdf(np.arange(0, 21, dt), 4, scale=1.5) # generate HRF
    signal = convolve(boxcar_y, hrf / np.sum(hrf)) # convolve with normalized HRF
    return signal[np.round(((np.arange(nvol) + 0.5) * TR / dt)).astype(int)] # 3. Down-sample to middle of each TR

def simMRNoise(nvol, sigma, n, AR=0.12):
    """
    Simulates MRI noise with AR(1) autocorrelation.
        nvol: Total number of volumes
        sigma: Noise standard deviation
        n: Number of voxels/samples.
        AR: Autocorrelation coefficient (default 0.12)
    """
    corrmat = AR ** toeplitz(np.arange(nvol)) # Creates matrix of AR^lags
    return np.random.multivariate_normal(np.zeros(nvol), (sigma**2) * corrmat, size=n).T

def fitMRGLM(REG, Y, covariates, TR):
    """
    Fits a GLM to MR data.
        REG: List of 3-column matrics (onset, duration, modulation).
        Y (ndarray): BOLD signal (nvol x nvoxels).
        covariates (ndarray): Nuisance regressors (nvol x ncovariates).
        TR (float): Repetition time.
    """
    # 1. Create regressors
    X = np.column_stack([np.zeros((Y.shape[0], len(REG))), covariates]) # Matrix for BOLD & covariates
    for i in range(len(REG)):
        X[:, i] = simBOLD(TR, Y.shape[0], REG[i])
    
    # 2. Run the regression
    if np.isnan(X).any() or np.isnan(Y).any():
        raise ValueError("NaN found in X or Y matrix") # sanity check
    X = X - np.mean(X, axis=0) # Mean centering
    Y = Y - np.mean(Y, axis=0) # to remove the need for an intercept
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None) # solve linear equation
    r2 = np.sum((X @ coef)**2, axis=0) / np.sum(Y**2, axis=0)
    return coef, r2

def clustPermTest(brain, mask, initp, stattype, correctiontype, covar=None, corrtype='Pearson'):
    assert not np.isnan(brain).any(), 'There is NaN in brain data'
    assert corrtype in ['Spearman', 'Pearson'], 'Correlation type should either be Pearson or Spearman'
    assert correctiontype in ['FDR', 'FWER', 'uncorrected'], 'Correction type should be one of FDR, FWER, or uncorrected'
    assert stattype in ['mass', 'size'], 'Stat type should be one of mass or size'
    nrep = 10000

    if covar is not None:
        covar = np.array(covar, dtype=float).flatten() # test of correlation
        if corrtype == 'Spearman':
            brain = stats.rankdata(brain, axis=0) # Pre-rank data for Spearman
            covar = stats.rankdata(covar)
        brain = (brain - brain.mean(axis=0)) / brain.std(axis=0, ddof=1) # standardize for correlation
        covar = (covar - covar.mean()) / covar.std(ddof=1) # standardize for correlation

    # Get original test p-value and clusters
    pos_cstat, neg_cstat, pos_labels, neg_labels, voxstatmap = calcinvp(brain, covar, mask, False, 1-initp, stattype)
    posinvpmap = np.zeros_like(mask, dtype=np.float64)
    neginvpmap = np.zeros_like(mask, dtype=np.float64)

    if len(pos_cstat) == 0 and len(neg_cstat) == 0: # Exit if no clusters found in observed data
        return posinvpmap, neginvpmap, voxstatmap

    # Permutation Loop
    posnull = [None] * nrep
    negnull = [None] * nrep
    for i in range(nrep):
        print(f"  Permutation {i}/{nrep}")
        posnull[i], negnull[i], _, _, _ = calcinvp(brain, covar, mask, True, 1-initp, stattype)

    # Correction methods
    if correctiontype == 'FWER':
        posnull_dist = np.array([max(x, default = 0) for x in posnull])
        negnull_dist = np.array([max(x, default = 0) for x in negnull])
    else:
        posnull_dist = np.array([random.choice(x) if len(x) > 0 else 0 for x in posnull])
        negnull_dist = np.array([random.choice(x) if len(x) > 0 else 0 for x in negnull])

    pospval = (np.sum(posnull_dist[:, None]>pos_cstat[None,:], axis=0) + 1)/(nrep + 1)
    negpval = (np.sum(negnull_dist[:, None]>neg_cstat[None,:], axis=0) + 1)/(nrep + 1)
    
    if correctiontype == 'FDR': # FDR Adjustment (if requested)
        _, pospval, _, _ = multipletests(pospval, method='fdr_bh')
        _, negpval, _, _ = multipletests(negpval, method='fdr_bh')
            
    # Assign inverse p-values to clusters
    for i, pval in enumerate(pospval): posinvpmap[pos_labels == i + 1] = 1 - pval     
    for i, pval in enumerate(negpval): neginvpmap[neg_labels == i + 1] = 1 - pval
    return posinvpmap, neginvpmap, voxstatmap

def calcinvp(brain, covar, mask, shuffle, init_thresh, stattype):
    if covar is None or len(covar) == 0:  # t-test
        if shuffle: brain *= np.random.choice([-1, 1], size=(brain.shape[0], 1))
        stat, p = stats.ttest_1samp(brain, popmean=0, axis=0, alternative='greater')
    else:  # correlation test
        if shuffle: np.random.shuffle(covar)
        n = brain.shape[0]
        stat= (brain.T @ covar) / (n - 1) # correlation
        t_val = stat * np.sqrt((n - 2) / (1 - stat**2)) # t-stat conversion
        p = stats.t.sf(t_val, df=n - 2)  
    statmap = np.zeros_like(mask, dtype=np.float64)
    statmap[mask==1] = stat
    voxinvpmap = np.zeros_like(mask, dtype=np.float64)
    
    voxinvpmap[mask==1] = 1 - p
    pos_cstat, pos_labels = get_cluster_stat(voxinvpmap > init_thresh, statmap, stattype)
    voxinvpmap[mask==1] = p
    neg_cstat, neg_labels = get_cluster_stat(voxinvpmap > init_thresh, statmap, stattype)

    return pos_cstat, neg_cstat, pos_labels, neg_labels, statmap

def get_cluster_stat(threshmap, statmap, stattype):
    labels, num = ndimage.label(threshmap)
    if stattype == 'mass':
        return ndimage.sum(statmap, labels, index=np.arange(1, num + 1)), labels
    else: # size
        return ndimage.sum(np.ones_like(statmap), labels, index=np.arange(1, num + 1)), labels