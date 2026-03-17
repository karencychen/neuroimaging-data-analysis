import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy import ndimage
from scipy.signal import convolve
from scipy.linalg import toeplitz
import matplotlib.pyplot as plt
import nibabel as nib 
from scipy.ndimage import gaussian_filter
from pathlib import Path

def myPermuteCov(coef, mask, cov, initp, n_rep=1000):
    """
    Performs cluster-extent permutation testing with FWER for activities significantly above zero
    Parameters:
    - coef: Regression coefficient estimates in a p-by-nvox matrix (p coefficients for every voxel)
    - mask: 3D boolean array indicating the brain voxels to include in the analysis
    - cov: 1D array containing covariate for each subject 
    - initp: initial p-value threshold for forming clusters
    - n_rep: number of permutations to perform (default: 1000)
    Returns:
    - rstatmap: 3D array with pearson correlation coefficients for each voxel
    - tstatmap: 3D array with t-statistics for each voxel
    - invpmap: 3D array with 1 - FWER-corrected p-values for each voxel
    """

    ## Extract data
    mask_data = mask.get_fdata() > 0 
    affine = mask.affine 
    header = mask.header 

    coef_data = coef.get_fdata()  
    coef_masked = coef_data[mask_data, :].T  
    n_subs = coef_masked.shape[0]
    df = n_subs - 2

    ## Demean covariate and contrast 
    cov = cov - np.mean(cov)
    coef_masked = coef_masked - np.mean(coef_masked, axis=0)
    
    ## Form clusters
    r_vals, t_stats, p_vals_real = calc_pearson_r(coef_masked, cov, df)
    struct_3d = np.ones((3, 3, 3), dtype=int) 
    thresh_map = np.zeros(mask_data.shape, dtype=int)
    thresh_map[mask_data] = (p_vals_real < initp).astype(int)
    labeled_array, num_features = ndimage.label(thresh_map, structure=struct_3d)
    real_cluster_sizes = ndimage.sum(thresh_map, labeled_array, index=range(1, num_features + 1))

    ## Save correlation map
    r_map = np.zeros(mask_data.shape)
    r_map[mask_data] = r_vals
    rstatmap = nib.Nifti1Image(r_map, affine, header)

    t_map = np.zeros(mask_data.shape)
    t_map[mask_data] = t_stats
    tstatmap = nib.Nifti1Image(t_map, affine, header)

    ## Permutation Loop 
    max_Csize_storage = np.zeros(n_rep)
    for i in range(n_rep):

        if (i + 1) % 100 == 0:
            print(f"  Permutation {i+1}/{n_rep}")
            
        shuffled_cov = np.random.permutation(cov)
        _, _, shuffled_p = calc_pearson_r(coef_masked, shuffled_cov, df)
        
        # Threshold and Cluster
        shuffled_thresh_map = np.zeros(mask_data.shape, dtype=int)
        shuffled_thresh_map[mask_data] = (shuffled_p < initp).astype(int)
        shuffled_labels, shuffled_num = ndimage.label(shuffled_thresh_map, structure=struct_3d)
        
        if shuffled_num > 0:
            sizes = ndimage.sum(shuffled_thresh_map, shuffled_labels, index=range(1, shuffled_num + 1))
            max_Csize_storage[i] = np.max(sizes)

    cluster_FWER_pvals = np.mean(max_Csize_storage[:, np.newaxis] > real_cluster_sizes[np.newaxis, :], axis=0)

    template = np.zeros(mask_data.shape)

    for idx, cluster_idx in enumerate(range(1, num_features + 1)):
        cluster_mask = (labeled_array == cluster_idx)
        template[cluster_mask] = 1 - cluster_FWER_pvals[idx]

    invpmap = nib.Nifti1Image(template, affine, header)

    return rstatmap, tstatmap, invpmap

def calc_pearson_r(coef_array, cov, df):
    r_vals = (cov @ coef_array) / (np.sqrt((coef_array**2).sum(axis=0)) * np.sqrt((cov**2).sum()))
    r_vals = np.clip(r_vals, -1 + 1e-10, 1 - 1e-10)
    t_stats = r_vals * np.sqrt(df / (1 - r_vals**2))
    p_vals = stats.t.sf(t_stats, df)
    
    return r_vals, t_stats, p_vals

def myPermute(coef, mask, initp, n_rep=1000):
    """
    Performs cluster-extent permutation testing with FWER for activities significantly above zero
    Parameters:
    - coef: Regression coefficient estimates in a p-by-nvox matrix (p coefficients for every voxel)
    - mask: 3D boolean array indicating the brain voxels to include in the analysis
    - initp: initial p-value threshold for forming clusters
    - n_rep: number of permutations to perform (default: 1000)
    Returns:
    - tstatmap: 3D array with t-statistics for each voxel
    - invpmap: 3D array with 1 - FWER-corrected p-values for each voxel
    """

    ## Extract data
    mask_data = mask.get_fdata() > 0 
    affine = mask.affine 
    header = mask.header 

    coef_data = coef.get_fdata()  
    coef_masked = coef_data[mask_data, :].T  
    n_subs = coef_masked.shape[0]
    df = n_subs - 1

    ## Form clusters
    t_stats, p_vals_real = calc_tstat(coef_masked, df)
    struct_3d = np.ones((3, 3, 3), dtype=int) 
    thresh_map = np.zeros(mask_data.shape, dtype=int)
    thresh_map[mask_data] = (p_vals_real < initp).astype(int)
    labeled_array, num_features = ndimage.label(thresh_map, structure=struct_3d)
    real_cluster_sizes = ndimage.sum(thresh_map, labeled_array, index=range(1, num_features + 1))

    ## Save t-stat map
    t_map = np.zeros(mask_data.shape)
    t_map[mask_data] = t_stats
    tstatmap = nib.Nifti1Image(t_map, affine, header)

    ## Permutation Loop 
    max_Csize_storage = np.zeros(n_rep)
    for i in range(n_rep):

        if (i + 1) % 100 == 0:
            print(f"  Permutation {i+1}/{n_rep}")
            
        shuffled = coef_masked * np.random.choice([-1, 1], size=(n_subs, 1)) 
        _, shuffled_p = calc_tstat(shuffled, df)
        
        # Threshold and Cluster
        shuffled_thresh_map = np.zeros(mask_data.shape, dtype=int)
        shuffled_thresh_map[mask_data] = (shuffled_p < initp).astype(int)
        shuffled_labels, shuffled_num = ndimage.label(shuffled_thresh_map, structure=struct_3d)
        
        if shuffled_num > 0:
            sizes = ndimage.sum(shuffled_thresh_map, shuffled_labels, index=range(1, shuffled_num + 1))
            max_Csize_storage[i] = np.max(sizes)

    cluster_FWER_pvals = np.mean(max_Csize_storage[:, np.newaxis] > real_cluster_sizes[np.newaxis, :], axis=0)

    template = np.zeros(mask_data.shape)

    for idx, cluster_idx in enumerate(range(1, num_features + 1)):
        cluster_mask = (labeled_array == cluster_idx)
        template[cluster_mask] = 1 - cluster_FWER_pvals[idx]

    invpmap = nib.Nifti1Image(template, affine, header)

    return tstatmap, invpmap

def calc_tstat(coef_array, df):
    t_stats = np.mean(coef_array, axis=0) / stats.sem(coef_array, axis=0)
    p_vals_real = 1 - stats.t.cdf(t_stats, df)
    return t_stats, p_vals_real


def fitFMRIPREP(fmriprepdir, subjname, runnum, task, session, fslEV_list, FWHM, groupmask=None):
    """
    Fits glm on fMRI data 
        fmriprepdir: path to the root directory of fmriprep preprocessed dataset
        subjname: the name of the subject in fmriprepdir
        runnum: the scan run number
        task: the scan task name… hey is anyone reading this?
        session: the scan session number
        fslEV_list: List of FSL event matrices to pass to your BOLD simulator
        FWHM: Smoothing parameter in mm units
        groupmask: Optional group mask to use instead of individual mask
    """
    func_dir = fmriprepdir / subjname / session / 'func'
    
    ## Load nifti file 
    nii_dir = f'{subjname}_{session}_task-{task}_run-{runnum}*bold.nii.gz'
    img_obj = nib.load(next(func_dir.glob(nii_dir), None))
    img = img_obj.get_fdata() 

    ## Load confounds file 
    confounds_dir = f'{subjname}_{session}_task-{task}_run-{runnum}*confounds_timeseries.tsv'
    covar = pd.read_csv(next(func_dir.glob(confounds_dir), None), sep='\t')
    nuisance = covar[['cosine00', 'cosine01', 'cosine02',
                      'trans_x', 'trans_y', 'trans_z', 
                      'rot_x', 'rot_y', 'rot_z']].values 
    
    ## Get TR
    TR = img_obj.header.get_zooms()[3]
    
    ## Load or create brain mask
    if groupmask is not None:
        mask_data = groupmask
    else:
        mask_dir = f'{subjname}_{session}_task-{task}_run-{runnum}*brain_mask.nii.gz'
        mask_obj = nib.load(next(func_dir.glob(mask_dir), None))
        mask_data = mask_obj.get_fdata().astype(bool)

    sigma_mm = FWHM / 2.355 
    vox_size = img_obj.header.get_zooms()[:3]
    sigma_vox = sigma_mm / np.array(vox_size) 
    for t in range(img.shape[3]):
        img[:, :, :, t] = gaussian_filter(img[:, :, :, t], sigma=sigma_vox, mode='nearest',  truncate=4.0)
    
    maskedbrain = img[mask_data, :].T

    coef, r2 = fitMRGLM(fslEV_list, maskedbrain, nuisance, TR)

    return coef, r2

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