def boldsim(fslev, tr, nvol):
    """
    Simulate a BOLD signal time series.

    Parameters:
    fslev: Three column event matrix 
        - Column 0: onset times (seconds)
        - Column 1: duration (seconds)
        - Column 2: magnitude/modulation values
    tr: Repetition time in seconds.
    nvol: Number of volumes (time points).

    Returns:
        - bold_signal: Simulated BOLD signal time series (numpy array)
    """
    import numpy as np
    from scipy.stats import gamma
    from scipy.signal import convolve

    event_dur = np.max(fslev[:, 0] + fslev[:, 1]) 
    scan_dur = nvol * tr  
    dur = max(event_dur, scan_dur)  
    
    dt = 0.05
    t = np.arange(0, dur + dt, dt)
    
    onset = fslev[:,0]; 
    offset = fslev[:,0]+fslev[:,1]; 
    mod = fslev[:,2]; 

    mask = (t >= onset[:, np.newaxis]) & (t < offset[:, np.newaxis]) 
    boxcar = mod @ mask 

    # define HRF
    hrf = create_hrf(tr = tr, dt = dt)

    # convolve signal and HRF
    signal = convolve(boxcar, hrf, mode = 'full')

    # downsample to TR
    indices = np.round(((np.arange(nvol) + 0.5) * tr / dt)).astype(int)
    if np.max(indices) >= len(signal):
        raise ValueError(f"Calculated index {np.max(indices)} exceeds signal length {len(signal)}. "
                        f"Try increasing duration or reducing nvol.")
    
    bold_signal = signal[indices]

    return bold_signal

def gen_noise(nvol, sigma, n, ar=0.12):
    """
    Simulate MR scanner noise using an autoregressive model of order 1 (AR(1)).

    Parameters:
    nvol : int
        Number of volumes to simulate.
    sigma : float
        Standard deviation of the noise.
    n : int
        Number of noise vectors to generate.
    AR : float
        Autocorrelation coefficient. Defaults to 0.12 if not specified/
    """

    import numpy as np
    from scipy.linalg import toeplitz
    from scipy.stats import multivariate_normal

    corrmat = ar**toeplitz(np.arange(nvol))
    mu = np.zeros(nvol)
    varcovarmat = (sigma**2) * corrmat
    noise = multivariate_normal.rvs(mean=mu, cov=varcovarmat, size=n)

    return noise

def glm(fslev_list, y, tr, covariates=None):
    """
    Fit a General Linear Model (GLM) to fMRI data.
    """
    import numpy as np
    from scipy.signal import convolve

    if isinstance(fslev_list, list):
        fslev_arrays = [np.atleast_2d(arr) for arr in fslev_list]
    else:
        fslev_arrays = [np.atleast_2d(fslev_list)]
    
    nvol = len(y)
    dt = 0.05
    
    all_events = np.vstack(fslev_arrays)
    event_dur = np.max(all_events[:, 0] + all_events[:, 1])
    scan_dur = nvol * tr
    dur = max(event_dur, scan_dur)
    t = np.arange(0, dur + dt, dt)
    
    hrf = create_hrf(tr=tr, dt=dt)
    indices = np.round(((np.arange(nvol) + 0.5) * tr / dt)).astype(int)

    X = []
    
    for fslev in fslev_arrays:
        onset = fslev[:, 0]
        offset = fslev[:, 0] + fslev[:, 1]
        
        mask = (t >= onset[:, np.newaxis]) & (t < offset[:, np.newaxis])
        boxcar = np.sum(mask, axis=0).astype(float) 
        
        signal = convolve(boxcar, hrf, mode='full')
        X.append(signal[indices])

    X = np.column_stack(X)

    if covariates is not None:
        X = np.column_stack([X, covariates])

    X_design = np.column_stack([np.ones(nvol), X])
   
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)

    y_pred = X_design @ beta
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    
    return beta, r_squared

def create_hrf(tr, dt=0.05):
    """
    Create a Hemodynamic Response Function (HRF).

    Parameters:
        tr (float): Repetition time in seconds.
        dt (float): Time resolution for HRF computation.

    Returns:
        hrf (numpy.ndarray): The HRF values over time.
    """
    import numpy as np
    from scipy.stats import gamma

    t_hrf = np.arange(0, 21, dt)
    meanlag = 6; stddev = 3
    a = (meanlag / stddev)**2
    b = (stddev**2) / meanlag
    hrf = gamma.pdf(t_hrf, a, scale=b)
    hrf = hrf / np.sum(hrf)

    return hrf