"""General resonance, flat floor and receiver-edge power fitting.

Narrow EMI candidates are detected and excluded from the broad fit for
diagnostic robustness, but are not included in the correction divisor.
No acquisition selection or project cache is included.
"""
VERSION='lorentzian-power-floor-edge-rolloff-v6-no-narrow-emi-correction'

def fit_power(magnitudes, floor, valid_mask=None):
    # Independent circular-Gaussian bins give exponential power observations.
    # Use this as a working likelihood; do not infer uncertainties from it.
    import numpy as np
    from scipy.optimize import minimize
    power=np.mean(magnitudes**2,axis=0)
    scale=float(power.mean());y=power/scale
    x=np.linspace(-1,1,len(y))
    valid=np.ones(len(y),bool) if valid_mask is None else np.asarray(valid_mask,dtype=bool)
    def model(theta,grid=x):
        a,c,g=theta[:3];b=theta[3] if floor else 0.
        return b+a/(1+((grid-c)/g)**2)
    def loss(theta):
        p=model(theta)
        return float(np.mean((np.log(p)+y/p)[valid]))
    bounds=[(1e-7,100.),(-5.,5.),(.01,20.)]+([(0.,20.)] if floor else [])
    fits=[]
    for c in [-1.,0.,1.]:
        for g in [.25,1.,4.]:
            initial=[max(float(y.max()-y.min()),.3) if floor else float(y.max()),c,g]
            if floor:initial+=[float(y.min())*.8]
            r=minimize(loss,initial,method='L-BFGS-B',bounds=bounds)
            if np.isfinite(r.fun):fits.append(r)
    best=min(fits,key=lambda r:r.fun);theta=best.x
    predicted=scale*model(theta)
    mean_magnitude=np.sqrt(np.pi)/2*np.sqrt(predicted)
    residual=power/predicted-1
    boundary=any(abs(v-lo)<1e-4 or abs(v-hi)<1e-4 for v,(lo,hi) in zip(theta,bounds))
    return {'power':predicted.tolist(),'expected_mean_magnitude':mean_magnitude.tolist(),
            'amplitude_power':float(theta[0]*scale),'center_normalized':float(theta[1]),
            'power_hwhm_normalized':float(theta[2]),'flat_noise_power':float(theta[3]*scale) if floor else 0.,
            'working_negative_log_likelihood':float(best.fun),
            'relative_power_residual_rms':float(np.sqrt(np.mean(residual**2))),
            'optimizer_success':bool(best.success),'parameter_at_search_bound':boundary,
            'fit_is_diagnostic_only':True}

def evaluate_baseline(fit,x):
    """Observed broad noise power; receiver floor is upstream of fitted filter."""
    import numpy as np
    from scipy.special import expit
    x=np.asarray(x)
    power=fit['flat_noise_power']+fit['amplitude_power']/(1+((x-fit['center_normalized'])/fit['power_hwhm_normalized'])**2)
    edge=fit.get('edge_response')
    if edge:
        power=power*expit((x-edge['left_cutoff'])/edge['left_width'])*expit((edge['right_cutoff']-x)/edge['right_width'])
    return power

def fit_edge_response(magnitudes,base,valid_mask=None):
    """Joint working-likelihood fit, with edge transitions confined near FoV ends.

    P(x)=[B+A/(1+((x-c)/g)^2)] F_L(x) F_R(x).
    F are logistic POWER responses, not measured hardware transfer functions.
    EMI is fitted separately in observed power, after this response.
    """
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    measured=np.mean(magnitudes**2,axis=0);scale=float(measured.mean())
    y=measured/scale;x=np.linspace(-1,1,len(y))
    valid=np.ones(len(y),bool) if valid_mask is None else np.asarray(valid_mask,bool)
    def model(t):
        a,c,g,b,l,wl,r,wr=t
        return (b+a/(1+((x-c)/g)**2))*expit((x-l)/wl)*expit((r-x)/wr)
    def loss(t):
        p=np.maximum(model(t),1e-12)
        return float(np.mean((np.log(p)+y/p)[valid]))
    bounds=[(1e-7,100.),(-5.,5.),(.01,20.),(0.,20.),(-1.8,-.75),(.005,.20),(.75,1.8),(.005,.20)]
    initial=[base['amplitude_power']/scale,base['center_normalized'],base['power_hwhm_normalized'],base['flat_noise_power']/scale]
    trials=[]
    for cutoff,width in [(1.05,.04),(1.15,.10),(1.5,.03)]:
        t=initial+[-cutoff,width,cutoff,width]
        fit=minimize(loss,t,method='L-BFGS-B',bounds=bounds,options={'maxiter':1500,'ftol':1e-11})
        if fit.success and np.isfinite(fit.fun):trials.append(fit)
    if not trials:raise ValueError('Readout edge response fit did not converge.')
    best=min(trials,key=lambda t:t.fun);a,c,g,b,l,wl,r,wr=best.x
    predicted=model(best.x)*scale
    result=dict(base)
    result.update(power=predicted.tolist(),expected_mean_magnitude=(np.sqrt(np.pi)/2*np.sqrt(predicted)).tolist(),
                  amplitude_power=float(a*scale),center_normalized=float(c),power_hwhm_normalized=float(g),flat_noise_power=float(b*scale),
                  working_negative_log_likelihood=float(best.fun),optimizer_success=True,
                  relative_power_residual_rms=float(np.sqrt(np.mean((measured/predicted-1)[valid]**2))),
                  edge_response={'left_cutoff':float(l),'left_width':float(wl),'right_cutoff':float(r),'right_width':float(wr),
                    'definition':'Multiplicative logistic power responses; normalized readout coordinate -1 to 1; empirical, not hardware-calibrated.'},
                  parameter_at_search_bound=any(abs(v-lo)<1e-4 or abs(v-hi)<1e-4 for v,(lo,hi) in zip(best.x,bounds)))
    return result

def fit_with_emi(magnitudes, include_rolloff=False):
    """Detect exceptional narrow peaks, protect baseline, fit each separately."""
    import numpy as np
    from scipy.ndimage import median_filter,binary_dilation,label
    from scipy.special import gammaincc,gammaincinv
    from scipy.optimize import least_squares
    power=np.mean(magnitudes**2,axis=0)
    measurements,n=magnitudes.shape
    # Under independent circular Gaussian readouts, mean power / local power
    # follows Gamma(M, rate=M). Local median is a robust reference estimate;
    # the p-values are screening scores, not a calibrated test after fitting.
    window=min(41,max(11,(n//20)|1))
    local=median_filter(power,size=window,mode='reflect')/(gammaincinv(measurements,.5)/measurements)
    tail=gammaincc(measurements,measurements*power/np.maximum(local,np.finfo(float).tiny))
    seeds=tail<(.001/n)
    groups,count=label(seeds)
    narrow=[]
    maximum_width=max(3,int(np.ceil(.01*n)))
    for group in range(1,count+1):
        indices=np.flatnonzero(groups==group)
        if len(indices)<=maximum_width:
            narrow.append(indices)
    ignored=np.zeros(n,bool)
    for indices in narrow:
        ignored[max(0,indices[0]-3):min(n,indices[-1]+4)]=True
    fit=fit_power(magnitudes,True,~ignored)
    if include_rolloff:fit=fit_edge_response(magnitudes,fit,~ignored)
    baseline=np.asarray(fit['power'])
    components=[]
    x=np.linspace(-1,1,n);dx=2/(n-1)
    for indices in narrow:
        peak=int(indices[np.argmax(power[indices])]);window=np.arange(max(0,indices[0]-5),min(n,indices[-1]+6))
        background=baseline[window];scale=float(baseline[peak])
        def model(theta):
            amp,center,width=theta
            return amp*np.exp(-.5*((window-center)/width)**2)
        result=least_squares(lambda t:(background+model(t)*scale-power[window])/background,
                            [max((power[peak]-baseline[peak])/scale,.1),float(peak),.8],
                            bounds=([0,max(0,peak-1.5),.15],[max(2,2*power[peak]/scale),min(n-1,peak+1.5),2.0]))
        a,c,w=result.x
        components.append({'amplitude_power':float(a*scale),'center_normalized':float(-1+c*dx),
                           'sigma_normalized':float(w*dx),'center_bin_zero_based':float(c),
                           'sigma_bins':float(w),'fwhm_bins':float(2*np.sqrt(2*np.log(2))*w),
                           'peak_to_local_reference_power_ratio':float(power[peak]/local[peak]),
                           'screening_tail_score':float(tail[peak]),'optimizer_success':bool(result.success)})
    fit.update(narrow_components=[],
               detected_narrow_components_not_corrected=components,
               excluded_from_broad_fit_bins_zero_based=np.flatnonzero(ignored).tolist(),
               narrow_emi_correction_applied=False,
               detection={'method':'Narrow local excess of mean power; Gamma(M,rate=M) screening relative to local median',
                          'family_screening_level':.001,'median_window_bins':min(41,max(11,(n//20)|1)),
                          'interpretation':'Candidate narrow interference; screening scores are not exact fitted-model p-values.',
                          'broad_features_are_not_removed':True,
                          'narrow_components_corrected':False,
                          'detected_component_count':len(components)},
               correction_component='RMS correction includes resonance, floor and empirical edge roll-off. Narrow EMI candidates are excluded from the broad fit and reported for diagnosis, but are not included in the divisor.')
    return fit




