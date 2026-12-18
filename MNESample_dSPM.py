#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 15:23:31 2026

@author: kylmao1

Evaluation of different SSS variants on the MNE sample SQUID-MEG dataset.

=========================================================================
"""

import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
import mne
import os
import os.path as op
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/")
import sss_functions as sss

#%%

savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/'
geompath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/geometry/'

#%% Pick which stimulus will be analyzed
# 1 :left auditory; 2: right auditory; 3:left visual; 4: right visual
case = 1

#%% Verify performance with data: 1. SQUID-MEG MNE-sample dataset

# Loading data

# Meshes
mesh_brain = np.load(geompath+"mesh_brain.npy", allow_pickle=True).item()
mesh_head = np.load(geompath+"mesh_head.npy", allow_pickle=True).item()

#%%
# Set paths to sample data
data_path = mne.datasets.sample.data_path()
subject = 'sample'
subjects_dir = op.join(data_path, 'subjects')
sample_dir = op.join(data_path, 'MEG', 'sample')
raw_fname = op.join(sample_dir, 'sample_audvis_raw.fif')
trans = op.join(sample_dir, 'sample_audvis_raw-trans.fif')
trans = mne.read_trans(trans)

raw = mne.io.read_raw_fif(raw_fname, preload=True)
# get optimal origin location for sphere
_, center_sphere, _ = mne.bem.fit_sphere_to_headshape(raw.info, dig_kinds="auto", units="m") # could also be just loaded "center_sphere.npy"


# Pick only magnetometers and remove bad channels
picks = mne.pick_types(
    raw.info,
    meg="mag",
    exclude="bads",
)

raw.pick(picks=picks)
#%%


data = raw.get_data()

#%%
# Cannot use calculated squid_102 sensor positions and normals as channel order differs

# define sensor positions and locations
p = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
p = mne.transforms.apply_trans(raw.info["dev_head_t"]["trans"], p)

n = np.array([ch["loc"][9:12] for ch in raw.info["chs"]])
n = (raw.info["dev_head_t"]["trans"][0:3, 0:3] @ n.T).T

#%%
# Initialization of different basis functions

# SUH

N_suh = 300

# calculate B field in sensors due SUH components

Bsuh_brain = sss.compute_suh_basis(mesh_brain, p, n, N_suh=N_suh)

# SPH
l=15    # number of basis functions
min_dist=0.002

Bca, Bcb = sss.compute_sph_basis(center_sphere, p, n, l, min_dist=min_dist)


# Spheroidal

Bca_spheroid,_, major , minor = sss.compute_spheroidal_basis(center_sphere, p, n, l, min_dist=min_dist,matlab_dir='/Volumes/project2/quneuro/suh/analysis/MATLAB/')

# Normalization to unit length

for j in range(Bca.shape[1]):
    Bca[:, j] = Bca[:, j] / np.linalg.norm(Bca[:, j])

for j in range(Bcb.shape[1]):
    Bcb[:, j] = Bcb[:, j] / np.linalg.norm(Bcb[:, j])

for j in range(Bsuh_brain.shape[1]):
    Bsuh_brain[:, j] = (Bsuh_brain[:, j] / np.linalg.norm(Bsuh_brain[:, j]))

for j in range(Bca_spheroid.shape[1]):
    Bca_spheroid[:, j] = Bca_spheroid[:, j] / np.linalg.norm(Bca_spheroid[:, j])
#%%
# Plotting geometry
plotter = BackgroundPlotter()

# Meshes
brain_surf = pv.make_tri_mesh(mesh_brain.vertices, mesh_brain.faces)
head_surf = pv.make_tri_mesh(mesh_head.vertices, mesh_head.faces)

plotter.add_mesh(brain_surf, color='grey', show_edges=True, opacity=0.8)
# plotter.add_mesh(tempbrain_surf, color='yellow', show_edges=True, opacity=0.5)
plotter.add_mesh(head_surf, color='blue', show_edges=True, opacity=0.3)


# Sphere
R = np.min(np.linalg.norm(p-center_sphere, axis=1)) - min_dist
sphere = pv.Sphere(radius=R, center=center_sphere)
plotter.add_mesh(sphere, color='red',opacity=0.5)

# Spheroid

ellipsoid = pv.ParametricEllipsoid(
    xradius=minor,
    yradius=major,
    zradius=minor,
)

ellipsoid.translate(center_sphere, inplace=True)
plotter.add_mesh(ellipsoid, opacity=0.3, color="green")


# Sensors
plotter.add_points(p, color='light_blue')


plotter.show_bounds(
    grid='back',
    location='outer',
    all_edges=True,   
    xtitle='X Axis', 
    ytitle='Y Axis', 
    ztitle='Z Axis'
)
plotter.view_yz()
#%%
# define the number of basis functions used in expansion and formation of magnetic subspaces

l_in = 6
l_in = l_in*(l_in + 2)
l_out = 3
l_out = l_out*(l_out + 2)


Bca = Bca[:,:l_in]
Bcb = Bcb[:,:l_out]
Bsuh_brain = Bsuh_brain[:, :l_in]
Bca_spheroid = Bca_spheroid[:,:l_in]


# Formation of magnetic subspaces

# SUH(brain) + SPH(external)
B_brain_sph = np.hstack([Bsuh_brain, Bcb])


# SPH(internal) + SPH(external)
B_sph_sph = np.hstack([Bca, Bcb])

# Spheroidal(internal) + SPH(external)
B_spheroid_sph = np.hstack([Bca_spheroid, Bcb])



#%% Condition numbers

print("Condition number for SUH is %f" % np.linalg.cond(B_brain_sph))
print("Condition number for SPH is %f" %np.linalg.cond(B_sph_sph))
print("Condition number for SPHEROID is %f" %np.linalg.cond(B_spheroid_sph))
 

#%%
# filter data using SSS

# SSS
X_int_brain_SSS,_,coefficients = sss.fit_sss(data, Bsuh_brain, Bcb)
X_int_sph_SSS,_,_ = sss.fit_sss(data, Bca, Bcb)
X_int_spheroid_SSS,_,_ = sss.fit_sss(data, Bca_spheroid, Bcb)


raw_brain_SSS = mne.io.RawArray(X_int_brain_SSS, raw.info.copy(), first_samp=raw.first_samp,)
raw_sph_SSS= mne.io.RawArray(X_int_sph_SSS, raw.info.copy(), first_samp=raw.first_samp,)
raw_spheroid_SSS= mne.io.RawArray(X_int_spheroid_SSS, raw.info.copy(), first_samp=raw.first_samp,)

#%%


import scipy.signal as sig
Fs = raw.info['sfreq']
f, p_raw = sig.welch(raw.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_brain = sig.welch(raw_brain_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_sph = sig.welch(raw_sph_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_spheroid = sig.welch(raw_spheroid_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)

#%%
import matplotlib.pyplot as plt

plt.figure()
plt.semilogy(f,np.sqrt(p_raw).T*1e15)
plt.semilogy(f,np.mean(np.sqrt(p_raw),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e3)
plt.title('raw')

plt.figure()
plt.semilogy(f,np.sqrt(p_brain).T*1e15)
plt.semilogy(f,np.mean(np.sqrt(p_brain),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e3)
plt.title('suh')


plt.figure()
plt.semilogy(f,np.sqrt(p_sph).T*1e15)
plt.semilogy(f,np.mean(np.sqrt(p_sph),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e3)
plt.title('sph')

plt.figure()
plt.semilogy(f,np.sqrt(p_spheroid).T*1e15)
plt.semilogy(f,np.mean(np.sqrt(p_spheroid),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e3)
plt.title('spheroid')
#%%
plt.figure()
plt.semilogy(f,np.mean(np.sqrt(p_raw),axis=0)*1e15,label='raw')
plt.semilogy(f,np.mean(np.sqrt(p_brain),axis=0)*1e15,label='suh')
plt.semilogy(f,np.mean(np.sqrt(p_sph),axis=0)*1e15,label='sph')
plt.semilogy(f,np.mean(np.sqrt(p_spheroid),axis=0)*1e15,label='spheroid')
plt.xlim(0,150)
plt.legend()
#%% Evoked data 


# Before SSS 
tmin = -0.1
tmax = 0.5
baseline = (None,0)

raw = mne.io.read_raw_fif(raw_fname, preload=True) 

raw.info["bads"] = ["MEG 2443", "EEG 053"]
reject = dict(grad=4000e-13, mag=4e-12, eog=150e-6)

# generate events 
events = mne.find_events(raw, stim_channel="STI 014")
if case == 1:
    event_id = { 
        "auditory/left": 1,
    } 
elif case == 2:
    event_id = { 
        "auditory/right": 2,
    } 
elif case == 3:
    event_id = { 
        "visual/left": 3,
    } 
elif case == 4:
    event_id = { 
        "visual/right": 4,
    } 


# Pick only magnetometers and remove bad channels 
picks = mne.pick_types( 
    raw.info, 
    meg="mag", 
    exclude="bads", 
) 

raw.pick(picks=picks)

# filtering
raw_filt = raw.copy().notch_filter(np.arange(60, 241, 60), notch_widths=4)
raw_filt.filter(l_freq=None,
    h_freq=40,
)
  

epochs = mne.Epochs(
    raw_filt,
    events,
    event_id=event_id,
    tmin=tmin,
    tmax=tmax,
    baseline=baseline,
    picks="mag",
    reject_by_annotation=True,
    preload=True,
    proj=False,
)
if case == 1:
    evoked = epochs["auditory/left"].average() 
elif case == 2:
    evoked = epochs["auditory/right"].average() 
elif case == 3:
    evoked = epochs["visual/left"].average() 
elif case == 4:
    evoked = epochs["visual/right"].average() 

#%%
# After SSS 

# Filtering

raw_brain_SSS_filt = raw_brain_SSS.copy().notch_filter(np.arange(60, 241, 60), notch_widths=4)
raw_sph_SSS_filt = raw_sph_SSS.copy().notch_filter(np.arange(60, 241, 60), notch_widths=4)
raw_spheroid_SSS_filt = raw_spheroid_SSS.copy().notch_filter(np.arange(60, 241, 60), notch_widths=4)

raw_brain_SSS_filt.filter(l_freq=None,
    h_freq=40,
)

raw_sph_SSS_filt.filter(l_freq=None,
    h_freq=40,
)
raw_spheroid_SSS_filt.filter(l_freq=None,
    h_freq=40,
)
  

epochs_brain = mne.Epochs( 
    raw_brain_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=tmin, 
    tmax=tmax, 
    baseline=baseline, 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
) 
  
epochs_sph = mne.Epochs( 
    raw_sph_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=tmin, 
    tmax=tmax, 
    baseline=baseline, 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
) 
  
epochs_spheroid = mne.Epochs( 
    raw_spheroid_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=tmin, 
    tmax=tmax, 
    baseline=baseline, 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
) 
#%%


if case == 1:
    evoked_brain = epochs_brain["auditory/left"].average() 
    evoked_sph = epochs_sph["auditory/left"].average() 
    evoked_spheroid = epochs_spheroid["auditory/left"].average() 
    ylims = dict(mag=[-720, 720])
    t_peak = 0.08
    vlims= (-400, 400)
    stc_lims = [18, 28, 38]
    
elif case == 2:
    evoked_brain = epochs_brain["auditory/right"].average() 
    evoked_sph = epochs_sph["auditory/right"].average() 
    evoked_spheroid = epochs_spheroid["auditory/right"].average()
    ylims = dict(mag=[-720, 720])
    t_peak = 0.08
    vlims= (-400, 400)
    stc_lims = [22, 32, 42]
    
elif case == 3:
    evoked_brain = epochs_brain["visual/left"].average() 
    evoked_sph = epochs_sph["visual/left"].average() 
    evoked_spheroid = epochs_spheroid["visual/left"].average() 
    ylims = dict(mag=[-720, 720])
    t_peak = 0.091
    vlims= (-400, 400)
    stc_lims = [10, 15, 20]
    
elif case == 4:
    evoked_brain = epochs_brain["visual/right"].average() 
    evoked_sph = epochs_sph["visual/right"].average() 
    evoked_spheroid = epochs_spheroid["visual/right"].average() 
    ylims = dict(mag=[-720, 720])
    t_peak = 0.094
    vlims= (-400, 400)
    stc_lims = [30, 40, 50]

#%%

# plot   

evoked.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="Raw", 
    ylim=ylims
) 

evoked_brain.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="suh", 
    ylim=ylims
)

evoked_sph.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="sph", 
    ylim=ylims
)

evoked_spheroid.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="spheroid", 
    ylim=ylims
)

#%% 
# Sensor topgraphies during evoked response

fig = evoked.plot_topomap(
    # ch_type="mag",
    times=[t_peak],
    vlim=vlims,
    colorbar=False,
    proj=False,
    )

# fig.savefig(
    # "sample_topomap_raw_90ms.png",
    # dpi=300,
    # bbox_inches="tight"
# )

fig = evoked_brain.plot_topomap(
    # ch_type="mag",
    times=[t_peak],
    vlim=vlims,
    colorbar=False,
    # title="After SPH SSS",
    proj = False,
)

# fig.savefig(
    # "sample_topomap_spheroid_90ms.png",
    # dpi=300,
    # bbox_inches="tight"
# )

fig = evoked_sph.plot_topomap(
    # ch_type="mag",
    times=[t_peak],
    vlim=vlims,
    colorbar=False,
    # title="After SPH SSS",
    proj=False
)

fig = evoked_spheroid.plot_topomap(
    # ch_type="mag",
    times=[t_peak],
    vlim=vlims,
    colorbar=False,
    # title="After SPH SSS",
    proj=False
)

#%%

# Source estimation
bem = op.join(subjects_dir, subject, "bem", f"{subject}-5120-5120-5120-bem-sol.fif") # could be created manually
src = op.join(subjects_dir, subject, "bem", f"{subject}-oct-6-src.fif") # could be created manually


fwd = mne.make_forward_solution(
    evoked.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)

noise_cov = mne.compute_covariance(epochs, tmax=0.0, method=["shrunk", "empirical"], rank=None, verbose=True)
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, noise_cov, verbose=True)
stc = mne.minimum_norm.apply_inverse(
    evoked, inv, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)
fwd_brain = mne.make_forward_solution(
    evoked_brain.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_brain = mne.compute_covariance(epochs_brain, tmax=0.0, method=["shrunk", "empirical"], rank=None, verbose=True)
inv_brain = mne.minimum_norm.make_inverse_operator(evoked_brain.info, fwd_brain, noise_cov_brain, verbose=True)
stc_brain = mne.minimum_norm.apply_inverse(
    evoked_brain, inv_brain, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)

fwd_sph = mne.make_forward_solution(
    evoked_sph.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_sph = mne.compute_covariance(epochs_sph, tmax=0.0, method=["shrunk", "empirical"], rank=None, verbose=True)
inv_sph = mne.minimum_norm.make_inverse_operator(evoked_sph.info, fwd_sph, noise_cov_sph, verbose=True)
stc_sph = mne.minimum_norm.apply_inverse(
    evoked_sph, inv_sph, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)


fwd_spheroid = mne.make_forward_solution(
    evoked_spheroid.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_spheroid = mne.compute_covariance(epochs_spheroid, tmax=0.0, method=["shrunk", "empirical"], rank=None, verbose=True)
inv_spheroid = mne.minimum_norm.make_inverse_operator(evoked_spheroid.info, fwd_spheroid, noise_cov_spheroid, verbose=True)
stc_spheroid = mne.minimum_norm.apply_inverse(
    evoked_spheroid, inv_spheroid, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)


#%%

plotter = stc.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim=dict(
    kind="value",
    # lims=[1.5e-10, 2.5e-10, 3.5e-10]
    # lims=[1.4e-10, 1.8e-10, 2.2e-10]
    lims=stc_lims,
),
)

# plotter.save_image("sample_src_raw_90ms.png")
plotter = stc_brain.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim=dict(
    kind="value",
    lims=stc_lims
),
)

# plotter.save_image("sample_src_spheroid_90ms.png")

plotter = stc_sph.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim=dict(
    kind="value",
    lims=stc_lims
),
)

plotter = stc_spheroid.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim=dict(
    kind="value",
    lims=stc_lims
),
)

#%%




#%%
if case == 1:
    labels_dk = mne.read_labels_from_annot(
        subject, parc="aparc", regexp="transversetemporal", subjects_dir=subjects_dir
    )
    

if case == 2:
    labels_dk = mne.read_labels_from_annot(
        subject, parc="aparc", regexp="transversetemporal", subjects_dir=subjects_dir
    )
    
if case == 3:
    labels_dk = mne.read_labels_from_annot(
        subject, parc="aparc", regexp="pericalcarine", subjects_dir=subjects_dir
    )
    

if case == 4:
    labels_dk = mne.read_labels_from_annot(
        subject, parc="aparc", regexp="pericalcarine", subjects_dir=subjects_dir
    )
    
rh_label = labels_dk[1]
lh_label = labels_dk[0]


#%%

#%% plotting settings
plt.rc('font', size=18)
plt.rc('axes', titlesize=22)
plt.rc('axes', labelsize=18)
plt.rc('xtick', labelsize=14)
plt.rc('ytick', labelsize=14)
plt.rc('legend', fontsize=14)
plt.rc('lines', linewidth=2)
colors = plt.cm.tab10.colors
plt.rc('axes', prop_cycle=plt.cycler(color=colors))

pv.OFF_SCREEN = False
pv.global_theme.notebook = False


#%%


stc_pac = stc.in_label(rh_label)
stc_brain_pac = stc_brain.in_label(rh_label)

stc_sph_pac = stc_sph.in_label(rh_label)
stc_spheroid_pac = stc_spheroid.in_label(rh_label)

plt.figure(figsize=(6,4))
plt.plot(stc.times,np.max(stc_pac.data,axis=0),color='tab:blue',label='raw')
plt.plot(stc.times,np.max(stc_brain_pac.data,axis=0),color='tab:orange',label='SUH')
plt.plot(stc.times,np.max(stc_sph_pac.data,axis=0),color='tab:green',label='SPH')
plt.plot(stc.times,np.max (stc_spheroid_pac.data,axis=0),color='tab:red',label='Spheroid')

plt.xlabel('Time (s)')
plt.ylabel('Maximum dSPM value')

stc_pac = stc.in_label(lh_label)
stc_brain_pac = stc_brain.in_label(lh_label)
stc_sph_pac = stc_sph.in_label(lh_label)
stc_spheroid_pac = stc_spheroid.in_label(lh_label)

# plt.figure()
plt.plot(stc.times,np.max(stc_pac.data,axis=0),'--',color='tab:blue')
plt.plot(stc.times,np.max(stc_brain_pac.data,axis=0),'--',color='tab:orange')
plt.plot(stc.times,np.max(stc_sph_pac.data,axis=0),'--',color='tab:green')
plt.plot(stc.times,np.max (stc_spheroid_pac.data,axis=0),'--',color='tab:red')
# plt.legend()
# plt.xlabel('Time (s)')
# plt.ylabel('Maximum dSPM value')\
plt.legend(frameon=False,loc=2)
plt.xlim(-0.05,0.2)
plt.tight_layout()

plt.savefig(figpath+'Figure10/dSPMValues_case_%i.pdf' %case )

    
