#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 14:08:47 2026

@author: kylmao1


Evaluation of different SSS variants on the MNE UCL OPM-MEG dataset.

=========================================================================
"""


import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
import trimesh
import matplotlib.pyplot as plt
import mne
from mne.bem import _fit_sphere

import nibabel as nib
import os
import os.path as op
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/")
import sss_functions as sss

#%% Verify performance with data: UCL OPM Auditory dataset

# Loading data
# sphere_centers = np.load("sphere_centers.npy")


# Set paths to  data
data_path = mne.datasets.ucl_opm_auditory.data_path()
subject = "sub-002"
subjects_dir = op.join(data_path, "derivatives", "freesurfer", "subjects")
raw_fname = op.join(data_path, subject, "ses-001", "meg", "sub-002_ses-001_task-aef_run-001_meg.bin")

raw =  mne.io.read_raw_fil(raw_fname, verbose="error", preload=True)
# _, center_sphere, _ = mne.bem.fit_sphere_to_headshape(raw.info, dig_kinds="auto", units="m") # cannot be used as there is no digitization points

raw = raw.resample(sfreq=1000)

# Pick only magnetometers and remove bad channels
picks = mne.pick_types(
    raw.info,
    meg="mag",
    exclude="bads",
)

raw.pick(picks=picks)

#%%
sfreq = raw.info["sfreq"]


# get data (sensors x timepoints)
data = raw.get_data()
#%%
# define sensor positions and locations
p = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
p = mne.transforms.apply_trans(raw.info["dev_head_t"]["trans"], p) # not needed as sensors are in scanner RAS (so "head" coordinates are scanner RAS and transromation identity and doesn't do anything)

n = np.array([ch["loc"][9:12] for ch in raw.info["chs"]])
n = (raw.info["dev_head_t"]["trans"][0:3, 0:3] @ n.T).T # not needed as sensors are in scanner RAS


# Form meshes for subject

# Create transfomation from MRI scanner RAS to MRI surface RAS
mri = nib.load(op.join(subjects_dir, "sub-002", "mri", "T1.mgz"))
trans = mri.header.get_vox2ras_tkr() @ np.linalg.inv(mri.affine)
trans[:3, 3] /= 1000.0  # nibabel uses mm, MNE uses m
trans = mne.transforms.Transform("head", "mri", trans)

#%%
# Get the brain and head surfaces (in scanner RAS coordinate system that is treated as head coordinate system)

brain_surf = mne.surface.read_surface(op.join(subjects_dir, subject, "bem", "inner_skull.surf"), return_dict=True)[2]
brain_surf['rr']= brain_surf['rr']/1000 # from mm to m
brain_surf['rr'] = mne.transforms.apply_trans(np.linalg.inv(trans['trans']), brain_surf['rr'])
mesh_brain = trimesh.Trimesh(vertices=brain_surf['rr'], faces=brain_surf['tris'])
brain_surf = pv.make_tri_mesh(brain_surf['rr'], brain_surf['tris'])

head_surf= mne.surface.read_surface(op.join(subjects_dir, subject, "bem", "outer_skin.surf"), return_dict=True)[2]
head_surf['rr'] = head_surf['rr'] /1000 # from mm to m
head_surf['rr'] = mne.transforms.apply_trans(np.linalg.inv(trans['trans']), head_surf['rr'])
mesh_head = trimesh.Trimesh(vertices=head_surf['rr'], faces=head_surf['tris'])
head_surf = pv.make_tri_mesh(head_surf['rr'], head_surf['tris'])

# define center point of sphere
_, center_sphere = _fit_sphere(mesh_brain.vertices) # normally digitization points would be used but now brain surface points are used


#%%
# Initialization of different basis functions

# SUH

N_suh = 300

# calculate B field in sensors due SUH copmponents

Bsuh_brain = sss.compute_suh_basis(mesh_brain, p, n, N_suh=N_suh)

# SPH
l=15    # number of basis functions
min_dist=0.002

Bca, Bcb = sss.compute_sph_basis(center_sphere, p, n, l, min_dist=min_dist)

# Spheroidal

Bca_spheroid,_, major, minor = sss.compute_spheroidal_basis(center_sphere, p, n, l, min_dist=min_dist,matlab_dir='/Volumes/project2/quneuro/suh/analysis/MATLAB/')

# normalization to unit length

for j in range(Bca.shape[1]):
    Bca[:, j] = Bca[:, j] / np.linalg.norm(Bca[:, j])

for j in range(Bcb.shape[1]):
    Bcb[:, j] = Bcb[:, j] / np.linalg.norm(Bcb[:, j])

for j in range(Bsuh_brain.shape[1]):
    Bsuh_brain[:, j] = (Bsuh_brain[:, j] / np.linalg.norm(Bsuh_brain[:, j]))

    
for j in range(Bca_spheroid.shape[1]):
    Bca_spheroid[:, j] = Bca_spheroid[:, j] / np.linalg.norm(Bca_spheroid[:, j])
    
#%%


# plotting geometry 
plotter = BackgroundPlotter()

# Meshes
plotter.add_mesh(brain_surf, color='grey', show_edges=True, opacity=0.5)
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
plotter.add_points(p, color='light blue')

plotter.show_bounds(
    grid='back',
    location='outer',
    all_edges=True,   
    xtitle='X Axis', 
    ytitle='Y Axis', 
    ztitle='Z Axis'
)

plotter.add_points(center_sphere, color="red")
plotter.view_yz()
#%%
# define the number of moments used in expansion and formation of magnetic subspaces

l_in = 6
l_in = l_in*(l_in + 2)
l_out = 3
l_out = l_out*(l_out + 2)


Bca = Bca[:,:l_in]
Bcb = Bcb[:,:l_out]
Bsuh_brain = Bsuh_brain[:, :l_in]
Bca_spheroid = Bca_spheroid[:, :l_in]
# Bca12 = Bca12[:,:l_in]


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
# Filter data using SSS

# SSS
X_int_brain_SSS,_,coefficients = sss.fit_sss(data, Bsuh_brain, Bcb)
X_int_sph_SSS,_,_ = sss.fit_sss(data, Bca, Bcb)
X_int_spheroid_SSS,_,_ = sss.fit_sss(data, Bca_spheroid, Bcb)


raw_brain_SSS = mne.io.RawArray(X_int_brain_SSS, raw.info.copy(), first_samp=raw.first_samp,)
raw_sph_SSS= mne.io.RawArray(X_int_sph_SSS, raw.info.copy(), first_samp=raw.first_samp,)
raw_spheroid_SSS= mne.io.RawArray(X_int_spheroid_SSS, raw.info.copy(), first_samp=raw.first_samp,)
# raw_msph_SSS = mne.io.RawArray(X_int_msph_SSS, raw.info.copy(), first_samp=raw.first_samp,)


# fig.axes[0].set_ylim(0, ylim_asd)
#%%




import scipy.signal as sig
Fs = raw.info['sfreq']
f, p_raw = sig.welch(raw.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_brain = sig.welch(raw_brain_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_sph = sig.welch(raw_sph_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)
f, p_spheroid = sig.welch(raw_spheroid_SSS.get_data(),fs =Fs,nperseg = 4096,axis = 1)

#%%

plt.figure()
plt.loglog(f,np.sqrt(p_raw).T*1e15)
plt.loglog(f,np.mean(np.sqrt(p_raw),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e5)
plt.title('raw')


plt.figure()
plt.loglog(f,np.sqrt(p_brain).T*1e15)
plt.loglog(f,np.mean(np.sqrt(p_brain),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e5)
plt.title('suh')

plt.figure()
plt.loglog(f,np.sqrt(p_sph).T*1e15)
plt.loglog(f,np.mean(np.sqrt(p_sph),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e5)
plt.title('sph')

plt.figure()
plt.loglog(f,np.sqrt(p_spheroid).T*1e15)
plt.loglog(f,np.mean(np.sqrt(p_spheroid),axis=0)*1e15,'k')
plt.xlim(0,150)
plt.ylim(1,1e5)
plt.title('spheroid')

#%%
plt.figure()
plt.loglog(f,np.mean(np.sqrt(p_raw),axis=0)*1e15,label='raw')
plt.loglog(f,np.mean(np.sqrt(p_brain),axis=0)*1e15,label='suh')
plt.loglog(f,np.mean(np.sqrt(p_sph),axis=0)*1e15,label='sph')
plt.loglog(f,np.mean(np.sqrt(p_spheroid),axis=0)*1e15,label='spheroid')
plt.xlim(0,150)
plt.legend()
#%% Evoked data(auditory tone)

# Before SSS 

l_freq = 0.1
h_freq = 40
raw =  mne.io.read_raw_fil(raw_fname, verbose="error", preload=True)
# _, center_sphere, _ = mne.bem.fit_sphere_to_headshape(raw.info, dig_kinds="auto", units="m") # cannot be used as there is no digitization points

raw = raw.resample(sfreq=1000)
# raw.crop(120, 210).load_data()

# generate events 
events = mne.find_events(raw, stim_channel='NI-TRIG', min_duration=0.1)
event_id = { 
    "auditory": 3,
} 

# Pick only magnetometers and remove bad channels 
picks = mne.pick_types( 
    raw.info, 
    meg="mag", 
    exclude="bads", 
) 

raw.pick(picks=picks) 

# Filtering

raw_filt = raw.copy().notch_filter(np.arange(50, 251, 50), notch_widths=4)
del raw

raw_filt.filter(l_freq=l_freq,
    h_freq=h_freq,
)
  

epochs = mne.Epochs(
    raw_filt,
    events,
    event_id=event_id,
    tmin=-0.1,
    tmax=0.4,
    baseline=(-0.1,0),
    picks="mag",
    reject_by_annotation=True,
    preload=True,
    proj=False,
    reject = None
)

evoked = epochs["auditory"].average() 
# evoked = epochs.average()
#%%

raw_brain_SSS_filt = raw_brain_SSS.copy().notch_filter(np.arange(50, 251, 50), notch_widths=4)
raw_sph_SSS_filt = raw_sph_SSS.copy().notch_filter(np.arange(50, 251, 50), notch_widths=4)
raw_spheroid_SSS_filt = raw_spheroid_SSS.copy().notch_filter(np.arange(50, 251, 50), notch_widths=4)

raw_brain_SSS_filt.filter(l_freq=l_freq,
    h_freq=h_freq ,
)
raw_sph_SSS_filt.filter(l_freq=l_freq,
    h_freq=h_freq ,
)
raw_spheroid_SSS_filt.filter(l_freq=l_freq,
    h_freq=h_freq ,
)
  
epochs_brain = mne.Epochs( 
    raw_brain_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=-0.1, 
    tmax=0.4, 
    baseline=(-0.1,0), 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
    reject = None
) 
  

epochs_sph = mne.Epochs( 
    raw_sph_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=-0.1, 
    tmax=0.4, 
    baseline=(-0.1,0), 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
    reject = None
) 
  
epochs_spheroid = mne.Epochs( 
    raw_spheroid_SSS_filt,  # Choose which variant of SSS is used
    events, 
    event_id=event_id, 
    tmin=-0.1, 
    tmax=0.4, 
    baseline=(-0.1,0), 
    picks="mag", 
    reject_by_annotation=True, 
    preload=True, 
    proj=False, 
    reject = None
) 
  

# create epochs struct   
evoked_brain = epochs_brain["auditory"].average() 
evoked_sph = epochs_sph["auditory"].average() 
evoked_spheroid = epochs_spheroid["auditory"].average() 
#%%
# evoked_SSS = epochs_SSS.average()

# plot   

evoked.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="Raw", 
    ylim=dict(mag=[-600, 400])
) 

evoked_brain.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="suh", 
    ylim=dict(mag=[-600, 400])
)

evoked_sph.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="sph", 
    ylim=dict(mag=[-600, 400])
)

evoked_spheroid.plot( 
    time_unit="s", 
    spatial_colors=True, 
    titles="spheroid", 
    ylim=dict(mag=[-600, 400])
)


#%%
# Sensor topgraphies during evoked response

t_peak = 0.090

fig = evoked.plot_topomap(
    ch_type="mag",
    times=[t_peak],
    vlim=(-350, 350),
    # title="Before SSS",
    colorbar=False
)

'''fig.savefig(
    "ucl_topomap_raw_90ms_0-40.png",
    dpi=300,
    bbox_inches="tight"
)'''

fig = evoked_brain.plot_topomap(
    ch_type="mag",
    times=[t_peak],
    vlim=(-350, 350),
    # title="After SPH SSS",
    colorbar=False
)

'''fig.savefig(
    "ucl_topomap_brain_90ms_0-40.png",
    dpi=300,
    bbox_inches="tight"
)
'''

fig = evoked_sph.plot_topomap(
    ch_type="mag",
    times=[t_peak],
    vlim=(-350, 350),
    # title="After SPH SSS",
    colorbar=False
)

fig = evoked_spheroid.plot_topomap(
    ch_type="mag",
    times=[t_peak],
    vlim=(-350, 350),
    # title="After SPH SSS",
    colorbar=False
)

#%%
# Source estimation
bem = op.join(subjects_dir, subject, "bem", f"{subject}-5120-bem-sol.fif") # could be created manually
spacing = 'oct6'
# spacing = 2
src = op.join(subjects_dir, subject, "bem", f"{subject}-oct-6-src.fif") # could be created manually

# Before SSS
fwd = mne.make_forward_solution(
    evoked.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)

noise_cov = mne.compute_covariance(epochs, tmin=-0.1, tmax=0)
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, noise_cov, verbose=True)
stc = mne.minimum_norm.apply_inverse(
    evoked, inv, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)

#%%

# After SSS
fwd_brain = mne.make_forward_solution(
    evoked_brain.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_brain = mne.compute_covariance(epochs_brain, tmin=-0.1, tmax=0)
inv_brain = mne.minimum_norm.make_inverse_operator(evoked_brain.info, fwd_brain, noise_cov_brain, verbose=True)
stc_brain = mne.minimum_norm.apply_inverse(
    evoked_brain, inv_brain, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)
#%%

# After SSS
fwd_sph = mne.make_forward_solution(
    evoked_sph.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_sph = mne.compute_covariance(epochs_sph, tmin=-0.1, tmax=0)
inv_sph = mne.minimum_norm.make_inverse_operator(evoked_sph.info, fwd_sph, noise_cov_sph, verbose=True)
stc_sph = mne.minimum_norm.apply_inverse(
    evoked_sph, inv_sph, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)

#%%

# After SSS
fwd_spheroid = mne.make_forward_solution(
    evoked_spheroid.info,
    trans=trans,
    bem=bem,
    src=src,
    verbose=True,
)


noise_cov_spheroid = mne.compute_covariance(epochs_spheroid, tmin=-0.1, tmax=0)
inv_spheroid = mne.minimum_norm.make_inverse_operator(evoked_spheroid.info, fwd_spheroid, noise_cov_spheroid, verbose=True)
stc_spheroid = mne.minimum_norm.apply_inverse(
    evoked_spheroid, inv_spheroid, 1.0 / 9.0, method="dSPM", verbose=True     #SNR = 3
)


#%%
stc_lims = [11, 17, 23]

plotter = stc.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim = dict(
    kind="value",
    lims=stc_lims
)
)

plotter = stc_brain.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim = dict(
    kind="value",
    lims=stc_lims
)
)

plotter = stc_sph.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim = dict(
    kind="value",
    lims=stc_lims
)
)

plotter = stc_spheroid.plot(
    hemi="split",
    size=(800, 400),
    initial_time=t_peak,
    subjects_dir=subjects_dir,
    clim = dict(
    kind="value",
    lims=stc_lims
)
)


#%%
labels_dk = mne.read_labels_from_annot(
    subject, parc="aparc", regexp="transversetemporal", subjects_dir=subjects_dir
)
lh_label = labels_dk[0]
rh_label = labels_dk[1]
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
# plt.ylabel('Maximum dSPM value')
plt.legend(frameon=False,loc=2)
plt.xlim(-0.05,0.2)
plt.tight_layout()
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/'
plt.savefig(figpath+'Figure11/dSPMValues_UCL.pdf')


