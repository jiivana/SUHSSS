
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 28 13:04:40 2026

@author: kylmao1

Main metrics for interferfence rejection comparing SUH spheroidal, spherical and multi-spherical basis.
This script uses info from 'initialization_full.py' file using cortex and cerebellum as sourcespace
===================================================================================================================================

"""


import numpy as np
import scipy

import pyvista as pv
from pyvistaqt import BackgroundPlotter
import matplotlib.pyplot as plt
import mne
from ceremegbellum.cmb import get_cerebellum_data, setup_full_source_space, CMB_DATA_DIR
from ceremegbellum.cmb import (
    visualization as cmb_viz,
)
import pickle
import os
import os.path as op
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_results/")
import sss_functions as sss

#%%

savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/'
geompath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/geometry/'


#%% plotting settings
plt.rc('font', size=18)
plt.rc('axes', titlesize=22)
plt.rc('axes', labelsize=18)
plt.rc('xtick', labelsize=14)
plt.rc('ytick', labelsize=14)
plt.rc('legend', fontsize=14)
plt.rc('lines', linewidth=3)
colors = plt.cm.tab10.colors
plt.rc('axes', prop_cycle=plt.cycler(color=colors))

pv.OFF_SCREEN = False
pv.global_theme.notebook = False

#%% load data (full source space data including cortex and cerebellum)

# meshes
mesh_brain = np.load(geompath + "mesh_brain.npy", allow_pickle=True).item()
mesh_head = np.load(geompath + "mesh_head.npy", allow_pickle=True).item()
mesh_sources = np.load(geompath + "mesh_sources.npy", allow_pickle=True).item()


# sensor locations p
p_opm_102 = np.load(geompath + "p_opm_102.npy")
p_squid_102 = np.load(geompath + "p_squid_102.npy")
p_opm3_102 = np.load(geompath + "p_opm3_102.npy")

# sensor normals n
n_opm_102 = np.load(geompath + "n_opm_102.npy")
n_squid_102 = np.load(geompath + "n_squid_102.npy")
n_opm3_102 = np.load(geompath + "n_opm3_102.npy")

leadfield_opm_102 = np.load(geompath + "leadfield_opm_102_full_three_layer_bem.npy")
leadfield_squid_102 = np.load(geompath + "leadfield_squid_102_full_three_layer_bem.npy")
leadfield_opm3_102 = np.load(geompath + "leadfield_opm3_102_full_three_layer_bem.npy")


# center of cortical sourcespace
center_sphere = np.load(geompath + 'center_sphere.npy')

# Load full source space in head coordinates from sample subject
src_full = mne.read_source_spaces(geompath + "sample_cortex_spacing2_cerebellum_sparse-src.fif")

# load cerebellum geometry
cerebellum_geo = np.load(geompath + 'cerebellum_geo', allow_pickle=True)


#%% Initialization of SUH and SPH

# SUH

N_suh = 300 # number of basis functions

# calculate B field in sensors due SUH copmponents
Bsuh_brain_opm_102 = sss.compute_suh_basis(mesh_brain, p_opm_102, n_opm_102, N_suh=N_suh)  # Assumed that sensors point-like

Bsuh_brain_squid_102 = sss.compute_suh_basis(mesh_brain, p_squid_102, n_squid_102, N_suh=N_suh)

Bsuh_brain_opm3_102 = sss.compute_suh_basis(mesh_brain, p_opm3_102, n_opm3_102, N_suh=N_suh)

# SPH
l=15    # number of basis functions
min_dist=0.002

# example of previus center center = np.mean(p_opm_102, axis=0)
Bca_opm_102, Bcb_opm_102 = sss.compute_sph_basis(center_sphere, p_opm_102, n_opm_102, l, min_dist=min_dist)   # spehre center at average of sensors, better would be average of cortical/brain mesh
Bca_squid_102, Bcb_squid_102 = sss.compute_sph_basis(center_sphere, p_squid_102, n_squid_102, l, min_dist=min_dist)
Bca_opm3_102, Bcb_opm3_102 = sss.compute_sph_basis(center_sphere, p_opm3_102, n_opm3_102, l, min_dist=min_dist)


# normalization to unit length

for j in range(Bca_opm_102.shape[1]):
    Bca_opm_102[:, j] = Bca_opm_102[:, j] / np.linalg.norm(Bca_opm_102[:, j])

for j in range(Bcb_opm_102.shape[1]):
    Bcb_opm_102[:, j] = Bcb_opm_102[:, j] / np.linalg.norm(Bcb_opm_102[:, j])

for j in range(Bsuh_brain_opm_102.shape[1]):
    Bsuh_brain_opm_102[:, j] = (Bsuh_brain_opm_102[:, j] / np.linalg.norm(Bsuh_brain_opm_102[:, j]))


for j in range(Bca_squid_102.shape[1]):
    Bca_squid_102[:, j] = Bca_squid_102[:, j] / np.linalg.norm(Bca_squid_102[:, j])

for j in range(Bcb_squid_102.shape[1]):
    Bcb_squid_102[:, j] = Bcb_squid_102[:, j] / np.linalg.norm(Bcb_squid_102[:, j])

for j in range(Bsuh_brain_squid_102.shape[1]):
    Bsuh_brain_squid_102[:, j] = (Bsuh_brain_squid_102[:, j] / np.linalg.norm(Bsuh_brain_squid_102[:, j]))


for j in range(Bca_opm3_102.shape[1]):
    Bca_opm3_102[:, j] = Bca_opm3_102[:, j] / np.linalg.norm(Bca_opm3_102[:, j])

for j in range(Bcb_opm3_102.shape[1]):
    Bcb_opm3_102[:, j] = Bcb_opm3_102[:, j] / np.linalg.norm(Bcb_opm3_102[:, j])

for j in range(Bsuh_brain_opm3_102.shape[1]):
    Bsuh_brain_opm3_102[:, j] = (Bsuh_brain_opm3_102[:, j] / np.linalg.norm(Bsuh_brain_opm3_102[:, j]))
#%% Initialization of prolate spheroidal basis


Bca_spheroid_opm_102, Bcb_spheroid_opm_102, major_opm_102, minor_opm_102 = sss.compute_spheroidal_basis(center_sphere, p_opm_102, n_opm_102, l, min_dist=min_dist,matlab_dir='/Volumes/project2/quneuro/suh/analysis/MATLAB/')   # spheroidal center at average of sensors, better would be average of cortical/brain mesh
Bca_spheroid_squid_102, Bcb_spheroid_squid_102,_,_ = sss.compute_spheroidal_basis(center_sphere, p_squid_102, n_squid_102, l, min_dist=min_dist,matlab_dir='/Volumes/project2/quneuro/suh/analysis/MATLAB/')
Bca_spheroid_opm3_102, Bcb_spheroid_opm3_102,_,_ = sss.compute_spheroidal_basis(center_sphere, p_opm3_102, n_opm3_102, l, min_dist=min_dist,matlab_dir='/Volumes/project2/quneuro/suh/analysis/MATLAB/')

# Normalizing to unit length
for j in range(Bca_spheroid_opm_102.shape[1]):
    Bca_spheroid_opm_102[:, j] = Bca_spheroid_opm_102[:, j] / np.linalg.norm(Bca_spheroid_opm_102[:, j])

for j in range(Bcb_spheroid_opm_102.shape[1]):
    Bcb_spheroid_opm_102[:, j] = Bcb_spheroid_opm_102[:, j] / np.linalg.norm(Bcb_spheroid_opm_102[:, j])
    
for j in range(Bca_spheroid_squid_102.shape[1]):
    Bca_spheroid_squid_102[:, j] = Bca_spheroid_squid_102[:, j] / np.linalg.norm(Bca_spheroid_squid_102[:, j])

for j in range(Bcb_spheroid_squid_102.shape[1]):
    Bcb_spheroid_squid_102[:, j] = Bcb_spheroid_squid_102[:, j] / np.linalg.norm(Bcb_spheroid_squid_102[:, j])
    
for j in range(Bca_spheroid_opm3_102.shape[1]):
    Bca_spheroid_opm3_102[:, j] = Bca_spheroid_opm3_102[:, j] / np.linalg.norm(Bca_spheroid_opm3_102[:, j])

for j in range(Bcb_spheroid_opm3_102.shape[1]):
    Bcb_spheroid_opm3_102[:, j] = Bcb_spheroid_opm3_102[:, j] / np.linalg.norm(Bcb_spheroid_opm3_102[:, j])

#%% Plotting geometry
plotter = BackgroundPlotter()


# Meshes
brain_surf = pv.make_tri_mesh(mesh_brain.vertices, mesh_brain.faces)
head_surf = pv.make_tri_mesh(mesh_head.vertices, mesh_head.faces)
sources_surf = pv.make_tri_mesh(mesh_sources.vertices, mesh_sources.faces)

# plotter.add_mesh(brain_surf, color='red', show_edges=True, opacity=0.8)
# plotter.add_mesh(tempbrain_surf, color='yellow', show_edges=True, opacity=0.5)
# plotter.add_mesh(head_surf, color='white', show_edges=False, opacity=0.3)
plotter.add_mesh(sources_surf.smooth(n_iter=100, relaxation_factor=0.05, feature_angle=60.0),
                  color='gray', smooth_shading=True, opacity=1.0) # make sources_surf (cortex + cerebellum) smoother for plotting

# Sphere
R_opm_102 = np.min(np.linalg.norm(p_opm_102-center_sphere, axis=1)) - min_dist
# sphere = pv.Sphere(radius=R_opm_102, center=np.zeros((1,3)))
sphere = pv.Sphere(radius=R_opm_102, center=center_sphere)
# sphere = pv.Sphere(radius=R_opm_102, center=sphere_centers[0, :])
# plotter.add_mesh(sphere, color='green',opacity=0.5)

# Spheroid

ellipsoid = pv.ParametricEllipsoid(
    xradius=minor_opm_102,
    yradius=major_opm_102,
    zradius=minor_opm_102,
)

ellipsoid.translate(center_sphere, inplace=True)
plotter.add_mesh(ellipsoid, opacity=0.3, color="red")


# Sensors
# plotter.add_points(p_opm_102-center_sphere, color='light_blue')
# plotter.add_points(p_opm_102-sphere_centers[0, :], color='green')
plotter.add_points(p_opm_102, color='dark_blue')
# plotter.add_points(p_ucl_86, color='red')


plotter.show_bounds(
    grid='back',
    location='outer',
    all_edges=True,   
    xtitle='X Axis', 
    ytitle='Y Axis', 
    ztitle='Z Axis'
)
plotter.view_yz()


#%% Correlation: how many harmonic modes needed to explain the leadfield (Slow)
# OPM 102
corrsuh_brain_opm_102 = np.zeros((leadfield_opm_102.shape[1],Bsuh_brain_opm_102.shape[1])) # correaltion for all sources x increasing number of modes/basisfunctions
corrsph_opm_102 = np.zeros((leadfield_opm_102.shape[1],Bca_opm_102.shape[1]))
corrspheroid_opm_102 = np.zeros((leadfield_opm_102.shape[1],Bca_spheroid_opm_102.shape[1]))

b = (leadfield_opm_102 - np.mean(leadfield_opm_102, axis=0)) / np.linalg.norm(leadfield_opm_102 - np.mean(leadfield_opm_102, axis=0), axis=0) # normalized so that each column has average 0 and L2-norm 1
                                                    
for i in range(corrsuh_brain_opm_102.shape[1]):
    pinv = np.linalg.pinv(Bsuh_brain_opm_102[:,0:i+1])
    alpha_suh = pinv@leadfield_opm_102
    reco = Bsuh_brain_opm_102[:,0:i+1] @ alpha_suh
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0) # normalizing same as b
    corrsuh_brain_opm_102[:,i] = np.sum(a*b,axis=0) # correlation of sensorvalues for certain source using up to i modes
    
    
for i in range(corrsph_opm_102.shape[1]):
    pinv = np.linalg.pinv(Bca_opm_102[:,0:i+1])
    alpha_sph = pinv@leadfield_opm_102
    reco = Bca_opm_102[:,0:i+1] @ alpha_sph
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrsph_opm_102[:,i] = np.sum(a*b,axis=0)
    
    
for i in range(corrspheroid_opm_102.shape[1]):
    pinv = np.linalg.pinv(Bca_spheroid_opm_102[:,0:i+1])
    alpha_spheroid = pinv@leadfield_opm_102
    reco = Bca_spheroid_opm_102[:,0:i+1] @ alpha_spheroid
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrspheroid_opm_102[:,i] = np.sum(a*b,axis=0)
    
    
print('OPM done')

# SQUID 102
corrsuh_brain_squid_102 = np.zeros((leadfield_squid_102.shape[1], Bsuh_brain_squid_102.shape[1]))
corrsph_squid_102 = np.zeros((leadfield_squid_102.shape[1], Bca_squid_102.shape[1]))
corrspheroid_squid_102 = np.zeros((leadfield_squid_102.shape[1],Bca_spheroid_squid_102.shape[1]))


b = (leadfield_squid_102 - np.mean(leadfield_squid_102, axis=0)) / np.linalg.norm(leadfield_squid_102 - np.mean(leadfield_squid_102, axis=0), axis=0)

for i in range(corrsuh_brain_squid_102.shape[1]):
    pinv = np.linalg.pinv(Bsuh_brain_squid_102[:,0:i+1])
    alpha_suh = pinv @ leadfield_squid_102
    reco = Bsuh_brain_squid_102[:,0:i+1] @ alpha_suh
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrsuh_brain_squid_102[:,i] = np.sum(a*b, axis=0)

for i in range(corrsph_squid_102.shape[1]):
    pinv = np.linalg.pinv(Bca_squid_102[:,0:i+1])
    alpha_sph = pinv @ leadfield_squid_102
    reco = Bca_squid_102[:,0:i+1] @ alpha_sph
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrsph_squid_102[:,i] = np.sum(a*b, axis=0)
    
for i in range(corrspheroid_squid_102.shape[1]):
    pinv = np.linalg.pinv(Bca_spheroid_squid_102[:,0:i+1])
    alpha_spheroid = pinv@leadfield_squid_102
    reco = Bca_spheroid_squid_102[:,0:i+1] @ alpha_spheroid
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrspheroid_squid_102[:,i] = np.sum(a*b,axis=0)

print('SQUID done')

# OPM3 102

corrsuh_brain_opm3_102 = np.zeros((leadfield_opm3_102.shape[1], Bsuh_brain_opm3_102.shape[1]))
corrsph_opm3_102 = np.zeros((leadfield_opm3_102.shape[1], Bca_opm3_102.shape[1]))
corrspheroid_opm3_102 = np.zeros((leadfield_opm3_102.shape[1],Bca_spheroid_opm3_102.shape[1]))

b = (leadfield_opm3_102 - np.mean(leadfield_opm3_102, axis=0)) / np.linalg.norm(leadfield_opm3_102 - np.mean(leadfield_opm3_102, axis=0), axis=0)

for i in range(corrsuh_brain_opm3_102.shape[1]):
    pinv = np.linalg.pinv(Bsuh_brain_opm3_102[:,0:i+1])
    alpha_suh = pinv @ leadfield_opm3_102
    reco = Bsuh_brain_opm3_102[:,0:i+1] @ alpha_suh
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrsuh_brain_opm3_102[:,i] = np.sum(a*b, axis=0)
    
for i in range(corrsph_opm3_102.shape[1]):
    pinv = np.linalg.pinv(Bca_opm3_102[:,0:i+1])
    alpha_sph = pinv @ leadfield_opm3_102
    reco = Bca_opm3_102[:,0:i+1] @ alpha_sph
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrsph_opm3_102[:,i] = np.sum(a*b, axis=0)
    
for i in range(corrspheroid_opm3_102.shape[1]):
    pinv = np.linalg.pinv(Bca_spheroid_opm3_102[:,0:i+1])
    alpha_spheroid = pinv@leadfield_opm3_102
    reco = Bca_spheroid_opm3_102[:,0:i+1] @ alpha_spheroid
    a = (reco - np.mean(reco, axis=0)) / np.linalg.norm(reco - np.mean(reco, axis=0), axis=0)
    corrspheroid_opm3_102[:,i] = np.sum(a*b,axis=0)

print('OPM3 done')

#%%


np.save(savepath+'corrsuh_brain_opm_102.npy',corrsuh_brain_opm_102)
np.save(savepath+'corrsph_opm_102.npy',corrsph_opm_102)
np.save(savepath+'corrspheroid_opm_102.npy',corrspheroid_opm_102)

np.save(savepath+'corrsuh_brain_squid_102.npy',corrsuh_brain_squid_102)
np.save(savepath+'corrsph_squid_102.npy',corrsph_squid_102)
np.save(savepath+'corrspheroid_squid_102.npy',corrspheroid_squid_102)


np.save(savepath+'corrsuh_brain_opm3_102.npy',corrsuh_brain_opm3_102)
np.save(savepath+'corrsph_opm3_102.npy',corrsph_opm3_102)
np.save(savepath+'corrspheroid_opm3_102.npy',corrspheroid_opm3_102)

