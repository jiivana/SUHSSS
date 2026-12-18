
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
import pickle
import os
import os.path as op
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/")
import sss_functions as sss

#%%

savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/Figure5/'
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


# sensor locations p
p_opm_102 = np.load(geompath + "p_opm_102.npy")
p_squid_102 = np.load(geompath + "p_squid_102.npy")
p_opm3_102 = np.load(geompath + "p_opm3_102.npy")

# sensor normals n
n_opm_102 = np.load(geompath + "n_opm_102.npy")
n_squid_102 = np.load(geompath + "n_squid_102.npy")
n_opm3_102 = np.load(geompath + "n_opm3_102.npy")


# center of cortical sourcespace
center_sphere = np.load(geompath + 'center_sphere.npy')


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

#%% define the number of moments used in expansion and formation of magnetic subspaces

# Magnetic field at sensors due to inne and outer SPH,l = 8 for inner and l=3 for outer as suggested by Taulu (2025)

l_in = 8
l_in = l_in*(l_in + 2)
l_out = 3
l_out = l_out*(l_out + 2)

Bca_opm_102 = Bca_opm_102[:,:l_in]
Bcb_opm_102 = Bcb_opm_102[:,:l_out]
Bca_squid_102 = Bca_squid_102[:,:l_in]
Bcb_squid_102 = Bcb_squid_102[:,:l_out]
Bca_opm3_102 = Bca_opm3_102[:,:l_in]
Bcb_opm3_102 = Bcb_opm3_102[:,:l_out]


# Same amount of SUHs
Bsuh_brain_opm_102 = Bsuh_brain_opm_102[:, :l_in]

Bsuh_brain_squid_102 = Bsuh_brain_squid_102[:, :l_in]

Bsuh_brain_opm3_102 = Bsuh_brain_opm3_102[:, :l_in]

# Same amount of Spheroids
Bca_spheroid_opm_102 = Bca_spheroid_opm_102[:,:l_in]
Bca_spheroid_squid_102 = Bca_spheroid_squid_102[:,:l_in]
Bca_spheroid_opm3_102 = Bca_spheroid_opm3_102[:,:l_in]


# Formation of magnetic subspaces

# SUH(brain) + SPH(external)
B_brain_sph_opm_102 = np.hstack([Bsuh_brain_opm_102, Bcb_opm_102])
B_brain_sph_squid_102 = np.hstack([Bsuh_brain_squid_102, Bcb_squid_102])
B_brain_sph_opm3_102 = np.hstack([Bsuh_brain_opm3_102, Bcb_opm3_102])

# SPH(internal) + SPH(external)
B_sph_sph_opm_102 = np.hstack([Bca_opm_102, Bcb_opm_102])
B_sph_sph_squid_102 = np.hstack([Bca_squid_102, Bcb_squid_102])
B_sph_sph_opm3_102 = np.hstack([Bca_opm3_102, Bcb_opm3_102])

# Spheroidal(internal) + SPH(external)
B_spheroid_sph_opm_102 = np.hstack([Bca_spheroid_opm_102, Bcb_opm_102])
B_spheroid_sph_squid_102 = np.hstack([Bca_spheroid_squid_102, Bcb_squid_102])
B_spheroid_sph_opm3_102 = np.hstack([Bca_spheroid_opm3_102, Bcb_opm3_102])


#%% Simulation: SSS matrix condition numbers


# Condition numbers of subspaces

# internal
cond_brain_opm_102 = np.linalg.cond(Bsuh_brain_opm_102)
cond_brain_squid_102 = np.linalg.cond(Bsuh_brain_squid_102)
cond_brain_opm3_102 = np.linalg.cond(Bsuh_brain_opm3_102)

cond_sph_opm_102 = np.linalg.cond(Bca_opm_102)
cond_sph_squid_102 = np.linalg.cond(Bca_squid_102)
cond_sph_opm3_102 = np.linalg.cond(Bca_opm3_102)

cond_spheroid_opm_102 = np.linalg.cond(Bca_spheroid_opm_102)
cond_spheroid_squid_102 = np.linalg.cond(Bca_spheroid_squid_102)
cond_spheroid_opm3_102 = np.linalg.cond(Bca_spheroid_opm3_102)


# internal + external
cond_brain_sph_opm_102 = np.linalg.cond(B_brain_sph_opm_102)
cond_brain_sph_squid_102 = np.linalg.cond(B_brain_sph_squid_102)
cond_brain_sph_opm3_102 = np.linalg.cond(B_brain_sph_opm3_102)


cond_sph_sph_opm_102 = np.linalg.cond(B_sph_sph_opm_102)
cond_sph_sph_squid_102 = np.linalg.cond(B_sph_sph_squid_102)
cond_sph_sph_opm3_102 = np.linalg.cond(B_sph_sph_opm3_102)

cond_spheroid_sph_opm_102 = np.linalg.cond(B_spheroid_sph_opm_102)
cond_spheroid_sph_squid_102 = np.linalg.cond(B_spheroid_sph_squid_102)
cond_spheroid_sph_opm3_102 = np.linalg.cond(B_spheroid_sph_opm3_102)
print(f"{'Basis':<30} {'OPM102':>12} {'SQUID102':>12} {'OPM3_102':>12}")
print("-"*70)

print(f"{'SUH(brain)':<30} {cond_brain_opm_102:12.3e} {cond_brain_squid_102:12.3e} {cond_brain_opm3_102:12.3e}")
print(f"{'SPH(internal)':<30} {cond_sph_opm_102:12.3e} {cond_sph_squid_102:12.3e} {cond_sph_opm3_102:12.3e}")
print(f"{'Spheroid(internal)':<30} {cond_spheroid_opm_102:12.3e} {cond_spheroid_squid_102:12.3e} {cond_spheroid_opm3_102:12.3e}")

print("-"*70)

print(f"{'SUH(brain)+SPH(ext)':<30} "
      f"{cond_brain_sph_opm_102:12.3e} "
      f"{cond_brain_sph_squid_102:12.3e} "
      f"{cond_brain_sph_opm3_102:12.3e}")

print(f"{'SPH(int)+SPH(ext)':<30} "
      f"{cond_sph_sph_opm_102:12.3e} "
      f"{cond_sph_sph_squid_102:12.3e} "
      f"{cond_sph_sph_opm3_102:12.3e}")

print(f"{'Spheroid(int)+SPH(ext)':<30} "
      f"{cond_spheroid_sph_opm_102:12.3e} "
      f"{cond_spheroid_sph_squid_102:12.3e} "
      f"{cond_spheroid_sph_opm3_102:12.3e}")

#%%
u,s,v = np.linalg.svd(Bsuh_brain_opm_102)
s_suh_opm_102 = s

u,s,v = np.linalg.svd(Bca_opm_102)
s_sph_opm_102 = s

u,s,v = np.linalg.svd(Bca_spheroid_opm_102)
s_spheroid_opm_102 = s

u,s,v = np.linalg.svd(Bsuh_brain_opm3_102)
s_suh_opm3_102 = s

u,s,v = np.linalg.svd(Bca_opm3_102)
s_sph_opm3_102 = s

u,s,v = np.linalg.svd(Bca_spheroid_opm3_102)
s_spheroid_opm3_102 = s


#%%
u,s,v = np.linalg.svd(B_brain_sph_opm_102)
s_suh_sph_opm_102 = s

u,s,v = np.linalg.svd(B_sph_sph_opm_102)
s_sph_sph_opm_102 = s

u,s,v = np.linalg.svd(B_spheroid_sph_opm_102)
s_spheroid_sph_opm_102 = s

u,s,v = np.linalg.svd(B_brain_sph_squid_102)
s_suh_sph_squid_102 = s

u,s,v = np.linalg.svd(B_sph_sph_squid_102)
s_sph_sph_squid_102 = s

u,s,v = np.linalg.svd(B_spheroid_sph_squid_102)
s_spheroid_sph_squid_102 = s

u,s,v = np.linalg.svd(B_brain_sph_opm3_102)
s_suh_sph_opm3_102 = s

u,s,v = np.linalg.svd(B_sph_sph_opm3_102)
s_sph_sph_opm3_102 = s

u,s,v = np.linalg.svd(B_spheroid_sph_opm3_102)
s_spheroid_sph_opm3_102 = s

#%%

fig, axes = plt.subplots(1, 3, sharex=True, sharey=True,figsize=(12,5))
axes[0].semilogy(s_suh_sph_opm_102,'-.',label='SUH')
axes[0].semilogy(s_sph_sph_opm_102,'-.',label='SPH')
axes[0].semilogy(s_spheroid_sph_opm_102,'-.',label='Spheroid')
axes[0].set_xlabel('Component index')
axes[0].set_ylabel('Singular value')
axes[0].set_title('nOPM')
axes[0].legend(frameon=False)

axes[1].semilogy(s_suh_sph_squid_102,'-.',label='SUH')
axes[1].semilogy(s_sph_sph_squid_102,'-.',label='SPH')
axes[1].semilogy(s_spheroid_sph_squid_102,'-.',label='Spheroid')
axes[1].set_title('mSQUID')


axes[2].semilogy(s_suh_sph_opm3_102,'-.',label='SUH')
axes[2].semilogy(s_sph_sph_opm3_102,'-.',label='SPH')
axes[2].semilogy(s_spheroid_sph_opm3_102,'-.',label='Spheroid')
axes[2].set_title('triOPM')
plt.tight_layout()
plt.savefig(figpath+'svds.pdf')

#%%

corrs_brain_sph_opm_102 = np.cos(scipy.linalg.subspace_angles(Bsuh_brain_opm_102, Bcb_opm_102))
corrs_brain_sph_squid_102 = np.cos(scipy.linalg.subspace_angles(Bsuh_brain_squid_102, Bcb_squid_102))
corrs_brain_sph_opm3_102 = np.cos(scipy.linalg.subspace_angles(Bsuh_brain_opm3_102, Bcb_opm3_102))

corrs_sph_sph_opm_102 = np.cos(scipy.linalg.subspace_angles(Bca_opm_102, Bcb_opm_102))
corrs_sph_sph_squid_102 = np.cos(scipy.linalg.subspace_angles(Bca_squid_102, Bcb_squid_102))
corrs_sph_sph_opm3_102 = np.cos(scipy.linalg.subspace_angles(Bca_opm3_102, Bcb_opm3_102))

corrs_spheroid_sph_opm_102 = np.cos(scipy.linalg.subspace_angles(Bca_spheroid_opm_102, Bcb_opm_102))
corrs_spheroid_sph_squid_102 = np.cos(scipy.linalg.subspace_angles(Bca_spheroid_squid_102, Bcb_squid_102))
corrs_spheroid_sph_opm3_102 = np.cos(scipy.linalg.subspace_angles(Bca_spheroid_opm3_102, Bcb_opm3_102))

print(f"{'Basis':<30} {'OPM102 min/mean/max':>25} {'SQUID102 min/mean/max':>25} {'OPM3_102 min/mean/max':>25}")
print("-"*110)

print(f"{'SUH(brain)+SPH(ext)':<30} "
      f"{corrs_brain_sph_opm_102.min():>12.3f}/{corrs_brain_sph_opm_102.mean():.3f}/{corrs_brain_sph_opm_102.max():.3f} "
      f"{corrs_brain_sph_squid_102.min():>11.3f}/{corrs_brain_sph_squid_102.mean():.3f}/{corrs_brain_sph_squid_102.max():.3f} "
      f"{corrs_brain_sph_opm3_102.min():>12.3f}/{corrs_brain_sph_opm3_102.mean():.3f}/{corrs_brain_sph_opm3_102.max():.3f}")

print(f"{'SPH(int)+SPH(ext)':<30} "
      f"{corrs_sph_sph_opm_102.min():>12.3f}/{corrs_sph_sph_opm_102.mean():.3f}/{corrs_sph_sph_opm_102.max():.3f} "
      f"{corrs_sph_sph_squid_102.min():>11.3f}/{corrs_sph_sph_squid_102.mean():.3f}/{corrs_sph_sph_squid_102.max():.3f} "
      f"{corrs_sph_sph_opm3_102.min():>12.3f}/{corrs_sph_sph_opm3_102.mean():.3f}/{corrs_sph_sph_opm3_102.max():.3f}")

print(f"{'Spheroid(int)+SPH(ext)':<30} "
      f"{corrs_spheroid_sph_opm_102.min():>12.3f}/{corrs_spheroid_sph_opm_102.mean():.3f}/{corrs_spheroid_sph_opm_102.max():.3f} "
      f"{corrs_spheroid_sph_squid_102.min():>11.3f}/{corrs_spheroid_sph_squid_102.mean():.3f}/{corrs_spheroid_sph_squid_102.max():.3f} "
      f"{corrs_spheroid_sph_opm3_102.min():>12.3f}/{corrs_spheroid_sph_opm3_102.mean():.3f}/{corrs_spheroid_sph_opm3_102.max():.3f}")


#%%
# toplot = np.stack((corrs_brain_sph_opm_102,corrs_sph_sph_opm_102,corrs_spheroid_sph_opm_102)).T
# plt.figure()
# plt.boxplot(toplot)
# plt.ylim(0.985,1.002)
# plt.xticks(np.array((1,2,3)), labels=['suh', 'sph', 'spheroid'])
# plt.title('OPM 102')

# toplot = np.stack((corrs_brain_sph_squid_102,corrs_sph_sph_opm_102,corrs_spheroid_sph_squid_102)).T
# plt.figure()
# plt.boxplot(toplot)
# plt.ylim(0.985,1.002)
# plt.xticks(np.array((1,2,3)), labels=['suh', 'sph', 'spheroid'])
# plt.title('SQUID 102')

# toplot = np.stack((corrs_brain_sph_opm3_102,corrs_sph_sph_opm3_102,corrs_spheroid_sph_opm3_102)).T
# plt.figure()
# plt.boxplot(toplot)
# plt.xticks(np.array((1,2,3)), labels=['suh', 'sph', 'spheroid'])
# plt.title('OPM3 102')


#%%


fig, axes = plt.subplots(1, 3, sharex=True, sharey=False,figsize=(12,5))
toplot = np.stack((corrs_brain_sph_opm_102,corrs_sph_sph_opm_102,corrs_spheroid_sph_opm_102)).T
axes[0].boxplot(toplot)
axes[0].set_ylim(0.985,1.002)
axes[0].set_xticks(np.array((1,2,3)), labels=['SUH', 'SPH', 'Spheroid'])
axes[0].set_ylabel('Cosine similarity')
axes[0].set_title('nOPM')

toplot = np.stack((corrs_brain_sph_squid_102,corrs_sph_sph_opm_102,corrs_spheroid_sph_squid_102)).T
axes[1].boxplot(toplot)
axes[1].set_ylim(0.985,1.002)
axes[1].set_xticks(np.array((1,2,3)), labels=['SUH', 'SPH', 'Spheroid'])
axes[1].set_title('mSQUID')

toplot = np.stack((corrs_brain_sph_opm3_102,corrs_sph_sph_opm3_102,corrs_spheroid_sph_opm3_102)).T
axes[2].boxplot(toplot)
# axes[2].set_ylim(0.985,1.002)
axes[2].set_xticks(np.array((1,2,3)), labels=['SUH', 'SPH', 'Spheroid'])
axes[2].set_title('triOPM')
plt.tight_layout()
plt.savefig(figpath+'subspacecors.pdf')

