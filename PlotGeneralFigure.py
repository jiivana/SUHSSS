

import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
import mne
import os
import os.path as op
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/")
import sss_functions as sss\
   
    
import matplotlib.pyplot as plt   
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
#%%
savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/Figure1/'
geompath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/geometry/'


#%% Verify performance with data: 1. SQUID-MEG MNE-sample dataset

# Loading data

# Meshes
mesh_brain = np.load(geompath+"mesh_brain.npy", allow_pickle=True).item()
#%%
from bfieldtools.suhtools import SuhBasis
basis_suh = SuhBasis(mesh_brain, 15)

plotter =  BackgroundPlotter()

plotter.add_mesh(
    mesh_brain,
    scalars = basis_suh.basis[:,1],
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#figname = figpath+'suh0.png'
#plotter.screenshot(figname)
#%%
from trimesh.creation import icosphere
sphere = icosphere(4, 0.1)

from bfieldtools import sphtools
sp = sphtools.cartesian2spherical(sphere.vertices)
ylm = sphtools.ylm(l=1, m=0, theta=sp[:,1], phi=sp[:,2])

plotter =  BackgroundPlotter()

plotter.add_mesh(
    sphere,
    scalars = -1*ylm,
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#figname = figpath+'sph0.png'
#plotter.screenshot(figname)

#%%


plotter =  BackgroundPlotter()

plotter.add_mesh(
    mesh_brain,
    scalars = basis_suh.basis[:,0],
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#plotter.screenshot(figpath+'suh1.png')

ylm = sphtools.ylm(l=1, m=1, theta=sp[:,1], phi=sp[:,2])

plotter =  BackgroundPlotter()

plotter.add_mesh(
    sphere,
    scalars = ylm,
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#plotter.screenshot(figpath+'sph1.png')
#%%


plotter =  BackgroundPlotter()

plotter.add_mesh(
    mesh_brain,
    scalars = basis_suh.basis[:,4],
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#plotter.screenshot(figpath+'suh2.png')

ylm = sphtools.ylm(l=2, m=1, theta=sp[:,1], phi=sp[:,2])

plotter =  BackgroundPlotter()

plotter.add_mesh(
    sphere,
    scalars = -1*ylm,
    cmap='RdBu',
    opacity=1,
    smooth_shading=True
)
plotter.remove_scalar_bar()
plotter.camera.tight(view='yz')
plotter.show()
#plotter.screenshot(figpath+'sph2.png')
#%%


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



#%% load data (full source space data including cortex and cerebellum)

# meshes
mesh_brain = np.load(geompath + "mesh_brain.npy", allow_pickle=True).item()
mesh_head = np.load(geompath + "mesh_head.npy", allow_pickle=True).item()
mesh_sources = np.load(geompath + "mesh_sources.npy", allow_pickle=True).item()


# sensor locations p
p_squid_102 = np.load(geompath + "p_squid_102.npy")

# sensor normals n
n_squid_102 = np.load(geompath + "n_squid_102.npy")

leadfield_squid_102 = np.load(geompath + "leadfield_squid_102_full_three_layer_bem.npy")


# center of cortical sourcespace
center_sphere = np.load(geompath + 'center_sphere.npy')

#%% Initialization of SUH and SPH

# SUH

N_suh = 100 # number of basis functions

Bsuh_brain_squid_102 = sss.compute_suh_basis(mesh_brain, p_squid_102, n_squid_102, N_suh=N_suh)

# SPH
l=15    # number of basis functions
min_dist=0.002

# example of previus center center = np.mean(p_opm_102, axis=0)
Bca_squid_102, Bcb_squid_102 = sss.compute_sph_basis(center_sphere, p_squid_102, n_squid_102, l, min_dist=min_dist)


# normalization to unit length


for j in range(Bca_squid_102.shape[1]):
    Bca_squid_102[:, j] = Bca_squid_102[:, j] / np.linalg.norm(Bca_squid_102[:, j])

for j in range(Bcb_squid_102.shape[1]):
    Bcb_squid_102[:, j] = Bcb_squid_102[:, j] / np.linalg.norm(Bcb_squid_102[:, j])

for j in range(Bsuh_brain_squid_102.shape[1]):
    Bsuh_brain_squid_102[:, j] = (Bsuh_brain_squid_102[:, j] / np.linalg.norm(Bsuh_brain_squid_102[:, j]))


#%%

info = mne.io.read_info('info_squid_102-info.fif')
info = mne.pick_info(info, mne.pick_types(info, meg="mag"))

#%%

sind = 500

bfield = leadfield_squid_102[:,sind]
cl = np.max(np.abs(bfield))
mne.viz.plot_topomap(bfield,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_original.pdf')

#%%

# SQUID 102
corrsuh_brain_squid_102 = np.zeros((Bsuh_brain_squid_102.shape[1]))
corrsph_squid_102 = np.zeros((Bca_squid_102.shape[1]))


b = (bfield - np.mean(bfield)) / np.linalg.norm(bfield - np.mean(bfield))

for i in range(corrsuh_brain_squid_102.shape[0]):
    pinv = np.linalg.pinv(Bsuh_brain_squid_102[:,0:i+1])
    alpha_suh = pinv @ bfield
    reco = Bsuh_brain_squid_102[:,0:i+1] @ alpha_suh
    a = (reco - np.mean(reco)) / np.linalg.norm(reco - np.mean(reco))
    corrsuh_brain_squid_102[i] = np.sum(a*b)

for i in range(corrsph_squid_102.shape[0]):
    pinv = np.linalg.pinv(Bca_squid_102[:,0:i+1])
    alpha_sph = pinv @ bfield
    reco = Bca_squid_102[:,0:i+1] @ alpha_sph
    a = (reco - np.mean(reco)) / np.linalg.norm(reco - np.mean(reco))
    corrsph_squid_102[i] = np.sum(a*b)


#%%
plt.figure(figsize=(4,4))
plt.plot(np.arange(1, corrsuh_brain_squid_102.shape[0]+1),corrsuh_brain_squid_102,label='SUH')
plt.plot(np.arange(1, corrsph_squid_102.shape[0]+1),corrsph_squid_102,label='SPH')
plt.xlim(0,50)
plt.legend(frameon=False)
plt.xlabel('Number of components')
plt.ylabel('Correlation')
plt.tight_layout()
plt.savefig(figpath+'correlation.pdf')
#%%

Ncomps = 4
pinv = np.linalg.pinv(Bsuh_brain_squid_102[:,0:Ncomps])
alpha_suh = pinv @ bfield
reco = Bsuh_brain_squid_102[:,0:Ncomps] @ alpha_suh
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_0_suh.pdf')


pinv = np.linalg.pinv(Bca_squid_102[:,0:Ncomps])
alpha_sph = pinv @ bfield
reco = Bca_squid_102[:,0:Ncomps] @ alpha_sph
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_0_sph.pdf')


#%%

Ncomps = 8
pinv = np.linalg.pinv(Bsuh_brain_squid_102[:,0:Ncomps])
alpha_suh = pinv @ bfield
reco = Bsuh_brain_squid_102[:,0:Ncomps] @ alpha_suh
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_1_suh.pdf')


pinv = np.linalg.pinv(Bca_squid_102[:,0:Ncomps])
alpha_sph = pinv @ bfield
reco = Bca_squid_102[:,0:Ncomps] @ alpha_sph
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_1_sph.pdf')
#%%
Ncomps = 21
pinv = np.linalg.pinv(Bsuh_brain_squid_102[:,0:Ncomps])
alpha_suh = pinv @ bfield
reco = Bsuh_brain_squid_102[:,0:Ncomps] @ alpha_suh
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_2_suh.pdf')


pinv = np.linalg.pinv(Bca_squid_102[:,0:Ncomps])
alpha_sph = pinv @ bfield
reco = Bca_squid_102[:,0:Ncomps] @ alpha_sph
mne.viz.plot_topomap(reco,pos=info,contours=8,vlim=(-cl,cl),size=3.5)
plt.savefig(figpath+'topo_2_sph.pdf')


