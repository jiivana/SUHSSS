import numpy as np
import matplotlib.pyplot as plt
import mne


# from ceremegbellum.cmb import (
#     visualization as cmb_viz,
# )
import pyvista as pv
from pyvistaqt import BackgroundPlotter

#%%
geompath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/geometry/'
savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/'

#%%



# Load full source space in head coordinates from sample subject
src_full = mne.read_source_spaces(geompath+"sample_cortex_spacing2_cerebellum_sparse-src.fif")


# load cerebellum geometry
cerebellum_geo = np.load(geompath+'cerebellum_geo', allow_pickle=True)

#%%

corrsuh_brain_opm_102 = np.load(savepath+'corrsuh_brain_opm_102.npy')
corrsph_opm_102 = np.load(savepath+'corrsph_opm_102.npy')
corrspheroid_opm_102 = np.load(savepath+'corrspheroid_opm_102.npy')

corrsuh_brain_squid_102 = np.load(savepath+'corrsuh_brain_squid_102.npy')
corrsph_squid_102 = np.load(savepath+'corrsph_squid_102.npy')
corrspheroid_squid_102 = np.load(savepath+'corrspheroid_squid_102.npy')


corrsuh_brain_opm3_102 = np.load(savepath+'corrsuh_brain_opm3_102.npy')
corrsph_opm3_102 = np.load(savepath+'corrsph_opm3_102.npy')
corrspheroid_opm3_102 = np.load(savepath+'corrspheroid_opm3_102.npy')

#%% Correlation plots (for each sensor)

# Choose whether to plot cortex, cerebellum or cortex + cerebellum
source_space = 'cortex'

if source_space == "full":
    idx = slice(None)
elif source_space == "cortex":
    idx = slice(0, src_full[0]["nuse"])
elif source_space == "cerebellum":
    idx = slice(src_full[0]["nuse"], None)

# OPM 102
plt.figure()
# start basis functions from index 1 not 0
plt.semilogx(np.arange(1, corrsuh_brain_opm_102.shape[1] + 1), np.mean(corrsuh_brain_opm_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_opm_102.shape[1] + 1), np.mean(corrsph_opm_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_opm_102.shape[1] + 1), np.mean(corrspheroid_opm_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("OPM 102")
plt.legend()
plt.savefig(figpath +'corr_opm_102_cortex.png')

# SQUID 102
plt.figure()
plt.semilogx(np.arange(1, corrsuh_brain_squid_102.shape[1] + 1), np.mean(corrsuh_brain_squid_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_squid_102.shape[1] + 1), np.mean(corrsph_squid_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_squid_102.shape[1] + 1), np.mean(corrspheroid_squid_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("SQUID 102")
plt.legend()
plt.savefig(figpath +'corr_squid_102_cortex.png')


# OPM3 102
plt.figure()
plt.semilogx(np.arange(1, corrsuh_brain_opm3_102.shape[1] + 1), np.mean(corrsuh_brain_opm3_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_opm3_102.shape[1] + 1), np.mean(corrsph_opm3_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_opm3_102.shape[1] + 1), np.mean(corrspheroid_opm3_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("OPM3 102")
plt.legend()
plt.savefig(figpath +'corr_opm3_102_cortex.png')

#%% Correlation plots (for each sensor)

# Choose whether to plot cortex, cerebellum or cortex + cerebellum
source_space = 'cerebellum'

if source_space == "full":
    idx = slice(None)
elif source_space == "cortex":
    idx = slice(0, src_full[0]["nuse"])
elif source_space == "cerebellum":
    idx = slice(src_full[0]["nuse"], None)

# OPM 102
plt.figure()
# start basis functions from index 1 not 0
plt.semilogx(np.arange(1, corrsuh_brain_opm_102.shape[1] + 1), np.mean(corrsuh_brain_opm_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_opm_102.shape[1] + 1), np.mean(corrsph_opm_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_opm_102.shape[1] + 1), np.mean(corrspheroid_opm_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("OPM 102")
plt.legend()
plt.savefig(figpath +'corr_opm_102_cerebellum.png')


# SQUID 102
plt.figure()
plt.semilogx(np.arange(1, corrsuh_brain_squid_102.shape[1] + 1), np.mean(corrsuh_brain_squid_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_squid_102.shape[1] + 1), np.mean(corrsph_squid_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_squid_102.shape[1] + 1), np.mean(corrspheroid_squid_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("SQUID 102")
plt.legend()
plt.savefig(figpath +'corr_squid_102_cerebellum.png')


# OPM3 102
plt.figure()
plt.semilogx(np.arange(1, corrsuh_brain_opm3_102.shape[1] + 1), np.mean(corrsuh_brain_opm3_102[idx],axis=0), label='Brain SUH')
plt.semilogx(np.arange(1, corrsph_opm3_102.shape[1] + 1), np.mean(corrsph_opm3_102[idx],axis=0), label='SPH')
plt.semilogx(np.arange(1, corrspheroid_opm3_102.shape[1] + 1), np.mean(corrspheroid_opm3_102[idx],axis=0), label='Spheroid')
plt.xlabel("Number of basis functions")
plt.ylabel("Mean correlation with leadfield")
plt.title("OPM3 102")
plt.legend()
plt.savefig(figpath +'corr_opm3_102_cerebellum.png')





#%% How many components needed to obtain certain correlation with leadfield

corr_limit = 0.95

corr = corrsuh_brain_opm_102
N95_suh_brain_opm_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_suh_brain_opm_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_suh_brain_opm_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrsph_opm_102
N95_sph_opm_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_sph_opm_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_sph_opm_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrspheroid_opm_102
N95_spheroid_opm_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_spheroid_opm_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_spheroid_opm_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrsuh_brain_squid_102
N95_suh_brain_squid_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_suh_brain_squid_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_suh_brain_squid_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrsph_squid_102
N95_sph_squid_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_sph_squid_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_sph_squid_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrspheroid_squid_102
N95_spheroid_squid_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_spheroid_squid_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_spheroid_squid_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         

corr = corrsuh_brain_opm3_102
N95_suh_brain_opm3_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_suh_brain_opm3_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_suh_brain_opm3_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrsph_opm3_102
N95_sph_opm3_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_sph_opm3_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_sph_opm3_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved
         
corr = corrspheroid_opm3_102
N95_spheroid_opm3_102 = np.full(corr.shape[0], np.nan)

for i, row in enumerate(corr):
    idx = np.where(row >= corr_limit)[0]

    if len(idx) > 0:
        N95_spheroid_opm3_102[i] = idx[0] + 1 # fist component number is 1
    else:
        N95_spheroid_opm3_102[i] = corr.shape[1] # show maximal number of components if correaltion over corr_limit cannot be achieved

#%%
plt.figure()
plt.hist(N95_sph_opm_102[:src_full[0]['nuse']]-N95_suh_brain_opm_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("OPM_102_cortex_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'OPM_102_cortex_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_opm_102[:src_full[0]['nuse']]-N95_suh_brain_opm_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("OPM_102_cortex_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'OPM_102_cortex_N95_spheroid-N95_suh.png')


plt.figure()
plt.hist(N95_sph_opm_102[src_full[0]['nuse']:]-N95_suh_brain_opm_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("OPM_102_cereb_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'OPM_102_cereb_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_opm_102[src_full[0]['nuse']:]-N95_suh_brain_opm_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("OPM_102_cereb_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'OPM_102_cereb_N95_spheroid-N95_suh.png')

#%%
plt.figure()
plt.hist(N95_sph_squid_102[:src_full[0]['nuse']]-N95_suh_brain_squid_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("squid_102_cortex_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'squid_102_cortex_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_squid_102[:src_full[0]['nuse']]-N95_suh_brain_squid_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("squid_102_cortex_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'squid_102_cortex_N95_spheroid-N95_suh.png')


plt.figure()
plt.hist(N95_sph_squid_102[src_full[0]['nuse']:]-N95_suh_brain_squid_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("squid_102_cereb_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'squid_102_cereb_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_squid_102[src_full[0]['nuse']:]-N95_suh_brain_squid_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("squid_102_cereb_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'squid_102_cereb_N95_spheroid-N95_suh.png')

#%%
plt.figure()
plt.hist(N95_sph_opm3_102[:src_full[0]['nuse']]-N95_suh_brain_opm3_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("opm3_102_cortex_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'opm3_102_cortex_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_opm3_102[:src_full[0]['nuse']]-N95_suh_brain_opm3_102[:src_full[0]['nuse']],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("opm3_102_cortex_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'opm3_102_cortex_N95_spheroid-N95_suh.png')


plt.figure()
plt.hist(N95_sph_opm3_102[src_full[0]['nuse']:]-N95_suh_brain_opm3_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("opm3_102_cereb_N95_sph-N95_suh")
plt.legend()
plt.savefig(figpath +'opm3_102_cereb_N95_sph-N95_suh.png')

plt.figure()
plt.hist(N95_spheroid_opm3_102[src_full[0]['nuse']:]-N95_suh_brain_opm3_102[src_full[0]['nuse']:],50)
plt.xlabel("N95 difference")
plt.ylabel("Count")
plt.title("opm3_102_cereb_N95_spheroid-N95_suh")
plt.legend()
plt.savefig(figpath +'opm3_102_cereb_N95_spheroid-N95_suh.png')

#%%
from ceremegbellum.cmb import (
    visualization as cmb_viz,
)
pv.OFF_SCREEN = False
pv.global_theme.notebook = False

# Choose wether to plot cortex, cerebellum or cortex + cerebellum
# source_space = "cortex"
# source_space = "cerebellum"
source_space = "full" 
#%%


methods = [
    ("Brain SUH", corrsuh_brain_opm3_102),
    ("SPH", corrsph_opm3_102),
    ("Spheroid", corrspheroid_opm3_102),
]


# Interpolation
   
# 1. Cortex
data_cortex2 = N95_spheroid_opm3_102[:src_full[0]['nuse']]-N95_suh_brain_opm3_102[:src_full[0]['nuse']]
data_cortex2 = cmb_viz.morph_cortex_data(
    cort_data=data_cortex2, fwd_cortex_src=src_full[0], smooth='nearest'
)

# 2. Cerebellum
data_cerb2 = N95_spheroid_opm3_102[src_full[0]['nuse']:]-N95_suh_brain_opm3_102[src_full[0]['nuse']:]
data_cerb2 = cmb_viz.morph_cerebellum_data(
    data=data_cerb2,
    fwd_cerebellum_src=src_full[1],
    cerebellum_geo=cerebellum_geo,
    subsampling='sparse',
    smoothing_steps=0,
)

# if source_space == "full":
#     plotter = cmb_viz.plot_normal(
#         src_cerebellum=src_full[1],
#         cerebellum_data=data_cerb2, # plot data on cerebellum 
#         src_cortex=src_full[0],
#         cortex_data=data_cortex2, # plot data on cortex
#         clim=(0,100),  # determine automatically
#         cmap="plasma",
#         # offscreen=True,
#         # screenshot_fname = f"{title}_corr_topology",
#     )

cmap = 'bwr'
clim=(-20,20)

plotter = pv.Plotter(window_size=[1200, 1200], off_screen=False)
# Ignoring warning because my pyright is confused.
plotter.set_background(color="white")  # pyright: ignore[reportCallIssue]


cerebellum_mesh = cmb_viz._make_pyvista_mesh(src_full[1], data_cerb2)
plotter.add_mesh(
    cerebellum_mesh,
    scalars="scalars",
    cmap=cmap,
    scalar_bar_args={"color": "black"},
    clim=clim,
)



cortex_mesh = cmb_viz._make_pyvista_mesh(src_full[0], data_cortex2)
plotter.add_mesh(cortex_mesh, scalars="scalars", cmap=cmap, clim=clim)

plotter.camera.position = (-1, 0, 0)
plotter.camera.up = (0, 0, 1)
plotter.camera.focal_point = cerebellum_mesh.center
plotter.reset_camera()  # pyright: ignore[reportCallIssue]




# if screenshot_fname is not None:
#     plotter.screenshot(screenshot_fname)
#     logger.info(f"Saved normal view to {screenshot_fname}")

plotter.show()

