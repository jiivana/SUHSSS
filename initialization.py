"""
Created on Thu May 28 13:04:40 2026

@author: kylmao1

This file uses full source space with cortex and cerebellum. It defines sensor locations and leadfields with help of https://github.com/jiivana/SpatialJitter/blob/main/BEM_simulation_inpieces.py
and creates relevant meshes and variables for the analysis using MNE-sample dataset.
===================================================================================================================================

"""
import os
import os.path as op
import numpy as np
import pyvista as pv
import mne
import pickle
from pyvistaqt import BackgroundPlotter
import trimesh
import nibabel as nib
os.chdir("/Volumes/project2/quneuro/suh/analysis/manuscript_results/")
from ceremegbellum.cmb import get_cerebellum_data, setup_full_source_space, CMB_DATA_DIR


#%%
savepath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/results/'
figpath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/figures/'
geompath = '/Volumes/project2/quneuro/suh/analysis/manuscript_scripts/geometry/'


# %% Sample data
# Set paths to sample data
data_path = mne.datasets.sample.data_path()
# Set up the main variables for MNE
subject = 'sample'
subjects_dir = op.join(data_path, 'subjects')
sample_dir = op.join(data_path, 'MEG', 'sample')
raw_fname = op.join(sample_dir, 'sample_audvis_raw.fif')
trans = op.join(sample_dir, 'sample_audvis_raw-trans.fif')
opmdist = 6e-3 # OPM distance to head
info = mne.io.read_info(raw_fname)
trans_dev_head = info['dev_head_t']['trans'] #dev-to-head transformation, same regardless of sensor type

#%% Cortical source space from sample data
fwd_fname = data_path / "MEG" / subject / "sample_audvis-meg-eeg-oct-6-fwd.fif"
fwd = mne.read_forward_solution(fwd_fname)
src = fwd["src"]

# visualize sourcespace
mne.viz.plot_alignment(
    info=fwd["info"],
    trans=trans,
    subject="sample",
    subjects_dir=subjects_dir,
    src=src,
    surfaces="white",
    coord_frame="head",
)

#%% full source space with cerebellum
get_cerebellum_data()
# Cerebellar specific
cb_data = pickle.load(open(op.join(CMB_DATA_DIR, 'data', 'cerebellum_geo'), 'rb'))
# spacing = 'oct6' # spacing for cortex
spacing = 2 # spacing for cortex

cerebellum_subsampling = 'sparse' # spacing for cerebellum
# Setup source space
src_whole = setup_full_source_space(subject, subjects_dir, cerb_subsampling=cerebellum_subsampling,
                                    plot_cerebellum=True, spacing=spacing)
das
#%% Visualize full sourcespace
mne.viz.plot_alignment(
    info=None,
    trans=None,
    subject=subject,
    subjects_dir=subjects_dir,
    src=src_whole,
    surfaces="white",
    coord_frame="mri",
)


#%% Get the brain surface
conductivity = (0.3)
mindist = 3.0
model = mne.make_bem_model(subject=subject, ico=4, conductivity=conductivity, subjects_dir=subjects_dir)





#%% Create a BEM model for forward solution
model_3 = mne.make_bem_model(subject=subject, ico=4, conductivity=(0.3, 0.006, 0.3), subjects_dir=subjects_dir)
bem = mne.make_bem_solution(model_3)

#%% Get the brain, head and cortical surfaces (in head coordinate system)
brain_surf = model[0].copy()
trans_matrix = mne.read_trans(trans)
brain_surf['rr'] = mne.transforms.apply_trans(np.linalg.inv(trans_matrix['trans']), brain_surf['rr'])
mesh_brain = trimesh.Trimesh(vertices=brain_surf['rr'], faces=brain_surf['tris'])
brain_surf = pv.make_tri_mesh(brain_surf['rr'], brain_surf['tris'])

head_surf = model_3[0].copy()
head_surf['rr'] = mne.transforms.apply_trans(np.linalg.inv(trans_matrix['trans']),head_surf['rr'])
mesh_head = trimesh.Trimesh(vertices=head_surf['rr'], faces=head_surf['tris'])
head_surf = pv.make_tri_mesh(head_surf['rr'], head_surf['tris'])

#%% Initialize fsaverage brain mesh
tempbrain_surf = mne.read_bem_surfaces("fsaverage-inner_skull-bem.fif")
tempbrain_surf = tempbrain_surf[0]
# transform to head coordinate system
trans_matrix = mne.read_trans("fsaverage-trans.fif")
tempbrain_surf['rr'] = mne.transforms.apply_trans(np.linalg.inv(trans_matrix['trans']), tempbrain_surf['rr'])
mesh_tempbrain = trimesh.Trimesh(vertices=tempbrain_surf['rr'], faces=tempbrain_surf['tris'])


#%% OPM (102)
info_opm_102 = mne.io.read_info('info_opm_102-info.fif')
info_to_plot_opm = mne.pick_info(info_opm_102, mne.pick_types(info_opm_102, meg='mag'))
# Sensor locations
sensor_locs_dev = np.array([ch["loc"][:3] for ch in info_to_plot_opm["chs"]]) 
trans_dev_head_opm = info_to_plot_opm['dev_head_t']['trans']
sensor_locs_opm = mne.transforms.apply_trans(trans_dev_head_opm, sensor_locs_dev)
# Sensor normals
ori_opm = np.array([ch['loc'][9:12] for ch in info_to_plot_opm['chs']])
ori_opm = (trans_dev_head_opm[0:3,0:3]@ori_opm.T).T # no traslation needed as only orientation matters

t1ori_opm = np.array([ch['loc'][3:6] for ch in info_to_plot_opm['chs']])
t1ori_opm = (trans_dev_head_opm[0:3,0:3]@t1ori_opm.T).T

t2ori_opm = np.array([ch['loc'][6:9] for ch in info_to_plot_opm['chs']])
t2ori_opm = (trans_dev_head_opm[0:3,0:3]@t2ori_opm.T).T

# Set the OPM distances to the head to approximately opmdist
dist_opm = np.zeros(sensor_locs_opm.shape[0])
for i in range(sensor_locs_opm.shape[0]):
    dists = np.linalg.norm(sensor_locs_opm[i] - head_surf.points,axis=1)
    dist_opm[i] = np.min(dists)


for i in range(sensor_locs_opm.shape[0]):
    distdiff = dist_opm[i] - opmdist
    sensor_locs_opm[i] -= distdiff*ori_opm[i]


#%% SQUID (102)
info_squid_102 = mne.io.read_info('info_squid_102-info.fif')
info_to_plot_squid = mne.pick_info(info_squid_102, mne.pick_types(info_squid_102, meg="mag"))
# sensor locations
sensor_locs_dev = np.array([ch["loc"][:3] for ch in info_to_plot_squid["chs"]])
trans_dev_head_squid = info_to_plot_squid["dev_head_t"]["trans"]
sensor_locs_squid = mne.transforms.apply_trans(trans_dev_head_squid, sensor_locs_dev)

# sensor normals
ori_squid = np.array([ch["loc"][9:12] for ch in info_to_plot_squid["chs"]])
ori_squid = (trans_dev_head_squid[0:3, 0:3] @ ori_squid.T).T

t1ori_squid = np.array([ch["loc"][3:6] for ch in info_to_plot_squid["chs"]])
t1ori_squid = (trans_dev_head_squid[0:3, 0:3] @ t1ori_squid.T).T

t2ori_squid = np.array([ch["loc"][6:9] for ch in info_to_plot_squid["chs"]])
t2ori_squid = (trans_dev_head_squid[0:3, 0:3] @ t2ori_squid.T).T

#%% Create MNE info structure for 102-ch OPM array

ch_names = [f"MEG{n:03}" for n in range(0,sensor_locs_opm.shape[0])]
ch_types = ["mag"] * sensor_locs_opm.shape[0]
info_opm = mne.create_info(ch_names, ch_types=ch_types, sfreq=1000)

info_opm["dev_head_t"] = mne.transforms.Transform("meg", "head", trans_dev_head_opm) # modified from original code

trans_head_dev = np.linalg.inv(trans_dev_head)

sensor_locs_opm_dev = mne.transforms.apply_trans(trans_head_dev,sensor_locs_opm)
ori_opm_dev = (trans_head_dev[0:3,0:3]@ori_opm.T).T
t1ori_opm_dev = (trans_head_dev[0:3,0:3]@t1ori_opm.T).T
t2ori_opm_dev = (trans_head_dev[0:3,0:3]@t2ori_opm.T).T

for i in range(sensor_locs_opm.shape[0]):
    
    info_opm['chs'][i]['loc'][0:3] = sensor_locs_opm_dev[i]
    info_opm['chs'][i]['loc'][3:6] = t1ori_opm_dev[i]
    info_opm['chs'][i]['loc'][6:9] = t2ori_opm_dev[i]
    info_opm['chs'][i]['loc'][9:12] = ori_opm_dev[i]
    
    
    info_opm['chs'][i]['unit_mul'] = 0
    info_opm['chs'][i]['range'] = 0.00030517578125
    info_opm['chs'][i]['cal'] = 4.1400001482561066e-11
    info_opm['chs'][i]['kind'] = 1
    info_opm['chs'][i]['coil_type'] = 2000
    info_opm['chs'][i]['unit'] = 112
    info_opm['chs'][i]['coord_frame'] = 1


#%% Create MNE info structure for 306-ch TriOPM array

ch_names = [f"MEG{n:03}" for n in range(0,3*sensor_locs_opm.shape[0])]
ch_types = ["mag"] * 3*sensor_locs_opm.shape[0]
info_opm3 = mne.create_info(ch_names, ch_types=ch_types, sfreq=1000)

info_opm3["dev_head_t"] = mne.transforms.Transform("meg", "head", trans_dev_head_opm) # modified from original code

trans_head_dev = np.linalg.inv(trans_dev_head)

sensor_locs_opm_dev = mne.transforms.apply_trans(trans_head_dev,sensor_locs_opm)
ori_opm_dev = (trans_head_dev[0:3,0:3]@ori_opm.T).T
t1ori_opm_dev = (trans_head_dev[0:3,0:3]@t1ori_opm.T).T
t2ori_opm_dev = (trans_head_dev[0:3,0:3]@t2ori_opm.T).T

for i in range(sensor_locs_opm.shape[0]):
    
    info_opm3['chs'][i]['loc'][0:3] = sensor_locs_opm_dev[i]
    info_opm3['chs'][i]['loc'][3:6] = t1ori_opm_dev[i]
    info_opm3['chs'][i]['loc'][6:9] = t2ori_opm_dev[i]
    info_opm3['chs'][i]['loc'][9:12] = ori_opm_dev[i]
    
    
    info_opm3['chs'][i]['unit_mul'] = 0
    info_opm3['chs'][i]['range'] = 0.00030517578125
    info_opm3['chs'][i]['cal'] = 4.1400001482561066e-11
    info_opm3['chs'][i]['kind'] = 1
    info_opm3['chs'][i]['coil_type'] = 2000
    info_opm3['chs'][i]['unit'] = 112
    info_opm3['chs'][i]['coord_frame'] = 1
    
    
idx = 0
for i in range(sensor_locs_opm.shape[0],2*sensor_locs_opm.shape[0]):
    
    info_opm3['chs'][i]['loc'][0:3] = sensor_locs_opm_dev[idx]
    info_opm3['chs'][i]['loc'][3:6] = t2ori_opm_dev[idx]
    info_opm3['chs'][i]['loc'][6:9] = ori_opm_dev[idx]
    info_opm3['chs'][i]['loc'][9:12] = t1ori_opm_dev[idx]
    
    
    info_opm3['chs'][i]['unit_mul'] = 0
    info_opm3['chs'][i]['range'] = 0.00030517578125
    info_opm3['chs'][i]['cal'] = 4.1400001482561066e-11
    info_opm3['chs'][i]['kind'] = 1
    info_opm3['chs'][i]['coil_type'] = 2000
    info_opm3['chs'][i]['unit'] = 112
    info_opm3['chs'][i]['coord_frame'] = 1
    idx+= 1
    
idx = 0
for i in range(2*sensor_locs_opm.shape[0],3*sensor_locs_opm.shape[0]):
    
    info_opm3['chs'][i]['loc'][0:3] = sensor_locs_opm_dev[idx]
    info_opm3['chs'][i]['loc'][3:6] = ori_opm_dev[idx]
    info_opm3['chs'][i]['loc'][6:9] = t1ori_opm_dev[idx]
    info_opm3['chs'][i]['loc'][9:12] = t2ori_opm_dev[idx]
    
    
    info_opm3['chs'][i]['unit_mul'] = 0
    info_opm3['chs'][i]['range'] = 0.00030517578125
    info_opm3['chs'][i]['cal'] = 4.1400001482561066e-11
    info_opm3['chs'][i]['kind'] = 1
    info_opm3['chs'][i]['coil_type'] = 2000
    info_opm3['chs'][i]['unit'] = 112
    info_opm3['chs'][i]['coord_frame'] = 1
    idx+= 1 
     
#%% Create MNE info structure for SQUID sensor array

ch_names = [f"MEG{n:03}" for n in range(0,sensor_locs_squid.shape[0])]
ch_types = ["mag"] * sensor_locs_squid.shape[0]
info_squid = mne.create_info(ch_names, ch_types=ch_types, sfreq=1000)

info_squid["dev_head_t"] = mne.transforms.Transform("meg", "head", trans_dev_head_opm) # modified from original code

trans_head_dev = np.linalg.inv(trans_dev_head)

sensor_locs_squid_dev = mne.transforms.apply_trans(trans_head_dev,sensor_locs_squid)
ori_squid_dev = (trans_head_dev[0:3,0:3]@ori_squid.T).T
t1ori_squid_dev = (trans_head_dev[0:3,0:3]@t1ori_squid.T).T
t2ori_squid_dev = (trans_head_dev[0:3,0:3]@t2ori_squid.T).T

for i in range(sensor_locs_squid.shape[0]):
    
    info_squid['chs'][i]['loc'][0:3] = sensor_locs_squid_dev[i]
    info_squid['chs'][i]['loc'][3:6] = t1ori_squid_dev[i]
    info_squid['chs'][i]['loc'][6:9] = t2ori_squid_dev[i]
    info_squid['chs'][i]['loc'][9:12] = ori_squid_dev[i]
    
    
    info_squid['chs'][i]['unit_mul'] = 0
    info_squid['chs'][i]['range'] = 0.00030517578125
    info_squid['chs'][i]['cal'] = 4.1400001482561066e-11
    info_squid['chs'][i]['kind'] = 1
    info_squid['chs'][i]['coil_type'] = 3024
    info_squid['chs'][i]['unit'] = 112
    info_squid['chs'][i]['coord_frame'] = 1
    
#%% Compute forward models for the sensor arrays using single-layer BEM-model

fwd_squid_102 = mne.make_forward_solution(info_squid, trans, src_whole, bem=bem, mindist=mindist, eeg=False, n_jobs=1)    # change to src if only cortex source space leadfield needed
# Cortically constrained
fwd_squid_102 = mne.convert_forward_solution(fwd_squid_102, surf_ori=True, force_fixed=True, copy=True)

fwd_opm_102 = mne.make_forward_solution(info_opm, trans, src_whole, bem=bem, mindist=mindist, eeg=False, n_jobs=1)
fwd_opm_102 = mne.convert_forward_solution(fwd_opm_102, surf_ori=True, force_fixed=True, copy=True)

fwd_opm3_102 = mne.make_forward_solution(info_opm3, trans, src_whole, bem=bem, mindist=mindist, eeg=False, n_jobs=1)
fwd_opm3_102 = mne.convert_forward_solution(fwd_opm3_102, surf_ori=True, force_fixed=True, copy=True)

#%% Leadfield matrices
ch_inds = mne.channel_indices_by_type(fwd_opm_102['info'])
fwd_opm = fwd_opm_102['sol']['data'][ch_inds['mag'],:]

ch_inds = mne.channel_indices_by_type(fwd_squid_102['info'])
fwd_squid = fwd_squid_102['sol']['data'][ch_inds['mag'], :]

ch_inds = mne.channel_indices_by_type(fwd_opm3_102['info'])
fwd_opm3 = fwd_opm3_102['sol']['data'][ch_inds['mag'],:]

#%% Source space and used source vertices in head coordinates
src_whole_head = fwd_opm_102['src'] # could be any other forward operator
lh_rh = src_whole_head[0] # lh + rh of cortex
cer = src_whole_head[1] # cerebellum

vertices = np.vstack([lh_rh['rr'], cer['rr']])
triangles = np.vstack([lh_rh['tris'], cer['tris'] + len(lh_rh['rr'])])
mesh_sources = trimesh.Trimesh(vertices=vertices, faces=triangles)

# vertices that contain source (not used)
source_vertex_idx = np.concatenate([lh_rh['vertno'], cer['vertno'] + len(lh_rh['rr'])])

#%% Define origin of sphere in head coordinates
info = mne.io.read_info(raw_fname)
_, origin_head, _ = mne.bem.fit_sphere_to_headshape(info, dig_kinds="auto", units="m")

#%% save files
# meshes
np.save(geompath + 'mesh_brain.npy', mesh_brain)
np.save(geompath + 'mesh_head.npy', mesh_head)
np.save(geompath + 'mesh_sources.npy', mesh_sources)
np.save(geompath + 'mesh_tempbrain.npy', mesh_tempbrain)

# sensor locations p
np.save(geompath + "p_opm_102.npy", sensor_locs_opm)
np.save(geompath + "p_squid_102.npy", sensor_locs_squid)
np.save(geompath + "p_opm3_102.npy", np.concatenate((sensor_locs_opm, sensor_locs_opm, sensor_locs_opm), axis=0))

# sensor normals n
np.save(geompath + "n_opm_102.npy", ori_opm)
np.save(geompath + "n_squid_102.npy", ori_squid)
np.save(geompath + "n_opm3_102.npy", np.concatenate((ori_opm, t1ori_opm, t2ori_opm), axis=0))

# leadfields
np.save(geompath + "leadfield_opm_102_full_three_layer_bem.npy", fwd_opm)
np.save(geompath + "leadfield_squid_102_full_three_layer_bem.npy", fwd_squid)
np.save(geompath + "leadfield_opm3_102_full_three_layer_bem.npy", fwd_opm3)

# source locations and normals
np.save(geompath + "source_rr_full.npy", fwd_opm_102["source_rr"])
np.save(geompath + "source_nn_full.npy", fwd_opm_102["source_nn"])

# origin of sphere
np.save(geompath + "center_sphere", origin_head)

# save reduced sourcespace in head coordinates system
mne.write_source_spaces(geompath + "sample_cortex_spacing2_cerebellum_sparse-src.fif", src_whole_head, overwrite=True)
