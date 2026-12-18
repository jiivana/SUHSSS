#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 14:13:23 2026

@author: kylmao1

This file contains functions for constructing, fitting, and visualizing different SSS basis representations.

===========================================================================================================

"""
import numpy as np
import pyvista as pv

from pyvistaqt import BackgroundPlotter
import trimesh
from mne.morph import _hemi_morph
from bfieldtools.sphtools import basis_fields as sphfield
from bfieldtools.mesh_conductor import MeshConductor, StreamFunction
from bfieldtools.mesh_calculus import gradient
import matlab
import matlab.engine
from scipy.optimize import fmin_cobyla #constrained optimization by linear approximation




def compute_suh_basis(mesh, p, n, N_suh=300):
    """
    Computes sensor response matrix for SUH basis components. 
    Assumes that sensors are point-like
    
    Parameters
    ----------
   mesh : trimesh.Trimesh
       Surface mesh used to construct the SUH basis.

   p : array, n_sensors x 3
       Sensor locations.

   n : array, n_sensors x 3
       Sensor normals.

   N_suh : int
       Number of SUH basis functions.

   Returns
   -------
   B_sens : array, n_sensors x N_suh
       Sensor response matrix for the SUH basis projected
       onto the sensor orientations.
   """
    
    conductor = MeshConductor(mesh_obj=mesh, basis_name="suh", N_suh=N_suh)
    # project vector field to sensor normal
    B_sens = np.einsum("ijk,ij->ik", conductor.B_coupling(p), n)

    return B_sens

def compute_sph_basis(center, p, n, l=15, min_dist=0.002):
    """
    Computes sensor response matrix for spherical harmonic basis functions.
    Assumes that sensors are point like. Radius of sphere defined as shortest distance
    to sensors from chosen center/origo
    

    Parameters
    ----------
    center : array, 1x3 or 3x
        Sphere center. Sensor positions are shifted relative to this point.

    p : array, n_sensorsx3
        Sensor locations.

    n : array, n_sensorsx3
        Sensor normal vectors.

    l : int
        Maximum spherical harmonic degree.

    min_dist : float
        Distance subtracted from the closest sensor radius.

    Returns
    -------
    Bca : array
        Internal spherical harmonic basis responses at sensors.

    Bcb : array
        External spherical harmonic basis responses at sensors.

    """
    p_centered = p - center

    R = np.min(np.linalg.norm(p_centered, axis=1)) - min_dist   # min_dist was originally 2cm

    Bca, Bcb = sphfield(p_centered, l, normalization="energy", R=R)

    Bca = np.einsum("ijk,ij->ik", Bca, n)
    Bcb = np.einsum("ijk,ij->ik", Bcb, n)

    return Bca, Bcb

def compute_msph_basis(centers, p, n, l=15, min_dist=0.002, threshold=0.005, n_modes=80):
    """
    Computes sensor response matrix for multi-sphere spherical harmonic basis functions. Two spherical-harmonic
    expansions are computed using the sphere centers given in ``centers`` and combined using SVD.
    Assumes that sensors are point like. Radius of sphere defined as shortest distance
    to sensors from chosen center/origo
    

    Parameters
    ----------
    centers : array, 2x3
        Sphere center. Sensor positions are shifted relative to
        each center before computing the spherical harmonic basis.

    p : array, n_sensorsx3
        Sensor locations.

    n : array, n_sensorsx3
        Sensor normal vectors.

    l : int
        Maximum spherical harmonic degree.

    min_dist : float
        Distance subtracted from the closest sensor radius.
        
    threshold : float
        Relative singular value threshold for keeping SVD components.

    n_modes : int
        Number of internal basis functions kept from each sphere
        before combining them.

    Returns
    -------
    Bca : array
        Internal multi-origin spherical harmonic basis responses at sensors.
        
    """
    # Normalized internal basis for first sphere center around first center
    Bca1, _ = compute_sph_basis(center=centers[0, :], p=p, n=n, l=l, min_dist=min_dist)
    for j in range(Bca1.shape[1]):
        Bca1[:, j] = Bca1[:, j] / np.linalg.norm(Bca1[:, j])
        
    # Normalized internal basis for second sphere center around second center
    Bca2, _ = compute_sph_basis(center=centers[1, :], p=p, n=n, l=l, min_dist=min_dist)
    for j in range(Bca2.shape[1]):
        Bca2[:, j] = Bca2[:, j] / np.linalg.norm(Bca2[:, j])

    # keep first n_modes
    Bca1 = Bca1[:, :n_modes]
    Bca2 = Bca2[:, :n_modes]

    # combine and orthogonalize with SVD
    # SVD
    U, sigma, _ = np.linalg.svd(np.hstack([Bca1, Bca2]), full_matrices=False)
    # Keep left singluar vectors over threshold value 
    # mask = (sigma / sigma[0]) >= threshold
    # Bca12 = U[:, mask]
    Bca12 = U

    return Bca12


def compute_spheroidal_basis(center, p, n, l, min_dist, matlab_dir="/u/15/kylmao1/unix/QuNeuro/Scripts/SSS/MATLAB"):
    """
    Compute sensor response matrix for spheroidal harmonic basis functions.
    Assumes that sensors are point like. Major-axis, minor-axis and origo defined...
    

    Parameters
    ----------
    center : array, 1x3 or 3x
        Sphere center. Sensor positions are shifted relative to this point.

    p : array, n_sensorsx3
        Sensor locations.

    n : array, n_sensorsx3
        Sensor normal vectors.

    l : int
        Maximum spherical harmonic degree.

    min_dist : float
        Distance subtracted from the closest sensor.
    
    matlab_dir

    Returns
    -------
    Bca : array
        Internal spherical harmonic basis responses at sensors.

    Bcb : array
        External spherical harmonic basis responses at sensors.
        
    major : float
        Semi-major axis of spheroid
    minor : float
        Semi-minor axis of spheroid

    """
    
    # compute origin semi-major and semi-minor axis of prolate spheroidal
    major, minor = find_spheroidal_axes(center, p, min_dist)
    p_centered = p - center
    
    # Convert ndarrays to matlab format
    v_mat = matlab.double(p_centered.tolist())
    n_mat = matlab.double(n.tolist())
    a_mat = float(major)
    b_mat = float(minor)
    L_mat = float(l)
     
    # start matlab
    eng = matlab.engine.start_matlab()
    eng.addpath(matlab_dir, nargout=0) # path to matlab folder
     
    # Internal basis
    Bca_mat = eng.spm_ipharm(v_mat, n_mat, a_mat, b_mat, L_mat)
     
    # External basis
    Bcb_mat = eng.spm_epharm(v_mat, n_mat, a_mat, b_mat, L_mat)
     
    Bca = np.asarray(Bca_mat, dtype=float)
    Bcb = np.asarray(Bcb_mat, dtype=float)
    Bca = np.array(Bca)
    Bcb = np.array(Bcb)

    eng.quit()
     
    return Bca, Bcb, major, minor
    
    
def find_spheroidal_axes(origin, points, min_dist):
    """
    Approximate prolate spheroid parameters fitting largest possible spheroid that doesn't include sensors.

    Parameters
    ----------
    origin: 1 x 3 or (3,)
        
    points : N x 3
        Points in head coordinates. Defines semi-major and semi-minor
    
    min_dist : float
        Distance subtracted from the closest sensor radius.

    Returns
    -------
    semi_major : float
    semi_minor : float
    """
 
    p = points - origin
    
    # find semi-major and semi-minor using cobula optimization
    def cost(x):
        a, b = x
        return -(4/3 * np.pi * a * b**2) # minus as cobyla minimizes and I want to maximize
    
    def consts(x):
        a, b = x
        c1 = a # means a>0
        c2 = b # meas b>0
        c3 = a-b # a>b to be prolate spheroidal
        
        # all sensors need to be outside spheroid
        c4 = (p[:, 0]**2 + p[:, 2]**2)/b**2 + p[:, 1]**2/a**2 - 1
        
        return np.concatenate((np.array([c1, c2, c3]), c4))
        
    # initial guess
    '''a0 = np.max(np.abs(p[:,1])) - min_dist
    b0 = np.max(np.sqrt(p[:, 0]**2 + p[:, 2]**2)) - min_dist'''
    
    a0 = np.min(np.linalg.norm(p, axis=1)) - min_dist
    b0 = 0.5*a0
    
    
    x0 = np.array([a0, b0])
    
    semi_major, semi_minor = fmin_cobyla(cost, x0, consts, rhobeg=1e-2, rhoend=1e-4)
    
    # make sure spheroid is not too close to the sensors
    semi_major -= min_dist
    semi_minor -= min_dist

    return semi_major, semi_minor


def plot_curdipole(sourcepos_idx, mesh, source_rr, source_nn):
    '''
    Plots postion of current dipole on given mesh.
    
    Parameters
    ----------
    sourcepos_idx : int
        Index of sourcepostion on 
    mesh : trimesh.Trimesh or pyvista.PolyData
        Surface mesh where the dipole is displayed
        
    source_rr : ndarray
        Source position
        
    source_nn : ndarray
        source orientation vectors
        
    Returns
    -------
    plotter : pyvistaqt.BackgroundPlotter
        Plotter containing the cortical mesh
        and the selected current dipole visualized as an arrow.
        

    '''
    if isinstance(mesh, trimesh.Trimesh): 
        mesh = pv.make_tri_mesh(mesh.vertices, mesh.faces)
    
    plotter = BackgroundPlotter()
    plotter.add_mesh(mesh, color='light_gray', smooth_shading=True, opacity=1.0)
    
    dipole_pos = source_rr[sourcepos_idx]
    dipole_ori = source_nn[sourcepos_idx]
    plotter.add_arrows(dipole_pos[None, :], dipole_ori[None, :], mag=0.03, color="red")

    return plotter

    
    


def B_dipole(fp, dpos, dmom):
    '''
    Calculates magnetic field due to a set of separate magnetic dipoles.
    
    Parameters
    ----------
    fp : Array
        field points (where the field is calculated), [M x 3]
    dpos : Array
        source positions, [N x 3]
    dmom : Array
        Magnetic dipole moments [N x 3]

    Returns
    -------
    B : List
        resulting magnetic field for each field point and dipole, [M x 3 x N]

    '''
    mu0 = 1.25663706e-6
    # make sure inputs are numpy arrays
    fp = np.asarray(fp)
    dpos = np.asarray(dpos)
    dmom = np.asarray(dmom)
    
    B = np.zeros((fp.shape[0], 3, dpos.shape[0]))
    for n in range(dpos.shape[0]):
        R = fp - dpos[n,:]
        absR = np.linalg.norm(R, axis=1).reshape(-1,1)
        unitR = R / absR
        m_dot_r = np.sum(unitR * dmom[n, :], axis=1).reshape(-1, 1)
        B[:, :, n] = mu0 / (4 * np.pi * absR**3) * (3 * m_dot_r * unitR - dmom[n, :])
    
    return B



def fit_sss(B_signal, B_internal, B_external, rcond=0):
    '''
    Fits SSS to the time-series data with chosen internal and external basis. 
    
    Parameters
    ----------
    B_signal :  Array
        Magnetic field at sensors, can be time series of data
    B_internal : Array
        Internal magnetic subspace (response to sensors from moments)
    B_external : Array
        External magnetic subspace (response to sensors from moments)
    cond : float, optional
        Relative cutoff for small singular values in the pseudoinverse.
        If None uses value of 1e-15

    Returns
    -------
    B_signal_int_rec : Array
        Reconstructed internal part of the signal

    B_signal_ext_rec : Array
        Reconstructed external part of the signal

    multiple_moments : Array
        Fitted expansion coefficients for the combined internal and external basis.
        
    '''
    n_int = B_internal.shape[1]
    B_signal = np.asarray(B_signal)
    
    if B_signal.ndim == 1:
        B_signal = B_signal.reshape(-1, 1)
        
    # Fit only the internal basis  
    if B_external is None:
        B_combined = B_internal
    
    else:
         B_combined = np.hstack([B_internal, B_external]) # combine magnetic subspaces
         
    pinv = np.linalg.pinv(B_combined, rcond=rcond) # pseudo inverse of response profiles moments
    multiple_moments = pinv @ B_signal
    
    
    multiple_moments_int = multiple_moments[:n_int, :]
    multiple_moments_ext = multiple_moments[n_int:, :]
    
    B_signal_int_rec = B_internal @ multiple_moments_int
    
    if B_external is None:
        B_signal_ext_rec = None
    else:
        B_signal_ext_rec = B_external @ multiple_moments_ext
    
    return B_signal_int_rec, B_signal_ext_rec, multiple_moments


def plot_surface_current_density(mesh, coefficients):
    '''
    Computes and plots the equivalent surface current density corresponding
    to a set of SUH expansion coefficients on a surface mesh.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Surface mesh on which the SUH basis and surface current density
        are defined.

    coefficients : Array
        SUH expansion coefficients defining the stream function on the
        surface. The number of coefficients determines the number of SUH
        basis functions used.

    Returns
    -------
    current_density : Array
        Surface current density vectors evaluated on the mesh triangles.
       [n_faces x 3], where each row contains the x-, y-, and
        z-components of the current density at the center of one triangle.

    Notes
    -----
    A MeshConductor is constructed using the supplied mesh and the same
    number of SUH basis functions as there are coefficients. The coefficients
    are converted to a stream function, and the rotated surface gradient of
    the stream function is used to obtain the surface current density.

    The current density vectors are visualized as arrows at the centers of
    the mesh triangles, with arrow color indicating the current-density
    magnitude.
    '''
    conductor = MeshConductor(mesh_obj=mesh, basis_name="suh", N_suh=coefficients.shape[0])
    # generate stream function when magnetic field and SUH coefficients are known
    stream_function = StreamFunction(coefficients, conductor)
    # current density generating magnetic field
    current_density = gradient(stream_function.vert, mesh, rotated=True) # stream_function.vert is stream function in vertex basis
    current_density = current_density.T # n_faces x 3
    centers = mesh.vertices[mesh.faces].mean(axis=1) #center points of vertices
    
    surface = pv.make_tri_mesh(mesh.vertices, mesh.faces,)
    
    # create arrows for current densities at center points of triangles
    arrows = pv.PolyData(centers)
    arrows["J"] = current_density
    arrows["magnitude"] = np.linalg.norm(current_density, axis=1)

    glyphs = arrows.glyph(
        orient="J",
        scale=False,
        factor=0.007,
    )

    plotter =  BackgroundPlotter()

    plotter.add_mesh(
        surface,
        color="lightgray",
        opacity=1,
    )

    plotter.add_mesh(
        glyphs,
        scalars='magnitude',
        cmap='viridis',
    )
    
    plotter.view_yz(negative=False)   # side view
    plotter.show()

    return current_density

def one_pass_cerebellum_smoothing(data, src_cerb, cerebellum_geo, sub_sampling):
    '''
    Interpolates cerebellar data by iteratively filling NaN vertices using average of neighboring vertex values (smoothing='sparse')
    
    Parameters
    ----------
    data :  Array
        Data in cerebellum (active sources)
    src_cerb : SourceSpaces
        Cerebellum source space
    cerebellum_geo : dict
        Geometry of cerebellum
    sub_sampling : string
        spacing used for cerebellar sources (e.g. 'dense', 'sparse')
        

    Returns
    -------
    estimate_smoothed : Array
        data interpolated in all vertices
        
    '''    
    print('Smoothing...')
    estimate_smoothed = np.zeros(cerebellum_geo['dw_data'][sub_sampling+'_verts'].shape[0])
    estimate_smoothed[:] = np.nan
    estimate_smoothed[src_cerb['vertno']] = data
    nan_verts = np.where(np.isnan(estimate_smoothed))[0]
 
    while len(nan_verts) > 0:
        vert_neighbors = [cerebellum_geo['dw_data'][sub_sampling+'_vert_to_neighbor'][ind] for ind in nan_verts]
        estimate_smoothed[nan_verts] = [np.nanmean(estimate_smoothed[vert_neighbor_group]) for vert_neighbor_group in vert_neighbors]
        nan_verts = np.where(np.isnan(estimate_smoothed))[0]
    return estimate_smoothed

def one_pass_cortex_smoothing(cort_data, org_src, smoothing_steps):
    morph = _hemi_morph(
        org_src[0]['tris'],
        np.arange(org_src[0]["np"]),
        org_src[0]['vertno'],
        smoothing_steps,
        maps=None,
        warn=True,
    )
    return morph @ cort_data[:, None], org_src[0]['tris']
