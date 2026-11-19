import scipy.constants as constants
from astropy.constants import M_sun
from colossus.cosmology import cosmology
import numpy as np

"""
PHYSICAL CONSTANTS
"""
G              =  constants.G      
c              =  constants.c
electron_mass  =  constants.m_e 
sigma_thomson  =  constants.physical_constants['Thomson cross section'][0]
pi             =  constants.pi

"""
COSMOLOGY
"""
cosmo   = cosmology.setCosmology('planck18')
H0      = cosmo.H0
Omega_m = cosmo.Om0
h       = H0/100


"""
CONVERSION FACTORS
"""
Mpc_to_m   = constants.mega * constants.parsec
Msol_to_kg = M_sun.value/h



"""
Pressure Profile 
"""
P0_Nagai     = 3.3
alpha_Nagai  = 1.4
beta_Nagai   = 4.3
gamma_Nagai  = 1.1

P0_arn       = 8.403 * (H0/70)**(-3/2)
alpha_arn    = 1.0510
beta_arn     = 5.4905
gamma_arn    = 0.3081
alpha_p_arn  = 0.12

cutoff       = 1e-5  #physical Mpc/h
max_halo_distance_comoving = 10  #cMpc/h


"""
SIMULATION 
"""
box_length_x   = 400   #cMpc/h
box_length_y   = 400   #cMpc/h
box_length_z   = 400   #cMpc/h

pixel_length_x = 0.01  #cMpc/h
pixel_length_y = 0.01  #cMpc/h
pixel_length_z = 0.01  #cMpc/h
pixel_volume   = pixel_length_x * pixel_length_y * pixel_length_z

window_length_x = 50
window_length_y = 50
window_pixels_x = int(window_length_x / pixel_length_x)
window_pixels_y = int(window_length_y / pixel_length_y)
num_windows_x   = int(box_length_x / window_length_x)
num_windows_y   = int(box_length_y / window_length_y)
num_windows     = num_windows_x * num_windows_y



sim_params = {'box_length_x'   : box_length_x,
              'box_length_y'   : box_length_y,
              'box_length_z'   : box_length_z,
              'pixel_length_x' : pixel_length_x,
              'pixel_length_y' : pixel_length_y,
              'pixel_length_z' : pixel_length_z,
              'window_length_x': window_length_x,              
              'window_length_y': window_length_y,
              'total_windows'  : num_windows,
              'inner_cutoff(p)': cutoff,
              'outer cutoff(c)': max_halo_distance_comoving
            }

"""
STACKING
"""
richness_bins = [0, 10, 14, 20, 30, 45, 60, np.inf]
mass_bins     = [12.5, 13, 13.5, 14, 14.5, 15]
radial_bins   = np.logspace(-2,1,15)   #cMpc/h

