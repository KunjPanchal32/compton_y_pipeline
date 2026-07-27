import numpy as np
import h5py
from astropy.io import fits
import sys
import time
import matplotlib.pyplot as plt

start = time.time()
#This code should create an array of properties needed to compute y profiles for halos. Will be exported to Compton y calculation file
root_dir = '/home/kunj/SMU/Heidi/Code/Compton_y/Data/'
halo_file = 'MiniUchuu_halolist_z0p30.h5'
richness_file = 'richness_d30.fit'

#Extracting Halo properties
halo_file_name = root_dir + halo_file
halo_file = h5py.File(halo_file_name, 'r')

M500c_array = halo_file['M500c']   
rs_array = halo_file['rs']
pid_array = halo_file['pid']
id_array = halo_file['id']
scale_factor = halo_file['scale']
posx = halo_file['x']
posy = halo_file['y']
posz = halo_file['z']

subhalo_mask = np.array(pid_array) == -1        #Discarding all subhalos
pid_array = pid_array[subhalo_mask]
M500c_array = M500c_array[subhalo_mask]         # units Msol/h 
rs_array = rs_array[subhalo_mask]               # units kpc/h (comoving rs)
id_array = np.array(id_array)[subhalo_mask]
scale_factor_array = scale_factor[subhalo_mask]
x_array = posx[subhalo_mask]
y_array = posy[subhalo_mask]
z_array = posz[subhalo_mask]

mass_mask = np.array(M500c_array) > 5e12          #Setting up Mass threshold
rs = rs_array[mass_mask]
M500c = M500c_array[mass_mask]
scale_factor = scale_factor_array[mass_mask]
x = x_array[mass_mask]
y = y_array[mass_mask]
z = z_array[mass_mask]
redshift = 1/scale_factor - 1
pid = pid_array[mass_mask]
halo_id = id_array[mass_mask]
halo_cat = np.column_stack((halo_id, M500c, rs, redshift, x, y, z))
halo_file.close()

#Plotting halo centres
"""
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(x, y, z)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.show()
"""

#Extracting Richness
richness_file_name = root_dir + richness_file
richness_file = fits.open(richness_file_name)
#print(richness_file[1].header)
richness_data = richness_file[1].data
richness = richness_data.field(-1)
richness_id = richness_data.field(0)
richness_mass = richness_data.field(1)

common_halos_mask = np.isin(richness_id, halo_id)
subset = np.all(np.isin(halo_id,richness_id))
richness_id = richness_id[common_halos_mask]
richness_mass = richness_mass[common_halos_mask]
richness = richness[common_halos_mask]
richness_cat = np.column_stack((richness_id, richness))

#Writing the data into a local file for quick access
common_vals, richness_indices, halo_indices = np.intersect1d(richness_cat[:,0], halo_cat[:,0], return_indices = True)
richness = richness[richness_indices]
halo_cat = halo_cat[halo_indices]
data_array = np.column_stack((halo_cat, richness))
print('creating halo file')
np.savetxt('Data.csv', data_array, delimiter=',', header='ID, M500c, Rs, z, centre_x, centre_y, centre_z, Richness', comments='')
print("Halo file created")
