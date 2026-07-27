import numpy as np
import matplotlib.pyplot as plt
import sys

RS_FACTOR = 10
WINX = 20   #Mpc/h
WINY = 20   #Mpc/h
Y_PROFILE_MAX_DIST = 10   #Mpc/h. This is in comoving units
RESOLUTION = 10   #kpc/h

#bins = np.logspace(-3, np.log10(2), 10)
data = np.genfromtxt('Data.csv', delimiter = ',', skip_header = True)
rs = data[:,2]/1000
M500c = data[:,1]
z = data[:,3]
cx = data[:,4]
cy = data[:,5]
#cz = data[:,6]

mass_mask = (1e14 <= M500c) & (M500c <= 2*1e14) 
halo_mass = M500c[mass_mask]
scale_radius = rs[mass_mask]
redshift = z[mass_mask]
halox = cx[mass_mask]
haloy = cy[mass_mask]
#haloz = cz[mass_mask]
num_halos = len(halo_mass)
#print(halox)


xmin = halox - RS_FACTOR*scale_radius
xmax = halox + RS_FACTOR*scale_radius
ymin = haloy - RS_FACTOR*scale_radius
ymax = haloy + RS_FACTOR*scale_radius

centre_tile_x = halox//WINX
lowest_tile_x = np.maximum(xmin//WINX,np.zeros(num_halos))
highest_tile_x = np.minimum(xmax//WINX,np.ones(num_halos)*19)

centre_tile_y = haloy//WINY
lowest_tile_y = np.maximum(ymin//WINY,np.zeros(num_halos))
highest_tile_y = np.minimum(ymax//WINY,np.ones(num_halos)*19)

for i in range(len(halo_mass)):
    y_profile = np.zeros()
    tile_idx = np.arange(lowest_tile_x[i], highest_tile_x[i] + 1)
    tile_idy = np.arange(lowest_tile_y[i], highest_tile_y[i] + 1)
    tile_id = np.meshgrid(tile_idx, tile_idy, indexing = 'ij')
    tile_id = np.stack(tile_id, axis = -1).reshape(-1,2)
    

