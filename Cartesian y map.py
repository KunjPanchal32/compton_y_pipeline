import sys
import os.path
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
import ComptonY
import matplotlib.pyplot as plt
import time
from matplotlib.cm import viridis

h = ComptonY.h
sigma_thomson = ComptonY.sigma_thomson
c = ComptonY.c
mass_e = ComptonY.mass_e 
Mpc_to_m = ComptonY.Mpc_to_m

"""
------------------------------------
        Map characteristics
------------------------------------
"""                
REDSHIFT = 0.3

BOX_LEN_X = 400            #cMpc/h
BOX_LEN_Y = 400            #cMpc/h
BOX_LEN_Z = 400            #cMpc/h
BOX_VOLUME = BOX_LEN_X * BOX_LEN_Y * BOX_LEN_Z

PIXEL_LEN_X = 0.01          #cMpc/h
PIXEL_LEN_Y = 0.01          #cMpc/h
PIXEL_LEN_Z = 0.01          #cMpc/h
PIXEL_VOLUME = PIXEL_LEN_X * PIXEL_LEN_Y * PIXEL_LEN_Z

NUM_PIXELS_X = BOX_LEN_X/PIXEL_LEN_X
NUM_PIXELS_Y = BOX_LEN_Y/PIXEL_LEN_Y
NUM_PIXELS_Z = BOX_LEN_Z/PIXEL_LEN_Z
TOTAL_PIXELS = NUM_PIXELS_X * NUM_PIXELS_Y * NUM_PIXELS_Z

WINDOW_PIX_X = 4000
WINDOW_PIX_Y = 4000
PIXELS_IN_WINDOW = WINDOW_PIX_X * WINDOW_PIX_Y
NUM_WINDOWS_X = NUM_PIXELS_X/WINDOW_PIX_X
NUM_WINDOWS_Y = NUM_PIXELS_Y/WINDOW_PIX_Y
NUM_WINDOWS = NUM_WINDOWS_X * NUM_WINDOWS_Y

#MAX_HALO_DIST_FACTOR = 10     #10rs
#MAX_HALO_DIST = 10
#MAX_HALO_DIST_COMOVING = MAX_HALO_DIST*(1 + REDSHIFT)
FIXED_WINDOW = 1
MAX_HALO_DIST_COMOVING = 11
MAX_HALO_ID_X = MAX_HALO_DIST_COMOVING/PIXEL_LEN_X
MAX_HALO_ID_Y = MAX_HALO_DIST_COMOVING/PIXEL_LEN_Y
MAX_HALO_ID_Z = MAX_HALO_DIST_COMOVING/PIXEL_LEN_Z

def Pixel_To_Grid_Coord(pixel_number):
    """
    Converts pixel number into grid coordinates.
    pixel_number : number of the pixel. 
    
    Raises ValueError if number is out of range
    Remember, grid indices start from 0
    """
    
    pixel_number = np.asarray(pixel_number)
    
    if np.any(pixel_number >=  TOTAL_PIXELS):
        raise ValueError( 
            f"pixel index/indices are out of range. "
            f"Index value must lie in [0, {TOTAL_PIXELS}). "
        )
    
    idx = pixel_number//(NUM_PIXELS_Y * NUM_PIXELS_Z)
    idy = (pixel_number//NUM_PIXELS_Z)%NUM_PIXELS_Y
    idz = pixel_number%NUM_PIXELS_Z

    return np.array([idx, idy, idz]).T


def Grid_Coord_To_Pixel_Number(idx, idy, idz):
    """
    Converts grid index/coordinates to global pixel number.
    """
    
    if np.any(idx < 0) or np.any(idx >= NUM_PIXELS_X) or np.any(idy < 0) or np.any(idy >= NUM_PIXELS_Y) or np.any(idz < 0) or np.any(idz >= NUM_PIXELS_Z):
        raise ValueError("Grid index out of range.")

    pixel_number = idx*NUM_PIXELS_Y*NUM_PIXELS_Z + idy*NUM_PIXELS_Z + idz
    return pixel_number


def Window_Number_To_Coord(window_number):
    """
    Converts window number into window grid coordinates.
    Window number must lie in the allowed range.
    Results in ValueError if window number is out of range
    """
    
    if window_number >=  NUM_WINDOWS:
        raise ValueError( 
            f"window number is out of range. "
            f"window number must lie in [0, {NUM_WINDOWS}). "
        )

    NUM_WIN_X = NUM_PIXELS_X/WINDOW_PIX_X
    NUM_WIN_Y = NUM_PIXELS_Y/WINDOW_PIX_Y
    
    widx = window_number//NUM_WIN_Y 
    widy = window_number%NUM_WIN_Y
    
    return np.array([widx, widy])



def Contributing_Pixels(halo_centre, halo_rs, output = 'pixel number'):
    """
    Returns the pixel with lowest pixel number that will have a contribution from the halo passed as input
    Halo contributes to pixels within a cube of length 2*MAX_HALO_DIST_FACTOR*scale radius

    halo_centre : physical coordinates of halo_centre. 
                  Raises ValueError if halo centres are not in the simulation box

    halo_rs : scale radius of halo in comoving Mpc/h.

    output : pixel number if you want the minimum global pixel number of the points.
             pixel_index if you want the pixel_index(grid coordinates). 
    """

    if output not in ('pixel index', 'pixel number'):
        raise ValueError(
            f"output has value {output}"
            f"Must be either 'pixel index' or 'pixel number' "
            )

    distx = halo_centre[0]
    disty = halo_centre[1]
    distz = halo_centre[2]

    if distx > BOX_LEN_X or distx < 0 or disty > BOX_LEN_Y or disty < 0 or distz > BOX_LEN_Z or distz < 0:
        raise ValueError(
            f"halo outside the simulation box"
            )


    if FIXED_WINDOW:
        HALO_BOX_SIZE = MAX_HALO_DIST_COMOVING
    else:
        HALO_BOX_SIZE = MAX_HALO_DIST_FACTOR*halo_rs  #cMpc/h
    
    min_dist_id_x = np.ceil(max(0, distx - HALO_BOX_SIZE)/PIXEL_LEN_X) 
    max_dist_id_x = np.floor(min(BOX_LEN_X, distx + HALO_BOX_SIZE)/PIXEL_LEN_X)
    nx = max_dist_id_x - min_dist_id_x 
    
    min_dist_id_y = np.ceil(max(0, disty - HALO_BOX_SIZE)/PIXEL_LEN_Y)
    max_dist_id_y = np.floor(min(BOX_LEN_Y, disty + HALO_BOX_SIZE)/PIXEL_LEN_Y)
    ny = max_dist_id_y - min_dist_id_y 

    min_dist_id_z = np.ceil(max(0, distz - HALO_BOX_SIZE)/PIXEL_LEN_Z)
    max_dist_id_z = np.floor(min(BOX_LEN_Z, distz + HALO_BOX_SIZE)/PIXEL_LEN_Z)
    nz = max_dist_id_z - min_dist_id_z 

    if output == 'pixel number':
        pixel_number = min_dist_id_x*NUM_PIXELS_Y*NUM_PIXELS_Z + min_dist_id_y*NUM_PIXELS_Z + min_dist_id_z
        return np.array([pixel_number, nx, ny, nz])

    return np.array([[min_dist_id_x, min_dist_id_y, min_dist_id_z], [nx, ny, nz]])
                
    

def Compton_y(halo_centre, rs, mass, redshift, idx, idy, idz, cutoff):
    halox, haloy, haloz = halo_centre
    nx, ny, nz =  len(idx), len(idy), len(idz)

    
    pixel_id = np.meshgrid(idx, idy, idz, indexing = 'ij')
    pixel_id = np.stack(pixel_id, axis=-1).reshape(-1, 3)
    
    pix_x_grid_coord = pixel_id[:,0]
    pix_y_grid_coord = pixel_id[:,1]
    pix_z_grid_coord = pixel_id[:,2]
    pixel_number = Grid_Coord_To_Pixel_Number(pix_x_grid_coord, pix_y_grid_coord, pix_z_grid_coord)

    pix_x_dist_coord = pix_x_grid_coord*PIXEL_LEN_X        #cMpc/h
    pix_y_dist_coord = pix_y_grid_coord*PIXEL_LEN_Y        #cMpc/h
    pix_z_dist_coord = pix_z_grid_coord*PIXEL_LEN_Z        #cMpc/h
    halo_centre_distance = np.sqrt((pix_x_dist_coord - halox)**2 + (pix_y_dist_coord - haloy)**2 + (pix_z_dist_coord - haloz)**2)
    halo_centre_distance[halo_centre_distance < cutoff*(1 + redshift)] = cutoff*(1 + redshift)
   
    Pressure = ComptonY.Universal_Pressure_Profile(halo_centre_distance/rs, mass, z = redshift)
    Pressure = Pressure.reshape(nx, ny, nz)
    Compton_y = trapezoid(Pressure, dx = PIXEL_LEN_Z*Mpc_to_m/((1 + redshift)*h), axis = -1)
    norm = sigma_thomson/(mass_e * c*c)
    Compton_y *= norm
    return Compton_y


    
def Compton_y_halo(halo_centre, halo_mass, scale_radius, halo_redshift):
    """
    Generates the Compton y map for the given halo.

    halo_centre   : Coordinates of halo centre(in comoving Mpc/h)
    halo_mass     : M500c of the halo in M_sol/h
    scale_radius  : Scale radius of halo in comoving Mpc/h
    halo_redshift : Redshift of halo
    """

    cutoff = 5e-3                                                              #physical Mpc/h
    if FIXED_WINDOW:
        max_distance = MAX_HALO_DIST_COMOVING
    else:
        max_distance = MAX_HALO_DIST_FACTOR*scale_radius/(1 + halo_redshift)       #physical Mpc/h
    
    halox = halo_centre[0]
    haloy = halo_centre[1]
    haloz = halo_centre[2]

    min_pixel, periodicity = Contributing_Pixels(halo_centre, scale_radius, output = 'pixel index')
    min_idx, min_idy, min_idz = min_pixel
    nx, ny, nz = periodicity.astype(np.int32)

    if max_distance > 1:
        Compton_y_array = np.zeros([nx,ny])
        for chunk in range(nx):
            idx = min_idx + chunk
            idy = np.arange(min_idy, min_idy + ny)
            idz = np.arange(min_idz, min_idz + nz)
            comptony = Compton_y(halo_centre, scale_radius, halo_mass, halo_redshift, [idx], idy, idz, cutoff = cutoff)
            Compton_y_array[chunk] = comptony
            
        return [Compton_y_array, nx, ny, nz, min_idx, min_idy, min_idz]

    if max_distance <= 1:
        idx = np.arange(min_idx, min_idx + nx)
        idy = np.arange(min_idy, min_idy + ny)
        idz = np.arange(min_idz, min_idz + nz)
        comptony = Compton_y(halo_centre, scale_radius, halo_mass, halo_redshift, idx, idy, idz, cutoff = cutoff)
        return [comptony, nx, ny, nz, min_idx, min_idy, min_idz]

        
"""
------------------------------------
     Generating Compton y map
------------------------------------
"""

file_name = 'Data.csv'
data = np.genfromtxt(file_name, delimiter = ',', skip_header = True)
halo_id = data[:,0]
M500c = data[:,1]       #Code needs M500c be in Msol/h      
rs = data[:,2]/1000     #Converting to Mpc/h
redshift = data[:,3]
halox, haloy, haloz = data[:,4], data[:,5], data[:,6] 

sort_index = np.argsort(rs)
M500c = M500c[sort_index]
rs = rs[sort_index]
halox = halox[sort_index]
haloy = haloy[sort_index]
haloz = haloz[sort_index]

#Binning halos by window
window = np.arange(NUM_WINDOWS)
window_x = window//NUM_WINDOWS_Y
window_y = window%NUM_WINDOWS_Y

window_xmin = window_x*WINDOW_PIX_X
window_xmax = window_xmin + WINDOW_PIX_X

window_ymin = window_y*WINDOW_PIX_Y
window_ymax = window_ymin + WINDOW_PIX_Y

#dist = MAX_HALO_DIST_FACTOR*rs
dist = MAX_HALO_DIST_COMOVING
halo_xmin = (halox - dist)/PIXEL_LEN_X
halo_xmax = (halox + dist)/PIXEL_LEN_X
halo_ymin = (haloy - dist)/PIXEL_LEN_Y
halo_ymax = (haloy + dist)/PIXEL_LEN_Y

##Writing the binned halos to a file.
"""
In future, if the number of windows and number of halos are very large,
using hdf5 file to store the binned halos is a better option than numpy 
"""

#Insert a feature that checks if the directory exists or not
#Incase it does not exist, create one
directory = '/media/kunj/One Touch/ymap/Tile_files/'
for ii in range(len(window)):
    file_name = "window" + str(ii) + '.csv'
    file_path = directory + file_name
    if not os.path.isfile(file_path):    
        halos = []
        wxmin = window_xmin[ii]
        wxmax = window_xmax[ii]
        wymin = window_ymin[ii]
        wymax = window_ymax[ii]

        overlap_mask = (halo_xmin < wxmax) & (halo_xmax > wxmin) & (halo_ymin < wymax) & (halo_ymax > wymin)            # 1. First, find all boxes that have any form of overlap
        overlapping_halo_id = halo_id[overlap_mask]
        scale_radius = rs[overlap_mask]
        mass = M500c[overlap_mask]
        halo_redshift = redshift[overlap_mask]
        x,y,z  = halox[overlap_mask], haloy[overlap_mask], haloz[overlap_mask]
        data_array = np.column_stack((overlapping_halo_id, scale_radius, mass, halo_redshift, x, y, z))
        halo_contributing_file = np.savetxt(file_path, data_array, delimiter = ',', header = 'ID, scale radius(Mpc/h), M500c(Msol/h), redshift, centre_x(Mpc/h), centre_y(Mpc/h), centre_z(Mpc/h)')
    else:
        pass
        #print('file already exist')

print("CODE STARTS")
shared_halo_dir = '/media/kunj/One Touch/ymap/shared_halo_y_map/'
window_y_dir = '/media/kunj/One Touch/ymap/tile_y_map/'
#shared_halo_dir = '/home/kunj/SMU/Heidi/Code/Compton_y/shared_halo_y_map/'
#window_y_dir = '/home/kunj/SMU/Heidi/Code/Compton_y/tile_y_map/'
for ii in range(len(window)):
    print("Tile Number ", ii)
    file_name = "window" + str(ii) + '.csv'
    file_path = directory + file_name
    halo_data = np.genfromtxt(file_path, delimiter = ',', skip_header = 1)

    window_file_name = 'tile' + str(ii) 
    window_file_path = window_y_dir + window_file_name
    
    #print(window_file_name + '.npz')
    if os.path.isfile(window_file_path + '.npz'):
        continue
    
    window_compton_y = np.zeros([WINDOW_PIX_X, WINDOW_PIX_Y])
    wx = ii//NUM_WINDOWS_Y
    wy = ii%NUM_WINDOWS_Y

    window_pix_min_x = wx*WINDOW_PIX_X
    window_pix_max_x = window_pix_min_x + WINDOW_PIX_X
    window_pix_min_y = wy*WINDOW_PIX_Y
    window_pix_max_y = window_pix_min_y + WINDOW_PIX_Y

    rs = halo_data[:,1]
    redshift = halo_data[:,3]
    x = halo_data[:,4]
    y = halo_data[:,5]
    z = halo_data[:,6]


    #dist = MAX_HALO_DIST_FACTOR*rs*(1 + redshift)
    dist = MAX_HALO_DIST_COMOVING
    halo_xmin = (x - dist)/PIXEL_LEN_X
    halo_xmax = (x + dist)/PIXEL_LEN_X
    halo_ymin = (y - dist)/PIXEL_LEN_Y
    halo_ymax = (y + dist)/PIXEL_LEN_Y
    
    inside_mask = (halo_xmin >= window_pix_min_x) & (halo_xmax <= window_pix_max_x) & (halo_ymin >= window_pix_min_y) & (halo_ymax <= window_pix_max_y)     # 2. Check which boxes are completely inside the window
    partial_mask = ~inside_mask                 # 3. A partial overlap is an overlapping box that is NOT completely inside 

    completely_inside_halos = halo_data[inside_mask]
    partially_inside_halos = halo_data[partial_mask]

    
    print('singe halos', len(completely_inside_halos))
    print('shared halos', len(partially_inside_halos))

    
    for jj in range(len(completely_inside_halos)):
        halo_rs = completely_inside_halos[jj,1]
        halo_mass = completely_inside_halos[jj,2]
        halo_redshift = completely_inside_halos[jj,3]
        halo_centre_x = completely_inside_halos[jj,4]
        halo_centre_y = completely_inside_halos[jj,5]
        halo_centre_z = completely_inside_halos[jj,6]
        halo_centre = [halo_centre_x, halo_centre_y, halo_centre_z]
        halo_ymap, nx, ny, nz, min_idx, min_idy, min_idz = Compton_y_halo(halo_centre, halo_mass, halo_rs, halo_redshift)

        lowest_pixel_window_x = int(min_idx - wx*WINDOW_PIX_X)
        lowest_pixel_window_y = int(min_idy - wy*WINDOW_PIX_Y)

        pix_x = np.arange(lowest_pixel_window_x, lowest_pixel_window_x + nx)
        pix_y = np.arange(lowest_pixel_window_y, lowest_pixel_window_y + ny)
        window_compton_y[lowest_pixel_window_x:lowest_pixel_window_x + nx, lowest_pixel_window_y:lowest_pixel_window_y + ny] += halo_ymap
        if jj%50 == 0:
            print(jj)

    print('single halos done')
    for kk in range(len(partially_inside_halos)):       
        halo_id = partially_inside_halos[kk,0]
        halo_rs = partially_inside_halos[kk,1]
        halo_mass = partially_inside_halos[kk,2]
        halo_redshift = partially_inside_halos[kk,3]
        halo_centre_x = partially_inside_halos[kk,4]
        halo_centre_y = partially_inside_halos[kk,5]
        halo_centre_z = partially_inside_halos[kk,6]
        halo_centre = [halo_centre_x, halo_centre_y, halo_centre_z]

        file_name = 'halo' + str(halo_id) + '.npz'
        file_path = shared_halo_dir + file_name        
        if not os.path.isfile(file_path):
            halo_ymap, nx, ny, nz, min_idx, min_idy, min_idz = Compton_y_halo(halo_centre, halo_mass, halo_rs, halo_redshift)
            np.savez_compressed(file_path, compton_y = halo_ymap, periodicity = np.array([nx, ny]), min_pixel_id = np.array([min_idx, min_idy, min_idz]))            

        halo_file = np.load(file_path)
        ymap = halo_file['compton_y']
        nx, ny = halo_file['periodicity']
        min_pix_x, min_pix_y, min_pix_z = halo_file['min_pixel_id']

        halo_xrange = np.arange(min_pix_x, min_pix_x + nx)
        window_xrange = np.arange(window_pix_min_x, window_pix_max_x)
        common_x_low = max(min_pix_x, window_pix_min_x)
        common_x_high = min(min_pix_x + nx, window_pix_max_x)
        
        halo_yrange = np.arange(min_pix_y, min_pix_y + ny)
        window_yrange = np.arange(window_pix_min_y, window_pix_max_y)
        common_y_low = max(min_pix_y, window_pix_min_y)
        common_y_high = min(min_pix_y + ny, window_pix_max_y)
        
        common_x_halo_low = int(common_x_low - min_pix_x)
        common_x_halo_high = int(common_x_high - min_pix_x)
        common_y_halo_low = int(common_y_low - min_pix_y)
        common_y_halo_high = int(common_y_high - min_pix_y)
        
        common_x_win_low = int(common_x_low - window_pix_min_x)
        common_x_win_high = int(common_x_high - window_pix_min_x)       
        common_y_win_low = int(common_y_low - window_pix_min_y)
        common_y_win_high = int(common_y_high - window_pix_min_y)

        window_compton_y[common_x_win_low:common_x_win_high, common_y_win_low:common_y_win_high] += ymap[common_x_halo_low:common_x_halo_high, common_y_halo_low:common_y_halo_high]
        if kk%50 == 0:
            print(kk)

        
    np.savez_compressed(window_file_path, window_compton_y.astype(np.float32))



