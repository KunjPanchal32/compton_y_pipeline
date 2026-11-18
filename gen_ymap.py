from scipy.integrate import trapezoid
import numpy as np
import scipy.interpolate
import Pressure_profiles
import config
import argparse


h             = config.h
sigma_thomson = config.sigma_thomson
c             = config.c
mass_e        = config.electron_mass 
Mpc_to_m      = config.Mpc_to_m

cutoff = config.cutoff       #physical Mpc/h


BOX_LEN_X  = config.box_length_x            #cMpc/h
BOX_LEN_Y  = config.box_length_y            #cMpc/h
BOX_LEN_Z  = config.box_length_z            #cMpc/h
BOX_VOLUME = BOX_LEN_X * BOX_LEN_Y * BOX_LEN_Z

PIXEL_LEN_X  = config.pixel_length_x          #cMpc/h
PIXEL_LEN_Y  = config.pixel_length_y          #cMpc/h
PIXEL_LEN_Z  = config.pixel_length_z          #cMpc/h
PIXEL_VOLUME = PIXEL_LEN_X * PIXEL_LEN_Y * PIXEL_LEN_Z

NUM_PIXELS_X = BOX_LEN_X/PIXEL_LEN_X
NUM_PIXELS_Y = BOX_LEN_Y/PIXEL_LEN_Y
NUM_PIXELS_Z = BOX_LEN_Z/PIXEL_LEN_Z
TOTAL_PIXELS = NUM_PIXELS_X * NUM_PIXELS_Y * NUM_PIXELS_Z

WINDOW_PIX_X     =  config.window_pixels_x
WINDOW_PIX_Y     =  config.window_pixels_y
PIXELS_IN_WINDOW =  WINDOW_PIX_X * WINDOW_PIX_Y

WINDOW_LENGTH_X     = config.window_length_x
WINDOW_LENGTH_Y     = config.window_length_y
NUM_WINDOWS_X    =  config.num_windows_x
NUM_WINDOWS_Y    =  config.num_windows_y
NUM_WINDOWS      =  NUM_WINDOWS_X * NUM_WINDOWS_Y

MAX_HALO_DIST_COMOVING    = config.max_halo_distance_comoving    #cMpc/h
MAX_HALO_ID_X             = MAX_HALO_DIST_COMOVING/PIXEL_LEN_X
MAX_HALO_ID_Y             = MAX_HALO_DIST_COMOVING/PIXEL_LEN_Y
MAX_HALO_ID_Z             = MAX_HALO_DIST_COMOVING/PIXEL_LEN_Z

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
 
    widx      = window_number//NUM_WINDOWS_Y 
    widy      = window_number%NUM_WINDOWS_Y
    
    return np.array([widx, widy])


def halo_y_interp(projected_distance, rs, mass, redshift, cutoff, comoving_cutoff = False, profile = 'Arnaud'):
    """
    Calculates compton-y parameter for a halo at the input projected distance.
    The y parameter is obtained by interpolating.

    projected_distance : array of projected distances where compton-y has to be calculated in comoving Mpc/h
    rs                 : scale radius of halo in comoving Mpc/h
    mass               : M500c of halo in Msol/h
    redshift           : redshift of halo
    cutoff             : inner cutoff for interpolation(in Mpc/h). All distances < cutoff will be given the value of y at cutoff
    comoving_cutoff    : True if cutoff is in comoving units, False if cutoff is in physical units
    profile            : Pressure profile to use
    """

    points = 2000

    if comoving_cutoff:
        comoving_cutoff = cutoff
    if not comoving_cutoff:
        comoving_cutoff = cutoff*(1 + redshift)
    
    rproj    = np.logspace(np.log10(comoving_cutoff), np.log10(MAX_HALO_DIST_COMOVING*np.sqrt(2)), points)
    rlos     = np.logspace(np.log10(comoving_cutoff), np.log10(MAX_HALO_DIST_COMOVING), int(1e4))
    rproj_2d = np.broadcast_to(rproj, [len(rlos), len(rproj)]).T
    rlos_2d  = np.broadcast_to(rlos, [len(rproj), len(rlos)])


    xspl             = np.sqrt(rproj_2d**2 + rlos_2d**2)/rs
    if profile == "Nagai":
        Pressure_profile = Pressure_profiles.Universal_Pressure_Profile(xspl, mass, z = redshift)
    if profile == "Arnaud":
        Pressure_profile = Pressure_profiles.UPP_Arnaud(xspl, mass, z = redshift)
        
    los_integral     = trapezoid(Pressure_profile, x = rlos*Mpc_to_m/(h*(1+redshift)), axis = -1)
    norm             = 2*sigma_thomson/(mass_e * c*c)
    compton_y        = norm*los_integral


    yinterp = np.interp(projected_distance, rproj, compton_y, right = 0, left = compton_y[0])

    return yinterp
    

    
def Get_halo_ymap(halo_centre, halo_mass, scale_radius, halo_redshift, pressure_profile = 'Arnaud'):
    """
    Generates the Compton y map for the given halo.

    halo_centre   : Coordinates of halo centre(in comoving Mpc/h)
    halo_mass     : M500c of the halo in M_sol/h
    scale_radius  : Scale radius of halo in comoving Mpc/h
    halo_redshift : Redshift of halo
    """

    max_distance = MAX_HALO_DIST_COMOVING

    Nx    = int(round(max_distance/PIXEL_LEN_X))
    Ny    = int(round(max_distance/PIXEL_LEN_Y))
    
    halox = halo_centre[0]
    haloy = halo_centre[1]

    hx    = (halox/PIXEL_LEN_X)%1
    hy    = (haloy/PIXEL_LEN_Y)%1

    xi    = np.arange(0,2*Nx+1)
    yi    = np.arange(0,2*Ny+1)

    distx = (hx + Nx - xi)*PIXEL_LEN_X
    disty = (hy + Ny - yi)*PIXEL_LEN_Y

    dxy   = np.meshgrid(distx,disty, indexing = 'ij')
    dxy   = np.stack(dxy, axis = -1).reshape(-1,2)

    dx    = dxy[:,0]
    dy    = dxy[:,1]

    distance       = np.sqrt(dx**2 + dy**2)
    distance_flat  = distance.flatten()

    Compton_y_flat = halo_y_interp(distance_flat, scale_radius, halo_mass, halo_redshift, cutoff = cutoff, profile = pressure_profile)
    Compton_y      = np.reshape(Compton_y_flat, [2*Nx+1, 2*Ny+1])

    return Compton_y


if __name__ == "__main__":

    """
    Due to large size simulation box, initializing a single array for the full box is not feasible.
    The approach is to divide the whole box into smaller 2D 'tiles'. Using the y map of each tile,
    the map for the full box can be easily obtained. In the code below, tile is referred to as WINDOW

    The code takes the window number as an input and generates Compton-y map for the window using a halo catalogue
    """
    
    parser = argparse.ArgumentParser(description = "Generates Compton y map for individual halos")
    parser.add_argument("--window_number", choices = range(0,NUM_WINDOWS), metavar = f"[0, {NUM_WINDOWS}]",  type = int, help = 'Window number for generating y-map. Note that window number starts from 0' )
    parser.add_argument("--output_dir", help = 'Path to the directory where the output files will be stored')
    parser.add_argument("--halo_catalogue_path", help = "Path to the halo catalogue")
    parser.add_argument("--pressure_profile", choices = {"Arnaud", "Nagai"}, help = "pressure profile to use")
    args = parser.parse_args()

    win_num = args.window_number
    output_dir = args.output_dir
    halo_cat = args.halo_catalogue_path
    pressure_profile = args.pressure_profile
    
    win_coord_x = win_num//NUM_WINDOWS_Y      
    win_coord_y = win_num%NUM_WINDOWS_Y

    file_dir = output_dir
    output_file_name = 'window_' + str(win_num) + '.npz'
    output_fpath = file_dir + output_file_name

    halo_cat_data = np.genfromtxt(halo_cat, delimiter = ',', skip_header = True)

    halo_id      = halo_cat_data[:,0]
    M500c        = halo_cat_data[:,1]
    scale_radius = halo_cat_data[:,2]/1000   #cMpc/h
    redshift     = halo_cat_data[:,3]
    halox        = halo_cat_data[:,4]
    haloy        = halo_cat_data[:,5]
    haloz        = halo_cat_data[:,6]

    halo_xmin = win_coord_x*WINDOW_LENGTH_X
    halo_xmax = (win_coord_x + 1)*WINDOW_LENGTH_X
    halo_ymin = win_coord_y*WINDOW_LENGTH_Y
    halo_ymax = (win_coord_y + 1)*WINDOW_LENGTH_Y
    halo_mask = (halo_xmin <= halox) & (halo_xmax > halox) & (halo_ymin <= haloy)  & (halo_ymax > haloy)   #Selecting halos whose centre lies inside the window

    halo_mass         = M500c[halo_mask]
    halo_scale_radius = scale_radius[halo_mask]
    halo_redshift     = redshift[halo_mask]
    halo_centre_x     = halox[halo_mask]
    halo_centre_y     = haloy[halo_mask]
    halo_centre_z     = haloz[halo_mask]

    ymap_len_x = (WINDOW_LENGTH_X + 2*MAX_HALO_DIST_COMOVING)/PIXEL_LEN_X + 1
    ymap_len_y = (WINDOW_LENGTH_Y + 2*MAX_HALO_DIST_COMOVING)/PIXEL_LEN_Y + 1

    print('Total Halos : ',len(halo_mass))
    compton_y = np.zeros([int(ymap_len_x), int(ymap_len_y)])

    for j in range(5):
        if j%10 == 0:
            print(j, 'halos completed')

        mass = halo_mass[j]
        rs   = halo_scale_radius[j]
        z    = halo_redshift[j]
        hx   = halo_centre_x[j]
        hy   = halo_centre_y[j]
        hz   = halo_centre_z[j]
        halo_centre = [hx, hy, hz]
        halo_compton_y = Get_halo_ymap(halo_centre, mass, rs, z, pressure_profile = pressure_profile)

        Nx, Ny = int(np.round(MAX_HALO_DIST_COMOVING/PIXEL_LEN_X)), int(np.round(MAX_HALO_DIST_COMOVING/PIXEL_LEN_Y))
        halo_min_idx = int(np.round(np.floor((hx - halo_xmin + MAX_HALO_DIST_COMOVING)/PIXEL_LEN_X) - Nx)) 
        halo_min_idy = int(np.round(np.floor((hy - halo_ymin + MAX_HALO_DIST_COMOVING)/PIXEL_LEN_Y) - Ny))  
        
        compton_y[halo_min_idx:halo_min_idx + 2*Nx+1, halo_min_idy:halo_min_idy + 2*Ny+1] += halo_compton_y
        
    np.savez_compressed(output_fpath, window_number = win_num, y_array = compton_y)



