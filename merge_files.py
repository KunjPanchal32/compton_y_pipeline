import config
import numpy as np
import argparse
from os.path import join

"""
This code merges the individual halo y maps to create the final ymap. 
"""


parser = argparse.ArgumentParser(description = "Combines individual y maps to produce the final y-map")
#parser.add_argument("--tile_number", choices = range(0,NUM_WINDOWS), metavar = f"[0, {NUM_WINDOWS}]",  type = int, help = 'Tile number for generating y-map. Note that tile number starts from 0' )
parser.add_argument("--output_dir", help = 'Path to the directory where the output files will be stored')
parser.add_argument("--halo_dir", help = "Path to the directory where halo y maps are stored")
parser.add_argument("--full_map", action = 'store_true', help = "Creates a single large ymap for the full box")
args = parser.parse_args()

window_fp_dir = args.halo_dir    #When setting up input file, make sure to add a functionality to directly import window_dir that is inputted in gen_ymap
tile_dir =  args.output_dir
full_map = args.full_map
        
padding = config.max_halo_distance_comoving
pix_x = config.pixel_length_x
pix_y = config.pixel_length_y
pad_pix_x = int(round(padding/pix_x))
pad_pix_y = int(round(padding/pix_y))

WINX = config.num_windows_x
WINY = config.num_windows_y
TOTAL_WINDOWS = config.num_windows

WIN_PIX_X = config.window_pixels_x
WIN_PIX_Y = config.window_pixels_y

for tile in range(TOTAL_WINDOWS):
    file_name = 'tile_' + str(tile) + '.npz'
    tile_idx = tile//WINY
    tile_idy = tile%WINY

    dx = np.arange(tile_idx-1, tile_idx+2)
    dy = np.arange(tile_idy-1, tile_idy+2)

    dxy = np.meshgrid(dx, dy, indexing = 'ij')
    dxy = np.stack(dxy, axis = -1).reshape(-1,2)

    dx = dxy[:,0]
    dy = dxy[:,1]

    adjacent_window_number = (dx%WINX)*WINY + (dy%WINY)
    adjacent_window_number = adjacent_window_number.astype(int)

    ymap = np.zeros([WIN_PIX_X, WIN_PIX_Y])
    for jj in range(len(adjacent_window_number)):
        window_footprint_name = 'window_' + str(adjacent_window_number[jj]) + '.npz'
        window_fp_path = join(window_fp_dir,window_footprint_name)
        window_footprint = np.load(window_fp_path, mmap_mode = 'r')
        window_ymap = window_footprint['y_array']

        deltax = dx[jj] - tile_idx 
        deltay = dy[jj] - tile_idy
        
        if deltax == 0:
            wi_xlow = pad_pix_x
            wi_xhigh = wi_xlow + WIN_PIX_X
            ti_xlow = 0
            ti_xhigh = WIN_PIX_X
            
        if deltax == 1:
            wi_xlow = 0
            wi_xhigh = pad_pix_x
            ti_xlow = WIN_PIX_X - pad_pix_x
            ti_xhigh = WIN_PIX_X
            
        if deltax == -1:
            wi_xlow = pad_pix_x + WIN_PIX_X
            wi_xhigh = WIN_PIX_X + 2*pad_pix_x
            ti_xlow = 0
            ti_xhigh = pad_pix_x

        if deltay == 0:
            wi_ylow = pad_pix_y
            wi_yhigh = wi_ylow + WIN_PIX_Y
            ti_ylow = 0
            ti_yhigh = WIN_PIX_Y
            
        if deltay == 1:
            wi_ylow = 0
            wi_yhigh = pad_pix_y
            ti_ylow = WIN_PIX_Y - pad_pix_y
            ti_yhigh = WIN_PIX_Y
            
        if deltay == -1:
            wi_ylow = pad_pix_y + WIN_PIX_Y
            wi_yhigh = WIN_PIX_Y + 2*pad_pix_y
            ti_ylow = 0
            ti_yhigh = pad_pix_y     

        ymap[ti_xlow:ti_xhigh, ti_ylow:ti_yhigh] += window_ymap[wi_xlow:wi_xhigh, wi_ylow:wi_yhigh]

    fpath = join(tile_dir, file_name)
    np.savez_compressed(fpath, tile_number = tile, y_map = ymap)   #Use a HDF file eventually?


if full_map:
    total_pixels_x = WINX*WIN_PIX_X
    total_pixels_y = WINY*WIN_PIX_Y

    try:
        full_ymap  = np.zeros([total_pixels_x, total_pixels_y])
    
    except MemoryError:   #Apparently this does not work if the array is too large. OS will kill the job so no python error is raised. Change this when migrating to a larger box 
        print("The full ymap is too large to fit in a single file.")

    else:
        full_ymap_file_name = 'full_ymap.np'
        for ii in range(TOTAL_WINDOWS):
            fname = 'tile_' + str(ii) + '.npy'
            fpath = join(tile_dir, file_name)
            tile_map = np.load(fpath, mmap_mode = 'r')
            tile_ymap = tile_map['y_map']
            
            idx, idy = ii//WINY, ii%WINY
            x1 = idx*WIN_PIX_X
            x2 = (idx+1)*WIN_PIX_X
            y1 = idy*WIN_PIX_Y
            y2 = (idy+1)*WIN_PIX_Y

            full_ymap[x1:x2, y1:y2] = tile_ymap

        path = join(tile_dir, full_ymap_file_name)
        np.save(path, full_ymap)

        print("Successfully stored the full ymap in a single file.")
