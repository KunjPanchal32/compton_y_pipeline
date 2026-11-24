import config
import numpy as np
import argparse
from os.path import join
import os

halos_per_job = config.halos_per_job

parser = argparse.ArgumentParser(description = "Generates stacked y profiles around halos")
parser.add_argument("--halo_catalogue_path", help = "Path to the halo catalogue", required = True)
parser.add_argument("--binning", choices = {'mass', 'richness'}, default = 'mass', help = 'type of halo binning')
parser.add_argument("--bin_number", type = int, help = "Bin number. Starts from 1")
parser.add_argument("--output_dir", help = "Directory to store the output files")
parser.add_argument("--ymap", help = 'location of ymap')

args = parser.parse_args()

halo_cat_loc = args.halo_catalogue_path
bin_type     = args.binning
output_dir   = args.output_dir
bin_number   = args.bin_number
ymap_loc     = args.ymap

output_dir = join(output_dir, "bin"+str(bin_number))
os.makedirs(output_dir, exist_ok = True)        #Creates the output director if not already created

halo_cat = np.genfromtxt(halo_cat_loc, delimiter = ',', skip_header = True)

if bin_type == 'mass':
    bins = config.mass_bins
    halo_mass = halo_cat[:,1]
    halo_bin_array = np.log10(halo_mass)
    if not 0 < bin_number < len(bins):
        parser.error(
            f"argument --bin_number: invalid choide: {args.bin_number}. Must be between 1 and {len(bins)}"
            )    

    bin_low = bins[bin_number-1]
    bin_high = bins[bin_number]
    

if bin_type ==  'richness':
    bins = config.richness_bins
    halo_richness = halo_cat[:,7]
    halo_bin_array = halo_richness
    if not 0 < bin_number < len(bins):
        parser.error(
            f"argument --bin_number: invalid choide: {args.bin_number}. Must be between 1 and {len(bins)}"
            )    

    bin_low = bins[bin_number-1]
    bin_high = bins[bin_number]



hid   = halo_cat[:,0]
halox = halo_cat[:,4]
haloy = halo_cat[:,5]

halo_mask = (halo_bin_array >= bin_low) & (halo_bin_array < bin_high)

masked_hid   = hid[halo_mask]
masked_halox = halox[halo_mask]
masked_haloy = haloy[halo_mask]

total_halos = len(masked_hid)
jobs_needed = int(np.ceil(total_halos/halos_per_job))  #Job number starts from 0
halos_in_final_job = total_halos%halos_per_job
if halos_in_final_job == 0:
    halos_in_final_job = halos_per_job

config.jobs_per_bin[str(bin_number)] = jobs_needed

for ii in range(jobs_needed):
    file_name = "job_" + str(ii) + ".csv"
    start = ii*halos_per_job
    end = (ii+1)*halos_per_job
        
    halo_id = masked_hid[start:end]
    hx = masked_halox[start:end]
    hy = masked_haloy[start:end]
    data = np.column_stack((halo_id, hx, hy)) 
    file_path = join(output_dir,file_name)
    np.savetxt(file_path, data, delimiter = ',', header = 'ID, centre_x, centre_y', comments = ' ')

