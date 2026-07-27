import numpy as np
from scipy.integrate import trapezoid
from colossus.cosmology import cosmology
from colossus.halo import concentration
from colossus.lss import bias, mass_function
from constants import *

#Cosmology
cosmo = cosmology.setCosmology('planck18')
H0 = cosmo.H0 #km/s/Mpc
Omega_m = cosmo.Om0
h = H0/100

#Cluster Properties
cluster_z = 0.30
P0 = 3.3
alpha  = 1.3
beta = 4.3
gamma = 0.7
Mass_factor = 2 * 1e30/h # Converts M_sol/h to kg
scale_factor = 1/(1 + cluster_z)

def Pressure_norm(mass_500, z):
    prefac = 1.45 * 1e-12   #J/m^3
    mass_evolution = (mass_500/1e15)**(2/3)
    norm = prefac * mass_evolution * (cosmo.Ez(z)**(8/3))
    return norm


def Universal_Pressure_Profile(x, mass_500, z = cluster_z, P0=P0, alpha = alpha, beta=beta, gamma=gamma):
    """
    Returns Pressure of ICM using the universal pressure profile. See arxiv : 0703661
    x : r/rs where rs is scale radius
    """

    unnorm_pressure = P0/(x**gamma * (1 + (x**alpha))**((beta - gamma)/ alpha))
    norm = Pressure_norm(mass_500, z)
    pressure = norm * unnorm_pressure #J/m^3
    return pressure


def HaloConcentration(M, z, mdef = '500c', model = 'diemer15', mass_profile = 'nfw'):
    """
    Returns halo concentration as at mass M and redshift z. The mass should be in Msol/h
    """

    if not np.isscalar(z):
        conc_array = np.zeros([len(z), len(M)])
        for i in range(len(z)):
            conc_array[i] = concentration.concentration(M,z[i],  mdef = mdef, conversion_profile = mass_profile)

        return conc_array

    conc_array = concentration.concentration(M,  mdef, z, conversion_profile = mass_profile)
    return conc_array


def HaloMassFunction(M, z, mdef = '500c', model = 'tinker08'):
    """
    Returns the halo mass function evaluated at redshift z at mass m (dn/dM)
    """
    if not np.isscalar(z):
        hmf_array = np.zeros([len(z), len(M)])
        for i in range(len(z)):
            hmf_array[i] = mass_function.massFunction(M,z[i], q_in = 'M',q_out = 'dndlnM', mdef = mdef, model = model)/M

        return hmf_array

    hmf = mass_function.massFunction(M, z, q_in = 'M',q_out = 'dndlnM', mdef = mdef, model = model)/M
    return hmf


def halo_bias(M,z, mdef = '500c', model = 'tinker10'):
    """
    Returns the linear halo bias
    """
    if not np.isscalar(M) and not np.isscalar(z):
        bias_array = np.zeros([len(z), len(M)])
        for i in range(len(z)):
            bias_array[i] = bias.haloBias(M,z[i], mdef, model)

        return bias_array

    b  = bias.haloBias(M,z, mdef, model)
    return b
    

def Linear_Power_Spectrum(k_array,z):
    """
    Returns the linear matter power spectrum
    """

    if not np.isscalar(z):
        powspec = np.zeros([len(z), len(k_array)])
        for i in range(len(z)):
            powspec[i] = cosmo.matterPowerSpectrum(k_array, z[i])

        return powspec

    ps = cosmo.matterPowerSpectrum(k_array, z)
    return ps

def P_two_halo(r_array, r_scale, M500, z = cluster_z):

    k_array = np.logspace(-3,1,100)

    M_dummy = np.logspace(11, 16, 100)
    HMF = HaloMassFunction(M_dummy/h, z)
    bias = halo_bias(M_dummy/h, z)
    conc = HaloConcentration(M_dummy/h, z)
    rs_dummy = scale_radius(z, conc, M_dummy/h)
    r_dummy = np.logspace(-3,1,100)
    print(rs_dummy)
    x = np.outer(1/rs_dummy, r_dummy)
    Pressure_profile = Universal_Pressure_Profile(x, M_dummy, z)
    FTPP = Fourier_Transform(Pressure_profile, r_dummy, k_array)   #This fourier transform will be in units (J/m^3) * (Mpc^3)
    coeff = HMF * bias
    coeff = coeff[:,np.newaxis]
    integrand = coeff * FTPP
    integral = trapezoid(integrand, M_dummy, axis = 1)
    linPowSpec = Linear_Power_Spectrum(k_array/h, z)
    postfac = linPowSpec * integral
    bias = halo_bias(M500,z)
    hyPowSpec = np.outer(bias, postfac)
    twohalo = Inverse_Fourier_Transform(hyPowSpec, k_array, r_array)   #units of hyPowSpec are (J/m^3) * Mpc^3
    return twohalo


def scale_radius(z, conc_500, M500):
    """
    Returns scale radius for a given mass and concentration of a halo. The mass should be in units Msol/h
    """
    rho_cr = scale_factor**3 * cosmo.rho_c(z)/(1000*h)**3  #units M_sol/h/Mpc^3
    r500 = (3 * M500/(500 * 4*np.pi * rho_cr))**(1/3)   #Mpc
    rs = r500/conc_500
    return rs

def Fourier_Transform(f_array, r_array, k_array = 0):
    if np.isscalar(k_array) and k == 0:
        k_cutoff = 1e4
        k_array = np.logspace(-3, 3, 1e5) 

    if f_array.ndim != 1:
        f_array_broadcast = np.broadcast_to(f_array, [len(k_array), *np.shape(f_array)])
        f_array_broadcast = np.moveaxis(f_array_broadcast, 0, -2)

    else:
        f_array_broadcast = np.broadcast_to(f_array, [len(k_array), len(r_array)])

    kr_array = np.outer(k_array, r_array)
    r_array_broadcast = np.broadcast_to(r_array, [len(k_array), len(r_array)])
    prefac = 4 * np.pi * r_array_broadcast**2 * np.sin(kr_array)/kr_array 
    integrand = prefac * f_array_broadcast
    integral = trapezoid(integrand, r_array, axis = -1)
    return integral

def Inverse_Fourier_Transform(f_array, k_array = 0, r_array = 0):
    temp = Fourier_Transform(f_array, k_array, r_array)
    IFT = temp/(2*np.pi)**3
    return IFT


