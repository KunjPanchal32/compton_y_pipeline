import config

#Cosmology
cosmo   = config.cosmo
H0      = config.H0 #km/s/Mpc
Omega_m = config.Omega_m
h       = config.h
pi      = config.pi

#Cluster Properties
P0           = config.P0_Nagai
alpha        = config.alpha_Nagai
beta         = config.beta_Nagai
gamma        = config.gamma_Nagai
Mass_factor  = config.Msol_to_kg 

P0_arn       = config.P0_arn
alpha_arn    = config.alpha_arn
beta_arn     = config.beta_arn
gamma_arn    = config.gamma_arn
alpha_p_arn  = config.alpha_p_arn



def P500_Arnaud(mass_500, z):
    prefac = 2.64 * 1e-13 * (H0/70)**2
    mass_evolution = (mass_500*H0/(70*3*1e14))**(2/3)
    norm = prefac * mass_evolution * (cosmo.Ez(z)**(8/3))
    return norm


def UPP_Arnaud(x, mass_500, z, P0=P0_arn, alpha = alpha_arn, beta=beta_arn, gamma=gamma_arn, alpha_p = alpha_p_arn, vary_beta_p = 1):
    """
    Returns Pressure of ICM using the universal pressure profile as reported in Arnaud et al 2010. See arxiv : 0910.1234
    x        : r/rs where rs is scale radius
    mass_500 : M500c in Msol/h
    """

    scaled_profile = P0/((x**gamma)*(1 + x**alpha)**((beta - gamma)/alpha))

    if vary_beta_p:
        beta_p = 0.10 - (alpha_p + 0.1)*(((2*x)**3)/(1 + (2*x)**3))
    else:
        beta_p = 0

    mass_evolution = (mass_500*H0/(70*3*1e14))**(alpha_p + beta_p)
    P500 = P500_Arnaud(mass_500, z)
    pressure = P500 * mass_evolution * scaled_profile     #THIS IS TOTAL GAS PRESSURE, NOT ELECTRON PRESSURE. 
    return pressure

    
def Pressure_norm(mass_500, z):
    prefac = 1.45 * 1e-12   #J/m^3
    mass_evolution = (mass_500/1e15)**(2/3)
    norm = prefac * mass_evolution * (cosmo.Ez(z)**(8/3))
    return norm


def Universal_Pressure_Profile(x, mass_500, z , P0=P0, alpha = alpha, beta=beta, gamma=gamma):
    """
    Returns Pressure of ICM using the universal pressure profile. See arxiv : 0703661
    x : r/rs where rs is scale radius
    mass_500 : M500c in Msol/h
    """
    
    unnorm_pressure = P0/(x**gamma * (1 + (x**alpha))**((beta - gamma)/ alpha))
    norm = Pressure_norm(mass_500, z)  #J/m^3
    pressure = norm * unnorm_pressure  #THIS IS TOTAL PRESSURE, NOT ELECTRON PRESSURE  
    return pressure


def scale_radius(z, conc_500, M500):
    """
    Returns scale radius for a given mass and concentration of a halo. The mass should be in units Msol/h
    """
    rho_cr = scale_factor**3 * cosmo.rho_c(z)/(1000*h)**3  #units M_sol/h/Mpc^3
    r500 = (3 * M500/(500 * 4*pi * rho_cr))**(1/3)   #Mpc
    rs = r500/conc_500
    return rs
