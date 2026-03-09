from astropy.io import fits
from astropy.table import Table
from astropy.stats import sigma_clip
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math
import os
import warnings
from astropy.visualization import ZScaleInterval, ImageNormalize
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from mayavi import mlab

#constants in ergs
sol_lum = 3.826e33 # ergs s^-1
epsilon = 0.95
eta = 1.2
eta_unc = 0.2
sb = 5.67e-5 #erg cm^-2 s^-1 K^-4
pi = math.pi
c = 2.998e+10 #cm s^-1
wave = 4.618e-4 #cm
h = 6.6261e-27 #erg s
kb = 1.380649e-16 #erg K^-1
freq = c/wave
a = 0.10
au = 1.496e13 #1 au to cm
dx = 0.05
dy = 0.05

# things to define 
wavelengths_um = np.linspace(2, 50, 500)       # μm
wavelengths_cm = wavelengths_um * 1e-4         # cm
freq_range_cm = c/(np.array(wavelengths_cm))

os.chdir('/Users/karkarm/Desktop/research/asteroids')
plot_dir = '/Users/karkarm/Desktop/research/asteroids/plots/curves'
fits_plot_dir = '/Users/karkarm/Desktop/research/asteroids/plots/fits_photometry'
os.makedirs(fits_plot_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

#creating empty arrays to store the values that are grabbed from the for loop that iterates through the names in the csv file
circle_avgs = []
ring_avgs = []
stddevs = []
diffs = []
fluxes = []
fluxes_unc = []
corr_fluxes = []
corr_fluxes_unc = []
alphas = []
temps = []
temps_unc = [] 
albedos = []
diameters = []
diameters_unc = []
corr_diameters = []
corr_diameters_unc = []
model_fluxes = []
model_fluxes_unc = []
geos = []
corr_factors = []
valid_names = []
wise = pd.read_csv('mpec_list_verified.csv')
names = wise['NAME_FULL'].values

#warnings were annoying me and congesting the terminal
import warnings
from astropy.utils.exceptions import AstropyUserWarning
warnings.simplefilter("ignore", category=AstropyUserWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide")
warnings.filterwarnings("ignore", message="overflow encountered in scalar power")

def planck(wavelength_cm, T, T_err):
    term1 = (2 * h * c**2) / (wavelength_cm**5)  # erg / s / cm^2 / steradian / cm
    term2 = 1 / (np.exp(h * c / (wavelength_cm * kb * T)) - 1)
    result = term1 * term2 * np.pi
    partial_planck = term1 * np.pi * ((np.exp(h * c / (wavelength_cm * kb * T)) - 1)**(-2)) * np.exp(h * c / (wavelength_cm * kb * T)) * ((h*c)/(wavelength_cm * kb * (T**2)))
    result_err = np.sqrt((partial_planck**2)*(T_err**2))
    return result, result_err # returns in ergs/s/cm^2/cm

def produceflux(mu, t_sunpt, t_sunpt_err, freq, f_diff_erg, f_diff_erg_unc):
    wavelength = c / freq  # cm

    hnuktss = (h * freq) / (kb * t_sunpt)
    hnuktss_err = np.abs(hnuktss) * (t_sunpt_err / t_sunpt)
    flux_factor, flux_factor_err = integrate_flux(mu, t_sunpt, t_sunpt_err,
                                                  hnuktss, hnuktss_err)

    f_diff_erg_lambda = (f_diff_erg * c) / (wavelength**2)
    f_diff_erg_lambda_unc = (f_diff_erg_unc * c) / (wavelength**2)

    flux_cm = flux_factor * f_diff_erg_lambda
    flux_cm_unc = flux_cm * np.sqrt(
        (f_diff_erg_lambda_unc / f_diff_erg_lambda)**2 +
        (flux_factor_err / flux_factor)**2
    )

    flux_um = flux_cm / 1e4
    flux_um_unc = flux_cm_unc / 1e4

    return flux_cm, flux_cm_unc, flux_um, flux_um_unc


def plot_combined(t_sunpt, integrated_flux, integrated_flux_unc, neatmcurve_data, neatmcurve_unc,  name, diameter, diameter_unc, distance,
                  data, center_x, center_y, rad1, rad2, dobs_corr_km, geo_dist, sun_dist, plot_dir, mugrid):

    fig = plt.figure(figsize=(16, 4))  # width x height
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.5, 2], wspace=0.25)
    
    ax0 = fig.add_subplot(gs[0])
    norm = ImageNormalize(data, interval=ZScaleInterval())
    im = ax0.imshow(data, origin='lower', cmap='gray', norm=norm)
    plt.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label="Counts")

    circle_patch = plt.Circle((center_x, center_y), rad1, color='red', fill=False, lw=2, label='Aperture')
    ring_patch = plt.Circle((center_x, center_y), rad2, color='blue', fill=False, lw=2, linestyle='--', label='Background Annulus')
    ax0.add_patch(circle_patch)
    ax0.add_patch(ring_patch)
    short_name = name.split("_")[0]
    date = name.split("_")[1]
    ax0.set_title(f"{short_name} at MJD {date}")
    ax0.set_xlabel("X pixel")
    ax0.set_ylabel("Y pixel")
    ax0.legend(loc="lower right", fontsize=9)

    ax0.text(0.05, 0.92, f"Diameter ≈ {dobs_corr_km:.3f} km", transform=ax0.transAxes,
             fontsize=9, color="white", ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.5))
    ax0.text(0.05, 0.84, f"Geocentric Distance ≈ {(geo_dist/au):.2f} au", transform=ax0.transAxes,
             fontsize=9, color="white", ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.5))
    ax0.text(0.05, 0.76, f"Heliocentric Distance ≈ {sun_dist/au:.2f} au", transform=ax0.transAxes,
             fontsize=9, color="white", ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.5))
    
    ax1 = fig.add_subplot(gs[1])

    planck_flux_cm = planck(wavelengths_cm, t_sunpt, t_sunpt_err)[0]
    planck_flux_um = planck_flux_cm / 1e4           # per μm
    scaling = (diameter**2) / (4 * distance**2)
    scaling_unc = (diameter / (2 * distance**2)) * diameter_unc

    ax1.fill_between(wavelengths_um,
                     planck_flux_um * (scaling - scaling_unc),
                     planck_flux_um * (scaling + scaling_unc),
                     color='blue', alpha=0.2, label='Scaling uncertainty')
    ax1.plot(wavelengths_um, planck_flux_um*scaling, color='blue', lw=1.5, label=f'Planck Curve (T={t_sunpt:.1f} K)')

    ax1.errorbar(4.618, integrated_flux, yerr=integrated_flux_unc,
                 fmt='o', color='red', markersize=8,
                 label=f'Observed: {integrated_flux:.2e} ± {integrated_flux_unc:.1e}')
    ax1.axvline(x=4.618, color='gray', linestyle=':', label='Observed λ = 4.618 μm')

    ax1.fill_between(wavelengths_um,
                      np.array(neatmcurve_data) - np.array(neatmcurve_unc),
                      np.array(neatmcurve_data) + np.array(neatmcurve_unc),
                      color='orange', alpha=0.3, label='NEATM Uncertainty')
    ax1.plot(wavelengths_um, neatmcurve_data,
              color='orange', lw=1.5, label='NEATM Model Curve')

    ax1.set_xlabel('Wavelength (μm)')
    ax1.set_ylabel('Spectral Flux (erg/s/cm²/μm)')
    ax1.set_yscale('log')
    ax1.set_title('Model Validation')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=9.5)

    axins = ax1.inset_axes([0.175, 0.025, 0.37, 0.37])  # left, bottom, width, height

    im2 = axins.imshow(
        mugrid,
        origin="lower",
        aspect="auto",
        cmap="inferno_r"
    )

    axins.set_xticks([])
    axins.set_yticks([])
    axins.set_title("NEO Surface Lighting", fontsize=9)

    plot_path = os.path.join(plot_dir, f'2p{name}.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

def integrate_flux(mu, t_sunpt, t_sunpt_err, hnuktss, hnuktss_err):
    mu_sun = mu[mu > 0]
    if hnuktss > 0:
        xmu = hnuktss / mu_sun**0.25
        xmu_err = hnuktss_err / mu_sun**0.25
        flux = np.where(xmu < 70, 1.0 / (np.exp(xmu) - 1.0), 0.0)
        dflux_dxmu = np.exp(xmu) / (np.exp(xmu) - 1.0)**2
        flux_err = np.where(xmu < 70, dflux_dxmu * xmu_err, 0.0)

    else:
        temps = t_sunpt * mu_sun**0.25
        temps_err = t_sunpt_err * mu_sun**0.25
        flux = temps**4
        flux_err = (4*temps**3)*(temps_err)

    result = (np.sum(flux * mu_sun) * dx * dy) / math.pi
    result_err = np.sqrt(np.sum((mu_sun * flux_err)**2))*((dx*dy)/math.pi)
    return result, result_err

def get_mu_grid(alpha):
    theta = np.arange(0, math.pi/2, dx)
    phi = np.arange(0, 2*math.pi, dy)
    theta_grid, phi_grid = np.meshgrid(theta, phi)

    nx = np.sin(theta_grid) * np.cos(phi_grid)
    ny = np.sin(theta_grid) * np.sin(phi_grid)
    nz = np.cos(theta_grid)

    s_hat = np.array([math.sin(alpha), 0, math.cos(alpha)])

    mu_grid = nx * s_hat[0] + ny * s_hat[1] + nz * s_hat[2]
    return mu_grid

#some of the fits files have erroneous extrema
def replace_extrema(array, sigma):
    valid = array[~np.isnan(array) & ~np.isinf(array)]
    if len(valid) > 0:
        clipped = sigma_clip(array, sigma=sigma, maxiters=5) #makes a mask that identifies outliers that are greater than 5 sigma in array
        valid = array[~clipped.mask] # finds valid values in the array
        mean_valid = np.mean(valid) #going to use to replace the extrema that we identified
        clipped_data = np.copy(array) #makes a copy of the original array that we fed into the function
        clipped_data[clipped.mask] = mean_valid  # Replace only the extreme values, aka the clipped.mask with mean_valid aka mean of the valid values
        return clipped_data

def slice(data, diameter, centerx, centery, xval, yval):
    radius = diameter/2
    dist_within = np.sqrt((xval - centerx)**2 + (yval - centery)**2)
    circle = dist_within <= radius
    circleslice = replace_extrema(data[circle], sigma=3)
    circleavg = np.mean(circleslice)
    innertotal = sum(circleslice)

    return circleavg, innertotal

ast_star_names = {
    "s2018 PL9_58448.15", "s2021 BM3_59081", "s2021 PT_59446.99", "s2022 UE28_60046.39",
    "s2023 HB7_60115.55", "s2023 ME2_60157.63", "s2018 CQ1_58153.23", "s2014 OT111_56852.67"
}
star_corrections = {}

for name in names:
    try:
        os.chdir('/Users/karkarm/Desktop/research/asteroids/verified_fits')
        name = str(name)
        file_name = name + '.fits'
        obj_type = wise.loc[wise['NAME_FULL'] == name, 'TYPE'].values[0]  # 'STR' or 'AST'
        sun_dist = (wise.loc[wise['NAME_FULL'] == name, 'M_SUN_DIST'].values[0])*au
        geo_dist = (wise.loc[wise['NAME_FULL'] == name, 'M_GEO_DIST'].values[0])*au
        mag = (wise.loc[wise['NAME_FULL'] == name, 'H'].values[0])
        frameno = (wise.loc[wise['NAME_FULL'] == name, 'FRAMECT'].values[0])

        with fits.open(file_name) as grabfits:
            hdu = grabfits[0]
            data = hdu.data
            header = hdu.header

            #grab some information from header; 1 = ra, 2 = dec; crota2 is the rotation of probably declination
            ra = header['CRVAL1']
            dec = header['CRVAL2']
            ra_delt = header['CDELT1']
            dec_delt = header['CDELT2']
            band = header['BAND']
            date = header['DATE']
            magzp = header['MAGZP']
            rotation = header['CROTA2']

            #convert the delt to find out the size of each pixel, which should be one arcsecond for each pixel
            ra_value = abs(ra_delt*3600)
            dec_value = abs(dec_delt*3600)
            
            #finding shape of the fits file in order to determine indices of the entries
            shape = data.shape
            yval, xval = np.indices(shape)

            # get the 15 degree slice in the middle of the image using the flat arrays and circular calculations
            height, width = shape
            #MUCH MUCH BETTER AT 15 AND 30
            diam1 = 16
            rad1 = diam1/2
            center_x = width // 2
            center_y = height // 2
            dist_within = np.sqrt((xval - center_x)**2 + (yval - center_y)**2)

            circle = dist_within <= rad1
            circleslice = data[circle]

            #diam2 = MUCH MUCH BETTER AT 16 for diam1 AND 32 for diam2
            diam2 = 32
            rad2 = diam2/2
            ring = (dist_within > rad1) & (dist_within <= rad2)
            ringslice = data[ring]

            circleslice = replace_extrema(circleslice, sigma=7)
            ringslice = replace_extrema(ringslice, sigma=3)

            innertotal = sum(circleslice)
            outertotal = sum(ringslice)
            circleavg = np.mean(circleslice)
            ringavg = np.mean(ringslice)            

            #turn the data flat in order to be able to run it in topcat/any other table manipulator, this is separate from slice handling and such
            flat_data = data.flatten()
            xval_flat = xval.flatten()
            yval_flat = yval.flatten()
            onedval = Table(data={'x_literal': xval_flat, 'y_literal': yval_flat, 'Data Value': flat_data})
            flat_table = 'f_'+file_name
            flat_destination = os.path.join('/Users/karkarm/Desktop/research/asteroids/flat_fits', flat_table)
            onedval.write(flat_destination, format='fits', overwrite=True)
            
            #getting standard deviation for each photo
            topleftx= (center_x - (center_x//2))
            toplefty=(center_y + (center_y//2))
            bottomleftx=topleftx
            bottomlefty=(center_y - (center_y//2))
            toprightx=(center_x + (center_x//2))
            toprighty=toplefty
            bottomrightx=toprightx
            bottomrighty=bottomlefty

            topleftavg = slice(data,15,topleftx,toplefty,xval,yval)[0]
            toprightavg = slice(data,15,toprightx,toprighty,xval,yval)[0]
            bottomleftavg = slice(data,15,bottomleftx,bottomlefty,xval,yval)[0]
            bottomrightavg = slice(data,15,bottomrightx,bottomrighty,xval,yval)[0]
            corneravgs = [topleftavg,toprightavg,bottomleftavg,bottomrightavg]
            cornermean = np.mean(corneravgs)
            deviation_tl = (topleftavg - cornermean)**2
            deviation_tr = (toprightavg - cornermean)**2
            deviation_bl = (bottomleftavg - cornermean)**2
            deviation_br = (bottomrightavg - cornermean)**2
            deviations = [deviation_tl,deviation_tr,deviation_bl,deviation_br]
            variance = np.mean(deviations)
            stddev = math.sqrt(variance) #got the standard deviation for each diff - now we just need to follow and propagate
            ap_sum = np.sum(circleslice)
            bg_mean = np.mean(ringslice)
            diff = ap_sum - (bg_mean * np.sum(circle))  
            # net counts, the total counts of the circle minus the number of pixels in the circle multiplied by the average ring pixel

            valid_names.append(name)
            circle_avgs.append(circleavg)
            ring_avgs.append(ringavg)
            stddevs.append(stddev)
            diffs.append(diff)

            #flux measurements now, height of the various parts of the three sides of the triangle (geo, sun, and 1 au distances) doesnt matter 
            fsunpt = (sol_lum*(1-a))/(4*pi*(sun_dist**2))
            t_sunpt = (fsunpt/(eta*epsilon*sb))**(1/4)
            part_t_sunpt = -(1/4)*((fsunpt/(eta*epsilon*sb))**(-3/4))*(fsunpt/((eta**2)*epsilon*sb))
            t_sunpt_err = np.sqrt((part_t_sunpt**2)*(eta_unc**2))
            a_side = au
            b_side = geo_dist
            c_side = sun_dist
            alpha = (math.acos((b_side**2 + c_side**2 - a_side**2)/(2*b_side*c_side))) # use this to find alpha
            # can get alpha from an ephemeris program #
            alphas.append(alpha)
            temps.append(t_sunpt)
            temps_unc.append(t_sunpt_err)

            mu = get_mu_grid(alpha)

            #### key step - the flux factor is still unitless, so to get it into a flux value, we multiply by diff after converting it to flux units using 
            # the zero point magnitude that we can grab from the fits header

            mcal = -2.5*np.log10(diff) + magzp
            partial_mcal = ((-2.5)/((np.log(10))*diff))
            mcal_unc = np.sqrt((partial_mcal**2)*(stddev**2))

            f_diff_jy = 171.787 * 10**(-0.4 * mcal)
            partial_jy = 171.787 * (-0.4*np.log(10)*(10**(-0.4*mcal)))
            f_diff_jy_unc = np.sqrt((partial_jy**2)*(mcal_unc**2))

            f_diff_erg = f_diff_jy * 1e-23  # erg/s/cm²/Hz
            f_diff_erg_unc = f_diff_jy_unc * 1e-23

            flux_obs, flux_obs_err, flux_um, flux_um_unc = produceflux(mu, t_sunpt, t_sunpt_err, freq, f_diff_erg, f_diff_erg_unc)
            fluxes.append(flux_obs)
            fluxes_unc.append(flux_obs_err)

            # produce NEATM model curve values using range of frequencies in cgs from 0 to 50 microns
            fluxes_neatm = []
            fluxes_neatm_unc = []
            for freq_val in freq_range_cm:
                flux_neatm = produceflux(mu, t_sunpt, t_sunpt_err, freq_val, f_diff_erg, f_diff_erg_unc)[2]
                flux_neatm_unc = produceflux(mu, t_sunpt, t_sunpt_err, freq_val, f_diff_erg, f_diff_erg_unc)[3]
                fluxes_neatm.append(flux_neatm)
                fluxes_neatm_unc.append(flux_neatm_unc)

            # APERTURE CORRECTION USING STAR PHOTOMETRY AND KNOWN MAGNITUDES - DONT NEED TO DO THIS FOR MODEL FLUXES
            # first, get correction for each star using the zero point magnitude
            # Determine correction factor
            if obj_type == 'STR' and name in ast_star_names:
                H_mag = wise.loc[wise['NAME_FULL'] == name, 'H'].values[0]
                mcal = -2.5*np.log10(diff) + magzp
                correction_factor = 10**(-0.4 * (H_mag - mcal)) 
                base_name = name[1:].split('_')[0]  # removes the 's' and everything after '_'
                star_corrections[base_name] = correction_factor
                factor = correction_factor

            else:
                # For asteroids: use average correction if star_corrections is not empty, else 1.0
                avg_correction = np.mean(list(star_corrections.values())) if len(star_corrections) > 0 else 1.0
                factor = avg_correction

            corr_factors.append(factor)

            # apply correction
            if flux_obs is not None:
                corrected_flux = flux_obs * factor
                corrected_flux_unc = flux_obs_err * factor

            else:
                corrected_flux = None
                corrected_flux_unc = None

            corr_fluxes.append(corrected_flux)
            corr_fluxes_unc.append(corrected_flux_unc)            
            ####### END APERTURE CORRECTION

            # Model flux and diameter calculation for an asteroid 1 au from the earth, with same distance from sun
            d_model = 1e5  # 1 km in cm
            fsunpt_model = (sol_lum * (1 - a)) / (4 * pi * sun_dist**2)
            t_sunpt_model = (fsunpt_model / (eta * epsilon * sb)) ** 0.25
            part_t_sunpt_model = -(1/4)*((fsunpt_model/(eta*epsilon*sb))**(-3/4))*(fsunpt_model/((eta**2)*epsilon*sb))
            t_sunpt_model_err = np.sqrt((part_t_sunpt_model**2)*(eta_unc**2))

            hnuktss_model = (h * freq) / (kb * t_sunpt_model)
            hnuktss_model_err = np.sqrt((((-h*freq)/(kb*(t_sunpt_model**2)))**2)*(t_sunpt_model_err**2))

            mu_model = get_mu_grid(alpha)

            model_flux = integrate_flux(mu_model, t_sunpt_model, t_sunpt_model_err,  hnuktss_model, hnuktss_model_err)[0]
            model_flux_err = integrate_flux(mu_model, t_sunpt_model, t_sunpt_model_err, hnuktss_model, hnuktss_model_err)[1]

            B_lambda_model, B_lambda_model_err = planck(wave, t_sunpt_model, t_sunpt_model_err)

            # multiplying our model fluxes achieved with integration by our planck function results
            flux_model = model_flux * epsilon * B_lambda_model * (math.pi * (d_model / 2)**2) / (geo_dist**2)
            partial_model_flux = epsilon * B_lambda_model * (math.pi * (d_model / 2)**2) / (geo_dist**2)
            partial_model_B_lambda = model_flux * epsilon * (math.pi * (d_model / 2)**2) / (geo_dist**2)
            flux_model_err = np.sqrt(((partial_model_flux**2)*(model_flux_err**2))+((partial_model_B_lambda**2)*(B_lambda_model_err**2))) # NEW ROW
            model_fluxes.append(flux_model)
            model_fluxes_unc.append(flux_model_err)

            dobs = d_model * np.sqrt((flux_obs / flux_model)*(geo_dist/au))
            partial_obs = d_model * np.sqrt(geo_dist/au) * (1/2)*((flux_obs / flux_model)**(-1/2)) * (1/flux_model)
            partial_model = d_model * np.sqrt(geo_dist/au) * (1/2)*((flux_obs / flux_model)**(-1/2)) * (-flux_obs/(flux_model**2))
            dobs_unc = np.sqrt(((partial_obs**2)*(flux_obs_err**2)) + ((partial_model**2)*(flux_model_err**2)))

            dobs_corr = d_model * np.sqrt((corrected_flux / flux_model)*(geo_dist/au))
            partial_obs_corr = d_model * np.sqrt(geo_dist/au) * (1/2)*((corrected_flux / flux_model)**(-1/2)) * (1/flux_model)
            partial_model_corr = d_model * np.sqrt(geo_dist/au) * (1/2)*((corrected_flux / flux_model)**(-1/2)) * (-corrected_flux/(flux_model**2))
            dobs_corr_unc = np.sqrt(((partial_obs_corr**2)*(corrected_flux_unc**2)) + ((partial_model_corr**2)*(flux_model_err**2)))

            dobs_corr_km = dobs_corr / 1e5  # convert to km
            dobs_corr_unc_km = dobs_corr_unc/1e5

            diameters.append(dobs/1e5)
            diameters_unc.append(dobs_unc/1e5)
            corr_diameters.append(dobs_corr_km)
            corr_diameters_unc.append(dobs_corr_unc_km)
            geos.append(geo_dist)

            #take flux_obs_um, t_sunpt, dobs_corr etc, which is in erg/s/cm^2/μm, and plug it and its uncertainty into plotting function, along with photometry
            # plotting function
            if obj_type == 'AST':
                plot_combined(t_sunpt, flux_um, flux_um_unc, fluxes_neatm, fluxes_neatm_unc, name, dobs_corr, dobs_corr_unc, geo_dist,
                    data, center_x, center_y, rad1, rad2, dobs_corr_km, geo_dist, sun_dist, plot_dir, mu)

            #get albedo of the object using the magntiude, diameter
            albedo = (((1329)*((10**((-mag)/5))))/dobs_corr_km)**2
            albedo_partial = (-2*albedo)/dobs_corr_km
            albedo_err = np.sqrt((albedo_partial**2)*(dobs_corr_unc_km**2))

    except FileNotFoundError:
        print('There is no file named ' + file_name)
        circle_avgs.append(None)
        ring_avgs.append(None)
        stddevs.append(None)
        diffs.append(None)
        fluxes.append(None)
        fluxes_unc.append(None)
        corr_fluxes.append(None)
        corr_fluxes_unc.append(None)
        temps.append(None)
        temps_unc.append(None)
        alphas.append(None)
        diameters.append(None)
        diameters_unc.append(None)
        corr_diameters.append(None)
        corr_diameters_unc.append(None)
        model_fluxes.append(None)
        model_fluxes_unc.append(None)
        geos.append(None)
        corr_factors.append(None)

# adding the new values to the csv
wise['CIRCLE_AVG'] = circle_avgs
wise['RING_AVG'] = ring_avgs
wise['STDDEV'] = stddevs
wise['DIFF'] = diffs
wise['OBJ_FLUX'] = fluxes
wise['OBJ_FLUX_UNC'] = fluxes_unc
wise['OBJ_FLUX_CORR'] = corr_fluxes
wise['OBJ_FLUX_CORR_UNC'] = corr_fluxes_unc
wise['SS_TEMP'] = temps
wise['SS_TEMP_UNC'] = temps_unc
wise['ALPHA'] = alphas
wise['DIAMETER'] = diameters
wise['DIAMETER_UNC'] = diameters_unc
wise['DIAMETER_CORR'] = corr_diameters
wise['DIAMETER_CORR_UNC'] = corr_diameters_unc
wise['MODEL_FLUX'] = model_fluxes
wise['MODEL_FLUX_UNC'] = model_fluxes_unc
wise['GEO_DIST'] = np.array(geos) / au
wise['CORR_FACTOR'] = corr_factors
wise.to_csv('/Users/karkarm/Desktop/research/asteroids/mpec_list_verified.csv', index=False)

###################### PLOT MAKING YAY #########################
################### AND ######################################
############# NEW CSV FOR TABLE MAKING IN PAPER #############

# MAKE CSV FOR GOOD PHOTOS - SORTED BY EYE
# filter down to just those asteroids

cols_to_keep = [
    "NAME_FULL", "OBJ_FLUX_CORR", "DIAMETER_CORR", "DIAMETER_CORR_UNC", "ALPHA", "GEO_DIST", "CORR_FACTOR", "H", "FRAMECT", "AVGSKYSPEED"
]

selected_asteroids = wise[cols_to_keep]
selected_asteroids = selected_asteroids.copy()

selected_asteroids = selected_asteroids.apply(
    lambda col: col.map(lambda x: float(f"{x:.3e}") if abs(x) < 1e-2 and isinstance(x, (int, float)) else round(x, 3))
    if np.issubdtype(col.dtype, np.number) else col
)
selected_asteroids.loc[:, "NAME"] = selected_asteroids["NAME_FULL"].str.split("_").str[0]
selected_asteroids.loc[:, "MJD"] = selected_asteroids["NAME_FULL"].str.split("_").str[1]

# save to new csv
output_path = "/Users/karkarm/Desktop/research/asteroids/selected_asteroids.csv"
selected_asteroids.to_csv(output_path, index=False)

asteroids_avg = selected_asteroids.groupby("NAME", as_index=False).agg({
    "DIAMETER_CORR": "mean"
})

# HISTOGRAM - DIAMETER
plt.figure(figsize=(7,5))
plt.hist(asteroids_avg['DIAMETER_CORR'].dropna(), bins=10, edgecolor='black', alpha=0.7)
plt.xlabel("Corrected Diameter (km)")
plt.ylabel("Count")
plt.title("Histogram of Corrected Diameters (Degenerate Asteroids Averaged)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('/Users/karkarm/Desktop/research/asteroids/plots/histogram_1.png', bbox_inches='tight')
plt.close()

colors = plt.cm.tab20.colors
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

#DIAMETER vs GEOCENTRIC DISTANCE 
for i, (name, group) in enumerate(selected_asteroids.groupby("NAME")):
    if len(group) > 1:
        ax1.errorbar(group["GEO_DIST"], group["DIAMETER_CORR"], 
                     yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, 
                     color=colors[i % len(colors)], label=name)
        ax1.plot(group["GEO_DIST"], group["DIAMETER_CORR"], 
                 linestyle='-', linewidth=1, alpha=0.5, color=colors[i % len(colors)])
    else:
        ax1.errorbar(group["GEO_DIST"], group["DIAMETER_CORR"], 
                     yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, color='black')

# --- Robust quadratic fit ---
x = selected_asteroids["GEO_DIST"].values.reshape(-1, 1)
y = selected_asteroids["DIAMETER_CORR"].values
mask = np.isfinite(x.flatten()) & np.isfinite(y)
x, y = x[mask], y[mask]

model = make_pipeline(PolynomialFeatures(2), HuberRegressor())
model.fit(x, y)

x_fit = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
y_fit = model.predict(x_fit)
ax1.plot(x_fit, y_fit, color="red", lw=2, linestyle='--', label="Robust Quadratic Fit")

# --- Labels, legend, etc. ---
ax1.set_xlabel("Geocentric Distance (au)")
ax1.set_ylabel("Corrected Diameter (km)")
ax1.set_title("Diameter vs Geocentric Distance")

# --- Legend ---
singular_handle = Line2D([0], [0], marker='o', color='black', linestyle='', 
                         markersize=6, label="Singular NEOs")
handles, labels = ax1.get_legend_handles_labels()
handles.append(singular_handle)
labels.append("Singular Asteroids")
ax1.legend(handles, labels, loc='lower right', fontsize=9)

# inset plot
axins = ax1.inset_axes([0.175, 0.55, 0.37, 0.37]) 
for i, (name, group) in enumerate(selected_asteroids.groupby("NAME")):
    if len(group) > 1:
        axins.errorbar(group["GEO_DIST"], group["DIAMETER_CORR"], 
                       yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, 
                       color=colors[i % len(colors)])
        axins.plot(group["GEO_DIST"], group["DIAMETER_CORR"], 
                   linestyle='-', linewidth=1, alpha=0.5, color=colors[i % len(colors)])
    else:
        axins.errorbar(group["GEO_DIST"], group["DIAMETER_CORR"], 
                       yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, color='black')
x1, x2 = 0, 0.3
y1, y2 = 0, 0.025
axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)

# PANEL 2 - DIAMETER VS H
for i, (name, group) in enumerate(selected_asteroids.groupby("NAME")):
    if len(group) > 1:
        ax2.errorbar(group["H"], group["DIAMETER_CORR"], 
                     yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, 
                     color=colors[i % len(colors)])
        ax2.plot(group["H"], group["DIAMETER_CORR"], 
                 linestyle='-', linewidth=1, alpha=0.5, color=colors[i % len(colors)])
    else:
        ax2.errorbar(group["H"], group["DIAMETER_CORR"], 
                     yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, color='black')

x = selected_asteroids["H"].values.reshape(-1, 1)
y = selected_asteroids["DIAMETER_CORR"].values
mask = np.isfinite(x.flatten()) & np.isfinite(y)
x, y = x[mask], y[mask]
model.fit(x, y)
x_fit = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
y_fit = model.predict(x_fit)
ax2.plot(x_fit, y_fit, color="red", lw=2, linestyle='--', label="Robust Quadratic Fit")

ax2.set_xlabel("Absolute Magnitude (H)")
ax2.set_title("Diameter vs Absolute Magnitude")
ax2.invert_xaxis()  

axins2 = ax2.inset_axes([0.175, 0.55, 0.37, 0.37]) 
for i, (name, group) in enumerate(selected_asteroids.groupby("NAME")):
    if len(group) > 1:
        axins2.errorbar(group["H"], group["DIAMETER_CORR"], 
                       yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, 
                       color=colors[i % len(colors)])
        axins2.plot(group["H"], group["DIAMETER_CORR"], 
                   linestyle='-', linewidth=1, alpha=0.5, color=colors[i % len(colors)])
    else:
        axins2.errorbar(group["H"], group["DIAMETER_CORR"], 
                       yerr=group["DIAMETER_CORR_UNC"], fmt='o', capsize=4, color='black')
x1_2, x2_2 = 17, 25
y1_2, y2_2 = -0.1, 0.4
axins2.set_xlim(x1_2, x2_2)
axins2.set_ylim(y1_2, y2_2)
axins2.invert_xaxis()  

fig.suptitle("NEATM-Derived Diameter Relationships", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/Users/karkarm/Desktop/research/asteroids/plots/disdiam2p.png', 
            bbox_inches='tight', dpi=300)
plt.close()

