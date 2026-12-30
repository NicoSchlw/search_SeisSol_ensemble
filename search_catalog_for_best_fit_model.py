#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from pathlib import Path
import argparse
from scipy import interpolate
from scipy.signal import correlate, correlation_lags
import numpy as np
import fnmatch
from pyproj import Transformer
from obspy import read
from obspy import read_inventory
from obspy import Trace
from obspy import UTCDateTime
from obspy.signal.filter import bandpass
from functools import lru_cache

parser = argparse.ArgumentParser(
    description="Search the best-fit scenario of the catalog"
)

parser.add_argument(
    "eq_time",
    help="Date and time of the earthquake. String with the following structure: YYYY,MM,DD,HH,MM,SS.S. E.g: '2023,3,9,19,8,6.0'",
)

parser.add_argument(
    "obsdir",
    help="name of the folder in which the waveforms are stored",
)

parser.add_argument(
    "ensemble_dir",
    help="name of the folder in which the scenarios are stored",
)

parser.add_argument(
    "-f",
    "--freq-range",
    nargs=2,
    type=float,
    default=[0.005, 1.0],
    metavar=("FREQMIN", "FREQMAX"),
    help="Bandpass filter range in Hz: freqmin freqmax (default: 0.005 1.0)",
)

parser.add_argument(
    "-m",
    "--misfit",
    choices=["vr", "rms"],
    default="vr",
    help="Misfit metric: 'vr' for variance reduction in %% (default) or 'rms' for RMS misfit",
)

parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed infos")

args = parser.parse_args()
freqmin, freqmax = args.freq_range
if freqmin <= 0 or freqmin >= freqmax:
    parser.error("--freq-range requires 0 < FREQMIN < FREQMAX")


def extractCoordStation(obsdir):
    """Look in the metadata file in obsdir for the station coordinates"""     
    for file in os.listdir(obsdir):
        if "metadata" in file.lower():
            metadata_file = os.path.join(obsdir, file)
            break      
    # Read the metadata file
    inventory = read_inventory(metadata_file)
    # Extract station coordinates
    station_coords = {}
    for network in inventory:
        for station in network:
            station_coords[station.code] = (station.longitude, station.latitude)
    return station_coords


def readSeisSolReceiver(file):
    """READ SeisSol receiver"""
    with open(file) as fid:
        fid.readline()
        variablelist = fid.readline()[11:].split(",")
        variablelist = np.array([a.strip().strip('"') for a in variablelist])
        xsyn = float(fid.readline().split()[2])
        ysyn = float(fid.readline().split()[2])
        zsyn = float(fid.readline().split()[2])
        synth = np.loadtxt(fid)
        # Extract only relevant columns
        selected_vars = ["Time", "v1", "v2", "v3"]
        indices = [i for i, var in enumerate(variablelist) if var in selected_vars]
        synth = synth[:, indices]  # Select columns matching "time", "v1", "v2", "v3"      
    return ([xsyn, ysyn, zsyn], synth)


@lru_cache(maxsize=None) # read and filter each station only once not per scenario
def readObservation(obsdir, station, freqmin, freqmax):
    """READ mseed file"""
    # Look for mseed file for the given station in directory obsdir
    file_obs = []
    for file in os.listdir(obsdir):
        if fnmatch.fnmatch(file, f"*{station}*.mseed"):
            file_obs = file
           # print(f"Found mseed file for station {sta2comp} in directory {obsdir}") 
        
    if len(file_obs) == 0:
        if args.verbose:
            print(f"mseed file not found for station {station} in directory {obsdir}")
        obs_trace = 0
    else:
        obs_trace = read(f"{obsdir}/{file_obs}", format="MSEED")
        # Look in priority for BH channels -> if not available, look for HH -> if not EH
        channel_priority = ["BH*", "HH*", "EH*"]
        for channel_pattern in channel_priority:
            obs_filtered = obs_trace.select(channel=channel_pattern)
            if len(obs_filtered) > 0:
                obs_trace = obs_filtered
                if args.verbose:
                    print(f"Extracting channels {channel_pattern}")
                break  # Stop searching once we find a valid channel group
        # Apply bandpass filtering       
        obs_trace.filter(
               "bandpass", freqmin=freqmin, freqmax=freqmax, corners=2, zerophase=True
               ) 
    return obs_trace

def filterSeisSolReceiver(synth, freqmin, freqmax):
    """Apply the same bandpass filter to SeisSol synthetics as to observations."""
    dt = float(np.mean(np.diff(synth[:, 0])))
    filtered_synth = synth.copy()
    # filter the numpy arrays directly, avoiding the Trace.filter overhead
    for comp in range(3):
        filtered_synth[:, 1 + comp] = bandpass(
            synth[:, 1 + comp], freqmin, freqmax, df=1.0 / dt, corners=2, zerophase=True
        )
    return filtered_synth


def matchStation2Receiver(receiver_coords,station_coords):
    """"Retrieve the station corresponding to a given SeisSol receiver"""   
    transformer = Transformer.from_crs("epsg:32633", "epsg:4326", always_xy=True)
    lon,lat,depth = transformer.transform(receiver_coords[0], receiver_coords[1], receiver_coords[2])   
    sta2comp = []
    for station, coordstat in station_coords.items():
        if (abs(lon - coordstat[0]) < 2e-3) & (abs(lat - coordstat[1]) < 2e-3):
            #print(f"Found matching station: {station}")      
            sta2comp = station
    return sta2comp


def computeMisfit(obs_trace, synth, eq_time, metric="vr", max_shift=5.0):
    component = ["E", "N", "Z"]
    times_obs = []
    data_obs_list = []
    for comp in component:
        tr = obs_trace.select(component=comp)[0]
        times_obs.append(tr.times(reftime=eq_time))
        data_obs_list.append(tr.data)

    time_synth = synth[:, 0]
    t_min = max(time_synth[0], *(t_obs[0] for t_obs in times_obs))
    t_max = min(time_synth[-1], *(t_obs[-1] for t_obs in times_obs))
    valid_t = (time_synth >= t_min) & (time_synth <= t_max)

    time_synth_win = time_synth[valid_t]
    data_synth_list = [synth[valid_t, 1 + i] for i in range(3)]

    obs_shifted_list, synth_aligned_list = correlate_and_shift_waveforms(
        times_obs, data_obs_list, time_synth_win, data_synth_list, max_shift=max_shift
    )

    if metric == "vr":
        return calculate_variance_reduction(obs_shifted_list, synth_aligned_list)

    misfit_comp = 0
    for obs_s, syn_s in zip(obs_shifted_list, synth_aligned_list):
        misfit_comp += calculate_rms_misfit(obs_s, syn_s)
    return misfit_comp


def correlate_and_shift_waveforms(
    times_obs, data_obs_list, time_synth, data_synth_list, max_shift=5.0
):
    """Find one common time shift across all components and shift observations in physical time."""
    dt = float(np.mean(np.diff(time_synth)))
    interp_funcs = [
        interpolate.interp1d(t_obs, d_obs, bounds_error=False, fill_value=0.0)
        for t_obs, d_obs in zip(times_obs, data_obs_list)
    ]
    obs_interp_list = [f(time_synth) for f in interp_funcs]

    lags = correlation_lags(len(time_synth), len(time_synth), mode="full")
    total_corr = np.zeros(len(lags))
    for obs_c, syn_c in zip(obs_interp_list, data_synth_list):
        total_corr += correlate(obs_c, syn_c, mode="full")

    if max_shift is not None:
        max_lag = int(round(max_shift / dt))
        valid = np.abs(lags) <= max_lag
        total_corr = total_corr[valid]
        lags = lags[valid]

    time_shift = lags[np.argmax(total_corr)] * dt
    mask = np.ones(len(time_synth), dtype=bool)
    for t_obs in times_obs:
        mask &= (time_synth + time_shift >= t_obs[0]) & (
            time_synth + time_shift <= t_obs[-1]
        )

    if not np.any(mask):
        return obs_interp_list, data_synth_list

    obs_shifted_list = [f(time_synth[mask] + time_shift) for f in interp_funcs]
    synth_aligned_list = [d_syn[mask] for d_syn in data_synth_list]
    return obs_shifted_list, synth_aligned_list


def calculate_rms_misfit(obs_trace, syn_trace):
    return np.sqrt(np.sum((obs_trace - syn_trace) ** 2) / syn_trace.shape[0])

def calculate_variance_reduction(obs_list, syn_list):
    num = sum(np.sum((obs - syn) ** 2) for obs, syn in zip(obs_list, syn_list))
    den = sum(np.sum(obs ** 2) for obs in obs_list)
    if den == 0:
        return -np.inf
    return (1.0 - num / den) * 100.0


def saveMisfit(output_file,directory,dic,header):    
    if not os.path.exists(directory):
      os.makedirs(directory)
    with open(f"{directory}/{output_file}", "w") as f:
        f.write(f"{header}\n")
        for key, value in dic.items():
            f.write(f"{key} {value:.10f}\n")  # Format with 6 decimal places


eq_time = [int(x) if x.isdigit() else float(x) for x in args.eq_time.split(',')]
eq_time = UTCDateTime(eq_time[0], eq_time[1], eq_time[2], eq_time[3], eq_time[4], eq_time[5])

# Extract station coordinates in xml metadata file
station_coords = extractCoordStation(args.obsdir)
nbWaveform=len(list(Path(args.obsdir).glob("*.mseed")))
print(f"{len(station_coords)} stations listed in metadata file")
print(f"{nbWaveform} waveforms in {args.obsdir}")
if (len(station_coords)) > nbWaveform:
    diff =  (len(station_coords)) - len(list(Path(args.obsdir).glob("*.mseed")))
    print(f"Warning: missing mseed files for {diff} stations listed in metadata file\n")
    
# Retrieve the scenarios available in the catalog
if os.path.exists(args.ensemble_dir) and os.path.isdir(args.ensemble_dir):
    model_dir_names = [d for d in os.listdir(args.ensemble_dir) if os.path.isdir(os.path.join(args.ensemble_dir, d))]
    if 'inputs' in model_dir_names:
        model_dir_names.remove('inputs')
    model_dir_names = sorted(model_dir_names, key=int)
    print(f"Found {len(model_dir_names)} scenarios in Alto Tiberina catalog\n")
else:
    print(f"Error: The directory '{args.ensemble_dir}' does not exist.")

    
model_misfits =  {} 
# Loop on each scenario
for i in range(len(model_dir_names)):    
    print(f"Computing misfit for scenario {model_dir_names[i]}")
    
    # Retrieve the receiver output files
    files = [f for f in os.listdir(args.ensemble_dir + "/" + model_dir_names[i]) if "receiver" in f]
    station_misfits = {}
    
    # Loop on each receiver file
    for j in files:
        # Read SeisSol receiver
        coords, synth = readSeisSolReceiver(args.ensemble_dir + "/" + model_dir_names[i] + "/" + j)
        
        # Find the corresponding station
        sta2comp = matchStation2Receiver(coords, station_coords)
        if len(sta2comp) == 0:
            if args.verbose:
                print(f"Station not found in the metadata file for receiver {j}")
            continue
        else:
            if args.verbose:
                print(f"Found matching station for receiver {j}: {sta2comp}")

        # Apply the same bandpass filter to SeisSol synthetics as to observations
        synth = filterSeisSolReceiver(synth, freqmin, freqmax)
            
        # Load waveforms of the corresponding station
        obs_trace = readObservation(args.obsdir, sta2comp, freqmin, freqmax)
        if type(obs_trace) == int:
            continue

        # Compute station misfit / variance reduction
        station_misfits[sta2comp] = computeMisfit(
            obs_trace, synth, eq_time, metric=args.misfit
        )

    print(f"Misfit computed for {len(station_misfits)} receivers over a total of {len(files)}\n")

    metric_header = "variance_reduction_pct" if args.misfit == "vr" else "misfit"
    # Save text file with misfit values per station
    saveMisfit(
        f"scenario_{model_dir_names[i]}_station_misfit.txt",
        "Scenario_Misfit",
        station_misfits,
        f"station {metric_header}",
    )
    if args.misfit == "vr":
        model_misfits[model_dir_names[i]] = float(np.mean(list(station_misfits.values())))
    else:
        model_misfits[model_dir_names[i]] = sum(station_misfits.values())

# Save text file with misfit values per scenario
saveMisfit("scenario_misfit.txt", "Scenario_Misfit", model_misfits, f"scenario {metric_header}")

# Find best-fitting scenario
if args.misfit == "vr":
    best_model = max(model_misfits, key=model_misfits.get)
    if model_misfits[best_model] < 10.0:
        print(
            f"\nWarning: No model fits the data well (largest mean variance reduction is {model_misfits[best_model]:.2f}% for scenario {best_model}, below 10%).\n"
        )
    else:
        print(
            f"\nScenario {best_model} yields the largest variance reduction ({model_misfits[best_model]:.2f}%).\n"
        )
else:
    best_model = min(model_misfits, key=model_misfits.get)
    print(
        f"\nScenario {best_model} yields the smallest misfit ({model_misfits[best_model]:.5f}).\n"
    )
print("Done.")
