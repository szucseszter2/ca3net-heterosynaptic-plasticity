# -*- coding: utf8 -*-
"""
Looped version of `spw_network.py` -> checks the dynamics for different multipliers of the learned weight matrix
author: András Ecker last update: 06.2019
"""

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from plots import plot_summary_replay, plot_summary_ripple, plot_summary_gamma, plot_summary_AC
from helper import load_wmx
from spw_network_het import run_simulation, analyse_results


base_path = os.path.sep.join(os.path.abspath("__file__").split(os.path.sep)[:-2])
header = "multiplier, replay, PC rate, BC rate, " \
         "PC ripple freq, PC ripple power, BC ripple freq, BC ripple power, LFP ripple freq, LFP ripple power, " \
         "PC gamma freq, PC gamma power, BC gamma freq, BC gamma power, LFP gamma freq, LFP gamma power, " \
         "PC max autocorr, PC max ripple range autocorr, BC max autocorr, BC max ripple range autocorr"


if __name__ == "__main__":

    try:
        STDP_mode = sys.argv[1]
    except:
        STDP_mode = "sym"
    assert STDP_mode in ["sym", "asym"]

    place_cell_ratio = 0.5
    linear = True
    seed = 12345
    verbose = False; TFR = False

    dir_name = os.path.join(base_path, "proc_12_11_22")
    stdp_dir_name=os.path.join(dir_name, "STDP_5e-2")
    spw_n_dir_name= os.path.join(dir_name, "spw_network_5e-2") #("%.2f_replay_det_%s_%.1f_het" % (1, STDP_mode, place_cell_ratio)) + "_" + file_name) if linear else None
    os.makedirs(spw_n_dir_name, exist_ok=True)
    gen_spike_dir_name=os.path.join(dir_name, "gen_spike")
    if not os.path.exists(gen_spike_dir_name):
        print("Nem létezik a gen_spike mappa")

    res=os.path.join(spw_n_dir_name, "results")
    os.makedirs(res, exist_ok=True)


    f_in = "wmx_%s_%.1f_linear_het.npz" % (STDP_mode, place_cell_ratio); multipliers = [0.8, 0.85, 0.9, 0.95, 1., 1.05, 1.1, 1.15, 1.2]
    #f_in = "wmx_%s_%.1f_2envs_linear.npz" % (STDP_mode, place_cell_ratio); multipliers = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1., 1.05, 1.1]
    #f_in = "wmx_%s_%.1f_cshuffled_linear.npz" % (STDP_mode, place_cell_ratio); multipliers = [1., 1.5, 2., 2.5, 3., 3.25, 3.5, 3.75, 4.]
    #f_in = "wmx_%s_%.1f_binary_linear.npz" % (STDP_mode, place_cell_ratio); multipliers = [0.9, 0.95, 1., 1.05, 1.1, 1.15, 1.2, 1.25, 1.3]
    print(f_in)
    PF_pklf_name = os.path.join(gen_spike_dir_name, "PFstarts_%s_linear.pkl" % place_cell_ratio) if linear else None
    f_out = "%s_%s.txt" % (f_in[4:-4], seed)

    if not os.path.exists(os.path.join(stdp_dir_name, "files", "checkpoints_2000", f_in)):
        print("Hiányzik az f_in fájl")

    wmx_PC_E = load_wmx(os.path.join(stdp_dir_name, "files", "checkpoints_2000",  f_in))
    checkpoints = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
    results = np.zeros((len(checkpoints), 20))
    for i, checkpoint in enumerate(checkpoints):
        checkpoint_path="checkpoints_"+str(checkpoint)
        if not os.path.exists(os.path.join(stdp_dir_name, "files", checkpoint_path, f_in)):
                print("Hiányzik az f_in fájl")

        wmx_PC_E = load_wmx(os.path.join(stdp_dir_name, "files", checkpoint_path,  f_in))
        print("multiplier: %.2f" % checkpoint)
        dir_path = os.path.join(res, "%.2f_replay_det_%s_%.1f" % (checkpoint, STDP_mode, place_cell_ratio)) if linear else None

        SM_PC, SM_BC, RM_PC, RM_BC, selection, StateM_PC, StateM_BC = run_simulation(wmx_PC_E*1, STDP_mode,
                                                                                     cue=False, save=False, seed=seed, verbose=verbose)
        results[i, :] = analyse_results(SM_PC, SM_BC, RM_PC, RM_BC, selection, StateM_PC, StateM_BC, seed=seed,
                                        multiplier=1, linear=linear, pklf_name=PF_pklf_name, dir_name=dir_path, analyse_replay= False, TFR=TFR, save=False, verbose=verbose)
        del SM_PC; del SM_BC; del RM_PC; del RM_BC; del StateM_PC; del StateM_BC; plt.close("all")

    

    if not os.path.exists(res):
        print("Hiányzik a res mappa")


    f_name = os.path.join(res, f_out)
    np.savetxt(f_name, results, fmt="%.3f", delimiter="\t", header=header)

    plot_summary_replay(checkpoints, replay=results[:, 1], rates_PC=results[:, 2], rates_BC=results[:, 3], fig_path=spw_n_dir_name)
    plot_summary_ripple(checkpoints, ripple_freqs_PC=results[:, 4], ripple_freqs_BC=results[:, 6], ripple_freqs_LFP=results[:, 8],
                        ripple_powers_PC=results[:, 5], ripple_powers_BC=results[:, 7], ripple_powers_LFP=results[:, 9], fig_path=spw_n_dir_name)
    plot_summary_gamma(checkpoints, gamma_freqs_PC=results[:, 10], gamma_freqs_BC=results[:, 12], gamma_freqs_LFP=results[:, 14],
                       gamma_powers_PC=results[:, 11], gamma_powers_BC=results[:, 13], gamma_powers_LFP=results[:, 15], fig_path=spw_n_dir_name)
    plot_summary_AC(checkpoints, max_acs_PC=results[:, 16], max_acs_BC=results[:, 17],
                    max_acs_ripple_PC=results[:, 18], max_acs_ripple_BC=results[:, 19], fig_path= spw_n_dir_name)
    plt.show()
