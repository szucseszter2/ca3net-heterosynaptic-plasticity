# -*- coding: utf8 -*-
"""
Loads in hippocampal like spike train (produced by `generate_spike_train.py`) and runs STD learning rule in a recurrent spiking neuron population
-> creates weight matrix for PC population, used by `spw*` scripts 
updated to produce symmetric STDP curve as reported in Mishra et al. 2016 - 10.1038/ncomms11552
authors: András Ecker, Eszter Vértes, last update: 11.2017
"""

import os, sys, warnings
import numpy as np
import random as pyrandom
from brian2 import *
# set_device("cpp_standalone")  # speed up the simulation with generated C++ code
import matplotlib.pyplot as plt
from helper import load_spike_trains, save_wmx
from plots import plot_STDP_rule, plot_wmx, plot_wmx_avg, plot_w_distr, save_selected_w, plot_weights


warnings.filterwarnings("ignore")
base_path = os.path.sep.join(os.path.abspath(__file__).split(os.path.sep)[:-2])
connection_prob_PC = 0.1
nPCs = 8000


def learning(spiking_neurons, spike_times, taup, taum, Ap, Am, wmax, w_init,beta_het=1e-4, w0=None, wmin=0, tau_het=None, full_time=2000*second, dir_name=os.path.join(base_path, "figures_test")):
    """
    Takes a spiking group of neurons, connects the neurons sparsely with each other, and learns the weight 'pattern' via STDP:
    exponential STDP: f(s) = A_p * exp(-s/tau_p) (if s > 0), where s=tpost_{spike}-tpre_{spike}
    :param spiking_neurons, spike_times: np.arrays for Brian2's SpikeGeneratorGroup (list of lists created by `generate_spike_train.py`) - spike train used for learning
    :param taup, taum: time constant of weight change (in ms)
    :param Ap, Am: max amplitude of weight change
    :param wmax: maximum weight (in S)
    :param w_init: initial weights (in S)
    :return weightmx: learned synaptic weights
    """

    np.random.seed(12345)
    pyrandom.seed(12345)
    #plot_STDP_rule(taup/ms, taum/ms, Ap/1e-9, Am/1e-9, "STDP_rule")

    if w0 is None:
        w0 = w_init
    
    if tau_het is None:
        tau_het = taum
    
    PC = SpikeGeneratorGroup(nPCs, spiking_neurons, spike_times*second)
    # mimics Brian1's exponentialSTPD class, with interactions='all', update='additive'
    # see more on conversion: http://brian2.readthedocs.io/en/stable/introduction/brian1_to_2/synapses.html
    STDP = Synapses(PC, PC,
            """
            w : 1
            dA_presyn/dt = -A_presyn/taup : 1 (event-driven)
            dA_postsyn/dt = -A_postsyn/taum : 1 (event-driven)
            dpost_trace_het/dt = -post_trace_het/tau_het : 1 (event-driven)
            """,
            on_pre="""
            A_presyn += Ap
            w = clip(w + A_postsyn, wmin, wmax)
            """,
            on_post="""
            A_postsyn += Am
           

            w = clip(w + A_presyn, wmin, wmax)
            w = clip(w - beta_het*post_trace_het**3 * (w - w0), wmin, wmax)
            post_trace_het += 1
            """)
    STDP.connect(condition="i!=j", p=connection_prob_PC)
    STDP.w = w_init

    timer = 0*second
    while timer < full_time:
        run(50*second, report="text")
        timer += 50*second
        checkpoints = "checkpoints_%i" % (timer/second)
        os.makedirs(os.path.join(dir_name, "files", checkpoints), exist_ok=True)
        weightmx = np.zeros((nPCs, nPCs))
        weightmx[STDP.i[:], STDP.j[:]] = STDP.w[:]
        weightmx *= 1e9  # *1e9 nS conversion
        weightmx *= scale_factor  # quick and dirty additional scaling! (in an ideal world the STDP parameters should be changed to include this scaling...)
        save_wmx(weightmx, os.path.join(dir_name, "files", "%s/%s" % (checkpoints, f_out)))

        os.makedirs(os.path.join(dir_name, "figures", checkpoints), exist_ok=True)
        plot_wmx(weightmx, save_name="%s/%s" % (checkpoints, f_out[:-4]), fig_path=dir_name)
        plot_wmx_avg(weightmx, n_pops=100, save_name="%s/%s_avg" % (checkpoints, f_out[:-4]), fig_path=dir_name)
        plot_w_distr(weightmx, save_name="%s/%s_distr" % (checkpoints, f_out[:-4]), fig_path=dir_name)
        selection = np.array([500, 2400, 4000, 5500, 7015])
        plot_weights(save_selected_w(weightmx, selection), save_name="%s/%s_sel_weights" % (checkpoints, f_out[:-4]), fig_path=dir_name)
    return weightmx # *1e9 nS conversion removed, because it is already done in the loop


if __name__ == "__main__":

    try:
        STDP_mode = sys.argv[1]
    except:
        STDP_mode = "sym"
    assert STDP_mode in ["asym", "sym"]

    place_cell_ratio = 0.5
    linear = True
    f_in = "spike_trains_%.1f_linear.npz" % place_cell_ratio if linear else "spike_trains_%.1f.npz" % place_cell_ratio
    f_out = "wmx_%s_%.1f_linear_het.npz" % (STDP_mode, place_cell_ratio) if linear else "wmx_%s_%.1f_het.pkl" % (STDP_mode, place_cell_ratio)
    dir_name=os.path.join(base_path, "proc_12_11_22")
    os.makedirs(dir_name, exist_ok=True)
    stdp_dir_name=os.path.join(dir_name, "STDP_3e-2")
    os.makedirs(stdp_dir_name, exist_ok=True)

    gen_spike_dir_name=os.path.join(dir_name, "gen_spike")
    if not os.path.exists(gen_spike_dir_name):
        print("Nem létezik a gen_spike mappa")

    #f_in = "intermediate_spike_trains_%.1f_linear.npz" % place_cell_ratio if linear else "intermediate_spike_trains_%.1f.npz" % place_cell_ratio
    #f_out = "intermediate_wmx_%s_%.1f_linear.npz" % (STDP_mode, place_cell_ratio) if linear else "intermediate_wmx_%s_%.1f.pkl" % (STDP_mode, place_cell_ratio)

    # STDP parameters (see `optimization/analyse_STDP.py`)
    if STDP_mode == "asym":
        taup = taum = 20 * ms
        Ap = 0.01
        Am = -Ap
        wmax = 4e-8  # S
        scale_factor = 1.27
    elif STDP_mode == "sym":
        taup = taum = 62.5 * ms
        Ap = Am = 4e-3 #12e-3 #4e-3 #1e-2
        wmax = 2e-8  # S
        scale_factor = 0.62
    w_init = 1e-10  # S
    Ap *= wmax; Am *= wmax  # needed to reproduce Brian1 results

    #Heterosynaptic plasticity parameters
    wmin = 0
    w0 = w_init
    beta_het = 3e-2 #40e-2 #1.1e-2 #1e-2 #1.25e-2 #7.5e-3 #0, 5e-2_eredeti, 5e-3 2.25e-2
    tau_het = taum


    spiking_neurons, spike_times = load_spike_trains(os.path.join(gen_spike_dir_name, f_in))

    weightmx = learning(spiking_neurons, spike_times, taup, taum, Ap, Am, wmax*10, w_init, beta_het=beta_het, w0=w0, tau_het=tau_het, wmin=wmin, dir_name=stdp_dir_name)
    weightmx *= scale_factor  # quick and dirty additional scaling! (in an ideal world the STDP parameters should be changed to include this scaling...)
    """save_wmx(weightmx, os.path.join(dir_name, "files", f_out))

    plot_wmx(weightmx, save_name=f_out[:-4], fig_path=dir_name)
    plot_wmx_avg(weightmx, n_pops=100, save_name="%s_avg" % f_out[:-4], fig_path=dir_name)
    plot_w_distr(weightmx, save_name="%s_distr" % f_out[:-4])
    selection = np.array([500, 2400, 4000, 5500, 7015])
    plot_weights(save_selected_w(weightmx, selection), save_name="%s_sel_weights" % f_out[:-4])
    # plt.show()"""
