"""Shared plain style for paper figures: column width 3.33 in, text >= 7 pt."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W = 3.33
OI, BL, VE, GR = '#D55E00', '#0072B2', '#009E73', '#555555'  # colour blind safe
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.titlesize': 7, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
