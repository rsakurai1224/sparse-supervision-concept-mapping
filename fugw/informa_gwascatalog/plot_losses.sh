date=20260211
python collect_plot_losses.py --root output${date} --outdir loss_plots${date}
python plot_losses_1_2_4.py --csv loss_plots${date}/loss_summary.csv \
                            --outdir fig_1_2_4_${date}
