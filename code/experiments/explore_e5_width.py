"""EXPLORATORY (after the registered E5 run; not pre-registered): width scan for SW-F1 (lambda 0.5) on the E5 data, 20 seeds."""
import e5_natural as N
N.WIDTHS = [0.01, 0.05, 0.1]; N.LAMS = {'combined': 0.5}; N.PRIMARY = 'combined 0.01'
import sys; sys.argv = ['x', 'results/explore_e5_width']; N.main()
