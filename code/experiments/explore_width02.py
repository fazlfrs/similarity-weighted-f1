"""EXPLORATORY (KB 2.20 follow-up, not pre-registered): rerun E3e (CIFAR) and E3g (Waterbirds) with the embedding width 0.2 x median."""
import os, sys
import e3e_cifar as A, e3g_waterbirds as B
G = os.environ.get('SWF1_NOTEBOOK_OUTPUTS', 'notebook_outputs') + '/'   # folder with the notebook outputs (E3e_images/cifar, E3g_waterbirds/data)
A.SIMS = [('dinov2', 0.2), ('clip', 0.2)]
B.SIMS = [('dinov2', 0.2), ('clip', 0.2)]; B.PRIMARY = ('dinov2 0.2', 'combined')
print('=== E3e CIFAR at width 0.2 (exploratory)'); A.main(G + 'E3e_images/cifar', 'results/explore_w02/e3e')
print('=== E3g Waterbirds at width 0.2 (exploratory)'); B.main(G + 'E3g_waterbirds/data', 'results/explore_w02/e3g')
