"""Build data/brfss/brfss2015_subset.csv (used by e3b_covariate.py, hypertension task) from the CDC BRFSS 2015 file LLCP2015.XPT.
Download LLCP2015.XPT (SAS transport, 2015 BRFSS annual data) from the CDC BRFSS site into data/brfss/, then run:
python3 make_brfss_subset.py"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ['_RFHYPE5', '_AGEG5YR', '_BMI5CAT', 'SEX', '_RACE', 'EDUCA', 'INCOME2', 'SMOKE100', 'EXERANY2', 'DIABETE3',
        'MEDCOST', 'CHECKUP1', 'GENHLTH', 'PHYSHLTH', 'MENTHLTH']

if __name__ == '__main__':
    d = pd.read_sas(os.path.join(HERE, 'data', 'brfss', 'LLCP2015.XPT'), format='xport')
    d[COLS].to_csv(os.path.join(HERE, 'data', 'brfss', 'brfss2015_subset.csv'), index=False)
    print(len(d), 'rows written')
