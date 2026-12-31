"""Run from the archived feature checkpoint. Outputs never replace the demo."""
import os, sys, subprocess, shutil
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
out=Path('outputs')
out.mkdir(exist_ok=True)
shutil.copyfile('data/model_residuals.csv',out/'model_residuals.csv')
env=dict(os.environ,MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
steps=sorted(Path('analysis').glob('[12][0-9]_*.py'))
assert [int(f.name[:2]) for f in steps]==list(range(14,30))
for path in steps:
    print('Running',path,flush=True)
    subprocess.run([sys.executable,str(path)],check=True,env=env)
import pandas as pd
import numpy as np
ref=pd.read_csv('data/summary.csv')
new=pd.read_csv(out/'step29/summary.csv')
keys=['target','strategy']
a,b=[d.set_index(keys).sort_index() for d in (ref,new)]
assert a.index.equals(b.index)
np.testing.assert_allclose(a.MAE_nm,b.MAE_nm,rtol=0,atol=.1)
print('All 15 Step 29 MAEs match within 0.1 nm.')
