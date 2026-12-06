"""Re-run all scenarios of the paper (about 10 min on 2 cores) and save raw results to ./out/."""
import os, pickle
from multiprocessing import Pool
import ftsim

if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    main = [(m, f, s) for f in ftsim.FAULTS for m in ('std', 'aug', 'ft') for s in range(3)]
    main += [('oracle', f, s) for f in ('none', 'age85') for s in range(3)]
    win = [(m, f, s) for f in ('none', 'bias0.5r', 'bias0.5+age') for m in ('std', 'aug', 'ftnc', 'ft') for s in range(3)]
    flat = [(m, f, s) for f in ('none', 'bias0.5r') for m in ('std', 'aug', 'ftnc', 'ft') for s in range(3)]
    with Pool() as p:
        pickle.dump(p.map(ftsim.run_job, main), open('out/ft_runs.pkl', 'wb'))
        pickle.dump(p.map(ftsim.run_job_win, win), open('out/ft_runs_win.pkl', 'wb'))
        pickle.dump(p.map(ftsim.run_job_flat, flat), open('out/ft_runs_flat.pkl', 'wb'))
    print('done')
