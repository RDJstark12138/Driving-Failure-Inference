"""Reconstruct published statistics without fitting models or running the simulator."""
import argparse
from analysis.records import TJ,OUT,T,B,methods,pretty,read,dump,pct
import numpy as np
from scipy.stats import hypergeom

def figure3(t):
    rows=[]
    for panel,e,j in [('a','E015',1),('b','E010',7),('c','E017',2),('d','E017',3)]:
        for m in methods:
            for b in B:
                r=t.result(e,t.metrics[j],m,b)
                rows.append(dict(panel=panel,**r))
    # Conditional reference: the first 20 are fixed for all methods.
    n0=rows[0]['failures']
    total=rows[0]['pool_failures']
    n=len(t.ids)-B[0]
    for r in rows:
        if r['panel']=='a' and r['method']=='Random':
            k=r['tests']-B[0]
            lo,hi=hypergeom.interval(.95,n,total-n0,k)
            r.update(random_expected_pct=pct(n0+k*(total-n0)/n,total),
                     random_lower95_pct=pct(n0+lo,total),random_upper95_pct=pct(n0+hi,total))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    from analysis.source import ITEMS, build
    p.add_argument('--figure', choices=['3a', 'all', *sorted(ITEMS)], default='3a',
                   help='Use a publication label such as Fig_S1 or Table_S2.')
    p.add_argument('--verify-initial',action='store_true',help='Also recompute the nuPlan D-optimal design')
    a=p.parse_args()
    t=TJ()
    rows=figure3(t)
    results=[r for r in rows if r['panel']=='a']
    assert [r['failures'] for r in results if r['tests']==100]==[42,33,16]
    assert all(r['pool_failures']==66 for r in results)
    if a.figure in ('3a', 'Fig3', 'all'):
        dump(OUT/'Fig3a.csv', results)
        from analysis.plots import plot3, display_method
        plot3(results)
        for r in results:
            if r['tests'] == 100:
                print(display_method(r['method']), f"{r['failures']}/{r['pool_failures']} = {r['coverage_pct']:.1f}%")
    if a.figure != '3a':
        build(t, rows, a.verify_initial, a.figure)

if __name__ == '__main__':
    main()
