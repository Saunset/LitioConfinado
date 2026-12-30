"""Revisa que cada curva E(Rc) del barrido sea un solo estado, con Hellmann-Feynman:
dE/dRc = -V0 sum_i w_i P_i(Rc)^2 = -4 pi Rc^2 p.  Uso: python verificar_barrido.py terminos.csv"""
import csv
import math
import sys

GPA=29421.02648; D={}
for r in csv.DictReader(open(sys.argv[1])):
    if r['Rc']!='inf': D.setdefault((r['atomo'],r['V0'],r['config'],r['termino']),[]).append((float(r['Rc']),float(r['E']),-4*math.pi*float(r['Rc'])**2*float(r['P_GPa'])/GPA))
bad={}; n=0; worst=0
for k,L in D.items():
    L.sort()
    for i in range(len(L)-1):
        (a,ea,da),(b,eb,db)=L[i],L[i+1]; n+=1
        s=(eb-ea)/(b-a); lo,hi=min(da,db),max(da,db)
        # la pendiente media debe quedar entre las de los extremos (con holgura: puede tener un maximo dentro)
        m=0.5*(hi-lo)+0.12*abs(lo)+1e-4
        if s>1e-9 or not lo-m<=s<=hi+m: bad.setdefault(k,[]).append((a,b,round(s,4),round(da,4),round(db,4)))
print(n,'intervalos; sospechosos:',sum(map(len,bad.values())))
for k,v in bad.items(): print(k,v[:12])
