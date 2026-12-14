"""Export web-ready kinematic samples and a local nonlinear-dynamics linearization."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import simulate_2r as arm
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',default='run-03');args=ap.parse_args()
root=Path(__file__).resolve().parents[1]
run=root/'results'/args.run
rows=list(csv.DictReader((run/'trajectory.csv').open()))
q=np.array([[float(r['q1_rad']),float(r['q2_rad'])] for r in rows]);qd=np.array([[float(r['qd1_radps']),float(r['qd2_radps'])] for r in rows]);tau=np.array([[float(r['tau1_Nm']),float(r['tau2_Nm'])] for r in rows]);qr=np.array([[float(r['q1_ref_rad']),float(r['q2_ref_rad'])] for r in rows]);t=np.array([float(r['time_s']) for r in rows])
series=[]
for i,r in enumerate(rows):
 q1,q2=q[i]; elbow=[arm.P['L1_m']*np.cos(q1),arm.P['L1_m']*np.sin(q1)]; ee=arm.fk(q[i]);
 series.append({'time_s':round(t[i],5),'joint_position_rad':[round(float(v),8) for v in q[i]],'joint_velocity_rad_s':[round(float(v),8) for v in qd[i]],'joint_torque_Nm':[round(float(v),8) for v in tau[i]],'reference_joint_position_rad':[round(float(v),8) for v in qr[i]],'link_origins_xz_m':[[0.0,0.0],[round(float(v),8) for v in elbow],[round(float(v),8) for v in ee]]})
data={'modelId':'custom-planar-2R-uniform-link','dataSource':'results/run-03/trajectory.csv; actual SciPy solve_ivp DOP853 trajectory','coordinateFrame':'vertical X-Z plane; +X right, +Z up; joint axis +Y','units':{'time':'s','position':'m','angle':'rad','velocity':'rad/s','torque':'N*m'},'sampleRateHz':100,'rotationRepresentation':'planar scalar angles; q2 is relative elbow angle','jointNames':['shoulder','elbow'],'jointOrder':['shoulder','elbow'],'linkLengths_m':[arm.P['L1_m'],arm.P['L2_m']],'samples':series}
out=run/'web-trajectory.json';out.open('x').write(json.dumps(data,separators=(',',':'))+'\n')
# Linearize around q_ref(t=0), qdot=0, tau=G(q), using centered finite differences.
q0=arm.ref(0)[0];zero=np.zeros(2);M,C,G,Bv=arm.terms(q0,zero);tau0=G.copy();eps=1e-6
A=np.zeros((4,4));A[:2,2:]=np.eye(2);A[2:,:2]=0;A[2:,2:]=0
for j in range(2):
 dq=np.eye(2)[j]*eps
 Mp,Cp,Gp,Bp=arm.terms(q0+dq,zero);Mm,Cm,Gm,Bm=arm.terms(q0-dq,zero)
 A[2:,j]=-np.linalg.solve(M,(Gp-Gm)/(2*eps))
 qp=zero.copy();qm=zero.copy();qp[j]=eps;qm[j]=-eps
 _,Cp,_,Bpp=arm.terms(q0,qp);_,Cm,_,Bmm=arm.terms(q0,qm)
 A[2:,j+2]=-np.linalg.solve(M,((Cp+Bpp)-(Cm+Bmm))/(2*eps))
SS=np.zeros((4,2));SS[2:,:]=np.linalg.inv(M)
lin={'stateOrder':['q1_rad','q2_rad','qd1_rad_s','qd2_rad_s'],'inputOrder':['delta_tau1_Nm','delta_tau2_Nm'],'A_s_inv':A.tolist(),'B':SS.tolist(),'C':np.eye(4).tolist(),'D':np.zeros((4,2)).tolist(),'linearizationPoint':{'q_rad':q0.tolist(),'qd_rad_s':[0,0],'tau_equilibrium_Nm':tau0.tolist()},'method':'Centered finite-difference linearization of the nonlinear rigid-link model at the t=0 reference pose; no torque saturation at the operating point. Local first-order approximation only.'}
(run/'state-space-linearization.json').open('x').write(json.dumps(lin,indent=2)+'\n')
print('samples',len(series),'web_bytes',out.stat().st_size,'state A',A.tolist())
