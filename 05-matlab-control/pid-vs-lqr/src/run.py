"""Fixed-step comparison with a unit-mass spring–damper and a force disturbance."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from media import Media

root = Path(__file__).resolve().parents[1]
media = Media(root)
time = np.linspace(0, 16, 1601)
A = np.array([[0., 1.], [-2., -.5]])
B = np.array([[0.], [1.]])
K = B.T @ solve_continuous_are(A, B, np.diag([20., 2.]), [[.3]]) / .3
def effort(state, mode):
    x, v, integral = state
    if mode == 'PID':
        return 2 + 8*(1-x) - 2.8*v + 2.2*integral
    return 2 - (K @ [x-1, v]).item()

data = {}
metrics = {}
for mode in ('PID','LQR'):
    def model(t, state):
        x, v, _ = state
        disturbance = -4 if 7 <= t < 7.3 else 0
        return [v, -2*x-.5*v+effort(state,mode)+disturbance, 1-x]
    y = solve_ivp(model, (0,16), [0,0,0], t_eval=time, max_step=.01, rtol=1e-8, atol=1e-10).y
    u = np.array([effort(state,mode) for state in y.T])
    data[mode] = (y[0], u, y[1])
    violations = np.flatnonzero(np.abs(1-y[0,:700])>.02)
    metrics[mode] = dict(overshoot_pct=float(max(0,y[0,:700].max()-1)*100),
                         settling_time_s=float(time[violations[-1]+1]),
                         peak_disturbance_error=float(np.abs(1-y[0,700:1000]).max()),
                         rms_error=float(np.sqrt(np.mean((1-y[0])**2))))
(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
np.savetxt(root/'results/response.csv', np.column_stack((time,*data['PID'],*data['LQR'])),
           delimiter=',', header='time,pid_position,pid_force,pid_velocity,lqr_position,lqr_force,lqr_velocity', comments='')
plt.style.use('dark_background')
fig, axes = plt.subplots(3, 1, figsize=(16,9), dpi=120, sharex=True)
fig.patch.set_facecolor('#0b1320')
for ax, ylabel in zip(axes, ['Position [m]','Force [N]','Tracking error [m]']):
    ax.set_facecolor('#111d2e'); ax.set_ylabel(ylabel); ax.grid(alpha=.17)
    ax.axvspan(7,7.3,color='#f59e0b',alpha=.22)
for mode, color in [('PID','#fbab63'),('LQR','#48e1ca')]:
    x,u,_ = data[mode]
    for ax,y in zip(axes,[x,u,1-x]):
        ax.plot(time,y,label=mode,color=color,lw=2)
axes[0].axhline(1,color='white',ls='--',alpha=.5,label='Reference')
axes[0].legend(loc='lower right'); axes[-1].set_xlabel('Simulation time [s]')
fig.subplots_adjust(top=.85,bottom=.09,hspace=.26)
title = fig.suptitle('PID vs LQR  |  Spring–mass–damper', x=.126, y=.95, ha='left', fontsize=28)
fig.text(.126,.887,'SciPy integration  ·  1 m position command  ·  −4 N force pulse at 7.0 s',color='#a7b8ca',fontsize=13)
cursor = [ax.axvline(0,color='white',lw=1,alpha=.38) for ax in axes]
def frame(t, label):
    title.set_text(label)
    for line in cursor: line.set_xdata([t,t])
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[...,:3].copy()
for name,t,label in [
    ('01-system-overview',0,'PID vs LQR  |  Spring–mass–damper'),
    ('02-step-response',.8,'Reference tracking  |  Initial transient'),
    ('03-settling',3,'Closed-loop settling  |  Before the force pulse'),
    ('04-disturbance',7.3,'Disturbance rejection  |  End of force pulse'),
    ('05-recovery',9,'Recovery  |  Position and control effort')]:
    media.shot(name, frame(t,label))
fig.savefig(root/'media/charts/controller-responses.png',dpi=120,facecolor=fig.get_facecolor())
from PIL import Image
from itertools import repeat
def playback():
    for t in np.linspace(0,16,160):
        image = frame(t,f'PID vs LQR  |  Simulation time {t:05.2f} s')
        yield from repeat(image,3)
media.video(playback())
print(json.dumps(metrics,indent=2))
