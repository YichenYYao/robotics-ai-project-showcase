"""CPU PPO training with independent paired random-policy evaluation."""
import json
from pathlib import Path
from itertools import repeat

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from media import Media

root = Path(__file__).resolve().parents[1]
media = Media(root)
torch.set_num_threads(2)
import sys
if '--media-only' in sys.argv:
    metrics = json.loads((root/'metrics.json').read_text())
    rollouts = dict(np.load(root/'results/rollouts.npz'))
else:
    env = DummyVecEnv([lambda: Monitor(gym.make('CartPole-v1'),str(root/'logs/train'))])
    agent = PPO('MlpPolicy',env,seed=23,device='cpu',n_steps=512,batch_size=64,verbose=1)
    agent.learn(30_720)
    agent.save(root/'results/ppo-cartpole')
    evaluation = gym.make('CartPole-v1')
    returns = {'Random':[], 'PPO':[]}
    rollouts = {}
    for mode in returns:
        for seed in range(700,720):
            obs,_ = evaluation.reset(seed=seed)
            evaluation.action_space.seed(seed)
            trail = [obs.copy()]
            done = False
            score = 0
            while not done:
                action = evaluation.action_space.sample() if mode=='Random' else int(agent.predict(obs,deterministic=True)[0])
                obs,reward,terminated,truncated,_ = evaluation.step(action)
                score += reward
                done = terminated or truncated
                trail.append(obs.copy())
            returns[mode].append(score)
            if seed == 700:
                rollouts[mode] = np.array(trail)
    evaluation.close()
    metrics = {mode:{'mean_return':float(np.mean(scores)),'std_return':float(np.std(scores)),
                     'episodes_at_500':int(scores.count(500))} for mode,scores in returns.items()}
    (root/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (root/'results/evaluation.json').write_text(json.dumps(returns,indent=2))
    np.savez(root/'results/rollouts.npz',**rollouts)
fonts = [ImageFont.truetype('DejaVuSans.ttf', n) for n in (27,38,57)]
def frame(step, title):
    canvas = Image.new('RGB',(1920,1080),'#101927')
    d = ImageDraw.Draw(canvas)
    d.text((75,55),title,font=fonts[2],fill='#f0f6ff')
    d.text((75,140),'Gymnasium CartPole-v1  /  Stable-Baselines3 PPO  /  Evaluation seed 700',font=fonts[0],fill='#aabbd0')
    for i,(mode,trail) in enumerate(rollouts.items()):
        left = 75 + i*905
        color = '#f9a868' if mode=='Random' else '#4ee0c5'
        at = min(step,len(trail)-1)
        x,_,theta,_ = trail[at]
        cx,cy = left+435+x*145,570
        tip = cx+190*np.sin(theta),cy-190*np.cos(theta)
        d.rounded_rectangle((left,230,left+865,760),radius=18,fill='#1b293c')
        d.text((left+35,265),mode,font=fonts[1],fill=color)
        d.line((left+65,620,left+800,620),fill='#627489',width=3)
        d.line((cx,cy,*tip),fill=color,width=16)
        d.rounded_rectangle((cx-58,cy-29,cx+58,cy+36),radius=12,fill='#e6edf7')
        for wheel in (-32,32):
            d.ellipse((cx+wheel-12,cy+27,cx+wheel+12,cy+51),fill='#617d95')
        status = 'Episode ended' if at==len(trail)-1 else 'Episode running'
        d.text((left+35,675),f'Step {at:03d} · {status} · {np.degrees(theta):+.1f}°',font=fonts[0],fill='#e5eef9')
        d.text((left,820),f"Mean return {metrics[mode]['mean_return']:.1f} / 500",font=fonts[1],fill=color)
    d.text((75,945),'State replay from simulated trajectories  ·  Summary across 20 paired evaluation seeds',font=fonts[0],fill='#aabbd0')
    return canvas
for step,label in [(0,'01-initial-state'),(10,'02-early-control'),(40,'03-baseline-terminated'),
                   (250,'04-trained-policy-midpoint'),(500,'05-final-evaluation')]:
    media.shot(label,frame(step,'CartPole  |  Random vs PPO'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
monitor = np.loadtxt(root/'logs/train.monitor.csv',delimiter=',',skiprows=2)
fig,ax = plt.subplots(figsize=(16,9),dpi=120)
ax.plot(monitor[:,1].cumsum(),monitor[:,0],alpha=.35,label='Episode return')
ax.plot(monitor[:,1].cumsum()[19:],np.convolve(monitor[:,0],np.ones(20)/20,'valid'),label='20-episode mean')
ax.set(xlabel='Environment steps',ylabel='Episode return',title='CartPole PPO training'); ax.legend();ax.grid(alpha=.2)
fig.savefig(root/'media/charts/training-return.png')
fig.canvas.draw();media.shot('06-training-return',np.asarray(fig.canvas.buffer_rgba()))
def playback():
    for step in range(501):
        yield frame(step,'CartPole  |  Random vs PPO')
    yield from repeat(frame(500,'CartPole  |  Evaluation complete'),60)
media.video(playback())
assert metrics['PPO']['mean_return'] > metrics['Random']['mean_return']
print(metrics)
