"""Render result panels from actual CNN metrics and held-out predictions."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/cnn-03';MET=json.loads((RUN/'metrics/metrics.json').read_text());H=MET['epochs'];CM=np.loadtxt(RUN/'metrics/confusion-matrix.csv',delimiter=',',dtype=int);CL=MET['class_names'];PRED=list(csv.DictReader((RUN/'metrics/predictions.csv').open()))
OUT=ROOT/'media';SH=OUT/'screenshots';TH=OUT/'thumbnails';CH=OUT/'charts'
for p in (SH,TH,CH):p.mkdir(parents=True,exist_ok=True)
B='#0B1220';P='#132238';W='#F3F6FA';M='#9EB2CA';C='#48D7D0';G='#61DEA4';A='#FFD17A';BL='#79A9FF'
normal='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def font(s,b=False):return ImageFont.truetype(bold if b else normal,s)
def panel(tag,title,sub):
 im=Image.new('RGB',(1920,1080),B);d=ImageDraw.Draw(im);d.rounded_rectangle((72,52,1848,1028),radius=32,outline='#2B405A',width=2);d.text((120,88),tag.upper(),font=font(22,True),fill=C);d.text((120,136),title,font=font(48,True),fill=W);d.text((120,204),sub,font=font(24),fill=M);d.line((120,255,1800,255),fill='#2B405A',width=2);d.text((120,970),'ROBOTICS & AI PORTFOLIO / CIFAR-10 / RANDOM INITIALIZATION',font=font(18,True),fill='#7085A0');d.text((1490,970),'REAL TRAINING RUN cnn-03',font=font(18),fill='#7085A0');return im,d
def card(d,xy):d.rounded_rectangle(xy,radius=22,fill='#132238',outline='#2B405A',width=2)
def save(im,name,caption):
 p=SH/f'{name}.png';im.save(p,optimize=True);im.save(p.with_suffix('.webp'),format='WEBP',quality=90);im.resize((480,270),Image.Resampling.LANCZOS).save(TH/f'{name}.webp',format='WEBP',quality=82);return {'png':str(p.relative_to(ROOT)),'webp':str(p.with_suffix('.webp').relative_to(ROOT)),'thumbnail':str((TH/f'{name}.webp').relative_to(ROOT)),'caption':caption}
screens=[]
im,d=panel('01 / architecture','Small CNN trained from scratch','Three convolutional stages · 32×32 RGB · 10 output classes · no pretrained weights.')
layers=['Input  3 × 32 × 32','Conv 3→32 · BN · ReLU · MaxPool','Conv 32→64 · BN · ReLU · MaxPool','Conv 64→128 · BN · ReLU · MaxPool','Flatten · Linear 2048→256 · ReLU · Dropout','Linear 256→10 logits']
for i,label in enumerate(layers):
 y=315+i*92;card(d,(150,y,1750,y+68));d.rounded_rectangle((180,y+15,220,y+53),radius=12,fill=C if i<4 else BL);d.text((255,y+14),label,font=font(25,True),fill=W)
d.text((160,890),f"{MET['parameters']:,} trainable parameters  ·  CrossEntropyLoss  ·  AdamW",font=font(25),fill=G)
screens.append(save(im,'01-cnn-architecture','The exact custom SmallCNN architecture and parameter count used in the CPU training run.'))
ep=[x['epoch'] for x in H];trainloss=[x['train_loss_online'] for x in H];testloss=[x['test_loss'] for x in H];trainacc=[x['train_accuracy']*100 for x in H];testacc=[x['test_accuracy']*100 for x in H]
def chart(lines,title,ylabel,path):
 fig,ax=plt.subplots(figsize=(15,8.4375),dpi=128);fig.patch.set_facecolor(B);ax.set_facecolor('#132238')
 for vals,label,color in lines:ax.plot(ep,vals,marker='o',linewidth=3,markersize=9,label=label,color=color)
 ax.set_title(title,color=W,fontsize=23,pad=18);ax.set_xlabel('Epoch',color=M);ax.set_ylabel(ylabel,color=M);ax.tick_params(colors=M);ax.grid(color='#34455B',alpha=.65);ax.legend(facecolor='#132238',edgecolor='#34455B',labelcolor=W);[sp.set_color('#34455B') for sp in ax.spines.values()];fig.tight_layout();fig.savefig(path,facecolor=B);plt.close(fig)
chart([(trainloss,'Train loss (online)',C),(testloss,'Test loss',A)],'Training and held-out loss','Cross-entropy loss',CH/'training-loss.png')
chart([(trainacc,'Train accuracy',C),(testacc,'Test accuracy',G)],'Training and held-out accuracy','Accuracy (%)',CH/'accuracy.png')
for n,title,cap,imgname in [(2,'Loss across epochs','Training and test cross-entropy losses at each saved epoch.','training-loss'),(3,'Accuracy across epochs','Training and held-out test accuracy at each saved epoch.','accuracy')]:
 plot=Image.open(CH/f'{imgname}.png').convert('RGB').resize((1160,653));im,d=panel(f'{n:02d} / measured learning curve',title,'Curves rendered from the actual epoch metrics saved in cnn-03.');im.paste(plot,(380,300));screens.append(save(im,f'{n:02d}-{imgname}',cap))
fig,ax=plt.subplots(figsize=(11,9),dpi=130);fig.patch.set_facecolor(B);ax.set_facecolor('#132238');mat=ax.imshow(CM,cmap='Blues');ax.set_xticks(range(10),CL,rotation=40,ha='right',color=M);ax.set_yticks(range(10),CL,color=M);ax.set_xlabel('Predicted class',color=M);ax.set_ylabel('True class',color=M);ax.set_title('Held-out test confusion matrix · 10,000 examples',color=W,fontsize=18);ax.tick_params(colors=M);fig.colorbar(mat,ax=ax);fig.tight_layout();fig.savefig(CH/'confusion-matrix.png',facecolor=B);plt.close(fig)
plot=Image.open(CH/'confusion-matrix.png').convert('RGB').resize((800,655));im,d=panel('04 / held-out evaluation','Test confusion matrix','Rows are true labels · columns are predicted labels · counts from the 10,000-image test split.');im.paste(plot,(120,292));acc=MET['final_test_accuracy']*100;card(d,(1050,405,1745,625));d.text((1110,455),f'{acc:.2f}%',font=font(54,True),fill=G);d.text((1110,535),'overall test accuracy',font=font(24),fill=W);screens.append(save(im,'04-confusion-matrix','Held-out confusion matrix and final accuracy from the actual 10,000-example test evaluation.'))
per=np.diag(CM)/np.maximum(CM.sum(axis=1),1)*100
fig,ax=plt.subplots(figsize=(14,8),dpi=130);fig.patch.set_facecolor(B);ax.set_facecolor('#132238');ys=np.arange(10);ax.barh(ys,per,color=C);ax.set_yticks(ys,CL,color=M);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Correct predictions (%)',color=M);ax.set_title('Per-class held-out accuracy',color=W,fontsize=21);ax.tick_params(colors=M);ax.grid(axis='x',color='#34455B',alpha=.6);[sp.set_color('#34455B') for sp in ax.spines.values()];fig.tight_layout();fig.savefig(CH/'per-class-accuracy.png',facecolor=B);plt.close(fig)
plot=Image.open(CH/'per-class-accuracy.png').convert('RGB').resize((1120,640));im,d=panel('05 / class breakdown','Accuracy by CIFAR-10 class','Derived from the held-out confusion matrix; source images are not redistributed.');im.paste(plot,(400,292));screens.append(save(im,'05-per-class-accuracy','Per-class held-out accuracy computed from actual test predictions; no source image pixels are included.'))
im,d=panel('06 / prediction records','Held-out predictions by sample index','Sample IDs and model outputs from the real test split; original CIFAR images are excluded from export.')
headers=['Index','True','Predicted','Confidence'];xs=[180,580,980,1400]
for x,h in zip(xs,headers):d.text((x,320),h,font=font(22,True),fill=C)
for i,r in enumerate(PRED[:12]):
 y=370+i*45;d.line((170,y+37,1745,y+37),fill='#2B405A',width=1);vals=[r['sample_index'],r['true_class'],r['predicted_class'],f"{float(r['confidence']):.1%}"]
 for x,v in zip(xs,vals):d.text((x,y),str(v),font=font(21),fill=G if r['true_label']==r['predicted_label'] else A)
screens.append(save(im,'06-heldout-predictions','Twelve indexed test predictions with true/predicted labels and confidence; no CIFAR source images are copied.'))
Image.open(SH/'01-cnn-architecture.png').save(OUT/'cover.webp',format='WEBP',quality=90)
(OUT/'screenshot-captions.json').write_text(json.dumps(screens,indent=2)+'\n')
