"""قياس اتفاق العناقيد مع التسميات ورسم المراكز ومنحنى الكوع وخريطة t-SNE."""

import os
# نضبط التوازي قبل استيراد المكتبات العددية لتقليل اختلافات القياس.
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw, ImageFont
from prepare_data import samples
from train import study

def table(y, assignments):
    counts=np.zeros((10,10),int)
    # الصف رقم العنقود والعمود الرقم الحقيقي. كل صورة تضيف واحداً إلى خلية واحدة.
    np.add.at(counts,(assignments,y),1)
    # يحدد أكبر عمود في كل صف الرقم الغالب. يمكن لعنقودين اختيار الرقم نفسه.
    majority=counts.argmax(axis=1)
    # نقلّل القيم السالبة لتعظيم مجموع المطابقات في تعيين واحد لواحد.
    rows,cols=linear_sum_assignment(-counts)
    return counts,majority,counts[rows,cols].sum()/len(y)

# نكتب كل جدول في ملف CSV يمكن فتحه ببرنامج الجداول.
def save(name, rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

# توحيد شكل الكتابة على الرسوم باستخدام خط Pillow.
def label(d,x,y,s,size=20):
    d.text((x,y),s,font=ImageFont.load_default(size=size),fill='#16304c')

# نرسم التشتت مقابل عدد العناقيد. اللون المميز يشير إلى العدد المختار للتجميع.
def charts(curve, points, ids):
    plot=Image.new('RGB',(960,450),'white')
    d=ImageDraw.Draw(plot)
    label(d,30,12,'PCA-50   /   Within-cluster sum of squares',26)
    low,high=min(v for k,v in curve),max(v for k,v in curve)
    for j in range(6):
        h=65+j*65
        d.line((108,h,915,h),'#d5e2eb',2)
        label(d,5,h-10,f'{high-(high-low)*j/5:,.0f}')
    dots=[(110+53*(k-5),390-325*(v-low)/max(1,high-low)) for k,v in curve]
    d.line(dots,'#146e87',4)
    for k,(x,y) in enumerate(dots,5):
        d.ellipse((x-6,y-6,x+6,y+6),'#d65a25' if k==10 else '#146e87')
        label(d,x-8,405,str(k))
    label(d,930,405,'k')
    plot.save(out/'elbow_plot.png')
    cloud=Image.new('RGB',(950,680),'white')
    d=ImageDraw.Draw(cloud)
    colors='#1261ab #d65516 #13956f #8549a3 #cd335b #69ac26 #a27424 #36436e #00aaca #ea9c07'.split()
    label(d,20,10,f't-SNE   /   {len(points)} samples by PCA cluster ID',26)
    # نحوّل الإحداثيات إلى مواضع على اللوحة. لون النقطة يتبع العنقود المتوقع.
    xy=(points-points.min(0))/np.ptp(points,axis=0)*[780,570]+[40,70]
    for (x,y),c in zip(xy,ids):
        d.ellipse((x-3,y-3,x+3,y+3),colors[c])
    for i,col in enumerate(colors):
        d.rectangle((865,80+i*53,883,98+i*53),col)
        label(d,898,78,str(i))
    cloud.save(out/'tsne_clusters.png')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data/raw')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    out=Path('demo_output' if args.quick else 'results')
    out.mkdir(exist_ok=True)
    x,y,indices=samples(args.data,args.quick)
    # الدالة تستقبل الصور فقط. تظهر التسميات في التقييم بعد اكتمال الملاءمة.
    models,curve,coords=study(x,args.quick)
    grid=Image.new('RGB',(1000,720),'#f1f6fb')
    draw=ImageDraw.Draw(grid)
    rows=[['input','majority_accuracy','purity','hungarian_accuracy','inertia','seconds','variance_kept']]
    for j,(name,m,centers,seconds,evr) in enumerate(models):
        counts,major,acc=table(y,m.labels_)
        # مجموع أكبر عدد في كل صف مقسوماً على حجم العينة يساوي دقة ربط الأغلبية.
        purity=counts.max(1).sum()/len(y)
        rows.append([name,*[round(float(v),5) for v in (purity,purity,acc,m.inertia_,seconds,evr)]])
        save(name+'_counts',[['cluster',*range(10)]]+[[i,*r] for i,r in enumerate(counts)])
        label(draw,24,j*360+4,name+'    /    cluster, majority digit and purity',25)
        for i,a in enumerate(centers):
            u,v=200*(i%5)+10,j*360+40+155*(i//5)
            label(draw,u,v,f'C{i}    {major[i]}    {counts[i].max()/max(1,counts[i].sum()):.1%}')
            # نحصر القيم في المجال الممكن قبل تحويل متوسط العنقود إلى صورة رمادية.
            tile=Image.fromarray((a.reshape(28,28).clip(0,1)*255).astype('uint8'))
            grid.paste(tile.resize((116,116)),(u+30,v+28))
    grid.save(out/'cluster_centers.png')
    save('clustering_metrics',rows)
    save('elbow',[['k','inertia']]+curve)
    # نربط كل قرار برقم الصف في مجموعة التدريب حتى نستطيع تدقيق حالات الخطأ.
    save('assignments',[['train_id','truth','raw_id','pca_id','pca_majority']]+
         list(zip(indices,y,models[0][1].labels_,m.labels_,major[m.labels_])))
    charts(curve,coords,m.labels_)
    for row in rows:
        print(*row)
