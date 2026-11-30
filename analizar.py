"""Aplica los modelos de Cancha Clara a un MP4 con una calibración de uniformes."""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from transformers import AutoImageProcessor, SiglipVisionModel

from temporal import torso, PosesionTemporal, SelectorBalon, candidato_poseedor

ROOT = Path(__file__).resolve().parent
ENCODER = 'google/siglip-base-patch16-224'
ROLES = {1: ('player',1), 2: ('player',2), 3: ('referee',0),
         4: ('goalkeeper',1), 5: ('goalkeeper',2)}

class Uniformes:
    def __init__(self, device):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(ENCODER,use_fast=False)
        self.encoder = SiglipVisionModel.from_pretrained(ENCODER).eval().to(device)
    @torch.inference_mode()
    def features(self, crops):
        data = self.processor(images=crops,return_tensors='pt')
        vector = self.encoder(pixel_values=data['pixel_values'].to(self.device)).pooler_output
        return torch.nn.functional.normalize(vector,dim=-1).cpu().numpy()
    def load(self, calibration):
        if calibration.is_file():
            with np.load(calibration) as data:
                self.coef,self.intercept,self.classes,self.centers,self.radii = (data[k] for k in
                    ['coef','intercept','classes','centers','radii'])
            return
        from sklearn.linear_model import LogisticRegression
        crops, labels = [], []
        for label in ROLES:
            for p in sorted((calibration/str(label)).glob('*.png')):
                with Image.open(p) as im: crops.append(im.convert('RGB'))
                labels.append(label)
        if not all(labels.count(c) >= 6 for c in (1,2)):
            raise ValueError('La calibración requiere al menos seis recortes PNG por equipo en carpetas 1 y 2.')
        x = np.concatenate([self.features(crops[i:i+16]) for i in range(0,len(crops),16)])
        model = LogisticRegression(C=10,class_weight='balanced',max_iter=1000,random_state=42).fit(x,labels)
        if len(model.classes_) == 2:
            self.coef = np.concatenate([np.zeros_like(model.coef_),model.coef_])
            self.intercept = np.r_[0.,model.intercept_]
        else:
            self.coef,self.intercept = model.coef_,model.intercept_
        self.classes = model.classes_
        self.centers = np.stack([x[np.array(labels)==c].mean(0) for c in self.classes])
        self.radii = np.array([max(.08,1.5*np.quantile(np.linalg.norm(x[np.array(labels)==c]-center,axis=1),.95))
                              for c,center in zip(self.classes,self.centers)])
    def probabilities(self, crops):
        features = self.features(crops)
        z = features @ self.coef.T + self.intercept
        p = np.exp(z-z.max(1,keepdims=True))
        p /= p.sum(1,keepdims=True)
        p[np.linalg.norm(features-self.centers[p.argmax(1)],axis=1)>self.radii[p.argmax(1)]] = 0
        return p

def tracker(device):
    return BOTSORT(SimpleNamespace(track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,
        track_buffer=60,match_thresh=.85,fuse_score=True,gmc_method='sparseOptFlow',
        proximity_thresh=.5,appearance_thresh=.25,with_reid=False,model='auto',device=device))

def ball_candidates(frame, model, device, tiles):
    height,width = frame.shape[:2]
    tw,th = int(width*.6),int(height*.6)
    regions = [(0,0,width,height)]
    if tiles:
        regions += [(x,y,x+tw,y+th) for x in (0,width-tw) for y in (0,height-th)]
    hits = []
    for x,y,xx,yy in regions:
        pred = model(frame[y:yy,x:xx],imgsz=960,conf=.15,device=device,verbose=False)[0]
        for box,score in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.conf.cpu().numpy()):
            hits.append(((box + [x,y,x,y]).tolist(),float(score)))
    boxes = [[a,b,c-a,d-b] for (a,b,c,d),_ in hits]
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes,[v for _,v in hits],.15,.4)
    return [hits[i] for i in np.asarray(keep,dtype=int).ravel()]

def save_csv(path, rows, fields):
    with path.open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--calibracion',type=Path,required=True)
    parser.add_argument('--salida',type=Path,required=True)
    parser.add_argument('--segundos',type=float,default=30.)
    parser.add_argument('--sin-mosaicos',action='store_true')
    args = parser.parse_args()
    if not (0 < args.segundos <= 30):
        parser.error('El límite debe estar entre 0 y 30 segundos.')
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error('No se puede abrir el archivo de video.')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0:
        parser.error('El video requiere una tasa de cuadros válida.')
    args.salida.mkdir(parents=True,exist_ok=True)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu': torch.set_num_threads(4)
    people_model = YOLO(ROOT/'models/personas_best.pt')
    ball_model = YOLO(ROOT/'models/balon_best.pt')
    head = Uniformes(device); head.load(args.calibracion)
    tracking = tracker(device); selector = SelectorBalon(); possession = PosesionTemporal(fps)
    history = defaultdict(lambda:deque(maxlen=12))
    frames,boxes = [],[]
    previous = None
    segment = 0
    ids = [k for k,v in people_model.names.items() if v in {'player','goalkeeper','referee'}]
    try:
        for index in range(int(fps*args.segundos)):
            ok, frame = cap.read()
            if not ok: break
            hsv = cv2.cvtColor(cv2.resize(frame,(160,90)),cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256]);cv2.normalize(hist,hist)
            if previous is not None and cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA)>.65:
                segment+=1;tracking=tracker(device);selector=SelectorBalon()
                possession=PosesionTemporal(fps);history.clear()
            previous=hist
            raw = people_model(frame,classes=ids,imgsz=960,conf=.10,device=device,verbose=False)[0].boxes.cpu().numpy()
            neutral = raw.data.copy();neutral[:,5] = 0
            objects,crops,pending = [],[],[]
            for track in tracking.update(Boxes(neutral,frame.shape[:2]),frame):
                identity = int(track[4]); box = track[:4].tolist()
                role = people_model.names[int(raw.cls[int(track[7])])]
                objects.append(dict(id=identity,box=box,role=role,team=0,score=0.))
                if not history[identity] or index%8==0:
                    patch = torso(frame,box)
                    if patch is not None:
                        crops.append(Image.fromarray(patch));pending.append(identity)
            if crops:
                for identity,p in zip(pending,head.probabilities(crops)):
                    history[identity].append(p)
            for person in objects:
                if history[person['id']]:
                    avg = np.mean(history[person['id']],axis=0);pos = int(avg.argmax())
                    person['score'] = float(avg[pos])
                    if avg[pos]>=.65: person['role'],person['team'] = ROLES[int(head.classes[pos])]
            h,w = frame.shape[:2]
            ball = selector.update(ball_candidates(frame,ball_model,device,not args.sin_mosaicos),index,fps,w,h)
            x,y = ball['center'] if ball else ('','')
            owner = possession.update(candidato_poseedor((x,y) if ball else None,objects))
            team = next((p['team'] for p in objects if p['id']==owner),0)
            frames.append(dict(frame=index,time=index/fps,segment=segment,possessor_id=owner,team=team,
                               ball_visible=bool(ball),ball_x=x,ball_y=y))
            for p in objects:
                a,b,c,d = p['box']
                boxes.append(dict(frame=index,time=index/fps,segment=segment,track_id=p['id'],role=p['role'],
                                  team=p['team'],team_score=p['score'],x1=a,y1=b,x2=c,y2=d,possessor=p['id']==owner))
            if index%25==0:print(f'Procesados {index+1} cuadros',flush=True)
    finally:
        cap.release()
    if not frames:raise ValueError('No hay fotogramas para analizar.')
    save_csv(args.salida/'posesion_por_frame.csv',frames,list(frames[0]))
    save_csv(args.salida/'jugadores_por_frame.csv',boxes,
             ['frame','time','segment','track_id','role','team','team_score','x1','y1','x2','y2','possessor'])
    (args.salida/'configuracion.json').write_text(json.dumps(dict(fps=fps,frames=len(frames),video=args.video.name)))
    print(f'Registros disponibles en {args.salida}')
if __name__ == '__main__':
    main()
