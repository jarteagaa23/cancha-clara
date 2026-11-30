"""Lógica temporal y recorte de torso, procedentes del cuaderno de entrenamiento."""
import math
import cv2

def torso(frame, box):
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = map(float,box)
    bw,bh = x2-x1,y2-y1
    xa,xb = max(0,int(x1+.15*bw)),min(w,int(x2-.15*bw))
    ya,yb = max(0,int(y1+.15*bh)),min(h,int(y1+.60*bh))
    if xb-xa<4 or yb-ya<4: return None
    return cv2.cvtColor(frame[ya:yb,xa:xb],cv2.COLOR_BGR2RGB)

class PosesionTemporal:
    def __init__(self, fps, seconds=.12):
        self.required=max(2,math.ceil(fps*seconds))
        self.candidate=None;self.count=0
    def update(self,candidate):
        if candidate is None:
            self.candidate=None;self.count=0
            return None
        if candidate==self.candidate: self.count+=1
        else: self.candidate=candidate;self.count=1
        return candidate if self.count>=self.required else None

def candidato_poseedor(ball,people,radius=.45,margin=.12):
    if ball is None: return None
    distances=[]
    for p in people:
        if p['role']=='referee': continue
        x1,y1,x2,y2=p['box']
        height=max(1.,y2-y1)
        # Distancia al segmento inferior de la caja: aproximación de ambos pies.
        near_x=min(max(ball[0],x1),x2)
        distance=math.hypot(ball[0]-near_x,ball[1]-y2)/height
        if distance<=radius: distances.append((distance,p['id']))
    distances.sort()
    if not distances or (len(distances)>1 and distances[1][0]-distances[0][0]<margin): return None
    return distances[0][1]

class SelectorBalon:
    def __init__(self, max_gap=.20, max_jump=.15):
        self.prev=None;self.last=-999
        self.max_gap = max_gap
        self.max_jump = max_jump
    def update(self,detections,index,fps,width,height):
        if not detections: return None
        diag=math.hypot(width,height)
        recent=self.prev is not None and (index-self.last)/fps<=self.max_gap
        ranked=[]
        for box,confidence in detections:
            center=((box[0]+box[2])/2,(box[1]+box[3])/2)
            dist=math.dist(center,self.prev)/diag if recent else 0.
            elapsed=max(1,index-self.last) if recent else 1
            if recent and dist>self.max_jump*elapsed: continue
            score=float(confidence)-2*dist
            ranked.append((score,center,box,float(confidence)))
        ranked.sort(key=lambda x:x[0],reverse=True)
        if not ranked: return None
        # Dos balones de confianza parecida en posiciones distintas: abstención.
        if len(ranked)>1 and ranked[0][0]-ranked[1][0]<.08 and math.dist(ranked[0][1],ranked[1][1])>.02*diag:
            return None
        _,center,box,confidence=ranked[0]
        self.prev=center;self.last=index
        return dict(center=center,box=box,confidence=confidence)

