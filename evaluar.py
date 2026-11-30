"""Evalúa los clasificadores congelados una vez sobre el lote nuevo etiquetado."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
CLIPS = ('clip_1', 'clip_2')

def scores(actual, predicted, classes):
    matrix = np.array([[np.sum((actual == a) & (predicted == b)) for b in classes] for a in classes])
    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return dict(n=int(len(actual)), correctos=int(np.trace(matrix)), accuracy=float(np.mean(actual == predicted)),
                macro_f1=float(f1.mean()), clases=list(map(int, classes)), matriz=matrix.tolist())

def main():
    report, rows = {}, []
    for clip in CLIPS:
        data = np.load(ROOT / 'evidence' / clip / 'prueba_final.npz')
        model = np.load(ROOT / 'evidence' / clip / 'clasificador_uniformes.npz')
        classes = model['classes']
        labels = data['truth']
        centers = np.stack([data['train_rgb'][model['labels'] == c].mean(0) for c in classes])
        color = classes[((data['test_rgb'][:,None] - centers[None,:])**2).sum(2).argmin(1)]
        siglip = classes[(data['test_embeddings'] @ model['coef'].T + model['intercept']).argmax(1)]
        report[clip] = {'color':scores(labels,color,classes),'siglip':scores(labels,siglip,classes)}
        for i, label, a, b in zip(data['ids'], labels, color, siglip):
            rows.append(dict(clip=clip,recorte=int(i),referencia=int(label),color=int(a),siglip=int(b)))
    for method in ('color', 'siglip'):
        actual = np.array([r['referencia'] for r in rows])
        pred = np.array([r[method] for r in rows])
        report.setdefault('agregado',{})[method] = scores(actual,pred,np.unique(actual))
    folder = ROOT/'evidence'
    (folder/'evaluacion_final.json').write_text(json.dumps(report,indent=2))
    with (folder/'predicciones_finales.csv').open('w') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report,indent=2))
if __name__ == '__main__':
    main()
