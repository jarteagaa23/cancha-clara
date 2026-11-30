"""Descarga de los clips públicos enlazados por el cuaderno Football AI."""
from pathlib import Path
import subprocess
import shutil
import gdown
IDS = {'clip_1':'12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF',
       'clip_2':'19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf'}
if shutil.which('ffmpeg') is None:
    raise SystemExit('Instala FFmpeg y vuelve a ejecutar el comando.')
folder = Path('videos')
folder.mkdir(exist_ok=True)
for name, ident in IDS.items():
    original = folder / f'{name}_original.mp4'
    output = folder / f'{name}.mp4'
    if output.exists():
        continue
    if not original.exists() and not gdown.download(id=ident,output=str(original)):
        raise SystemExit(f'No se pudo descargar {name}. Consulta los enlaces del README.')
    subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(original),'-t','20','-an',
                    '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
