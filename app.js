const get = (id) => document.getElementById(id);
const video = get("video"), canvas = get("overlay"), pen = canvas.getContext("2d");
let records = [], byFrame = new Map(), spans = [], mediaURL, requestId = 0, activeButton;
let teamNames = ["Sin equipo asignado","Equipo 1","Equipo 2"];
const colors = ["#c1c1bf","#37a1ff","#ff535a"];
function parseCSV(input) {
  const [header,...lines] = input.trim().split(/\r?\n/);
  const keys = header.split(",");
  return lines.filter(Boolean).map(line => Object.fromEntries(line.split(",").map((value,i)=>[keys[i],value])));
}
function setRecords(pos, people) {
  if (!pos.length || !["frame","time","team","possessor_id"].every(k => k in pos[0])
      || !people.length || !["frame","track_id","role","x1","y1","x2","y2"].every(k => k in people[0])) {
    throw new Error("Los CSV requieren las columnas que genera analizar.py.");
  }
  records = pos.map(r=>({...r,time:Number(r.time),frame:Number(r.frame),team:Number(r.team)||0,
    possessor_id:r.possessor_id ? String(Number(r.possessor_id)) : ""}));
  byFrame = new Map();
  for (const person of people) {
    const frame = Number(person.frame);
    if (!byFrame.has(frame)) byFrame.set(frame,[]);
    byFrame.get(frame).push(person);
  }
  spans = [];
  records.forEach((r,i)=>{
    const end = records[i+1]?.time ?? r.time + (r.time-records[i-1]?.time || .04);
    const last = spans.at(-1);
    const key = [r.segment,r.possessor_id,r.team].join("|");
    if (last?.key === key) last.end=end;
    else spans.push({key,start:r.time,end,team:r.team,owner:r.possessor_id,segment:r.segment});
  });
  renderIndex();
  draw();
}
function seconds(value){return value.toFixed(2)+" s";}
function renderIndex() {
  activeButton=undefined;
  const list=get("segments"), filter=get("filter").value;
  list.replaceChildren();
  for (const span of spans.filter(s=>(filter==="all" || String(s.team)===filter) && s.end-s.start>=.12-1e-6)) {
    const button = document.createElement("button");
    button.type="button";button.className="segment";
    const time=document.createElement("strong");
    time.textContent=seconds(span.start);
    const description=document.createElement("span");
    description.textContent=span.owner ? teamNames[span.team]+" · #"+span.segment+":"+span.owner : "Sin poseedor";
    button.append(time,description);
    button.onclick=()=>{
      if(!video.currentSrc){get("status").textContent="Carga el MP4 para saltar al tramo.";return;}
      video.currentTime=Math.min(span.start,video.duration||span.start);
      if(activeButton)activeButton.removeAttribute("aria-current");
      button.setAttribute("aria-current","true");activeButton=button;
    };
    list.append(button);
  }
  if(!list.children.length)list.textContent="El filtro no contiene tramos.";
}
function draw() {
  if (!video.videoWidth) return;
  if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){
    canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  }
  pen.clearRect(0,0,canvas.width,canvas.height);
  canvas.hidden=!get("annotations").checked;
  if(canvas.hidden || !records.length)return;
  if(video.currentTime > records.at(-1).time + .25)return;
  let left=0,right=records.length-1;
  while(left<right){const mid=Math.ceil((left+right)/2);if(records[mid].time<=video.currentTime)left=mid;else right=mid-1;}
  const frame=records[left];
  pen.font="bold 16px Arial";pen.lineWidth=3;
  for(const p of byFrame.get(frame.frame) || []){
    const x=Number(p.x1), y=Number(p.y1), width=Number(p.x2)-x, height=Number(p.y2)-y;
    const color=p.role==="referee"?"#ffe148":colors[Number(p.team)]||colors[0];
    pen.strokeStyle=color;pen.strokeRect(x,y,width,height);
    pen.fillStyle="rgba(0,0,0,.78)";
    const label=(p.role==="referee"?"ARB":p.role==="goalkeeper"?"POR":"J")+" "+(Number(p.team)?"E"+p.team:"?")+" #"+p.track_id;
    pen.fillRect(x,Math.max(0,y-19),pen.measureText(label).width+7,19);
    pen.fillStyle=color;pen.fillText(label,x+3,Math.max(14,y-4));
    if(p.track_id===frame.possessor_id){
      pen.fillStyle="#b0fb64";pen.beginPath();pen.moveTo(x+width/2-9,y-32);pen.lineTo(x+width/2+9,y-32);pen.lineTo(x+width/2,y-21);pen.fill();
    }
  }
  if(frame.ball_x && frame.ball_y){pen.strokeStyle="#ffe148";pen.beginPath();pen.arc(Number(frame.ball_x),Number(frame.ball_y),9,0,Math.PI*2);pen.stroke();}
}
async function fixture() {
  const id=++requestId, clip=get("clip").value;
  teamNames=clip==="clip_1"?["Sin equipo asignado","Blanco","Rojo"]:["Sin equipo asignado","Blanco","Azul oscuro"];
  if(mediaURL)URL.revokeObjectURL(mediaURL);
  mediaURL=undefined;video.removeAttribute("src");video.load();get("cover").hidden=false;get("video-file").value="";
  try{
    const [pos,people]=await Promise.all(["posesion","jugadores"].map(async(name)=>{
      const r=await fetch("evidence/"+clip+"/"+name+"_por_frame.csv");if(!r.ok)throw new Error("No se encontró el registro.");return parseCSV(await r.text());
    }));
    if(id!==requestId)return;
    setRecords(pos,people);
    get("status").textContent="Carga el MP4 original de 20 s. Consulta las fuentes y la preparación en el README.";
  }catch(e){if(id===requestId)get("status").textContent=e.message+" Abre el visor mediante el servidor local.";}
}
get("clip").onchange=fixture;
get("local-demo").onclick=async()=>{
  const clip=get("clip").value;
  const url="videos/"+clip+".mp4";
  try{
    const response=await fetch(url,{method:"HEAD"});
    if(!response.ok)throw new Error();
    if(clip!==get("clip").value)return;
    if(mediaURL)URL.revokeObjectURL(mediaURL);
    mediaURL=undefined;video.src=url;get("cover").hidden=true;
    get("status").textContent="Video de ejemplo abierto. Selecciona un tramo para revisarlo.";
  }catch{get("status").textContent="Prepara el clip con descargar_demo.py o selecciona su MP4.";}
};
get("filter").onchange=renderIndex;
get("video-file").onchange=(event)=>{
  const file=event.target.files[0];if(!file)return;
  if(mediaURL)URL.revokeObjectURL(mediaURL);
  mediaURL=URL.createObjectURL(file);video.src=mediaURL;get("cover").hidden=true;
};
get("use-custom").onclick=async()=>{
  const pos=get("pos-file").files[0], people=get("people-file").files[0];
  if(!pos || !people){get("status").textContent="Selecciona ambos CSV.";return;}
  try{requestId++;teamNames=["Sin equipo asignado","Equipo 1","Equipo 2"];setRecords(parseCSV(await pos.text()),parseCSV(await people.text()));get("status").textContent="Registros propios abiertos. Comprueba que el MP4 corresponda a los CSV.";}
  catch(e){get("status").textContent=e.message;}
};
get("annotations").onchange=draw;
for(const event of ["loadeddata","seeked","timeupdate","pause"])video.addEventListener(event,draw);
video.addEventListener("error",()=>{if(video.currentSrc)get("status").textContent="El navegador no pudo decodificar este archivo."});
if("requestVideoFrameCallback" in video){
  const refresh=()=>{draw();video.requestVideoFrameCallback(refresh);};
  video.requestVideoFrameCallback(refresh);
}
get("download").onclick=()=>{
  const content="inicio_s,fin_s,equipo,segmento,id_temporal\n"+spans.map(s=>[s.start.toFixed(3),s.end.toFixed(3),s.team,s.segment,s.owner].join(",")).join("\n");
  const url=URL.createObjectURL(new Blob([content],{type:"text/csv;charset=utf-8"}));const link=document.createElement("a");
  link.href=url;link.download="indice_cancha_clara.csv";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
fixture();
