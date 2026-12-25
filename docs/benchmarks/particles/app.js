"use strict";
const $ = id => document.getElementById(id);
const {cases, gates} = BENCH;
const names = {fine: "Fine", reference: "Reference", coarse: "Coarse"};
// Display order is explicit because numeric keys do not preserve insertion order.
const methods = {
  "pitch-yolo": ["Main · YOLO", "#1554ac", ""],
  "pitch-center": ["Main · Center", "#087463", ""],
  "pitch-rf": ["Main · RF-DETR", "#893d96", ""],
  "011": ["0.1.1 · YOLO", "#75529c", "3 3"],
  "022": ["0.2.2 · YOLO", "#2156a3", "9 4"],
  "030": ["0.3.0 · YOLO", "#496879", "2 3"],
  "center": ["0.3.0 · Center", "#856000", "4 2 9 2"],
  "rf": ["0.3.0 · RF-DETR", "#ac3276", "8 3 2 3"],
  "phase": ["0.3.0 · YOLO + phase", "#0e86ae", "7 3"],
  "center-phase": ["0.3.0 · Center + phase", "#00725a", ""],
  "rihvr": ["RIHVR · oracle", "#ca500c", "12 3"],
  "dual-022": ["0.2.2 · YOLO", "#2156a3", "9 4"],
  "dual-phase": ["0.3.0 · YOLO + phase", "#0e86ae", "7 3"],
  "dual-center": ["0.3.0 · Center + phase", "#00725a", ""]
};
const order = ["pitch-yolo","pitch-center","pitch-rf","center-phase","phase","030","center","rf","022","011","rihvr","dual-022","dual-phase","dual-center"];
const state = {scene:"reference", dual:false, gate:3, field:1, selected:new Set(), inspect:"", limit:0, focus:null};
let data, visible, enabled, scores, unit, axisMax, histogramMax, cdfScale;
const num = (v,d=2) => Number.isFinite(v) ? v.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d}) : "–";
const short = v => Number.isFinite(v) ? String(Number(v.toPrecision(3))) : "–";
const pct = (v,d=1) => Number.isFinite(v) ? num(100*v,d)+"%" : "–";
const mean = a => a.length ? a.reduce((a,b)=>a+b,0)/a.length : NaN;
const sort = a => [...a].sort((x,y)=>x-y);
function quantile(a,p) {
  if (!a.length) return NaN;
  const pos=(a.length-1)*p, i=Math.floor(pos);
  return a[i]+(pos-i)*(a[Math.ceil(pos)]-a[i]);
}
function marker(m, line=false) {
  const [,color,dash]=methods[m];
  return line ? `<svg width="28" height="12" class="mark" aria-hidden="true"><path d="M0,6 H28" fill="none" stroke="${color}" stroke-width="3" stroke-dasharray="${dash}"/></svg>` :
    `<svg width="10" height="10" class="mark" aria-hidden="true"><circle cx="5" cy="5" r="4.8" fill="${color}"/></svg>`;
}
function methodLabel(m) {
  return `<span class="method">${marker(m,true)}${methods[m][0]}</span>`;
}
function choice(parent,label,active,action) {
  const b=document.createElement("button");
  b.classList.toggle("active",active);
  b.setAttribute("aria-pressed",String(active));
  b.innerHTML=label;
  b.onclick=action;
  $(parent).append(b);
  return b;
}
function selectDefault() {
  data=cases[state.scene];
  const [lo,hi]=data.diameter, step=(hi-lo)/3;
  $("sizeGroup").innerHTML='<option value="-1">All sizes</option>'+[0,1,2].map(i=>
    `<option value="${i}">${short(lo+step*i)}–${short(lo+step*(i+1))}</option>`).join("");
  visible=order.filter(m=>data.rows[m] && m.startsWith("dual-")===state.dual);
  const primary=state.dual?"dual-center":state.scene==="reference"?"center-phase":"pitch-center";
  state.selected=new Set(visible.filter(m=>[state.scene==="reference"?"022":"center", "dual-022", "rihvr", primary].includes(m)));
  if (!state.selected.size) state.selected.add(visible[0]);
  state.inspect=visible.includes(primary)?primary:visible[0];
  state.focus=null;
  $("rescale").checked=false;
}
function controls() {
  for (const id of ["cases","views","gates","fields"]) $(id).replaceChildren();
  for (const [key,c] of Object.entries(cases)) {
    choice("cases",`<b>${names[key]}</b> <span>${c.pitch} µm/px</span>`,state.scene===key,()=>{
        state.scene=key;
        if (key!=="reference") state.dual=false;
        selectDefault(); render();
      });
  }
  [false,true].forEach(dual=>{
    const b=choice("views",dual?"Dual":"Single",dual===state.dual,()=>{state.dual=dual;selectDefault();render()});
    b.disabled=dual && state.scene!=="reference";
    if (b.disabled) b.title="Dual-camera results are available on the reference grid only.";
  });
  gates.forEach((g,i)=>choice("gates",String(g),i===state.gate,()=>changeGate(i)));
  ["XY","Depth","Diameter"].forEach((s,i)=>choice("fields",s,i===state.field,()=>{
    state.field=i; controls(); distributions(true);
  }));
  const end=(data.start+data.step*(data.planes-1))/1000;
  $("geometry-text").textContent=`Depth ${data.start/1000}–${end} mm   ·   Diameter ${data.diameter.join("–")} µm   ·   ${num(data.planes,0)} planes   ·   ${data.count} particles/frame`;
  $("context").textContent=`${gates[state.gate]*data.pitch} µm gate · ${data.truth.length*data.count} targets`;
  $("rescaleLabel").hidden=state.field!==2 || data.pitch===10;
}
function changeGate(i) {
  state.gate=i;state.focus=null;render();
}
function match(row,gate) { return Array.isArray(row[5]) ? row[5][gate] : row[5] }
function evaluate(c,m,gate) {
  const pairs=[], frames=[], err=[[],[],[],[]];
  let n=0, count=0;
  c.rows[m].frames.forEach((pred,f)=>{
    const before=pairs.length;
    n+=c.truth[f].length;
    count+=pred.length;
    pred.forEach((p,j)=>{
      const i=match(p,gate);
      if (i<0) return;
      const t=c.truth[f][i], e=[Math.hypot(p[0]-t[0],p[1]-t[1]),p[2]-t[2],p[3]-t[3],p[4]-t[3]];
      pairs.push([f+1,i,j,...t,...p.slice(0,5),...e]);
      e.forEach((v,k)=>err[k].push(v));
    });
    const correct=pairs.length-before,truth=c.truth[f].length,total=pred.length;
    frames.push({frame:f+1,correct,truth,total,recall:correct/truth,precision:total?correct/total:NaN,f1:2*correct/(truth+total)});
  });
  const tp=pairs.length;
  return {m,gate:gates[gate],n,count,tp,pairs,frames,err,recall:tp/n,precision:count?tp/count:NaN,f1:2*tp/(n+count),
    time:c.rows[m].timing.seconds_per_frame};
}
function table(id,headers,rows) {
  $(id).innerHTML=`<thead><tr>${headers.map(s=>`<th scope="col">${s}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(r=>`<tr>${r.map(s=>`<td>${s}</td>`).join("")}</tr>`).join("")}</tbody>`;
}
function renderScores() {
  const mx=Math.max(...visible.map(m=>scores[m][state.gate].time));
  table("scores",["Method","TP / FP / FN","Recall","Precision","F1","Depth MAE<br>[µm]","Diameter MAE<br>[µm]","Time [s/frame]"],
    visible.map(m=>{
      const s=scores[m][state.gate];
      const check=`<label><input type="checkbox" data-id="${m}" ${state.selected.has(m)?"checked":""}>
      <span>${marker(m)}${methods[m][0]}</span></label>`;
      return [check,`${s.tp} / ${s.count-s.tp} / ${s.n-s.tp}`,pct(s.recall,2),pct(s.precision,2),num(s.f1,4),
        num(mean(s.err[1].map(Math.abs))),num(mean(s.err[2].map(Math.abs)),3),
        `<div class="speed"><i><b style="width:${s.time/mx*100}%"></b></i>${num(s.time,3)}</div>`];
    }));
  for (const b of $("scores").querySelectorAll("input")) {
    b.onchange=()=>{
      if (b.checked) state.selected.add(b.dataset.id);
      else if (state.selected.size>1) state.selected.delete(b.dataset.id);
      else { b.checked=true;return }
      plots();
    };
  }
  $("foot").textContent=(state.dual?"Dual results use the same targets and an additional sensor plane. ":"Single-view methods share every primary image. ")+
    "Rows without phase use portable-torch. "+
    (state.scene==="reference"?"Phase uses the 16-plane stride and 56-tap projection. ":"Phase overlap and dual input are only benchmarked at 10 µm/px. ")+
    (state.dual?"":"RIHVR diameter is a component-width proxy.");
  $("sampling").textContent=state.dual?"":`Main (9b37f0f) converts learned sizes by ×${data.pitch/10} before the fallback rule. Release rows retain their original values.`;
}
function render() {
  controls();
  scores=Object.fromEntries(visible.map(m=>[m,gates.map((_,i)=>evaluate(data,m,i))]));
  renderScores(); plots(); inspection(); protocol();
}
function plots() {
  enabled=visible.filter(m=>state.selected.has(m));
  $("legend").innerHTML=$("gatelegend").innerHTML=enabled.map(methodLabel).join("");
  distributions(true); gatePlots();
}
$("reset").onclick=()=>{showFrameCdf=false;state.gate=3;state.field=1;$("zoom").value="auto";$("miss").disabled=$("common").checked=$("miss").checked=$("tails").checked=false;selectDefault();render()};
$("all").onclick=()=>{state.selected=new Set(visible);renderScores();plots()};
$("common").onchange=()=>{
  if ($("common").checked) $("miss").checked=false;
  $("miss").disabled=$("common").checked;
  distributions(true);
};
$("zoom").onchange=()=>distributions(false);
$("tails").onchange=()=>{$("zoom").value="auto";distributions(true)};
for(const id of ["rescale","miss"]) $(id).onchange=()=>distributions(true);

// Use a boxed plotting area and physical tick labels. Also support narrow screens.
function size(id) {
  const mobile=$(id).clientWidth<430;
  return mobile ? {width:380,height:300,l:59,r:21,t:18,b:60,font:15} :
    {width:540,height:340,l:66,r:27,t:16,b:67,font:17};
}
function chart(id,xlabel,ylabel,xmap,xticks,top,yTicks,draw,action) {
  const {width,height,l,r,t,b,font}=size(id), w=width-l-r,h=height-t-b;
  const x=v=>l+w*xmap(v),y=v=>t+h*(1-v/top);
  const text=(a,b,s,anchor="middle")=>`<text x="${a}" y="${b}" text-anchor="${anchor}" font-size="${font}">${s}</text>`;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${ylabel} by ${xlabel}">
    <defs><clipPath id="clip-${id}"><rect x="${l-1}" y="${t-1}" width="${w+2}" height="${h+2}"/></clipPath></defs>
    <rect x="${l}" y="${t}" width="${w}" height="${h}" stroke="#000" fill="white" stroke-width="1.7"/>`;
  for (const v of xticks) {
    const xx=x(v);
    svg+=`<path d="M${xx},${t}v6 M${xx},${t+h}v-6" stroke="#000" stroke-width="1.4"/>`;
    svg+=text(xx,t+h+font+6,short(v));
  }
  for(const v of yTicks){
    const yy=y(v);
    svg+=`<path d="M${l},${yy}h6 M${l+w},${yy}h-6" stroke="#000" stroke-width="1.4"/>`;
    svg+=text(l-9,yy+font*.35,short(v),"end");
  }
  svg+=`<g font-weight="500">${text(l+w/2,height-9,xlabel)}
    <text transform="translate(${font+1} ${t+h/2}) rotate(-90)" text-anchor="middle" font-size="${font}">${ylabel}</text></g>
    <g clip-path="url(#clip-${id})">${draw(x,y,t,h)}</g></svg>`;
  $(id).innerHTML=svg;
  const elem=$(id).firstChild;
  if(action) {
    const move=ev=>{
      const bounds=elem.getBoundingClientRect();
      const rel=((ev.clientX-bounds.left)*width/bounds.width-l)/w;
      if(rel>=-.035 && rel<=1.035)action(Math.min(1,Math.max(0,rel)),x,y);
    };
    elem.onclick=move;
    if(id==="cdf") elem.onpointermove=ev=>{if(ev.pointerType==="mouse")move(ev)};
  }
  return x;
}
const xy=(a,b)=>a.toFixed(2)+","+b.toFixed(2);
function line(m,d,opacity=1) {
  return `<path fill="none" stroke="${methods[m][1]}" stroke-width="2.6" stroke-linejoin="round" stroke-dasharray="${methods[m][2]}" opacity="${opacity}" d="${d}"/>`;
}
let showFrameCdf=false;
function gatePlots() {
  $("detectionView").replaceChildren();
  for (const [title,v] of [["XY gates",false],["Frame CDF",true]])
    choice("detectionView",title,showFrameCdf===v,()=>{showFrameCdf=v;gatePlots()});
  table("perframe",["Method","Frame","TP","FP","FN","Recall","Precision","F1"],
    enabled.flatMap(m=>scores[m][state.gate].frames.map(f=>
      [methodLabel(m),f.frame,f.correct,f.total-f.correct,f.truth-f.correct,pct(f.recall,2),pct(f.precision,2),num(f.f1,4)])));
  $("gateHelp").textContent=showFrameCdf?
    "Each step counts the fraction of frames with a score at or below the threshold. Only five frames are available per geometry. A curve farther right means higher scores.":
    "Each point uses a new one-to-one assignment. Click near a gate to update the report. Overlapping curves can be separated using the row checkboxes.";
  if (showFrameCdf) {
    $("gatenote").textContent=`Per-frame recall and precision at ${gates[state.gate]} px (${gates[state.gate]*data.pitch} µm).`;
    for(const metric of ["recall","precision"]){
      const axis=metric==="recall"?"Recall [%]":"Precision [%]";
      const points=enabled.map(m=>sort(scores[m][state.gate].frames.map(f=>f[metric]*100).filter(Number.isFinite)));
      const minimum=Math.min(95,Math.floor(Math.min(...points.flat())/5)*5);
      const ticks=Array.from({length:6},(_,i)=>minimum+(100-minimum)*i/5);
      chart(metric,axis,"Frames [%]",v=>(v-minimum+1)/(102-minimum),ticks,100,[0,20,40,60,80,100],(x,y)=>
        points.map((values,j)=>{
          let path="M"+xy(x(minimum-1),y(0));
          values.forEach((v,i)=>path+="H"+x(v)+"V"+y((i+1)*100/values.length));
          return line(enabled[j],path+"H"+x(101));
        }).join(""));
      $(metric).firstChild.style.cursor="default";
    }
    return;
  }
  $("gatenote").textContent="Gates in physical units are "+gates.map(v=>v*data.pitch).join(", ")+" µm.";
  for(const metric of ["recall","precision"]) {
    chart(metric,"XY gate [px]",metric==="recall"?"Recall [%]":"Precision [%]",v=>Math.log2(v*2)/4,gates,
      100,[0,20,40,60,80,100],(x,y,t,h)=>{
        let p=`<rect x="${x(gates[state.gate])-7}" y="${t+1}" width="14" height="${h-2}" fill="#dcece8"/>`;
        for(const m of enabled) {
          const points=scores[m].filter(s=>Number.isFinite(s[metric])).map(s=>xy(x(s.gate),y(100*s[metric])));
          if(!points.length)continue;
          p+=line(m,"M"+points.join("L"));
          p+=points.map(pt=>`<g transform="translate(${pt})"><circle r="3.7" fill="white" stroke="${methods[m][1]}" stroke-width="2.1"/></g>`).join("");
        }
        return p;
      },u=>changeGate(Math.round(u*4)));
  }
}

function niceUpper(v) {
  const base=10**Math.floor(Math.log10(v||1));
  return [1,1.5,2,3,4,5,6,8,10].find(s=>s*base>=v)*base || base*10;
}
function activeField() {return state.field===2 && $("rescale").checked && data.pitch!==10 ? 3 : state.field}
function sharedTargets() {
  if (!$("common").checked) return null;
  const sets=enabled.map(m=>new Set(scores[m][state.gate].pairs.map(r=>r[0]+"-"+r[1])));
  return new Set([...sets[0]].filter(k=>sets.every(s=>s.has(k))));
}
$("sizeGroup").onchange=()=>distributions(true);
function inGroup(diameter) {
  const i=Number($("sizeGroup").value);
  const [lo,hi]=data.diameter;
  return i===-1||Math.min(2,Math.floor(3*(diameter-lo)/(hi-lo)))===i;
}
function acceptedPairs(m,common) {
  const pairs=scores[m][state.gate].pairs;
  return pairs.filter(r=>inGroup(r[6]) && (!common || common.has(r[0]+"-"+r[1])));
}
let plotted=[];
function series() {
  const common=sharedTargets();
  const count=data.truth.reduce((s,rows)=>s+rows.filter(r=>inGroup(r[3])).length,0);
  return enabled.map(m=>{
    const score=scores[m][state.gate];
    const values=acceptedPairs(m,common).map(r=>r[12+activeField()]);
    return {m,score,values,abs:sort(values.map(Math.abs)),den:$("miss").checked?count:values.length};
  });
}
function distributions(reset) {
  const key=activeField(),s=series(),isXY=key===0;
  plotted=s;
  unit=isXY?"px":"µm";
  const field=["XY","Depth","Diameter","Pitch-adjusted diameter"][key];
  const signed=isXY?"XY distance":field+" error";
  const all=$("miss").checked;
  $("distnote").textContent=key===3?"Plot only. Rescales historical learned sizes after fallback selection. Main, fallback values and RIHVR stay unchanged.":
    "Use the slider or move over the cumulative curve to read the fraction within an error limit.";
  if ($("sizeGroup").value!=="-1") $("distnote").textContent+=" The diameter filter applies only to these error plots, their table and match export.";
  $("cdfTitle").textContent="Cumulative absolute error";
  $("histTitle").textContent=isXY?"Lateral distance":"Signed error distribution";
  const p=$("tails").checked?1:.99;
  axisMax=niceUpper(Math.max(.0001,...s.map(a=>quantile(a.abs,p)||0)));
  const zoom=$("zoom").value;
  const typical=quantile(sort(s.map(a=>quantile(a.abs,.99)).filter(Number.isFinite)),.5);
  histogramMax=zoom==="auto" ? (p===1?axisMax:niceUpper(Math.max(.0001,typical||axisMax))) : axisMax/Number(zoom);
  const knee=[.05,5,.1,.1][key];
  const transform=v=>Math.log1p(v/knee)/Math.log1p(axisMax/knee);
  const inverse=u=>knee*Math.expm1(u*Math.log1p(axisMax/knee));
  const ticks=[0];
  const minSpace=$("cdf").clientWidth<430 ? .20 : .15;
  for (let exp=-4; exp<=Math.ceil(Math.log10(axisMax)); exp++) {
    for(const mult of [1,2,5]) {
      const v=mult*10**exp;
      if(transform(v)-transform(ticks.at(-1))>=minSpace && transform(v)<=1-minSpace) ticks.push(v);
    }
  }
  ticks.push(axisMax);
  cdfScale=chart("cdf",`${isXY?"XY distance":"Absolute "+field.toLowerCase()+" error"} [${unit}]`,
    all?"All targets [%]":"Matched particles [%]",transform,ticks,100,[0,20,40,60,80,100],(x,y,t,h)=>{
      let svg="";
      for(const a of s) {
        if(!a.den)continue;
        let path="M"+xy(x(0),y(0));
        for(let i=0;i<a.abs.length && a.abs[i]<=axisMax;i++)
          path+="H"+x(a.abs[i]).toFixed(2)+"V"+y(100*(i+1)/a.den).toFixed(2);
        svg+=line(a.m,path+"H"+x(axisMax));
      }
      return svg+`<path id="pointer" stroke="#111" stroke-width="1.6" stroke-dasharray="3 3" d="M0,${t}v${h}"/>`;
    },u=>readLimit(inverse(u)));
  if(reset) state.limit=Math.min(axisMax,[.5,100,2,2][key]);
  $("threshold").oninput=()=>readLimit(inverse(Number($("threshold").value)/1000));
  readLimit(state.limit);
  const lo=isXY?0:-histogramMax, hi=histogramMax;
  const bins=isXY?25:41, step=(hi-lo)/bins;
  const hist=s.map(({m,values})=>{
    const h=Array(bins).fill(0);
    for(const v of values)if(v>=lo&&v<=hi)h[Math.min(bins-1,Math.floor((v-lo)/step))]++;
    return {m,h:h.map(n=>100*n/(values.length||1)),outside:values.length-h.reduce((n,v)=>n+v,0)};
  });
  const ymax=niceUpper(Math.max(1,...hist.flatMap(a=>a.h)));
  const tickList=(a,b,n)=>Array.from({length:n+1},(_,i)=>a+(b-a)*i/n);
  chart("hist",`${signed} [${unit}]`,"Matched particles [%]",v=>(v-lo)/(hi-lo),tickList(lo,hi,4),ymax,
    tickList(0,ymax,4),(x,y,t,h)=>{
      let svg=isXY?"":`<path stroke="#9ba9ac" stroke-width="1" d="M${x(0)},${t}v${h}"/>`;
      for(const a of hist) {
        let path="M"+xy(x(lo),y(0));
        a.h.forEach((v,i)=>path+="V"+y(v).toFixed(2)+"H"+x(lo+(i+1)*step).toFixed(2));
        svg+=`<path fill="${methods[a.m][1]}" opacity=".07" d="${path}V${y(0)}Z"/>`;
        svg+=line(a.m,path+"V"+y(0),.94);
      }
      return svg;
    });
  const digits=isXY?3:key===1?2:3;
  const desc=isXY?["Mean","Median","P90","P95","RMS","Max"]:["MAE","Median |e|","P90 |e|","P95 |e|","RMSE","Bias"];
  table("stats",["Method","Matched",...desc.map(label=>label+" ["+unit+"]"),"Outside plot"],
    s.map(({m,values,abs},i)=>[methodLabel(m),values.length,
      ...[mean(abs),quantile(abs,.5),quantile(abs,.9),quantile(abs,.95),Math.sqrt(mean(abs.map(v=>v*v))),
        isXY?abs.at(-1):mean(values)].map(v=>num(v,digits)),hist[i].outside]));
  $("rangeNote").textContent=`CDF uses log(1 + error / ${knee} ${unit}) spacing with ticks in physical units. The histogram uses linear bins of width ${short(step)} ${unit} and includes ${isXY?"XY distances":"prediction minus truth"}. `+
    (p===1?"The CDF spans all selected errors. ":"The CDF range rounds up the largest selected 99th percentile. ")+
    (zoom==="auto"&&p!==1?"Auto zoom uses the median of the selected 99th percentiles, rounded up. ":"")+
    "Outside plot counts refer to the histogram. Zoom does not change the statistics. "+
    ($("common").checked?"Only targets matched by every selected method enter both plots and this table. ":"")+(all?"Missed particles never enter the numerator, so a full-range CDF ends at recall.":"The CDF denominator is the matched count.");
}
function readLimit(x) {
  state.limit=Math.min(x,axisMax);
  const pos=cdfScale(state.limit);
  $("pointer").setAttribute("transform",`translate(${pos} 0)`);
  $("limit").textContent=short(state.limit)+" "+unit;
  $("threshold").value=Math.round(1000*(pos-cdfScale(0))/(cdfScale(axisMax)-cdfScale(0)));
  $("threshold").setAttribute("aria-valuetext",$("limit").textContent);
  $("probe").innerHTML=plotted.map(({m,den:denominator,values})=>{
    const k=values.filter(v=>Math.abs(v)<=state.limit).length;
    return `<span>${marker(m)} ${methods[m][0]} &nbsp;<b>${pct(k/denominator)}</b> (${k}/${denominator})</span>`;
  }).join("");
}

function inspection() {
  $("method").innerHTML=visible.map(m=>`<option value="${m}">${methods[m][0]}</option>`).join("");
  $("method").value=state.inspect;
  $("method").onchange=()=>{state.inspect=$("method").value;state.focus=null;inspection()};
  const t=data.truth[0],p=data.rows[state.inspect].frames[0], found=new Map();
  p.forEach((row,i)=>{const k=match(row,state.gate);if(k>=0)found.set(k,i)});
  const candidates=[...found].sort(([a,i],[b,j])=>Math.abs(p[j][2]-t[b][2])-Math.abs(p[i][2]-t[a][2]));
  const worst=candidates.length?{i:candidates[0][0],j:candidates[0][1]}:{i:0,j:-1};
  if(!state.focus) state.focus=worst;
  $("key").innerHTML=`<b style="color:#89ffcf">◯ Matched ${found.size}</b><b style="color:#ffd061">◯ Missed ${t.length-found.size}</b><b style="color:#ff9faf">× Extra ${p.length-found.size}</b>`;
  let marks="",hits=[];
  t.forEach((r,i)=>{
    const col=found.has(i)?"#75ffca":"#ffd041";
    marks+=`<circle cx="${r[0]}" cy="${r[1]}" r="${r[3]/(2*data.pitch)}" fill="none" stroke="${col}" stroke-width="2.6"/>`;
    hits.push({x:r[0],y:r[1],i,j:found.get(i)??-1});
  });
  p.forEach((r,j)=>{
    if(match(r,state.gate)<0){
      marks+=`<path d="M${r[0]-5},${r[1]-5}l10,10m-10,0l10,-10" stroke="#ff7195" stroke-width="3"/>`;
      hits.push({x:r[0],y:r[1],i:-1,j});
    }else marks+=`<circle cx="${r[0]}" cy="${r[1]}" r="2.2" stroke="#003e36" stroke-width="1" fill="white"/>`;
  });
  $("plane").innerHTML=`<svg viewBox="0 0 1024 1024" role="img" aria-label="Simulated hologram with matched, missed and extra detections">
    <image href="${data.image}" width="1024" height="1024"/>
    <g id="markers">${marks}<circle id="cursor" r="24" stroke="white" fill="none" stroke-width="4"/></g></svg>`;
  function show() {
    const {i,j}=state.focus;
    const a=t[i], b=p[j], row=a||b;
    $("cursor").setAttribute("cx",row[0]);$("cursor").setAttribute("cy",row[1]);
    $("particle").innerHTML=`<h3>${a&&b?"Matched particle":a?"Missed particle":"Extra prediction"}${a?" · ID "+i:""}</h3><div class="scroll"><table id="point"></table></div>`;
    table("point",["Quantity","Truth","Estimate","Error"],["x [px]","y [px]","z [µm]","Ø [µm]"].map((s,k)=>
      [s,num(a?.[k]),num(b?.[k]),a&&b?num(b[k]-a[k]):"–"]));
  }
  $("plane").onclick=e=>{
    if(!$("marks").checked)return;
    const rect=$("plane").firstChild.getBoundingClientRect();
    const x=(e.clientX-rect.left)*1024/rect.width, y=(e.clientY-rect.top)*1024/rect.height;
    const dist=h=>(h.x-x)**2+(h.y-y)**2;
    state.focus=hits.reduce((a,b)=>dist(a)<dist(b)?a:b);
    show();
  };
  $("marks").onchange=()=>$("markers").style.display=$("marks").checked?"":"none";
  $("marks").onchange();
  $("worst").disabled=!found.size;
  $("worst").onclick=()=>{state.focus=worst;$("marks").checked=true;$("marks").onchange();show()};
  show();
}
function protocol() {
  $("hardware").textContent="Wall time on "+BENCH.hardware;
  const rt=data.rows.rihvr?.timing;
  $("timedetail").textContent=(rt&&!state.dual)?`RIHVR averaged ${num(mean(rt.native.map(r=>r.inverse_s)))} s for inversion and ${num(mean(rt.native.map(r=>r.segmentation_s)))} s for segmentation per frame.`:"";
  $("conditions").textContent=`Five independent 1,024 × 1,024 frames with ${data.count} opaque disks per frame, ${data.pitch} µm pixels, 0.6328 µm wavelength and ${data.planes} planes spaced ${data.step} µm apart. Non-overlapping projected disks, noise and clipping limit transfer to real particle fields.`;
  $("timing").textContent=(state.dual?"Two intensities, 33.05 mm apart, with three phase-retrieval iterations. ":"One primary intensity and zero starting phase for HoloD3. ")+
    (state.scene==="reference"?"Phase rows use phase-overlap-i56 with rim correction. The single-view use of dual-trained weights is experimental.":"This pitch is outside the training grid. No weights were refitted.");
  const cfg=data.rows.rihvr?.timing.selected;
  $("oracle").textContent=cfg?`One separate calibration image per geometry selects among 42 settings at 4 px. Here L1 and TV multipliers are ${cfg.settings[0]} and ${cfg.settings[1]}, with ${cfg.settings[2]} iterations, threshold ${cfg.threshold}/256 of maximum intensity and at least ${cfg.min_voxels} voxels. Tuning time is excluded.`:"";
}

function saveCsv(file,rows) {
  const csv=rows.map(row=>row.map(c=>typeof c==="number"&&!Number.isFinite(c)?"":String(c)).join(",")).join("\r\n")+"\r\n";
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a"); a.href=url;a.download=file+".csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
$("download").onclick=()=>{
  const rows=[["case","input","method","gate_px","gate_um","gt","predictions","tp","fp","fn","recall","precision","f1",
    ...["xy_px","depth_um","diameter_um","pitch_diagnostic_um"].flatMap(f=>["mae","median_ae","p90_ae","p95_ae","rmse","mean"].map(s=>f+"_"+s)),"seconds_per_frame"]];
  for(const m of order.filter(m=>data.rows[m])) gates.forEach((g,i)=>{
    const s=evaluate(data,m,i);
    rows.push([state.scene,m.startsWith("dual-")?"dual":"single",methods[m][0],g,g*data.pitch,s.n,s.count,s.tp,s.count-s.tp,s.n-s.tp,s.recall,s.precision,s.f1,
      ...s.err.flatMap(v=>{
        const a=sort(v.map(Math.abs));
        return [mean(a),quantile(a,.5),quantile(a,.9),quantile(a,.95),Math.sqrt(mean(a.map(x=>x*x))),mean(v)];
      }),s.time]);
  });
  saveCsv("holod3-"+state.scene+"-scores",rows);
};
$("getFrames").onclick=()=>{
  const rows=[["case","input","method","gate_px","frame","tp","fp","fn","recall","precision","f1"]];
  for(const m of enabled) for(const f of scores[m][state.gate].frames)
    rows.push([state.scene,state.dual?"dual":"single",methods[m][0],gates[state.gate],f.frame,f.correct,f.total-f.correct,f.truth-f.correct,f.recall,f.precision,f.f1]);
  saveCsv(`holod3-${state.scene}-${gates[state.gate]}px-frames`,rows);
};
$("pairs").onclick=()=>{
  const rows=[["case","input","gate_px","method","frame","target_index","prediction_index","true_x_px","true_y_px","true_depth_um","true_diameter_um",
    "x_px","y_px","depth_um","diameter_um","pitch_diagnostic_um","xy_distance_px","depth_error_um","diameter_error_um","pitch_diagnostic_error_um"]];
  const common=sharedTargets();
  for(const m of enabled)for (const row of acceptedPairs(m,common))
    rows.push([state.scene,state.dual?"dual":"single",gates[state.gate],methods[m][0],...row]);
  saveCsv(`holod3-${state.scene}-${gates[state.gate]}px-pairs`,rows);
};
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{distributions(false);gatePlots()},100)});
selectDefault();
render();
