"""roofline_html.py - the interactive roofline page written by roofline.py (one self-contained HTML file).

Hover a dot for the node's name, shape, time, FLOPs, bytes, intensity and achieved GFLOP/s; click a
legend entry to hide or show that kind; the table below lists every node and sorts on a header click.
"""
import html
import json

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
:root{--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;--roof:#191919}
body{margin:0;background:var(--surface);color:var(--text);font:14px system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 4px}p.sub{color:var(--text2);margin:0 0 12px}
#legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin:0 0 8px;font-size:13px}
#legend button{all:unset;cursor:pointer;display:flex;align-items:center;gap:6px;color:var(--text)}
#legend button.off{opacity:.35}#legend i{width:10px;height:10px;border-radius:50%;display:inline-block}
svg{width:100%;height:auto;display:block}
svg text{font-size:12px;fill:var(--text2)}svg .roof{stroke:var(--roof);stroke-width:2;fill:none}
svg .roofl{fill:var(--text);font-size:12px}svg .grid{stroke:var(--grid);stroke-width:1}
svg circle{stroke:var(--surface);stroke-width:1.5;cursor:pointer}svg circle.hi{stroke:var(--text);stroke-width:2}
#tip{position:fixed;pointer-events:none;background:#fff;border:1px solid #ccc;border-radius:6px;padding:8px 10px;
 font-size:12px;line-height:1.5;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;max-width:420px}
#tip b{font-size:13px}#tip .k{color:var(--text2)}
.note{color:var(--text2);font-size:12px;margin:8px 0 16px}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:3px 6px;border-bottom:1px solid var(--grid);text-align:right}
th{cursor:pointer;position:sticky;top:0;background:var(--surface)}td.l,th.l{text-align:left}
tr:hover td{background:#f4f4f4}.sw{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
</style></head><body><main>
<h1>__TITLE__</h1>
<p class="sub">점 하나 = 연산(노드) 하나, 점 크기 = 걸린 시간. 마우스를 올리면 자세한 값이 나오고, 범례를 누르면 그 종류를 숨겨요.</p>
<div id="legend"></div>
<svg id="c" viewBox="0 0 960 560" role="img" aria-label="roofline chart"></svg>
<div class="note" id="roofnote"></div>
<table id="t"><thead></thead><tbody></tbody></table>
</main><div id="tip"></div>
<script>
const D = __DATA__;
const SERIES = [['Conv 3x3','#257de0'],['Conv 1x1','#f47230'],['SiLU','#00b894'],['Softmax','#f2a600'],['other','#999999']];
const kindOf = r => SERIES.some(s=>s[0]===r.kind) ? r.kind : 'other';
const colour = k => SERIES.find(s=>s[0]===k)[1];
const hidden = new Set();
const W=960,H=560,L=70,R=20,T=20,B=50, X0=-2,X1=2.5, Y0=-2.3, Y1=Math.log10(D.ymax*2);
const sx = v => L+(Math.log10(v)-X0)/(X1-X0)*(W-L-R), sy = v => T+(Y1-Math.log10(v))/(Y1-Y0)*(H-T-B);
const svg = document.getElementById('c'), NS='http://www.w3.org/2000/svg';
const el = (n,a,p=svg) => { const e=document.createElementNS(NS,n); for(const k in a) e.setAttribute(k,a[k]); p.appendChild(e); return e; };
const fmt = (v,d=2) => v>=100 ? v.toFixed(0) : v>=10 ? v.toFixed(1) : v.toFixed(d);

function axes(){
  for(let e=X0;e<=X1;e++){ const x=sx(10**e); el('line',{x1:x,x2:x,y1:T,y2:H-B,class:'grid'});
    el('text',{x,y:H-B+18,'text-anchor':'middle'}).textContent=(10**e).toString(); }
  for(let e=Math.ceil(Y0);e<=Y1;e++){ const y=sy(10**e); el('line',{x1:L,x2:W-R,y1:y,y2:y,class:'grid'});
    el('text',{x:L-8,y:y+4,'text-anchor':'end'}).textContent=(10**e).toString(); }
  el('text',{x:(L+W-R)/2,y:H-8,'text-anchor':'middle'}).textContent=`바이트당 계산 수 (FLOP / byte, ${D.dtype}, 캐시 재사용 없다고 가정)`;
  const yl=el('text',{x:16,y:(T+H-B)/2,'text-anchor':'middle',transform:`rotate(-90 16 ${(T+H-B)/2})`}); yl.textContent='실제 낸 성능 (GFLOP/s)';
  const ridge=D.peak/D.bw, xa=10**X0;
  el('path',{d:`M${sx(xa)},${sy(D.bw*xa)} L${sx(ridge)},${sy(D.peak)} L${sx(10**X1)},${sy(D.peak)}`,class:'roof'});
  el('text',{x:sx(ridge*1.4),y:sy(D.peak)+16,'text-anchor':'start',class:'roofl'}).textContent=`계산 천장 ${D.peak} GFLOP/s (${D.peak_label} 실측)`;
  const a0=0.02, a1=0.2, ang=Math.atan2(sy(D.bw*a1)-sy(D.bw*a0), sx(a1)-sx(a0))*180/Math.PI;
  el('text',{x:sx(a0),y:sy(D.bw*a0)-8,class:'roofl',transform:`rotate(${ang} ${sx(a0)} ${sy(D.bw*a0)-8})`}).textContent=`메모리 천장 ${D.bw} GB/s (${D.bw_label} 실측)`;
  if(D.peak2){ const r2=D.peak2/D.bw;
    el('path',{d:`M${sx(r2)},${sy(D.peak2)} L${sx(10**X1)},${sy(D.peak2)} M${sx(ridge)},${sy(D.peak)} L${sx(r2)},${sy(D.peak2)}`,
      stroke:'#666',fill:'none','stroke-width':1.5,'stroke-dasharray':'6 4'});
    el('text',{x:sx(10**X1)-4,y:sy(D.peak2)-8,'text-anchor':'end'}).textContent=`${D.peak2} GFLOP/s (${D.peak2_label})`; }
  el('line',{x1:sx(ridge),x2:sx(ridge),y1:sy(D.peak),y2:H-B,stroke:'#999',  'stroke-dasharray':'4 4'});
  el('text',{x:sx(ridge)+4,y:H-B-6}).textContent=`꺾이는 점 ${ridge.toFixed(1)}`;
  document.getElementById('roofnote').textContent =
    `왼쪽(꺾이는 점 ${ridge.toFixed(1)} FLOP/byte 미만)은 메모리 병목, 오른쪽은 계산 병목 구간이에요. 점이 검은 선에서 멀수록 하드웨어 한계가 아닌 다른 이유로 느린 거예요. 모델 전체: ${D.total_gflop.toFixed(3)} GFLOP, ${D.total_ms.toFixed(1)} ms, 평균 ${(D.total_gflop/D.total_ms*1000).toFixed(1)} GFLOP/s.`;
}

const tip=document.getElementById('tip');
function showTip(ev,r){
  tip.innerHTML=`<b>${r.name}</b><br><span class="k">${r.op}</span> ${r.desc}<br>`+
    `<span class="k">시간</span> ${r.ms.toFixed(2)} ms &nbsp; <span class="k">계산</span> ${fmt(r.flops/1e6)} MFLOP &nbsp; <span class="k">데이터</span> ${fmt(r.bytes/1024)} KiB<br>`+
    `<span class="k">바이트당 계산</span> ${fmt(r.ai)} &nbsp; <span class="k">성능</span> ${fmt(r.gflops)} GFLOP/s<br>`+
    `<span class="k">이 위치의 천장</span> ${fmt(r.roof)} GFLOP/s → <b>${r.pct_roof.toFixed(0)}%</b> (${r.bound==='memory'?'메모리 병목 구간':'계산 병목 구간'})`;
  tip.style.display='block'; move(ev);
}
function move(ev){ const w=tip.offsetWidth,h=tip.offsetHeight; let x=ev.clientX+14,y=ev.clientY+14;
  if(x+w>innerWidth-8) x=ev.clientX-w-14; if(y+h>innerHeight-8) y=ev.clientY-h-14; tip.style.left=x+'px'; tip.style.top=y+'px'; }

let dots=[];
function draw(){
  dots.forEach(d=>d.remove()); dots=[];
  const g=el('g',{});
  [...D.rows].filter(r=>r.ai>0 && !hidden.has(kindOf(r))).sort((a,b)=>b.ms-a.ms).forEach(r=>{
    const c=el('circle',{cx:sx(r.ai),cy:sy(Math.max(r.gflops,10**Y0)),r:Math.max(4,Math.sqrt(r.ms)*6),fill:colour(kindOf(r)),'fill-opacity':.85},g);
    c.addEventListener('mouseenter',ev=>{c.classList.add('hi');showTip(ev,r);});
    c.addEventListener('mousemove',move);
    c.addEventListener('mouseleave',()=>{c.classList.remove('hi');tip.style.display='none';});
    r._dot=c;
  });
  dots.push(g);
}

function legend(){
  const lg=document.getElementById('legend'); lg.innerHTML='';
  SERIES.forEach(([k,c])=>{ const rs=D.rows.filter(r=>r.ai>0&&kindOf(r)===k); if(!rs.length) return;
    const b=document.createElement('button'); if(hidden.has(k)) b.className='off';
    b.innerHTML=`<i style="background:${c}"></i>${k} (${rs.length}개, ${rs.reduce((s,r)=>s+r.ms,0).toFixed(0)} ms)`;
    b.onclick=()=>{ hidden.has(k)?hidden.delete(k):hidden.add(k); legend(); draw(); }; lg.appendChild(b); });
}

const COLS=[['name','노드','l'],['desc','모양','l'],['ms','ms'],['flops','MFLOP'],['bytes','KiB'],['ai','FLOP/B'],['gflops','GFLOP/s'],['pct_roof','천장 대비 %']];
let sortKey='ms', sortDir=-1;
function table(){
  const th=document.querySelector('#t thead'); th.innerHTML='<tr>'+COLS.map(([k,n,c])=>`<th class="${c||''}" data-k="${k}">${n}${k===sortKey?(sortDir<0?' ▼':' ▲'):''}</th>`).join('')+'</tr>';
  th.querySelectorAll('th').forEach(h=>h.onclick=()=>{ const k=h.dataset.k; sortDir = k===sortKey ? -sortDir : -1; sortKey=k; table(); });
  const rows=[...D.rows].sort((a,b)=> (typeof a[sortKey]==='string' ? a[sortKey].localeCompare(b[sortKey]) : a[sortKey]-b[sortKey])*sortDir);
  document.querySelector('#t tbody').innerHTML=rows.map(r=>`<tr><td class="l"><span class="sw" style="background:${colour(kindOf(r))}"></span>${r.name}</td><td class="l">${r.desc}</td>`+
    `<td>${r.ms.toFixed(2)}</td><td>${fmt(r.flops/1e6)}</td><td>${fmt(r.bytes/1024)}</td><td>${fmt(r.ai)}</td><td>${fmt(r.gflops)}</td><td>${r.roof?r.pct_roof.toFixed(0):''}</td></tr>`).join('');
}
axes(); legend(); draw(); table();
</script></body></html>"""


def write(path, rows, peak, bw, title='YOLO11n roofline', peak_label='MatMul', bw_label='Add', peak2=None,
          peak2_label='', dtype='fp32'):
    keys = ['name', 'op', 'desc', 'kind', 'ms', 'flops', 'bytes', 'ai', 'gflops', 'roof', 'pct_roof', 'bound']
    data = dict(dtype=dtype, peak=peak, bw=bw, peak_label=peak_label, bw_label=bw_label, peak2=peak2, peak2_label=peak2_label,
                ymax=max([peak, peak2 or 0] + [r['gflops'] for r in rows]), total_ms=sum(r['ms'] for r in rows), total_gflop=sum(r['flops'] for r in rows) / 1e9,
                rows=[{k: r[k] for k in keys} for r in rows])
    with open(path, 'w', encoding='utf-8') as f:
        f.write(PAGE.replace('__DATA__', json.dumps(data)).replace('__TITLE__', html.escape(title)))
