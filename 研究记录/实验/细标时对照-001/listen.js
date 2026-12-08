"use strict";
const $ = id => document.getElementById(id);
const audio = $('audio');
const canvas = $('wave');
const ctx = canvas.getContext('2d');
const fields = ['start', 'end', 'note'];
const unresolved = /不确定|听不清|没念|漏读|未读|不清楚/;
let clips = [], clip, rows = [], word = 0, revision, samples, rate, mediaURL;
let reviewing = false, pcm, reviewAudio, excerpt;
const verdicts = [...document.querySelectorAll('[data-verdict]')];
const badges = {correct:'✓', start:'起', end:'止', both:'×', uncertain:'?'};
let dirty = false, saving = false, loading = false, version = 0;
let mode = null, limit = 0, loopStart = 0, offset = 0, raf = 0;
const progress = new Map();

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `读取失败（${response.status}）`;
    try { message = (await response.json()).error || message; } catch {}
    throw new Error(message);
  }
  return response;
}
function status(message, error = false) {
  $('status').textContent = message;
  $('status').dataset.error = String(error);
}
function complete(row) {
  if (reviewing) return !!row[4];
  return !!row[2].trim() && !!row[3].trim() && !unresolved.test(row[4]);
}
function updateProgress() {
  $('overall').textContent = `${reviewing?'已保存判断':'已保存起止'} ${[...progress.values()].reduce((a,b) => a+b,0)} / ${clips.reduce((a,b) => a+b.count,0)} 字`;
}
function navState() {
  for (const b of $('clips').children) {
    b.disabled = loading || saving;
    b.setAttribute('aria-current',String(b.dataset.clip===clip?.label));
    const item = clips.find(r => r.label === b.dataset.clip);
    b.textContent = `${item.label} · ${progress.get(item.label) ?? 0}/${item.count}`;
  }
  $('save').disabled = loading || saving || !dirty;
}
function renderWords() {
  const children = rows.map((row, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'char'; b.dataset.word = i;
    b.onclick = () => selectWord(i, true);
    return b;
  });
  $('words').replaceChildren(...children);
  for (let i=0;i<rows.length;i++) wordState(i);
}
function wordState(i) {
  const row=rows[i], b=$('words').children[i];
  const state=reviewing ? badges[row[4]] || '' : complete(row) ? '✓' : row[4].trim() ? '?' : row[2] || row[3] ? '·' : '';
  const subtitle=document.createElement('small');
  subtitle.textContent=`${row[0]}${state ? ' '+state : ''}`;
  b.replaceChildren(document.createTextNode(row[1]),subtitle);
  const decision=reviewing && verdicts.find(button=>button.dataset.verdict===row[4]);
  b.setAttribute('aria-label',`第 ${row[0]} 字：${row[1]}${decision?'，'+decision.textContent:state==='✓'?'，已填':state==='?'?'，有备注':''}`);
  b.setAttribute('aria-current',String(i===word));
}
function selectWord(index, jump) {
  if (index<0 || index>=rows.length) return;
  const previous=word;
  word=index;
  const row=rows[word];
  $('position').textContent=row[0]; $('selected').textContent=row[1];
  if (reviewing) {
    stopExcerpt();
    $('machine-times').textContent=`机器起止：${Number(row[2]).toFixed(3)} – ${Number(row[3]).toFixed(3)} 秒`;
    for (const button of verdicts) button.setAttribute('aria-pressed',String(button.dataset.verdict===row[4]));
    $('readback').textContent='';
  } else fields.forEach((id,i) => { $(id).value=row[i+2]; });
  wordState(previous); wordState(word);
  $('prev-word').disabled=word===0;
  $('next-word').disabled=word===rows.length-1;
  if (jump) {
    if (row[2] && Number.isFinite(Number(row[2]))) seek(Number(row[2]));
    else if (mode) stop();
  }
  paint();
}
function editField(i, value) {
  if (rows[word][i+2] === value) return;
  rows[word][i+2]=value;
  dirty=true; version++;
  wordState(word); navState(); paint();
  status('有改动，尚未保存。');
}
function reviewWord(button) {
  if (!reviewing || !clip || loading) return;
  const decision=button.dataset.verdict;
  editField(2, rows[word][4]===decision ? '' : decision);
  for (const item of verdicts) item.setAttribute('aria-pressed',String(item.dataset.verdict===rows[word][4]));
}
async function switchClip(next) {
  if (loading || saving || next.label===clip?.label) return;
  if (dirty) { status('请先保存本段，再切换录音。',true); $('save').focus(); return; }
  loading=true; $('workspace').inert=true; navState();
  if (clip) { stop(); status('正在切换录音…'); }
  try {
    const [marks, wave] = await Promise.all([
      request(`marks/${next.label}`).then(r=>r.json()),
      request(`audio/${next.label}`).then(r=>r.arrayBuffer()),
    ]);
    const decoder = new AudioContext();
    let decoded;
    try { decoded = await decoder.decodeAudioData(wave.slice(0)); } finally { await decoder.close(); }
    const url = URL.createObjectURL(new Blob([wave],{type:'audio/wav'}));
    audio.src=url;
    if (mediaURL) URL.revokeObjectURL(mediaURL);
    mediaURL=url; pcm=decoded; samples=pcm.getChannelData(0); rate=pcm.sampleRate;
    clip=next; rows=marks.rows; revision=marks.revision; word=0; offset=0;
    $('zoom').value='1'; $('seek').max=String(clip.seconds); $('seek').value='0';
    $('clip-title').textContent=`${next.label}　·　${next.seconds.toFixed(3)} 秒`;
    $('loading').hidden=true; $('workspace').hidden=false;
    renderWords(); selectWord(0,false);
    progress.set(clip.label,rows.filter(complete).length); updateProgress();
    status(reviewing ? '点一个字，听机器切出的片段，再选你的判断。' : '点波形定位，再记这个字的起点和终点。');
  } catch (error) {
    if (clip) status(error.message,true);
    else { $('loading').hidden=false; $('loading').textContent=error.message; }
  } finally { loading=false; $('workspace').inert=false; navState(); }
}
async function save() {
  if (saving || loading || !dirty) return;
  saving=true; navState();
  const sent=version;
  const snapshot=rows.map(row=>reviewing?row[4]:row.slice(2));
  status('正在保存…');
  try {
    const result=await (await request(`marks/${clip.label}`,{
      method:'PUT', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({revision,rows:snapshot}),
    })).json();
    revision=result.revision; dirty=version!==sent;
    progress.set(clip.label,reviewing?snapshot.filter(Boolean).length:snapshot.filter(row=>complete(['','',...row])).length);
    updateProgress();
    status(dirty?'之前的改动已保存；还有新改动未保存。':`${clip.label} 已保存，可以继续标注或切换录音。`);
  } catch (error) { status(error.message,true); }
  finally { saving=false; navState(); }
}
function paint() {
  if (!clip || !samples) return;
  const dpr=devicePixelRatio || 1;
  const w=Math.max(1,Math.round(canvas.clientWidth*dpr)), h=Math.max(1,Math.round(canvas.clientHeight*dpr));
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  const span=Math.min(clip.seconds,$('zoom').value==='1'?clip.seconds:$('zoom').value==='2'?2:1);
  const current=audio.currentTime || 0;
  if (current<offset || current>offset+span) offset=current-span/2;
  offset=Math.max(0,Math.min(clip.seconds-span,offset));
  const x=t=>(t-offset)*w/span;
  const palette=getComputedStyle(canvas);
  const color=name=>palette.getPropertyValue(name);
  ctx.clearRect(0,0,w,h);
  const row=rows[word];
  if (row) {
    const s=row[2].trim() ? Number(row[2]):NaN, e=row[3].trim() ? Number(row[3]):NaN;
    if (Number.isFinite(s) && Number.isFinite(e) && e>s) {
      ctx.fillStyle=color('--deep'); ctx.fillRect(x(s),0,x(e)-x(s),h);
    }
    ctx.fillStyle=color('--muted');
    for (const t of [s,e]) if (Number.isFinite(t)) ctx.fillRect(x(t),0,dpr,h);
  }
  ctx.strokeStyle=color('--line'); ctx.lineWidth=dpr;
  ctx.beginPath(); ctx.moveTo(0,h/2); ctx.lineTo(w,h/2); ctx.stroke();
  ctx.strokeStyle=color('--muted'); ctx.lineWidth=1; ctx.beginPath();
  for (let col=0;col<w;col++) {
    const a=Math.floor((offset+span*col/w)*rate);
    const b=Math.min(samples.length,Math.max(a+1,Math.ceil((offset+span*(col+1)/w)*rate)));
    let lo=0,hi=0;
    for (let i=a;i<b;i++) { lo=Math.min(lo,samples[i]); hi=Math.max(hi,samples[i]); }
    ctx.moveTo(col,h*(.5-hi*.44)); ctx.lineTo(col,h*(.5-lo*.44));
  }
  ctx.stroke();
  ctx.fillStyle=color('--accent'); ctx.fillRect(Math.min(w-2*dpr,x(current)),0,2*dpr,h);
}
function sync() {
  $('clock').textContent=`${(audio.currentTime || 0).toFixed(3)} s`;
  $('seek').value=String(audio.currentTime || 0);
  paint();
}
function stopExcerpt() {
  if (!excerpt) return;
  const source=excerpt;
  excerpt=null;
  source.stop();
  source.disconnect();
  $('stop-cut').disabled=true;
  $('readback').textContent='';
}
async function listenExcerpt(context) {
  stop();
  const row=rows[word];
  const padding=context ? 0.25 : 0;
  const start=Math.max(0, Number(row[2])-padding);
  const end=Math.min(pcm.duration, Number(row[3])+padding);
  try {
    reviewAudio ??= new AudioContext();
    const source=reviewAudio.createBufferSource();
    source.buffer=pcm;
    source.playbackRate.value=Number($('speed').value);
    source.connect(reviewAudio.destination);
    const ready=reviewAudio.resume();
    source.start(0,start,end-start);
    excerpt=source;
    $('stop-cut').disabled=false;
    $('readback').textContent=context?'正在听前后各约 0.25 秒':'正在听机器切出的区间';
    source.onended=()=>{
      if (excerpt!==source) return;
      source.disconnect(); excerpt=null;
      $('stop-cut').disabled=true; $('readback').textContent='播放完毕，可重听。';
    };
    await ready;
  } catch (error) {
    stopExcerpt(); status(`无法播放片段：${error.message}`,true);
  }
}
function seek(time) {
  if (!clip) return;
  stopExcerpt();
  if (mode) stop();
  audio.currentTime=Math.min(clip.seconds,Math.max(0,time)); sync();
}
function stop() {
  stopExcerpt();
  mode=null; $('loop').setAttribute('aria-pressed','false'); audio.pause();
}
function tick() {
  raf=0;
  if (mode && audio.currentTime>=limit) {
    if (mode==='loop') audio.currentTime=loopStart;
    else { stop(); audio.currentTime=limit; }
  }
  sync();
  if (!audio.paused) raf=requestAnimationFrame(tick);
}
function begin() {
  stopExcerpt();
  audio.play().catch(error=>{ stop(); status(`无法播放：${error.message}`,true); });
}
function toggle() {
  if (!audio.paused) stop();
  else { mode=null; if (audio.ended) seek(0); begin(); }
}
function preview(start, end, repeat) {
  seek(start);
  mode=repeat?'loop':'preview'; limit=end; loopStart=start;
  $('loop').setAttribute('aria-pressed',String(repeat));
  begin();
}
function mark(i) {
  if (!clip || audio.readyState<1) { status('录音还没加载好。',true); return; }
  const value=Math.min(audio.currentTime,clip.seconds).toFixed(3);
  $(fields[i]).value=value; editField(i,value);
}
$('save').onclick=save;
$('listen-cut').onclick=()=>listenExcerpt(false);
$('listen-context').onclick=()=>listenExcerpt(true);
$('stop-cut').onclick=stopExcerpt;
for (const button of verdicts) button.onclick=()=>reviewWord(button);
$('play').onclick=toggle;
$('seek').oninput=e=>seek(Number(e.target.value));
$('zoom').onchange=()=>{ offset=Math.max(0,audio.currentTime-($('zoom').value==='2'?1:.5)); paint(); };
$('speed').onchange=e=>{ audio.playbackRate=Number(e.target.value); };
audio.onloadedmetadata=()=>{ audio.playbackRate=Number($('speed').value); sync(); };
audio.onplay=()=>{ $('play').textContent='暂停'; if (!raf) raf=requestAnimationFrame(tick); };
audio.onpause=()=>{ $('play').textContent='播放'; cancelAnimationFrame(raf); raf=0; sync(); };
audio.onseeked=sync;
audio.onended=()=>{ if (mode==='loop') { audio.currentTime=loopStart; begin(); } else stop(); };
canvas.onclick=e=>{
  const width=canvas.getBoundingClientRect();
  const span=Math.min(clip.seconds,$('zoom').value==='1'?clip.seconds:$('zoom').value==='2'?2:1);
  seek(offset+Math.min(1,Math.max(0,(e.clientX-width.left)/width.width))*span);
};
$('back10').onclick=()=>seek(audio.currentTime-.01);
$('next10').onclick=()=>seek(audio.currentTime+.01);
$('listen').onclick=()=>preview(Math.max(0,audio.currentTime-.18),Math.min(clip.seconds,audio.currentTime+.32),false);
$('loop').onclick=()=>{
  if (mode==='loop') { stop(); return; }
  const row=rows[word], s=Number(row[2]), e=Number(row[3]);
  if (!row[2].trim() || !row[3].trim() || !Number.isFinite(s)||!Number.isFinite(e)||s<0||e>clip.seconds||e<=s) {
    status('请先填有效的起止时间，再听所标区间。',true); return;
  }
  preview(s,e,true);
};
$('prev-word').onclick=()=>selectWord(word-1,true);
$('next-word').onclick=()=>selectWord(word+1,true);
$('mark-start').onclick=()=>mark(0);
$('mark-end').onclick=()=>mark(1);
$('uncertain').onclick=()=>{ $('note').value='不确定'; editField(2,'不确定'); };
fields.forEach((id,i)=>$(id).oninput=e=>editField(i,e.target.value));
window.addEventListener('keydown',e=>{
  if (!clip || e.altKey || e.ctrlKey || e.metaKey || e.repeat || e.target.matches('input,select,textarea,[contenteditable]')) return;
  if (e.code==='Space' && !e.target.closest('button')) { e.preventDefault(); toggle(); }
  else if (reviewing) return;
  else if (e.key.toLowerCase()==='i') mark(0);
  else if (e.key.toLowerCase()==='o') mark(1);
});
window.addEventListener('resize',paint);
window.addEventListener('beforeunload',e=>{ if (dirty) { e.preventDefault(); e.returnValue=''; } });
(async()=>{
  try {
    reviewing=(await (await request('mode')).json()).review;
    document.body.dataset.review=String(reviewing);
    if (reviewing) {
      $('eyebrow').textContent='机器起止复听 / 01—06';
      $('intro').textContent='听蒙特利尔切出的字，只判断起止。不用自己填时间。';
      $('word-heading').textContent='选择要复听的字';
      $('word-help').textContent='✓ 两端都对　起 起点不对　止 终点不对　× 两端不对　? 不确定';
      $('help').textContent='短片太快可选 0.75 倍或 0.5 倍。每段听完点「保存本段」，结果和人工时间表分开。';
    }
    clips=await (await request('clips')).json();
    const counts=await Promise.all(clips.map(async item=>{
      try { const {rows}=await (await request(`marks/${item.label}`)).json(); return rows.filter(complete).length; }
      catch { return 0; }
    }));
    clips.forEach((item,i)=>{
      progress.set(item.label,counts[i]);
      const b=document.createElement('button'); b.type='button'; b.dataset.clip=item.label;
      b.onclick=()=>switchClip(item); $('clips').append(b);
    });
    updateProgress(); navState(); await switchClip(clips[0]);
  } catch (error) { $('loading').textContent=error.message; }
})();
