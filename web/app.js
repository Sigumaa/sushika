'use strict';
const $=id=>document.getElementById(id), src=$('source').textContent;
const packed=src.split('b"')[1].split('"')[0];
const weights=Float32Array.from(Array.from(packed).flatMap(ch=>{
 const c=ch.charCodeAt(0);return [(Math.floor(c/9)%9-4)/5,(c%9-4)/5];
}));
const threshold=Number(src.split('>')[1]);
const samples=Array.from(document.querySelectorAll('.sample'));
const N=48, size=N*N;
function classify(rgb){
 const input=new Float32Array(3*size), swap=new Float32Array(3*size);
 for(let c=0;c<3;c++){
  let sum=0;
  for(let n=0;n<size;n++)sum+=input[c*size+n]=rgb[n*3+c]/255*8-4;
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){
   swap[c*size+x*N+y]=(input[c*size+y*N+x]-=.75*sum/size);
  }
 }
 function forward(a){
  let w=N,h=N,offset=0;
  for(const channels of [3,6,6,6]){
   const hh=Math.floor(h/2),ww=Math.floor((w-2)/2);
   const b=new Float32Array(hh*ww*6);
   for(let k=0;k<6;k++)for(let y=0;y<hh;y++)for(let x=0;x<ww;x++){
    let m=-Infinity;
    for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
     let i=(2*y+dy)*w+2*x+dx,j=(21*k+offset)*3,v=0;
     for(let c=0;c<channels;c++,i+=h*w,j+=3){
      v+=a[i]*weights[j]+a[i+1]*weights[j+1]+a[i+2]*weights[j+2];
     }
     m=Math.max(m,v);
    }
    b[(k*ww+x)*hh+y]=Math.tanh(m);
   }
   a=b;w=hh;h=ww;offset+=channels;
  }
  return a.reduce((s,v)=>s+v,0)/a.length;
 }
 return (forward(input)+forward(swap))*.5;
}
// Separable antialiased bilinear resize, rounding each pass like Pillow.
function taps(n,N){
 const s=n/N,r=Math.max(1,s);
 return Array.from({length:N},(_,j)=>{
  const center=(j+.5)*s,lo=Math.max(0,Math.floor(center-r+.5));
  const high=Math.min(n,Math.floor(center+r+.5));let sum=0,weights=[];
  for(let i=lo;i<high;i++){let v=Math.max(0,1-Math.abs((i+.5-center)/r));weights.push(v);sum+=v}
  return [lo,weights.map(v=>v/sum)];
 });
}
function resize(image,N){
 const size=N*N;
 const canvas=document.createElement('canvas');
 const factor=Math.min(1,4096/Math.max(image.naturalWidth,image.naturalHeight));
 const w=canvas.width=Math.max(1,Math.round(image.naturalWidth*factor)),h=canvas.height=Math.max(1,Math.round(image.naturalHeight*factor));
 const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0,w,h);
 const raw=ctx.getImageData(0,0,w,h).data; canvas.width=canvas.height=1;
 const col=taps(w,N),row=taps(h,N),tmp=new Uint8Array(h*N*3),out=new Uint8Array(size*3);
 for(let y=0;y<h;y++)for(let x=0;x<N;x++){
  const [lo,ws]=col[x];
  for(let c=0;c<3;c++){
   let sum=0,p=4*(y*w+lo)+c;
   for(let j=0;j<ws.length;j++)sum+=raw[p+j*4]*ws[j];
   tmp[(y*N+x)*3+c]=Math.round(sum);
  }
 }
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){
  const [lo,ws]=row[y];
  for(let c=0;c<3;c++){
   let sum=0,p=3*(lo*N+x)+c;
   for(let j=0;j<ws.length;j++)sum+=tmp[p+j*3*N]*ws[j];
   out[(y*N+x)*3+c]=Math.round(sum);
  }
 }
 return out;
}
function toggle(pixels){
 $('frame').classList.toggle('pix',pixels);
 $('normal').setAttribute('aria-pressed',String(!pixels));
 $('pixel').setAttribute('aria-pressed',String(pixels));
}
$('license').onclick=()=>{$('legal').hidden=!$('legal').hidden};
function unpack(encoded){
 const bytes=new Uint8Array(encoded.length/4*3);
 let n=0;
 for(let i=0;i<encoded.length;i+=65536){
  const segment=atob(encoded.slice(i,i+65536));
  for(let j=0;j<segment.length;j++)bytes[n++]=segment.charCodeAt(j);
 }
 return bytes.subarray(0,n);
}
async function gunzip(encoded){
 const stream=new Blob([unpack(encoded)]).stream().pipeThrough(new DecompressionStream('gzip'));
 return new Uint8Array(await new Response(stream).arrayBuffer());
}
let bootFailed=false;
async function boot(){
 let wasmUrl;
 const url=URL.createObjectURL(new Blob([unpack('__MJS__')],{type:'text/javascript'}));
 try{
  ort.env.wasm.numThreads=1;
  wasmUrl=URL.createObjectURL(new Blob([await gunzip('__WASM__')],{type:'application/wasm'}));
  ort.env.wasm.wasmPaths={mjs:url,wasm:wasmUrl};
  const opt={executionProviders:['wasm'],graphOptimizationLevel:'all'};
  const large=await ort.InferenceSession.create(await gunzip('__MODEL__'),opt);
  const small=await ort.InferenceSession.create(await gunzip('__SMALL__'),opt);
  return [large,small];
 }catch(e){bootFailed=true;$('verdict').textContent='起動失敗';throw e}
 finally{URL.revokeObjectURL(url);if(wasmUrl)URL.revokeObjectURL(wasmUrl)}
}
const ready=boot();
async function infer(net,data,n){
 const out=await net.run({image:new ort.Tensor('uint8',data,[1,n,n,3])});
 return out.margin.data[0];
}

let version=0,liveBlob=null;
async function show(url,name,selected){
 const v=++version,im=new Image();
 $('error').hidden=true;
 try{
  im.src=url; await im.decode();
  if(v!==version)return;
  const N=224,size=N*N;
  const data=resize(im,N), small=resize(im,64), old=classify(resize(im,48))>threshold;
  const [main,mid]=await ready;
  if(v!==version)return;
  const score=await infer(main,data,N);
  const tiny=await infer(mid,small,64);
  if(v!==version)return;
  const yes=score>0;
  $('verdict').classList.remove('wait');
  $('old').textContent=old?'寿司':'寿司じゃない';
  $('mid').textContent=tiny>0?'寿司':'寿司じゃない';
  const ctx=$('input').getContext('2d'),display=ctx.createImageData(N,N);
  for(let i=0;i<size;i++){
   for(let c=0;c<3;c++)display.data[i*4+c]=data[i*3+c];display.data[i*4+3]=255;
  }
  ctx.putImageData(display,0,0);
  if(liveBlob)URL.revokeObjectURL(liveBlob);
  liveBlob=url.startsWith('blob:')?url:null;
  $('photo').src=url;$('photo').alt=name;$('name').textContent=name;
  $('verdict').classList.toggle('no',!yes);
  $('verdict').textContent=yes?'寿司':'寿司じゃない';
  $('score').textContent=(score>0?'+':'')+score.toFixed(3);
  samples.forEach(b=>b.setAttribute('aria-pressed',String(b===selected)));
  toggle(false);
 }catch(e){
  if(v===version){$('error').textContent=bootFailed?'モデルを起動できませんでした。ファイルを保存し、新しいChromeやSafariで開いてください。':'この写真を読み込めませんでした。JPEGかPNGで試してね。';$('error').hidden=false;}
  console.error(e);
 }finally{if(url.startsWith('blob:')&&url!==liveBlob)URL.revokeObjectURL(url)}
}
function load(file){if(file)show(URL.createObjectURL(file),file.name||'写真',null)}
$('choose').onclick=()=>$('file').click();
$('file').onchange=e=>{load(e.target.files[0]);e.target.value=''};
$('normal').onclick=()=>toggle(false);$('pixel').onclick=()=>toggle(true);
for(const b of samples)b.onclick=()=>show(b.querySelector('img').src,b.dataset.label,b);
for(const event of ['dragenter','dragover','dragleave','drop'])window.addEventListener(event,e=>{
 e.preventDefault();$('frame').classList.toggle('over',event==='dragover'||event==='dragenter');
 if(event==='drop')load(e.dataTransfer.files[0]);
});
window.addEventListener('paste',e=>{if(e.clipboardData.files[0])load(e.clipboardData.files[0])});
$('copy').onclick=async()=>{
 try{await navigator.clipboard.writeText(src);$('copy').textContent='コピーしました'}
 catch{
  const range=document.createRange();range.selectNodeContents($('source'));const selection=window.getSelection();
  selection.removeAllRanges();selection.addRange(range);
  $('copy').textContent=document.execCommand('copy')?'コピーしました':'選択したコードをコピー';
 }
 setTimeout(()=>$('copy').textContent='コードをコピー',2200);
};
samples[0].click();
