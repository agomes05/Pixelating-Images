const palette = [[245,245,240],[255,213,0],[255,112,0],[197,23,48],[0,148,89],[0,70,173]];
for (const i of [5,5,1,5,3,1,4,2,2]) {
  const tile = document.createElement('i');
  tile.style.background = 'rgb(' + palette[i].join(',') + ')';
  document.querySelector('.mark').append(tile);
}
const select = s => document.querySelector(s);
const slider = select('#width'), results = select('section'), state = select('#status');
slider.oninput = () => select('#count').value = slider.value;
let previousURL;
function canvas(width,height){
  const element = document.createElement('canvas');
  element.width = width;
  element.height = height;
  return element;
}
function match(grid, diffuse, colors){
  const {width,height,data} = grid;
  const work = Float64Array.from(data);
  const result = canvas(width,height);
  const ctx = result.getContext('2d');
  const mapped = ctx.createImageData(width,height);
  const neighbors = [[1,0,7],[-1,1,3],[0,1,5],[1,1,1]];
  for(let y=0;y<height;y++) for(let x=0;x<width;x++){
    const k=4*(y*width+x);
    let best=Infinity, sticker;
    for(const rgb of colors){
      const distance=(work[k]-rgb[0])**2+(work[k+1]-rgb[1])**2+(work[k+2]-rgb[2])**2;
      if(distance<best){best=distance;sticker=rgb;}
    }
    mapped.data.set([...sticker,255],k);
    if(diffuse) for(const [dx,dy,weight] of neighbors){
      if(x+dx<0 || x+dx>=width || y+dy>=height) continue;
      const dest=4*((y+dy)*width+x+dx);
      for(let c=0;c<3;c++) work[dest+c]+=(work[k+c]-sticker[c])*weight/16;
    }
  }
  ctx.putImageData(mapped,0,0);
  return result;
}
const toHex = rgb => '#' + rgb.map(c => c.toString(16).padStart(2,'0')).join('');
const classic = palette.map(toHex);
const custom = [...classic];
const gray = ['#000000','#333333','#666666','#999999','#cccccc','#ffffff'];
const preset = select('#preset');
function swatchColors() {
  if (preset.value === 'custom') return custom;
  return preset.value === 'gray' ? gray : classic;
}
function showSwatches() {
  const tray = select('#swatches');
  tray.replaceChildren();
  swatchColors().forEach((hex, i) => {
    let swatch;
    if (preset.value === 'custom') {
      swatch = document.createElement('input');
      swatch.type = 'color';
      swatch.value = hex;
      swatch.setAttribute('aria-label','Custom color '+(i+1));
      swatch.oninput = () => custom[i] = swatch.value;
    } else {
      swatch = document.createElement('span');
      swatch.style.background = hex;
    }
    tray.append(swatch);
  });
}
preset.onchange = showSwatches;
showSwatches();
select('form').onsubmit=async event=>{
  event.preventDefault();
  const file=select('#photo').files[0], across=Number(slider.value);
  const compare = select('#regions').checked;
  const colors = swatchColors().map(hex => [1,3,5].map(pos => parseInt(hex.slice(pos,pos+2),16)));
  const url=URL.createObjectURL(file), image=new Image();
  select('form button').disabled=true;
  state.textContent='Generating…';
  try {
    image.src=url;
    await image.decode();
    const down=Math.max(1,Math.round(across*image.height/image.width));
    const w=across*3,h=down*3;
    if(w*h>2000000 || h>16000) throw Error('Try a shorter crop or fewer cubes across.');
    const scale=Math.min(image.width/w,image.height/h);
    const small=canvas(w,h), ctx=small.getContext('2d');
    ctx.imageSmoothingQuality='high';
    ctx.drawImage(image,(image.width-w*scale)/2,(image.height-h*scale)/2,w*scale,h*scale,0,0,w,h);
    const grid=ctx.getImageData(0,0,w,h);
    const panels=[['Original',image],['Pixelated',small],['Nearest color',match(grid,false,colors)],['Dithered',match(grid,true,colors)]];
    if (compare) {
      const previewScale=Math.min(1,360/Math.max(w*scale,h*scale));
      const regions=canvas(Math.max(1,Math.round(w*scale*previewScale)),Math.max(1,Math.round(h*scale*previewScale)));
      const rc=regions.getContext('2d');
      rc.imageSmoothingQuality='high';
      rc.drawImage(image,(image.width-w*scale)/2,(image.height-h*scale)/2,w*scale,h*scale,0,0,regions.width,regions.height);
      const values=rc.getImageData(0,0,regions.width,regions.height);
      rc.putImageData(regionMeans(values,Math.max(4,Math.round(regions.width*regions.height/1200))),0,0);
      const reduced=canvas(w,h), gc=reduced.getContext('2d');
      gc.imageSmoothingQuality='high';
      gc.drawImage(regions,0,0,w,h);
      const regionGrid=gc.getImageData(0,0,w,h);
      panels.push(['Superpixel regions',regions],['Nearest color · superpixels',match(regionGrid,false,colors)],['Dithered · superpixels',match(regionGrid,true,colors)]);
    }
    results.replaceChildren();
    for(const [name,view] of panels){
      const fig=document.createElement('figure'), caption=document.createElement('figcaption');
      caption.textContent=name;
      view.setAttribute('aria-label',name+' version of '+file.name);
      fig.append(caption,view);
      if(name==='Superpixel regions'){
        const heading=document.createElement('h2');
        heading.className='comparison';
        heading.textContent='With superpixels';
        results.append(heading);
      }
      results.append(fig);
    }
    results.hidden=false;
    if(previousURL) URL.revokeObjectURL(previousURL);
    previousURL=url;
    state.textContent=across+' × '+down+' cubes · '+w+' × '+h+' stickers';
  } catch(error){
    URL.revokeObjectURL(url);
    state.textContent=error.message.startsWith('Try a shorter')?error.message:'Choose a photo your browser can open, such as a JPEG or PNG.';
  } finally { select('form button').disabled=false; }
};

for (const button of document.querySelectorAll('[data-help]')) {
  button.onclick = () => document.getElementById(button.dataset.help).showModal();
}
for (const button of document.querySelectorAll('[data-close]')) {
  button.onclick = () => button.closest('dialog').close();
}
