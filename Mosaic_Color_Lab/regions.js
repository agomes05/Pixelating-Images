// Graph-based segmentation. Each edge connects two pixels that share a side.
// Regions merge when the boundary is small relative to their internal variation.
function regionMeans(image, minimumSize) {
  const {width, height, data} = image;
  const n = width * height;
  const parent = Int32Array.from({length:n}, (_, i) => i);
  const sizes = new Uint32Array(n).fill(1);
  const variation = new Float32Array(n);
  const edges = [];
  function add(a, b) {
    const i = 4*a, j = 4*b;
    const distance = Math.hypot(data[i]-data[j], data[i+1]-data[j+1], data[i+2]-data[j+2]);
    edges.push({a, b, distance});
  }
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const i = y*width+x;
    if (x+1<width) add(i, i+1);
    if (y+1<height) add(i, i+width);
  }
  edges.sort((a,b) => a.distance-b.distance);
  function root(i) {
    while (i !== parent[i]) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  function join(a,b,distance) {
    if (sizes[a] < sizes[b]) [a,b] = [b,a];
    parent[b] = a;
    sizes[a] += sizes[b];
    variation[a] = distance;
  }
  for (const {a,b,distance} of edges) {
    const u = root(a), v = root(b);
    if (u !== v && distance <= Math.min(variation[u]+220/sizes[u], variation[v]+220/sizes[v]))
      join(u,v,distance);
  }
  // Absorb tiny fragments along their least contrasting shared boundary.
  for (const {a,b,distance} of edges) {
    const u=root(a), v=root(b);
    if (u !== v && Math.min(sizes[u],sizes[v]) < minimumSize) join(u,v,distance);
  }
  const sums = new Float64Array(n*3);
  for (let i=0;i<n;i++) {
    const r=root(i);
    for(let c=0;c<3;c++) sums[3*r+c]+=data[4*i+c];
  }
  for (let i=0;i<n;i++) {
    const r=root(i);
    for(let c=0;c<3;c++) data[4*i+c]=sums[3*r+c]/sizes[r];
  }
  return image;
}
