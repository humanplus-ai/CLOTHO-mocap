import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const GT = '#258566', STATIC = '#d54c4c', RELIABILITY = '#1e8398';
const state = {catalogue:null, clip:null, data:null, method:'selected', frame:0,
  playing:false, speed:1, layout:'overlay', aligned:false, loading:false, loadId:0, chart:'position',footChart:'stationary'};
const icons = () => window.lucide?.createIcons();
const fmt = value => Number(value).toFixed(3);
const currentRoot = () => state.data[`root_${state.method}`];
const currentJoints = () => state.data[state.catalogue.methods[state.method].joints_key] || state.data.pred_joints;
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
function setMetric(id,value,unit) {$(id).innerHTML = `${value}<small>${unit}</small>`;}
function setPlaying(playing) {
  state.playing = playing && !!state.data && !state.loading;
  $('play').innerHTML = `<i data-lucide="${state.playing?'pause':'play'}"></i>`;
  $('play').title = state.playing?'暂停':'播放';
  $('play').setAttribute('aria-label',$('play').title); icons();
}
function fail(error) {
  console.error(error); state.loading = false; setPlaying(false);
  $('motion-status').hidden = true;
  $('error-message').hidden = false;
  $('error-message').querySelector('span').textContent = `数据加载失败：${error.message}`;
}
async function fetchChecked(url,signal) {
  const response = await fetch(url,{signal});
  if (!response.ok) throw new Error(`${url} · HTTP ${response.status}`);
  return response;
}

const canvas = $('motion-canvas');
let renderer, scene, camera, controls, gtActor, predActor, grid, axes, shadowGround, trails = [];
let smpl = null;
const SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21];
const GT_BODY = '#b7c6e2';
const PRED_BODY = '#dbc4cc';
const GT_TRAIL = '#c5c8cc';
const PRED_TRAIL = '#d2aeb8';
const rotations = Array.from({length: 24}, () => new Float32Array(9));
const matA = new Float32Array(9), matB = new Float32Array(9), matT = new Float32Array(9);
const posedJoints = new Float32Array(72);
const tmpA = new THREE.Vector3();
let keyLight = null;

/**
 * 读取紧凑 SMPL 网格。顶点按当前帧的 24 个关节位置做线性蒙皮。
 * @returns {Promise<void>}
 */
async function loadSmpl() {
  const buffer = await (await fetchChecked('/smpl.bin')).arrayBuffer();
  const view = new DataView(buffer);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'SMPL') throw new Error('SMPL 网格格式不正确');
  const vertexCount = view.getUint32(4, true);
  const faceCount = view.getUint32(8, true);
  let offset = 12;
  const restVertices = new Float32Array(buffer, offset, vertexCount * 3);
  offset += vertexCount * 12;
  const faces = new Uint16Array(buffer, offset, faceCount * 3);
  offset += faceCount * 6;
  const influences = new Uint8Array(buffer, offset, vertexCount * 4);
  offset += vertexCount * 4;
  const influenceWeights = new Float32Array(buffer, offset, vertexCount * 4);
  offset += vertexCount * 16;
  const restJoints = new Float32Array(buffer, offset, 72);
  const children = Array.from({length: 24}, () => []);
  SMPL_PARENTS.forEach((parent, joint) => { if (parent >= 0) children[parent].push(joint); });
  smpl = {vertexCount, faces, restVertices, influences, influenceWeights, restJoints, children};
}

/** @param {Float32Array} matrix */
function setIdentity(matrix) {
  matrix.set([1, 0, 0, 0, 1, 0, 0, 0, 1]);
}

/**
 * 把行主序 3×3 矩阵作用到向量上。
 * @param {Float32Array} matrix
 * @param {number} x
 * @param {number} y
 * @param {number} z
 * @param {Float32Array} out
 */
function matVec(matrix, x, y, z, out) {
  out[0] = matrix[0] * x + matrix[1] * y + matrix[2] * z;
  out[1] = matrix[3] * x + matrix[4] * y + matrix[5] * z;
  out[2] = matrix[6] * x + matrix[7] * y + matrix[8] * z;
}

/**
 * @param {Float32Array} left
 * @param {Float32Array} right
 * @param {Float32Array} out
 */
function matMul(left, right, out) {
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      matT[row * 3 + col] = left[row * 3] * right[col] + left[row * 3 + 1] * right[3 + col] + left[row * 3 + 2] * right[6 + col];
    }
  }
  out.set(matT);
}

/**
 * 用单位四元数写入旋转矩阵。
 * @param {number} x
 * @param {number} y
 * @param {number} z
 * @param {number} w
 * @param {Float32Array} out
 */
function quatToMat(x, y, z, w, out) {
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  out[0] = 1 - 2 * (yy + zz); out[1] = 2 * (xy - wz); out[2] = 2 * (xz + wy);
  out[3] = 2 * (xy + wz); out[4] = 1 - 2 * (xx + zz); out[5] = 2 * (yz - wx);
  out[6] = 2 * (xz - wy); out[7] = 2 * (yz + wx); out[8] = 1 - 2 * (xx + yy);
}

/**
 * 求把单位向量 a 转到 b 的旋转。
 * @param {number} ax
 * @param {number} ay
 * @param {number} az
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {Float32Array} out
 */
function rotationBetween(ax, ay, az, bx, by, bz, out) {
  const dot = ax * bx + ay * by + az * bz;
  if (dot > 0.999999) { setIdentity(out); return; }
  let x, y, z, w;
  if (dot < -0.999999) {
    x = Math.abs(ax) < 0.9 ? 0 : -az;
    y = Math.abs(ax) < 0.9 ? az : 0;
    z = Math.abs(ax) < 0.9 ? -ay : ax;
    const length = Math.hypot(x, y, z) || 1;
    x /= length; y /= length; z /= length; w = 0;
  } else {
    x = ay * bz - az * by;
    y = az * bx - ax * bz;
    z = ax * by - ay * bx;
    w = 1 + dot;
    const length = Math.hypot(x, y, z, w);
    x /= length; y /= length; z /= length; w /= length;
  }
  quatToMat(x, y, z, w, out);
}

/**
 * @param {Float32Array} points
 * @param {number} joint
 * @param {number} left
 * @param {number} right
 * @param {number} upward
 * @param {Float32Array} out
 */
function writeBasis(points, joint, left, right, upward, out) {
  let x0 = points[left * 3] - points[right * 3];
  let x1 = points[left * 3 + 1] - points[right * 3 + 1];
  let x2 = points[left * 3 + 2] - points[right * 3 + 2];
  let y0 = points[upward * 3] - points[joint * 3];
  let y1 = points[upward * 3 + 1] - points[joint * 3 + 1];
  let y2 = points[upward * 3 + 2] - points[joint * 3 + 2];
  const xl = Math.hypot(x0, x1, x2) || 1, yl = Math.hypot(y0, y1, y2) || 1;
  x0 /= xl; x1 /= xl; x2 /= xl; y0 /= yl; y1 /= yl; y2 /= yl;
  let z0 = x1 * y2 - x2 * y1, z1 = x2 * y0 - x0 * y2, z2 = x0 * y1 - x1 * y0;
  const zl = Math.hypot(z0, z1, z2) || 1;
  z0 /= zl; z1 /= zl; z2 /= zl;
  x0 = y1 * z2 - y2 * z1; x1 = y2 * z0 - y0 * z2; x2 = y0 * z1 - y1 * z0;
  out.set([x0, y0, z0, x1, y1, z1, x2, y2, z2]);
}

/**
 * 用髋或肩的三点建立关节朝向，使静止坐标系对齐到当前关节。
 * @param {number} joint
 * @param {number} left
 * @param {number} right
 * @param {number} upward
 * @param {Float32Array} points
 */
function frameJoint(joint, left, right, upward, points) {
  writeBasis(smpl.restJoints, joint, left, right, upward, matA);
  writeBasis(points, joint, left, right, upward, matB);
  matA.set([matA[0], matA[3], matA[6], matA[1], matA[4], matA[7], matA[2], matA[5], matA[8]]);
  matMul(matB, matA, rotations[joint]);
}

/**
 * 单子关节只补摆动，扭转沿用父关节，避免叶子方向翻转。
 * @param {number} joint
 * @param {number} child
 * @param {Float32Array} points
 */
function swingJoint(joint, child, points) {
  const parent = rotations[SMPL_PARENTS[joint]];
  let rx = smpl.restJoints[child * 3] - smpl.restJoints[joint * 3];
  let ry = smpl.restJoints[child * 3 + 1] - smpl.restJoints[joint * 3 + 1];
  let rz = smpl.restJoints[child * 3 + 2] - smpl.restJoints[joint * 3 + 2];
  const cx = points[child * 3] - points[joint * 3];
  const cy = points[child * 3 + 1] - points[joint * 3 + 1];
  const cz = points[child * 3 + 2] - points[joint * 3 + 2];
  const restLength = Math.hypot(rx, ry, rz), currentLength = Math.hypot(cx, cy, cz);
  if (restLength < 1e-5 || currentLength < 1e-5) { rotations[joint].set(parent); return; }
  rx /= restLength; ry /= restLength; rz /= restLength;
  const lx = parent[0] * cx + parent[3] * cy + parent[6] * cz;
  const ly = parent[1] * cx + parent[4] * cy + parent[7] * cz;
  const lz = parent[2] * cx + parent[5] * cy + parent[8] * cz;
  const localLength = Math.hypot(lx, ly, lz) || 1;
  rotationBetween(rx, ry, rz, lx / localLength, ly / localLength, lz / localLength, matA);
  matMul(parent, matA, rotations[joint]);
}

/**
 * 由当前关节位置估计 24 个全局旋转。父关节编号始终更小，可以按顺序求解。
 * @param {Float32Array} points
 */
function solveRotations(points) {
  frameJoint(0, 1, 2, 3, points);
  for (let joint = 1; joint < 24; joint++) {
    if (joint === 9) frameJoint(9, 13, 14, 12, points);
    else if (smpl.children[joint].length === 1) swingJoint(joint, smpl.children[joint][0], points);
    else rotations[joint].set(rotations[SMPL_PARENTS[joint]]);
  }
}

function init3D() {
  renderer = new THREE.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor('#f4f4f4');
  scene = new THREE.Scene(); scene.background = new THREE.Color('#f4f4f4');
  scene.add(new THREE.HemisphereLight(0xffffff,0xdfe5e7,1.05));
  keyLight = new THREE.DirectionalLight(0xffffff,2.15);
  keyLight.position.set(4,8,3);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024,1024);
  keyLight.shadow.camera.near = .5;
  keyLight.shadow.camera.far = 24;
  keyLight.shadow.camera.left = keyLight.shadow.camera.bottom = -6;
  keyLight.shadow.camera.right = keyLight.shadow.camera.top = 6;
  scene.add(keyLight, keyLight.target);
  camera = new THREE.PerspectiveCamera(42,1,0.02,500);
  camera.position.set(3,2,5);
  controls = new OrbitControls(camera,canvas); controls.enableDamping = true;
  controls.minDistance = 1; controls.maxDistance = 80; controls.maxPolarAngle = Math.PI*.91;
  controls.addEventListener('start',()=>{if(!state.playing) draw3D();});
  axes = new THREE.AxesHelper(.65); scene.add(axes);
  grid = new THREE.GridHelper(24,48,0xdcdcdc,0xe8e8e8); scene.add(grid);
  shadowGround = new THREE.Mesh(new THREE.PlaneGeometry(30,30), new THREE.ShadowMaterial({opacity:.18}));
  shadowGround.rotation.x = -Math.PI / 2;
  shadowGround.receiveShadow = true;
  scene.add(shadowGround);
  gtActor = createActor(GT_BODY, false); predActor = createActor(PRED_BODY, true);
  document.querySelector('.gt-label').style.color = '#7f95b8';
  document.querySelector('.pred-label').style.color = '#c48998';
}

/**
 * 创建一个可蒙皮的 SMPL 身体。重合时让预测略微靠前，避免两个表面闪烁。
 * @param {string} color
 * @param {boolean} inFront
 * @returns {{group: THREE.Group, mesh: THREE.Mesh, material: THREE.MeshStandardMaterial}}
 */
function createActor(color, inFront) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(smpl.vertexCount * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(smpl.faces.slice(), 1));
  const material = new THREE.MeshStandardMaterial({color, roughness:.84, metalness:0, polygonOffset:inFront, polygonOffsetFactor:inFront?-2:0, polygonOffsetUnits:inFront?-2:0});
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.frustumCulled = false;
  const group = new THREE.Group();
  group.add(mesh);
  scene.add(group);
  return {group, mesh, material};
}

/**
 * 把这一帧的关节平移到根位置，再用 SMPL 权重蒙皮。
 * @param {{mesh: THREE.Mesh}} actor
 * @param {Float32Array} joints
 * @param {Float32Array|number[]} root
 */
function updateActor(actor, joints, root) {
  for (let joint = 0; joint < 24; joint++) {
    const source = state.frame * 72 + joint * 3;
    posedJoints[joint * 3] = joints[source] + root[0];
    posedJoints[joint * 3 + 1] = joints[source + 1] + root[1];
    posedJoints[joint * 3 + 2] = joints[source + 2] + root[2];
  }
  solveRotations(posedJoints);
  const positions = actor.mesh.geometry.attributes.position.array;
  const rest = smpl.restVertices, restJoints = smpl.restJoints;
  for (let vertex = 0; vertex < smpl.vertexCount; vertex++) {
    let x = 0, y = 0, z = 0;
    const rx = rest[vertex * 3], ry = rest[vertex * 3 + 1], rz = rest[vertex * 3 + 2];
    for (let influence = 0; influence < 4; influence++) {
      const weight = smpl.influenceWeights[vertex * 4 + influence];
      if (weight < 1e-4) continue;
      const joint = smpl.influences[vertex * 4 + influence];
      matVec(rotations[joint], rx - restJoints[joint * 3], ry - restJoints[joint * 3 + 1], rz - restJoints[joint * 3 + 2], matT);
      x += weight * (matT[0] + posedJoints[joint * 3]);
      y += weight * (matT[1] + posedJoints[joint * 3 + 1]);
      z += weight * (matT[2] + posedJoints[joint * 3 + 2]);
    }
    positions[vertex * 3] = x;
    positions[vertex * 3 + 1] = y;
    positions[vertex * 3 + 2] = z;
  }
  actor.mesh.geometry.attributes.position.needsUpdate = true;
  actor.mesh.geometry.computeVertexNormals();
}

function rootAt(array) {return array.subarray(state.frame*3,state.frame*3+3);}
function centerAtFrame() {
  if (state.aligned) return new THREE.Vector3(0,-.12,0);
  const a=rootAt(state.data.gt_root),b=rootAt(currentRoot());
  return new THREE.Vector3((a[0]+b[0])/2,(a[1]+b[1])/2-.12,(a[2]+b[2])/2);
}
function setCameraTarget(target) {
  const delta=tmpA.subVectors(target,controls.target); camera.position.add(delta); controls.target.copy(target);
}
function resetCamera() {
  if(!state.data) return;
  let target=centerAtFrame(),distance=4.7;
  if(!$('follow').checked && !state.aligned) {
    const bounds=new THREE.Box3();
    for(const array of [state.data.gt_root,currentRoot()])
      for(let i=0;i<array.length;i+=3) bounds.expandByPoint(new THREE.Vector3(array[i],array[i+1],array[i+2]));
    bounds.getCenter(target); distance=Math.max(4.7,bounds.getSize(new THREE.Vector3()).length()*1.5);
  } else if(!state.aligned) {
    const a=rootAt(state.data.gt_root),b=rootAt(currentRoot());
    distance=Math.max(distance,Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])*1.8+2.5);
  }
  controls.target.copy(target);
  camera.position.copy(target).add(new THREE.Vector3(.72,.43,1).normalize().multiplyScalar(distance));
  controls.update(); draw3D();
}
function makeTrails() {
  for(const trail of trails){scene.remove(trail);trail.geometry.dispose();trail.material.dispose();}
  trails=[];
  const floor=(state.clip.metrics[state.method]?.reference_y??state.clip.reference_y)+0.012;
  for(const [array,color] of [[state.data.gt_root,GT_TRAIL],[currentRoot(),PRED_TRAIL]]) {
    const positions=new Float32Array(array.length);
    for(let i=0;i<array.length;i+=3){positions[i]=array[i];positions[i+1]=floor;positions[i+2]=array[i+2];}
    const geometry=new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));
    geometry.setDrawRange(0,0);
    const line=new THREE.Line(geometry,new THREE.LineBasicMaterial({color,transparent:true,opacity:.95}));
    scene.add(line); trails.push(line);
  }
}

/** 轨迹只画到当前帧，播放时跟着人往前长，往回拖就缩短。 */
function syncTrails() {
  const count=state.aligned||state.frame<1?0:state.frame+1;
  for(const trail of trails)trail.geometry.setDrawRange(0,count);
}
function updatePose() {
  if(!state.data) return;
  const zero=[0,0,0];
  updateActor(gtActor,state.data.gt_joints,state.aligned?zero:rootAt(state.data.gt_root));
  updateActor(predActor,currentJoints(),state.aligned?zero:rootAt(currentRoot()));
  if($('follow').checked) setCameraTarget(centerAtFrame());
  const referenceY=state.clip.metrics[state.method]?.reference_y??state.clip.reference_y;
  grid.position.y=state.aligned?state.clip.local_reference_y:referenceY;
  const center=centerAtFrame();
  grid.position.x=Math.round(center.x);grid.position.z=Math.round(center.z);
  shadowGround.position.copy(grid.position);
  keyLight.position.set(grid.position.x+4, grid.position.y+8, grid.position.z+3);
  keyLight.target.position.set(grid.position.x, grid.position.y+1, grid.position.z);
  keyLight.target.updateMatrixWorld();
  axes.position.set(state.aligned?0:rootAt(state.data.gt_root)[0],grid.position.y+.005,
    state.aligned?0:rootAt(state.data.gt_root)[2]);
  syncTrails();
}
function draw3D() {
  if(!renderer) return;
  const width=canvas.clientWidth,height=canvas.clientHeight;
  if(!width||!height)return;
  const ratio=renderer.getPixelRatio();
  if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio))renderer.setSize(width,height,false);
  renderer.setScissorTest(true);
  const views=state.layout==='split'?2:1;
  for(let v=0;v<views;v++) {
    const left=views===2?Math.floor(width*v/2):0;
    const viewWidth=views===2?Math.floor(width*(v+1)/2)-left:width;
    camera.aspect=viewWidth/height;camera.updateProjectionMatrix();
    renderer.setViewport(left,0,viewWidth,height);renderer.setScissor(left,0,viewWidth,height);
    gtActor.group.visible=views===1||v===0;predActor.group.visible=views===1||v===1;
    trails.forEach((trail,i)=>{trail.visible=!state.aligned&&state.frame>0&&(views===1||i===v);});
    renderer.render(scene,camera);
  }
  renderer.setScissorTest(false);
}

function preparePlot(id,margins={left:36,right:12,top:9,bottom:25}) {
  const element=$(id),w=element.clientWidth,h=element.clientHeight;
  const dpr=Math.min(devicePixelRatio,2);
  if(element.width!==Math.round(w*dpr)||element.height!==Math.round(h*dpr)) {
    element.width=Math.round(w*dpr);element.height=Math.round(h*dpr);
  }
  const ctx=element.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  ctx.font='10px "Segoe UI", "Microsoft YaHei", sans-serif';ctx.lineWidth=1;
  return {ctx,w,h,l:margins.left,r:w-margins.right,t:margins.top,b:h-margins.bottom};
}
function ticks(min,max,count=4) {
  const span=max-min,raw=span/count,power=10**Math.floor(Math.log10(raw||1));
  const step=[1,2,2.5,5,10].map(n=>n*power).find(n=>n>=raw)||power*10;
  const values=[];for(let x=Math.ceil(min/step)*step;x<=max+step*.001;x+=step)values.push(Math.abs(x)<1e-8?0:x);
  return values;
}
function labelNumber(v) {return Math.abs(v)<10?Number(v.toFixed(1)).toString():v.toFixed(0);}
function plotAxes(p,xmin,xmax,ymin,ymax,{time=false,probability=false}={}) {
  const {ctx,l,r,t,b}=p;
  p.x=v=>l+(v-xmin)/(xmax-xmin)*(r-l);p.y=v=>b-(v-ymin)/(ymax-ymin)*(b-t);
  ctx.strokeStyle='#e5eaec';ctx.fillStyle='#919ba2';ctx.textAlign='right';ctx.textBaseline='middle';
  const yt=probability?[0,.5,1]:ticks(ymin,ymax,3);
  for(const v of yt){const y=p.y(v);ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(r,y);ctx.stroke();ctx.fillText(labelNumber(v),l-7,y);}
  ctx.textAlign='center';ctx.textBaseline='top';
  for(const v of ticks(xmin,xmax,4))ctx.fillText(labelNumber(v),p.x(v),b+7);
  ctx.textAlign='right';ctx.fillText(time?'s':'X / m',r,p.h-10);
}
function plotLine(p,array,color,{stride=1,channel=0,dashed=false,width=1.5}={}) {
  const {ctx}=p;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[4,3]:[]);ctx.beginPath();
  const n=array.length/stride;
  for(let i=0;i<n;i++){const x=p.x(i/state.clip.fps),y=p.y(array[i*stride+channel]);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}
  ctx.stroke();ctx.setLineDash([]);ctx.lineWidth=1;
}
function cursor(p) {
  const x=p.x(state.frame/state.clip.fps);p.ctx.strokeStyle='#354840';p.ctx.lineWidth=1;
  p.ctx.beginPath();p.ctx.moveTo(x,p.t);p.ctx.lineTo(x,p.b);p.ctx.stroke();
}
function comparisonMethods() {return [...new Set([...(state.catalogue.comparison_methods||['v2_corrected','selected']),state.method])].filter(m=>state.catalogue.methods[m]);}
function drawTrajectory() {
  if(!state.data) return;
  const p=preparePlot('trajectory',{left:36,right:17,top:16,bottom:27}),{ctx}=p;
  const methods=comparisonMethods();
  const lines=[{array:state.data.gt_root,color:GT},...methods.map(m=>({array:state.data[`root_${m}`],color:state.catalogue.methods[m].color}))];
  let xmin=Infinity,xmax=-Infinity,zmin=Infinity,zmax=-Infinity;
  for(const {array} of lines)for(let i=0;i<array.length;i+=3){xmin=Math.min(xmin,array[i]);xmax=Math.max(xmax,array[i]);zmin=Math.min(zmin,array[i+2]);zmax=Math.max(zmax,array[i+2]);}
  const cx=(xmin+xmax)/2,cz=(zmin+zmax)/2;
  const scale=Math.max((xmax-xmin+.6)/(p.r-p.l),(zmax-zmin+.6)/(p.b-p.t),.001);
  const dx=scale*(p.r-p.l)/2,dz=scale*(p.b-p.t)/2;
  plotAxes(p,cx-dx,cx+dx,cz-dz,cz+dz);
  ctx.fillStyle='#929da2';ctx.textAlign='left';ctx.fillText('Z / m',3,1);
  for(const {array,color} of lines) {
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.beginPath();
    for(let i=0;i<array.length;i+=3){const x=p.x(array[i]),y=p.y(array[i+2]);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}
    ctx.stroke();const i=state.frame*3;ctx.fillStyle=color;ctx.beginPath();ctx.arc(p.x(array[i]),p.y(array[i+2]),3.5,0,Math.PI*2);ctx.fill();
  }
  ctx.fillStyle='#65736c';ctx.textAlign='left';ctx.fillText('起点',p.x(0)+5,p.y(0)-9);
  state.trajectoryPlot={...p,lines};
}
function drawErrorChart() {
  if(!state.data)return;
  const p=preparePlot('error-chart'),methods=comparisonMethods();
  const series=methods.map(method=>({method,values:chartValues(method)}));
  if(state.chart==='height')series.unshift({method:'gt',values:Float32Array.from({length:state.clip.frames},(_,i)=>state.data.gt_root[i*3+1])});
  let min=0,max=.1;
  for(const {values} of series)for(const value of values){min=Math.min(min,value);max=Math.max(max,value);}
  const padding=(max-min)*.08;
  plotAxes(p,0,state.clip.duration,min-(state.chart==='position'?0:padding),max+padding,{time:true});
  if(state.chart==='height_error'){
    p.ctx.strokeStyle=GT;p.ctx.setLineDash([4,3]);p.ctx.beginPath();p.ctx.moveTo(p.l,p.y(0));p.ctx.lineTo(p.r,p.y(0));p.ctx.stroke();p.ctx.setLineDash([]);
  }
  for(const {method,values} of series)plotLine(p,values,method==='gt'?GT:state.catalogue.methods[method].color,{width:method===state.method?1.8:1.2});
  cursor(p);p.ctx.fillStyle='#919ba2';p.ctx.textAlign='left';p.ctx.fillText('m',6,1);
  state.errorPlot=p;
}
function chartValues(method) {
  if(state.chart==='position')return state.data[`error_${method}`];
  const root=state.data[`root_${method}`];
  return Float32Array.from({length:state.clip.frames},(_,i)=>root[i*3+1]-(state.chart==='height_error'?state.data.gt_root[i*3+1]:0));
}
function drawFoot(id,foot) {
  if(!state.data)return;
  const p=preparePlot(id,{left:25,right:10,top:6,bottom:23}),{ctx}=p;
  if(state.footChart!=='stationary'){
    const velocity=state.footChart==='speed',channel=foot*3+1;
    const rootVelocity=state.data[`foot_velocity_${state.method}`];
    const actualKey=state.catalogue.methods[state.method].actual_velocity_key;
    const actual=state.data[actualKey];
    const values=array=>Float32Array.from({length:state.clip.frames},(_,i)=>velocity?Math.hypot(...array.subarray(i*6+foot*3,i*6+foot*3+3)):array[i*6+channel]);
    const series=[{values:values(state.data.gt_actual_velocity),color:GT},
      {values:values(rootVelocity),color:state.catalogue.methods[state.method].color}];
    if(actual)series.push({values:values(actual),color:'#b76c3b',dashed:true});
    let min=0,max=.1;for(const line of series)for(const v of line.values){min=Math.min(min,v);max=Math.max(max,v);}
    const padding=(max-min)*.08;plotAxes(p,0,state.clip.duration,velocity?0:min-padding,max+padding,{time:true});
    for(const line of series)plotLine(p,line.values,line.color,{dashed:line.dashed});
    cursor(p);state[id]=p;return;
  }
  plotAxes(p,0,state.clip.duration,0,1,{time:true,probability:true});
  ctx.fillStyle='#dce7df';const labels=state.data.gt_static;
  let start=null;
  for(let i=0;i<=state.clip.frames;i++) {
    const on=i<state.clip.frames&&labels[i*2+foot]>.5;
    if(on&&start===null)start=i;
    if(!on&&start!==null){const x=p.x(start/state.clip.fps),right=p.x(Math.min(i/state.clip.fps,state.clip.duration));ctx.fillRect(x,p.t,right-x,p.b-p.t);start=null;}
  }
  const thresholds=state.catalogue.vertical_diagnostics?.predicted_gate_thresholds||[.4];
  ctx.strokeStyle='#949d9f';ctx.setLineDash([3,3]);
  for(const value of thresholds){ctx.beginPath();ctx.moveTo(p.l,p.y(value));ctx.lineTo(p.r,p.y(value));ctx.stroke();}
  ctx.setLineDash([]);
  plotLine(p,state.data.static_probability,STATIC,{stride:2,channel:foot,width:1.15});
  plotLine(p,state.data.reliability,RELIABILITY,{stride:2,channel:foot,width:1.15});cursor(p);
  state[id]=p;
}
function drawPlots() {drawTrajectory();drawErrorChart();drawFoot('left-chart',0);drawFoot('right-chart',1);}

function updateReadout() {
  if(!state.data)return;
  const f=state.frame,error=state.data[`error_${state.method}`][f];
  const surface=$('surface-status'),diagnostic=state.clip.surface_diagnostics?.[state.method];
  if(surface){
    surface.hidden=!diagnostic;
    if(diagnostic){const t=diagnostic.trace;
      surface.textContent=`高度修正 ${(100*t.offset_m[f]).toFixed(1)} cm · 可信局部表面 ${t.trusted_patches[f]} · 本帧匹配 ${t.matched_count[f]} · 水平位置 σ ${(100*t.xz_sigma_m[f]).toFixed(1)} cm`;
      if(t.locked_supports)surface.textContent+=` · 锁定支撑 ${t.locked_supports[f]} · 累计隔离写图 ${t.quarantined[f]}`;
    }
  }
  setMetric('current-error',fmt(error),'m');
  const chartValue=state.chart==='position'?error:currentRoot()[f*3+1]-(state.chart==='height_error'?state.data.gt_root[f*3+1]:0);
  $('error-at-time').textContent=`${state.chart==='height_error'&&chartValue>0?'+':''}${fmt(chartValue)} m`;
  $('time').textContent=`${(f/state.clip.fps).toFixed(2)} / ${state.clip.duration.toFixed(2)} s`;
  $('seek').value=f;$('frame-number').value=f+state.clip.start_frame;
  for(const [foot,id] of [[0,'left-values'],[1,'right-values']]) {
    const i=f*2+foot;
    if(state.footChart==='stationary')$(id).textContent=`GT ${Math.round(state.data.gt_static[i])} · P ${state.data.static_probability[i].toFixed(2)} · Q ${state.data.reliability[i].toFixed(2)}`;
    else{
      const value=array=>state.footChart==='speed'?Math.hypot(...array.subarray(f*6+foot*3,f*6+foot*3+3)):array[f*6+foot*3+1];
      const actual=state.data[state.catalogue.methods[state.method].actual_velocity_key];
      $(id).textContent=`GT ${value(state.data.gt_actual_velocity).toFixed(2)} · 轨迹 ${value(state.data[`foot_velocity_${state.method}`]).toFixed(2)}${actual?` · 分支 ${value(actual).toFixed(2)}`:''} m/s`;
    }
  }
  const jointStatus=$('joint-status');
  if(jointStatus){
    const joint=!!state.catalogue.methods[state.method].joints_key;
    jointStatus.hidden=!joint;
    if(joint)jointStatus.textContent=`下肢 MPJPE ${(100*state.data.joint_lower_error[f]).toFixed(1)} cm · 原几何 ${(100*state.data.baseline_lower_error[f]).toFixed(1)} cm · 平均修正 ${(100*state.data.joint_geometry_delta[f]).toFixed(1)} cm · 脚速度 σ ${((state.data.joint_sigma[f*2]+state.data.joint_sigma[f*2+1])/2).toFixed(2)} m/s`;
  }
}
function setFrame(frame) {
  if(!state.clip||!state.data||state.loading)return;
  state.frame=clamp(Math.round(frame),0,state.clip.frames-1);
  updatePose();updateReadout();drawPlots();draw3D();
}
function refreshMethod() {
  if(!state.data)return;
  const metrics=state.clip.metrics[state.method],color=state.catalogue.methods[state.method].color;
  document.documentElement.style.setProperty('--pred',color);
  setMetric('rmse',fmt(metrics.rmse),'m');setMetric('endpoint',fmt(metrics.endpoint),'m');
  $('fourth-metric-label').textContent=state.catalogue.vertical_diagnostics?'竖直轨迹 RMSE':'根对齐姿态 MPJPE';
  setMetric('pose-error',state.catalogue.vertical_diagnostics?fmt(metrics.vertical_rmse):(state.clip.pose_mpjpe*100).toFixed(1),state.catalogue.vertical_diagnostics?'m':'cm');
  const method=state.catalogue.methods[state.method],note=$('method-note');
  const footMode=$('foot-metric');
  if(footMode){
    $('foot-stationary-legend').hidden=state.footChart!=='stationary';
    $('foot-motion-legend').hidden=state.footChart==='stationary';
    $('actual-motion-legend').hidden=!method.actual_velocity_key;
    $('motion-foot-swatch').style.color=color;
  }
  note.hidden=!method.uses_gt&&!method.note&&!state.method.startsWith('height_')&&!method.online;
  note.textContent=method.uses_gt?`${method.online?'在线门控对照 · ':''}GT 辅助诊断 · 非 IMU 独立推理结果`:method.note||(method.online?'在线局部支撑 · 不固定落脚高度 · 仅修正 Y':state.method.startsWith('height_')?'离线同平面实验 · 参考高度来自预测 · 仅修正 Y':'');
  if(metrics.status==='fallback_no_early_support'){
    note.hidden=false;
    note.textContent='早期支撑不足，已回退 V3 · 未启用平面约束 · 网格仅为 GT 几何参考';
  }
  const legend=$('trajectory-legend');legend.replaceChildren();
  for(const [name,c] of [['GT',GT],...comparisonMethods().map(m=>[state.catalogue.methods[m].short_label||(m==='selected'?'V3':m==='v2_corrected'?'V2 修正':m==='v2_raw'?'V2 原始':'实验约束'),state.catalogue.methods[m].color])]) {
    const span=document.createElement('span'),swatch=document.createElement('b');swatch.className='swatch';swatch.style.color=c;span.append(swatch,document.createTextNode(name));legend.append(span);
  }
  makeTrails();setFrame(state.frame);renderClipList();updateUrl();
}
function updateUrl() {
  const url=new URL(location.href);url.searchParams.set('clip',state.clip.id);url.searchParams.set('method',state.method);
  history.replaceState(null,'',url);
}
function renderClipList() {
  if(!state.catalogue)return;
  const query=$('search').value.toLowerCase(),person=$('person').value,dataset=$('dataset').value,sort=$('sort').value;
  const rows=state.catalogue.clips.filter(c=>(!dataset||(c.dataset||'GreenOutfit')===dataset)&&(!person||c.person===person)&&c.name.toLowerCase().includes(query));
  if(sort!=='name')rows.sort((a,b)=>(sort==='worst'?-1:1)*(a.metrics[state.method].rmse-b.metrics[state.method].rmse));
  $('count').textContent=`${rows.length} / ${state.catalogue.clips.length}`;
  const list=$('clip-list');list.replaceChildren();
  if(!rows.length){const p=document.createElement('p');p.className='empty';p.textContent='无匹配序列';list.append(p);}
  for(const clip of rows) {
    const button=document.createElement('button');button.type='button';button.className=`clip-row${clip.id===state.clip?.id?' active':''}`;
    button.dataset.clip=clip.id;button.setAttribute('aria-pressed',String(clip.id===state.clip?.id));
    const label=document.createElement('span'),name=document.createElement('span'),sub=document.createElement('span'),number=document.createElement('span');
    name.className='name';name.textContent=`${clip.dataset||'GreenOutfit'} · ${clip.person} / ${clip.action}`;
    sub.className='sub';sub.textContent=`${clip.name.split('_')[0]} · ${clip.duration.toFixed(1)} s`;
    number.className='number';number.textContent=fmt(clip.metrics[state.method].rmse);label.append(name,sub);button.append(label,number);
    button.title=clip.name;button.onclick=()=>loadClip(clip.id);list.append(button);
  }
}

let loadController;
async function loadClip(id) {
  state.requestedId=id;
  const loadId=++state.loadId;loadController?.abort();loadController=new AbortController();
  setPlaying(false);state.loading=true;$('play').disabled=true;
  $('motion-status').hidden=false;$('motion-status').textContent='正在加载动作…';$('error-message').hidden=true;
  try {
    const meta=await (await fetchChecked(`/data/${encodeURIComponent(id)}.json`,loadController.signal)).json();
    const buffer=await (await fetchChecked(`/data/${encodeURIComponent(meta.binary)}`,loadController.signal)).arrayBuffer();
    const data={};
    for(const [key,{offset,shape}] of Object.entries(meta.arrays)) {
      const length=shape.reduce((a,b)=>a*b,1);
      if(offset+length*4>buffer.byteLength)throw new Error(`数据不完整: ${key}`);
      data[key]=new Float32Array(buffer,offset,length);
    }
    if(loadId!==state.loadId)return;
    const footY=[];for(let f=0;f<meta.frames;f++)for(const j of [10,11])footY.push(data.gt_joints[f*72+j*3+1]);
    footY.sort((a,b)=>a-b);meta.local_reference_y=footY[Math.floor(footY.length*.05)];
    state.clip=meta;state.data=data;state.frame=0;state.loading=false;
    $('clip-name').textContent=meta.name;
    $('clip-meta').textContent=`${meta.person} · ${meta.frames.toLocaleString()} 帧 · ${meta.fps} FPS · ${meta.duration.toFixed(2)} s · 预热 ${meta.start_frame} 帧`;
    $('seek').max=meta.frames-1;$('frame-number').min=meta.start_frame;$('frame-number').max=meta.start_frame+meta.frames-1;
    $('play').disabled=false;$('motion-status').hidden=true;
    refreshMethod();resetCamera();
    window.__motionViewer={state,setFrame,renderer,controls};
    document.documentElement.dataset.ready='true';
  } catch(error) {if(error.name!=='AbortError'&&loadId===state.loadId)fail(error);}
}

function bindEvents() {
  $('method').onchange=()=>{state.method=$('method').value;refreshMethod();};
  $('foot-metric')?.addEventListener('change',()=>{state.footChart=$('foot-metric').value;refreshMethod();});
  $('error-metric').onchange=()=>{state.chart=$('error-metric').value;updateReadout();drawErrorChart();};
  for(const id of ['search','dataset','person','sort'])$(id).addEventListener(id==='search'?'input':'change',renderClipList);
  $('play').onclick=()=>{if(state.frame===state.clip?.frames-1)setFrame(0);setPlaying(!state.playing);};
  $('previous').onclick=()=>{setPlaying(false);setFrame(state.frame-1);};
  $('next').onclick=()=>{setPlaying(false);setFrame(state.frame+1);};
  $('seek').oninput=()=>{setPlaying(false);setFrame(Number($('seek').value));};
  $('frame-number').onchange=()=>{setPlaying(false);setFrame(Number($('frame-number').value)-state.clip.start_frame);};
  $('speed').onchange=()=>{state.speed=Number($('speed').value);};
  $('reset-camera').onclick=resetCamera;
  $('follow').onchange=()=>{if($('follow').checked){setCameraTarget(centerAtFrame());draw3D();}};
  $('root-align').onchange=()=>{state.aligned=$('root-align').checked;$('alignment-badge').textContent=state.aligned?'骨架逐帧根对齐 / 轨迹不变':'起点平移对齐';updatePose();resetCamera();};
  for(const button of document.querySelectorAll('[data-layout]'))button.onclick=()=>{
    state.layout=button.dataset.layout;
    for(const b of document.querySelectorAll('[data-layout]'))b.setAttribute('aria-pressed',String(b===button));
    $('view-labels').classList.toggle('split',state.layout==='split');resetCamera();
  };
  $('info').onclick=()=>$('definitions').showModal();
  $('retry').onclick=()=>{if(state.requestedId)loadClip(state.requestedId);else location.reload();};
  for(const id of ['error-chart','left-chart','right-chart'])$(id).addEventListener('pointerdown',event=>{
    if(!state.data)return;const p=id==='error-chart'?state.errorPlot:state[id];
    const seek=event=>{const x=event.clientX-$(id).getBoundingClientRect().left;setFrame((x-p.l)/(p.r-p.l)*(state.clip.frames-1));};
    setPlaying(false);seek(event);$(id).setPointerCapture(event.pointerId);
    $(id).onpointermove=seek;$(id).onpointerup=$(id).onpointercancel=()=>{$(id).onpointermove=null;};
  });
  $('trajectory').onclick=event=>{
    if(!state.data)return;
    const p=state.trajectoryPlot,x=event.offsetX,y=event.offsetY;let best=Infinity,frame=0;
    for(let i=0;i<state.clip.frames;i++)for(const {array} of p.lines){const d=(p.x(array[i*3])-x)**2+(p.y(array[i*3+2])-y)**2;if(d<best){best=d;frame=i;}}
    setPlaying(false);setFrame(frame);
  };
  new ResizeObserver(()=>{draw3D();drawPlots();}).observe($('stage'));
  window.addEventListener('resize',drawPlots);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)setPlaying(false);});
}

let lastTime=0,accumulator=0,lastDraw=0;
function animate(now) {
  requestAnimationFrame(animate);
  const dt=Math.min((now-lastTime)/1000,.1);lastTime=now;
  if(state.playing&&state.data){
    accumulator+=dt*state.clip.fps*state.speed;
    if(accumulator>=1){const step=Math.floor(accumulator);accumulator-=step;state.frame=Math.min(state.clip.frames-1,state.frame+step);updatePose();updateReadout();if(state.frame===state.clip.frames-1)setPlaying(false);}
    if(now-lastDraw>65){drawPlots();lastDraw=now;}
  } else accumulator=0;
  controls?.update();draw3D();
}

async function main() {
  icons();bindEvents();
  await loadSmpl();
  init3D();requestAnimationFrame(animate);
  state.catalogue=await (await fetchChecked('/data/catalogue.json')).json();
  if(state.catalogue.vertical_diagnostics?.fixed_plane){
    const replacements={
      '骨架':'预测与 GT 均使用零体型 SMPL 旋转 FK。Joint 方案额外修正下肢局部旋转；Root 和 Online 方案保持原姿态。',
      '参考平面':'网格使用当前方案的约束平面。GGG 使用 GT 几何参考；PPP 从预测的早期稳定支撑估计并冻结。GT 参考本身也是几何近似，不是实测地面。',
      '静止与可靠度':'阴影为保守 GT 几何接触代理，曲线为原模型概率与可靠度，并不显示每种方法实际启用的接触门控。GT 接触代理不是力传感器测量。',
      '同平面高度实验':'所有修正方法假设整段共用一个固定水平面。G/P 依次表示接触点、接触门控、平面来源是否使用 GT。PPP 不读取 GT 优化证据。',
      '离线区间约束':'Root 和 Joint 使用整段离线优化。Online 逐帧输出，支撑确认后启用高度反馈，平面跨支撑切换保留；当前尚未接入默认流式推理。',
      '竖直诊断':'本轮仅修正根高度，起点和 X/Z 保持不变。Joint 同时修正腿部旋转。根高度误差变小可能包含平面与姿态偏差的抵消，需结合接触误差评估。'
    };
    for(const term of $('definitions').querySelectorAll('dt'))if(replacements[term.textContent])term.nextElementSibling.textContent=replacements[term.textContent];
    if(state.catalogue.vertical_diagnostics.foot_calibration){
      const calibrated={
        '骨架':'几何校准方案用当前姿态预测最多 5° 的下肢局部旋转修正，保持 SMPL 骨长；其余方案使用原姿态。两者均使用零体型参数，未做个体体型标定。',
        '同平面高度实验':'高度偏差仅用 177 段训练数据中的合格片段拟合，几何模型与组合方案使用 20 段验证集选择。46 段 GreenOutfit 仅用于扩大评估；没有用这些片段的 GT 修正推理输入。',
        '离线区间约束':'本轮反馈逐帧输出，平面跨支撑切换保留。整段共用固定水平面的假设仍可能失败，且硬防穿透会引入瞬时高度变化；默认推理尚未改变。',
        '竖直诊断':'比较原 V3、未校准在线反馈、仅几何、仅高度及联合校准。所有方案保留起点与 X/Z，图中根高度 Y 不等于脚部接触误差。',
        '参考平面':'在线方案网格显示其估计并冻结的平面；高度校准在原始平面可行性截断后施加。V3 与仅几何方案的网格只作 GT 几何参考，不参与推理。'
      };
      for(const term of $('definitions').querySelectorAll('dt'))if(calibrated[term.textContent])term.nextElementSibling.textContent=calibrated[term.textContent];
    }
    if(state.catalogue.vertical_diagnostics.predicted_gate_thresholds){
      $('foot-stationary-legend').querySelector('span:last-child').lastChild.textContent='预测门控阈值 0.35 / 0.65';
    }
    if(state.catalogue.vertical_diagnostics.packet_guard){
      const guarded={
        '骨架':'Guarded 与 Packet guard 仅在 IMU 丢失或非有限时短暂保持上一有效姿态，再执行原几何校准。合法快速动作不触发该回退。',
        '同平面高度实验':'Guarded 与 Deadline 只允许在评分起点后 3 秒内建立平面；超时后整段回退 V3，禁止用后期累积漂移重新定地面。',
        '竖直诊断':'比较原联合校准、仅初始化截止、仅无效 IMU 姿态回退及联合处理。输入轨迹和接触概率冻结，起点和 X/Z 保持不变。',
        '参考平面':'有有效平面时网格显示估计平面；初始化超时或 V3 的网格仅为 GT 几何参考，不参与推理。'
      };
      for(const term of $('definitions').querySelectorAll('dt'))if(guarded[term.textContent])term.nextElementSibling.textContent=guarded[term.textContent];
    }
  }
  if(state.catalogue.joint_motion){
    const status=document.createElement('p');status.id='joint-status';$('method-note').after(status);
    $('foot-metric').hidden=false;
    const title=document.createElement('dt'),detail=document.createElement('dd');
    title.textContent='联合几何与脚位移';detail.textContent='本轮联合方案显示修正后的 8 个下肢关节点位置；SMPL 旋转未修改。实线为当前轨迹与显示几何合成的脚世界速度，虚线为网络实际脚速度分支；两者不是同一输出。GT 仅用于对照。置零项使用同一组训练权重，未单独重训。';
    $('definitions').querySelector('dl').prepend(title,detail);
    for(const term of $('definitions').querySelectorAll('dt')){
      if(term.textContent==='骨架')term.nextElementSibling.textContent='原方案为 LIP FK；联合方案额外显示下肢位置修正，未更新 SMPL 旋转。GT 来自 joint.pt。';
      if(term.textContent==='轨迹')term.nextElementSibling.textContent='来自各方案保存的评估结果，前 29 帧预热，只做起点平移对齐，不做旋转或尺度拟合。';
    }
  }
  if(state.catalogue.vertical_diagnostics?.learned_drift){
    const title=document.createElement('dt'),detail=document.createElement('dd');
    title.textContent='在线重训';
    detail.textContent='完整姿态与 10 路 IMU 输入持续记忆网络，以多时间尺度累计位移误差训练速度修正。仅使用当前及历史帧，不固定地面高度，不回改历史输出。训练与模型选择使用原训练集、验证集，GreenOutfit 仅用于诊断评估。画面中的参考网格不是推理约束。';
    $('definitions').querySelector('dl').prepend(title,detail);
  }
  if(state.catalogue.vertical_diagnostics?.surface_memory){
    const status=document.createElement('p');status.id='surface-status';
    $('method-note').after(status);
  }
  if(state.catalogue.vertical_diagnostics?.surface_identity){
    const irrelevant=new Set(['竖直诊断','同平面高度实验','离线区间约束']);
    for(const term of $('definitions').querySelectorAll('dt'))if(irrelevant.has(term.textContent)){
      term.nextElementSibling?.remove();term.remove();
    }
  }
  if(state.catalogue.vertical_diagnostics?.online&&!state.catalogue.vertical_diagnostics?.surface_memory){
    const title=document.createElement('dt'),detail=document.createElement('dd');
    title.textContent='在线局部支撑';
    detail.textContent='每帧仅使用当前与历史观测，过去输出不回写。左右脚独立建锚，支撑结束后释放，再次落脚重新初始化高度；不同落脚可处于不同高度。确认支撑只延后启用约束，不延迟轨迹输出。验证集选择的输出增益用于保守混合原 V3 与局部滤波结果；在线收益不能沿用离线同平面结论。输入 IMU 已经校准、去噪，采集和去噪延迟不在本次评估内。';
    $('definitions').querySelector('dl').prepend(title,detail);
  }
  if(state.catalogue.vertical_diagnostics){state.chart='height_error';$('error-metric').value=state.chart;}
  for(const [value,method] of Object.entries(state.catalogue.methods)){$('method').add(new Option(method.label,value));}
  const params=new URLSearchParams(location.search);
  if(state.catalogue.default_method)state.method=state.catalogue.default_method;
  if(params.has('method')&&state.catalogue.methods[params.get('method')])state.method=params.get('method');
  $('method').value=state.method;
  const datasets=[...new Set(state.catalogue.clips.map(c=>c.dataset||'GreenOutfit'))].sort();
  const people=[...new Set(state.catalogue.clips.map(c=>c.person))].sort();
  $('dataset').replaceChildren(new Option('全部数据集',''));
  for(const label of datasets)$('dataset').add(new Option(label,label));
  $('person').replaceChildren(new Option('全部人员',''));
  for(const person of people)$('person').add(new Option(person,person));
  const counts=datasets.map(label=>`${label} ${state.catalogue.clips.filter(c=>(c.dataset||'GreenOutfit')===label).length}`).join(' · ');
  $('dataset-label').textContent=datasets.length>1?'数据集':'数据集';
  $('dataset-count').textContent=`${state.catalogue.clips.length} clips · ${people.length} people · ${counts}`;
  renderClipList();
  const selected=state.catalogue.clips.find(c=>c.id===params.get('clip')||c.name===params.get('clip'))||state.catalogue.clips[0];
  if(!selected)throw new Error('导出目录没有序列');
  await loadClip(selected.id);
}
main().catch(fail);
