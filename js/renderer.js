// WebGL2 view: lit concrete maze, HDR streamline trails, two articulated robots.
import { WALL_HALF } from './physics.js';
import { EXTENT } from './fluid.js';
import { Robot, CAPSULE_STRIDE } from './robot.js';

const WALL_H = 1.5;
const BEVEL = 0.055;
const FOV = 0.62;
const LIGHT = norm([-0.52, 0.42, 1.05]);
const TAU = Math.PI * 2;

/* ------------------------------------------------------------------ maths */
function norm(v) { const d = Math.hypot(...v) || 1; return v.map((x) => x / d); }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
function lookAt(eye, at, up) {
  const f = norm(at.map((v, i) => v - eye[i])), s = norm(cross(f, up)), u = cross(s, f);
  return new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
}
function perspective(fov, aspect, n, f) {
  const t = 1 / Math.tan(fov / 2);
  return new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, (2 * f * n) / (n - f), 0]);
}
function ortho(s, n, f) {
  return new Float32Array([1 / s, 0, 0, 0, 0, 1 / s, 0, 0, 0, 0, -2 / (f - n), 0, 0, 0, -(f + n) / (f - n), 1]);
}

/* ---------------------------------------------------------------- shaders */
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow;
`;
const COMMON = `
uniform highp sampler2DShadow uShadow; uniform sampler2D uTrail;
uniform vec3 uLight, uEye; uniform vec4 uRed, uCyan; uniform float uTrailGain, uTime;
uniform mat4 uLightVP;
float hash(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float noise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p){ return noise(p)*.55+noise(p*2.7+7.1)*.28+noise(p*7.3+3.3)*.17; }
float shadow(vec3 p, vec3 n){
  vec4 q=uLightVP*vec4(p+n*.035,1.); vec3 s=q.xyz*.5+.5; s.z-=.0012; vec2 t=1./vec2(textureSize(uShadow,0)); float a=0.;
  for(int i=0;i<4;i++){ vec2 o=(vec2(i&1,i>>1)-.5)*1.6; a+=texture(uShadow,vec3(s.xy+o*t,s.z)); }
  return a*.25; }
vec3 trail(vec2 p,float lod){ return textureLod(uTrail,p/${(2 * EXTENT).toFixed(1)}+.5,lod).rgb*uTrailGain; }
vec3 lamps(vec3 p, vec3 n){ vec3 c=vec3(0);
  vec3 d=vec3(uRed.xy,.95)-p; float q=dot(d,d); c+=vec3(1.,.07,.05)*uRed.w*(.35+.65*max(0.,dot(n,d)/sqrt(q)))/(1.+q*.9);
  d=vec3(uCyan.xy,.95)-p; q=dot(d,d); c+=vec3(.05,.75,.9)*uCyan.w*(.35+.65*max(0.,dot(n,d)/sqrt(q)))/(1.+q*1.1);
  return c; }
vec3 tone(vec3 c, vec2 px){ float m=max(c.r,max(c.g,c.b)); c*=(1.-exp(-m*1.15))/max(m,1e-4); c=mix(c,vec3(m>1.?1.:m),smoothstep(1.4,6.,m)*.55);
  return pow(c,vec3(.4545))+(hash(px)-.5)/255.; }
`;
const WALL_VS = `${HEAD}
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aUv;
uniform mat4 uVP; uniform float uPhase[7]; out vec3 vPos,vNor,vLocal; out vec3 vUv;
void main(){ float a=uPhase[int(aUv.w+.5)],c=cos(a),s=sin(a); mat2 m=mat2(c,s,-s,c);
  vLocal=aPos; vPos=vec3(m*aPos.xy,aPos.z); vNor=vec3(m*aNor.xy,aNor.z); vUv=aUv.xyz; gl_Position=uVP*vec4(vPos,1.); }`;
const WALL_FS = `${HEAD}${COMMON}
in vec3 vPos,vNor,vLocal; in vec3 vUv; out vec4 o;
void main(){ vec3 n=normalize(vNor); float top=smoothstep(.9,.99,n.z),bev=smoothstep(.2,.5,n.z)*(1.-top);
  vec2 uv=mix(vUv.xy,vLocal.xy,top); float f=fbm(uv*vec2(1.7,2.1)),g=noise(uv*vec2(23.,31.));
  vec3 alb=mix(vec3(.118,.124,.133),vec3(.205,.214,.228),f)*(.88+.24*g);
  float streak=noise(vec2(uv.x*5.,uv.y*.6)); alb*=mix(.80+.32*streak,1.,top);
  float seam=0.,hole=0.;
  if(top<.5){ float u=vUv.x/1.32,e=fwidth(u); seam=1.-smoothstep(.008,.016+e,abs(fract(u)-.5)); seam=max(seam,1.-smoothstep(.006,.014,abs(vUv.y-.74)));
    vec2 h=vec2((fract(u*2.)-.5)*.66,(abs(vUv.y-.74)-.38)); hole=1.-smoothstep(.022,.036,length(h)); }
  else { float u=vUv.x/2.64; seam=(1.-smoothstep(.004,.010,abs(fract(u)-.5)))*.7; }
  alb*=1.-.45*seam; alb*=1.-.6*hole;
  float sh=shadow(vPos,n),nl=max(0.,dot(n,uLight));
  float ao=mix(.42,1.,smoothstep(0.,.85,vPos.z));
  vec3 c=alb*(vec3(1.05,1.05,1.07)*nl*sh*2.05+vec3(.22,.26,.34)*(.45+.55*n.z)*ao);
  c+=alb*bev*vec3(.95,1.,1.08)*(.55+1.35*nl*sh);
  vec3 glow=trail(vPos.xy+n.xy*.55,4.3)*.9+trail(vPos.xy+n.xy*.9,5.6)*.8;
  c+=glow*alb*9.*(1.-top)*pow(clamp(1.-vPos.z/${WALL_H.toFixed(1)},0.,1.),1.4);
  c+=lamps(vPos,n)*alb*7.;
  vec3 v=normalize(uEye-vPos),h=normalize(v+uLight); c+=pow(max(0.,dot(n,h)),42.)*sh*.10;
  o=vec4(tone(c,gl_FragCoord.xy),1.); }`;
const FLOOR_VS = `${HEAD}
layout(location=0) in vec2 aPos; uniform mat4 uVP; out vec3 vPos; void main(){ vPos=vec3(aPos*70.,0.); gl_Position=uVP*vec4(vPos,1.); }`;
const FLOOR_FS = `${HEAD}${COMMON}
in vec3 vPos; out vec4 o;
void main(){ vec2 p=vPos.xy; float r=length(p); vec3 n=vec3(0,0,1);
  float f=fbm(p*.9),g=noise(p*19.); vec3 alb=mix(vec3(.0040,.0056,.0095),vec3(.0085,.0112,.0180),f)*(.85+.3*g);
  vec2 q=abs(fract(p)-.5),w=fwidth(p)*1.1; float line=max(1.-smoothstep(0.,w.x,.5-q.x),1.-smoothstep(0.,w.y,.5-q.y));
  alb+=line*vec3(.0045,.0068,.0115);
  float inside=1.-smoothstep(18.28,18.32,r),sh=shadow(vPos,n);
  vec3 c=alb*(vec3(1.,1.05,1.15)*sh*1.5+vec3(.5,.60,.82)*.42);
  c+=lamps(vPos,n)*(alb*9.+.020);
  if(inside>0.){ vec3 t=trail(p,0.); t.b-=min(t.r,t.b)*.85; vec3 b=trail(p,2.6)*.42+trail(p,4.2)*.34+trail(p,5.8)*.22; b.b-=min(b.r,b.b)*.8; c+=(t*.95+b)*mix(.50,1.,sh)*inside; }
  c*=mix(1.,.40,smoothstep(18.6,31.,r));
  o=vec4(tone(c,gl_FragCoord.xy),1.); }`;
const CAP_VS = `${HEAD}
layout(location=0) in vec4 aN; layout(location=1) in vec4 aA; layout(location=2) in vec4 aB; layout(location=3) in vec4 aCol;
uniform mat4 uVP; out vec3 vPos,vNor; out vec4 vCol;
void main(){ vec3 d=aB.xyz-aA.xyz; float l=length(d); vec3 k=l>1e-4?d/l:vec3(0,0,1); vec3 i=normalize(cross(abs(k.z)<.95?vec3(0,0,1):vec3(1,0,0),k)),j=cross(k,i);
  vec3 n=i*aN.x+j*aN.y+k*aN.z; vPos=mix(aA.xyz,aB.xyz,aN.w)+n*mix(aA.w,aB.w,aN.w); vNor=n; vCol=aCol; gl_Position=uVP*vec4(vPos,1.); }`;
const CAP_FS = `${HEAD}${COMMON}
in vec3 vPos,vNor; in vec4 vCol; out vec4 o;
void main(){ vec3 n=normalize(vNor),v=normalize(uEye-vPos); float nl=max(0.,dot(n,uLight)),sh=shadow(vPos,n);
  vec3 alb=vCol.rgb; float rim=pow(1.-max(0.,dot(n,v)),2.6);
  vec3 c=alb*(vec3(1.05,1.03,1.)*nl*mix(.35,1.,sh)*1.75+vec3(.40,.48,.66)*(.35+.4*max(0.,n.z)));
  c+=pow(max(0.,dot(n,normalize(v+uLight))),60.)*.75*mix(.4,1.,sh)+rim*(alb*.9+.10);
  c+=trail(vPos.xy,4.5)*alb*2.*max(0.,.4-n.z*.4);
  c=mix(c,alb*2.6,vCol.a); o=vec4(tone(c,gl_FragCoord.xy),1.); }`;
const FLAT_VS = `${HEAD}
layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol; layout(location=2) in vec2 aUv; uniform mat4 uVP; out vec4 vCol; out vec2 vUv;
void main(){ vCol=aCol; vUv=aUv; gl_Position=uVP*vec4(aPos,1.); }`;
// aUv: x = across a soft line (-1..1) or disc coordinates when |uv.y| <= 1; uv.y = 2 marks a line, 3 plain fill, 4 a ring.
const FLAT_FS = `${HEAD}
in vec4 vCol; in vec2 vUv; out vec4 o; uniform float uDark;
void main(){ float a=vCol.a; if(vUv.y<1.5){ float d=length(vUv); a*=pow(max(0.,1.-d),1.6); } else if(vUv.y<2.5) a*=pow(max(0.,1.-abs(vUv.x)),1.3);
  if(uDark>.5) o=vec4(0.,0.,0.,a); else o=vec4(pow(vCol.rgb,vec3(.4545))*a,0.); }`;
const TRAIL_VS = `${HEAD}
layout(location=0) in vec2 aC; layout(location=1) in vec4 aSeg; layout(location=2) in vec2 aSp; uniform float uPx; out vec3 vCol; out float vX;
void main(){ vec2 d=aSeg.zw-aSeg.xy; float l=length(d); d=l>1e-5?d/l:vec2(1,0); vec2 n=vec2(-d.y,d.x);
  float w=uPx*(.85+.55*smoothstep(4.,11.,aSp.x)); vec2 p=mix(aSeg.xy,aSeg.zw,aC.x)+n*aC.y*w;
  float s=aSp.x; vec3 c=mix(vec3(.002,.050,.95),vec3(.002,.24,1.65),smoothstep(.4,3.4,s)); c=mix(c,vec3(.02,.85,1.35),smoothstep(3.6,6.6,s)); c=mix(c,vec3(1.75,.80,.010),smoothstep(6.8,8.6,s)); c=mix(c,vec3(2.5,1.42,.035),smoothstep(9.5,14.,s));
  vCol=c*aSp.y; vX=aC.y; gl_Position=vec4(p/${EXTENT.toFixed(1)},0.,1.); }`;
const TRAIL_FS = `${HEAD}
in vec3 vCol; in float vX; out vec4 o; uniform float uGain; void main(){ o=vec4(vCol*uGain*(1.-vX*vX),1.); }`;
const FADE_VS = `${HEAD}
layout(location=0) in vec2 aPos; out vec2 vUv; void main(){ vUv=aPos*.5+.5; gl_Position=vec4(aPos,0.,1.); }`;
const FADE_FS = `${HEAD}
in vec2 vUv; out vec4 o; uniform sampler2D uSrc; uniform float uFade,uCut; void main(){ o=vec4(max(vec3(0.),textureLod(uSrc,vUv,0.).rgb*uFade-uCut),1.); }`;
const DEPTH_FS = `${HEAD} void main(){}`;

/* ------------------------------------------------------------- wall meshes */
/** Extrude an outline that hugs a centreline: vertical faces, bevel, flat top, round ends. */
function buildWalls(world) {
  const v = [], idx = [];
  const push = (x, y, z, nx, ny, nz, u, w, across, ring) => { v.push(x, y, z, nx, ny, nz, u, w, across, ring); return v.length / 10 - 1; };
  const quad = (a, b, c, d) => idx.push(a, b, c, a, c, d);
  const b45 = Math.SQRT1_2;

  function capsule(line, ring) {
    // line: [{x,y,nx,ny,s}] with n the left normal.
    const loop = [];
    const n = line.length, first = line[0], last = line[n - 1];
    for (let i = 0; i < n; i++) loop.push({ x: line[i].x, y: line[i].y, nx: -line[i].nx, ny: -line[i].ny, s: line[i].s });
    const cap = (p, sgn) => {
      const a0 = Math.atan2(-p.ny * sgn, -p.nx * sgn);
      for (let i = 1; i < 8; i++) { const a = a0 + (i / 8) * Math.PI; loop.push({ x: p.x, y: p.y, nx: Math.cos(a), ny: Math.sin(a), s: p.s + (sgn * i * Math.PI * WALL_HALF) / 8 }); }
    };
    cap(last, 1);
    for (let i = n - 1; i >= 0; i--) loop.push({ x: line[i].x, y: line[i].y, nx: line[i].nx, ny: line[i].ny, s: line[i].s });
    cap(first, -1);
    faces(loop, ring);
    for (let i = 0; i < n - 1; i++) {
      const t = WALL_HALF - BEVEL, p = line[i], q = line[i + 1];
      const top = (e, side) => push(e.x + side * e.nx * t, e.y + side * e.ny * t, WALL_H, 0, 0, 1, e.s, 0, side, ring);
      quad(top(p, -1), top(q, -1), top(q, 1), top(p, 1));
    }
    for (const [p, sgn] of [[last, 1], [first, -1]]) {
      const c = push(p.x, p.y, WALL_H, 0, 0, 1, p.s, 0, 0, ring), a0 = Math.atan2(-p.ny * sgn, -p.nx * sgn), t = WALL_HALF - BEVEL;
      let prev = -1;
      for (let i = 0; i <= 8; i++) {
        const a = a0 + (i / 8) * Math.PI, k = push(p.x + Math.cos(a) * t, p.y + Math.sin(a) * t, WALL_H, 0, 0, 1, p.s, 0, 1, ring);
        if (prev >= 0) idx.push(c, prev, k);
        prev = k;
      }
    }
  }

  function faces(loop, ring) {
    const n = loop.length, H = WALL_H;
    for (let i = 0; i < n; i++) {
      const p = loop[i], q = loop[(i + 1) % n];
      const at = (e, off, z, nz) => push(e.x + e.nx * off, e.y + e.ny * off, z, e.nx * (nz ? b45 : 1), e.ny * (nz ? b45 : 1), nz, e.s, z, 1, ring);
      const o = WALL_HALF, t = WALL_HALF - BEVEL;
      quad(at(p, o, 0, 0), at(q, o, 0, 0), at(q, o, H - BEVEL, 0), at(p, o, H - BEVEL, 0));
      quad(at(p, o, H - BEVEL, b45), at(q, o, H - BEVEL, b45), at(q, t, H, b45), at(p, t, H, b45));
    }
  }

  for (const [ring, , , t0, t1] of world.maze.wall_arcs) {
    const r = world.R[ring], full = t1 - t0 > 6.28, n = Math.max(3, Math.ceil(((t1 - t0) * r) / 0.3));
    const line = Array.from({ length: n + 1 }, (_, i) => {
      const a = t0 + ((t1 - t0) * i) / n;
      return { x: Math.cos(a) * r, y: Math.sin(a) * r, nx: -Math.cos(a), ny: -Math.sin(a), s: (a - t0) * r };
    });
    if (!full) { capsule(line, ring); continue; }
    line.pop();
    faces(line, ring);
    faces(line.map((p) => ({ ...p, nx: -p.nx, ny: -p.ny })).reverse(), ring);
    const t = WALL_HALF - BEVEL;
    line.forEach((p, i) => {
      const q = line[(i + 1) % line.length], top = (e, side) => push(e.x + side * e.nx * t, e.y + side * e.ny * t, WALL_H, 0, 0, 1, e.s, 0, side, ring);
      quad(top(p, -1), top(q, -1), top(q, 1), top(p, 1));
    });
  }
  for (const [ring, r0, r1, t] of world.maze.wall_radials) {
    const c = Math.cos(t), s = Math.sin(t), n = Math.max(2, Math.ceil((r1 - r0) / 0.6));
    capsule(Array.from({ length: n + 1 }, (_, i) => { const r = r0 + ((r1 - r0) * i) / n; return { x: c * r, y: s * r, nx: -s, ny: c, s: r - r0 }; }), ring);
  }
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

function buildCapsule() {
  const v = [], idx = [], SEG = 14, HALF = 5;
  for (let i = 0; i < HALF * 2; i++) {
    const upper = i >= HALF, a = -Math.PI / 2 + (Math.PI / 2) * ((i - (upper ? 1 : 0)) / (HALF - 1));
    for (let s = 0; s < SEG; s++) { const b = (s / SEG) * TAU; v.push(Math.cos(a) * Math.cos(b), Math.cos(a) * Math.sin(b), Math.sin(a), upper ? 1 : 0); }
  }
  for (let i = 0; i < HALF * 2 - 1; i++) for (let s = 0; s < SEG; s++) {
    const a = i * SEG + s, b = i * SEG + ((s + 1) % SEG);
    idx.push(a, b, b + SEG, a, b + SEG, a + SEG);
  }
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

/* ---------------------------------------------------------------- renderer */
export class Renderer {
  constructor(canvas, { lowPower = false } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This game needs WebGL 2. Try a current version of Chrome, Edge, Firefox or Safari.');
    this.gl = gl;
    this.canvas = canvas;
    this.low = lowPower;
    this.scale = 1;
    this.maxDpr = lowPower ? 1.5 : 2;
    this.lost = false;
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });
    canvas.addEventListener('webglcontextrestored', () => { this.#setup(); if (this.world) this.setWorld(this.world, this.tracers); this.lost = false; });
    this.cam = { x: 0, y: 0, span: 30, tilt: 0.5, shiftX: 0, shiftY: 0 };
    this.robots = [new Robot('tagger'), new Robot('runner')];
    this.flat = new Float32Array(9 * 12000);
    this.#setup();
  }

  #setup() {
    const gl = this.gl;
    this.programs = {
      wall: this.#program(WALL_VS, WALL_FS), floor: this.#program(FLOOR_VS, FLOOR_FS), cap: this.#program(CAP_VS, CAP_FS),
      flat: this.#program(FLAT_VS, FLAT_FS), trail: this.#program(TRAIL_VS, TRAIL_FS), fade: this.#program(FADE_VS, FADE_FS),
      wallDepth: this.#program(WALL_VS, DEPTH_FS), capDepth: this.#program(CAP_VS, DEPTH_FS),
    };
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.quadVao = this.#vao(() => this.#attr(0, 2, 8, 0));

    const cap = buildCapsule();
    this.capCount = cap.indices.length;
    const capV = this.#buffer(cap.vertices);
    this.capInst = gl.createBuffer();
    this.capVao = this.#vao(() => {
      gl.bindBuffer(gl.ARRAY_BUFFER, capV); this.#attr(0, 4, 16, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.capInst);
      for (let i = 0; i < 3; i++) this.#attr(i + 1, 4, CAPSULE_STRIDE * 4, i * 16, 1);
      this.#index(cap.indices);
    });
    this.capData = new Float32Array(CAPSULE_STRIDE * 160);

    const corner = this.#buffer(new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]));
    this.segBuf = gl.createBuffer();
    this.trailVao = this.#vao(() => {
      gl.bindBuffer(gl.ARRAY_BUFFER, corner); this.#attr(0, 2, 8, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.segBuf); this.#attr(1, 4, 24, 0, 1); this.#attr(2, 2, 24, 16, 1);
    });
    this.flatBuf = gl.createBuffer();
    this.flatVao = this.#vao(() => { gl.bindBuffer(gl.ARRAY_BUFFER, this.flatBuf); this.#attr(0, 3, 36, 0); this.#attr(1, 4, 36, 12); this.#attr(2, 2, 36, 28); });

    // Shadow map covers the whole arena from the key light.
    const S = this.low ? 1536 : 3072;
    this.shadowSize = S;
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, S, S);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    this.lightVP = mul(ortho(20.5, 5, 75), lookAt(LIGHT.map((v) => v * 40), [0, 0, 0], [0, 1, 0]));

    // World-aligned HDR trail buffers with mips, which double as the glow.
    const half = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float');
    this.hdr = !!half;
    const T = (this.trailSize = this.low ? 1024 : 2048);
    this.trailTex = [0, 1].map(() => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 8, this.hdr ? gl.RGBA16F : gl.RGBA8, T, T);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      return t;
    });
    this.trailFbo = this.trailTex.map((t) => {
      const f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
      return f;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.trailAt = 0;
  }

  #program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`shader: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`link: ${gl.getProgramInfoLog(p)}`);
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name.replace('[0]', '')] = gl.getUniformLocation(p, name); }
    return { p, u };
  }

  #buffer(data) { const gl = this.gl, b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; }
  #vao(fn) { const gl = this.gl, v = gl.createVertexArray(); gl.bindVertexArray(v); fn(); gl.bindVertexArray(null); return v; }
  #attr(i, size, stride, offset, div = 0) { const gl = this.gl; gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, gl.FLOAT, false, stride, offset); if (div) gl.vertexAttribDivisor(i, div); }
  #index(data) { const gl = this.gl, b = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data, gl.STATIC_DRAW); }

  setWorld(world, tracers) {
    this.world = world;
    this.tracers = tracers;
    const gl = this.gl;
    if (!this.wallVao || this.wallGl !== this.programs) {
      const m = buildWalls(world), b = this.#buffer(m.vertices);
      this.wallCount = m.indices.length;
      this.wallVao = this.#vao(() => { gl.bindBuffer(gl.ARRAY_BUFFER, b); this.#attr(0, 3, 40, 0); this.#attr(1, 3, 40, 12); this.#attr(2, 4, 40, 24); this.#index(m.indices); });
      this.wallGl = this.programs;
    }
    for (const f of this.trailFbo) { gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  resize() {
    const c = this.canvas, d = Math.min(this.maxDpr, window.devicePixelRatio || 1) * this.scale;
    const w = Math.max(1, Math.round(c.clientWidth * d)), h = Math.max(1, Math.round(c.clientHeight * d));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    this.aspect = w / h;
  }

  /** Ease the camera toward a focus point and a visible span in metres (shorter screen axis aware). */
  follow(x, y, span, dt, snap = false, shiftX = 0, shiftY = 0) {
    const k = snap ? 1 : 1 - Math.exp(-dt * 5), z = snap ? 1 : 1 - Math.exp(-dt * 1.6), c = this.cam;
    c.x += (x - c.x) * k; c.y += (y - c.y) * k; c.span += (span - c.span) * z;
    c.shiftX += (shiftX - c.shiftX) * k; c.shiftY += (shiftY - c.shiftY) * k;
    const dist = c.span / 2 / Math.tan(FOV / 2) / Math.min(1, this.aspect * 1.25);
    this.eye = [c.x, c.y - Math.sin(c.tilt) * dist, Math.cos(c.tilt) * dist];
    this.view = lookAt(this.eye, [c.x, c.y, 0], [0, 1, 0]);
    const p = perspective(FOV, this.aspect, 2, 160);
    p[8] = -c.shiftX; p[9] = -c.shiftY;
    this.vp = mul(p, this.view);
  }

  /** World ground point (z = h) to CSS pixels. */
  project(x, y, h = 0) {
    const m = this.vp, w = m[3] * x + m[7] * y + m[11] * h + m[15];
    return {
      x: ((m[0] * x + m[4] * y + m[8] * h + m[12]) / w * 0.5 + 0.5) * this.canvas.clientWidth,
      y: (0.5 - (m[1] * x + m[5] * y + m[9] * h + m[13]) / w * 0.5) * this.canvas.clientHeight,
    };
  }

  /** CSS pixels to the ground plane. */
  unproject(px, py) {
    const t = Math.tan(FOV / 2), a = ((px / this.canvas.clientWidth) * 2 - 1 - this.cam.shiftX) * t * this.aspect, b = (1 - (py / this.canvas.clientHeight) * 2 - this.cam.shiftY) * t, v = this.view;
    const d = [v[0] * a + v[1] * b - v[2], v[4] * a + v[5] * b - v[6], v[8] * a + v[9] * b - v[10]];
    const k = -this.eye[2] / Math.min(-1e-3, d[2]);
    return { x: this.eye[0] + d[0] * k, y: this.eye[1] + d[1] * k };
  }

  /* --- flat translucent geometry ------------------------------------------------ */
  #v(x, y, z, c, a, u, w) { const f = this.flat, i = this.nf; if (i + 9 > f.length) return; f[i] = x; f[i + 1] = y; f[i + 2] = z; f[i + 3] = c[0]; f[i + 4] = c[1]; f[i + 5] = c[2]; f[i + 6] = a; f[i + 7] = u; f[i + 8] = w; this.nf += 9; }
  #disc(x, y, z, r, c, a) {
    const q = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]];
    for (const [u, w] of q) this.#v(x + u * r, y + w * r, z, c, a, u, w);
  }
  #line(x0, y0, x1, y1, z, w, c, a0, a1 = a0) {
    const d = Math.hypot(x1 - x0, y1 - y0) || 1, nx = (-(y1 - y0) / d) * w, ny = ((x1 - x0) / d) * w;
    this.#v(x0 - nx, y0 - ny, z, c, a0, -1, 2); this.#v(x1 - nx, y1 - ny, z, c, a1, -1, 2); this.#v(x1 + nx, y1 + ny, z, c, a1, 1, 2);
    this.#v(x0 - nx, y0 - ny, z, c, a0, -1, 2); this.#v(x1 + nx, y1 + ny, z, c, a1, 1, 2); this.#v(x0 + nx, y0 + ny, z, c, a0, 1, 2);
  }
  #ring(x, y, z, r, w, c, a) {
    for (let i = 0; i < 28; i++) { const p = (i / 28) * TAU, q = ((i + 1) / 28) * TAU; this.#line(x + Math.cos(p) * r, y + Math.sin(p) * r, x + Math.cos(q) * r, y + Math.sin(q) * r, z, w, c, a); }
  }
  #flush(vp, dark = false) {
    const gl = this.gl, { p, u } = this.programs.flat;
    if (!this.nf) return;
    gl.useProgram(p); gl.uniformMatrix4fv(u.uVP, false, vp); gl.uniform1f(u.uDark, dark ? 1 : 0);
    gl.bindVertexArray(this.flatVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.flatBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.flat.subarray(0, this.nf), gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.TRIANGLES, 0, this.nf / 9);
    this.nf = 0;
  }

  #trails(dt, show) {
    const gl = this.gl, T = this.trailSize, { fade, trail } = this.programs;
    const src = this.trailAt, dst = 1 - src;
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    gl.viewport(0, 0, T, T);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFbo[dst]);
    gl.useProgram(fade.p); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.trailTex[src]);
    gl.uniform1i(fade.u.uSrc, 1); gl.uniform1f(fade.u.uFade, Math.exp(-dt / (show ? 0.75 : 0.12))); gl.uniform1f(fade.u.uCut, this.hdr ? 0.0004 : 0.004);
    gl.bindVertexArray(this.quadVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (show && dt > 0) {
      gl.enable(gl.BLEND); gl.blendEquation(gl.MAX); // lines stay separate where many overlap
      gl.useProgram(trail.p); gl.uniform1f(trail.u.uPx, ((2 * EXTENT) / T) * (this.low ? 0.9 : 1.15)); gl.uniform1f(trail.u.uGain, 1);
      gl.bindVertexArray(this.trailVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.segBuf); gl.bufferData(gl.ARRAY_BUFFER, this.tracers.segments, gl.DYNAMIC_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.tracers.count);
      gl.blendEquation(gl.FUNC_ADD); gl.disable(gl.BLEND);
    }
    gl.bindTexture(gl.TEXTURE_2D, this.trailTex[dst]); gl.generateMipmap(gl.TEXTURE_2D);
    this.trailAt = dst;
  }

  #common(prog, s) {
    const gl = this.gl, { p, u } = prog;
    gl.useProgram(p);
    gl.uniformMatrix4fv(u.uVP, false, this.vp); gl.uniformMatrix4fv(u.uLightVP, false, this.lightVP);
    gl.uniform3fv(u.uLight, LIGHT); gl.uniform3fv(u.uEye, this.eye);
    gl.uniform4f(u.uRed, s.tagger.x, s.tagger.y, 0, 0.55 + s.danger * 1.5); gl.uniform4f(u.uCyan, s.runner.x, s.runner.y, 0, 0.42);
    gl.uniform1i(u.uShadow, 0); gl.uniform1i(u.uTrail, 1); gl.uniform1f(u.uTrailGain, s.fluid ? 1 : 0.42);
    if (u.uPhase) gl.uniform1fv(u.uPhase, this.phases);
  }

  /**
   * scene: { tagger:{x,y,vx,vy}, runner:{...}, danger 0..1, caught, fluid, streamlines, rays, view, time, beam }
   */
  draw(s, trailDt, dt) {
    if (this.lost) return;
    const gl = this.gl, { world } = this;
    this.nf = 0;
    this.phases = Float32Array.from({ length: 7 }, (_, j) => (world.rotate ? world.omega[j] * s.wallTime : 0));
    this.#trails(trailDt, s.streamlines);

    const [tagger, runner] = this.robots;
    let n = tagger.pose(s.tagger, s.runner, s, dt, this.capData, 0);
    n = runner.pose(s.runner, s.tagger, s, dt, this.capData, n);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.capInst); gl.bufferData(gl.ARRAY_BUFFER, this.capData.subarray(0, n * CAPSULE_STRIDE), gl.DYNAMIC_DRAW);

    // Shadow pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo); gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);
    const P = this.programs;
    gl.useProgram(P.wallDepth.p); gl.uniformMatrix4fv(P.wallDepth.u.uVP, false, this.lightVP); gl.uniform1fv(P.wallDepth.u.uPhase, this.phases);
    gl.bindVertexArray(this.wallVao); gl.drawElements(gl.TRIANGLES, this.wallCount, gl.UNSIGNED_INT, 0);
    gl.useProgram(P.capDepth.p); gl.uniformMatrix4fv(P.capDepth.u.uVP, false, this.lightVP);
    gl.bindVertexArray(this.capVao); gl.drawElementsInstanced(gl.TRIANGLES, this.capCount, gl.UNSIGNED_SHORT, 0, n);

    // Main pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.03, 0.04, 0.06, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.trailTex[this.trailAt]);
    this.#common(P.wall, s); gl.bindVertexArray(this.wallVao); gl.drawElements(gl.TRIANGLES, this.wallCount, gl.UNSIGNED_INT, 0);
    this.#common(P.floor, s); gl.bindVertexArray(this.quadVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.enable(gl.BLEND); gl.depthMask(false);
    // Contact shadows under the feet.
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    for (const b of [s.tagger, s.runner]) this.#disc(b.x + 0.05, b.y - 0.04, 0.012, 0.62, [0, 0, 0], 0.75);
    this.#flush(this.vp, true);
    gl.blendFunc(gl.ONE, gl.ONE);
    this.#floorFx(s);
    this.#flush(this.vp);

    gl.disable(gl.BLEND); gl.depthMask(true);
    this.#common(P.cap, s); gl.bindVertexArray(this.capVao); gl.drawElementsInstanced(gl.TRIANGLES, this.capCount, gl.UNSIGNED_SHORT, 0, n);

    gl.enable(gl.BLEND); gl.depthMask(false); gl.disable(gl.DEPTH_TEST);
    this.#overlayFx(s);
    this.#flush(this.vp);
    gl.disable(gl.BLEND); gl.depthMask(true);
  }

  #floorFx(s) {
    const red = [1, 0.06, 0.045], cyan = [0.05, 0.8, 1], z = 0.03;
    const pulse = 0.5 + 0.5 * Math.sin(s.time * (7 + s.danger * 9));
    this.#disc(s.tagger.x, s.tagger.y, z, 1.7 + s.danger * 0.9, red, 0.3 + s.danger * (0.25 + 0.35 * pulse));
    this.#disc(s.runner.x, s.runner.y, z, 1.35, cyan, 0.26);
    // Visor beam, clipped by walls.
    const rays = s.beam, m = rays.length / 3 - 1;
    for (let i = 0; i < m; i++) {
      const edge = (k) => 1 - Math.abs(k / m - 0.5) * 2, a = 0.8 * (0.75 + s.danger * 0.6);
      const d0 = rays[i * 3 + 2], d1 = rays[i * 3 + 5], fall = (d) => Math.max(0, 1 - d / 7.2);
      this.#v(s.tagger.x, s.tagger.y, z, red, a * edge(i + 0.5), 0, 3);
      this.#v(rays[i * 3], rays[i * 3 + 1], z, red, a * edge(i) * fall(d0) * 0.6, 0, 3);
      this.#v(rays[i * 3 + 3], rays[i * 3 + 4], z, red, a * edge(i + 1) * fall(d1) * 0.6, 0, 3);
    }
    for (const [r, c, wide] of [[this.robots[0], [1, 0.05, 0.03], 0.3], [this.robots[1], [0.03, 0.55, 0.9], 0.22]]) {
      const h = r.history, k = h.length / 2;
      for (let i = 1; i < k; i++) {
        const a = i / k, b = (i - 1) / k;
        this.#line(h[i * 2 - 2], h[i * 2 - 1], h[i * 2], h[i * 2 + 1], z + 0.01, wide * (0.3 + a * 0.7), c, b * b * 0.55, a * a * 0.55);
      }
    }
    if (s.tagFlash > 0) { const r = (1 - s.tagFlash) * 6 + 0.4; this.#ring(s.runner.x, s.runner.y, z, r, 0.28, [1, 0.25, 0.12], s.tagFlash); this.#disc(s.runner.x, s.runner.y, z, 3.4, [1, 0.12, 0.06], s.tagFlash * 0.9); }
  }

  #overlayFx(s) {
    const t = s.tagger, r = s.runner;
    // Faint rings stay visible over walls so nobody is ever lost.
    this.#ring(t.x, t.y, 0.04, 0.56, 0.045, [1, 0.1, 0.07], 0.42 + s.danger * 0.4);
    this.#ring(r.x, r.y, 0.04, 0.56, 0.045, [0.1, 0.9, 1], 0.5);
    if (s.rays && s.view) {
      const v = s.view.rays, z = 0.7;
      for (let i = 0; i < 24; i++) {
        const x = t.x + v[i * 2], y = t.y + v[i * 2 + 1], d = Math.hypot(v[i * 2], v[i * 2 + 1]), near = Math.max(0, 1 - d / 12), c = [1, 0.12 + near * 0.35, 0.08 + near * 0.1];
        this.#line(t.x, t.y, x, y, z, 0.035, c, 0.12, 0.5 + near * 0.3);
        if (d < 11.99) this.#disc(x, y, z, 0.17 + near * 0.1, [1, 0.45, 0.25], 0.95);
      }
      if (s.view.los) this.#line(t.x, t.y, r.x, r.y, z, 0.07, [1, 0.85, 0.55], 0.6, 0.9);
      const wx = t.x + s.view.wx * 1.9, wy = t.y + s.view.wy * 1.9;
      this.#line(t.x + s.view.wx * 0.6, t.y + s.view.wy * 0.6, wx, wy, z, 0.08, [1, 0.7, 0.15], 0.5, 1);
      this.#disc(wx, wy, z, 0.24, [1, 0.75, 0.2], 1);
    }
    for (const g of [...this.robots[0].glows, ...this.robots[1].glows]) this.#disc(g[0], g[1], g[2], g[3], g[4], g[5]);
  }
}
