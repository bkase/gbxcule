// The same mesh as the film, with a live reverse label for the browser.
const vertex = `#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in vec3 tint;
layout(location=4) in vec2 surface;
uniform vec3 angle;
out vec3 p, n, color;
out vec2 tex;
flat out vec2 material;
void main(){
  vec3 c=cos(angle), s=sin(angle);
  mat3 rx=mat3(1.,0.,0., 0.,c.x,s.x, 0.,-s.x,c.x);
  mat3 ry=mat3(c.y,0.,-s.y, 0.,1.,0., s.y,0.,c.y);
  mat3 rz=mat3(c.z,s.z,0., -s.z,c.z,0., 0.,0.,1.);
  mat3 r=rz*ry*rx;
  p=r*position;
  n=r*normal;
  tex=uv;
  color=tint;
  material=surface;
  gl_Position=vec4(p.x/500., -(p.y-7.)/500., -p.z/1000., 1.-p.z/2300.);
}`;

const fragment = `#version 300 es
precision highp float;
in vec3 p, n, color;
in vec2 tex;
flat in vec2 material;
uniform sampler2D label, mold, reverse;
out vec4 outputColor;
void main(){
  vec4 base=vec4(color,1.);
  if(material.x==1.) base*=texture(label,tex);
  if(material.x==2.) base*=texture(mold,tex);
  if(material.x==3.) base*=texture(reverse,tex);
  if(base.a<.42)discard;
  vec3 N=normalize(n), V=normalize(vec3(0.,0.,2300.)-p);
  vec3 key=normalize(vec3(-.5,-.64,.93));
  vec3 R=reflect(-V,N);
  float bright=.38+.53*max(0.,dot(N,key))+.26*max(0.,dot(N,normalize(vec3(.86,-.32,.28))))-.09*N.y;
  float bevel=pow(max(0.,dot(N,normalize(key+V))),80.);
  float softbox=smoothstep(.91,.997,dot(R,normalize(vec3(-.72,-.77,.22))));
  float strip=pow(max(0.,dot(R,normalize(vec3(.85,-.22,.05)))),49.);
  float edge=pow(1.-max(0.,dot(N,V)),3.);
  float grain=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5;
  if(material.x==1.) bright=.72+.30*bright;
  vec3 lit=base.rgb*(bright+.038*grain);
  lit+=material.y*(vec3(.83,.87,.97)*(.19*bevel+.12*softbox)+vec3(.54,.80,1.)*strip*.82);
  lit+=vec3(.13,.21,.30)*edge+vec3(.96,.18,.02)*pow(max(0.,dot(N,normalize(vec3(-1.,.4,-.34)))),3.)*.51;
  lit+=vec3(.36,.46,.72)*pow(max(0.,dot(N,vec3(.91,-.27,-.31))),3.)*.86;
  outputColor=vec4(lit,1.);
}`;

// In browsers with HTML-in-Canvas support, the back plate is typeset with CSS
// and painted straight into a texture, including the live patch status.
function backPlate(paint) {
  const plate = document.querySelector("#plate");
  const ctx = plate.getContext("2d");
  const data = plate.firstElementChild;
  function fallback() {
    const lines = Array.from(data.children, (line) => line.textContent.toUpperCase());
    ctx.fillStyle = "#19152b";
    ctx.fillRect(0, 0, 800, 560);
    ctx.textAlign = "center";
    ctx.strokeStyle = "#fff6df";
    ctx.lineWidth = 3;
    ctx.strokeRect(22, 22, 756, 516);
    ctx.fillStyle = "#fff6df";
    ctx.font = "600 36px Plex";
    ctx.fillText(lines[0], 400, 119, 726);
    ctx.fillText(lines[2], 400, 298, 726);
    ctx.fillText(lines[3], 400, 365, 726);
    ctx.fillStyle = "#ffce32";
    ctx.font = "900 86px Condensed";
    ctx.fillText(lines[1], 400, 218, 726);
    ctx.fillStyle = "#64f6ce";
    ctx.fillRect(220, 411, 360, 63);
    ctx.fillStyle = "#19152b";
    ctx.font = "600 36px Plex";
    ctx.fillText(lines[4], 400, 455, 330);
    paint(plate);
  }
  fallback();
  if (plate.content === "drawable" && typeof ctx.drawElementImage === "function") {
    plate.onpaint = () => {
      try {
        ctx.reset();
        ctx.drawElementImage(data, 0, 0, plate.width, plate.height);
        paint(plate);
      } catch {
        fallback();
      }
    };
  } else {
    new MutationObserver(fallback).observe(data.lastElementChild, { childList: true });
    document.fonts.ready.then(fallback);
  }
}

async function showCartridge() {
  const canvas = document.querySelector("#model");
  const still = document.querySelector("#still");
  const flip = document.querySelector(".rotate");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, powerPreference: "low-power" });
  if (!gl || !window.DecompressionStream) return;
  const shader = (type, source) => {
    const obj = gl.createShader(type);
    gl.shaderSource(obj, source);
    gl.compileShader(obj);
    if (!gl.getShaderParameter(obj, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(obj));
    return obj;
  };
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, vertex));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  const angle = gl.getUniformLocation(program, "angle");

  const loadImage = async (src) => {
    const image = new Image();
    image.src = "data:image/webp;base64," + src;
    await image.decode();
    return image;
  };
  const [mesh, art, letters] = await Promise.all([
    unpack("geometry"),
    loadImage("@@print.webp@@"),
    loadImage("@@mold.webp@@"),
  ]);
  const stride = 13 * 4;
  const count = new DataView(mesh.buffer).getUint32(0, true);
  const end = 4 + count * stride;
  const indices = new Uint16Array(mesh.buffer, end);
  function buffer(type, values) {
    gl.bindBuffer(type, gl.createBuffer());
    gl.bufferData(type, values, gl.STATIC_DRAW);
  }
  buffer(gl.ARRAY_BUFFER, mesh.subarray(4, end));
  buffer(gl.ELEMENT_ARRAY_BUFFER, indices);
  let offset = 0;
  [3, 3, 2, 3, 2].forEach((size, i) => {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, size, gl.FLOAT, false, stride, offset);
    offset += size * 4;
  });

  function texture(name, slot) {
    const tex = gl.createTexture();
    gl.uniform1i(gl.getUniformLocation(program, name), slot);
    return (source) => {
      gl.activeTexture(gl.TEXTURE0 + slot);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.generateMipmap(gl.TEXTURE_2D);
    };
  }
  texture("label", 0)(art);
  texture("mold", 1)(letters);
  const reverse = texture("reverse", 2);

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const home = -0.31;
  let x = 0.15,
    y = home,
    tx = x,
    ty = y;
  let pointer,
    start,
    pitch,
    yaw,
    lastX,
    lastT,
    speed = 0;
  let nextFrame = 0,
    moved = false;
  function render() {
    nextFrame = 0;
    const ease = reduced.matches ? 1 : pointer != null ? 0.42 : 0.145;
    x += (tx - x) * ease;
    y += (ty - y) * ease;
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform3f(angle, x, y, 0.175 + 0.03 * Math.cos(y));
    gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
    if (Math.abs(tx - x) + Math.abs(ty - y) > 0.0005) schedule();
  }
  function schedule() {
    if (!nextFrame) nextFrame = requestAnimationFrame(render);
  }
  function turn(delta) {
    tx = 0.15;
    ty = home + Math.round((ty - home) / Math.PI + delta) * Math.PI;
    schedule();
  }

  backPlate((source) => {
    reverse(source);
    schedule();
  });
  canvas.addEventListener("webglcontextlost", () => {
    still.hidden = false;
    flip.hidden = canvas.hidden = true;
    canvas.removeAttribute("tabindex");
  });
  canvas.addEventListener("pointerdown", (e) => {
    if (pointer != null || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    pointer = e.pointerId;
    start = [e.clientX, e.clientY];
    lastX = e.clientX;
    lastT = e.timeStamp;
    pitch = x;
    yaw = y;
    speed = 0;
    moved = false;
  });
  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    if (pointer == null && e.pointerType === "mouse" && !reduced.matches) {
      const u = (e.clientX - rect.left) / rect.width - 0.5;
      const v = (e.clientY - rect.top) / rect.height - 0.5;
      tx = 0.15 - v * 0.34;
      ty = home + Math.round((ty - home) / Math.PI) * Math.PI + u * 0.42;
    } else if (e.pointerId === pointer) {
      const dx = e.clientX - start[0],
        dy = e.clientY - start[1];
      if (Math.hypot(dx, dy) > 5) moved = true;
      const scale = 5 / rect.width;
      ty = yaw + dx * scale;
      tx = Math.min(0.68, Math.max(-0.62, pitch - dy * scale));
      speed = ((e.clientX - lastX) * scale) / Math.max(8, e.timeStamp - lastT);
      lastX = e.clientX;
      lastT = e.timeStamp;
    }
    schedule();
  });
  canvas.addEventListener("pointerleave", () => {
    if (pointer == null) turn(0);
  });
  canvas.addEventListener("lostpointercapture", (e) => {
    if (pointer !== e.pointerId) return;
    pointer = null;
    if (moved && e.timeStamp - lastT < 90 && !reduced.matches)
      ty += Math.min(1.7, Math.max(-1.7, speed * 75));
    turn(moved ? 0 : 1);
  });
  flip.addEventListener("click", () => turn(1));
  canvas.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "Enter", " "].includes(e.key)) return;
    e.preventDefault();
    turn(e.key === "ArrowLeft" ? -1 : 1);
  });
  const resize = () => {
    const size = Math.min(1600, Math.round(canvas.clientWidth * Math.max(1.6, devicePixelRatio)));
    if (size && (canvas.width !== size || canvas.height !== size)) {
      canvas.width = canvas.height = size;
      gl.viewport(0, 0, size, size);
    }
    render();
  };
  canvas.hidden = false;
  canvas.tabIndex = 0;
  resize();
  new ResizeObserver(resize).observe(canvas);
  flip.hidden = false;
  still.hidden = true;
}
