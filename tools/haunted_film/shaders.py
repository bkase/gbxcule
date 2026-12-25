"""GLSL for the print backgrounds, studio lights, LCD and finishing pass."""

FULL = """#version 430
out vec2 uv;
void main() {
    vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    uv=p;
    gl_Position=vec4(p*2.-1.,0,1);
}
"""
NOISE = """
float hash(vec2 p) {
    vec3 p3=fract(vec3(p.xyx)*.1031);
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
"""
BACKGROUND = (
    """#version 430
in vec2 uv;
out vec4 frag;
uniform int mode;
uniform float time;
uniform vec2 focus;
"""
    + NOISE
    + """
void main() {
    vec2 p=vec2(uv.x,1.-uv.y)*vec2(1920,1080);
    vec2 d=(p-focus)/1080.;
    float r=length(d);
    float a=atan(d.y,d.x);
    vec2 rot=mat2(.866,.5,-.5,.866)*p;
    vec2 q=fract(rot/9.)-.5;
    float dots=1.-smoothstep(.23,.36,length(q)+.12*sin(r*6.+time*.4));
    float ray=step(.55,fract(a*2.86479-time*.024));
    float speed=hash(vec2(floor(a*240.),0.));
    float streak=step(.85,speed)*
                 smoothstep(.42,1.,r+speed*.3+.09*sin(time*14.+speed*20.));
    vec3 c;
    if(mode==1){
        c=mix(vec3(1.,.975,.85),vec3(.87,.785,.65),r*.5);
        c-=vec3(.074,.08,.09)*dots*smoothstep(.27,.94,r);
        c+=.024*ray;
    }else if(mode==2){
        c=mix(vec3(1.,.24,.16),vec3(.61,.018,.14),min(1.,r*.68));
        c+=vec3(.058,.034,.009)*ray+.066*streak-.066*dots*smoothstep(.2,1.,r);
    }else if(mode==3){
        c=mix(vec3(1.,.92,.48),vec3(.99,.54,.04),min(1.,r*.7));
        c+=vec3(.018,.07,.07)*ray+.105*streak-vec3(.018,.085,.054)*dots*smoothstep(.12,1.,r);
    }else{
        vec3 lift=vec3(.12,.15,.28);
        if(mode==4)lift=vec3(.18,.19,.67);
        if(mode==5)lift=vec3(.02,.33,.33);
        if(mode==6)lift=vec3(.61,.035,.09);
        c=vec3(.027,.025,.064)+lift*exp(-2.6*r*r);
        if(mode==4||mode==6) c+=.031*ray+.09*streak-.052*dots*smoothstep(.12,.72,r);
        if(mode==5){
            vec2 grid=abs(fract((rot+vec2(time*13.,0.))/72.)-.5);
            c+=vec3(.07,.19,.2)*(.26*smoothstep(.48,.5,max(grid.x,grid.y))+.5*step(.47,min(grid.x,grid.y)));
        }
        for(int i=0;i<3;i++){
            float s=float(i+1);
            vec2 v=p/(125.*s)+vec2(.09*time,.12*time)/s;
            float n=hash(floor(v));
            vec2 o=fract(v)-.16-.68*vec2(n,fract(n*10.));
            float b=length(o)*125.;
            c+=vec3(.94,.88,.54)*(.25+.6*n)*exp(-b*b*.9)*(n>.4?1.:0.)*(.55+.45*sin(time*3.+n*40.));
        }
    }
    frag=vec4(c,1);
}
"""
)
VERT = """#version 430
in vec3 pos;
in vec3 normal;
in vec2 uv0;
in mat4 transform;
in vec4 rgba;
in vec4 props;
out vec2 uv;
out vec3 P;
out vec3 N;
out vec4 tint;
flat out vec4 param;
uniform int hud;
void main(){
    P=(transform*vec4(pos,1)).xyz;
    N=mat3(transform)*normal;
    uv=uv0;
    tint=rgba;
    param=props;
    // Perspective camera, positive Z faces the viewer.
    float w=hud==1?1.:1.-P.z/2500.;
    gl_Position=vec4(P.x/960.,-P.y/540.,-P.z*.00027,w);
}
"""
SURFACE = (
    """#version 430
in vec2 uv;
in vec3 P;
in vec3 N;
in vec4 tint;
flat in vec4 param;
uniform int hud;
uniform sampler2D img;
uniform sampler2D lcd;
uniform float time;
out vec4 frag;
"""
    + NOISE
    + """
vec3 lcdcolor(float v,float pal) {
    vec3 a=vec3(.064,.056,.124), b=vec3(.245,.205,.34);
    vec3 c=vec3(.715,.55,.58), d=vec3(1.,.955,.803);
    if(pal<.5) {
        a=vec3(.054,.107,.122);b=vec3(.17,.308,.255);
        c=vec3(.55,.702,.366);d=vec3(.84,.926,.567);
    }else if(pal<1.5){
        b=vec3(.33,.14,.22);c=vec3(.965,.32,.21);
    }else if(pal<2.5){
        b=vec3(.13,.22,.39);c=vec3(.27,.76,.78);d=vec3(.91,1.,.9);
    }else if(pal<3.5){
        b=vec3(.36,.215,.24);c=vec3(.97,.62,.13);
    }
    return v<.15?a:v<.45?b:v<.85?c:d;
}
void main(){
    vec4 col=tint;
    float kind=param.x;
    if(kind==1. || kind==3. || kind==5.) col*=texture(img,uv);
    if(kind==2.){
        vec2 coord=uv*vec2(160.,144.);
        vec2 tile=vec2(mod(param.z,16.),floor(param.z/16.));
        float v=texture(lcd,(fract(uv)+tile)/16.).r;
        col.rgb*=lcdcolor(v,param.w);
        float px=1./max(.001,fwidth(coord.x));
        vec2 g=smoothstep(.37,.5,abs(fract(coord)-.5));
        col.rgb*=1.-.135*max(g.x,g.y)*smoothstep(2.8,6.,px);
        col.rgb+=.048*pow(max(0.,1.-abs(uv.x+uv.y*.52-.36-.11*sin(time))),15.);
    }
    if(col.a<.012) discard;
    if(kind==0.||kind==1.||kind==5.){
        vec3 n=normalize(N);
        vec3 view=normalize(vec3(0,0,2500)-P);
        vec3 key=normalize(vec3(-.65,-.68,.72));
        vec3 L=normalize(vec3(.89,-.33,.18));
        float diff=.38+.56*max(0.,dot(n,key))+.22*max(0.,dot(n,L))-.1*n.y;
        float gloss=param.y;
        vec3 ref=reflect(-view,n);
        float edge=pow(1.-max(0.,dot(n,view)),3.);
        float bevel=pow(max(0.,dot(n,normalize(key+view))),55.);
        float strip=smoothstep(.82,.995,dot(ref,normalize(vec3(-.42,-.72,.68))));
        float fine=pow(max(0.,dot(ref,normalize(vec3(.85,-.2,.05)))),48.);
        float grain=hash(floor(P.xy*2.+P.zz*.4))-.5;
        vec3 mat=col.rgb*(diff+grain*.065);
        mat+=gloss*(vec3(.93,.97,1.)*(.35*bevel+.135*strip)+vec3(.62,.84,1.)*fine*.85);
        mat+=vec3(.13,.22,.32)*edge+vec3(.95,.19,.05)*pow(max(0.,dot(n,normalize(vec3(-1,.4,-.34)))),3.)*.55;
        mat+=vec3(.36,.46,.72)*pow(max(0.,dot(n,vec3(.91,-.27,-.31))),3.)*.86;
        if(kind==5.)mat+=col.rgb*.29;
        col.rgb=mat;
    }
    if (hud==0 && time<2.9) {
        float x=P.x/(1.-P.z/2500.);
        float shade=(1.-smoothstep(-315.,2.,x))*(1.-smoothstep(2.55,2.84,time));
        col.rgb=mix(col.rgb,vec3(.028,.023,.079),shade*.88);
    }
    frag=col;
}
"""
)
FINISH = (
    """#version 430
in vec2 uv;
uniform sampler2D frame;
uniform float time;
uniform float swipe;
uniform float flash;
uniform float fade;
out vec4 frag;
"""
    + NOISE
    + """
void main(){
    vec2 p=uv-.5;
    vec3 v=texture(frame,uv).rgb;
    v*=1.-.235*dot(p,p);
    v+=.014*(hash(gl_FragCoord.xy+fract(time*3.)*91.)-.5);
    v+=flash*vec3(1.,.91,.70);
    if(swipe>0.){
        float t=uv.x+.21*uv.y+1.21-swipe*2.8;
        if(t<1.21&&t>-.15) {
            v=t>1.05?vec3(1.,.79,.11):t>.04?vec3(.957,.106,.15):vec3(.064,.055,.127);
        }
    }
    frag=vec4(v*fade,1.);
}
"""
)
